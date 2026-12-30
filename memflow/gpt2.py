"""Hugging Face GPT-2 integration for managed CPU and Apple MPS inference."""

import json
import time
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import torch
from safetensors import safe_open
from torch.nn import functional as F

from .memory_manager import MemoryManager
from .profiler import ProcessMemory
from .storage import TensorStorage
from .prefetch import Prefetcher
from .execution_graph import ExecutionGraph
from .predictive_scheduler import PredictiveScheduler
from .kv_cache import KVCacheManager
from .quantization import QuantizationManager
from .device import DeviceBackend


_DEFAULT_KV = object()


@dataclass(frozen=True)
class GenerationMetrics:
    time_to_first_token: float
    tokens_per_second: float
    process_memory: ProcessMemory
    kv_logical_bytes: int = 0
    kv_resident_bytes: int = 0
    kv_offloaded_bytes: int = 0
    kv_retrieval_seconds: float = 0.0
    device: str = "cpu"
    managed_cpu_peak_bytes: int = 0
    managed_mps_peak_bytes: int = 0
    mps_allocated_bytes: Optional[int] = None
    mps_driver_allocated_bytes: Optional[int] = None


class GPT2Adapter:
    """Stream a GPT-2 checkpoint into MemFlow without retaining model weights."""

    def __init__(self, config, checkpoint: Path, storage: TensorStorage, budget_bytes: int,
                 policy="fifo", prefetch_depth: int = 0, use_kv_cache: bool = False,
                 kv_block_size: int = 16, kv_budget_bytes: Optional[int] = None,
                 quantization_policy="fp32", computation_dtype: torch.dtype = torch.float32,
                 device: str = "cpu"):
        self.config = config
        self.storage = storage
        self._checkpoint = str(checkpoint)
        self.backend = DeviceBackend(device)
        self.memory_manager = MemoryManager(budget_bytes, storage=storage, policy=policy, device=self.backend)
        self.quantization = QuantizationManager(storage, self.memory_manager)
        self.quantization_policy = quantization_policy
        self.computation_dtype = computation_dtype
        self._ids: Dict[str, str] = {}
        self._blocks = int(config.n_layer)
        self.kv_assembly_bytes_total = 0
        self.kv_assembly_peak_bytes = 0
        self.kv_assembly_seconds = 0.0
        self._ingest_checkpoint()
        self.execution_graph = self._build_graph()
        if hasattr(self.memory_manager.policy, "set_lifetimes"):
            self.memory_manager.policy.set_lifetimes(self.execution_graph.lifetimes)
        self._prefetch_depth = prefetch_depth
        self._prefetcher = Prefetcher(self.memory_manager, depth=prefetch_depth, enabled=prefetch_depth > 0)
        self.scheduler = PredictiveScheduler(self.execution_graph, self.memory_manager, self._prefetcher,
                                             lookahead=prefetch_depth, enabled=prefetch_depth > 0)
        self.kv_cache = (KVCacheManager(storage, kv_budget_bytes or budget_bytes, kv_block_size,
                                        "lru", self.memory_manager) if use_kv_cache else None)

    @classmethod
    def from_pretrained(cls, model_id: str = "gpt2", storage: Optional[TensorStorage] = None,
                        budget_bytes: int = 256 * 1024 * 1024, policy="fifo",
                        prefetch_depth: int = 0, cache_dir: Optional[str] = None,
                        use_kv_cache: bool = False, kv_block_size: int = 16,
                        kv_budget_bytes: Optional[int] = None, quantization_policy="fp32",
                        computation_dtype: torch.dtype = torch.float32, device: str = "cpu"):
        """Download/read a public GPT-2 config and safetensors checkpoint."""
        try:
            from huggingface_hub import hf_hub_download
            from transformers import AutoConfig
        except ImportError as exc:
            raise ImportError("install the 'transformers' dependency to use GPT2Adapter") from exc
        local = Path(model_id).expanduser()
        if local.is_dir():
            config_path, checkpoint = local / "config.json", local / "model.safetensors"
            if not config_path.is_file() or not checkpoint.is_file():
                raise FileNotFoundError("local GPT-2 directory requires config.json and model.safetensors")
            config = AutoConfig.from_pretrained(str(local), local_files_only=True)
        else:
            config_path = hf_hub_download(model_id, "config.json", cache_dir=cache_dir)
            checkpoint = hf_hub_download(model_id, "model.safetensors", cache_dir=cache_dir)
            config = AutoConfig.from_pretrained(config_path)
        if config.model_type != "gpt2":
            raise ValueError("only GPT-2 checkpoints are supported")
        return cls(config, Path(checkpoint), storage or TensorStorage(), budget_bytes, policy, prefetch_depth,
                   use_kv_cache, kv_block_size, kv_budget_bytes, quantization_policy, computation_dtype, device)

    def _representation(self, key: str) -> str:
        if isinstance(self.quantization_policy, dict):
            return self.quantization_policy.get(key, self.quantization_policy.get("default", "fp32"))
        if self.quantization_policy == "int8" and ("ln_" in key or key.endswith("wte.weight") or key.endswith("wpe.weight") or key == "lm_head.weight"):
            return "fp16"
        return self.quantization_policy

    def _ingest_checkpoint(self) -> None:
        with safe_open(self._checkpoint, framework="pt", device="cpu") as source:
            keys = set(source.keys())
            required = self._required_keys()
            def checkpoint_key(name):
                if name in keys:
                    return name
                if name.startswith("transformer.") and name[len("transformer."):] in keys:
                    return name[len("transformer."):]
                return None
            missing = [key for key in required if checkpoint_key(key) is None and key != "lm_head.weight"]
            if missing:
                raise ValueError(f"checkpoint is missing GPT-2 tensors: {missing[:3]}")
            for key in required:
                if key == "lm_head.weight":
                    self._ids[key] = self._ids["transformer.wte.weight"]
                    continue
                item = self.quantization.save(source.get_tensor(checkpoint_key(key)), self._representation(key))
                self.memory_manager.register_offloaded(item.tensor_id)
                self._ids[key] = item.tensor_id
        if hasattr(self.memory_manager.policy, "set_execution_order"):
            self.memory_manager.policy.set_execution_order(list(self._ids.values()))

    def _required_keys(self) -> List[str]:
        keys = ["transformer.wte.weight", "transformer.wpe.weight"]
        for i in range(self._blocks):
            prefix = f"transformer.h.{i}"
            keys.extend([f"{prefix}.ln_1.weight", f"{prefix}.ln_1.bias",
                         f"{prefix}.attn.c_attn.weight", f"{prefix}.attn.c_attn.bias",
                         f"{prefix}.attn.c_proj.weight", f"{prefix}.attn.c_proj.bias",
                         f"{prefix}.ln_2.weight", f"{prefix}.ln_2.bias",
                         f"{prefix}.mlp.c_fc.weight", f"{prefix}.mlp.c_fc.bias",
                         f"{prefix}.mlp.c_proj.weight", f"{prefix}.mlp.c_proj.bias"])
        keys.extend(["transformer.ln_f.weight", "transformer.ln_f.bias", "lm_head.weight"])
        return keys

    def _tensor(self, key: str, stored_tensor: Optional[torch.Tensor] = None) -> torch.Tensor:
        return self.quantization.materialize(self._ids[key], self.computation_dtype, stored_tensor)

    def _build_graph(self) -> ExecutionGraph:
        graph = ExecutionGraph()
        previous = "activation:0"; graph.mark_activation(previous)
        graph.mark_activation("input_ids"); graph.mark_activation("position_ids")
        graph.add_operation("token_embedding", "embedding", ["input_ids", self._ids["transformer.wte.weight"]], ["activation:embedding"])
        graph.add_operation("position_embedding", "embedding", ["position_ids", self._ids["transformer.wpe.weight"]], ["activation:positions"])
        graph.add_operation("embedding_sum", "add", ["activation:embedding", "activation:positions"], ["activation:0"])
        graph.mark_activation("activation:embedding"); graph.mark_activation("activation:positions")
        graph.mark_weight(self._ids["transformer.wte.weight"]); graph.mark_weight(self._ids["transformer.wpe.weight"])
        for index in range(self._blocks):
            prefix = f"transformer.h.{index}"
            keys = [f"{prefix}.{suffix}" for suffix in (
                "ln_1.weight", "ln_1.bias", "attn.c_attn.weight", "attn.c_attn.bias",
                "attn.c_proj.weight", "attn.c_proj.bias", "ln_2.weight", "ln_2.bias",
                "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias")]
            for key in keys: graph.mark_weight(self._ids[key])
            output = f"activation:{index + 1}"
            graph.add_operation(f"block:{index}", "transformer_block", [previous, *[self._ids[key] for key in keys]], [output])
            graph.mark_activation(output); previous = output
        graph.add_operation("final_norm", "layer_norm", [previous, self._ids["transformer.ln_f.weight"], self._ids["transformer.ln_f.bias"]], ["activation:final"])
        graph.add_operation("lm_head", "linear_tied", ["activation:final", self._ids["lm_head.weight"]], ["logits"])
        graph.mark_activation("activation:final"); graph.mark_activation("logits")
        graph.mark_weight(self._ids["transformer.ln_f.weight"]); graph.mark_weight(self._ids["transformer.ln_f.bias"])
        graph.mark_weight(self._ids["lm_head.weight"])
        return graph.finalize()

    def _release(self, keys: Sequence[str]) -> None:
        for key in keys:
            self.memory_manager.release(self._ids[key])

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None,
                *, kv_cache=_DEFAULT_KV) -> torch.Tensor:
        """Run GPT-2 inference; KV reuse is opt-in and otherwise full-context."""
        input_ids = self.backend.materialize(input_ids)
        if attention_mask is not None:
            attention_mask = self.backend.materialize(attention_mask)
        cache = self.kv_cache if kv_cache is _DEFAULT_KV else kv_cache
        return self.backend.run("GPT-2 forward", self._forward, input_ids, attention_mask, cache)

    def _forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor], kv_cache) -> torch.Tensor:
        batch, sequence = input_ids.shape
        past_length = kv_cache.sequence_length if kv_cache is not None else 0
        positions = torch.arange(past_length, past_length + sequence, device=input_ids.device).unsqueeze(0).expand(batch, -1)
        with torch.inference_mode():
            hidden = F.embedding(input_ids, self._tensor("transformer.wte.weight"))
            self.memory_manager.release(self._ids["transformer.wte.weight"])
            hidden = hidden + F.embedding(positions, self._tensor("transformer.wpe.weight"))
            self.memory_manager.release(self._ids["transformer.wpe.weight"])
            for i in range(self._blocks):
                loading_started = time.perf_counter()
                if hasattr(self.memory_manager.policy, "set_execution_position"):
                    self.memory_manager.policy.set_execution_position(i)
                prefix = f"transformer.h.{i}"
                keys = [f"{prefix}.ln_1.weight", f"{prefix}.ln_1.bias", f"{prefix}.attn.c_attn.weight",
                        f"{prefix}.attn.c_attn.bias", f"{prefix}.attn.c_proj.weight", f"{prefix}.attn.c_proj.bias",
                        f"{prefix}.ln_2.weight", f"{prefix}.ln_2.bias", f"{prefix}.mlp.c_fc.weight",
                        f"{prefix}.mlp.c_fc.bias", f"{prefix}.mlp.c_proj.weight", f"{prefix}.mlp.c_proj.bias"]
                for key in keys:
                    self.scheduler.wait(self._ids[key])
                p = {}
                with ExitStack() as pins:
                    pins.callback(self._release, keys)
                    try:
                        for key in keys:
                            stored = pins.enter_context(self.memory_manager.pin(self._ids[key]))
                            p[key] = self._tensor(key, stored)
                        self.backend.synchronize()
                        loading_seconds = time.perf_counter() - loading_started
                        self.scheduler.prepare(i + 3)
                        compute_started = time.perf_counter()
                        norm = F.layer_norm(hidden, (self.config.n_embd,), p[keys[0]], p[keys[1]], self.config.layer_norm_epsilon)
                        qkv = F.linear(norm, p[keys[2]].T, p[keys[3]]).split(self.config.n_embd, dim=-1)
                        q, k, v = [x.view(batch, sequence, self.config.n_head, -1).transpose(1, 2) for x in qkv]
                        if kv_cache is not None and past_length:
                            assembly_started = time.perf_counter()
                            past_k, past_v = kv_cache.get(i, 0, past_length)
                            k_all, v_all = torch.cat([past_k.to(self.backend.device), k], dim=2), torch.cat([past_v.to(self.backend.device), v], dim=2)
                            self.backend.synchronize()
                            self._record_kv_assembly(k_all, v_all, time.perf_counter() - assembly_started)
                        else:
                            k_all, v_all = k, v
                        if kv_cache is not None:
                            kv_cache.append(i, k, v)
                        total_length = k_all.shape[2]
                        scores = (q @ k_all.transpose(-2, -1)) / (q.size(-1) ** 0.5)
                        key_positions = torch.arange(total_length, device=input_ids.device)
                        query_positions = torch.arange(past_length, past_length + sequence, device=input_ids.device)
                        causal = key_positions.unsqueeze(0) > query_positions.unsqueeze(1)
                        scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)
                        if attention_mask is not None:
                            scores = scores.masked_fill(attention_mask[:, None, None, :total_length] == 0, torch.finfo(scores.dtype).min)
                        attn = torch.softmax(scores, dim=-1) @ v_all
                        attn = attn.transpose(1, 2).contiguous().view(batch, sequence, self.config.n_embd)
                        hidden = hidden + F.linear(attn, p[keys[4]].T, p[keys[5]])
                        norm = F.layer_norm(hidden, (self.config.n_embd,), p[keys[6]], p[keys[7]], self.config.layer_norm_epsilon)
                        mlp = F.gelu(F.linear(norm, p[keys[8]].T, p[keys[9]]), approximate="tanh")
                        hidden = hidden + F.linear(mlp, p[keys[10]].T, p[keys[11]])
                        self.backend.synchronize()
                        compute_seconds = time.perf_counter() - compute_started
                    finally:
                        p.clear()
                        stored = None
                self.scheduler.revise(i, compute_seconds, loading_seconds)
                self.scheduler.evict_expired(i + 3)
            final = F.layer_norm(hidden, (self.config.n_embd,), self._tensor("transformer.ln_f.weight"),
                                 self._tensor("transformer.ln_f.bias"), self.config.layer_norm_epsilon)
            self._release(["transformer.ln_f.weight", "transformer.ln_f.bias"])
            logits = F.linear(final, self._tensor("lm_head.weight"))
            self.memory_manager.release(self._ids["lm_head.weight"])
            return logits

    def forward_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor,
                      position_ids: torch.Tensor, kv_caches: Sequence[Optional[KVCacheManager]],
                      valid_lengths: Sequence[int]) -> torch.Tensor:
        """One GPT-2 forward for padded rows; return only each row's last logits."""
        batch, query_length = input_ids.shape
        if (batch < 1 or len(kv_caches) != batch or len(valid_lengths) != batch or
                position_ids.shape != input_ids.shape or attention_mask.ndim != 2 or
                any(length < 1 or length > query_length for length in valid_lengths)):
            raise ValueError("invalid batched GPT-2 inputs")
        input_ids = self.backend.materialize(input_ids)
        attention_mask = self.backend.materialize(attention_mask)
        position_ids = self.backend.materialize(position_ids)
        past_lengths = [cache.sequence_length if cache is not None else 0 for cache in kv_caches]
        if attention_mask.shape != (batch, max(past_lengths) + query_length):
            # Decode rows may have different histories; the caller pads to
            # the longest history plus query length.
            if attention_mask.shape != (batch, max(past + length for past, length in zip(past_lengths, valid_lengths))):
                raise ValueError("attention mask must match the padded KV context")
        return self.backend.run("GPT-2 batched forward", self._forward_batch,
                                input_ids, attention_mask, position_ids,
                                kv_caches, tuple(valid_lengths), tuple(past_lengths))

    def _forward_batch(self, input_ids, attention_mask, position_ids, kv_caches,
                       valid_lengths, past_lengths):
        batch, query_length = input_ids.shape
        with torch.inference_mode():
            hidden = F.embedding(input_ids, self._tensor("transformer.wte.weight"))
            self.memory_manager.release(self._ids["transformer.wte.weight"])
            hidden = hidden + F.embedding(position_ids, self._tensor("transformer.wpe.weight"))
            self.memory_manager.release(self._ids["transformer.wpe.weight"])
            for i in range(self._blocks):
                loading_started = time.perf_counter()
                if hasattr(self.memory_manager.policy, "set_execution_position"):
                    self.memory_manager.policy.set_execution_position(i)
                prefix = f"transformer.h.{i}"
                keys = [f"{prefix}.{suffix}" for suffix in (
                    "ln_1.weight", "ln_1.bias", "attn.c_attn.weight", "attn.c_attn.bias",
                    "attn.c_proj.weight", "attn.c_proj.bias", "ln_2.weight", "ln_2.bias",
                    "mlp.c_fc.weight", "mlp.c_fc.bias", "mlp.c_proj.weight", "mlp.c_proj.bias")]
                for key in keys:
                    self.scheduler.wait(self._ids[key])
                p = {}
                with ExitStack() as pins:
                    pins.callback(self._release, keys)
                    try:
                        for key in keys:
                            stored = pins.enter_context(self.memory_manager.pin(self._ids[key]))
                            p[key] = self._tensor(key, stored)
                        self.backend.synchronize()
                        loading_seconds = time.perf_counter() - loading_started
                        self.scheduler.prepare(i + 3)
                        compute_started = time.perf_counter()
                        norm = F.layer_norm(hidden, (self.config.n_embd,), p[keys[0]], p[keys[1]], self.config.layer_norm_epsilon)
                        qkv = F.linear(norm, p[keys[2]].T, p[keys[3]]).split(self.config.n_embd, dim=-1)
                        q, k, v = [x.view(batch, query_length, self.config.n_head, -1).transpose(1, 2) for x in qkv]
                        if any(past_lengths):
                            assembly_started = time.perf_counter()
                            max_context = max(past + length for past, length in zip(past_lengths, valid_lengths))
                            all_keys, all_values = [], []
                            for row, cache in enumerate(kv_caches):
                                length, past = valid_lengths[row], past_lengths[row]
                                row_k, row_v = k[row:row + 1, :, :length], v[row:row + 1, :, :length]
                                if cache is not None and past:
                                    old_k, old_v = cache.get(i, 0, past)
                                    row_k = torch.cat((old_k.to(input_ids.device), row_k), dim=2)
                                    row_v = torch.cat((old_v.to(input_ids.device), row_v), dim=2)
                                padding = max_context - row_k.shape[2]
                                all_keys.append(F.pad(row_k, (0, 0, 0, padding)))
                                all_values.append(F.pad(row_v, (0, 0, 0, padding)))
                            k_all, v_all = torch.cat(all_keys, dim=0), torch.cat(all_values, dim=0)
                            self.backend.synchronize()
                            self._record_kv_assembly(k_all, v_all, time.perf_counter() - assembly_started)
                        else:
                            k_all, v_all = k, v
                        for row, cache in enumerate(kv_caches):
                            if cache is not None:
                                cache.append(i, k[row:row + 1, :, :valid_lengths[row]],
                                             v[row:row + 1, :, :valid_lengths[row]])
                        context_length = k_all.shape[2]
                        scores = (q @ k_all.transpose(-2, -1)) / (q.size(-1) ** 0.5)
                        causal = torch.arange(context_length, device=input_ids.device)[None, None, None, :] > position_ids[:, None, :, None]
                        scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)
                        scores = scores.masked_fill(attention_mask[:, None, None, :context_length] == 0,
                                                    torch.finfo(scores.dtype).min)
                        attn = torch.softmax(scores, dim=-1) @ v_all
                        attn = attn.transpose(1, 2).contiguous().view(batch, query_length, self.config.n_embd)
                        hidden = hidden + F.linear(attn, p[keys[4]].T, p[keys[5]])
                        norm = F.layer_norm(hidden, (self.config.n_embd,), p[keys[6]], p[keys[7]], self.config.layer_norm_epsilon)
                        mlp = F.gelu(F.linear(norm, p[keys[8]].T, p[keys[9]]), approximate="tanh")
                        hidden = hidden + F.linear(mlp, p[keys[10]].T, p[keys[11]])
                        self.backend.synchronize()
                        compute_seconds = time.perf_counter() - compute_started
                    finally:
                        p.clear()
                        stored = None
                self.scheduler.revise(i, compute_seconds, loading_seconds)
                self.scheduler.evict_expired(i + 3)
            final = F.layer_norm(hidden, (self.config.n_embd,), self._tensor("transformer.ln_f.weight"),
                                 self._tensor("transformer.ln_f.bias"), self.config.layer_norm_epsilon)
            self._release(["transformer.ln_f.weight", "transformer.ln_f.bias"])
            final_last = torch.stack([final[row, length - 1] for row, length in enumerate(valid_lengths)], dim=0).unsqueeze(1)
            logits = F.linear(final_last, self._tensor("lm_head.weight"))
            self.memory_manager.release(self._ids["lm_head.weight"])
            return logits

    def close(self) -> None:
        self._prefetcher.close()

    def _record_kv_assembly(self, key, value, seconds):
        size = key.numel() * key.element_size() + value.numel() * value.element_size()
        self.kv_assembly_bytes_total += size
        self.kv_assembly_peak_bytes = max(self.kv_assembly_peak_bytes, size)
        self.kv_assembly_seconds += seconds

    def export_execution_plan(self, path: str) -> None:
        self.execution_graph.export_json(path)

    def export_schedule(self, path: str) -> None:
        self.scheduler.export_json(path)

    def sample_next(self, logits: torch.Tensor, temperature: float = 1.0,
                    top_k: int = 0, top_p: float = 1.0, generator=None,
                    sample: bool = False) -> torch.Tensor:
        """Sample one token using the same filtering as legacy generation."""
        next_logits = logits[:, -1, :]
        if not sample:
            return next_logits.argmax(dim=-1, keepdim=True)
        next_logits = next_logits.float().cpu() / temperature
        if top_k:
            threshold = torch.topk(next_logits, min(top_k, next_logits.shape[-1]), dim=-1).values[:, -1:]
            next_logits = next_logits.masked_fill(next_logits < threshold, float("-inf"))
        if top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(next_logits, descending=True, dim=-1)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            remove = sorted_probs.cumsum(dim=-1) - sorted_probs > top_p
            sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
            next_logits = torch.full_like(next_logits, float("-inf")).scatter_(1, sorted_indices, sorted_logits)
        return torch.multinomial(torch.softmax(next_logits, dim=-1), 1, generator=generator).to(self.backend.device)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 20,
                 attention_mask: Optional[torch.Tensor] = None, stop_event=None,
                 temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0,
                 seed: Optional[int] = None,
                 on_token: Optional[Callable[[int, int, float, float], None]] = None,
                 prefix_cache=None, prefix_identity=None):
        """Generate with optional CPU sampling and per-token progress callbacks."""
        if max_new_tokens < 1 or temperature <= 0 or top_k < 0 or not 0 < top_p <= 1 or seed is not None and seed < 0:
            raise ValueError("invalid generation parameters")
        sample = temperature != 1.0 or top_k > 0 or top_p < 1.0 or seed is not None
        generator = torch.Generator(device="cpu").manual_seed(seed) if seed is not None else None
        start = time.perf_counter()
        first = None
        result = self.backend.materialize(input_ids)
        if attention_mask is not None:
            attention_mask = self.backend.materialize(attention_mask)
        reusable = (prefix_cache is not None and prefix_cache.enabled and self.kv_cache is not None and result.shape[0] == 1
                    and (attention_mask is None or bool(torch.all(attention_mask == 1))))
        prompt_tokens = input_ids[0].detach().cpu().tolist() if reusable else None
        reused = prefix_cache.lookup(prompt_tokens, self.kv_cache, prefix_identity) if reusable else 0
        generated = 0
        for step in range(max_new_tokens):
            if stop_event is not None and stop_event.is_set():
                break
            if step == 0 and reused:
                current = result[:, reused:]
            elif self.kv_cache is None or self.kv_cache.sequence_length == 0:
                current = result
            else:
                current = result[:, -1:]
            current_mask = attention_mask
            if self.kv_cache is not None:
                current_mask = torch.ones(result.shape[0], result.shape[1], dtype=torch.long, device=result.device)
            logits = self.forward(current, current_mask)
            if step == 0 and reusable:
                prefix_cache.try_insert(prompt_tokens, self.kv_cache, prefix_identity)
            next_token = self.sample_next(logits, temperature, top_k, top_p, generator, sample)
            result = torch.cat([result, next_token], dim=1)
            self.backend.synchronize()
            generated += 1
            if first is None:
                first = time.perf_counter() - start
                if reusable:
                    prefix_cache.observe_ttft(reused, first)
            if on_token is not None:
                on_token(int(next_token[0, 0]), generated, time.perf_counter() - start, first)
        self.backend.synchronize()
        elapsed = time.perf_counter() - start
        cache = self.kv_cache
        device_memory = self.backend.memory()
        peak_managed = self.memory_manager.peak_managed_bytes
        metrics = GenerationMetrics(first or 0.0, (generated - 1) / max(elapsed - (first or 0.0), 1e-9) if generated > 1 else 0.0,
                                    self.memory_manager.process_memory(),
                                    cache.logical_bytes if cache else 0,
                                    cache.resident_bytes if cache else 0,
                                    cache.offloaded_bytes if cache else 0,
                                    cache.retrieval_seconds if cache else 0.0,
                                    self.backend.name,
                                    peak_managed if self.backend.name == "cpu" else 0,
                                    peak_managed if self.backend.name == "mps" else 0,
                                    device_memory.allocated_bytes, device_memory.driver_allocated_bytes)
        return result.cpu(), metrics
