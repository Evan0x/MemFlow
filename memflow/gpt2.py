"""Initial Hugging Face GPT-2 integration for CPU managed inference."""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from safetensors import safe_open
from torch.nn import functional as F

from .memory_manager import MemoryManager
from .profiler import ProcessMemory
from .storage import TensorStorage
from .prefetch import Prefetcher
from .execution_graph import ExecutionGraph
from .predictive_scheduler import PredictiveScheduler


@dataclass(frozen=True)
class GenerationMetrics:
    time_to_first_token: float
    tokens_per_second: float
    process_memory: ProcessMemory


class GPT2Adapter:
    """Stream a GPT-2 checkpoint into MemFlow without retaining model weights."""

    def __init__(self, config, checkpoint: Path, storage: TensorStorage, budget_bytes: int,
                 policy="fifo", prefetch_depth: int = 0):
        self.config = config
        self.storage = storage
        self._checkpoint = str(checkpoint)
        self.memory_manager = MemoryManager(budget_bytes, storage=storage, policy=policy)
        self._ids: Dict[str, str] = {}
        self._blocks = int(config.n_layer)
        self._ingest_checkpoint()
        self.execution_graph = self._build_graph()
        if hasattr(self.memory_manager.policy, "set_lifetimes"):
            self.memory_manager.policy.set_lifetimes(self.execution_graph.lifetimes)
        self._prefetch_depth = prefetch_depth
        self._prefetcher = Prefetcher(self.memory_manager, depth=prefetch_depth, enabled=prefetch_depth > 0)
        self.scheduler = PredictiveScheduler(self.execution_graph, self.memory_manager, self._prefetcher,
                                             lookahead=prefetch_depth, enabled=prefetch_depth > 0)

    @classmethod
    def from_pretrained(cls, model_id: str = "gpt2", storage: Optional[TensorStorage] = None,
                        budget_bytes: int = 256 * 1024 * 1024, policy="fifo",
                        prefetch_depth: int = 0, cache_dir: Optional[str] = None):
        """Download/read a public GPT-2 config and safetensors checkpoint."""
        try:
            from huggingface_hub import hf_hub_download
            from transformers import AutoConfig
        except ImportError as exc:
            raise ImportError("install the 'transformers' dependency to use GPT2Adapter") from exc
        config_path = hf_hub_download(model_id, "config.json", cache_dir=cache_dir)
        checkpoint = hf_hub_download(model_id, "model.safetensors", cache_dir=cache_dir)
        config = AutoConfig.from_pretrained(config_path)
        return cls(config, Path(checkpoint), storage or TensorStorage(), budget_bytes, policy, prefetch_depth)

    def _ingest_checkpoint(self) -> None:
        with safe_open(self._checkpoint, framework="pt", device="cpu") as source:
            keys = list(source.keys())
            required = self._required_keys()
            missing = [key for key in required if key not in keys and key != "lm_head.weight"]
            if missing:
                raise ValueError(f"checkpoint is missing GPT-2 tensors: {missing[:3]}")
            for key in required:
                if key == "lm_head.weight" and key not in keys:
                    self._ids[key] = self._ids["transformer.wte.weight"]
                    continue
                tensor_id = self.storage.save(source.get_tensor(key))
                self.memory_manager.register_offloaded(tensor_id)
                self._ids[key] = tensor_id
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

    def _tensor(self, key: str) -> torch.Tensor:
        return self.memory_manager.retrieve(self._ids[key])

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

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Run GPT-2 forward inference with causal attention on CPU."""
        batch, sequence = input_ids.shape
        positions = torch.arange(sequence, device=input_ids.device).unsqueeze(0).expand(batch, -1)
        with torch.inference_mode():
            hidden = F.embedding(input_ids, self._tensor("transformer.wte.weight"))
            self.memory_manager.release(self._ids["transformer.wte.weight"])
            hidden = hidden + F.embedding(positions, self._tensor("transformer.wpe.weight"))
            self.memory_manager.release(self._ids["transformer.wpe.weight"])
            for i in range(self._blocks):
                if hasattr(self.memory_manager.policy, "set_execution_position"):
                    self.memory_manager.policy.set_execution_position(i)
                prefix = f"transformer.h.{i}"
                keys = [f"{prefix}.ln_1.weight", f"{prefix}.ln_1.bias", f"{prefix}.attn.c_attn.weight",
                        f"{prefix}.attn.c_attn.bias", f"{prefix}.attn.c_proj.weight", f"{prefix}.attn.c_proj.bias",
                        f"{prefix}.ln_2.weight", f"{prefix}.ln_2.bias", f"{prefix}.mlp.c_fc.weight",
                        f"{prefix}.mlp.c_fc.bias", f"{prefix}.mlp.c_proj.weight", f"{prefix}.mlp.c_proj.bias"]
                for key in keys:
                    self.scheduler.wait(self._ids[key])
                p = {key: self._tensor(key) for key in keys}
                self.scheduler.prepare(i + 3)
                norm = F.layer_norm(hidden, (self.config.n_embd,), p[keys[0]], p[keys[1]], self.config.layer_norm_epsilon)
                qkv = F.linear(norm, p[keys[2]].T, p[keys[3]]).split(self.config.n_embd, dim=-1)
                q, k, v = [x.view(batch, sequence, self.config.n_head, -1).transpose(1, 2) for x in qkv]
                scores = (q @ k.transpose(-2, -1)) / (q.size(-1) ** 0.5)
                causal = torch.triu(torch.ones(sequence, sequence, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(causal, torch.finfo(scores.dtype).min)
                if attention_mask is not None:
                    scores = scores.masked_fill(attention_mask[:, None, None, :] == 0, torch.finfo(scores.dtype).min)
                attn = torch.softmax(scores, dim=-1) @ v
                attn = attn.transpose(1, 2).contiguous().view(batch, sequence, self.config.n_embd)
                hidden = hidden + F.linear(attn, p[keys[4]].T, p[keys[5]])
                norm = F.layer_norm(hidden, (self.config.n_embd,), p[keys[6]], p[keys[7]], self.config.layer_norm_epsilon)
                mlp = F.gelu(F.linear(norm, p[keys[8]].T, p[keys[9]]), approximate="tanh")
                hidden = hidden + F.linear(mlp, p[keys[10]].T, p[keys[11]])
                self._release(keys)
                self.scheduler.revise(i, 0.0, 0.0)
                self.scheduler.evict_expired(i + 3)
            final = F.layer_norm(hidden, (self.config.n_embd,), self._tensor("transformer.ln_f.weight"),
                                 self._tensor("transformer.ln_f.bias"), self.config.layer_norm_epsilon)
            self._release(["transformer.ln_f.weight", "transformer.ln_f.bias"])
            logits = F.linear(final, self._tensor("lm_head.weight"))
            self.memory_manager.release(self._ids["lm_head.weight"])
            return logits

    def close(self) -> None:
        self._prefetcher.close()

    def export_execution_plan(self, path: str) -> None:
        self.execution_graph.export_json(path)

    def export_schedule(self, path: str) -> None:
        self.scheduler.export_json(path)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 20,
                 attention_mask: Optional[torch.Tensor] = None):
        """Greedy autoregressive generation; recomputes context each step."""
        start = time.perf_counter()
        first = None
        result = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(result, attention_mask)
            result = torch.cat([result, logits[:, -1:, :].argmax(dim=-1)], dim=1)
            if first is None:
                first = time.perf_counter() - start
        elapsed = time.perf_counter() - start
        metrics = GenerationMetrics(first or 0.0, max_new_tokens / max(elapsed - (first or 0.0), 1e-9),
                                    self.memory_manager.process_memory())
        return result, metrics
