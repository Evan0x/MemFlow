"""Reproducible MemFlow performance benchmarking suite."""

import argparse
import csv
import json
import multiprocessing as mp
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import tarfile
import time
from pathlib import Path
from threading import Event, Thread
from typing import Dict, List

import psutil
import torch
from torch import nn

from .layer_executor import LayerExecutor
from .storage import TensorStorage


def _model(name: str) -> nn.Sequential:
    sizes = {"tiny": (2, 32), "small": (4, 64), "base": (8, 128)}
    if name not in sizes:
        raise ValueError(f"unknown model size: {name}")
    layers, width = sizes[name]
    modules = [nn.Linear(width, width), nn.ReLU()]
    for _ in range(layers - 1):
        modules.extend([nn.Linear(width, width), nn.ReLU()])
    modules.append(nn.Linear(width, 4))
    return nn.Sequential(*modules)


class _RSSSampler:
    def __init__(self):
        self.peak = 0
        self.managed_peak = 0
        self.managed_reader = None
        self.device_reader = None
        self.device_peak_allocated = None
        self.device_peak_driver = None
        self._last_device_sample = 0.0
        self._stop = Event()
        self._thread = Thread(target=self._sample, daemon=True)

    def start(self):
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join()

    def _sample(self):
        process = psutil.Process()
        while not self._stop.is_set():
            try:
                self.peak = max(self.peak, process.memory_info().rss)
                if self.managed_reader is not None:
                    try:
                        self.managed_peak = max(self.managed_peak, int(self.managed_reader()))
                    except Exception:
                        pass
                if self.device_reader is not None and time.perf_counter() - self._last_device_sample >= 0.01:
                    self._last_device_sample = time.perf_counter()
                    try:
                        memory = self.device_reader()
                        if memory.allocated_bytes is not None:
                            self.device_peak_allocated = max(self.device_peak_allocated or 0, memory.allocated_bytes)
                        if memory.driver_allocated_bytes is not None:
                            self.device_peak_driver = max(self.device_peak_driver or 0, memory.driver_allocated_bytes)
                    except Exception:
                        pass
            except psutil.Error:
                return
            time.sleep(0.001)


def _one_run(config: Dict) -> Dict:
    torch.set_num_threads(1)
    torch.manual_seed(config["seed"])
    model = _model(config["model_size"])
    width = next(layer for layer in model if isinstance(layer, nn.Linear)).in_features
    inputs = torch.randn(config["batch_size"], width)
    sampler = _RSSSampler(); sampler.start()
    with tempfile.TemporaryDirectory(prefix="memflow-benchmark-") as directory:
        if config["policy"] == "standard":
            with torch.inference_mode():
                started = time.perf_counter(); model(inputs); cold_latency = time.perf_counter() - started
                for _ in range(config["warmups"]): model(inputs)
                timings = []
                for _ in range(config["repeats"]):
                    started = time.perf_counter(); model(inputs); timings.append(time.perf_counter() - started)
            measured = {"managed_peak_bytes": 0, "cache_hits": None, "cache_misses": None,
                        "eviction_count": 0, "bytes_read": 0, "prefetch_hits": 0,
                        "prefetch_wait_seconds": 0.0}
        else:
            executor = LayerExecutor(model, TensorStorage(directory), config["budget_bytes"], config["policy"])
            executor.configure_prefetch(config["prefetch_depth"], config["prefetch"])
            with torch.inference_mode():
                started = time.perf_counter(); executor(inputs); cold_latency = time.perf_counter() - started
                for _ in range(config["warmups"]): executor(inputs)
                manager = executor.memory_manager
                ids = list(manager.records)
                if config["workload"] == "repeated":
                    access_order = ids[: max(1, len(ids) // 2)] * 3 + ids
                elif config["workload"] == "irregular":
                    access_order = ids[::2] + ids[1::2][::-1] + ids[::-1]
                else:
                    access_order = ids
                for tensor_id in access_order:
                    manager.retrieve(tensor_id); manager.release(tensor_id)
                manager.cache_hits = manager.cache_misses = manager.eviction_count = manager.bytes_evicted = 0
                started = time.perf_counter()
                for _ in range(config["repeats"]): executor(inputs)
                elapsed = time.perf_counter() - started
            timings = [elapsed / config["repeats"]]
            prefetch = executor.prefetcher.stats
            measured = {"managed_peak_bytes": manager.peak_managed_bytes, "cache_hits": manager.cache_hits,
                        "cache_misses": manager.cache_misses, "eviction_count": manager.eviction_count,
                        "bytes_read": manager.storage.stats.bytes_read, "prefetch_hits": prefetch.prefetch_hits,
                        "prefetch_wait_seconds": prefetch.waiting_seconds}
            executor.close()
    sampler.stop()
    hits = measured["cache_hits"]
    mean_latency = statistics.mean(timings)
    measured.update({"latency_seconds": mean_latency,
                     "throughput_per_second": 1.0 / mean_latency,
                     "latency_stddev_seconds": statistics.pstdev(timings) if len(timings) > 1 else 0.0,
                     "cold_latency_seconds": cold_latency,
                     "peak_rss_bytes": sampler.peak, "cache_hit_rate": (hits / (hits + measured["cache_misses"]) if hits is not None and hits + measured["cache_misses"] else None),
                     "time_to_first_token": None, "tokens_per_second": None})
    return measured


def _child(config, output):
    try:
        output.put({**config, **_one_run(config)})
    except Exception as exc:
        output.put({**config, "error": f"{type(exc).__name__}: {exc}"})


def _environment() -> Dict:
    from . import __version__
    return {"memflow": __version__, "python": platform.python_version(), "pytorch": torch.__version__, "os": platform.platform(),
            "machine": platform.machine(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
            "memory_bytes": psutil.virtual_memory().total,
            "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())}


def run_benchmarks(args) -> List[Dict]:
    results = []
    for workload in ("sequential", "repeated", "irregular"):
        for policy in ("standard", "fifo", "lru", "lfu", "adaptive"):
            for prefetch in ([False] if policy == "standard" else [False, True]):
                config = {"model_size": args.model_size, "budget_bytes": args.budget_bytes,
                          "batch_size": args.batch_size, "warmups": args.warmups, "repeats": args.repeats,
                          "policy": policy, "prefetch": prefetch, "prefetch_depth": args.prefetch_depth,
                          "workload": workload, "seed": args.seed}
                context = mp.get_context("spawn"); output = context.Queue()
                process = context.Process(target=_child, args=(config, output)); process.start()
                result = output.get(); process.join(); results.append(result)
    return results


def _write_results(results: List[Dict], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps({"environment": _environment(), "results": results}, indent=2))
    fields = sorted({key for row in results for key in row})
    with (output_dir / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader(); writer.writerows(results)
    try:
        import matplotlib.pyplot as plt
        valid = [row for row in results if "error" not in row]
        labels = [f"{r['policy']}\n{'pf' if r['prefetch'] else 'no-pf'}" for r in valid]
        for filename, key, ylabel in (("latency.png", "latency_seconds", "latency (s)"), ("rss.png", "peak_rss_bytes", "peak RSS (bytes)")):
            plt.figure(figsize=(12, 5)); plt.bar(range(len(valid)), [r[key] for r in valid]); plt.xticks(range(len(valid)), labels, rotation=70); plt.ylabel(ylabel); plt.tight_layout(); plt.savefig(output_dir / filename); plt.close()
    except ImportError:
        (output_dir / "charts-unavailable.txt").write_text("Install matplotlib to generate charts.\n")


def _standard_generate(model, input_ids, count, device):
    ids = input_ids.to(device)
    first = None
    started = time.perf_counter()
    with torch.inference_mode():
        for _ in range(count):
            logits = model(ids, use_cache=False).logits[:, -1, :]
            if device == "mps":
                torch.mps.synchronize()
            next_id = logits.argmax(dim=-1, keepdim=True)
            ids = torch.cat((ids, next_id), dim=1)
            if first is None:
                first = time.perf_counter() - started
    return ids.cpu(), first or 0.0, time.perf_counter() - started


def _release_worker(config, checkpoint, output):
    """Isolated standard PyTorch or v0.2 Engine run for the release matrix."""
    engine = None
    sampler = _RSSSampler()
    try:
        from .device import DeviceBackend
        torch.set_num_threads(1)
        torch.manual_seed(config["seed"])
        sampler.start()
        load_started = time.perf_counter()
        if config["implementation"] == "standard-pytorch":
            from transformers import GPT2LMHeadModel
            model = GPT2LMHeadModel.from_pretrained(checkpoint, local_files_only=True,
                                                    use_safetensors=True).eval()
            device = config["device"]
            model.to(device)
            sampler.device_reader = lambda: DeviceBackend(device).memory()
            load_seconds = time.perf_counter() - load_started
            input_ids = torch.tensor([config["input_ids"]], dtype=torch.long)
            invoke = lambda: _standard_generate(model, input_ids, config["max_new_tokens"], device)
            manager = None
            adapter = None
        else:
            from .config import EngineConfig
            from .engine import MemFlowEngine
            options = dict(config["engine_config"])
            engine = MemFlowEngine(EngineConfig.from_mapping(options))
            engine.initialize(checkpoint, local_files_only=True)
            adapter = engine.adapter
            sampler.managed_reader = lambda: (engine.memory_snapshot() or {}).get("committed_bytes", 0)
            device = adapter.backend.name
            sampler.device_reader = adapter.backend.memory
            load_seconds = time.perf_counter() - load_started
            input_ids = torch.tensor([config["input_ids"]], dtype=torch.long)
            invoke = lambda: engine.generate_ids(input_ids, config["max_new_tokens"])
            manager = adapter.memory_manager

        for _ in range(config["warmups"]):
            invoke()
        if manager is not None:
            manager.cache_hits = manager.cache_misses = manager.eviction_count = 0
        if adapter is not None:
            adapter.scheduler.io_wait_seconds = 0.0
            adapter.scheduler.scheduling_overhead_seconds = 0.0
            adapter.scheduler.missed_deadlines = 0
        bytes_read_before = adapter.storage.stats.bytes_read if adapter is not None else 0

        durations, ttfts, throughputs, outputs = [], [], [], []
        kv_history = []
        for _ in range(config["repeats"]):
            started = time.perf_counter()
            if engine is not None:
                samples = []
                value = engine.generate_ids(input_ids, config["max_new_tokens"],
                    on_token=(lambda token_id, count, elapsed, first: samples.append({
                        "token": count,
                        "logical_bytes": adapter.kv_cache.logical_bytes if adapter.kv_cache else 0,
                        "resident_bytes": adapter.kv_cache.resident_bytes if adapter.kv_cache else 0,
                        "offloaded_bytes": adapter.kv_cache.offloaded_bytes if adapter.kv_cache else 0}))
                        if adapter.kv_cache is not None else None)
                kv_history = samples
            else:
                value = invoke()
            if config["implementation"] == "standard-pytorch":
                ids, ttft, elapsed = value
                durations.append(elapsed)
                ttfts.append(ttft)
                throughputs.append(config["max_new_tokens"] / max(elapsed - ttft, 1e-12))
                outputs.append(ids[0].tolist())
            else:
                ids, metrics = value
                elapsed = time.perf_counter() - started
                durations.append(elapsed)
                ttfts.append(metrics.time_to_first_token)
                throughputs.append(metrics.tokens_per_second)
                outputs.append(ids[0].detach().cpu().tolist())

        device_metrics = DeviceBackend(device).memory()
        kv = adapter.kv_cache if adapter is not None else None
        hits = manager.cache_hits if manager is not None else None
        misses = manager.cache_misses if manager is not None else None
        quant_records = list(adapter.quantization._metadata.values()) if adapter is not None else []
        quant_errors = [float(item.get("reconstruction_error", 0.0)) for item in quant_records]
        original_quant_bytes = sum(int(item.get("original_bytes", 0)) for item in quant_records)
        stored_quant_bytes = sum(int(item.get("compressed_bytes", 0)) for item in quant_records)
        result = {
            **config,
            "budget_bytes": manager.budget_bytes if manager is not None else config["budget_bytes"],
            "model_load_seconds": load_seconds,
            "sequence_length": int(input_ids.shape[1]) + config["max_new_tokens"],
            "workload": "autoregressive-greedy",
            "batch_size": 1,
            "policy": config.get("engine_config", {}).get("policy", config.get("policy", "standard")),
            "prefetch": bool(adapter is not None and adapter._prefetcher.enabled),
            "predictive_scheduling": bool(adapter is not None and adapter.scheduler.enabled),
            "budget_mode": "adaptive" if config.get("engine_config", {}).get("dynamic_budget") else "fixed",
            "throughput_per_second": 1.0 / statistics.mean(durations),
            "latency_samples_seconds": durations,
            "end_to_end_latency_seconds": load_seconds + statistics.mean(durations),
            "latency_seconds": statistics.mean(durations),
            "latency_stddev_seconds": statistics.pstdev(durations) if len(durations) > 1 else 0.0,
            "time_to_first_token": statistics.mean(ttfts),
            "tokens_per_second": statistics.mean(throughputs),
            "peak_rss_bytes": sampler.peak,
            "peak_managed_bytes": max(sampler.managed_peak, manager.peak_managed_bytes if manager is not None else 0),
            "cache_hit_rate": hits / (hits + misses) if hits is not None and misses is not None and hits + misses else None,
            "cache_hits": hits, "cache_misses": misses,
            "eviction_count": manager.eviction_count if manager is not None else 0,
            "logical_bytes_read": adapter.storage.stats.bytes_read - bytes_read_before if adapter is not None else 0,
            "io_wait_seconds": adapter.scheduler.io_wait_seconds if adapter is not None else 0.0,
            "scheduling_overhead_seconds": adapter.scheduler.scheduling_overhead_seconds if adapter is not None else 0.0,
            "missed_deadlines": adapter.scheduler.missed_deadlines if adapter is not None else 0,
            "kv_logical_bytes": kv.logical_bytes if kv is not None else 0,
            "kv_resident_bytes": kv.resident_bytes if kv is not None else 0,
            "kv_offloaded_bytes": kv.offloaded_bytes if kv is not None else 0,
            "quantization_mean_reconstruction_error": statistics.mean(quant_errors) if quant_errors else (0.0 if config.get("quantization") == "fp32" else None),
            "reconstruction_error": statistics.mean(quant_errors) if quant_errors else (0.0 if config.get("quantization") == "fp32" else None),
            "quantized_tensor_count": len(quant_errors),
            "original_bytes": original_quant_bytes,
            "compressed_bytes": stored_quant_bytes,
            "compression_ratio": original_quant_bytes / stored_quant_bytes if stored_quant_bytes else None,
            "kv_history": kv_history,
            "device_allocated_bytes": device_metrics.allocated_bytes,
            "device_driver_allocated_bytes": device_metrics.driver_allocated_bytes,
            "device_recommended_max_bytes": device_metrics.recommended_max_bytes,
            "device_peak_allocated_bytes": sampler.device_peak_allocated,
            "device_peak_driver_allocated_bytes": sampler.device_peak_driver,
            "system_available_bytes": psutil.virtual_memory().available,
            "budget_history": engine.metrics_snapshot()["performance"].get("budget_history", []) if engine is not None else [],
            "outputs": outputs,
        }
        output.put(result)
    except Exception as exc:
        output.put({**config, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        if engine is not None:
            engine.close()
        if sampler._thread.is_alive():
            sampler.stop()


def _legacy_worker(checkout, config, checkpoint):
    """Run the real v0.1.0 GPT2Adapter from a temporary git archive."""
    script = r'''import json,sys,time,statistics,tempfile,threading,psutil,torch
from pathlib import Path
c=json.loads(sys.argv[1]); torch.set_num_threads(1)
peak=[0]; end=threading.Event()
def sample():
 p=psutil.Process()
 while not end.is_set():
  try: peak[0]=max(peak[0],p.memory_info().rss)
  except psutil.Error: return
  time.sleep(.001)
t=threading.Thread(target=sample,daemon=True); t.start(); started=time.perf_counter()
from transformers import AutoConfig
from memflow.gpt2 import GPT2Adapter
from memflow.storage import TensorStorage
cfg=AutoConfig.from_pretrained(c['checkpoint'],local_files_only=True)
with tempfile.TemporaryDirectory(prefix='memflow-v010-') as d:
 a=GPT2Adapter(cfg,Path(c['checkpoint'])/'model.safetensors',TensorStorage(d),c['budget_bytes'],c['policy'],0)
 load=time.perf_counter()-started; ids=torch.tensor([c['input_ids']],dtype=torch.long)
 for _ in range(c['warmups']): a.generate(ids,c['max_new_tokens'])
 a.memory_manager.cache_hits=a.memory_manager.cache_misses=a.memory_manager.eviction_count=0
 times=[]; first=[]; rates=[]; outputs=[]
 for _ in range(c['repeats']):
  s=time.perf_counter(); out,m=a.generate(ids,c['max_new_tokens']); times.append(time.perf_counter()-s); first.append(m.time_to_first_token); rates.append(m.tokens_per_second); outputs.append(out[0].tolist())
 result={'model_load_seconds':load,'sequence_length':ids.shape[1]+c['max_new_tokens'],'workload':'autoregressive-greedy','batch_size':1,'throughput_per_second':1.0/statistics.mean(times),'latency_samples_seconds':times,'latency_seconds':statistics.mean(times),'latency_stddev_seconds':statistics.pstdev(times) if len(times)>1 else 0.0,'end_to_end_latency_seconds':load+statistics.mean(times),'time_to_first_token':statistics.mean(first),'tokens_per_second':statistics.mean(rates),'peak_rss_bytes':peak[0],'peak_managed_bytes':a.memory_manager.peak_managed_bytes,'cache_hit_rate':a.memory_manager.cache_hits/(a.memory_manager.cache_hits+a.memory_manager.cache_misses) if a.memory_manager.cache_hits+a.memory_manager.cache_misses else None,'cache_hits':a.memory_manager.cache_hits,'cache_misses':a.memory_manager.cache_misses,'eviction_count':a.memory_manager.eviction_count,'logical_bytes_read':a.storage.stats.bytes_read,'io_wait_seconds':a._prefetcher.stats.waiting_seconds,'scheduling_overhead_seconds':0.0,'missed_deadlines':0,'kv_logical_bytes':0,'kv_resident_bytes':0,'kv_offloaded_bytes':0,'quantization_mean_reconstruction_error':None,'reconstruction_error':None,'quantized_tensor_count':0,'device_allocated_bytes':None,'device_driver_allocated_bytes':None,'device_peak_allocated_bytes':None,'device_peak_driver_allocated_bytes':None,'budget_history':[],'kv_history':[],'outputs':outputs}
 a.close()
end.set(); t.join(); print(json.dumps(result))'''
    payload = {**config, "checkpoint": str(checkpoint)}
    completed = subprocess.run([sys.executable, "-c", script, json.dumps(payload)], cwd=checkout,
                               text=True, capture_output=True, check=False)
    if completed.returncode:
        return {**config, "error": completed.stderr.strip()[-2000:] or f"v0.1 process exited {completed.returncode}"}
    try:
        return {**config, **json.loads(completed.stdout.splitlines()[-1])}
    except (ValueError, IndexError) as exc:
        return {**config, "error": f"invalid v0.1 worker output: {exc}; {completed.stderr[-1000:]}"}


def run_release_benchmarks(args):
    """Measure release comparisons and ablations with isolated processes."""
    try:
        from transformers import GPT2Config, GPT2LMHeadModel
    except ImportError as exc:
        raise RuntimeError("release benchmarks need the GPT-2 extras: pip install -e '.[gpt2,benchmark]'") from exc
    from .config import EngineConfig
    import io
    import tarfile

    with tempfile.TemporaryDirectory(prefix="memflow-release-suite-") as temp:
        root = Path(temp)
        checkpoint = root / "checkpoint"
        checkpoint.mkdir()
        torch.manual_seed(args.seed)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=64, n_positions=128, n_ctx=128,
                                           n_embd=32, n_layer=2, n_head=4,
                                           bos_token_id=1, eos_token_id=2))
        model.save_pretrained(checkpoint, safe_serialization=True)
        del model
        legacy_root = root / "v010"
        legacy_root.mkdir()
        with tarfile.open(fileobj=io.BytesIO(subprocess.check_output(["git", "archive", "--format=tar", args.historical_tag])), mode="r:") as archive:
            members = archive.getmembers()
            if any(Path(member.name).is_absolute() or ".." in Path(member.name).parts for member in members):
                raise ValueError("historical Git archive contains an unsafe path")
            archive.extractall(legacy_root, members=members)

        base = {"model_size": "gpt2-tiny", "budget_bytes": args.budget_bytes,
                "batch_size": 1, "warmups": args.warmups, "repeats": args.repeats,
                "seed": args.seed, "input_ids": list(range(1, args.prompt_tokens + 1)),
                "max_new_tokens": args.new_tokens, "device": "cpu", "quantization": "fp32"}
        cases = []

        def add(case_id, implementation, version, config=None, **metadata):
            options = config or {}
            cases.append({**base, "case_id": case_id, "implementation": implementation,
                          "version": version, "profile": metadata.get("profile", "custom"),
                          "run_count": args.repeats,
                          "budget_bytes": options.get("budget_bytes", args.budget_bytes),
                          "device": options.get("device", "cpu"),
                          "policy": options.get("policy", "standard" if implementation == "standard-pytorch" else "fifo"),
                          "quantization": options.get("quantization", "fp32"),
                          "prefetch": options.get("prefetch_enabled", False),
                          "predictive_scheduling": options.get("predictive_scheduling", False),
                          "budget_mode": "adaptive" if options.get("dynamic_budget") else "fixed",
                          **metadata, "engine_config": options})

        add("matched-standard", "standard-pytorch", "standard-pytorch", comparison_group="version-match")
        add("matched-v010", "v0.1.0", "v0.1.0", comparison_group="version-match", policy="fifo")
        add("matched-v020", "memflow-v0.2.0", "v0.2.0",
            EngineConfig.for_profile("custom", budget_bytes=args.budget_bytes, policy="fifo").to_dict(),
            comparison_group="version-match")

        for profile in ("balanced", "memory-saving", "low-latency"):
            add(f"profile-{profile}", "memflow-v0.2.0", "v0.2.0",
                EngineConfig.for_profile(profile).to_dict(), profile=profile)
        for label, overrides in (
            ("reactive", {"predictive_scheduling": False, "prefetch_enabled": False, "prefetch_depth": 0, "scheduling_lookahead": 0}),
            ("predictive-no-prefetch", {"predictive_scheduling": True, "prefetch_enabled": False, "prefetch_depth": 0, "scheduling_lookahead": 2}),
            ("predictive-prefetch", {"predictive_scheduling": True, "prefetch_enabled": True, "prefetch_depth": 2, "scheduling_lookahead": 2}),
            ("fixed-budget", {"budget_bytes": args.budget_bytes, "dynamic_budget": False}),
            ("adaptive-budget", {"budget_bytes": args.budget_bytes, "dynamic_budget": True,
                                  "min_budget_bytes": max(1, args.budget_bytes // 2),
                                  "max_budget_bytes": args.budget_bytes * 2,
                                  "budget_cooldown_seconds": 0.0}),
            ("kv-disabled", {"kv_cache": False}), ("kv-enabled", {"kv_cache": True}),
        ):
            add(label, "memflow-v0.2.0", "v0.2.0",
                EngineConfig.for_profile("custom", budget_bytes=args.budget_bytes).updated(overrides).to_dict(),
                profile="custom", ablation=label)

        for quantization in ("fp32", "fp16", "int8"):
            add(f"storage-{quantization}", "memflow-v0.2.0", "v0.2.0",
                EngineConfig.for_profile("custom", budget_bytes=args.budget_bytes).updated(
                    {"quantization": quantization, "quantization_enabled": quantization != "fp32"}).to_dict(),
                quantization=quantization, profile="custom")

        for length in args.kv_lengths:
            case = {**base, "case_id": f"kv-growth-{length}", "implementation": "memflow-v0.2.0",
                    "version": "v0.2.0", "profile": "custom", "kv_sequence_target": length,
                    "max_new_tokens": length - args.prompt_tokens}
            case["engine_config"] = EngineConfig.for_profile("custom", budget_bytes=args.budget_bytes).updated(
                {"kv_cache": True, "kv_block_size": args.kv_block_size}).to_dict()
            cases.append(case)

        cases.extend([
            {**base, "case_id": "device-cpu-standard", "implementation": "standard-pytorch", "version": "standard-pytorch", "profile": "custom"},
            {**base, "case_id": "device-cpu-v020", "implementation": "memflow-v0.2.0", "version": "v0.2.0", "profile": "balanced", "engine_config": EngineConfig.for_profile("balanced").to_dict()},
        ])
        if args.include_mps:
            cases.extend([
                {**base, "case_id": "device-mps-standard", "implementation": "standard-pytorch", "version": "standard-pytorch", "profile": "custom", "device": "mps"},
                {**base, "case_id": "device-mps-v020", "implementation": "memflow-v0.2.0", "version": "v0.2.0", "profile": "balanced", "device": "mps", "engine_config": EngineConfig.for_profile("balanced", device="mps").to_dict()},
            ])

        results = []
        for case in cases:
            if case["implementation"] == "v0.1.0":
                result = _legacy_worker(legacy_root, case, checkpoint)
            else:
                context = mp.get_context("spawn")
                queue = context.Queue()
                process = context.Process(target=_release_worker, args=(case, str(checkpoint), queue))
                process.start()
                result = queue.get()
                process.join()
                queue.close()
            results.append(result)

        reference_row = next((row for row in results
                              if row.get("case_id") == "matched-standard" and row.get("outputs")), None)
        reference = reference_row["outputs"][-1] if reference_row else None
        for row in results:
            output_rows = row.pop("outputs", None)
            output = output_rows[-1] if output_rows else None
            same_workload = (reference_row is not None and
                             row.get("max_new_tokens") == reference_row.get("max_new_tokens") and
                             row.get("input_ids") == reference_row.get("input_ids"))
            if reference is not None and output is not None and same_workload:
                expected = reference
                length = min(len(expected), len(output))
                row["output_token_mismatches"] = sum(a != b for a, b in zip(expected[:length], output[:length])) + abs(len(expected) - len(output))
                row["output_token_agreement"] = 1.0 - row["output_token_mismatches"] / max(len(expected), len(output), 1)
            else:
                row["output_token_mismatches"] = None
                row["output_token_agreement"] = None
        current_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        tag_commit = subprocess.check_output(["git", "rev-parse", f"{args.historical_tag}^{{commit}}"], text=True).strip()
        return {"environment": _environment(), "suite": "release-v0.2.0", "version": "0.2.0",
                "run_date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "current_git_commit": current_commit, "working_tree_changes_present": True,
                "historical_tag_commit": tag_commit,
                "historical_tag": args.historical_tag, "warmups": args.warmups,
                "repeats": args.repeats, "results": results,
                "limitations": ["Logical file-read counters are not physical SSD measurements.",
                                "MPS is attempted only when requested and available.",
                                "Synthetic GPT-2 checkpoint uses random weights; results compare runtime mechanics, not model quality."]}


def _write_release(payload, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(payload, indent=2) + "\n")
    rows = payload["results"]
    fields = sorted({key for row in rows for key in row})
    with (output_dir / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    try:
        import matplotlib.pyplot as plt
        valid = [row for row in rows if not row.get("error") and row.get("latency_seconds") is not None]
        labels = [row["case_id"] for row in valid]
        for name, key, ylabel in (("latency.png", "latency_seconds", "Generation latency (s)"),
                                  ("throughput.png", "tokens_per_second", "Tokens / second"),
                                  ("peak-memory.png", "peak_rss_bytes", "Peak process RSS (bytes)"),
                                  ("managed-memory.png", "peak_managed_bytes", "Peak managed bytes")):
            plt.figure(figsize=(max(10, len(valid) * .45), 5))
            plt.bar(range(len(valid)), [row.get(key) or 0 for row in valid])
            plt.xticks(range(len(valid)), labels, rotation=75, ha="right", fontsize=8)
            plt.ylabel(ylabel); plt.tight_layout(); plt.savefig(output_dir / name); plt.close()
        points = [row for row in valid if row.get("peak_managed_bytes") is not None and row.get("tokens_per_second") is not None]
        plt.figure(figsize=(8, 5))
        for row in points:
            plt.scatter(row["peak_managed_bytes"], row["tokens_per_second"], label=row["case_id"])
        plt.xlabel("Peak managed bytes"); plt.ylabel("Tokens / second"); plt.legend(fontsize=6); plt.tight_layout()
        plt.savefig(output_dir / "memory-throughput.png"); plt.close()
    except ImportError:
        (output_dir / "charts-unavailable.txt").write_text("Install matplotlib to generate charts.\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["core", "release"], default="core")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark-results"))
    parser.add_argument("--model-size", choices=["tiny", "small", "base"], default="tiny")
    parser.add_argument("--budget-bytes", type=int, default=64 * 1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prefetch-depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--historical-tag", default="v0.1.0")
    parser.add_argument("--prompt-tokens", type=int, default=8)
    parser.add_argument("--new-tokens", type=int, default=8)
    parser.add_argument("--kv-lengths", type=int, nargs="+", default=[16, 32, 64])
    parser.add_argument("--kv-block-size", type=int, default=16)
    parser.add_argument("--include-mps", action="store_true")
    args = parser.parse_args()
    if args.suite == "release":
        if args.prompt_tokens < 1 or args.new_tokens < 1 or not args.kv_lengths or min(args.kv_lengths) <= args.prompt_tokens or max(args.kv_lengths) > 128:
            parser.error("prompt/new token counts must be positive; KV sequence lengths must exceed prompt length and be <= 128")
        _write_release(run_release_benchmarks(args), args.output_dir)
    else:
        _write_results(run_benchmarks(args), args.output_dir)
    print(f"Wrote benchmark results to {args.output_dir}")


if __name__ == "__main__":
    main()
