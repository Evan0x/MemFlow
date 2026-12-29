"""Reproducible MemFlow performance benchmarking suite."""

import argparse
import csv
import json
import multiprocessing as mp
import os
import platform
import statistics
import tempfile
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
    return {"python": platform.python_version(), "pytorch": torch.__version__, "os": platform.platform(),
            "machine": platform.machine(), "cpu": platform.processor(), "logical_cpus": os.cpu_count(),
            "memory_bytes": psutil.virtual_memory().total}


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark-results"))
    parser.add_argument("--model-size", choices=["tiny", "small", "base"], default="tiny")
    parser.add_argument("--budget-bytes", type=int, default=64 * 1024)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--prefetch-depth", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args(); _write_results(run_benchmarks(args), args.output_dir)
    print(f"Wrote benchmark results to {args.output_dir}")


if __name__ == "__main__":
    main()
