"""Manual, isolated CPU/MPS comparison using identical sequential-model inputs."""

import json
import multiprocessing as mp
import statistics
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .benchmark import _environment, _model, _RSSSampler
from .device import mps_available
from .layer_executor import LayerExecutor
from .storage import TensorStorage


def _measure(device, options, queue):
    try:
        torch.set_num_threads(1)
        torch.manual_seed(options["seed"])
        model = _model(options["model_size"]).eval()
        width = next(layer for layer in model if isinstance(layer, nn.Linear)).in_features
        inputs = torch.randn(options["batch_size"], width)
        with tempfile.TemporaryDirectory(prefix="memflow-device-compare-") as directory:
            executor = LayerExecutor(model, TensorStorage(directory), options["budget_bytes"],
                                     options["policy"], device=device)
            del model
            sampler = _RSSSampler()
            try:
                executor.configure_prefetch(options["prefetch_depth"], options["prefetch_depth"] > 0)
                for _ in range(options["warmups"]):
                    executor(inputs)
                sampler.start()
                timings = []
                for _ in range(options["repeats"]):
                    started = time.perf_counter()
                    output = executor(inputs)
                    executor.backend.synchronize()
                    timings.append(time.perf_counter() - started)
                sampler.stop()
                queue.put({"device": device, "latency_seconds": statistics.mean(timings),
                           "latency_stddev_seconds": statistics.pstdev(timings),
                           "peak_rss_bytes": sampler.peak,
                           "peak_managed_bytes": executor.memory_manager.peak_managed_bytes,
                           "mps_memory": asdict(executor.backend.memory()),
                           "output": output.detach().cpu().tolist()})
            finally:
                if sampler._thread.is_alive():
                    sampler.stop()
                executor.close()
    except Exception as exc:
        queue.put({"device": device, "error": f"{type(exc).__name__}: {exc}"})


def compare_devices(model_size="tiny", budget_bytes=1024 * 1024, batch_size=8,
                    warmups=2, repeats=5, seed=1234, policy="fifo", prefetch_depth=0):
    """Return actual measurements; skip MPS explicitly when it is unavailable."""
    if repeats < 1 or warmups < 0 or batch_size < 1 or prefetch_depth < 0:
        raise ValueError("repeats and batch_size must be positive; warmups and prefetch depth nonnegative")
    options = dict(model_size=model_size, budget_bytes=budget_bytes, batch_size=batch_size,
                   warmups=warmups, repeats=repeats, seed=seed, policy=policy,
                   prefetch_depth=prefetch_depth)
    measurements = []
    for device in ("cpu", "mps"):
        if device == "mps" and not mps_available():
            measurements.append({"device": "mps", "available": False, "reason": "PyTorch MPS unavailable"})
            continue
        context = mp.get_context("spawn")
        queue = context.Queue()
        process = context.Process(target=_measure, args=(device, options, queue))
        process.start()
        measurements.append(queue.get())
        process.join()
        queue.close()
    cpu, mps = measurements
    difference = None
    if "output" in cpu and "output" in mps:
        difference = max(abs(a - b) for row_a, row_b in zip(cpu["output"], mps["output"])
                         for a, b in zip(row_a, row_b))
    for item in measurements:
        item.pop("output", None)
    return {"recorded_at": time.time(), "environment": _environment() | {"mps_available": mps_available()},
            "settings": options, "measurements": measurements,
            "max_absolute_output_difference": difference,
            "notes": "Separate processes; synchronized execution; sampled RSS. CPU and MPS use shared physical memory on Apple Silicon."}


def write_comparison(result, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n")
