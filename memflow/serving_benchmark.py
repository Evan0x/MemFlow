"""Bounded, local load benchmark for MemFlow's real request scheduler."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import statistics
import threading
import time
from pathlib import Path

import psutil
import torch

from .batching import ContinuousBatchingEngine
from .config import EngineConfig
from .engine import MemFlowEngine
from .request_manager import InferenceRequest, RequestManager


def _percentile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int((len(ordered) - 1) * fraction + 0.5)))]


def _model_path(model):
    candidates = [Path(model), Path("models") / model, Path("models") / model.split("/")[-1]]
    for candidate in candidates:
        if candidate.is_dir() and (candidate / "config.json").is_file():
            return candidate.resolve()
    raise FileNotFoundError(f"local checkpoint not found: {model}; pass a local checkpoint directory")


def _workload_ids(tokenizer, count, prompt_tokens, prefix_mode, seed):
    base = tokenizer("MemFlow local serving benchmark prompt with repeatable context", add_special_tokens=False)["input_ids"]
    if not base:
        base = [1]
    rows = []
    for index in range(count):
        if prefix_mode == "repeated":
            row = (base * ((prompt_tokens + len(base) - 1) // len(base)))[:prompt_tokens]
        else:
            row = [int((seed + index * 37 + position * 19) % max(2, tokenizer.vocab_size - 1)) + 1
                   for position in range(prompt_tokens)]
        rows.append(row)
    return rows


def _run_case(*, case, checkpoint, args):
    """Run one case in this process; engine/session/request APIs are production code."""
    from transformers import AutoTokenizer

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    mode = case["batch_mode"]
    prefix_enabled = case["prefix_cache"]
    config = EngineConfig.for_profile("custom", budget_bytes=args.serving_budget_bytes,
        kv_budget_bytes=args.kv_budget_bytes, kv_cache=True, kv_block_size=16,
        prefix_cache_enabled=prefix_enabled, prefix_cache_capacity_bytes=args.prefix_cache_bytes,
        device="cpu", policy="fifo")
    engine = MemFlowEngine(config)
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    engine.initialize(str(checkpoint), tokenizer=tokenizer, local_files_only=True)
    rows = _workload_ids(tokenizer, args.requests, case["prompt_tokens"], case["prefix_mode"], args.seed)
    token_times = {}
    output_token_ids = {}

    def create_session(request, manager):
        started = time.perf_counter()
        token_times[request.request_id] = []
        output_token_ids[request.request_id] = []
        decoded = []

        def on_token(token_id, count, _elapsed, first):
            now = time.perf_counter()
            token_times[request.request_id].append(now)
            output_token_ids[request.request_id].append(token_id)
            decoded.append(token_id)
            if count == 1:
                manager.first_token(request.request_id, at=request.timestamps.get("started_at", time.time()) + first)
            manager.update_output(request.request_id,
                text=tokenizer.decode(decoded, skip_special_tokens=True), generated_tokens=count)

        session = engine.create_session(torch.tensor([request.input_tokens], dtype=torch.long),
            request.generation_parameters["max_new_tokens"], temperature=1.0, top_p=1.0,
            seed=args.seed + len(token_times), session_id=request.request_id,
            stop_event=request.cancel_event, on_token=on_token)
        request.timestamps.setdefault("benchmark_session_created_at", time.time())
        return session

    manager = RequestManager(lambda request, _: None, session_factory=create_session,
        max_concurrent_sessions=case["concurrency"], max_queue_capacity=max(args.requests + 4, 8),
        max_records=max(args.requests + 8, 32), batch_mode=mode,
        scheduling_policy=case["scheduling_policy"], max_wait_seconds=60.0)
    batcher = ContinuousBatchingEngine(engine, mode=mode,
        max_batch_size=case["concurrency"], token_budget=args.batch_token_budget,
        prefill_token_budget=args.batch_token_budget, decode_token_budget=args.batch_token_budget)
    manager.batch_engine = batcher

    # Warm-up with the same public request/session path, then clear counters.
    try:
        for warmup_index in range(args.warmups):
            warmup = InferenceRequest("local-gpt2", rows[0], {"max_new_tokens": args.new_tokens,
                "runtime": {"budget_bytes": args.serving_budget_bytes}},
                                      request_id=f"warmup-{warmup_index}")
            manager.submit(warmup)
            _wait_terminal(manager, [warmup.request_id], 120)
        while manager.has_requests:
            time.sleep(.005)
        if engine.adapter.kv_cache:
            engine.adapter.kv_cache.clear()
        if engine.prefix_cache:
            engine.clear_prefix_cache()
        batcher.iterations = batcher.prefill_batches = batcher.decode_batches = 0
        batcher.model_forward_calls = batcher.batched_forward_calls = 0
        batcher.total_generated_tokens = batcher.active_seconds = batcher.scheduling_overhead_seconds = 0
        batcher.useful_query_tokens = batcher.padded_query_tokens = 0
        batcher.useful_context_slots = batcher.padded_context_slots = 0
        batcher.peak_batch_size = 0
        memory_manager = engine.adapter.memory_manager
        memory_manager.peak_managed_bytes = memory_manager.current_managed_bytes

        p = psutil.Process()
        peak_rss = [p.memory_info().rss]
        pool = memory_manager.kv_pool
        peak_managed_resident = [memory_manager.current_managed_bytes +
            (pool.resident_bytes if pool else 0) + memory_manager.reserved_bytes]
        sampling = threading.Event()

        def sample_rss():
            while not sampling.wait(.01):
                try:
                    peak_rss[0] = max(peak_rss[0], p.memory_info().rss)
                    active_pool = memory_manager.kv_pool
                    managed = (memory_manager.current_managed_bytes +
                               (active_pool.resident_bytes if active_pool else 0) +
                               memory_manager.reserved_bytes)
                    peak_managed_resident[0] = max(peak_managed_resident[0], managed)
                except psutil.Error:
                    return

        sampler = threading.Thread(target=sample_rss, daemon=True)
        sampler.start()
        start = time.perf_counter()
        request_objects = []
        interval = (1 / case["arrival_rate"] if case.get("arrival_rate") else 0)
        next_submit = time.perf_counter()
        for index in range(args.requests):
            if interval:
                delay = next_submit - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            request = InferenceRequest("local-gpt2", rows[index % len(rows)],
                {"max_new_tokens": case["generation_tokens"],
                 "runtime": {"budget_bytes": args.serving_budget_bytes}}, prompt="<tokenized local workload>")
            request_objects.append(request)
            try:
                manager.submit(request)
            except (OverflowError, ValueError, MemoryError) as exc:
                request.error = str(exc)
                request.state = request.state.FAILED
            next_submit += interval
        _wait_terminal(manager, [item.request_id for item in request_objects], args.timeout_seconds)
        finish = time.perf_counter()
        sampling.set()
        sampler.join(timeout=1)
        elapsed = finish - start

        completed = [item for item in request_objects if item.state.value == "Completed"]
        failed = [item for item in request_objects if item.state.value == "Failed"]
        cancelled = [item for item in request_objects if item.state.value == "Cancelled"]
        latencies = [item.metrics()["end_to_end_seconds"] for item in completed]
        waits = [item.metrics()["waiting_seconds"] for item in completed]
        ttfts = [item.metrics()["time_to_first_token_seconds"] for item in completed
                 if item.metrics()["time_to_first_token_seconds"] is not None]
        inter_token = [b - a for item in completed for a, b in zip(token_times.get(item.request_id, ()), token_times.get(item.request_id, ())[1:])]
        generated = sum(item.generated_tokens for item in completed)
        concurrent_peak = 0
        # Manager history contains actual request states; timestamp overlap provides achieved concurrency.
        intervals = [(item.timestamps.get("started_at"), item.timestamps.get("completed_at")) for item in completed]
        points = [(stamp, delta) for begin, end in intervals if begin is not None and end is not None
                  for stamp, delta in ((begin, 1), (end, -1))]
        active = 0
        for _, delta in sorted(points, key=lambda value: (value[0], value[1])):
            active += delta
            concurrent_peak = max(concurrent_peak, active)
        kv_pool = engine.adapter.memory_manager.kv_pool.snapshot() if engine.adapter.memory_manager.kv_pool else {}
        memory = engine.memory_snapshot() or {}
        reused = sum(int(item.session_metrics.get("prefix_reused_tokens", 0))
                     for item in request_objects if item.session_metrics)
        batch = batcher.snapshot()
        row = {**case, "model_id": f"local:{checkpoint.name}", "checkpoint": str(checkpoint),
            "requests": args.requests, "warmups": args.warmups, "repeats": args.repeats,
            "prompt_tokens": case["prompt_tokens"], "generation_tokens": case["generation_tokens"],
            "completed_requests": len(completed), "failed_requests": len(failed),
            "cancelled_requests": len(cancelled), "resource_exhaustion": sum("capacity" in (item.error or "").lower() or "memory" in (item.error or "").lower() for item in failed),
            "achieved_concurrency": concurrent_peak, "duration_seconds": elapsed,
            "aggregate_tokens_per_second": generated / elapsed if elapsed else None,
            "requests_per_second": len(completed) / elapsed if elapsed else None,
            "time_to_first_token_p50_seconds": _percentile(ttfts, .50),
            "inter_token_latency_mean_seconds": statistics.mean(inter_token) if inter_token else None,
            "latency_samples_seconds": latencies,
            "ttft_samples_seconds": ttfts,
            "queue_wait_samples_seconds": waits,
            "inter_token_latency_samples_seconds": inter_token,
            "latency_mean_seconds": statistics.mean(latencies) if latencies else None,
            "latency_median_seconds": statistics.median(latencies) if latencies else None,
            "latency_stddev_seconds": statistics.stdev(latencies) if len(latencies) > 1 else 0.0 if latencies else None,
            "ttft_mean_seconds": statistics.mean(ttfts) if ttfts else None,
            "ttft_median_seconds": statistics.median(ttfts) if ttfts else None,
            "ttft_stddev_seconds": statistics.stdev(ttfts) if len(ttfts) > 1 else 0.0 if ttfts else None,
            "queue_wait_median_seconds": statistics.median(waits) if waits else None,
            "queue_wait_stddev_seconds": statistics.stdev(waits) if len(waits) > 1 else 0.0 if waits else None,
            "inter_token_latency_median_seconds": statistics.median(inter_token) if inter_token else None,
            "inter_token_latency_stddev_seconds": statistics.stdev(inter_token) if len(inter_token) > 1 else 0.0 if inter_token else None,
            "end_to_end_latency_p50_seconds": _percentile(latencies, .50),
            "end_to_end_latency_p95_seconds": _percentile(latencies, .95),
            "end_to_end_latency_p99_seconds": _percentile(latencies, .99),
            "queue_wait_mean_seconds": statistics.mean(waits) if waits else None,
            "queue_wait_p50_seconds": _percentile(waits, .50),
            "peak_process_rss_bytes": peak_rss[0],
            "peak_managed_bytes": engine.adapter.memory_manager.peak_managed_bytes,
            "peak_managed_weight_bytes": engine.adapter.memory_manager.peak_managed_bytes,
            "peak_managed_resident_bytes": peak_managed_resident[0],
            "managed_resident_bytes": memory.get("managed_resident_bytes"),
            "managed_committed_bytes": memory.get("committed_bytes"),
            "managed_reserved_bytes": memory.get("in_flight_reservations_bytes"), "kv_pool": kv_pool,
            "kv_utilization": kv_pool.get("block_utilization"),
            "kv_fragmentation_bytes": kv_pool.get("internal_fragmentation_bytes"),
            "prefix_reused_tokens": reused,
            "prefix_hit_rate": (reused / sum(len(item.input_tokens) for item in completed)) if completed else None,
            "prefill_batches": batch["prefill_batches"], "decode_batches": batch["decode_batches"],
            "peak_batch_size": batch["peak_batch_size"], "batch_query_utilization": batch["query_utilization"],
            "batch_context_utilization": batch["context_utilization"],
            "batch_forward_calls": batch["batched_forward_calls"],
            "error_samples": [item.error for item in failed[:5]],
            "completion_outputs": [item.generated_text for item in completed[:5]],
            "completion_token_ids": [output_token_ids.get(item.request_id, []) for item in completed[:5]],
            "unsupported_comparisons": ["paged vs contiguous KV: only paged KV is implemented in v0.3.0",
                "multi-model: only one local checkpoint is available"],
        }
        return row
    finally:
        manager.close()
        engine.close()


def _run_multimodel_switch_case(args):
    """Exercise registered local GPT-2 models and their process-wide coordinator."""
    from transformers import AutoTokenizer
    from .api.models import available_models
    from .model_manager import GlobalMemoryCoordinator, ModelConfiguration, ModelManager, ModelRegistry

    descriptors, paths = available_models()
    model_ids = ["local:gpt2", "local:gpt2-tiny"]
    if any(model_id not in paths for model_id in model_ids):
        return {"case_id": "multimodel-switch", "status": "unsupported",
                "reason": "both models/gpt2 and models/gpt2-tiny must be complete local checkpoints",
                "registered_model_ids": sorted(paths)}
    registry = ModelRegistry([ModelConfiguration(model_id, "gpt2", paths[model_id],
        int(next(item["context_length"] for item in descriptors if item["id"] == model_id))) for model_id in model_ids])
    coordinator = GlobalMemoryCoordinator(args.serving_budget_bytes)

    def loader(config, runtime, quota, on_event):
        values = dict(runtime)
        values["budget_bytes"] = min(quota, int(values.get("budget_bytes", quota)))
        values["dynamic_budget"] = False
        values["min_budget_bytes"] = values["max_budget_bytes"] = values["budget_bytes"]
        if values.get("kv_budget_bytes"):
            values["kv_budget_bytes"] = min(values["kv_budget_bytes"], values["budget_bytes"])
        tokenizer = AutoTokenizer.from_pretrained(str(config.path), local_files_only=True)
        engine = MemFlowEngine(EngineConfig.from_mapping(values), on_event=on_event)
        engine.initialize(str(config.path), tokenizer=tokenizer, local_files_only=True)
        return engine

    model_manager = ModelManager(registry, coordinator, loader,
        lambda engine: ContinuousBatchingEngine(engine, mode="continuous", max_batch_size=1,
            token_budget=args.batch_token_budget), idle_timeout_seconds=300)
    runtime = EngineConfig.for_profile("custom", budget_bytes=args.serving_budget_bytes,
        kv_cache=True, kv_budget_bytes=args.kv_budget_bytes, device="cpu").to_dict()

    def create_session(request, request_manager):
        instance = model_manager.acquire(request.model_id, request.generation_parameters["runtime"])
        tokenizer = instance.engine._tokenizer
        generated = []

        def release():
            model_manager.release(instance)

        def on_token(token_id, count, _elapsed, _first):
            generated.append(token_id)
            if count == 1:
                request_manager.first_token(request.request_id)
            request_manager.update_output(request.request_id,
                text=tokenizer.decode(generated, skip_special_tokens=True), generated_tokens=count)

        try:
            return instance.engine.create_session(torch.tensor([request.input_tokens], dtype=torch.long),
                request.generation_parameters["max_new_tokens"], seed=request.generation_parameters.get("seed"),
                session_id=request.request_id, stop_event=request.cancel_event, on_token=on_token,
                on_close=release)
        except Exception:
            release()
            raise

    request_manager = RequestManager(lambda request, _: None, session_factory=create_session,
        max_concurrent_sessions=1, max_queue_capacity=8, max_records=32, batch_mode="continuous",
        scheduling_policy="fifo")
    request_manager.batch_engine_provider = model_manager.batch_engine

    def submit_and_wait(model_id, index, *, warmup=False):
        tokenizer = AutoTokenizer.from_pretrained(str(paths[model_id]), local_files_only=True)
        prompt_ids = tokenizer("Local model switching benchmark.", add_special_tokens=False)["input_ids"][:8]
        request = InferenceRequest(model_id, prompt_ids,
            {"max_new_tokens": 2, "seed": args.seed, "runtime": runtime},
            request_id=f"{'warmup-' if warmup else 'switch-'}{index}-{model_id.rsplit(':', 1)[1]}")
        submitted = time.perf_counter()
        request_manager.submit(request)
        _wait_terminal(request_manager, [request.request_id], args.timeout_seconds)
        completed_at = time.perf_counter()
        return request, (completed_at - submitted)

    try:
        # Warm each adapter, then unload both so measured loads are cold while
        # the OS file cache and tokenizer imports have been exercised.
        for index in range(args.warmups):
            for model_id in model_ids:
                submit_and_wait(model_id, index, warmup=True)
        for model_id in model_ids:
            model_manager.unload(model_id)

        process = psutil.Process()
        peak_rss = [process.memory_info().rss]
        sample_stop = threading.Event()

        def sample_rss():
            while not sample_stop.wait(.01):
                peak_rss[0] = max(peak_rss[0], process.memory_info().rss)

        sampler = threading.Thread(target=sample_rss, daemon=True)
        sampler.start()
        first_a, latency_a = submit_and_wait(model_ids[0], 1)
        first_b, latency_b = submit_and_wait(model_ids[1], 2)
        warm_a, latency_warm_a = submit_and_wait(model_ids[0], 3)
        sample_stop.set(); sampler.join(timeout=1)
        snapshot = model_manager.snapshot()
        loaded = snapshot["loaded_models"]
        allocation = snapshot["global_memory"]
        instance_by_model = {item["model_id"]: item for item in loaded.values()}
        managed_usage = sum(item["memory_usage_bytes"] for item in instance_by_model.values())
        return {"case_id": "multimodel-switch", "status": "measured", "batch_mode": "continuous",
            "scheduling_policy": "fifo", "model_ids": model_ids, "registered_model_count": len(snapshot["registered_models"]),
            "warmups_per_model": args.warmups, "repeats": 1,
            "cold_first_model_latency_seconds": latency_a,
            "cold_second_model_switch_latency_seconds": latency_b,
            "warm_switch_back_latency_seconds": latency_warm_a,
            "model_load_latency_seconds": {model_id: instance_by_model[model_id]["load_latency_seconds"] for model_id in model_ids},
            "model_memory_usage_bytes": {model_id: instance_by_model[model_id]["memory_usage_bytes"] for model_id in model_ids},
            "model_weight_resident_bytes": {model_id: instance_by_model[model_id]["weight_resident_bytes"] for model_id in model_ids},
            "model_kv_resident_bytes": {model_id: instance_by_model[model_id]["kv_resident_bytes"] for model_id in model_ids},
            "global_memory_total_bytes": allocation["total_bytes"],
            "global_memory_allocated_bytes": allocation["allocated_bytes"],
            "managed_memory_usage_bytes": managed_usage,
            "global_model_quotas": {model_id: allocation["models"][key]["quota_bytes"]
                                    for key, item in loaded.items() for model_id in [item["model_id"]]},
            "peak_process_rss_bytes": peak_rss[0],
            "managed_memory_is_separate_from_rss": True,
            "deterministic_repeat_output_match": first_a.generated_text == warm_a.generated_text,
            "request_states": [first_a.state.value, first_b.state.value, warm_a.state.value],
            "cross_model_routing_verified": [first_a.model_id, first_b.model_id, warm_a.model_id] == model_ids + [model_ids[0]],
            "failed_requests": sum(item.state.value == "Failed" for item in (first_a, first_b, warm_a)),
            "cancelled_requests": sum(item.state.value == "Cancelled" for item in (first_a, first_b, warm_a))}
    finally:
        request_manager.close()
        model_manager.close()


def _wait_terminal(manager, request_ids, timeout):
    deadline = time.monotonic() + timeout
    terminal = {"Completed", "Cancelled", "Failed"}
    while time.monotonic() < deadline:
        if all((item := manager.get(request_id)) is not None and item["state"] in terminal for request_id in request_ids):
            return
        time.sleep(.002)
    for request_id in request_ids:
        item = manager.get(request_id)
        if item and item["state"] not in terminal:
            manager.cancel(request_id)
    raise TimeoutError(f"inference load case exceeded {timeout} seconds")


def _distribution(values):
    values = [float(value) for value in values if value is not None]
    if not values:
        return {"count": 0, "mean": None, "median": None, "stddev": None,
                "p50": None, "p95": None, "p99": None}
    return {"count": len(values), "mean": statistics.mean(values),
            "median": statistics.median(values),
            "stddev": statistics.stdev(values) if len(values) > 1 else 0.0,
            "p50": _percentile(values, .50), "p95": _percentile(values, .95),
            "p99": _percentile(values, .99)}


def _summarize_cases(results):
    grouped = {}
    for row in results:
        grouped.setdefault((row.get("case_id"), row.get("status")), []).append(row)
    summaries = []
    for (case_id, status), rows in grouped.items():
        summary = {"case_id": case_id, "status": status, "repeat_count": len(rows)}
        for name in ("aggregate_tokens_per_second", "requests_per_second", "duration_seconds",
                     "peak_process_rss_bytes", "peak_managed_bytes", "peak_managed_weight_bytes",
                     "peak_managed_resident_bytes", "managed_memory_usage_bytes",
                     "global_memory_allocated_bytes",
                     "cold_first_model_latency_seconds", "cold_second_model_switch_latency_seconds",
                     "warm_switch_back_latency_seconds"):
            values = [float(row[name]) for row in rows if isinstance(row.get(name), (int, float))]
            if values:
                summary[f"{name}_mean"] = statistics.mean(values)
                summary[f"{name}_median"] = statistics.median(values)
                summary[f"{name}_stddev"] = statistics.stdev(values) if len(values) > 1 else 0.0
                if name.endswith("latency_seconds"):
                    for percentile in ("p50", "p95", "p99"):
                        summary[f"{name}_{percentile}"] = _percentile(values,
                            {"p50": .50, "p95": .95, "p99": .99}[percentile])
        for name, list_key in (("latency", "latency_samples_seconds"),
                               ("ttft", "ttft_samples_seconds"),
                               ("queue_wait", "queue_wait_samples_seconds"),
                               ("inter_token_latency", "inter_token_latency_samples_seconds")):
            values = [value for row in rows for value in row.get(list_key, [])]
            for metric, value in _distribution(values).items():
                summary[f"{name}_{metric}"] = value
        for name, metric_key in (("latency", "end_to_end_latency"),
                                 ("ttft", "time_to_first_token"),
                                 ("queue_wait", "queue_wait")):
            for percentile in ("p50", "p95", "p99"):
                values = [row.get(f"{metric_key}_{percentile}_seconds") for row in rows]
                distribution = _distribution(values)
                summary[f"repeat_{name}_{percentile}_mean_seconds"] = distribution["mean"]
                summary[f"repeat_{name}_{percentile}_median_seconds"] = distribution["median"]
                summary[f"repeat_{name}_{percentile}_stddev_seconds"] = distribution["stddev"]
        summaries.append(summary)
    return summaries


def _csv_flat_row(row):
    flattened = {}
    for key, value in row.items():
        if isinstance(value, dict) and all(not isinstance(item, (dict, list)) for item in value.values()):
            flattened.update({f"{key}.{name}": item for name, item in value.items()})
        elif not isinstance(value, (dict, list)):
            flattened[key] = value
    return flattened


def run_serving_benchmarks(args):
    if args.requests < 1 or args.requests > 256:
        raise ValueError("serving benchmark requests must be between 1 and 256")
    if args.warmups < 1 or args.repeats < 1:
        raise ValueError("serving benchmarks require at least one warm-up and one repeat")
    if args.new_tokens < 1 or args.prompt_tokens < 1:
        raise ValueError("prompt and generation token counts must be positive")
    if args.arrival_rate <= 0 or args.timeout_seconds <= 0:
        raise ValueError("arrival rate and timeout must be positive")
    if min(args.serving_budget_bytes, args.kv_budget_bytes, args.batch_token_budget) < 1:
        raise ValueError("serving memory and token budgets must be positive")
    checkpoint = _model_path(args.model)
    from transformers import AutoConfig, AutoTokenizer
    model_config = AutoConfig.from_pretrained(str(checkpoint), local_files_only=True)
    context = int(getattr(model_config, "n_positions", 1024))
    levels = [int(item) for item in args.concurrency_levels.split(",") if item]
    levels = [item for item in levels if item in {1, 2, 4, 8, 16}]
    if not levels:
        raise ValueError("--concurrency-levels must contain one of 1,2,4,8,16")
    cases = []
    # Each ablation pair keeps model, prompt lengths, output lengths, and
    # concurrency fixed while changing one requested serving dimension.
    for concurrency in levels:
        if concurrency > 8 and not args.include_16:
            continue
        cases.append({"case_id": f"continuous-fifo-c{concurrency}-repeated", "batch_mode": "continuous",
            "concurrency": concurrency, "scheduling_policy": "fifo", "prefix_cache": True,
            "prefix_mode": "repeated", "prompt_tokens": args.prompt_tokens, "generation_tokens": args.new_tokens,
            "arrival_rate": args.arrival_rate if args.load_mode == "rate" else None})
    base_concurrency = min(levels, key=lambda item: abs(item - min(4, max(levels))))
    for mode in ("sequential", "static"):
        cases.append({"case_id": f"{mode}-fifo-c{base_concurrency}-unique", "batch_mode": mode,
            "concurrency": base_concurrency, "scheduling_policy": "fifo", "prefix_cache": False,
            "prefix_mode": "unique", "prompt_tokens": args.prompt_tokens, "generation_tokens": args.new_tokens,
            "arrival_rate": None})
    cases.extend([
        {"case_id": f"continuous-fifo-unique-c{base_concurrency}", "batch_mode": "continuous",
         "concurrency": base_concurrency, "scheduling_policy": "fifo", "prefix_cache": False,
         "prefix_mode": "unique", "prompt_tokens": args.prompt_tokens, "generation_tokens": args.new_tokens,
         "arrival_rate": None},
        {"case_id": f"continuous-adaptive-unique-c{base_concurrency}", "batch_mode": "continuous",
         "concurrency": base_concurrency, "scheduling_policy": "adaptive", "prefix_cache": False,
         "prefix_mode": "unique", "prompt_tokens": args.prompt_tokens, "generation_tokens": args.new_tokens,
         "arrival_rate": None},
        {"case_id": f"continuous-no-prefix-c{base_concurrency}", "batch_mode": "continuous",
         "concurrency": base_concurrency, "scheduling_policy": "fifo", "prefix_cache": False,
         "prefix_mode": "repeated", "prompt_tokens": args.prompt_tokens, "generation_tokens": args.new_tokens,
         "arrival_rate": None},
        {"case_id": f"continuous-rate-{args.arrival_rate:g}rps-c{base_concurrency}", "batch_mode": "continuous",
         "concurrency": base_concurrency, "scheduling_policy": "fifo", "prefix_cache": False,
         "prefix_mode": "unique", "prompt_tokens": args.prompt_tokens, "generation_tokens": args.new_tokens,
         "arrival_rate": args.arrival_rate},
        {"case_id": f"continuous-long-unique-c{base_concurrency}", "batch_mode": "continuous",
         "concurrency": base_concurrency, "scheduling_policy": "fifo", "prefix_cache": False,
         "prefix_mode": "unique", "prompt_tokens": min(64, max(24, args.prompt_tokens * 2)),
         "generation_tokens": min(8, max(2, args.new_tokens * 2)), "arrival_rate": None},
    ])

    results = []
    for case in cases:
        if case["prompt_tokens"] + case["generation_tokens"] > context:
            results.append({**case, "status": "unsupported", "reason": f"prompt plus generation exceeds model context {context}"})
            continue
        try:
            measured = []
            for repeat in range(args.repeats):
                measured.append(_run_case(case={**case, "repeat_index": repeat + 1}, checkpoint=checkpoint, args=args))
            # Keep each repeat as a real result row; don't average away evidence.
            results.extend({**row, "status": "measured"} for row in measured)
        except (MemoryError, TimeoutError, RuntimeError, ValueError) as exc:
            results.append({**case, "status": "failed", "reason": f"{type(exc).__name__}: {exc}"})

    for repeat in range(args.repeats):
        row = _run_multimodel_switch_case(args)
        results.append({**row, "repeat_index": repeat + 1, "repeats": args.repeats,
                        "configured_repeats": args.repeats})

    try:
        import transformers
        from transformers import GPT2LMHeadModel
        reference_model = GPT2LMHeadModel.from_pretrained(str(checkpoint), local_files_only=True).eval()
        reference_case = next((row for row in results if row.get("status") == "measured" and row.get("completion_outputs")), None)
        reference = None
        if reference_case:
            ids = torch.tensor([_workload_ids(AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True), 1,
                                               reference_case["prompt_tokens"], reference_case["prefix_mode"], args.seed)[0]])
            for _ in range(reference_case["generation_tokens"]):
                with torch.no_grad():
                    token = reference_model(ids).logits[:, -1, :].argmax(dim=-1, keepdim=True)
                ids = torch.cat((ids, token), dim=1)
            reference = ids[0].tolist()[-reference_case["generation_tokens"]:]
        del reference_model
        numerical = {"reference": "Transformers GPT2LMHeadModel greedy FP32, local checkpoint, no external calls",
                     "transformers_version": transformers.__version__, "reference_token_ids": reference,
                     "comparison": "exact greedy token IDs", "match": None}
        # Output text decoding is not a token trace; token comparison is performed
        # below by re-running a one-request engine session to retain the IDs.
        if reference is not None:
            engine = MemFlowEngine(EngineConfig.for_profile("custom", budget_bytes=args.serving_budget_bytes,
                kv_cache=True, kv_budget_bytes=args.kv_budget_bytes, device="cpu"))
            try:
                tok = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
                prompt_ids = _workload_ids(tok, 1, reference_case["prompt_tokens"], reference_case["prefix_mode"], args.seed)[0]
                engine.initialize(str(checkpoint), tokenizer=tok, local_files_only=True)
                # Compare deterministic greedy decoding with the reference's
                # argmax loop; sampling seeds use a separate RNG contract.
                out, _ = engine.generate_ids(torch.tensor([prompt_ids]), reference_case["generation_tokens"])
                observed = out[0].tolist()[-reference_case["generation_tokens"]:]
                numerical.update({"observed_token_ids": observed, "match": observed == reference})
            finally:
                engine.close()
    except Exception as exc:
        numerical = {"reference": "Transformers GPT2LMHeadModel greedy FP32", "match": None,
                     "unavailable_reason": f"{type(exc).__name__}: {exc}"}

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_sha256 = _checkpoint_sha256(checkpoint)
    from .api.models import available_models
    model_descriptors, model_paths = available_models()
    registered_models = [{"model_id": descriptor["id"], "context_length": descriptor.get("context_length"),
                          "checkpoint_path": str(model_paths[descriptor["id"]]),
                          "checkpoint_sha256": _checkpoint_sha256(model_paths[descriptor["id"]])}
                         for descriptor in model_descriptors if descriptor.get("available") and
                         descriptor["id"] in model_paths]
    summaries = _summarize_cases(results)
    payload = {"schema_version": 2, "benchmark": "serving-load", "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "version": "0.3.0", "git_commit": _git_commit(), "source_tree_dirty": _git_dirty(),
        "checkpoint_sha256": checkpoint_sha256, "environment": _environment(args, checkpoint),
        "model": {"checkpoint": str(checkpoint), "architecture": "GPT-2", "context_length": context,
                  "hidden_size": getattr(model_config, "n_embd", None),
                  "layers": getattr(model_config, "n_layer", None), "heads": getattr(model_config, "n_head", None)},
        "registered_models": registered_models,
        "method": {"fixed_concurrency_levels": levels, "arrival_rate_per_second": args.arrival_rate,
                   "warmups_per_case": args.warmups, "repeats": args.repeats, "seed": args.seed,
                   "paginated_kv_comparison": "unsupported; only paged KV is implemented",
                   "multi_model_comparison": "local:gpt2 and local:gpt2-tiny via ModelRegistry, ModelManager, and GlobalMemoryCoordinator",
                   "v0.2.0_comparison": "not comparable: v0.2.0 has no RequestManager or ContinuousBatchingEngine serving path",
                   "external_baseline": "not run: no matched external server/hardware setup"},
        "numerical_correctness": numerical, "summaries": summaries, "results": results}
    (output / "results.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    csv_rows = [_csv_flat_row(row) for row in results]
    columns = sorted({key for row in csv_rows for key in row})
    with (output / "results.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(row for row in csv_rows)
    summary_columns = sorted({key for row in summaries for key, value in row.items()
                              if not isinstance(value, (dict, list))})
    with (output / "results_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerows({key: value for key, value in row.items() if key in summary_columns}
                         for row in summaries)
    _charts(results, output)
    return payload


def _git_commit():
    import subprocess
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return None


def _git_dirty():
    import subprocess
    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except Exception:
        return None


def _checkpoint_sha256(path):
    checkpoint_file = Path(path) / "model.safetensors"
    if not checkpoint_file.is_file():
        return None
    digest = hashlib.sha256()
    with checkpoint_file.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _environment(args, checkpoint):
    import transformers
    return {"os": platform.platform(), "processor": platform.processor(), "logical_cpus": os.cpu_count(),
        "ram_total_bytes": psutil.virtual_memory().total, "python": platform.python_version(),
        "pytorch": torch.__version__, "transformers": transformers.__version__, "device": "cpu",
        "checkpoint_path": str(checkpoint), "managed_budget_bytes": args.serving_budget_bytes,
        "kv_budget_bytes": args.kv_budget_bytes}


def _charts(results, output):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    measured = [row for row in results if row.get("status") == "measured"]
    concurrency = {}
    for row in measured:
        if row.get("batch_mode") == "continuous" and row.get("scheduling_policy") == "fifo" and row.get("prefix_mode") == "repeated":
            key = row["concurrency"]
            concurrency.setdefault(key, []).append(row.get("aggregate_tokens_per_second"))
    points = [(key, statistics.mean([v for v in values if v is not None]))
              for key, values in sorted(concurrency.items()) if any(v is not None for v in values)]
    if points:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([x for x, _ in points], [y for _, y in points], marker="o")
        ax.set(xlabel="Configured concurrency", ylabel="Aggregate tokens / s", title="Throughput vs concurrency")
        ax.grid(True, alpha=.25); fig.tight_layout(); fig.savefig(output / "throughput_vs_concurrency.png", dpi=150); plt.close(fig)
    rate_latency = [(row.get("requests_per_second"), row.get("end_to_end_latency_p50_seconds")) for row in measured
                    if row.get("requests_per_second") is not None and row.get("end_to_end_latency_p50_seconds") is not None]
    if rate_latency:
        fig, ax = plt.subplots(figsize=(7, 4)); ax.scatter([x for x, _ in rate_latency], [y * 1000 for _, y in rate_latency])
        ax.set(xlabel="Requests / s", ylabel="P50 end-to-end latency (ms)", title="Latency vs throughput")
        ax.grid(True, alpha=.25); fig.tight_layout(); fig.savefig(output / "latency_vs_throughput.png", dpi=150); plt.close(fig)
