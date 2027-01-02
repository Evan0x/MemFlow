#!/usr/bin/env python3
"""Record privacy-scrubbed telemetry from a real local MemFlow API session."""
import argparse
import http.cookiejar
import json
import os
import platform
import re
import sys
import time
import urllib.error
import urllib.request
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = {
    "adaptive-memory": ("Adaptive memory management", ["adaptive eviction", "dynamic memory budget"], 1, "adaptive", False, False),
    "predictive-scheduling": ("Predictive scheduling", ["prefetch", "predictive scheduling"], 1, "adaptive", False, True),
    "kv-prefix-cache": ("Paged KV allocation and prefix reuse", ["paged KV blocks", "prefix cache reuse"], 2, "fifo", True, False),
    "continuous-batching": ("Continuous batching", ["request admission", "prefill and decode batching"], 4, "fifo", True, False),
}
DESCRIPTIONS = {
    "adaptive-memory": ("Adaptive memory management", "Actual local inference telemetry with adaptive eviction and dynamic budget enabled.", ["adaptive eviction", "dynamic memory budget"]),
    "predictive-scheduling": ("Predictive scheduling", "Actual scheduler decisions and prefetch activity with predictive scheduling enabled.", ["request scheduling", "predictive scheduling", "prefetch"]),
    "kv-prefix-cache": ("Paged KV allocation and prefix reuse", "Actual KV block allocation and verified prefix reuse from two identical sequential prompts; prompt and output text are omitted.", ["paged KV blocks", "prefix reuse"]),
    "continuous-batching": ("Continuous batching", "Actual lifecycle telemetry from four concurrent local requests; peak observed batch size is verified from telemetry.", ["continuous batching", "request admission", "prefill and decode"]),
}
DROP_KEYS = {"prompt", "generated_text", "text", "text_delta", "replace_text", "token_id", "authorization", "api_key", "secret", "password", "checkpoint_path", "path", "file_path", "directory", "request"}
ABSOLUTE = re.compile(r"(?:/(?:Users|home|private|tmp|var)/[^\s,;]+|[A-Z]:\\[^\s,;]+)")

def scrub(value, ids):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            key_lower = key.lower()
            if key_lower in DROP_KEYS or key_lower.endswith("_path"):
                continue
            if key_lower in {"request_id", "session_id", "sequence_id"} and item is not None:
                mapped = ids.setdefault(str(item), f"recorded-{len(ids) + 1:03d}")
                out[key] = mapped
            else:
                out[key] = scrub(item, ids)
        return out
    if isinstance(value, list): return [scrub(item, ids) for item in value]
    if isinstance(value, str): return ABSOLUTE.sub("[local path removed]", value)
    return value

def compact_sample(timestamp, telemetry, execution, engine, queue, request_ids, event_floor):
    telemetry = dict(telemetry)
    telemetry["registry"] = telemetry.get("registry", [])[:16]
    telemetry["events"] = [event for event in telemetry.get("events", []) if event.get("timestamp", 0) >= event_floor][-48:]
    telemetry.pop("request_sessions", None)
    if telemetry.get("kv_pool"):
        telemetry["kv_pool"] = {**telemetry["kv_pool"], "blocks": telemetry["kv_pool"].get("blocks", [])[:96],
                                "mappings": telemetry["kv_pool"].get("mappings", [])[:160]}
    schedule = telemetry.get("request_scheduling")
    if schedule: telemetry["request_scheduling"] = {**schedule, "decisions": [item for item in schedule.get("decisions", []) if item.get("timestamp", 0) >= event_floor][-40:]}
    management = telemetry.get("model_management")
    if management:
        for instance in management.get("loaded_models", {}).values():
            instance["sessions"] = []
            batch = instance.get("batching") or {}
            if batch.get("last_batch"):
                batch["last_batch"] = {key: value for key, value in batch["last_batch"].items() if key not in {"request_ids"}}
    execution["timeline"] = execution.get("timeline", [])[-100:]
    execution["events"] = [event for event in execution.get("events", []) if event.get("timestamp", 0) >= event_floor][-100:]
    if execution.get("schedule"):
        execution["schedule"] = {**execution["schedule"], "decisions": [item for item in execution["schedule"].get("decisions", []) if item.get("timestamp", 0) >= event_floor][-60:]}
    queue = {key: value for key, value in queue.items() if key not in {"active", "active_sessions", "queued"}}
    if queue.get("scheduling"):
        queue["scheduling"] = {**queue["scheduling"], "decisions": [item for item in queue["scheduling"].get("decisions", []) if item.get("timestamp", 0) >= event_floor][-60:]}
    queue["requests"] = [item for item in queue.get("requests", []) if item.get("request_id") in request_ids][-16:]
    for item in queue["requests"]:
        item.pop("generation_parameters", None)
    return {"timestamp": timestamp, "telemetry": telemetry, "execution": execution, "engine": engine, "request_list": queue}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("--base-url", default=os.getenv("MEMFLOW_API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--model", default="local:gpt2-tiny")
    parser.add_argument("--output-dir", default=str(ROOT / "frontend/public/demo/recordings"))
    parser.add_argument("--interval", type=float, default=.35)
    parser.add_argument("--max-seconds", type=float, default=120)
    args = parser.parse_args()
    title, concepts, count, policy, kv_cache, predictive = SCENARIOS[args.scenario]
    base = args.base_url.rstrip("/")
    jar = http.cookiejar.CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
    def get(path):
        with opener.open(base + path, timeout=20) as response: return json.load(response)
    def post(path, body):
        data = json.dumps(body).encode()
        request = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
        with opener.open(request, timeout=30) as response: return json.load(response)
    def post_empty(path):
        request = urllib.request.Request(base + path, method="POST")
        with opener.open(request, timeout=30) as response: return json.load(response)
    system = get("/api/system")["system"]
    models = get("/api/models")["models"]
    model = next((item for item in models if item["id"] == args.model and item.get("available")), None)
    if not model: raise SystemExit(f"Approved local model is unavailable: {args.model}; GET /api/models reports available checkpoints.")
    # Keep each recording scoped to a freshly loaded model configuration.
    try: post_empty("/api/models/" + urllib.parse.quote(model["id"], safe="") + "/unload")
    except urllib.error.HTTPError as error:
        if error.code not in {404}: raise
    config = get("/api/config")["config"]
    runtime = {key: config[key] for key in ("budget_bytes", "prefetch_depth", "kv_block_size", "quantization", "device") if key in config}
    runtime.update({"policy": policy, "prefetch_enabled": predictive, "predictive_scheduling": predictive,
                    "dynamic_budget": args.scenario == "adaptive-memory", "scheduling_lookahead": 2 if predictive else 0,
                    "kv_cache": kv_cache, "kv_budget_bytes": config.get("kv_budget_bytes"),
                    "prefix_cache_enabled": args.scenario == "kv-prefix-cache", "prefix_cache_capacity_bytes": 4_194_304})
    if predictive: runtime["prefetch_depth"] = max(2, int(runtime.get("prefetch_depth", 0)))
    prompt = "A local inference engine manages model memory by coordinating shared tensor storage, request scheduling, and reusable key value cache blocks during each generation request"
    if args.scenario == "continuous-batching": prompts = [prompt + f" request {i}" for i in range(count)]
    elif args.scenario == "kv-prefix-cache": prompts = [prompt, prompt]
    else: prompts = [prompt]
    started = time.monotonic()
    submitted = []
    for text in prompts:
        submitted.append(post("/api/requests", {"model_id": model["id"], "prompt": text, "max_new_tokens": 12,
            "temperature": 0.7, "top_k": 0, "top_p": 1.0, "seed": 1234,
            "priority": 0, "runtime": runtime})["request"])
        if args.scenario == "kv-prefix-cache":
            # The second identical request starts after the first to exercise the shared prefix cache.
            while True:
                item = get("/api/requests/" + submitted[0]["request_id"])["request"]
                if item["state"] in {"Completed", "Failed", "Cancelled"}: break
                if time.monotonic() - started > args.max_seconds: raise SystemExit("Timed out waiting for prefix-cache warmup request")
                time.sleep(.1)
    samples = []
    ids = {}
    event_floor = min(item.get("created_at", started) for item in submitted)
    deadline = started + args.max_seconds
    request_ids = [ids.setdefault(item["request_id"], f"recorded-{len(ids) + 1:03d}") for item in submitted]
    while time.monotonic() < deadline:
        now = time.time()
        telemetry, execution, engine, queue = get("/api/metrics"), get("/api/execution"), get("/api/engine"), get("/api/requests?limit=32")
        sample = compact_sample(now, telemetry, execution, engine, queue, {item["request_id"] for item in submitted}, event_floor)
        samples.append(scrub(sample, ids))
        states = [item.get("state") for item in queue.get("requests", []) if item.get("request_id") in {item["request_id"] for item in submitted}]
        if len(states) == len(request_ids) and all(item in {"Completed", "Failed", "Cancelled"} for item in states):
            time.sleep(.5)
            break
        time.sleep(max(.1, args.interval))
        if len(samples) >= 360: break
    if not samples: raise SystemExit("No telemetry samples were captured")
    execution_plan = next((sample.get("execution", {}).get("plan") for sample in samples
                           if sample.get("execution", {}).get("plan")), None)
    for sample in samples:
        sample.get("execution", {}).pop("plan", None)
    # Requests are retained in each bounded request-list sample; leave their prompt/output fields removed.
    all_events = [event.get("event") for sample in samples for event in sample.get("telemetry", {}).get("events", [])]
    observed = set(all_events)
    if args.scenario == "continuous-batching":
        batches = []
        for sample in samples:
            listing = sample.get("request_list", {})
            batches.append((listing.get("batching") or {}).get("peak_batch_size", 0))
            batches.extend((instance.get("batching") or {}).get("peak_batch_size", 0)
                           for instance in (sample.get("telemetry", {}).get("model_management") or {}).get("loaded_models", {}).values())
        if max(batches or [0]) < 2: raise SystemExit("No observed batch contained multiple requests; scenario is not publishable as continuous batching")
    if args.scenario == "kv-prefix-cache":
        reuse = []
        for sample in samples:
            telemetry = sample.get("telemetry", {})
            reuse.append(telemetry.get("prefix_cache") or {})
            reuse.extend(item.get("prefix_cache") or {} for item in (telemetry.get("model_management") or {}).get("loaded_models", {}).values())
            reuse.extend((item.get("session_metrics") or {}) for item in sample.get("request_list", {}).get("requests", []))
        if not any(isinstance(item, dict) and (item.get("hits", 0) or item.get("hit_count", 0) or item.get("reused_tokens", 0) or item.get("prefix_reused_tokens", 0)) for item in reuse):
            raise SystemExit("No prefix-cache hit or reused token was observed; recording not published")
    hardware = {key: system.get(key) for key in ("platform", "processor", "logical_cpus", "ram_total_bytes", "device_backends") if key in system}
    recording = {"schema": "memflow.recording", "schema_version": 1, "scenario_id": args.scenario,
        "shared": {"execution_plan": execution_plan},
        "metadata": {"recorded_at": datetime.now(timezone.utc).isoformat(), "model": model["id"], "model_label": model.get("label"),
            "hardware": hardware, "configuration": {"device": runtime.get("device"), "policy": runtime["policy"], "kv_cache": kv_cache,
                "predictive_scheduling": predictive, "prefix_cache_enabled": runtime["prefix_cache_enabled"], "batch_size": count,
                "seed": 1234, "max_new_tokens": 12}, "source": "local MemFlow API; measured telemetry", "python": platform.python_version()},
        "samples": samples}
    target_dir = Path(args.output_dir); target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / f"{args.scenario}.v1.json"
    target.write_text(json.dumps(recording, separators=(",", ":")))
    if target_dir.resolve() == (ROOT / "frontend/public/demo/recordings").resolve():
        index_path = target_dir / "index.json"
        catalog = json.loads(index_path.read_text()) if index_path.is_file() else {"schema": "memflow.demo-catalog", "schema_version": 1, "scenarios": []}
        title, description, concept_labels = DESCRIPTIONS[args.scenario]
        scenario = {"id": args.scenario, "title": title, "description": description, "concepts": concept_labels,
                    "available": True, "file": target.name, "sample_count": len(samples),
                    "duration_seconds": round(samples[-1]["timestamp"] - samples[0]["timestamp"], 6), "metadata": recording["metadata"]}
        catalog["scenarios"] = [item for item in catalog.get("scenarios", []) if item.get("id") != args.scenario] + [scenario]
        catalog["scenarios"].sort(key=lambda item: item["id"])
        index_path.write_text(json.dumps(catalog, separators=(",", ":")))
    print(f"Recorded {len(samples)} actual telemetry samples to {target} ({target.stat().st_size} bytes)")
    print("Observed event types:", ", ".join(sorted(set(str(item) for item in observed))))

if __name__ == "__main__": main()
