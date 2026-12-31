"""MemFlow command-line interface."""

import argparse
from pathlib import Path

from .profiler import process_memory


def _profile(args):
    memory = process_memory()
    print(f"RSS: {memory.rss_bytes:,} bytes")
    print(f"VMS: {memory.vms_bytes:,} bytes")


def _benchmark(args):
    if args.suite == "serving":
        from .serving_benchmark import run_serving_benchmarks
        payload = run_serving_benchmarks(args)
        measured = sum(row.get("status") == "measured" for row in payload["results"])
        print(f"Wrote {measured} measured serving rows to {args.output_dir}")
        return
    from .benchmark import _write_release, _write_results, run_benchmarks, run_release_benchmarks
    if args.suite == "release":
        _write_release(run_release_benchmarks(args), Path(args.output_dir))
    else:
        _write_results(run_benchmarks(args), Path(args.output_dir))
    print(f"Wrote benchmark results to {args.output_dir}")


def _compare_devices(args):
    import json
    from .device_compare import compare_devices, write_comparison
    result = compare_devices(model_size=args.model_size, budget_bytes=args.budget_bytes,
                             batch_size=args.batch_size, warmups=args.warmups,
                             repeats=args.repeats, seed=args.seed,
                             policy=args.policy, prefetch_depth=args.prefetch_depth)
    if args.output:
        write_comparison(result, args.output)
    print(json.dumps(result, indent=2))


def _inference(args):
    from .config import EngineConfig
    from .engine import MemFlowEngine
    overrides = {key: value for key, value in vars(args).items()
                 if key in EngineConfig.__dataclass_fields__ and key != "profile" and value is not None}
    try:
        config = EngineConfig.for_profile(args.optimization_profile).updated(overrides)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    engine = MemFlowEngine(config)
    try:
        engine.initialize(args.model)
        output, metrics = engine.generate(args.prompt, args.max_new_tokens,
                                          temperature=args.temperature, top_k=args.top_k,
                                          top_p=args.top_p, seed=args.seed)
        print(output)
        print(metrics)
    finally:
        engine.close()


def build_parser():
    parser = argparse.ArgumentParser(prog="memflow", description="CPU/Apple MPS tensor storage and memory-constrained inference")
    commands = parser.add_subparsers(dest="command", required=True)
    profile = commands.add_parser("profile", help="report current process memory")
    profile.set_defaults(function=_profile)
    inference = commands.add_parser("infer", help="generate text with the unified GPT-2 engine")
    inference.add_argument("prompt"); inference.add_argument("--model", default="gpt2")
    inference.add_argument("--optimization-profile", choices=["balanced", "memory-saving", "low-latency", "custom"], default="balanced")
    inference.add_argument("--budget-bytes", type=int)
    inference.add_argument("--policy", choices=["fifo", "lru", "lfu", "adaptive"])
    inference.add_argument("--prefetch-depth", type=int); inference.add_argument("--max-new-tokens", type=int, default=20)
    inference.add_argument("--prefetch-enabled", action=argparse.BooleanOptionalAction, default=None)
    inference.add_argument("--predictive-scheduling", action=argparse.BooleanOptionalAction, default=None)
    inference.add_argument("--scheduling-lookahead", type=int)
    inference.add_argument("--dynamic-budget", action=argparse.BooleanOptionalAction, default=None)
    inference.add_argument("--min-budget-bytes", type=int)
    inference.add_argument("--max-budget-bytes", type=int)
    inference.add_argument("--kv-cache", action=argparse.BooleanOptionalAction, default=None, help="enable incremental disk-backed KV reuse")
    inference.add_argument("--kv-block-size", type=int)
    inference.add_argument("--kv-budget-bytes", type=int, default=None)
    inference.add_argument("--prefix-cache-enabled", action=argparse.BooleanOptionalAction, default=None)
    inference.add_argument("--prefix-cache-capacity-bytes", type=int)
    inference.add_argument("--quantization", choices=["fp32", "fp16", "int8"])
    inference.add_argument("--quantization-enabled", action=argparse.BooleanOptionalAction, default=None)
    inference.add_argument("--device", choices=["cpu", "mps", "auto"],
                           help="compute device; auto selects MPS when available, otherwise CPU")
    inference.add_argument("--temperature", type=float, default=1.0)
    inference.add_argument("--top-k", type=int, default=0)
    inference.add_argument("--top-p", type=float, default=1.0)
    inference.add_argument("--seed", type=int)
    inference.set_defaults(function=_inference)
    comparison = commands.add_parser("compare-devices", help="measure identical sequential inference on CPU and MPS")
    comparison.add_argument("--model-size", choices=["tiny", "small", "base"], default="tiny")
    comparison.add_argument("--budget-bytes", type=int, default=1024 * 1024)
    comparison.add_argument("--batch-size", type=int, default=8)
    comparison.add_argument("--warmups", type=int, default=2)
    comparison.add_argument("--repeats", type=int, default=5)
    comparison.add_argument("--seed", type=int, default=1234)
    comparison.add_argument("--policy", choices=["fifo", "lru", "lfu", "adaptive"], default="fifo")
    comparison.add_argument("--prefetch-depth", type=int, default=0)
    comparison.add_argument("--output", help="optional path for measured JSON output")
    comparison.set_defaults(function=_compare_devices)
    benchmark = commands.add_parser("benchmark", help="run isolated performance benchmarks")
    benchmark.add_argument("--suite", choices=["core", "release", "serving"], default="core",
                           help="core microbenchmarks, release comparison, or local request-serving load")
    benchmark.add_argument("--output-dir", default="benchmark-results"); benchmark.add_argument("--model-size", choices=["tiny", "small", "base"], default="tiny")
    benchmark.add_argument("--budget-bytes", type=int, default=64 * 1024); benchmark.add_argument("--batch-size", type=int, default=8)
    benchmark.add_argument("--serving-budget-bytes", type=int, default=1024 * 1024 * 1024)
    benchmark.add_argument("--warmups", type=int, default=2); benchmark.add_argument("--repeats", type=int, default=5)
    benchmark.add_argument("--prefetch-depth", type=int, default=2); benchmark.add_argument("--seed", type=int, default=1234)
    benchmark.add_argument("--historical-tag", default="v0.1.0")
    benchmark.add_argument("--prompt-tokens", type=int, default=8)
    benchmark.add_argument("--new-tokens", type=int, default=8)
    benchmark.add_argument("--kv-lengths", type=int, nargs="+", default=[16, 32, 64])
    benchmark.add_argument("--kv-block-size", type=int, default=16)
    benchmark.add_argument("--include-mps", action="store_true")
    benchmark.add_argument("--model", default="gpt2", help="local checkpoint path or models/<name>")
    benchmark.add_argument("--concurrency-levels", default="1,2,4,8,16")
    benchmark.add_argument("--include-16", action=argparse.BooleanOptionalAction, default=True)
    benchmark.add_argument("--requests", type=int, default=16)
    benchmark.add_argument("--arrival-rate", type=float, default=2.0)
    benchmark.add_argument("--load-mode", choices=["fixed", "rate"], default="fixed")
    benchmark.add_argument("--timeout-seconds", type=float, default=300.0)
    benchmark.add_argument("--kv-budget-bytes", type=int, default=64 * 1024 * 1024)
    benchmark.add_argument("--prefix-cache-bytes", type=int, default=16 * 1024 * 1024)
    benchmark.add_argument("--batch-token-budget", type=int, default=2048)
    benchmark.add_argument("--advanced-storage", action="store_true")
    benchmark.set_defaults(function=_benchmark)
    return parser


def main():
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
