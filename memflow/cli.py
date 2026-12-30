"""MemFlow command-line interface."""

import argparse
from pathlib import Path

from .profiler import process_memory


def _profile(args):
    memory = process_memory()
    print(f"RSS: {memory.rss_bytes:,} bytes")
    print(f"VMS: {memory.vms_bytes:,} bytes")


def _benchmark(args):
    from .benchmark import _write_results, run_benchmarks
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
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("GPT-2 inference requires: python -m pip install 'memflow[gpt2]'") from exc
    from .gpt2 import GPT2Adapter
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    adapter = GPT2Adapter.from_pretrained(args.model, budget_bytes=args.budget_bytes,
                                          policy=args.policy, prefetch_depth=args.prefetch_depth,
                                          use_kv_cache=args.kv_cache, kv_block_size=args.kv_block_size,
                                          kv_budget_bytes=args.kv_budget_bytes,
                                          quantization_policy=args.quantization, device=args.device)
    try:
        inputs = tokenizer(args.prompt, return_tensors="pt")["input_ids"]
        output, metrics = adapter.generate(inputs, args.max_new_tokens)
        print(tokenizer.decode(output[0], skip_special_tokens=True))
        print(metrics)
    finally:
        adapter.close()


def build_parser():
    parser = argparse.ArgumentParser(prog="memflow", description="CPU/Apple MPS tensor storage and memory-constrained inference")
    commands = parser.add_subparsers(dest="command", required=True)
    profile = commands.add_parser("profile", help="report current process memory")
    profile.set_defaults(function=_profile)
    inference = commands.add_parser("infer", help="generate text with the GPT-2 adapter")
    inference.add_argument("prompt"); inference.add_argument("--model", default="gpt2")
    inference.add_argument("--budget-bytes", type=int, default=256 * 1024 * 1024)
    inference.add_argument("--policy", choices=["fifo", "lru", "lfu", "adaptive"], default="adaptive")
    inference.add_argument("--prefetch-depth", type=int, default=0); inference.add_argument("--max-new-tokens", type=int, default=20)
    inference.add_argument("--kv-cache", action="store_true", help="enable incremental disk-backed KV reuse")
    inference.add_argument("--kv-block-size", type=int, default=16)
    inference.add_argument("--kv-budget-bytes", type=int, default=None)
    inference.add_argument("--quantization", choices=["fp32", "fp16", "int8"], default="fp32")
    inference.add_argument("--device", choices=["cpu", "mps", "auto"], default="cpu",
                           help="compute device; auto selects MPS when available, otherwise CPU")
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
    benchmark.add_argument("--output-dir", default="benchmark-results"); benchmark.add_argument("--model-size", choices=["tiny", "small", "base"], default="tiny")
    benchmark.add_argument("--budget-bytes", type=int, default=64 * 1024); benchmark.add_argument("--batch-size", type=int, default=8)
    benchmark.add_argument("--warmups", type=int, default=2); benchmark.add_argument("--repeats", type=int, default=5)
    benchmark.add_argument("--prefetch-depth", type=int, default=2); benchmark.add_argument("--seed", type=int, default=1234)
    benchmark.set_defaults(function=_benchmark)
    return parser


def main():
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
