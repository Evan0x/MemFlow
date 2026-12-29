"""Command-line GPT-2 generation example."""

import argparse

import torch

from .gpt2 import GPT2Adapter


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt")
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--budget-bytes", type=int, default=256 * 1024 * 1024)
    parser.add_argument("--policy", choices=["fifo", "lru", "lfu", "adaptive"], default="adaptive")
    parser.add_argument("--prefetch-depth", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=20)
    args = parser.parse_args()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    adapter = GPT2Adapter.from_pretrained(args.model, budget_bytes=args.budget_bytes,
                                          policy=args.policy, prefetch_depth=args.prefetch_depth)
    input_ids = tokenizer(args.prompt, return_tensors="pt")["input_ids"]
    output, metrics = adapter.generate(input_ids, args.max_new_tokens)
    print(tokenizer.decode(output[0], skip_special_tokens=True))
    print(metrics)
    adapter.close()


if __name__ == "__main__":
    main()
