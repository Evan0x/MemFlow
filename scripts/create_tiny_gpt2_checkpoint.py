#!/usr/bin/env python3
"""Create a small, random-weight GPT-2 checkpoint for local serving demos.

The tokenizer is copied from an already-present local GPT-2 checkpoint. No
model weights are downloaded. The generated model is a compatibility fixture,
not an instruction-tuned model or a useful language model.
"""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", default="models/gpt2-tiny")
    parser.add_argument("--tokenizer-from", default="models/gpt2")
    parser.add_argument("--seed", type=int, default=3100)
    args = parser.parse_args()
    output = Path(args.output)
    tokenizer_path = Path(args.tokenizer_from)
    if output.exists() and any(output.iterdir()):
        parser.error(f"refusing to overwrite non-empty checkpoint directory: {output}")
    if not (tokenizer_path / "tokenizer.json").is_file():
        parser.error(f"local GPT-2 tokenizer was not found under {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
    torch.manual_seed(args.seed)
    config = GPT2Config(vocab_size=tokenizer.vocab_size, n_positions=128, n_ctx=128,
                        n_embd=64, n_layer=2, n_head=2, bos_token_id=tokenizer.bos_token_id,
                        eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    model = GPT2LMHeadModel(config).eval()
    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    print(f"Created random-weight GPT-2 checkpoint at {output} (seed {args.seed})")


if __name__ == "__main__":
    main()
