# GPT-2 integration

MemFlow's initial real-model adapter targets the Hugging Face GPT-2
architecture, including GPT-2 small (`gpt2`, approximately 124M parameters).
The adapter reads a local or Hugging Face Hub `model.safetensors` checkpoint
one tensor at a time and stores those tensors in `TensorStorage`. It retains
only tensor IDs and architecture metadata, rather than a complete parameterized
`GPT2LMHeadModel` in RAM.

GPT-2's language-model head is tied to `transformer.wte.weight`; the adapter
reuses the same storage ID instead of saving a second copy. Transformer blocks
preserve GPT-2's layer norms, residual paths, causal mask, positional
embeddings, and optional attention mask.

Generation is CPU-only and currently recomputes the full prompt context for
each generated token. It intentionally does not retain a KV cache. This keeps
the managed-parameter behavior straightforward, but increases computation and
temporary activation memory. A future KV cache would improve generation speed
at the cost of additional memory that is not part of the parameter cache
budget. The cache budget therefore excludes activations, KV state (if later
added), and PyTorch/runtime overhead.

Example:

```bash
python -m memflow.gpt2_example "MemFlow is" \
  --budget-bytes 268435456 --policy adaptive --prefetch-depth 2
```

The command reports generated text, time to first token, tokens per second, and
process memory. The adapter is intentionally GPT-2-specific; it does not claim
universal Transformer compatibility.
