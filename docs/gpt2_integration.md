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

Generation runs on CPU by default and on supported Apple MPS when selected.
By default it recomputes the full context for each
token. The optional block-based KV cache enables incremental decoding and can
offload KV blocks to disk; it is not a PagedAttention kernel. The managed
managed budget includes resident weights and KV blocks plus in-flight
reservations; it excludes activations, temporary attention tensors, and
PyTorch/runtime overhead.
The adapter now also accepts local checkpoint directories containing GPT-2
configuration and safetensors weights. Its default generation mode remains
greedy; temperature, top-k, top-p, and a seed enable CPU sampling when passed
to `generate()` or the local inference API. On MPS, sampling uses CPU logits
and KV blocks remain CPU/disk-backed; attention history is transferred back
to MPS as required. See [device_backend.md](device_backend.md).

Example:

```bash
memflow infer "MemFlow is" \
  --budget-bytes 268435456 --policy adaptive --prefetch-depth 2
```

The command reports generated text, time to first token, tokens per second, and
process memory. The adapter is intentionally GPT-2-specific; it does not claim
universal Transformer compatibility.
