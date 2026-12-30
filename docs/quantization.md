# Quantization-aware memory management

`QuantizationManager` stores supported weights as FP32, FP16, or symmetric
INT8. INT8 uses one scale per tensor:

```text
scale = max(abs(weight)) / 127
q = clamp(round(weight / scale), -127, 127)
weight ≈ q * scale
```

The original dtype, shape, representation, scale, compressed bytes, and
metadata overhead are persisted in `quantization.json`. The memory manager
accounts for the stored representation; dequantized computation tensors are
temporary allocations and their latency/peak bytes are tracked separately.

GPT-2 keeps FP32 by default. `--quantization int8` uses INT8 for ordinary
weights while retaining FP16 for embeddings and layer-normalization tensors,
which are more sensitive to numerical error. A dictionary passed to the Python
API can specify per-key policies and a `default` representation. Computation
continues in the configured computation dtype and does not assume compressed
storage is faster.

Example:

```bash
memflow infer "MemFlow is" --quantization int8 --max-new-tokens 32
```

Quantization reduces storage and managed-cache bytes, but dequantization adds
CPU or MPS conversion work and temporary memory. INT8 storage is dequantized
before computation rather than using an INT8 MPS matmul. Reconstruction error is tensor- and model-
dependent; users should compare logits or generated outputs for their workload.
INT4 is intentionally not implemented.
