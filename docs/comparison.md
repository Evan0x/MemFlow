# MemFlow and related inference/offloading systems

This document separates conceptual comparisons from measurements performed in
this repository. Similar goals do not imply interchangeable implementations or
equivalent benchmark conditions.

## Executive summary

MemFlow is a Python research implementation focused on explicit, disk-backed
tensor storage, a byte-budgeted resident tensor cache, pluggable eviction, and
sequential CPU or supported Apple MPS execution. The other systems below optimize different parts of
the deployment stack: device placement, distributed parameter sharding,
large-model CPU/NVMe offload, or quantized native inference.

| System | Primary architecture | Memory strategy | Typical hardware |
|---|---|---|---|
| MemFlow | Python tensor storage + manager + model adapters | Local safetensors, byte-budgeted resident cache, FIFO/LRU/LFU/adaptive eviction, optional prefetch | CPU; Apple MPS when available |
| Hugging Face Accelerate | PyTorch device-placement/offload utilities | Module/device maps, CPU and disk offload, hooks, optional checkpoint sharding | CPU, CUDA, and other PyTorch-supported accelerators |
| FlexGen | Inference scheduler for large Transformer models | Places weights, activations, and KV cache across GPU, CPU, and DRAM/NVMe with a cost model | GPU + CPU/NVMe systems |
| DeepSpeed ZeRO-Inference | DeepSpeed runtime integration | Keeps model weights partitioned/offloaded and streams them to compute devices layer by layer | Primarily multi-GPU/CPU offload deployments |
| llama.cpp | Native C/C++ inference runtime | GGUF quantization, CPU/GPU layer offload, mmap-style file-backed model access, KV cache | CPU-first; supports several GPU backends |

## Architectural differences

### MemFlow

MemFlow stores tensors individually in safetensors files and keeps a persistent
JSON index. `MemoryManager` tracks resident references and a logical byte
budget. `LayerExecutor` supports sequential Linear/activation models, while
`GPT2Adapter` implements GPT-2-specific embeddings, blocks, normalization, tied
LM head, greedy generation, and optional CPU sampling. In unified GPT-2
sessions, the managed capacity covers resident weights, resident KV blocks,
and transfer reservations. Activations and runtime allocations are separate.

Advantages:

- Small, inspectable Python API with explicit storage and cache state.
- Pluggable eviction policies and measured reload-cost input to AdaptivePolicy.
- Safe tensor serialization and persistent metadata.
- Easy instrumentation of cache and I/O-layer counters.

Limitations:

- CPU and Apple MPS are supported; GPT-2 is the only real Transformer adapter.
- Generation recomputes context by default; optional block-based KV reuse has separate RAM and disk costs.
- Per-tensor files and Python scheduling add overhead.
- Logical bytes read do not prove physical SSD reads because OS/filesystem
  caching may intervene.

### Hugging Face Accelerate

Accelerate is a general PyTorch orchestration library. Its big-model inference
utilities can infer device maps and attach hooks that move module weights among
GPU, CPU, and disk. It generally operates at module/device-placement granularity
and integrates directly with ordinary Transformers models.

Compared with MemFlow, Accelerate offers broader model and hardware coverage and
less architecture-specific execution code. MemFlow exposes a custom tensor
registry, budget, eviction, and storage lifecycle; Accelerate's goal is
placement and execution of an existing PyTorch module rather than a pluggable
tensor-cache research surface.

### FlexGen

FlexGen is designed around scheduling large language-model inference under
limited GPU memory. It explicitly considers weights, activations, and KV cache,
and places them across GPU memory, CPU memory, and storage using a planning/cost
model. This is a broader execution scheduler than MemFlow's current sequential
parameter cache.

FlexGen's advantages are workload-level optimization and explicit treatment of
LLM state. Its trade-offs include a more specialized runtime and a different
model/inference stack; its results should not be compared with MemFlow's small
CPU-only Linear benchmark without matching model, precision, sequence length,
KV-cache policy, and hardware.

### DeepSpeed ZeRO-Inference

ZeRO-Inference extends DeepSpeed's distributed runtime to run models larger than
GPU memory by keeping weights in CPU memory or NVMe and moving the required
layers to GPUs. Its natural setting is distributed or accelerator-backed
inference, with integration into DeepSpeed's partitioning and execution model.

MemFlow has an Apple MPS transfer path but no CUDA backend, distributed process group, or
parameter partitioning. It is therefore complementary in scope rather than a
drop-in replacement for ZeRO-Inference.

### llama.cpp

llama.cpp is a native inference runtime, usually using quantized GGUF models and
optimized C/C++ kernels. It supports CPU-first inference, optional GPU layer
offload, memory mapping, and a persistent KV cache. Its main optimization lever
is compact quantized representation plus highly optimized kernels, not a Python
eviction policy over individual safetensors tensors.

llama.cpp will generally have a much lower runtime overhead for supported
quantized models. MemFlow instead favors Python-level introspection, safe tensor
metadata, configurable cache policies, and an experimental path for studying
offloading decisions.

## Measured comparison in this repository

### MemFlow measurements

The local benchmark ran on an Apple Silicon `arm64` Mac (`Mac16,12`) with 10
logical CPUs, 16 GB RAM, macOS 27.3.1, Python 3.13.12, and PyTorch 2.16.0. It
used the existing tiny PyTorch model, batch size 8, fixed seed 1234, three
workloads, three budgets (8/16/64 KiB), warm-ups, repeated measurements, and
separate processes. It covered Standard PyTorch, FIFO, LRU, LFU, and
AdaptivePolicy with prefetch enabled and disabled.

The raw results are in `benchmark-results/` and the before/after prefetch
scheduling results are in `benchmark-results-after/`. The optimization reduced
prefetch-enabled latency by about 9–24% in this workload by starting prefetch
before current-layer computation. It did not reduce logical bytes read. The
largest layer was 4,224 bytes, so all budgets fit a layer and eviction count was
zero; these runs do not meaningfully rank eviction policies.

### Accelerate comparison status

No Accelerate comparison was measured locally. `accelerate` is not installed in
the project virtual environment, and the existing MemFlow benchmark does not
contain an Accelerate execution path. Adding a result without installing and
running both systems under matched conditions would be fabricated or
methodologically unsound.

For a valid future comparison, use the same locally cached GPT-2 safetensors
checkpoint, tokenizer, dtype, prompt, generated-token count, CPU affinity,
PyTorch version, warm-up count, and process isolation. Compare a standard
Transformers/Accelerate CPU or disk-offloaded model with MemFlow's GPT-2 adapter
using the same memory budget and measure time to first token, tokens per second,
peak RSS, and total process time. Report the exact Accelerate device map and
offload directory. Physical disk traffic must not be inferred from logical file
read counters alone.

## What is not comparable yet

There are no measured MemFlow comparisons here against FlexGen, ZeRO-Inference,
or llama.cpp. They require different runtimes, model formats, hardware paths,
or scheduling assumptions. Conceptual descriptions above should not be read as
performance claims. No system is claimed superior without matched benchmark
evidence.

## Reference documentation

- [Accelerate: Loading big models into memory](https://huggingface.co/docs/accelerate/concept_guides/big_model_inference)
- [Accelerate big-modeling API](https://huggingface.co/docs/accelerate/en/package_reference/big_modeling)
- [FlexGen project README](https://github.com/ego/FlexGen)
- [DeepSpeed ZeRO-Inference](https://www.deepspeed.ai/2022/09/09/zero-inference/)
- [llama.cpp CLI documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/cli/README.md)
