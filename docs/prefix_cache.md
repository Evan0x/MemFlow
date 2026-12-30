# Exact-token prefix caching

Prefix caching is opt-in (`prefix_cache_enabled=false` by default) and requires
`kv_cache=true`. `PrefixCacheManager` indexes the full KV blocks retained from
completed GPT-2 prefill operations. A SHA-256 rolling digest is updated once
per token block, and the index maps each block boundary to candidate entries.
Lookup searches boundaries from longest to shortest and **compares the exact
token IDs** before sharing any blocks. Matching text alone is insufficient.

## Compatibility and correctness

An entry belongs to one loaded engine. Its compatibility identity contains the
resolved checkpoint path and SHA-256 checkpoint digest (the model revision),
model configuration digest, effective storage precision, computation dtype,
device backend, KV block size, zero-based absolute position convention, and
all-valid attention-mask convention. The engine clears entries on close or
model reload. Changes to stored weights made outside the engine require an
explicit `clear_prefix_cache()` before further reuse. The API exposes
`POST /api/prefix-cache/clear` for this purpose.

The current request/session path compacts masked input tokens to an all-valid
sequence before lookup. Other attention-mask patterns do not use the cache.
Only complete blocks strictly before the prompt's final token are retained.
The final token and any unmatched suffix run through the normal GPT-2 forward
to produce first-token logits; logits are never borrowed from another request.
When a request matches, its logical block table retains references to the
cached physical blocks. New tokens allocate further blocks, and the paged KV
allocator's copy-on-write protects shared partial blocks if used elsewhere.
The batched prefill path uses the suffix's absolute position IDs and a full
attention mask including the retained prefix. The ordinary PyTorch attention
path still reconstructs contiguous K/V history.

## Capacity and metrics

`prefix_cache_capacity_bytes` bounds the **sum of logical full-block capacity
retained by entries**, including references shared by multiple entries. It is
not a separate RAM pool: physical resident KV blocks, including prefix blocks,
remain subject to the MemoryManager's shared managed budget and may be
offloaded to safetensors. Eviction chooses the lowest
`(1 + reuse_count) / ((1 + age_seconds) * max(1, entry_cost_bytes))` score.
Removing an entry decrements references; live requests retain their history.

Telemetry reports lookup hit rate, reused tokens, skipped prefill forward
tokens, prefix-entry evictions, and observed mean first-token latency for hit
and miss requests. The shared-block-capacity counter is a **hypothetical
duplicate allocation avoided**, not measured RSS savings; RSS savings are
reported unavailable. The current shared resident capacity counter counts
duplicate physical slot capacity avoided by all pool references, including
any non-prefix forks. Hit/miss latency averages may involve different prompt
lengths or load conditions and do not establish a causal speedup.

The first model initialization hashes the checkpoint file when prefix caching
is enabled, which adds startup I/O. Prefix entries are process-local and are
lost on restart. The API has no user identity or authorization boundary; keep
prefix caching disabled on shared untrusted deployments. If user isolation is
introduced, its verified tenant identifier must become part of the
compatibility key before enabling cross-request reuse.

## Example

```bash
python -m pip install -e '.[all,api]'
uvicorn memflow.api.app:app --host 127.0.0.1 --port 8000
```

Set `kv_cache=true`, `prefix_cache_enabled=true`, and an appropriate
`prefix_cache_capacity_bytes` through `POST /api/config`. Submit repeated
prompts to `POST /api/requests` using the same local checkpoint and runtime
configuration; inspect `GET /api/metrics`. Use `POST /api/prefix-cache/clear`
to release retained entries. The CLI also accepts `--kv-cache`,
`--prefix-cache-enabled`, and `--prefix-cache-capacity-bytes N`; separate CLI
processes do not share entries.
