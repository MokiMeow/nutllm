# 07: KV cache

*Milestone 4.* The optimisation that makes generation practical and the point
where the performance problem changes shape entirely.

## The problem

Generating token *n+1* needs attention over all previous tokens. Recomputing K
and V for every earlier token at every step makes generation O(n²) in work, and
you would redo identical arithmetic thousands of times.

## The fix

Cache K and V per layer, per head, and append one column per generated token:

```
prefill  (prompt, n tokens):  compute K,V for all n     -> big matmuls
decode   (each new token):    compute K,V for 1 token,
                              append to the cache,
                              attend against the whole cache
```

Cost per generated token drops from O(n²) to O(n).

During FP32 prefill, each decoder layer stores the same projected values and
rotated keys its attention reads. K/V projection and key rotation therefore
run once per layer, and the cache length is published after every layer
finishes successfully.

## Two regimes, two bottlenecks

This is the key insight of the whole engine:

| phase | shape | bound by |
|---|---|---|
| **prefill** | matrix × matrix | **compute**: this is what milestone 0's kernels are for |
| **decode** | matrix × *vector* | **memory bandwidth**: every weight is read to produce one token |

During decode you read the entire weight matrix to multiply it by a single
vector, so arithmetic intensity collapses and the machine is limited by how fast
it can stream weights from RAM. **This is why quantisation
([docs/08](08-quantisation.md)) is the single biggest decode speedup**: INT4
weights are a quarter the bytes, so the bandwidth-bound phase goes roughly four
times faster: even though the arithmetic is unchanged.

It is also why a register-blocked GEMM kernel helps prefill enormously and
decode barely at all. Optimise each phase for its own bottleneck.

## Memory cost

```
bytes = 2 (K and V) × layers × kv_heads × head_dim × allocated_positions × sizeof(elem)
```

The implementation stores `[layer][kv_head][position][head_dim]`, so one KV
head's history is contiguous during attention. Generation reserves key and
value buffers for the longest prompt plus its requested completion, capped
by the model's maximum context. The allocation stays in place during
generation. For ordinary multi-head attention `kv_heads == heads`.
Grouped-query attention lets several query heads share one KV head and
reduces cache memory in direct proportion.
[Transformers cache allocation strategies](https://huggingface.co/docs/transformers/main/kv_cache)

This grows linearly with context length and is often larger than the model
itself at long context. Mitigations (stretch goals): quantise the cache to INT8,
more aggressive KV quantisation or a sliding window. Grouped-query attention
is implemented and used by the validated TinyLlama checkpoint (32 query heads,
4 KV heads).

## Implementation notes

- **Preallocate** after tokenizing. The generation budget bounds the number
  of positions written. Direct `KVCache(config)` users can still request the
  model's full context, and a second constructor accepts a smaller bound.
- **Layout matters**: store K as `[layer][kv_head][seq][head_dim]` so attention
  reads contiguously along the sequence axis.
- **Correctness test**: generating with the cache must produce *identical*
  tokens to generating without it (recomputing every step). Any divergence is a
  cache bug: this differential test is the milestone's Definition of Done.

## Measured result

Median of three runs on a 13th Gen Intel Core i7-13650HX under WSL2, one
thread, `-O3 -march=native`, using a deterministic synthetic one-layer model
(`dim=64`, four heads, FFN 128):

| context | prefill tokens/s | incremental decode µs/token |
|---:|---:|---:|
| 16 | 200,652 | 5.9 |
| 64 | 131,621 | 11.4 |
| 128 | 92,037 | 18.2 |

An eightfold context increase makes incremental decode about 3.1× slower,
rather than re-running an increasingly large full transformer prefix. The
remaining linear rise is the required attention scan over cached history;
per-token decode is O(context), not constant-time. Prefill and decode are
reported separately because they exercise different kernel shapes.

For this benchmark's configured capacity the cache reports 131,072 bytes,
exactly:

```
2 × 1 layer × 4 heads × 16 head_dim × 256 positions × 4 bytes
```

## Reuse across prompts

Repeat `--prompt` in one command to load the model once and share the
longest common **token** prefix among the prompts. Each full string is
tokenized independently, so a text prefix split by a merge is never reused
as the wrong token sequence. Each completion restarts from the configured
seed. The algorithm retains one KV cache and makes the earlier branch's
suffix invisible before writing a new branch.

```sh
./build/nutllm --model tests/fixtures/tiny.safetensors \
  --vocab tests/fixtures/tiny.vocab --merges tests/fixtures/tiny.merges \
  --prompt H --prompt Hi --stats
```

`prefill_tokens` counts computed prompt tokens. The first prompt accounts
for the shared prefill, and later prompts report their avoided work as
`reused_prefix_tokens`. Branch suffixes use the single-token decode kernel,
so FP32 rounding may differ from separately batched matrix prefill.
`kv_cache_bytes` reports the allocated size of the shared key and value buffers.
Every prompt in a run reports the same allocation. It is allocated once.
The cache works with SafeTensors FP32 and llama2.c FP32, INT8, and INT4.

See [Transformers prefix caching](https://huggingface.co/docs/transformers/main/kv_cache#prefill-a-cache-prefix-caching).
