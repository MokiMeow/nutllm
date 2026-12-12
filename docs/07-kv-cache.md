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

Repeat `--prompt` to load the model once and reuse all shared **token**
prefixes. Each full string is tokenized independently, so a merge across a
word boundary cannot cause the wrong token sequence to be reused.

The batch sorts prompt indices by token sequence. All prompts that start
with the same tokens become neighbors. This means the previous prompt
always supplies the longest prefix available from any earlier prompt.
Only one KV cache is needed. Before each branch, the model rewinds it to
the matching length and processes the remaining prompt tokens. A shorter
prefix sorts before any longer prompt that extends it. For identical
prompts, the last hidden state of the prompt is still available, even
after generation. Completions restart from the configured seed, and
results go back into their original positions.

```sh
./build/nutllm --model tests/fixtures/tiny.safetensors \
  --vocab tests/fixtures/tiny.vocab --merges tests/fixtures/tiny.merges \
  --prompt H --prompt Hi --stats
```

`prefill_tokens` counts computed prompt tokens. The first request to use a
prefix in sorted order pays for it, so even the first printed result may
show `reused_prefix_tokens`. Adding these counts for any one result gives
its full input length. Branch suffixes use the single-token decode kernel,
so FP32 rounding may differ from separately batched matrix prefill.
`kv_cache_bytes` reports the allocated size of the shared key and value buffers.
Every prompt in a run reports the same allocation. It is allocated once.
The cache works with SafeTensors FP32 and llama2.c FP32, INT8, and INT4.

See [Transformers prefix caching](https://huggingface.co/docs/transformers/main/kv_cache#prefill-a-cache-prefix-caching).

### Measure a mixed batch

Use the [Stories260K files from the README](../README.md#compare-fp32-prefill-threads).
The optional baseline is a copy of the older binary built from `b22ebb9`.
Omit `--baseline` to verify just the current build.

```sh
make all
python3 scripts/verify-batch.py build/nutllm "$fixture/stories260K.bin" \
  "$fixture/tok512.bin" --baseline /tmp/nutllm-before --runs 12
```

For Stories15M, use the checkpoint and tokenizer accepted by
`scripts/verify-real-model.sh`, pass `--checkpoint 15M` and use `--runs 4`.
The script checks both file hashes. It interleaves eight prompts from two
stories, including a duplicate and the two bare openings. For each format
it first compares the output byte for byte with eight separate calls.
It also checks prompt token counts and the reported cache allocation.

Measured on an AMD EPYC 9V45 Linux VM with GCC 14.2, `-O3 -march=native`,
one thread and up to eight greedy output tokens per prompt. Times are
median wall milliseconds per batch including process startup and model
loading. Runs alternated which executable went first.

| Model | Format | Runs per build | Before (ms) | Grouped (ms) |
| --- | --- | ---: | ---: | ---: |
| Stories260K | FP32 | 12 | 44.31 | 19.54 |
| Stories260K | INT8 | 12 | 105.65 | 45.14 |
| Stories260K | INT4 | 12 | 117.54 | 46.65 |
| Stories15M | FP32 | 4 | 589.22 | 391.37 |
| Stories15M | INT8 | 4 | 576.28 | 417.37 |
| Stories15M | INT4 | 4 | 655.40 | 483.98 |

For Stories260K, the two builds computed 791 and 209 of 798 input tokens
respectively, each reserving 147,200 KV bytes. For Stories15M, the counts
were 420 and 112 of 427 with 953,856 KV bytes in both builds. Output matched
independent calls in all six comparisons. These timings apply to this
workload. Unrelated prompts offer little reuse and still incur sorting cost.

## Cached attention during scoring

Each decoder writes a key and value at the current length. Before committing
that token, `KVCache::attend` reads through the new slot, ignoring any later
slots left by a longer prompt. A group of query heads can share one KV head.
Each query still computes its own weights.

The previous loops revisited every cached position for each output dimension.
The shared loop normalizes a position's weight once, then multiplies it by the
whole contiguous value row. Each lane accumulates in time order in double
precision. The extra temporary storage is one double per lane in a single
head. The cache allocation is unchanged.

### Reproduce the comparison

Build commit `a742171` with the same compiler and flags, save its executable
as `/tmp/before`, then run the following from the new checkout with local
llama2.c checkpoints. The script checks file hashes and compares the entire
score JSON before timing and on every run. The ordinary correctness gate
also checks against an independent FP64 calculation within 1e-5, including
one, two and four KV heads and rewinds across stale slots.

```sh
make clean && make all && make test
python3 scripts/verify-batch.py build/nutllm stories260K.bin tok512.bin \
  --scores --baseline /tmp/before --runs 12
python3 scripts/verify-batch.py build/nutllm stories15M.bin tokenizer.bin \
  --checkpoint 15M --scores --baseline /tmp/before --runs 4
```

Median elapsed milliseconds, including process startup, loading, tokenizing,
scoring and JSON output, on an AMD EPYC 9V45 VM, GCC 14.2, `-O3 -march=native`,
one thread. The script alternates executable order after one untimed run each.
The two stories repeated twice produce 384 scored positions on Stories260K
and 202 on Stories15M. All six comparisons produced identical JSON.

| Checkpoint | Runs per build | Format | Before (ms) | After (ms) |
|---|---:|---|---:|---:|
| Stories260K | 12 | FP32 | 60.66 | 50.54 |
| Stories260K | 12 | INT8 | 121.69 | 63.45 |
| Stories260K | 12 | INT4 | 128.31 | 69.70 |
| Stories15M | 4 | FP32 | 1027.07 | 1011.41 |
| Stories15M | 4 | INT8 | 1040.57 | 960.38 |
| Stories15M | 4 | INT4 | 1099.31 | 1002.86 |

The larger model showed smaller changes. Four runs on a shared VM give
limited precision, particularly for the small FP32 difference. These timings
cover this scoring workload only.
