<h1 align="center">nutllm</h1>

<p align="center">
  <em>An LLM inference engine built from the compute up: hand-optimised
  kernels, a transformer written from scratch, and quantised weights.
  No PyTorch, no BLAS, no framework.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/lang-C%2B%2B17-orange" alt="C++17">
  <img src="https://img.shields.io/badge/SIMD-AVX2%20%2B%20FMA-red" alt="AVX2">
  <img src="https://img.shields.io/badge/deps-none-brightgreen" alt="no dependencies">
  <img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="MIT">
</p>

<p align="center">
  <img src="docs/assets/demo.svg"
       alt="nutllm loads the tiny checkpoint and generates Hi!">
</p>

---

## What this is

Everyone can *call* an LLM. Far fewer can make one **run fast**. nutllm is the
machinery underneath: the matrix kernels, the attention math, the KV cache, and
the quantisation that let a language model produce tokens on ordinary hardware.
It is written from scratch in C++17 with no dependencies, including BLAS.

The project starts where inference actually spends its time: **matrix
multiplication**.

## Architecture

The CLI loads either the checked-in tiny fixtures or a llama2.c-style
checkpoint, tokenizes the prompt, and drives a decoder stack built from
RMSNorm, grouped-query attention, RoPE, SwiGLU, and residual connections.
Prefill and incremental decode share quantized linear kernels while the KV
cache stores prior keys and values. FP32, INT8 and INT4 use the same
[contiguous attention loop](docs/07-kv-cache.md#cached-attention-during-scoring).
Permanent scalar references validate every
optimized tensor, cache, threading, and quantization path before timing begins.

## Milestone 0 result: the compute core

Same mathematics, three implementations, measured on one core:

| kernel | 512³ matmul | GFLOP/s | speedup |
|---|---|---|---|
| naive triple loop | 90.09 ms | 2.98 | 1.0× |
| cache-blocked (loop reorder + tiling) | 4.73 ms | 56.77 | **19.1×** |
| register-blocked AVX2 + FMA micro-kernel | 1.86 ms | **144.23** | **48.4×** |

*Single-threaded, best of 5 runs, `-O3 -march=native`. Every kernel is verified
against the naive reference before timing: a fast matmul that is subtly wrong
would poison every layer above it.*

**Why the last row is the interesting one.** With `-march=native` the compiler
already auto-vectorises the blocked loop, so simply adding AVX2 intrinsics buys
nothing. The win comes from **register blocking**: a 4×16 tile of the output is
held in 8 YMM accumulators across the entire `k` loop, so `C` is loaded and
stored once per tile instead of once per iteration. That turns a memory-bound
loop into a compute-bound one: 2.5× beyond what the compiler managed alone.

```bash
make run     # correctness checks + the table above
make bench   # 1024x1024
```

## Why it is interesting (the depth on show)

- **Kernels, not calls**: cache blocking, loop-order effects, FMA, and
  register blocking, each measured rather than asserted.
  ([docs/05-kernels.md](docs/05-kernels.md))
- **A transformer you can read**: attention, RMSNorm, SwiGLU, RoPE implemented
  directly from the math. ([docs/06-transformer.md](docs/06-transformer.md))
- **Memory is the real constraint**: the KV cache and why generation is
  bandwidth-bound, not FLOP-bound.
  ([docs/07-kv-cache.md](docs/07-kv-cache.md))
- **Quantisation**: INT8/INT4 blocked quantisation, the accuracy/size
  trade-off, and dequantising inside the kernel.
  ([docs/08-quantisation.md](docs/08-quantisation.md))

## Status

Version 1.0.0 completes the full roadmap: real TinyLlama weights, grouped-query
attention, cached decoding, real INT8/INT4 generation, reusable worker threads,
and an honest llama.cpp comparison. CI keeps the complete tiny-checkpoint path
network-free. The optional A/B panel-packing experiment is also complete:
packing was correct but slower than the register-blocked SIMD kernel, so it
remains measurable without replacing the faster production path.

| # | Milestone | State |
|---|-----------|-------|
| 0 | Compute core: matmul kernels + benchmark | ✅ done |
| 1 | Tensor ops: softmax, RMSNorm, SwiGLU, RoPE | ✅ done |
| 2 | Transformer block + tokenizer (BPE) | ✅ done |
| 3 | Safetensors/llama2.c + coherent real-model generation | ✅ done |
| 4 | KV cache + incremental decoding | ✅ done |
| 5 | INT8/INT4 kernels + real-model proof | ✅ done |
| 6 | Threading/CI/presentation + llama.cpp release proof | ✅ done |

## Headline result

TinyLlama 1.1B Chat v0.2, four WSL2 vCPUs, a 5-token prompt and 16 generated
tokens:

| engine | 4-bit format | model storage | prefill tok/s | decode tok/s |
|---|---|---:|---:|---:|
| **nutllm** | symmetric INT4, block 32 | 1,020.15 MiB | 19.142 | 17.089 |
| llama.cpp b10194 | Q4_0 | 606.54 MiB | 149.68 ± 6.84 | 44.43 ± 2.09 |

llama.cpp wins by 7.82× in prefill and 2.60× in decode. That is the honest
result: its GGUF is smaller and its scheduling, packing, and kernels are much
more mature. The formats are both 4-bit but not byte-identical; nutllm keeps the
embeddings and classifier fp32 by design. Full conditions, hashes, one-thread
results, and reproduction commands are in
[docs/09-testing-and-benchmarking.md](docs/09-testing-and-benchmarking.md).

## Where the time goes

Prompt prefill is matrix×matrix and compute-bound, so cache blocking, SIMD, and
row threading pay off. Incremental decode is matrix×vector plus a linear scan
of cached attention history; it streams weights and becomes bandwidth-bound.
That is why the project reports these phases separately and why INT4 storage is
useful even though unpacking adds arithmetic.

On the 4-vCPU WSL2 environment, the standalone row-parallel kernels measured:

| threads | 768³ GEMM | speedup | efficiency | 4096² matvec | speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 27.51 ms | 1.00× | 100.0% | 10.22 ms | 1.00× |
| 2 | 13.49 ms | 2.04× | 102.0% | 5.19 ms | 1.97× |
| 4 | 9.15 ms | 3.01× | 75.2% | 2.60 ms | 3.93× |

Median timings, `-O3 -march=native`, 13th Gen Intel Core i7-13650HX exposed
through WSL2. The release benchmark above measures the full decoder separately.

## Quick start

```bash
sudo apt-get install -y g++ make   # one time
make run                           # verify + benchmark
make test                          # correctness gate (what CI runs)
./build/nutllm 1024                # benchmark a chosen size
./build/nutllm --model tests/fixtures/tiny.safetensors \
  --vocab tests/fixtures/tiny.vocab --merges tests/fixtures/tiny.merges \
  --prompt H --max-tokens 8        # prints Hi!
./build/nutllm --model /path/to/tl-chat.bin \
  --tokenizer /path/to/tokenizer.bin --prompt "Once upon a time" \
  --max-tokens 16 --quant int4 --threads 4 --stats
```

## Shared prompt prefixes

```bash
./build/nutllm --model tests/fixtures/tiny.safetensors \
  --vocab tests/fixtures/tiny.vocab --merges tests/fixtures/tiny.merges \
  --prompt H --prompt Hi --stats
```

One model load serves both prompts, and each prompt completes sequentially
using the same KV cache. Both print `Hi!`. The FP32 fixture computes 2 prompt
tokens versus 3 for separate runs. The llama2.c INT4 fixture computes 4
versus 7 for the same inputs. In both runs, the KV cache uses 1,024 bytes.
These counts come from the checked-in tiny fixtures.

You can mix several sets of related prompts in any order. For example,
if two stories each have four possible endings, nutllm reads each shared
opening once and prints all eight continuations in the order you requested.
[Cache behavior and stats](docs/07-kv-cache.md#reuse-across-prompts).

## Compare FP32 prefill threads

The script runs the same 139-token prompt and 32-token continuation with
one and two threads. It verifies the checkpoint hashes and requires
byte-identical greedy output. Compare the reported `prefill_tok_s` on your
machine. The script also shows decode throughput, since `--threads`
affects both stages. `kv_cache_bytes` reports the storage reserved for the
prompt and requested continuation.

```bash
fixture=$(mktemp -d)
source=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add/stories260K
curl --fail --location "$source/stories260K.bin" --output "$fixture/stories260K.bin"
curl --fail --location "$source/tok512.bin" --output "$fixture/tok512.bin"
make BUILD=build/story-scalar ARCH='' all
bash scripts/verify-prefill.sh build/story-scalar/nutllm "$fixture/stories260K.bin" "$fixture/tok512.bin"
```

For an AVX2/FMA-capable machine, use `make BUILD=build/story-avx ARCH='-mavx2 -mfma' all`
and pass `build/story-avx/nutllm` to the same script. This workload uses the
small trained MIT-licensed Stories260K model. The rates describe this prompt,
model, compiler configuration, and machine.
[Upstream checkpoint and license](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add)

For the same check on AArch64 Linux, use the scalar build above. The
script prints the SHA-256 of the generated text. This fixture produced
`e2d92dcc370d1617d40ae8fc5739b3a37bb313a299e42168903237735e3e27c7`
with either thread count in QEMU Linux guests on x86-64 (scalar and
AVX2/FMA) and AArch64 (scalar).

## Score a prompt

After downloading the pinned Stories260K files above, compare the three
weight formats on the same text and tokenizer.

```bash
prompt='Once upon a time, Lily found a red kite. She ran to the garden and told her brother.'
for format in fp32 int8 int4; do
  build/story-scalar/nutllm --score --model "$fixture/stories260K.bin" \
    --tokenizer "$fixture/tok512.bin" --prompt "$prompt" --quant "$format"
done
```

Each command prints one JSON object with `format`, `scored_tokens`,
`mean_nll` in natural log units, and `perplexity` (`exp(mean_nll)`). The
score uses the actual preceding tokens from the prompt for each prediction.
Lower means the model assigned more probability to this text with this
tokenizer. Use the same text and tokenizer to compare weight formats. Results
for a single prompt describe that prompt.

Open the [offline score viewer](docs/score-viewer.html) in a browser to explore
the Stories260K results. Load your own `--score-details` JSON files to compare
predictions across formats.

[Scoring boundaries and options](docs/03-model-formats.md#score-a-prompt)

## Requirements

Build with a C++17 compiler, GNU Make, and pthreads on x86-64 Linux or WSL2.
On AArch64 Linux, set `ARCH=''` to select the scalar build. AVX2 and FMA
provide the x86-64 vector kernels. Real-model verification requires model
and tokenizer files supplied outside the repository.

## Limitations

nutllm is a CPU-only inference engine, not a training framework or a general
model server. It supports the documented llama2.c and TinyLlama-compatible
paths, a single-process runtime, greedy and sampled generation, and AVX2-oriented
kernels. It does not implement CUDA, speculative decoding, simultaneous batching, distributed
execution, every GGUF variant, or an OpenAI-compatible service. Model downloads
remain outside CI, and published throughput applies only to the documented
machine, model, quantization class, prompt, and token count.

## Repository layout

```
nutllm/
├── src/          # matmul/tensor kernels, self-tests, benchmark driver
├── include/      # Matrix and kernel declarations
├── docs/         # kernels, transformer, KV cache, quantisation, roadmap
└── Makefile      # all / run / test / bench / clean
```

## Documentation

Start with the [overview](docs/00-overview.md) and
[architecture](docs/02-architecture.md). Continue through
[model formats](docs/03-model-formats.md), [kernels](docs/05-kernels.md),
[the transformer](docs/06-transformer.md), [KV caching](docs/07-kv-cache.md),
[quantization](docs/08-quantisation.md), and
[testing and benchmarking](docs/09-testing-and-benchmarking.md), and the
[loader validation review](docs/11-loader-hardening.md).

## License

MIT: see [LICENSE](LICENSE).
