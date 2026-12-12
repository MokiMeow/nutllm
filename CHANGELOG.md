# Changelog

All notable changes to nutllm are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims
to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Reuse nested and repeated prompt prefixes across interleaved groups with one KV cache.
- Trace individual predictions and losses with `--score-details`.
- Compare score files in a standalone browser viewer with a measured Stories260K example.

- Size generation's KV cache from the longest prompt and requested completion,
  capped by the checkpoint context limit.

- Parallel query heads during FP32 prefill for prompts of at least 64 tokens.

- Repeated `--prompt` and a batch generation API share prefetched token prefixes
  for FP32, INT8, and INT4. Stats report how many prefix tokens each prompt reuses.

- Top-k sampling for floating-point and quantized generation, with the option
  to apply top-p to the retained candidate distribution.
- Malformed checkpoint/tokenizer regression fixtures, Unicode parser coverage,
  and a documented loader trust-boundary review grounded in upstream formats.
- Correctness-only `--test`, automatic header dependencies, an isolated
  `make sanitize` target, and scalar/AVX2/ASan+UBSan CI coverage.
- An independently testable packed-panel GEMM experiment with reusable
  thread-local A/B scratch panels and AVX2/FMA plus scalar tail handling.

### Changed

- Stream cached value rows once per query head in a shared FP32, INT8 and
  INT4 decoder. Compare per-token output with `verify-batch.py --scores`.

- Avoid temporary string-pair allocation on every BPE merge lookup with
  transparent string-view keys; preserve rank and left-to-right behavior.
- Reserve decoded token output once and reject malformed vocabulary rows with
  extra columns; expand byte-level and merged-token regression coverage.
- Decode packed FP16 quantization scales exactly with local bit operations
  and power-of-two multiplication.

### Fixed

- Fill the FP32 KV cache directly from the projections used by prefill
  attention, avoiding duplicate normalization, projection and key rotation.

- Delay attention score narrowing until after scaling and use a wider
  RMSNorm reduction when the fast path cannot represent its normalizer.

- Reject oversized/deep or invalid safetensors JSON and overlapping, gapped or
  trailing tensor payloads; support valid Unicode escapes and UTF-8 names.
- Validate all model tensor shapes before allocation, and bound tokenizer
  vocabulary/string allocations by actual file bytes. Reject duplicate tokens
  and vocabularies that cannot represent the required token IDs.

### Changed

- Stream full-prompt causal attention in 64-score tiles with running
  normalization, eliminating the production sequence-squared score matrix.

- Share rotary position factors across query and key heads and across
  incremental decoder layers with bounded scratch storage.
- Recorded the negative packing result at 512 and 1024 and retained the faster
  register-blocked SIMD production kernel.
- Expanded the README with architecture, requirements, limitations, and a
  complete documentation map.

## [1.0.0]: 2026-07-30

### Added
- Real llama2.c checkpoint/tokenizer support with grouped-query attention,
  shared or separate classifiers, bounded pread-based cold loading, and
  deterministic TinyLlama 1.1B validation.
- End-to-end INT8/INT4 transformer storage and generation, AVX2/FMA block-32
  decode kernels, fp32 sensitive tensors, runtime storage accounting, and
  coherent real-model proof.
- Persistent row-worker pools for the full decode path, CLI thread/quant/stats
  controls, and CI smoke coverage for fp32, INT8, and INT4 checkpoint routes.
- Hash-pinned real-model verification and an honest TinyLlama comparison
  against official llama.cpp b10194/Q4_0 artifacts.
- Milestone 6 engineering pass: dependency-free row-parallel GEMM and matvec
  kernels, awkward-row/thread-count correctness coverage, reproducible scaling
  tables with efficiency, a warning-as-error build, and a checked-in CLI demo.
- Milestone 5 kernel layer: blocked symmetric INT8/INT4 quantisation with fp16
  scales, explicit low-nibble-first signed INT4 packing, in-loop dequantized
  matvec/matmul, and a stable perplexity calculator.
- Theoretically bounded round-trip and matmul differential tests across odd
  dimensions and block boundaries, byte-exact packing checks, storage accounting,
  and a deterministic fp32/INT8/INT4 synthetic perplexity comparison.
- Milestone 4: a fully preallocated `[layer][head][position][head_dim]` KV
  cache, matrix-shaped prompt prefill, streaming incremental decode, absolute
  RoPE position tracking, and cached generation as the CLI default.
- Randomized hidden-state and four-prompt token-ID differential tests against
  full-prefix recomputation, exact cache-size validation, and separate measured
  prefill/decode reporting across context lengths.
- Milestone 3 engine path: a read-only memory-mapped F32 safetensors parser,
  strict tensor/config validation, conventional Llama weight-name mapping and
  explicit layout transposition, autoregressive generation, deterministic
  greedy and seeded temperature/top-p sampling, and a model CLI.
- A reproducible two-layer synthetic checkpoint and byte-BPE fixture that
  generates `Hi!`, plus CI coverage for regeneration, malformed-file rejection,
  and command-line generation without downloads.
- Milestone 2: validated model configuration, row-major multi-head causal
  attention, pre-normalized decoder blocks, deterministic layer stacks, and a
  byte-level BPE tokenizer with hex-encoded vocabulary/merge files.
- Transformer proofs covering a checked-in identity-attention fixture,
  future-token perturbation (causal mask), two-layer optimized/reference
  agreement, finite deterministic output, and lossless ASCII/UTF-8 tokenization.
- Milestone 1: stable row-wise softmax, RMSNorm, SiLU/SwiGLU, RoPE for query
  and key, residual add, and a decode-shaped matvec path, each kept beside a
  scalar/double-precision reference.
- Correctness fixtures at vector-width edges (7, 8, 9, 33, 64), large-logit
  softmax stability, and hand-computed RMSNorm, SwiGLU, RoPE, and residual
  checks, verified with and without AVX2.
- Milestone 0: the compute core: an aligned, move-only `Matrix`, and three
  matmul kernels (naive, cache-blocked, and a register-blocked AVX2+FMA
  micro-kernel holding a 4×16 output tile in 8 YMM accumulators), with scalar
  fallbacks and `__AVX2__`/`__FMA__` guards.
- A correctness harness that verifies every kernel against the naive reference
  at sizes 1, 7, 8, 9, 64, 96 (deliberately including non-multiples of the
  vector width and the micro-kernel tile) before any timing is reported.
- A benchmark driver reporting ms, GFLOP/s, and speedup with stated conditions.
  Measured on one core at 512³: **2.98 → 56.77 → 144.23 GFLOP/s (48.4×)**.
- Build system (`make all` / `run` / `test` / `bench` / `clean`) with a portable
  `ARCH` override, and CI that gates on a warning-free build plus correctness.
- Documentation set under `docs/` (kernels, transformer, KV cache, quantisation,
  testing/benchmarking, glossary), 3 ADRs, 7 milestone specs, and the
  `AGENTS.md` operating manual.

## [0.1.0]: milestone 0
- First working version: a correctness-gated, benchmarked matmul compute core.
