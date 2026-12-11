#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "loader.hpp"

struct QuantizedModelWeights;

struct SamplingConfig {
    size_t max_tokens = 32;
    float temperature = 0.0f;
    float top_p = 1.0f;
    uint32_t seed = 1;
    size_t threads = 1;
    size_t top_k = 0; // Zero keeps the full vocabulary.
};

struct GenerationStats {
    size_t prefill_tokens = 0;
    size_t generated_tokens = 0;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    size_t reused_prefix_tokens = 0;
    size_t kv_cache_bytes = 0;
};

struct GenerationResult {
    std::vector<int> tokens;
    GenerationStats stats;
};

// Reuse shared token prefixes across groups and return independent continuations
// in input order. Each prompt starts from the same configured seed.
std::vector<GenerationResult> generate_prompts(
    const ModelWeights &model, const std::vector<std::vector<int>> &prompts,
    const SamplingConfig &sampling);
std::vector<GenerationResult> generate_prompts(
    const QuantizedModelWeights &model, const std::vector<std::vector<int>> &prompts,
    const SamplingConfig &sampling);

std::vector<int> generate_tokens(const ModelWeights &model,
                                 const std::vector<int> &prompt,
                                 const SamplingConfig &sampling);
std::vector<int> generate_tokens_cached(const ModelWeights &model,
                                        const std::vector<int> &prompt,
                                        const SamplingConfig &sampling,
                                        GenerationStats *stats = nullptr);
std::vector<int> generate_tokens_cached(const QuantizedModelWeights &model,
                                        const std::vector<int> &prompt,
                                        const SamplingConfig &sampling,
                                        GenerationStats *stats = nullptr);
