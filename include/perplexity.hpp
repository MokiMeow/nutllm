#pragma once

#include <cstddef>
#include <vector>

#include "tensor.hpp"

struct ModelWeights;
struct QuantizedModelWeights;

struct PromptScore {
    size_t scored_tokens;
    double mean_nll;
    double perplexity;
};

PromptScore score_prompt(const ModelWeights &model, const std::vector<int> &tokens,
                         size_t threads);
PromptScore score_prompt(const QuantizedModelWeights &model,
                         const std::vector<int> &tokens, size_t threads);

double perplexity(const Matrix &logits,
                  const std::vector<size_t> &targets);
