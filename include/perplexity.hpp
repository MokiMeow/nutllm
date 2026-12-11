#pragma once

#include <cstddef>
#include <vector>

#include "tensor.hpp"

struct ModelWeights;
struct QuantizedModelWeights;

struct TokenScore {
    size_t expected;
    size_t predicted;
    double nll;
};

struct PromptScore {
    size_t scored_tokens;
    double mean_nll;
    double perplexity;
    std::vector<TokenScore> details;
};

PromptScore score_prompt(const ModelWeights &model, const std::vector<int> &tokens,
                         size_t threads, bool details = false);
PromptScore score_prompt(const QuantizedModelWeights &model,
                         const std::vector<int> &tokens, size_t threads, bool details = false);

double perplexity(const Matrix &logits,
                  const std::vector<size_t> &targets);
