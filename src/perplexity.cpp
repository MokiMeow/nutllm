#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "perplexity.hpp"
#include "kvcache.hpp"
#include "matmul.hpp"
#include "quant_model.hpp"

namespace {

double target_loss(const float *logits, size_t columns, size_t target, size_t *prediction = nullptr) {
    if (target >= columns)
        throw std::out_of_range("perplexity: target out of range");
    const float *peak = std::max_element(logits, logits + columns);
    if (prediction)
        *prediction = size_t(peak - logits);
    const double maximum = *peak;
    double tail = 0.0;
    for (size_t column = 0; column < columns; ++column) {
        if (!std::isfinite(logits[column]))
            throw std::runtime_error("perplexity: non-finite logit");
        if (logits + column != peak)
            tail += std::exp(double(logits[column]) - maximum);
    }
    return std::log1p(tail) + (maximum - double(logits[target]));
}

template <typename Model, typename Decode>
PromptScore score(const Model &model, const std::vector<int> &tokens,
                  size_t threads, Decode decode, bool details) {
    if (tokens.size() < 2)
        throw std::invalid_argument("score: prompt needs at least two tokens after tokenization");
    if (tokens.size() > model.config.max_seq)
        throw std::length_error("score: prompt exceeds model context");
    if (threads == 0)
        throw std::invalid_argument("score: zero threads");
    for (int token : tokens)
        if (token < 0 || size_t(token) >= model.config.vocab_size)
            throw std::out_of_range("score: token id out of range");

    const size_t count = tokens.size() - 1;
    KVCache cache(model.config, count);
    std::vector<float> normalized(model.config.dim), logits(model.config.vocab_size);
    PromptScore result{};
    if (details)
        result.details.reserve(count);
    double nll = 0.0;
    for (size_t position = 0; position < count; ++position) {
        const auto hidden = decode(model, tokens[position], cache, threads);
        rmsnorm(hidden.data(), model.final_norm.data(), normalized.data(), model.config.dim, 1e-5f);
        matvec_threaded(model.output_weights(), normalized.data(), logits.data(), threads);
        const size_t target = size_t(tokens[position + 1]);
        size_t predicted;
        const double loss = target_loss(logits.data(), logits.size(), target, &predicted);
        if (details)
            result.details.push_back({target, predicted, loss});
        nll += loss;
    }
    const double mean = nll / double(count);
    const double ppl = std::exp(mean);
    if (!std::isfinite(ppl))
        throw std::overflow_error("score: perplexity exceeds numeric range");
    result.scored_tokens = count;
    result.mean_nll = mean;
    result.perplexity = ppl;
    return result;
}

} // namespace

PromptScore score_prompt(const ModelWeights &model, const std::vector<int> &tokens,
                         size_t threads, bool details) {
    return score(model, tokens, threads, decode_token, details);
}

PromptScore score_prompt(const QuantizedModelWeights &model,
                         const std::vector<int> &tokens, size_t threads, bool details) {
    return score(model, tokens, threads, decode_quantized_token, details);
}

double perplexity(const Matrix &logits, const std::vector<size_t> &targets) {
    if (targets.size() != logits.rows() || targets.empty())
        throw std::invalid_argument("perplexity: target count mismatch");
    double sum = 0.0;
    for (size_t row = 0; row < logits.rows(); ++row)
        sum += target_loss(logits.data() + row * logits.cols(), logits.cols(), targets[row]);
    return std::exp(sum / double(logits.rows()));
}
