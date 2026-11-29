/* Autoregressive generation without a KV cache.
 *
 * Milestone 3 intentionally recomputes the prefix each step. Milestone 4
 * replaces that quadratic history work while retaining this path as the
 * differential reference. */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>

#include "generate.hpp"
#include "kvcache.hpp"
#include "matmul.hpp"
#include "ops.hpp"
#include "quant_model.hpp"
#include "selftest.hpp"

namespace {

void validate_sampling(const SamplingConfig &sampling) {
    if (sampling.threads == 0)
        throw std::invalid_argument("generation: zero threads");
    if (!std::isfinite(sampling.temperature) ||
        !(sampling.top_p > 0.0f && sampling.top_p <= 1.0f))
        throw std::invalid_argument("sampling: invalid temperature or top-p");
}

size_t choose_token(const std::vector<float> &logits,
                    const SamplingConfig &sampling, std::mt19937 &rng) {
    if (logits.empty())
        throw std::invalid_argument("sampling: empty logits");
    if (sampling.temperature <= 0.0f)
        return size_t(std::max_element(logits.begin(), logits.end()) -
                      logits.begin());
    const float maximum = *std::max_element(logits.begin(), logits.end());
    std::vector<std::pair<float, size_t>> probabilities;
    probabilities.reserve(logits.size());
    double total = 0.0;
    for (size_t token = 0; token < logits.size(); token++) {
        const float probability =
            std::exp((logits[token] - maximum) / sampling.temperature);
        if (!std::isfinite(probability))
            throw std::runtime_error("sampling: non-finite probability");
        probabilities.emplace_back(probability, token);
        total += probability;
    }
    if (!(total > 0.0))
        throw std::runtime_error("sampling: zero probability mass");
    const auto more_likely = [&logits](const auto &left, const auto &right) {
        if (logits[left.second] != logits[right.second])
            return logits[left.second] > logits[right.second];
        return left.second < right.second;
    };
    if (sampling.top_k > 0 && sampling.top_k < probabilities.size()) {
        std::partial_sort(probabilities.begin(),
                          probabilities.begin() + sampling.top_k,
                          probabilities.end(), more_likely);
        probabilities.resize(sampling.top_k);
        // Nucleus sampling uses the probability mass remaining after top-k.
        total = 0.0;
        for (const auto &candidate : probabilities)
            total += candidate.first;
    } else {
        std::sort(probabilities.begin(), probabilities.end(), more_likely);
    }

    const double cutoff = sampling.top_p * total;
    double nucleus = 0.0;
    size_t count = 0;
    do {
        nucleus += probabilities[count].first;
        count++;
    } while (count < probabilities.size() && nucleus < cutoff);

    std::uniform_real_distribution<double> draw(0.0, nucleus);
    const double target = draw(rng);
    double cumulative = 0.0;
    for (size_t index = 0; index < count; index++) {
        cumulative += probabilities[index].first;
        if (target < cumulative)
            return probabilities[index].second;
    }
    return probabilities[count - 1].second;
}

void logits_for_prefix(const ModelWeights &model,
                       const std::vector<int> &tokens,
                       std::vector<float> &logits) {
    if (tokens.empty() || tokens.size() > model.config.max_seq)
        throw std::invalid_argument("generation: invalid prefix length");
    Matrix embedded(tokens.size(), model.config.dim);
    for (size_t row = 0; row < tokens.size(); row++) {
        if (tokens[row] < 0 ||
            size_t(tokens[row]) >= model.config.vocab_size)
            throw std::out_of_range("generation: token id out of range");
        const float *source =
            model.embeddings.data() + size_t(tokens[row]) * model.config.dim;
        std::memcpy(embedded.data() + row * model.config.dim, source,
                    model.config.dim * sizeof(float));
    }
    Matrix hidden(tokens.size(), model.config.dim);
    decoder_stack(embedded, model.layers, model.config, hidden);
    std::vector<float> normalized(model.config.dim);
    rmsnorm(hidden.data() + (tokens.size() - 1) * model.config.dim,
            model.final_norm.data(), normalized.data(), model.config.dim,
            1e-5f);
    matvec(model.output_weights(), normalized.data(), logits.data());
}

} // namespace

bool run_sampling_selftests() {
    const std::vector<float> tied{0.0f, 4.0f, 4.0f, 4.0f};
    SamplingConfig sampling;
    sampling.temperature = 1.0f;
    sampling.top_k = 2;
    std::mt19937 rng(42);
    bool first = false;
    bool second = false;
    bool valid = true;
    for (size_t draw = 0; draw < 64; draw++) {
        const size_t token = choose_token(tied, sampling, rng);
        first |= token == 1;
        second |= token == 2;
        valid &= token == 1 || token == 2;
    }
    sampling.top_p = 0.49f;
    for (size_t draw = 0; draw < 64; draw++)
        valid &= choose_token(tied, sampling, rng) == 1;
    const bool pass = valid && first && second;
    std::printf("  %s top-k ties and top-p over the retained mass\n",
                pass ? "ok" : "FAIL");
    return pass;
}

std::vector<int> generate_tokens(const ModelWeights &model,
                                 const std::vector<int> &prompt,
                                 const SamplingConfig &sampling) {
    model.config.validate();
    if (prompt.empty())
        throw std::invalid_argument("generation: prompt cannot be empty");
    validate_sampling(sampling);
    if (prompt.size() > model.config.max_seq)
        throw std::length_error("generation: prompt exceeds context");

    std::vector<int> context = prompt;
    std::vector<int> generated;
    std::vector<float> logits(model.config.vocab_size);
    std::mt19937 rng(sampling.seed);
    while (generated.size() < sampling.max_tokens &&
           context.size() < model.config.max_seq) {
        logits_for_prefix(model, context, logits);
        const size_t token = choose_token(logits, sampling, rng);
        if (token == model.config.eos_token)
            break;
        generated.push_back(int(token));
        context.push_back(int(token));
    }
    return generated;
}

std::vector<int> generate_tokens_cached(const ModelWeights &model,
                                        const std::vector<int> &prompt,
                                        const SamplingConfig &sampling,
                                        GenerationStats *stats) {
    model.config.validate();
    if (prompt.empty() || prompt.size() > model.config.max_seq)
        throw std::invalid_argument("generation: invalid prompt length");
    validate_sampling(sampling);

    KVCache cache(model.config);
    const auto prefill_start = std::chrono::steady_clock::now();
    Matrix hidden = prefill_tokens(model, prompt, cache, sampling.threads);
    const double prefill_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - prefill_start).count();
    std::vector<float> last(model.config.dim);
    std::memcpy(last.data(),
                hidden.data() + (hidden.rows() - 1) * model.config.dim,
                model.config.dim * sizeof(float));
    std::vector<float> normalized(model.config.dim);
    std::vector<float> logits(model.config.vocab_size);
    std::vector<int> generated;
    std::mt19937 rng(sampling.seed);
    const auto decode_start = std::chrono::steady_clock::now();
    while (generated.size() < sampling.max_tokens &&
           cache.length() < cache.capacity()) {
        rmsnorm(last.data(), model.final_norm.data(), normalized.data(),
                model.config.dim, 1e-5f);
        matvec_threaded(model.output_weights(), normalized.data(),
                        logits.data(), sampling.threads);
        const size_t token = choose_token(logits, sampling, rng);
        if (token == model.config.eos_token)
            break;
        generated.push_back(int(token));
        last = decode_token(model, int(token), cache, sampling.threads);
    }
    if (stats != nullptr) {
        stats->prefill_tokens = prompt.size();
        stats->generated_tokens = generated.size();
        stats->prefill_seconds = prefill_seconds;
        stats->decode_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - decode_start).count();
    }
    return generated;
}

std::vector<int> generate_tokens_cached(const QuantizedModelWeights &model,
                                        const std::vector<int> &prompt,
                                        const SamplingConfig &sampling,
                                        GenerationStats *stats) {
    model.config.validate();
    if (prompt.empty() || prompt.size() > model.config.max_seq)
        throw std::invalid_argument("generation: invalid prompt length");
    validate_sampling(sampling);

    KVCache cache(model.config);
    const auto prefill_start = std::chrono::steady_clock::now();
    std::vector<float> last =
        prefill_quantized(model, prompt, cache, sampling.threads);
    const double prefill_seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - prefill_start).count();
    std::vector<float> normalized(model.config.dim);
    std::vector<float> logits(model.config.vocab_size);
    std::vector<int> generated;
    std::mt19937 rng(sampling.seed);
    const auto decode_start = std::chrono::steady_clock::now();
    while (generated.size() < sampling.max_tokens &&
           cache.length() < cache.capacity()) {
        rmsnorm(last.data(), model.final_norm.data(), normalized.data(),
                model.config.dim, 1e-5f);
        matvec_threaded(model.output_weights(), normalized.data(),
                        logits.data(), sampling.threads);
        const size_t token = choose_token(logits, sampling, rng);
        if (token == model.config.eos_token)
            break;
        generated.push_back(int(token));
        last = decode_quantized_token(model, int(token), cache,
                                      sampling.threads);
    }
    if (stats != nullptr) {
        stats->prefill_tokens = prompt.size();
        stats->generated_tokens = generated.size();
        stats->prefill_seconds = prefill_seconds;
        stats->decode_seconds = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - decode_start).count();
    }
    return generated;
}
