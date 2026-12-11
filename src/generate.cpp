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
#include <numeric>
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
    using Candidate = std::pair<float, size_t>;
    std::vector<Candidate> probabilities;
    const auto more_likely = [&logits](const auto &left, const auto &right) {
        if (logits[left.second] != logits[right.second])
            return logits[left.second] > logits[right.second];
        return left.second < right.second;
    };
    const auto probability_for = [&](size_t token, float maximum) {
        const float probability = std::exp((logits[token] - maximum) / sampling.temperature);
        if (!std::isfinite(probability))
            throw std::runtime_error("sampling: non-finite probability");
        return probability;
    };
    const bool bounded = sampling.top_k > 0 && sampling.top_k < logits.size();
    double total = 0.0;
    if (bounded) {
        probabilities.reserve(sampling.top_k);
        for (size_t token = 0; token < logits.size(); token++) {
            if (std::isnan(logits[token]))
                throw std::runtime_error("sampling: non-finite probability");
            const Candidate candidate{0.0f, token};
            if (probabilities.size() < sampling.top_k) {
                probabilities.push_back(candidate);
                std::push_heap(probabilities.begin(), probabilities.end(), more_likely);
            } else if (more_likely(candidate, probabilities.front())) {
                std::pop_heap(probabilities.begin(), probabilities.end(), more_likely);
                probabilities.back() = candidate;
                std::push_heap(probabilities.begin(), probabilities.end(), more_likely);
            }
        }
        std::sort_heap(probabilities.begin(), probabilities.end(), more_likely);
        const float maximum = logits[probabilities.front().second];
        // Nucleus sampling uses the retained mass in descending score order.
        for (auto &candidate : probabilities) {
            candidate.first = probability_for(candidate.second, maximum);
            total += candidate.first;
        }
    } else {
        const float maximum = *std::max_element(logits.begin(), logits.end());
        probabilities.reserve(logits.size());
        for (size_t token = 0; token < logits.size(); token++) {
            const float probability = probability_for(token, maximum);
            probabilities.emplace_back(probability, token);
            total += probability;
        }
        std::sort(probabilities.begin(), probabilities.end(), more_likely);
    }
    if (!(total > 0.0))
        throw std::runtime_error("sampling: zero probability mass");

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

    const float inf = std::numeric_limits<float>::infinity();
    const std::vector<float> logits{-3.0f, 7.0f, 1.0f, 0.0f, 7.0f,
                                    1.0f, -4.0f, -0.0f, -inf};
    const std::vector<size_t> ranked{1, 4, 2, 5, 3, 7, 0, 6, 8};
    bool equivalent = true;
    for (size_t k = 1; k < logits.size(); k++) {
        std::vector<float> retained;
        for (size_t index = 0; index < k; index++)
            retained.push_back(logits[ranked[index]]);
        for (float top_p : {0.49f, 0.8f, 1.0f}) {
            sampling.temperature = 4.0f;
            sampling.top_p = top_p;
            sampling.top_k = k;
            SamplingConfig reference = sampling;
            reference.top_k = 0;
            std::mt19937 actual_rng(42), reference_rng(42);
            for (size_t draw = 0; draw < 128; draw++) {
                const size_t actual = choose_token(logits, sampling, actual_rng);
                const size_t expected = choose_token(retained, reference, reference_rng);
                equivalent &= actual == ranked[expected];
            }
        }
    }
    sampling.top_k = 1;
    for (const auto &invalid : {std::vector<float>{1.0f, std::numeric_limits<float>::quiet_NaN()},
                                std::vector<float>{0.0f, inf}, std::vector<float>{-inf, -inf}}) {
        try {
            (void)choose_token(invalid, sampling, rng);
            equivalent = false;
        } catch (const std::runtime_error &error) {
            equivalent &= std::strcmp(error.what(), "sampling: non-finite probability") == 0;
        }
    }
    std::printf("  %s bounded top-k matches sorted reference draws and rejects invalid logits\n",
                equivalent ? "ok" : "FAIL");
    return pass && equivalent;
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

namespace {

std::vector<float> prefill_last(const ModelWeights &model,
                                const std::vector<int> &prompt,
                                KVCache &cache, size_t threads) {
    const Matrix hidden = prefill_tokens(model, prompt, cache, threads);
    const float *last = hidden.data() + (hidden.rows() - 1) * model.config.dim;
    return {last, last + model.config.dim};
}

std::vector<float> prefill_last(const QuantizedModelWeights &model,
                                const std::vector<int> &prompt,
                                KVCache &cache, size_t threads) {
    return prefill_quantized(model, prompt, cache, threads);
}

std::vector<float> decode_next(const ModelWeights &model, int token,
                                KVCache &cache, size_t threads) {
    return decode_token(model, token, cache, threads);
}

std::vector<float> decode_next(const QuantizedModelWeights &model, int token,
                                KVCache &cache, size_t threads) {
    return decode_quantized_token(model, token, cache, threads);
}

using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

void validate_prompt(const ModelConfig &config, const std::vector<int> &prompt) {
    if (prompt.empty() || prompt.size() > config.max_seq)
        throw std::invalid_argument("generation: invalid prompt length");
    for (int token : prompt)
        if (token < 0 || size_t(token) >= config.vocab_size)
            throw std::out_of_range("generation: token id out of range");
}

size_t planned_cache_capacity(const ModelConfig &config, size_t prompt_length,
                              size_t max_tokens) {
    return prompt_length + std::min(max_tokens, config.max_seq - prompt_length);
}

template <typename Model>
GenerationResult generate_branch(const Model &model, const std::vector<int> &prompt,
                                 std::vector<float> &prompt_hidden,
                                 size_t prefix_length, KVCache &cache,
                                 const SamplingConfig &sampling) {
    const auto prefill_start = Clock::now();
    if (prefix_length == 0) {
        prompt_hidden = prefill_last(model, prompt, cache, sampling.threads);
    } else {
        // Earlier positions stay intact. Reset the visible length so the
        // previous branch's suffix is never attended to by this branch.
        cache.set_length(prefix_length);
        // A complete match is a duplicate. Keep its final prompt state
        // separate from generated tokens so we can reuse it directly.
        for (size_t i = prefix_length; i < prompt.size(); i++)
            prompt_hidden = decode_next(model, prompt[i], cache, sampling.threads);
    }
    GenerationResult result;
    result.stats.prefill_tokens = prompt.size() - prefix_length;
    result.stats.reused_prefix_tokens = prefix_length;
    result.stats.kv_cache_bytes = cache.memory_bytes();
    result.stats.prefill_seconds = seconds_since(prefill_start);

    std::vector<float> normalized(model.config.dim);
    std::vector<float> logits(model.config.vocab_size);
    std::mt19937 rng(sampling.seed);
    std::vector<float> decoded;
    const auto decode_start = Clock::now();
    while (result.tokens.size() < sampling.max_tokens &&
           cache.length() < cache.capacity()) {
        const auto &hidden = result.tokens.empty() ? prompt_hidden : decoded;
        rmsnorm(hidden.data(), model.final_norm.data(), normalized.data(),
                model.config.dim, 1e-5f);
        matvec_threaded(model.output_weights(), normalized.data(),
                        logits.data(), sampling.threads);
        const size_t token = choose_token(logits, sampling, rng);
        if (token == model.config.eos_token)
            break;
        result.tokens.push_back(int(token));
        decoded = decode_next(model, int(token), cache, sampling.threads);
    }
    result.stats.generated_tokens = result.tokens.size();
    result.stats.decode_seconds = seconds_since(decode_start);
    return result;
}

template <typename Model>
std::vector<int> generate_single(const Model &model, const std::vector<int> &prompt,
                                 const SamplingConfig &sampling, GenerationStats *stats) {
    model.config.validate();
    validate_prompt(model.config, prompt);
    validate_sampling(sampling);
    KVCache cache(model.config,
                  planned_cache_capacity(model.config, prompt.size(), sampling.max_tokens));
    std::vector<float> prompt_hidden;
    auto result = generate_branch(model, prompt, prompt_hidden, 0, cache, sampling);
    if (stats != nullptr)
        *stats = result.stats;
    return std::move(result.tokens);
}

template <typename Model>
std::vector<GenerationResult> generate_batch(
    const Model &model, const std::vector<std::vector<int>> &prompts,
    const SamplingConfig &sampling) {
    if (prompts.empty())
        return {};
    model.config.validate();
    validate_sampling(sampling);
    size_t longest_prompt = 0;
    for (const auto &prompt : prompts) {
        validate_prompt(model.config, prompt);
        longest_prompt = std::max(longest_prompt, prompt.size());
    }

    // Lexicographic order puts every shared token prefix in one contiguous
    // range. The preceding prompt therefore has the longest reusable prefix
    // of any prompt already processed, even across nested groups.
    std::vector<size_t> order(prompts.size());
    std::iota(order.begin(), order.end(), size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return prompts[a] < prompts[b];
    });
    KVCache cache(model.config,
                  planned_cache_capacity(model.config, longest_prompt, sampling.max_tokens));
    std::vector<float> prompt_hidden;
    std::vector<GenerationResult> results(prompts.size());
    for (size_t i = 0; i < order.size(); i++) {
        const auto &prompt = prompts[order[i]];
        size_t shared = 0;
        if (i > 0) {
            const auto &previous = prompts[order[i - 1]];
            shared = size_t(std::mismatch(prompt.begin(), prompt.end(),
                                          previous.begin(), previous.end()).first - prompt.begin());
        }
        results[order[i]] = generate_branch(model, prompt, prompt_hidden,
                                             shared, cache, sampling);
    }
    return results;
}

} // namespace

std::vector<int> generate_tokens_cached(const ModelWeights &model,
                                        const std::vector<int> &prompt,
                                        const SamplingConfig &sampling,
                                        GenerationStats *stats) {
    return generate_single(model, prompt, sampling, stats);
}

std::vector<int> generate_tokens_cached(const QuantizedModelWeights &model,
                                        const std::vector<int> &prompt,
                                        const SamplingConfig &sampling,
                                        GenerationStats *stats) {
    return generate_single(model, prompt, sampling, stats);
}

std::vector<GenerationResult> generate_prompts(
    const ModelWeights &model, const std::vector<std::vector<int>> &prompts,
    const SamplingConfig &sampling) {
    return generate_batch(model, prompts, sampling);
}

std::vector<GenerationResult> generate_prompts(
    const QuantizedModelWeights &model, const std::vector<std::vector<int>> &prompts,
    const SamplingConfig &sampling) {
    return generate_batch(model, prompts, sampling);
}
