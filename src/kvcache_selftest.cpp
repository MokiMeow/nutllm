#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

#include "generate.hpp"
#include "kvcache.hpp"
#include "matmul.hpp"
#include "selftest.hpp"

namespace {

void fill_random(Matrix &matrix, std::mt19937 &rng, float scale) {
    std::uniform_real_distribution<float> distribution(-scale, scale);
    for (size_t index = 0; index < matrix.size(); index++)
        matrix.data()[index] = distribution(rng);
}

void randomize_model(ModelWeights &model) {
    std::mt19937 rng(20260725);
    fill_random(model.embeddings, rng, 0.5f);
    fill_random(model.lm_head, rng, 0.2f);
    for (LayerWeights &layer : model.layers) {
        fill_random(layer.query, rng, 0.2f);
        fill_random(layer.key, rng, 0.2f);
        fill_random(layer.value, rng, 0.2f);
        fill_random(layer.output, rng, 0.2f);
        fill_random(layer.gate, rng, 0.2f);
        fill_random(layer.up, rng, 0.2f);
        fill_random(layer.down, rng, 0.2f);
        for (float &weight : layer.attention_norm)
            weight = 1.0f;
        for (float &weight : layer.ffn_norm)
            weight = 1.0f;
    }
}

Matrix uncached_hidden(const ModelWeights &model,
                       const std::vector<int> &tokens) {
    Matrix embedded(tokens.size(), model.config.dim);
    for (size_t row = 0; row < tokens.size(); row++)
        std::memcpy(
            embedded.data() + row * model.config.dim,
            model.embeddings.data() + size_t(tokens[row]) * model.config.dim,
            model.config.dim * sizeof(float));
    Matrix hidden(tokens.size(), model.config.dim);
    decoder_stack(embedded, model.layers, model.config, hidden);
    return hidden;
}

float last_row_diff(const Matrix &reference,
                    const std::vector<float> &candidate) {
    float worst = 0.0f;
    const float *last =
        reference.data() + (reference.rows() - 1) * reference.cols();
    for (size_t index = 0; index < reference.cols(); index++)
        worst = std::max(worst, std::fabs(last[index] - candidate[index]));
    return worst;
}

bool prefill_slots_match(const ModelWeights &model,
                         const std::vector<int> &tokens, const KVCache &cache) {
    const ModelConfig &config = model.config;
    const LayerWeights &layer = model.layers.front();
    Matrix normalized(tokens.size(), config.dim);
    Matrix keys(tokens.size(), config.kv_dim());
    Matrix values(tokens.size(), config.kv_dim());
    for (size_t position = 0; position < tokens.size(); position++) {
        const float *embedding =
            model.embeddings.data() + size_t(tokens[position]) * config.dim;
        rmsnorm_reference(embedding, layer.attention_norm.data(),
                          normalized.data() + position * config.dim,
                          config.dim, 1e-5f);
    }
    matmul_naive(normalized, layer.key, keys);
    matmul_naive(normalized, layer.value, values);

    std::vector<float> unused_query(config.head_dim, 0.0f);
    for (size_t position = 0; position < tokens.size(); position++) {
        for (size_t head = 0; head < config.effective_kv_heads(); head++) {
            const size_t offset =
                position * config.kv_dim() + head * config.head_dim;
            float *expected_key = keys.data() + offset;
            rope_reference(unused_query.data(), expected_key, 1,
                           config.head_dim, position);
            for (size_t lane = 0; lane < config.head_dim; lane++) {
                const float key_error =
                    std::fabs(cache.key(0, head, position)[lane] - expected_key[lane]);
                const float value_error = std::fabs(
                    cache.value(0, head, position)[lane] - values.data()[offset + lane]);
                if (!(key_error < 1e-6f && value_error < 1e-6f))
                    return false;
            }
        }
    }
    return true;
}

// Independent scalar oracle. Read each lane separately through the checked
// accessors, including when several queries share the same KV head.
bool cached_attention_matches() {
    std::mt19937 rng(37);
    for (size_t kv_heads : {1u, 2u, 4u}) {
        const ModelConfig config{2, 4, 40, 10, 64, 32, 256, 31, kv_heads};
        KVCache cache(config, 131);
        Matrix keys(cache.capacity(), config.kv_dim());
        Matrix values(cache.capacity(), config.kv_dim());
        Matrix query(1, config.dim);
        fill_random(keys, rng, 4.0f);
        fill_random(values, rng, 1.0f);
        fill_random(query, rng, 4.0f);
        for (size_t t = 0; t < cache.capacity(); ++t)
            cache.store(1, t, keys.data() + t * config.kv_dim(),
                        values.data() + t * config.kv_dim());
        std::vector<float> output(config.dim);
        // Exercise a full history then rewind over populated, now stale slots.
        for (size_t t : {130u, 64u, 63u, 1u, 0u}) {
            cache.set_length(t);
            cache.attend(1, query.data(), output.data());
            if (cache.length() != t)
                return false;
            for (size_t h = 0; h < config.heads; ++h) {
                const size_t kv = h * kv_heads / config.heads;
                const size_t base = h * config.head_dim;
                std::vector<double> weights(t + 1);
                for (size_t i = 0; i <= t; ++i) {
                    const float *key = cache.key(1, kv, i);
                    for (size_t d = 0; d < config.head_dim; ++d)
                        weights[i] += double(query.data()[base + d]) * key[d];
                    weights[i] /= std::sqrt(double(config.head_dim));
                }
                const double peak = *std::max_element(weights.begin(), weights.end());
                double total = 0.0;
                for (double &weight : weights) {
                    weight = std::exp(weight - peak);
                    total += weight;
                }
                for (size_t d = 0; d < config.head_dim; ++d) {
                    double expected = 0.0;
                    for (size_t i = 0; i <= t; ++i)
                        expected += weights[i] * cache.value(1, kv, i)[d];
                    if (!(std::fabs(expected / total - output[base + d]) < 1e-5))
                        return false;
                }
            }
        }
        cache.set_length(cache.capacity());
        try {
            cache.attend(1, query.data(), output.data());
            return false;
        } catch (const std::length_error &) {}
    }
    return true;
}

} // namespace

bool run_kvcache_selftests() {
    try {
        const ModelConfig config{2, 4, 8, 2, 12, 8, 16, 7, 2};
        ModelWeights random_model(config);
        randomize_model(random_model);
        KVCache cache(config);
        const std::vector<int> prefix{0, 1, 2};
        Matrix cached_prefix =
            prefill_tokens(random_model, prefix, cache);
        const bool slots_ok = prefill_slots_match(random_model, prefix, cache);
        Matrix reference_prefix = uncached_hidden(random_model, prefix);
        std::vector<float> cached_prefix_last(config.dim);
        std::memcpy(
            cached_prefix_last.data(),
            cached_prefix.data() +
                (cached_prefix.rows() - 1) * cached_prefix.cols(),
            config.dim * sizeof(float));
        const float prefill_diff =
            last_row_diff(reference_prefix, cached_prefix_last);

        const std::vector<float> cached_next =
            decode_token(random_model, 3, cache, 3);
        const std::vector<int> extended{0, 1, 2, 3};
        Matrix reference_next = uncached_hidden(random_model, extended);
        const float decode_diff = last_row_diff(reference_next, cached_next);
        const size_t expected_bytes =
            2 * config.layers * config.max_seq * config.kv_dim() *
            sizeof(float);
        const bool layout_ok =
            cache.length() == extended.size() &&
            cache.memory_bytes() == expected_bytes;
        KVCache bounded(config, extended.size());
        (void)prefill_tokens(random_model, prefix, bounded);
        const auto bounded_next = decode_token(random_model, 3, bounded, 3);
        bool bounds_ok = bounded.capacity() == extended.size() &&
                         bounded.length() == extended.size() &&
                         bounded.memory_bytes() == expected_bytes / 4 &&
                         bounded_next == cached_next;
        try {
            (void)decode_token(random_model, 4, bounded);
            bounds_ok = false;
        } catch (const std::length_error &) {
            bounds_ok = bounds_ok && bounded.length() == extended.size();
        }
        try {
            (void)prefill_tokens(random_model, {0, 1, 2, 3, 4}, bounded);
            bounds_ok = false;
        } catch (const std::invalid_argument &) {
            bounds_ok = bounds_ok && bounded.length() == extended.size();
        }
        random_model.layers.back().attention_norm.clear();
        bool failed_prefill_hidden = false;
        try {
            (void)prefill_tokens(random_model, prefix, cache);
        } catch (const std::invalid_argument &) {
            failed_prefill_hidden = cache.length() == 0;
        }

        ModelWeights tiny =
            load_model("tests/fixtures/tiny.safetensors");
        SamplingConfig sampling;
        sampling.max_tokens = 8;
        SamplingConfig threaded_sampling = sampling;
        threaded_sampling.threads = 3;
        bool token_ids_ok = true;
        for (const std::vector<int> &prompt :
             {std::vector<int>{0}, std::vector<int>{1},
              std::vector<int>{2}, std::vector<int>{0, 1}}) {
            token_ids_ok =
                token_ids_ok &&
                generate_tokens(tiny, prompt, sampling) ==
                    generate_tokens_cached(tiny, prompt, sampling) &&
                generate_tokens_cached(tiny, prompt, sampling) ==
                    generate_tokens_cached(tiny, prompt,
                                           threaded_sampling);
        }

        const bool numerical_ok =
            prefill_diff < 1e-5f && decode_diff < 1e-5f;
        std::printf(
            "  %s kv cache differential       prefill=%.2e decode=%.2e\n",
            numerical_ok ? "ok" : "FAIL", double(prefill_diff),
            double(decode_diff));
        std::printf(
            "  %s cached/uncached token ids  prompts=4 bytes=%zu\n",
            token_ids_ok && layout_ok ? "ok" : "FAIL", cache.memory_bytes());
        std::printf("  %s cached prefill K/V slots\n", slots_ok ? "ok" : "FAIL");
        std::printf("  %s failed prefill keeps cache empty\n",
                    failed_prefill_hidden ? "ok" : "FAIL");
        std::printf("  %s bounded cache capacity and decode\n", bounds_ok ? "ok" : "FAIL");
        const bool attention_ok = cached_attention_matches();
        std::printf("  %s cached attention vs FP64 across head sharing and rewinds\n",
                    attention_ok ? "ok" : "FAIL");
        return attention_ok && numerical_ok && token_ids_ok && layout_ok && slots_ok &&
               failed_prefill_hidden && bounds_ok;
    } catch (const std::exception &error) {
        std::printf("  FAIL kv cache selftest: %s\n", error.what());
        return false;
    }
}

void run_kvcache_benchmark() {
    using Clock = std::chrono::steady_clock;
    const ModelConfig config{1, 4, 64, 16, 128, 256, 256, 255};
    ModelWeights model(config);
    randomize_model(model);
    std::printf("\nkv-cache benchmark (1 layer, dim=64, 4 heads, 1 thread)\n");
    std::printf("  context   prefill tok/s   decode us/token\n");
    for (size_t length : {16u, 64u, 128u}) {
        std::vector<int> tokens(length);
        for (size_t index = 0; index < length; index++)
            tokens[index] = int(index % (config.vocab_size - 1));
        std::vector<double> prefill_times;
        std::vector<double> decode_times;
        for (size_t run = 0; run < 3; run++) {
            KVCache cache(config);
            const auto prefill_start = Clock::now();
            (void)prefill_tokens(model, tokens, cache);
            prefill_times.push_back(std::chrono::duration<double>(
                Clock::now() - prefill_start).count());
            const auto decode_start = Clock::now();
            (void)decode_token(model, 1, cache);
            decode_times.push_back(std::chrono::duration<double>(
                Clock::now() - decode_start).count());
        }
        std::sort(prefill_times.begin(), prefill_times.end());
        std::sort(decode_times.begin(), decode_times.end());
        std::printf("  %-9zu %12.0f %17.1f\n", length,
                    double(length) / prefill_times[1],
                    decode_times[1] * 1e6);
    }
    KVCache cache(config);
    std::printf("  allocated cache: %zu bytes (2*L*S*D*sizeof(float))\n",
                cache.memory_bytes());
}
