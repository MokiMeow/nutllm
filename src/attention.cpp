/* Multi-head causal self-attention.
 *
 * Storage is row-major [sequence][head][head_dimension]. Batch is fixed at one
 * for this educational inference engine. Heads are contiguous slices of each
 * sequence row; they are a layout, not separate matrices. */

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "kvcache.hpp"
#include "matmul.hpp"
#include "model.hpp"
#include "ops.hpp"

void ModelConfig::validate() const {
    const size_t configured_kv_heads = effective_kv_heads();
    if (layers == 0 || heads == 0 || dim == 0 || head_dim == 0 ||
        ffn_dim == 0 || vocab_size == 0 || max_seq == 0 ||
        heads > std::numeric_limits<size_t>::max() / head_dim ||
        heads * head_dim != dim || head_dim % 2 != 0 ||
        vocab_size > size_t(std::numeric_limits<int>::max()) ||
        eos_token >= vocab_size || configured_kv_heads == 0 ||
        configured_kv_heads > heads ||
        heads % configured_kv_heads != 0 ||
        configured_kv_heads >
            std::numeric_limits<size_t>::max() / head_dim)
        throw std::invalid_argument("model config: invalid dimensions");
}

LayerWeights::LayerWeights(const ModelConfig &config)
    : query(config.dim, config.dim),
      key(config.dim, config.kv_dim()),
      value(config.dim, config.kv_dim()),
      output(config.dim, config.dim),
      gate(config.dim, config.ffn_dim),
      up(config.dim, config.ffn_dim),
      down(config.ffn_dim, config.dim),
      attention_norm(config.dim, 1.0f),
      ffn_norm(config.dim, 1.0f) {
    config.validate();
}

namespace {

void project(const Matrix &input, const Matrix &weights, Matrix &output,
             bool reference) {
    if (reference)
        matmul_naive(input, weights, output);
    else
        matmul_simd(input, weights, output);
}

void dense_context(const Matrix &query, const Matrix &key, const Matrix &value,
                   const ModelConfig &config, Matrix &context) {
    const size_t sequence = query.rows();
    const size_t kv_dim = config.kv_dim();
    const size_t query_heads_per_kv = config.heads / config.effective_kv_heads();
    const float inverse_scale = 1.0f / std::sqrt(float(config.head_dim));
    for (size_t head = 0; head < config.heads; head++) {
        const size_t kv_head = head / query_heads_per_kv;
        Matrix scores(sequence, sequence);
        for (size_t row = 0; row < sequence; row++) {
            for (size_t column = 0; column < sequence; column++) {
                if (column > row) {
                    scores.at(row, column) =
                        -std::numeric_limits<float>::infinity();
                    continue;
                }
                double dot = 0.0;
                for (size_t dimension = 0;
                     dimension < config.head_dim; dimension++) {
                    const size_t query_offset =
                        row * config.dim + head * config.head_dim + dimension;
                    const size_t key_offset =
                        column * kv_dim +
                        kv_head * config.head_dim + dimension;
                    dot += double(query.data()[query_offset]) *
                           double(key.data()[key_offset]);
                }
                scores.at(row, column) = scaled_attention_score(dot, inverse_scale);
            }
        }
        softmax_inplace(scores);

        for (size_t row = 0; row < sequence; row++) {
            for (size_t dimension = 0;
                 dimension < config.head_dim; dimension++) {
                double sum = 0.0;
                for (size_t column = 0; column <= row; column++) {
                    const size_t value_offset =
                        column * kv_dim +
                        kv_head * config.head_dim + dimension;
                    sum += double(scores.at(row, column)) *
                           double(value.data()[value_offset]);
                }
                const size_t context_offset =
                    row * config.dim + head * config.head_dim + dimension;
                context.data()[context_offset] = float(sum);
            }
        }
    }
}

constexpr size_t tile_size = 64;

void streamed_context_heads(const Matrix &query, const Matrix &key,
                            const Matrix &value, const ModelConfig &config,
                            Matrix &context, size_t first_head, size_t last_head) {
    std::array<float, tile_size> scores;
    std::vector<double> numerator(config.head_dim);
    const size_t head_dim = config.head_dim;
    const size_t kv_dim = config.kv_dim();
    const size_t query_heads_per_kv = config.heads / config.effective_kv_heads();
    const float inverse_scale = 1.0f / std::sqrt(float(head_dim));

    for (size_t head = first_head; head < last_head; head++) {
        const size_t query_head = head * head_dim;
        const size_t kv_head = (head / query_heads_per_kv) * head_dim;
        for (size_t row = 0; row < query.rows(); row++) {
            const float *q = query.data() + row * config.dim + query_head;
            std::fill(numerator.begin(), numerator.end(), 0.0);
            float maximum = -std::numeric_limits<float>::infinity();
            double denominator = 0.0;

            for (size_t start = 0; start <= row; start += tile_size) {
                const size_t count = std::min(tile_size, row + 1 - start);
                float next_maximum = maximum;
                for (size_t i = 0; i < count; i++) {
                    const float *k = key.data() + (start + i) * kv_dim + kv_head;
                    double dot = 0.0;
                    for (size_t dimension = 0; dimension < head_dim; dimension++)
                        dot += double(q[dimension]) * double(k[dimension]);
                    scores[i] = scaled_attention_score(dot, inverse_scale);
                    next_maximum = std::max(next_maximum, scores[i]);
                }

                // Rebase prior tiles to this tile's maximum before adding them.
                if (denominator > 0.0 && next_maximum > maximum) {
                    const double rebase = std::exp(double(maximum) - next_maximum);
                    denominator *= rebase;
                    for (double &total : numerator)
                        total *= rebase;
                }
                maximum = next_maximum;
                for (size_t i = 0; i < count; i++) {
                    const double weight = std::exp(double(scores[i]) - maximum);
                    denominator += weight;
                    const float *v = value.data() + (start + i) * kv_dim + kv_head;
                    for (size_t dimension = 0; dimension < head_dim; dimension++)
                        numerator[dimension] += weight * double(v[dimension]);
                }
            }

            float *out = context.data() + row * config.dim + query_head;
            for (size_t dimension = 0; dimension < head_dim; dimension++)
                out[dimension] = float(numerator[dimension] / denominator);
        }
    }
}

} // namespace

void attention_forward(const Matrix &input, const LayerWeights &weights,
                       const ModelConfig &config, Matrix &output,
                       bool reference, PrefillCacheTarget target, size_t threads) {
    config.validate();
    if (input.cols() != config.dim || output.rows() != input.rows() ||
        output.cols() != config.dim || input.rows() > config.max_seq)
        throw std::invalid_argument("attention: shape exceeds model config");
    if (threads == 0)
        throw std::invalid_argument("attention: zero threads");
    if (target.cache &&
        (target.cache->length() != 0 || !target.cache->compatible(config) ||
         target.layer >= config.layers || input.rows() > target.cache->capacity()))
        throw std::invalid_argument("attention: invalid prefill cache target");

    const size_t sequence = input.rows();
    const size_t kv_heads = config.effective_kv_heads();
    const size_t kv_dim = config.kv_dim();
    Matrix query(sequence, config.dim);
    Matrix key(sequence, kv_dim);
    Matrix value(sequence, kv_dim);
    project(input, weights.query, query, reference);
    project(input, weights.key, key, reference);
    project(input, weights.value, value, reference);

    RotaryEmbedding rotary(config.head_dim);
    for (size_t position = 0; position < sequence; position++) {
        float *position_key = key.data() + position * kv_dim;
        rotary.apply(query.data() + position * config.dim, config.heads, position);
        rotary.apply(position_key, kv_heads, position);
        if (target.cache)
            target.cache->store(target.layer, position, position_key,
                                value.data() + position * kv_dim);
    }

    Matrix context(sequence, config.dim);
    if (reference) {
        dense_context(query, key, value, config, context);
    } else if (threads == 1 || sequence < tile_size) {
        streamed_context_heads(query, key, value, config, context, 0, config.heads);
    } else {
        // Workers write separate query-head slices. Shared KV heads are read-only.
        run_threaded_rows(config.heads, threads, [&](size_t first, size_t last) {
            streamed_context_heads(query, key, value, config, context, first, last);
        });
    }
    project(context, weights.output, output, reference);
}
