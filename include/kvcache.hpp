#pragma once

#include <cstddef>
#include <vector>

#include "loader.hpp"
#include "ops.hpp"

class KVCache {
public:
    explicit KVCache(const ModelConfig &config);
    KVCache(const ModelConfig &config, size_t capacity);

    size_t length() const { return length_; }
    size_t capacity() const { return capacity_; }
    size_t memory_bytes() const;
    bool compatible(const ModelConfig &config) const;
    void reset() { length_ = 0; }

    const float *key(size_t layer, size_t head, size_t position) const;
    const float *value(size_t layer, size_t head, size_t position) const;
    void store(size_t layer, size_t position, const float *key,
               const float *value);
    // After store(layer, length(), ...), attend through the pending slot.
    // query and context each span config.dim floats. Does not commit length.
    void attend(size_t layer, const float *query, float *context) const;
    void set_length(size_t length);
    void rotate_heads(float *heads, size_t count, size_t position) {
        rotary_.apply(heads, count, position);
    }

private:
    size_t offset(size_t layer, size_t head, size_t position) const;

    ModelConfig config_;
    size_t capacity_;
    std::vector<float> keys_;
    std::vector<float> values_;
    RotaryEmbedding rotary_;
    size_t length_ = 0;
};

Matrix prefill_tokens(const ModelWeights &model,
                      const std::vector<int> &tokens, KVCache &cache,
                      size_t thread_count = 1);
std::vector<float> decode_token(const ModelWeights &model, int token,
                                KVCache &cache,
                                size_t thread_count = 1);
