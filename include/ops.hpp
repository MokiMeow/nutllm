#pragma once

#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "tensor.hpp"

void softmax_reference(const float *input, float *output,
                       size_t rows, size_t cols);
void softmax_inplace(Matrix &matrix);

void rmsnorm_reference(const float *input, const float *weight, float *output,
                       size_t size, float epsilon);
void rmsnorm(const float *input, const float *weight, float *output,
             size_t size, float epsilon);

float silu(float value);
void swiglu_reference(const Matrix &input, const Matrix &gate_weight,
                      const Matrix &up_weight, Matrix &output);
void swiglu(const Matrix &input, const Matrix &gate_weight,
            const Matrix &up_weight, Matrix &output);

void rope_reference(float *query, float *key, size_t sequence,
                    size_t dimensions, size_t position_offset,
                    float theta = 10000.0f);
void rope(float *query, float *key, size_t sequence, size_t dimensions,
          size_t position_offset, float theta = 10000.0f);

inline float scaled_attention_score(double dot, float scale) {
    // The unscaled dot product can exceed FP32 even when its score fits.
    const double score = dot * double(scale);
    constexpr double limit = std::numeric_limits<float>::max();
    if (!(score >= -limit && score <= limit))
        throw std::overflow_error("attention: scaled score outside FP32 range");
    return float(score);
}

// Rotary factors depend on the head width and position, not on the head or
// layer. Retain one position's factors so extra storage is independent of context.
class RotaryEmbedding {
public:
    explicit RotaryEmbedding(size_t dimensions, float theta = 10000.0f);
    void apply(float *heads, size_t count, size_t position);

private:
    std::vector<double> frequencies_;
    std::vector<float> cosines_;
    std::vector<float> sines_;
    std::optional<size_t> position_;
};

void add_inplace(float *destination, const float *source, size_t size);

void matvec_reference(const Matrix &matrix, const float *vector, float *output);
void matvec(const Matrix &matrix, const float *vector, float *output);
