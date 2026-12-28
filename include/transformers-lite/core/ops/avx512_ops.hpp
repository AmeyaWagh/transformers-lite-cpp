#pragma once

#ifdef __AVX512F__
#include <algorithm>
#include <cmath>
#include <immintrin.h>

namespace transformers_lite {

/**
 * @brief Matrix-vector multiply using AVX-512 FMA intrinsics.
 *
 * weights (outDim,inDim) @ input (inDim,) -> out (outDim,)
 * Processes 16 floats per iteration with _mm512_fmadd_ps; scalar tail handles remainder.
 */
inline void matmulAVX512(float *out, const float *input, const float *weights, int inDim, int outDim) {
    int i;
#pragma omp parallel for private(i)
    for (i = 0; i < outDim; i++) {
        __m512 sum = _mm512_setzero_ps();
        int j = 0;
        for (; j <= inDim - 16; j += 16) {
            __m512 wi = _mm512_loadu_ps(weights + (i * inDim) + j);
            __m512 xi = _mm512_loadu_ps(input + j);
            sum = _mm512_fmadd_ps(wi, xi, sum);
        }
        float val = _mm512_reduce_add_ps(sum);
        for (; j < inDim; j++) {
            val += weights[(i * inDim) + j] * input[j];
        }
        out[i] = val;
    }
}

/** @brief Element-wise addition of two float arrays using AVX-512. */
inline void addAVX512(float *out, const float *lhs, const float *rhs, size_t len) {
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i)));
    }
    for (; i < len; ++i) {
        out[i] = lhs[i] + rhs[i];
    }
}

/** @brief Element-wise subtraction of two float arrays using AVX-512. */
inline void subAVX512(float *out, const float *lhs, const float *rhs, size_t len) {
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_sub_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i)));
    }
    for (; i < len; ++i) {
        out[i] = lhs[i] - rhs[i];
    }
}

/** @brief Element-wise multiplication of two float arrays using AVX-512. */
inline void mulAVX512(float *out, const float *lhs, const float *rhs, size_t len) {
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i)));
    }
    for (; i < len; ++i) {
        out[i] = lhs[i] * rhs[i];
    }
}

/** @brief Element-wise division of two float arrays using AVX-512. */
inline void divAVX512(float *out, const float *lhs, const float *rhs, size_t len) {
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_div_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i)));
    }
    for (; i < len; ++i) {
        out[i] = lhs[i] / rhs[i];
    }
}

/** @brief Scalar multiply: out[i] = src[i] * scalar, using AVX-512. */
inline void scaleAVX512(float *out, const float *src, float scalar, size_t len) {
    __m512 vecScale = _mm512_set1_ps(scalar);
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(src + i), vecScale));
    }
    for (; i < len; ++i) {
        out[i] = src[i] * scalar;
    }
}

/** @brief Dot product of two float arrays using AVX-512. */
inline float dotAVX512(const float *lhs, const float *rhs, size_t len) {
    __m512 sum = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        sum = _mm512_fmadd_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i), sum);
    }
    float val = _mm512_reduce_add_ps(sum);
    for (; i < len; ++i) {
        val += lhs[i] * rhs[i];
    }
    return val;
}

/** @brief In-place softmax over the first len elements of data using AVX-512. */
inline void softmaxAVX512(float *data, size_t len) {
    float max_val = data[0];
    size_t i = 0;
    if (len >= 16) {
        __m512 vmax = _mm512_loadu_ps(data);
        for (i = 16; i + 16 <= len; i += 16) {
            vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(data + i));
        }
        max_val = _mm512_reduce_max_ps(vmax);
    }
    for (; i < len; ++i) {
        max_val = std::max(max_val, data[i]);
    }

    float sum = 0.0F;
    for (i = 0; i < len; ++i) {
        data[i] = std::exp(data[i] - max_val);
        sum += data[i];
    }

    const float inv_sum = 1.0F / sum;
    __m512 vecInv = _mm512_set1_ps(inv_sum);
    i = 0;
    for (; i + 16 <= len; i += 16) {
        _mm512_storeu_ps(data + i, _mm512_mul_ps(_mm512_loadu_ps(data + i), vecInv));
    }
    for (; i < len; ++i) {
        data[i] *= inv_sum;
    }
}

/** @brief Scaled accumulate: out[i] += src[i] * scalar, using AVX-512. */
inline void addScaledAVX512(float *out, const float *src, float scalar, size_t len) {
    const __m512 vecScale = _mm512_set1_ps(scalar);
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_fmadd_ps(vecScale, _mm512_loadu_ps(src + i), _mm512_loadu_ps(out + i)));
    }
    for (; i < len; ++i) {
        out[i] += src[i] * scalar;
    }
}

} // namespace transformers_lite
#endif // __AVX512F__
