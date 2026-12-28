#pragma once

#ifdef __AVX512F__
#include <algorithm>
#include <cmath>
#include <immintrin.h>

namespace transformers_lite {

// Kernels that multiply and add handle the end of an array with a mask instead of a plain loop. A compiler may or may not
// fuse a * b + c in a plain loop, depending on where it is inlined, and then the last digit of a result would differ
// between, for example, one token and a batch.

/** @brief Mask that selects the first min(count, 16) floats of a vector, for the end of an array. */
inline __mmask16 firstAVX512(size_t count) {
    return count >= 16 ? __mmask16(0xFFFF) : static_cast<__mmask16>((1U << count) - 1U);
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
    if (i < len) {
        const __mmask16 mask = firstAVX512(len - i);
        sum = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, lhs + i), _mm512_maskz_loadu_ps(mask, rhs + i), sum);
    }
    return _mm512_reduce_add_ps(sum);
}

/**
 * @brief e^x for 16 floats, accurate to within one unit in the last place.
 *
 * Splits x into n * ln(2) + r with |r| <= ln(2) / 2, so that e^x = 2^n * e^r, and approximates e^r with a polynomial
 * (coefficients from the Cephes library). Infinities, NaN, overflow and underflow behave as in std::exp.
 */
inline __m512 expAVX512(__m512 x) {
    // Beyond these limits the result is infinity or 0 anyway. With x as the second operand, NaN stays NaN.
    x = _mm512_min_ps(_mm512_set1_ps(89.0F), _mm512_max_ps(_mm512_set1_ps(-104.0F), x));

    const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504F)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    // ln(2) is subtracted in two parts, to keep the digits that a single float would lose.
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375F), x);
    r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4F), r);

    __m512 poly = _mm512_set1_ps(1.9875691500e-4F);
    for (const float coefficient : {1.3981999507e-3F, 8.3334519073e-3F, 4.1665795894e-2F, 1.6666665459e-1F, 5.0000001201e-1F, 1.0F, 1.0F}) {
        poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(coefficient));
    }
    return _mm512_scalef_ps(poly, n); // poly * 2^n
}

/** @brief SiLU: out[i] = src[i] / (1 + exp(-src[i])), using AVX-512. */
inline void siluAVX512(float *out, const float *src, size_t len) {
    const __m512 one = _mm512_set1_ps(1.0F);
    for (size_t i = 0; i < len; i += 16) {
        const __mmask16 mask = firstAVX512(len - i);
        const __m512 x = _mm512_maskz_loadu_ps(mask, src + i);
        const __m512 exp_neg = expAVX512(_mm512_sub_ps(_mm512_setzero_ps(), x));
        _mm512_mask_storeu_ps(out + i, mask, _mm512_div_ps(x, _mm512_add_ps(one, exp_neg)));
    }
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

    const __m512 vecMax = _mm512_set1_ps(max_val);
    __m512 vecSum = _mm512_setzero_ps();
    for (i = 0; i < len; i += 16) {
        const __mmask16 mask = firstAVX512(len - i);
        const __m512 val = _mm512_maskz_mov_ps(mask, expAVX512(_mm512_sub_ps(_mm512_maskz_loadu_ps(mask, data + i), vecMax)));
        _mm512_mask_storeu_ps(data + i, mask, val);
        vecSum = _mm512_add_ps(vecSum, val);
    }
    const float sum = _mm512_reduce_add_ps(vecSum);

    scaleAVX512(data, data, 1.0F / sum, len);
}

/** @brief Scaled accumulate: out[i] += src[i] * scalar, using AVX-512. */
inline void addScaledAVX512(float *out, const float *src, float scalar, size_t len) {
    const __m512 vecScale = _mm512_set1_ps(scalar);
    size_t i = 0;
    for (; i + 16 <= len; i += 16) {
        _mm512_storeu_ps(out + i, _mm512_fmadd_ps(vecScale, _mm512_loadu_ps(src + i), _mm512_loadu_ps(out + i)));
    }
    if (i < len) {
        const __mmask16 mask = firstAVX512(len - i);
        const __m512 val = _mm512_fmadd_ps(vecScale, _mm512_maskz_loadu_ps(mask, src + i), _mm512_maskz_loadu_ps(mask, out + i));
        _mm512_mask_storeu_ps(out + i, mask, val);
    }
}

} // namespace transformers_lite
#endif // __AVX512F__
