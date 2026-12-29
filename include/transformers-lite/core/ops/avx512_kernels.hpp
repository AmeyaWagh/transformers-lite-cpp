#pragma once

#ifdef __AVX512F__
#include <algorithm>
#include <cmath>
#include <immintrin.h>

#include "plain_kernels.hpp"

namespace transformers_lite {

// Intrinsics take pointers to vector types, and GCC warns about std::array<__m512, N>.
// NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast, cppcoreguidelines-avoid-c-arrays, modernize-avoid-c-arrays)

// Kernels that multiply and add handle the end of an array with a mask instead of a plain loop. A compiler may or may not
// fuse a * b + c in a plain loop, depending on where it is inlined, and then the last digit of a result would differ
// between, for example, one token and a batch.

/** @brief Kernels for float that use AVX-512. */
struct AVX512Kernels : PlainKernels<float> {
    /** @brief Mask that selects the first min(count, 16) floats of a vector, for the end of an array. */
    static __mmask16 maskFirst(size_t count) { return count >= 16 ? __mmask16(0xFFFF) : static_cast<__mmask16>((1U << count) - 1U); }

    // load reads the next 16 values as float, whatever type they are stored in. The kernels for weights are the same for all types
    // apart from this, so the results are those of the same weights stored as float.
    static __m512 load(const float *src) { return _mm512_loadu_ps(src); }
    static __m512 load(const bfloat16 *src) { // the upper half of a float
        const __m512i bits = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src)));
        return _mm512_castsi512_ps(_mm512_slli_epi32(bits, 16));
    }
    static __m512 load(const float16 *src) { return _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(src))); }
    template <ConvertsTo<float> W>
    static __m512 load(const W *src) {
        float values[16];
        for (size_t i = 0; i < 16; ++i) {
            values[i] = static_cast<float>(src[i]);
        }
        return _mm512_loadu_ps(values);
    }

    /** @brief Like load, but reads only the first count values, for the end of an array. The others are 0. */
    static __m512 loadFirst(const float *src, size_t count) { return _mm512_maskz_loadu_ps(maskFirst(count), src); }
    template <ConvertsTo<float> W>
    static __m512 loadFirst(const W *src, size_t count) {
        W values[16] = {};
        for (size_t i = 0; i < std::min<size_t>(count, 16); ++i) {
            values[i] = src[i];
        }
        return load(values);
    }

    /** @brief Element-wise addition of two float arrays using AVX-512. */
    static void add(float *out, const float *lhs, const float *rhs, size_t len) {
        size_t i = 0;
        for (; i + 16 <= len; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_add_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i)));
        }
        for (; i < len; ++i) {
            out[i] = lhs[i] + rhs[i];
        }
    }

    /** @brief Element-wise subtraction of two float arrays using AVX-512. */
    static void sub(float *out, const float *lhs, const float *rhs, size_t len) {
        size_t i = 0;
        for (; i + 16 <= len; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_sub_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i)));
        }
        for (; i < len; ++i) {
            out[i] = lhs[i] - rhs[i];
        }
    }

    /** @brief Element-wise multiplication of two float arrays using AVX-512. */
    static void mul(float *out, const float *lhs, const float *rhs, size_t len) {
        size_t i = 0;
        for (; i + 16 <= len; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i)));
        }
        for (; i < len; ++i) {
            out[i] = lhs[i] * rhs[i];
        }
    }

    /** @brief Element-wise division of two float arrays using AVX-512. */
    static void div(float *out, const float *lhs, const float *rhs, size_t len) {
        size_t i = 0;
        for (; i + 16 <= len; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_div_ps(_mm512_loadu_ps(lhs + i), _mm512_loadu_ps(rhs + i)));
        }
        for (; i < len; ++i) {
            out[i] = lhs[i] / rhs[i];
        }
    }

    /** @brief Scalar multiply: out[i] = src[i] * scalar, using AVX-512. */
    static void scale(float *out, const float *src, float scalar, size_t len) {
        __m512 vecScale = _mm512_set1_ps(scalar);
        size_t i = 0;
        for (; i + 16 <= len; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(src + i), vecScale));
        }
        for (; i < len; ++i) {
            out[i] = src[i] * scalar;
        }
    }

    /** @brief Sum of the 16 floats of a vector. */
    static float horizontalSum(__m512 x) {
        x = _mm512_add_ps(x, _mm512_permute_ps(x, 0b01'00'11'10)); // in each group of 4 floats: 0 + 2 and 1 + 3
        x = _mm512_add_ps(x, _mm512_permute_ps(x, 0b10'11'00'01)); // then both of these
        const __m256 half = _mm256_add_ps(_mm512_castps512_ps256(x), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(x), 1)));
        return _mm_cvtss_f32(_mm_add_ss(_mm256_castps256_ps128(half), _mm256_extractf128_ps(half, 1)));
    }

    /** @brief The sums of the 16 floats of each of four vectors, added in the same order as in horizontalSum. */
    static __m128 horizontalSums(__m512 a, __m512 b, __m512 c, __m512 d) {
        // Interleave a with c and b with d, then both results, so that each step adds up vectors that hold sums of all four.
        const __m512 ac = _mm512_add_ps(_mm512_unpacklo_ps(a, c), _mm512_unpackhi_ps(a, c));
        const __m512 bd = _mm512_add_ps(_mm512_unpacklo_ps(b, d), _mm512_unpackhi_ps(b, d));
        const __m512 abcd = _mm512_add_ps(_mm512_unpacklo_ps(ac, bd), _mm512_unpackhi_ps(ac, bd));
        const __m256 half = _mm256_add_ps(_mm512_castps512_ps256(abcd), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(abcd), 1)));
        return _mm_add_ps(_mm256_castps256_ps128(half), _mm256_extractf128_ps(half, 1));
    }

    /** @brief Dot product of two float arrays using AVX-512. */
    template <ConvertsTo<float> W>
    static float dot(const W *lhs, const float *rhs, size_t len) {
        __m512 sum = _mm512_setzero_ps();
        size_t i = 0;
        for (; i + 16 <= len; i += 16) {
            sum = _mm512_fmadd_ps(load(lhs + i), load(rhs + i), sum);
        }
        if (i < len) {
            sum = _mm512_fmadd_ps(loadFirst(lhs + i, len - i), loadFirst(rhs + i, len - i), sum);
        }
        return horizontalSum(sum);
    }

    /**
     * @brief Dot products of each of Rows input rows with each of Cols columns of other, computed together.
     *
     * A multiply-add takes a few cycles, but the CPU can start a new one in each. dot has one sum, so it mostly waits
     * for the previous step; here there are Rows * Cols independent sums to work on. Each one adds up in the same order as in
     * dot, so the results are identical.
     *
     * @param out Rows rows, outStride apart
     * @param input Rows rows of inner values
     * @param other Cols columns of inner values, stored one after another
     * @param prefetchNext start loading the next Cols columns from memory, because the CPU doesn't predict this access pattern well
     */
    template <size_t Rows, size_t Cols, class W>
    static void dotBlock(float *out, size_t outStride, const float *input, const W *other, size_t inner, bool prefetchNext) {
        __m512 sums[Rows][Cols];
        // Unrolling every loop over the sums lets GCC keep them in registers.
#pragma GCC unroll 8
        for (size_t r = 0; r < Rows; ++r) {
#pragma GCC unroll 8
            for (size_t c = 0; c < Cols; ++c) {
                sums[r][c] = _mm512_setzero_ps();
            }
        }

        // Add the products of the next 16 values to each sum. loadNext reads them, given a pointer to the start of a row or column.
        const auto addProducts = [&](auto loadNext) {
            __m512 columns[Cols];
#pragma GCC unroll 8
            for (size_t c = 0; c < Cols; ++c) {
                columns[c] = loadNext(other + (c * inner));
            }
#pragma GCC unroll 8
            for (size_t r = 0; r < Rows; ++r) {
                const __m512 row = loadNext(input + (r * inner));
#pragma GCC unroll 8
                for (size_t c = 0; c < Cols; ++c) {
                    sums[r][c] = _mm512_fmadd_ps(columns[c], row, sums[r][c]);
                }
            }
        };
        size_t i = 0;
        for (; i + 16 <= inner; i += 16) {
            if (prefetchNext) {
#pragma GCC unroll 8
                for (size_t c = Cols; c < 2 * Cols; ++c) {
                    _mm_prefetch(reinterpret_cast<const char *>(other + (c * inner) + i), _MM_HINT_T0);
                }
            }
            addProducts([i](const auto *start) { return load(start + i); });
        }
        if (i < inner) {
            addProducts([i, inner](const auto *start) { return loadFirst(start + i, inner - i); });
        }

#pragma GCC unroll 8
        for (size_t r = 0; r < Rows; ++r) {
            float *out_row = out + (r * outStride);
            if constexpr (Cols == 4) {
                _mm_storeu_ps(out_row, horizontalSums(sums[r][0], sums[r][1], sums[r][2], sums[r][3]));
            } else {
                for (size_t c = 0; c < Cols; ++c) {
                    out_row[c] = horizontalSum(sums[r][c]);
                }
            }
        }
    }

    /** @brief Dot products of all input rows with Cols columns of other: blocks of Rows rows, then one smaller block for the rest. */
    template <size_t Rows, size_t Cols, class W>
    static void dotRows(float *out, size_t outStride, const float *input, const W *other, size_t inner, size_t numRows, bool prefetchNext) {
        size_t r = 0;
        for (; r + Rows <= numRows; r += Rows) {
            dotBlock<Rows, Cols>(out + (r * outStride), outStride, input + (r * inner), other, inner, prefetchNext && r == 0);
        }
        if constexpr (Rows > 1) {
            dotRows<Rows - 1, Cols>(out + (r * outStride), outStride, input + (r * inner), other, inner, numRows - r, prefetchNext && r == 0);
        }
    }

    /**
     * @brief out (numRows, cols) = input (numRows, inner) @ other (inner, cols), for other stored column by column, in blocks of 6 rows by 4 columns.
     *
     * The 24 sums, 4 columns and a row fit in the 32 AVX-512 registers. With fewer than 6 rows, most of the time goes to loading
     * other from memory, and it is faster to read one column at a time. For a single row, calling dot is fastest.
     */
    template <ConvertsTo<float> W>
    static void matmulByColumn(float *out, const float *input, const W *other, size_t inner, size_t cols, size_t numRows) {
        constexpr size_t block_rows = 6;
        constexpr size_t block_cols = 4;
        const size_t num_blocks = (cols + block_cols - 1) / block_cols;
#pragma omp parallel for
        for (size_t b = 0; b < num_blocks; b++) {
            const size_t begin = b * block_cols;
            const size_t end = std::min(begin + block_cols, cols);
            if (numRows >= block_rows && end - begin == block_cols) {
                dotRows<block_rows, block_cols>(out + begin, cols, input, other + (begin * inner), inner, numRows, /*prefetchNext=*/true);
                continue;
            }
            for (size_t c = begin; c < end; ++c) {
                if (numRows == 1) {
                    out[c] = dot(other + (c * inner), input, inner);
                } else {
                    dotRows<block_rows, 1>(out + c, cols, input, other + (c * inner), inner, numRows, /*prefetchNext=*/false);
                }
            }
        }
    }

    /**
     * @brief e^x for 16 floats, accurate to within one unit in the last place.
     *
     * Splits x into n * ln(2) + r with |r| <= ln(2) / 2, so that e^x = 2^n * e^r, and approximates e^r with a polynomial
     * (coefficients from the Cephes library). Infinities, NaN, overflow and underflow behave as in std::exp.
     */
    static __m512 exp(__m512 x) {
        // Beyond these limits the result is infinity or 0 anyway. With x as the second operand, NaN stays NaN.
        x = _mm512_min_ps(_mm512_set1_ps(89.0F), _mm512_max_ps(_mm512_set1_ps(-104.0F), x));

        const __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504F)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        // ln(2) is subtracted in two parts, to keep the digits that a single float would lose. The first part is rounded on purpose.
        __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375F), x); // NOLINT(modernize-use-std-numbers)
        r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4F), r);

        __m512 poly = _mm512_set1_ps(1.9875691500e-4F);
        for (const float coefficient : {1.3981999507e-3F, 8.3334519073e-3F, 4.1665795894e-2F, 1.6666665459e-1F, 5.0000001201e-1F, 1.0F, 1.0F}) {
            poly = _mm512_fmadd_ps(poly, r, _mm512_set1_ps(coefficient));
        }
        return _mm512_scalef_ps(poly, n); // poly * 2^n
    }

    /** @brief SiLU: out[i] = src[i] / (1 + exp(-src[i])), using AVX-512. */
    static void silu(float *out, const float *src, size_t len) {
        const __m512 one = _mm512_set1_ps(1.0F);
        for (size_t i = 0; i < len; i += 16) {
            const __mmask16 mask = maskFirst(len - i);
            const __m512 x = _mm512_maskz_loadu_ps(mask, src + i);
            const __m512 exp_neg = exp(_mm512_sub_ps(_mm512_setzero_ps(), x));
            _mm512_mask_storeu_ps(out + i, mask, _mm512_div_ps(x, _mm512_add_ps(one, exp_neg)));
        }
    }

    /** @brief In-place softmax over the first len elements of data using AVX-512. */
    static void softmax(float *data, size_t len) {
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
            const __mmask16 mask = maskFirst(len - i);
            const __m512 val = _mm512_maskz_mov_ps(mask, exp(_mm512_sub_ps(_mm512_maskz_loadu_ps(mask, data + i), vecMax)));
            _mm512_mask_storeu_ps(data + i, mask, val);
            vecSum = _mm512_add_ps(vecSum, val);
        }
        const float sum = _mm512_reduce_add_ps(vecSum);

        scale(data, data, 1.0F / sum, len);
    }

    /** @brief Scaled accumulate: out[i] += src[i] * scalar, using AVX-512. */
    static void addScaled(float *out, const float *src, float scalar, size_t len) {
        const __m512 vecScale = _mm512_set1_ps(scalar);
        size_t i = 0;
        for (; i + 16 <= len; i += 16) {
            _mm512_storeu_ps(out + i, _mm512_fmadd_ps(vecScale, _mm512_loadu_ps(src + i), _mm512_loadu_ps(out + i)));
        }
        if (i < len) {
            const __mmask16 mask = maskFirst(len - i);
            const __m512 val = _mm512_fmadd_ps(vecScale, _mm512_maskz_loadu_ps(mask, src + i), _mm512_maskz_loadu_ps(mask, out + i));
            _mm512_mask_storeu_ps(out + i, mask, val);
        }
    }

    /**
     * @brief Dot products of one vector with each of count rows, which are stride apart: out[r] = dot(rows + r * stride, vec).
     *
     * Takes 4 rows at a time. That is faster mostly because the sums of short rows, such as the keys of one attention head, are
     * added up together at the end.
     */
    static void dotEach(float *out, const float *vec, const float *rows, size_t stride, size_t len, size_t count) {
        size_t r = 0;
        for (; r + 4 <= count; r += 4) {
            const float *row = rows + (r * stride);
            __m512 sums[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
            size_t i = 0;
            for (; i + 16 <= len; i += 16) {
                const __m512 x = _mm512_loadu_ps(vec + i);
#pragma GCC unroll 4
                for (size_t k = 0; k < 4; ++k) {
                    sums[k] = _mm512_fmadd_ps(x, _mm512_loadu_ps(row + (k * stride) + i), sums[k]);
                }
            }
            if (i < len) {
                const __mmask16 mask = maskFirst(len - i);
                const __m512 x = _mm512_maskz_loadu_ps(mask, vec + i);
#pragma GCC unroll 4
                for (size_t k = 0; k < 4; ++k) {
                    sums[k] = _mm512_fmadd_ps(x, _mm512_maskz_loadu_ps(mask, row + (k * stride) + i), sums[k]);
                }
            }
            _mm_storeu_ps(out + r, horizontalSums(sums[0], sums[1], sums[2], sums[3]));
        }
        for (; r < count; ++r) {
            out[r] = dot(rows + (r * stride), vec, len);
        }
    }

    /** @brief weightedSum for Vectors vectors of the output. mask selects the elements of the last one. */
    template <size_t Vectors>
    static void weightedSumBlock(float *out, const float *weights, const float *rows, size_t stride, size_t count, __mmask16 mask) {
        // Each output has 4 sums, for rows 0, 4, 8, ..., rows 1, 5, 9, ... and so on, so that the CPU doesn't have to wait for one sum.
        __m512 sums[4][Vectors];
#pragma GCC unroll 4
        for (auto &row_sums : sums) {
#pragma GCC unroll 4
            for (auto &sum : row_sums) {
                sum = _mm512_setzero_ps();
            }
        }
        const auto addRow = [&](size_t r, size_t k) {
            const __m512 weight = _mm512_set1_ps(weights[r]);
            const float *row = rows + (r * stride);
#pragma GCC unroll 4
            for (size_t v = 0; v + 1 < Vectors; ++v) {
                sums[k][v] = _mm512_fmadd_ps(weight, _mm512_loadu_ps(row + (v * 16)), sums[k][v]);
            }
            constexpr size_t last = Vectors - 1;
            sums[k][last] = _mm512_fmadd_ps(weight, _mm512_maskz_loadu_ps(mask, row + (last * 16)), sums[k][last]);
        };
        size_t r = 0;
        for (; r + 4 <= count; r += 4) {
            addRow(r, 0);
            addRow(r + 1, 1);
            addRow(r + 2, 2);
            addRow(r + 3, 3);
        }
        for (size_t k = 0; r < count; ++r, ++k) {
            addRow(r, k);
        }
#pragma GCC unroll 4
        for (size_t v = 0; v < Vectors; ++v) {
            const __m512 total = _mm512_add_ps(_mm512_add_ps(sums[0][v], sums[1][v]), _mm512_add_ps(sums[2][v], sums[3][v]));
            if (v + 1 < Vectors) {
                _mm512_storeu_ps(out + (v * 16), total);
            } else {
                _mm512_mask_storeu_ps(out + (v * 16), mask, total);
            }
        }
    }

    /** @brief Sum of count rows, which are stride apart, each multiplied by its weight. Keeps the output in registers until the end. */
    static void weightedSum(float *out, const float *weights, const float *rows, size_t stride, size_t len, size_t count) {
        constexpr size_t block_len = 4 * 16; // with 4 sums per output, this fits in the registers
        for (size_t i = 0; i < len; i += block_len) {
            const size_t num_vectors = (std::min(len - i, block_len) + 15) / 16;
            const __mmask16 mask = maskFirst(len - i - ((num_vectors - 1) * 16));
            switch (num_vectors) {
            case 1:
                weightedSumBlock<1>(out + i, weights, rows + i, stride, count, mask);
                break;
            case 2:
                weightedSumBlock<2>(out + i, weights, rows + i, stride, count, mask);
                break;
            case 3:
                weightedSumBlock<3>(out + i, weights, rows + i, stride, count, mask);
                break;
            default:
                weightedSumBlock<4>(out + i, weights, rows + i, stride, count, mask);
                break;
            }
        }
    }
};

// NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast, cppcoreguidelines-avoid-c-arrays, modernize-avoid-c-arrays)

} // namespace transformers_lite
#endif // __AVX512F__
