#pragma once

#if defined(__AVX2__) && defined(__FMA__)
#include <algorithm>
#include <cstddef>
#include <immintrin.h>

#include "plain_kernels.hpp"

namespace transformers_lite {

// Intrinsics take pointers to vector types, and GCC warns about std::array<__m256, N>.
// NOLINTBEGIN(cppcoreguidelines-pro-type-reinterpret-cast, cppcoreguidelines-avoid-c-arrays, modernize-avoid-c-arrays)

// Only the kernels that a compiler doesn't already generate well from a plain loop. As in avx512_kernels.hpp, those that
// multiply and add handle the end of an array with a mask, so that every element is computed in the same way.

/** @brief Kernels for float that use AVX2. */
struct AVX2Kernels : PlainKernels<float> {
    /** @brief Mask that selects the first min(count, 8) floats of a vector, for the end of an array. */
    static __m256i maskFirst(size_t count) {
        return _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(std::min<size_t>(count, 8))), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    }

    // load reads the next 8 values as float, whatever type they are stored in. The kernels for weights are the same for all types
    // apart from this, so the results are those of the same weights stored as float.
    static __m256 load(const float *src) { return _mm256_loadu_ps(src); }
    static __m256 load(const bfloat16 *src) { // the upper half of a float
        const __m256i bits = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src)));
        return _mm256_castsi256_ps(_mm256_slli_epi32(bits, 16));
    }
#ifdef __F16C__ // set by -mf16c. Without it, the plain loop below converts float16.
    static __m256 load(const float16 *src) { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src))); }
#endif
    template <ConvertsTo<float> W>
    static __m256 load(const W *src) {
        float values[8];
        for (size_t i = 0; i < 8; ++i) {
            values[i] = static_cast<float>(src[i]);
        }
        return _mm256_loadu_ps(values);
    }

    /** @brief Like load, but reads only the first count values, for the end of an array. The others are 0. */
    static __m256 loadFirst(const float *src, size_t count) {
        const __m256i mask = maskFirst(count);
        return _mm256_maskload_ps(src, mask);
    }
    template <ConvertsTo<float> W>
    static __m256 loadFirst(const W *src, size_t count) {
        W values[8] = {};
        for (size_t i = 0; i < std::min<size_t>(count, 8); ++i) {
            values[i] = src[i];
        }
        return load(values);
    }

    /** @brief Sum of the 8 floats of a vector. */
    static float horizontalSum(__m256 x) {
        __m128 sum = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1)); // 4 sums: 0 + 4, 1 + 5, 2 + 6 and 3 + 7
        sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));                                  // the first plus the third, the second plus the fourth
        return _mm_cvtss_f32(_mm_add_ss(sum, _mm_movehdup_ps(sum)));
    }

    /** @brief The sums of the 8 floats of each of four vectors, added in the same order as in horizontalSum. */
    static __m128 horizontalSums(__m256 a, __m256 b, __m256 c, __m256 d) {
        const __m256 ab = _mm256_add_ps(_mm256_permute2f128_ps(a, b, 0x20), _mm256_permute2f128_ps(a, b, 0x31));
        const __m256 cd = _mm256_add_ps(_mm256_permute2f128_ps(c, d, 0x20), _mm256_permute2f128_ps(c, d, 0x31));
        const __m256 sums = _mm256_add_ps(_mm256_unpacklo_ps(ab, cd), _mm256_unpackhi_ps(ab, cd)); // two per input, in the order a, c, a, c, b, d, b, d
        const __m128 ac = _mm256_castps256_ps128(sums);
        const __m128 bd = _mm256_extractf128_ps(sums, 1);
        return _mm_add_ps(_mm_unpacklo_ps(ac, bd), _mm_unpackhi_ps(ac, bd));
    }

    /** @brief Dot product of two float arrays using AVX2, with one sum for the first 8 and one for the last 8 of every 16 floats. */
    template <ConvertsTo<float> W>
    static float dot(const W *lhs, const float *rhs, size_t len) {
        __m256 first = _mm256_setzero_ps();
        __m256 last = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 16 <= len; i += 16) {
            first = _mm256_fmadd_ps(load(lhs + i), load(rhs + i), first);
            last = _mm256_fmadd_ps(load(lhs + i + 8), load(rhs + i + 8), last);
        }
        if (i < len) {
            first = _mm256_fmadd_ps(loadFirst(lhs + i, len - i), loadFirst(rhs + i, len - i), first);
        }
        if (i + 8 < len) {
            last = _mm256_fmadd_ps(loadFirst(lhs + i + 8, len - i - 8), loadFirst(rhs + i + 8, len - i - 8), last);
        }
        return horizontalSum(_mm256_add_ps(first, last));
    }

    /**
     * @brief One of the two sums in dot, for each of Rows input rows with each of Cols columns of other.
     *
     * Not inlined, because GCC may then keep the sums in memory instead of registers, which is only half as fast.
     *
     * @param sums the results, Rows * Cols vectors
     * @param begin 0 for the first 8 of every 16 floats, 8 for the last 8
     * @param prefetchNext start loading the next Cols columns from memory, because the CPU doesn't predict this access pattern well
     */
    template <size_t Rows, size_t Cols, class W>
    [[gnu::noinline]] static void sumBlock(__m256 *sums, const float *input, const W *other, size_t inner, size_t begin, bool prefetchNext) {
        __m256 block[Rows][Cols]; // a local copy, so that the compiler keeps the sums in registers
#pragma GCC unroll 8
        for (size_t r = 0; r < Rows; ++r) {
#pragma GCC unroll 8
            for (size_t c = 0; c < Cols; ++c) {
                block[r][c] = _mm256_setzero_ps();
            }
        }

        // Add the products of the next 8 values to each sum. loadNext reads them, given a pointer to the start of a row or column.
        const auto addProducts = [&](auto loadNext) {
            __m256 columns[Cols];
#pragma GCC unroll 8
            for (size_t c = 0; c < Cols; ++c) {
                columns[c] = loadNext(other + (c * inner));
            }
#pragma GCC unroll 8
            for (size_t r = 0; r < Rows; ++r) {
                const __m256 row = loadNext(input + (r * inner));
#pragma GCC unroll 8
                for (size_t c = 0; c < Cols; ++c) {
                    block[r][c] = _mm256_fmadd_ps(columns[c], row, block[r][c]);
                }
            }
        };
        size_t i = begin;
        for (; i + 8 <= inner; i += 16) {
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
#pragma GCC unroll 8
            for (size_t c = 0; c < Cols; ++c) {
                _mm256_storeu_ps(reinterpret_cast<float *>(sums + (r * Cols) + c), block[r][c]);
            }
        }
    }

    /**
     * @brief Dot products of each of Rows input rows with each of Cols columns of other, computed together.
     *
     * It is faster than one at a time for the reason given at AVX512Kernels::dotBlock. dot has two sums, but there are too few
     * registers for two per product, so this goes over the block twice. The results are identical to those of dot.
     *
     * @param out Rows rows, outStride apart
     * @param input Rows rows of inner values
     * @param other Cols columns of inner values, stored one after another
     */
    template <size_t Rows, size_t Cols, class W>
    static void dotBlock(float *out, size_t outStride, const float *input, const W *other, size_t inner, bool prefetchNext) {
        __m256 first[Rows * Cols];
        __m256 last[Rows * Cols];
        sumBlock<Rows, Cols>(first, input, other, inner, 0, prefetchNext);
        sumBlock<Rows, Cols>(last, input, other, inner, 8, /*prefetchNext=*/false);
        for (size_t r = 0; r < Rows; ++r) {
            float *out_row = out + (r * outStride);
            const auto total = [&](size_t c) { return _mm256_add_ps(first[(r * Cols) + c], last[(r * Cols) + c]); };
            if constexpr (Cols == 3) {
                const __m128 sums = horizontalSums(total(0), total(1), total(2), _mm256_setzero_ps());
                _mm_storel_pi(reinterpret_cast<__m64 *>(out_row), sums); // the first two
                _mm_store_ss(out_row + 2, _mm_movehl_ps(sums, sums));
            } else {
                for (size_t c = 0; c < Cols; ++c) {
                    out_row[c] = horizontalSum(total(c));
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
     * @brief out (numRows, cols) = input (numRows, inner) @ other (inner, cols), for other stored column by column, in blocks of 4 rows by 3 columns.
     *
     * The 12 sums, 3 columns and a row fit in the 16 AVX2 registers. With only a few rows, most of the time goes to loading
     * other from memory, and it is faster to read one column at a time.
     */
    template <ConvertsTo<float> W>
    static void matmulByColumn(float *out, const float *input, const W *other, size_t inner, size_t cols, size_t numRows) {
        constexpr size_t block_rows = 4;
        constexpr size_t block_cols = 3;
        constexpr size_t min_rows = 8;
        const size_t num_blocks = (cols + block_cols - 1) / block_cols;
#pragma omp parallel for
        for (size_t b = 0; b < num_blocks; b++) {
            const size_t begin = b * block_cols;
            const size_t end = std::min(begin + block_cols, cols);
            if (numRows >= min_rows && end - begin == block_cols) {
                dotRows<block_rows, block_cols>(out + begin, cols, input, other + (begin * inner), inner, numRows, /*prefetchNext=*/true);
                continue;
            }
            for (size_t c = begin; c < end; ++c) {
                for (size_t r = 0; r < numRows; ++r) {
                    out[(r * cols) + c] = dot(other + (c * inner), input + (r * inner), inner);
                }
            }
        }
    }

    /** @brief e^x for 8 floats, computed like AVX512Kernels::exp and equally accurate. */
    static __m256 exp(__m256 x) {
        // Beyond these limits the result is infinity or 0 anyway. With x as the second operand, NaN stays NaN.
        x = _mm256_min_ps(_mm256_set1_ps(89.0F), _mm256_max_ps(_mm256_set1_ps(-104.0F), x));

        const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.44269504F)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        // ln(2) is subtracted in two parts, to keep the digits that a single float would lose. The first part is rounded on purpose.
        __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375F), x); // NOLINT(modernize-use-std-numbers)
        r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4F), r);

        __m256 poly = _mm256_set1_ps(1.9875691500e-4F);
        for (const float coefficient : {1.3981999507e-3F, 8.3334519073e-3F, 4.1665795894e-2F, 1.6666665459e-1F, 5.0000001201e-1F, 1.0F, 1.0F}) {
            poly = _mm256_fmadd_ps(poly, r, _mm256_set1_ps(coefficient));
        }

        // poly * 2^n in two steps, because 2^n itself can be too large or too small for a float.
        const auto powerOf2 = [](__m256i exponent) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(exponent, _mm256_set1_epi32(127)), 23)); };
        const __m256i exponent = _mm256_cvtps_epi32(n);
        const __m256i half = _mm256_srai_epi32(exponent, 1);
        return _mm256_mul_ps(_mm256_mul_ps(poly, powerOf2(half)), powerOf2(_mm256_sub_epi32(exponent, half)));
    }

    /** @brief SiLU: out[i] = src[i] / (1 + exp(-src[i])), using AVX2. */
    static void silu(float *out, const float *src, size_t len) {
        const auto silu = [](__m256 x) {
            const __m256 exp_neg = exp(_mm256_sub_ps(_mm256_setzero_ps(), x));
            return _mm256_div_ps(x, _mm256_add_ps(_mm256_set1_ps(1.0F), exp_neg));
        };
        size_t i = 0;
        for (; i + 8 <= len; i += 8) {
            _mm256_storeu_ps(out + i, silu(_mm256_loadu_ps(src + i)));
        }
        if (i < len) {
            const __m256i mask = maskFirst(len - i);
            _mm256_maskstore_ps(out + i, mask, silu(_mm256_maskload_ps(src + i, mask)));
        }
    }

    /** @brief In-place softmax over the first len elements of data using AVX2. */
    static void softmax(float *data, size_t len) {
        const __m256 max_val = _mm256_set1_ps(*std::max_element(data, data + len));
        __m256 sums = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 8 <= len; i += 8) {
            const __m256 val = exp(_mm256_sub_ps(_mm256_loadu_ps(data + i), max_val));
            _mm256_storeu_ps(data + i, val);
            sums = _mm256_add_ps(sums, val);
        }
        if (i < len) {
            const __m256i mask = maskFirst(len - i);
            const __m256 val = exp(_mm256_sub_ps(_mm256_maskload_ps(data + i, mask), max_val));
            _mm256_maskstore_ps(data + i, mask, val);
            sums = _mm256_add_ps(sums, _mm256_and_ps(val, _mm256_castsi256_ps(mask)));
        }

        const float scale = 1.0F / horizontalSum(sums);
        for (i = 0; i < len; ++i) {
            data[i] *= scale;
        }
    }

    /** @brief Scaled accumulate: out[i] += src[i] * scalar, using AVX2. */
    static void addScaled(float *out, const float *src, float scalar, size_t len) {
        const __m256 scale = _mm256_set1_ps(scalar);
        size_t i = 0;
        for (; i + 8 <= len; i += 8) {
            _mm256_storeu_ps(out + i, _mm256_fmadd_ps(scale, _mm256_loadu_ps(src + i), _mm256_loadu_ps(out + i)));
        }
        if (i < len) {
            const __m256i mask = maskFirst(len - i);
            _mm256_maskstore_ps(out + i, mask, _mm256_fmadd_ps(scale, _mm256_maskload_ps(src + i, mask), _mm256_maskload_ps(out + i, mask)));
        }
    }

    /**
     * @brief Dot products of one vector with each of count rows, which are stride apart: out[r] = dot(rows + r * stride, vec).
     *
     * Takes 4 rows at a time. That is faster mostly because the sums of short rows, such as the keys of one attention head, are
     * added up together at the end. Each row has one sum instead of the two in dot, so the last digits can differ.
     */
    static void dotEach(float *out, const float *vec, const float *rows, size_t stride, size_t len, size_t count) {
        size_t r = 0;
        for (; r + 4 <= count; r += 4) {
            const float *row = rows + (r * stride);
            __m256 sums[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
            size_t i = 0;
            for (; i + 8 <= len; i += 8) {
                const __m256 x = _mm256_loadu_ps(vec + i);
#pragma GCC unroll 4
                for (size_t k = 0; k < 4; ++k) {
                    sums[k] = _mm256_fmadd_ps(x, _mm256_loadu_ps(row + (k * stride) + i), sums[k]);
                }
            }
            if (i < len) {
                const __m256i mask = maskFirst(len - i);
                const __m256 x = _mm256_maskload_ps(vec + i, mask);
#pragma GCC unroll 4
                for (size_t k = 0; k < 4; ++k) {
                    sums[k] = _mm256_fmadd_ps(x, _mm256_maskload_ps(row + (k * stride) + i, mask), sums[k]);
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
    static void weightedSumBlock(float *out, const float *weights, const float *rows, size_t stride, size_t count, __m256i mask) {
        // Each output has 4 sums, for rows 0, 4, 8, ..., rows 1, 5, 9, ... and so on, so that the CPU doesn't have to wait for one sum.
        __m256 sums[4][Vectors];
#pragma GCC unroll 4
        for (auto &row_sums : sums) {
#pragma GCC unroll 4
            for (auto &sum : row_sums) {
                sum = _mm256_setzero_ps();
            }
        }
        const auto addRow = [&](size_t r, size_t k) {
            const __m256 weight = _mm256_set1_ps(weights[r]);
            const float *row = rows + (r * stride);
#pragma GCC unroll 4
            for (size_t v = 0; v + 1 < Vectors; ++v) {
                sums[k][v] = _mm256_fmadd_ps(weight, _mm256_loadu_ps(row + (v * 8)), sums[k][v]);
            }
            constexpr size_t last = Vectors - 1;
            sums[k][last] = _mm256_fmadd_ps(weight, _mm256_maskload_ps(row + (last * 8), mask), sums[k][last]);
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
            const __m256 total = _mm256_add_ps(_mm256_add_ps(sums[0][v], sums[1][v]), _mm256_add_ps(sums[2][v], sums[3][v]));
            if (v + 1 < Vectors) {
                _mm256_storeu_ps(out + (v * 8), total);
            } else {
                _mm256_maskstore_ps(out + (v * 8), mask, total);
            }
        }
    }

    /** @brief Sum of count rows, which are stride apart, each multiplied by its weight. Keeps the output in registers until the end. */
    static void weightedSum(float *out, const float *weights, const float *rows, size_t stride, size_t len, size_t count) {
        constexpr size_t block_len = 3 * 8; // with 4 sums per output, this fits in the registers
        for (size_t i = 0; i < len; i += block_len) {
            const size_t num_vectors = (std::min(len - i, block_len) + 7) / 8;
            const __m256i mask = maskFirst(len - i - ((num_vectors - 1) * 8));
            switch (num_vectors) {
            case 1:
                weightedSumBlock<1>(out + i, weights, rows + i, stride, count, mask);
                break;
            case 2:
                weightedSumBlock<2>(out + i, weights, rows + i, stride, count, mask);
                break;
            default:
                weightedSumBlock<3>(out + i, weights, rows + i, stride, count, mask);
                break;
            }
        }
    }
};

// NOLINTEND(cppcoreguidelines-pro-type-reinterpret-cast, cppcoreguidelines-avoid-c-arrays, modernize-avoid-c-arrays)

} // namespace transformers_lite
#endif // __AVX2__ && __FMA__
