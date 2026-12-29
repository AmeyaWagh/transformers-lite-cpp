#pragma once

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <algorithm>
#include <arm_neon.h>
#include <array>
#include <cstddef>
#include <cstring>
#include <type_traits>
#include <utility>

#include "plain_kernels.hpp"

namespace transformers_lite {

// Only the kernels that a compiler doesn't already generate well from a plain loop: addScaled, for example, was no faster
// with NEON than Clang's own code on an Apple M4. Every 64-bit Arm CPU has NEON, so these are used on all of them, such as
// Apple Silicon and AWS Graviton, without any compiler flag.
//
// NEON has no masked loads or stores. The end of an array is read into a vector padded with zeros (loadFirst) and written
// back through a small buffer (storeFirst). As in avx2_kernels.hpp, every element is computed with the same instructions.
//
// The sums are kept in arrays of vectors, which the compiler only keeps in registers if every index is known at compile time.
// One index computed at run time, even in the code for the end of an array, puts the whole array in memory, which made the
// matrix products several times slower. So every loop over these arrays has a fixed number of steps and is unrolled; at the
// end of an array, the steps past it are skipped with an if inside the loop.

/** @brief Kernels for float that use NEON on 64-bit Arm (AArch64). */
struct NEONKernels : PlainKernels<float> {
    /** @brief Floats per vector. */
    static constexpr size_t kWidth = 4;

    /** @brief Mask that selects the first min(count, 4) floats of a vector, for the end of an array. */
    static uint32x4_t maskFirst(size_t count) {
        constexpr uint32_t indices[kWidth] = {0, 1, 2, 3};
        return vcltq_u32(vld1q_u32(indices), vdupq_n_u32(static_cast<uint32_t>(std::min<size_t>(count, kWidth))));
    }

    // load reads the next 4 values as float, whatever type they are stored in. The kernels for weights are the same for all types
    // apart from this, so the results are those of the same weights stored as float. Both conversions are exact.
    static float32x4_t load(const float *src) { return vld1q_f32(src); }
    static float32x4_t load(const bfloat16 *src) { // the upper half of a float
        return vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(reinterpret_cast<const uint16_t *>(src)), 16));
    }
    static float32x4_t load(const float16 *src) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(reinterpret_cast<const uint16_t *>(src)))); }
    template <ConvertsTo<float> W>
    static float32x4_t load(const W *src) {
        float values[kWidth];
        for (size_t i = 0; i < kWidth; ++i) {
            values[i] = static_cast<float>(src[i]);
        }
        return vld1q_f32(values);
    }

    /** @brief Like load, but reads only the first count values, for the end of an array. The others are 0. */
    template <ConvertsTo<float> W>
    static float32x4_t loadFirst(const W *src, size_t count) {
        if (count >= kWidth) {
            return load(src);
        }
        W values[kWidth] = {};
        std::copy_n(src, count, values);
        return load(values);
    }

    /** @brief Writes the first min(count, 4) floats of a vector. */
    static void storeFirst(float *dest, float32x4_t x, size_t count) {
        if (count >= kWidth) {
            vst1q_f32(dest, x);
            return;
        }
        float values[kWidth];
        vst1q_f32(values, x);
        std::memcpy(dest, values, count * sizeof(float));
    }

    /** @brief Sum of the 4 floats of a vector: (0 + 1) + (2 + 3). */
    static float horizontalSum(float32x4_t x) { return vaddvq_f32(x); }

    /** @brief The sums of the 4 floats of each of four vectors, added in the same order as in horizontalSum. */
    static float32x4_t horizontalSums(float32x4_t a, float32x4_t b, float32x4_t c, float32x4_t d) { return vpaddq_f32(vpaddq_f32(a, b), vpaddq_f32(c, d)); }

    /** @brief Adds up the 4 sums of a dot product: (0 + 1) + (2 + 3). */
    static float32x4_t combine(const float32x4_t *sums) { return vaddq_f32(vaddq_f32(sums[0], sums[1]), vaddq_f32(sums[2], sums[3])); }

    /**
     * @brief Dot product using NEON. lhs can be of another type, such as bfloat16 weights.
     *
     * It has 4 sums, so that 4 multiply-adds run at once: sum k gets the floats 4k to 4k + 3 of every 16. Every other dot
     * product here, in matmulByColumn and dotEach, adds in this order, so all give identical results.
     */
    template <ConvertsTo<float> W>
    static float dot(const W *lhs, const float *rhs, size_t len) {
        float32x4_t sums[4] = {vdupq_n_f32(0.0F), vdupq_n_f32(0.0F), vdupq_n_f32(0.0F), vdupq_n_f32(0.0F)};
        size_t i = 0;
        for (; i + 16 <= len; i += 16) {
#pragma GCC unroll 4
            for (size_t k = 0; k < 4; ++k) {
                sums[k] = vfmaq_f32(sums[k], load(lhs + i + (k * kWidth)), load(rhs + i + (k * kWidth)));
            }
        }
        if (i < len) {
#pragma GCC unroll 4
            for (size_t k = 0; k < 4; ++k) {
                const size_t offset = i + (k * kWidth);
                if (offset < len) {
                    sums[k] = vfmaq_f32(sums[k], loadFirst(lhs + offset, len - offset), loadFirst(rhs + offset, len - offset));
                }
            }
        }
        return horizontalSum(combine(sums));
    }

    /** @brief Adds the products of the 4 values at offset to sum s of sumBlock. Partial for the end of the rows, which may be shorter. */
    template <bool Partial, size_t Rows, size_t Cols, size_t PerPass, class W>
    [[gnu::always_inline]] static void addProducts(float32x4_t (&block)[Rows][Cols][PerPass], size_t s, const float *input, const W *other, size_t inner,
                                                   size_t offset) {
        const auto loadAt = [offset, inner](const auto *start) {
            if constexpr (Partial) {
                return loadFirst(start + offset, inner - offset);
            } else {
                return load(start + offset);
            }
        };
        float32x4_t columns[Cols];
#pragma GCC unroll 8
        for (size_t c = 0; c < Cols; ++c) {
            columns[c] = loadAt(other + (c * inner));
        }
#pragma GCC unroll 8
        for (size_t r = 0; r < Rows; ++r) {
            const float32x4_t row = loadAt(input + (r * inner));
#pragma GCC unroll 8
            for (size_t c = 0; c < Cols; ++c) {
                block[r][c][s] = vfmaq_f32(block[r][c][s], columns[c], row);
            }
        }
    }

    /**
     * @brief Adds the values begin to end of the rows to PerPass of the 4 sums of dot, for each of Rows input rows with each of
     * Cols columns of other.
     *
     * Not inlined, because the compiler may then keep the sums in memory instead of registers. For the same reason, every loop
     * over the sums has a fixed number of steps, even at the end of the rows, so that it is unrolled and all indices are constants.
     *
     * @param sums Rows * Cols * PerPass vectors, added to
     * @param first the first of the sums: 0, PerPass, ...
     * @param begin a multiple of 16
     * @param end a multiple of 16, or inner
     */
    template <size_t Rows, size_t Cols, size_t PerPass, class W>
    [[gnu::noinline]] static void sumBlock(float32x4_t *sums, const float *input, const W *other, size_t inner, size_t first, size_t begin, size_t end) {
        float32x4_t block[Rows][Cols][PerPass]; // a local copy, so that the compiler keeps the sums in registers
#pragma GCC unroll 8
        for (size_t r = 0; r < Rows; ++r) {
#pragma GCC unroll 8
            for (size_t c = 0; c < Cols; ++c) {
#pragma GCC unroll 4
                for (size_t s = 0; s < PerPass; ++s) {
                    block[r][c][s] = sums[(((r * Cols) + c) * PerPass) + s];
                }
            }
        }
        size_t i = begin + (first * kWidth);
        for (; i + (PerPass * kWidth) <= end; i += 16) {
#pragma GCC unroll 4
            for (size_t s = 0; s < PerPass; ++s) {
                addProducts<false>(block, s, input, other, inner, i + (s * kWidth));
            }
        }
#pragma GCC unroll 4
        for (size_t s = 0; s < PerPass; ++s) {
            if (i + (s * kWidth) < end) { // only at the end of the rows, since begin and end are otherwise multiples of 16
                addProducts<true>(block, s, input, other, inner, i + (s * kWidth));
            }
        }
#pragma GCC unroll 8
        for (size_t r = 0; r < Rows; ++r) {
#pragma GCC unroll 8
            for (size_t c = 0; c < Cols; ++c) {
#pragma GCC unroll 4
                for (size_t s = 0; s < PerPass; ++s) {
                    sums[(((r * Cols) + c) * PerPass) + s] = block[r][c][s];
                }
            }
        }
    }

    /**
     * @brief Dot products of each of Rows input rows with each of Cols columns of other, computed together.
     *
     * Each input row is read once for Cols columns, and each column once for Rows rows. All 4 sums of dot need more registers
     * than the 32 there are for big blocks, so those go over the block in passes of 2 sums or 1, as many as fit in 24 registers
     * with room for the loaded values. Long rows are taken in parts that fit in the L1 cache, so that the passes over a part
     * don't have to read it from memory again. Each sum still adds in the same order, so the results are identical to dot.
     *
     * @param out Rows rows, outStride apart
     * @param input Rows rows of inner values
     * @param other Cols columns of inner values, stored one after another
     */
    template <size_t Rows, size_t Cols, class W>
    static void dotBlock(float *out, size_t outStride, const float *input, const W *other, size_t inner) {
        constexpr size_t max_sums = 24;
        constexpr size_t per_pass = Rows * Cols * 4 <= max_sums ? 4 : (Rows * Cols * 2 <= max_sums ? 2 : 1);
        // 8 KiB for 4 rows and 4 columns of float. Longer parts were slower on an Apple M4, also those that fit in its L1 cache.
        constexpr size_t part_len = 256;
        static_assert(part_len % 16 == 0, "parts must not split the 16 values that the 4 sums share");
        float32x4_t pass_sums[4 / per_pass][Rows * Cols * per_pass];
        for (auto &sums : pass_sums) {
            std::fill(std::begin(sums), std::end(sums), vdupq_n_f32(0.0F));
        }
        for (size_t begin = 0; begin < inner; begin += part_len) {
            const size_t end = std::min(begin + part_len, inner);
            for (size_t p = 0; p < 4 / per_pass; ++p) {
                sumBlock<Rows, Cols, per_pass>(pass_sums[p], input, other, inner, p * per_pass, begin, end);
            }
        }
        for (size_t r = 0; r < Rows; ++r) {
            float32x4_t totals[Cols];
            for (size_t c = 0; c < Cols; ++c) {
                float32x4_t sums[4];
                for (size_t k = 0; k < 4; ++k) {
                    sums[k] = pass_sums[k / per_pass][(((r * Cols) + c) * per_pass) + (k % per_pass)];
                }
                totals[c] = combine(sums);
            }
            float *out_row = out + (r * outStride);
            if constexpr (Cols == 4) {
                vst1q_f32(out_row, horizontalSums(totals[0], totals[1], totals[2], totals[3]));
            } else {
                for (size_t c = 0; c < Cols; ++c) {
                    out_row[c] = horizontalSum(totals[c]);
                }
            }
        }
    }

    /** @brief Dot products of all input rows with Cols columns of other: blocks of Rows rows, then one smaller block for the rest. */
    template <size_t Rows, size_t Cols, class W>
    static void dotRows(float *out, size_t outStride, const float *input, const W *other, size_t inner, size_t numRows) {
        size_t r = 0;
        for (; r + Rows <= numRows; r += Rows) {
            dotBlock<Rows, Cols>(out + (r * outStride), outStride, input + (r * inner), other, inner);
        }
        if constexpr (Rows > 1) {
            dotRows<Rows - 1, Cols>(out + (r * outStride), outStride, input + (r * inner), other, inner, numRows - r);
        }
    }

    /**
     * @brief out (numRows, cols) = input (numRows, inner) @ other (inner, cols), for other stored column by column, in blocks of
     * 4 rows by 4 columns.
     *
     * With very few rows, reading other from memory limits the speed. One column at a time is then faster, because the CPU
     * predicts a single stream of reads better. On an Apple M4 that was the case for one row, and for up to 3 with float weights,
     * which are twice as large.
     */
    template <ConvertsTo<float> W>
    static void matmulByColumn(float *out, const float *input, const W *other, size_t inner, size_t cols, size_t numRows) {
        constexpr size_t block_rows = 4;
        constexpr size_t block_cols = 4;
        constexpr size_t min_rows = std::is_same_v<W, float> ? 4 : 2;
        if (numRows < min_rows) {
            size_t c;
#pragma omp parallel for private(c)
            for (c = 0; c < cols; c++) {
                for (size_t r = 0; r < numRows; r++) {
                    out[(r * cols) + c] = dot(other + (c * inner), input + (r * inner), inner);
                }
            }
            return;
        }
        const size_t num_blocks = (cols + block_cols - 1) / block_cols;
        size_t b;
#pragma omp parallel for private(b)
        for (b = 0; b < num_blocks; b++) {
            const size_t begin = b * block_cols;
            const size_t end = std::min(begin + block_cols, cols);
            if (end - begin == block_cols) {
                dotRows<block_rows, block_cols>(out + begin, cols, input, other + (begin * inner), inner, numRows);
                continue;
            }
            for (size_t c = begin; c < end; ++c) {
                for (size_t r = 0; r < numRows; ++r) {
                    out[(r * cols) + c] = dot(other + (c * inner), input + (r * inner), inner);
                }
            }
        }
    }

    /** @brief e^x for 4 floats, computed like AVX512Kernels::exp and equally accurate. */
    static float32x4_t exp(float32x4_t x) {
        // Beyond these limits the result is infinity or 0 anyway. NaN stays NaN.
        x = vminq_f32(vdupq_n_f32(89.0F), vmaxq_f32(vdupq_n_f32(-104.0F), x));

        const float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(1.44269504F))); // to nearest, ties to even
        // ln(2) is subtracted in two parts, to keep the digits that a single float would lose.
        float32x4_t r = vfmsq_f32(x, n, vdupq_n_f32(0.693359375F));
        r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4F));

        float32x4_t poly = vdupq_n_f32(1.9875691500e-4F);
        for (const float coefficient : {1.3981999507e-3F, 8.3334519073e-3F, 4.1665795894e-2F, 1.6666665459e-1F, 5.0000001201e-1F, 1.0F, 1.0F}) {
            poly = vfmaq_f32(vdupq_n_f32(coefficient), poly, r);
        }

        // poly * 2^n in two steps, because 2^n itself can be too large or too small for a float.
        const auto powerOf2 = [](int32x4_t exponent) { return vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(exponent, vdupq_n_s32(127)), 23)); };
        const int32x4_t exponent = vcvtq_s32_f32(n); // n is a whole number already
        const int32x4_t half = vshrq_n_s32(exponent, 1);
        return vmulq_f32(vmulq_f32(poly, powerOf2(half)), powerOf2(vsubq_s32(exponent, half)));
    }

    /** @brief SiLU: out[i] = src[i] / (1 + exp(-src[i])), using NEON. */
    static void silu(float *out, const float *src, size_t len) {
        const auto silu = [](float32x4_t x) { return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.0F), exp(vnegq_f32(x)))); };
        size_t i = 0;
        for (; i + kWidth <= len; i += kWidth) {
            vst1q_f32(out + i, silu(vld1q_f32(src + i)));
        }
        if (i < len) {
            storeFirst(out + i, silu(loadFirst(src + i, len - i)), len - i);
        }
    }

    /** @brief In-place softmax over the first len elements of data using NEON. */
    static void softmax(float *data, size_t len) {
        const float32x4_t max_val = vdupq_n_f32(*std::max_element(data, data + len));
        // Two sums, so that one addition doesn't have to wait for the previous one.
        float32x4_t sums[2] = {vdupq_n_f32(0.0F), vdupq_n_f32(0.0F)};
        size_t i = 0;
        for (; i + (2 * kWidth) <= len; i += 2 * kWidth) {
            for (size_t k = 0; k < 2; ++k) {
                const float32x4_t val = exp(vsubq_f32(vld1q_f32(data + i + (k * kWidth)), max_val));
                vst1q_f32(data + i + (k * kWidth), val);
                sums[k] = vaddq_f32(sums[k], val);
            }
        }
        for (; i < len; i += kWidth) {
            const float32x4_t val = exp(vsubq_f32(loadFirst(data + i, len - i), max_val));
            storeFirst(data + i, val, len - i);
            sums[0] = vaddq_f32(sums[0], vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(val), maskFirst(len - i))));
        }

        const float scale = 1.0F / horizontalSum(vaddq_f32(sums[0], sums[1]));
        for (i = 0; i < len; ++i) {
            data[i] *= scale;
        }
    }

    /**
     * @brief Dot products of one vector with each of count rows, which are stride apart: out[r] = dot(rows + r * stride, vec).
     *
     * Takes 4 rows at a time, so that the sums of short rows, such as the keys of one attention head, are added up together at
     * the end. Each row has the 4 sums of dot, which fit in the registers, so the results are identical to dot.
     */
    static void dotEach(float *out, const float *vec, const float *rows, size_t stride, size_t len, size_t count) {
        size_t r = 0;
        for (; r + 4 <= count; r += 4) {
            const float *row = rows + (r * stride);
            float32x4_t sums[4][4];
#pragma GCC unroll 4
            for (size_t k = 0; k < 4; ++k) {
#pragma GCC unroll 4
                for (size_t s = 0; s < 4; ++s) {
                    sums[k][s] = vdupq_n_f32(0.0F);
                }
            }
            size_t i = 0;
            for (; i + 16 <= len; i += 16) {
#pragma GCC unroll 4
                for (size_t s = 0; s < 4; ++s) {
                    const size_t offset = i + (s * kWidth);
                    const float32x4_t x = vld1q_f32(vec + offset);
#pragma GCC unroll 4
                    for (size_t k = 0; k < 4; ++k) {
                        sums[k][s] = vfmaq_f32(sums[k][s], vld1q_f32(row + (k * stride) + offset), x);
                    }
                }
            }
#pragma GCC unroll 4
            for (size_t s = 0; s < 4; ++s) {
                const size_t offset = i + (s * kWidth);
                if (offset < len) {
                    const float32x4_t x = loadFirst(vec + offset, len - offset);
#pragma GCC unroll 4
                    for (size_t k = 0; k < 4; ++k) {
                        sums[k][s] = vfmaq_f32(sums[k][s], loadFirst(row + (k * stride) + offset, len - offset), x);
                    }
                }
            }
            vst1q_f32(out + r, horizontalSums(combine(sums[0]), combine(sums[1]), combine(sums[2]), combine(sums[3])));
        }
        for (; r < count; ++r) {
            out[r] = dot(rows + (r * stride), vec, len);
        }
    }

    /** @brief weightedSum for Vectors vectors of the output, the last of which has lastLen floats. */
    template <size_t Vectors>
    static void weightedSumBlock(float *out, const float *weights, const float *rows, size_t stride, size_t count, size_t lastLen) {
        // Enough sums per output for 16 independent multiply-adds, so that the CPU doesn't have to wait for one sum. Sum k gets
        // the rows k, k + num_sums, k + 2 * num_sums and so on.
        constexpr size_t num_sums = std::clamp<size_t>(16 / Vectors, 1, 4);
        float32x4_t sums[num_sums][Vectors];
#pragma GCC unroll 4
        for (size_t k = 0; k < num_sums; ++k) {
#pragma GCC unroll 16
            for (size_t v = 0; v < Vectors; ++v) {
                sums[k][v] = vdupq_n_f32(0.0F);
            }
        }
        // Adds row r to sum k. k is a constant wherever this is called, after unrolling.
        const auto addRow = [&](size_t r, size_t k) {
            const float32x4_t weight = vdupq_n_f32(weights[r]);
            const float *row = rows + (r * stride);
#pragma GCC unroll 16
            for (size_t v = 0; v + 1 < Vectors; ++v) {
                sums[k][v] = vfmaq_f32(sums[k][v], weight, vld1q_f32(row + (v * kWidth)));
            }
            constexpr size_t last = Vectors - 1;
            sums[k][last] = vfmaq_f32(sums[k][last], weight, loadFirst(row + (last * kWidth), lastLen));
        };
        size_t r = 0;
        for (; r + num_sums <= count; r += num_sums) {
#pragma GCC unroll 4
            for (size_t k = 0; k < num_sums; ++k) {
                addRow(r + k, k);
            }
        }
#pragma GCC unroll 4
        for (size_t k = 0; k + 1 < num_sums; ++k) {
            if (r + k < count) {
                addRow(r + k, k);
            }
        }
#pragma GCC unroll 16
        for (size_t v = 0; v < Vectors; ++v) {
            float32x4_t total = sums[0][v];
            if constexpr (num_sums == 4) {
                total = vaddq_f32(vaddq_f32(sums[0][v], sums[1][v]), vaddq_f32(sums[2][v], sums[3][v]));
            } else {
#pragma GCC unroll 4
                for (size_t k = 1; k < num_sums; ++k) {
                    total = vaddq_f32(total, sums[k][v]);
                }
            }
            storeFirst(out + (v * kWidth), total, v + 1 < Vectors ? kWidth : lastLen);
        }
    }

    /**
     * @brief Sum of count rows, which are stride apart, each multiplied by its weight. Keeps the output in registers until the end.
     *
     * Takes up to 64 floats of the output at a time, all of a usual attention head, so that each row is read only once, in whole
     * cache lines.
     */
    static void weightedSum(float *out, const float *weights, const float *rows, size_t stride, size_t len, size_t count) {
        constexpr size_t max_vectors = 16;
        // weightedSumBlock<1> to weightedSumBlock<max_vectors>, for the number of vectors in a block.
        static constexpr auto blocks = []<size_t... V>(std::index_sequence<V...>) {
            return std::array{&weightedSumBlock<V + 1>...};
        }(std::make_index_sequence<max_vectors>{});
        constexpr size_t block_len = max_vectors * kWidth;
        for (size_t i = 0; i < len; i += block_len) {
            const size_t num_vectors = (std::min(len - i, block_len) + kWidth - 1) / kWidth;
            const size_t last_len = len - i - ((num_vectors - 1) * kWidth);
            blocks[num_vectors - 1](out + i, weights, rows + i, stride, count, last_len);
        }
    }
};

} // namespace transformers_lite
#endif // __aarch64__ && __ARM_NEON
