#pragma once
#include <algorithm>
#include <cmath>
#include <type_traits>

#include "../compute/cpu.hpp"
#include "../tensor.hpp"
#include "ops_dispatch.hpp"

#ifdef __AVX512F__
#include "avx512_ops.hpp"
#elif defined(__AVX2__) && defined(__FMA__)
#include "avx2_ops.hpp"
#endif

namespace transformers_lite {

template <typename T>
struct Ops<CPU, T> {
    static void add(T *out, const T *lhs, const T *rhs, size_t len) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            addAVX512(out, lhs, rhs, len);
        } else {
            for (size_t i = 0; i < len; ++i) {
                out[i] = lhs[i] + rhs[i];
            }
        }
    }

    static void sub(T *out, const T *lhs, const T *rhs, size_t len) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            subAVX512(out, lhs, rhs, len);
        } else {
            for (size_t i = 0; i < len; ++i) {
                out[i] = lhs[i] - rhs[i];
            }
        }
    }

    static void mul(T *out, const T *lhs, const T *rhs, size_t len) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            mulAVX512(out, lhs, rhs, len);
        } else {
            for (size_t i = 0; i < len; ++i) {
                out[i] = lhs[i] * rhs[i];
            }
        }
    }

    static void div(T *out, const T *lhs, const T *rhs, size_t len) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            divAVX512(out, lhs, rhs, len);
        } else {
            for (size_t i = 0; i < len; ++i) {
                out[i] = lhs[i] / rhs[i];
            }
        }
    }

    static void scale(T *out, const T *src, T scalar, size_t len) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            scaleAVX512(out, src, scalar, len);
        } else {
            for (size_t i = 0; i < len; ++i) {
                out[i] = src[i] * scalar;
            }
        }
    }

    [[nodiscard]] static T dot(const T *lhs, const T *rhs, size_t len) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            return static_cast<T>(dotAVX512(lhs, rhs, len));
        } else if constexpr (kCPUAccelerator == CPUAccelerator::AVX2 && std::is_same_v<T, float>) {
            return static_cast<T>(dotAVX2(lhs, rhs, len));
        } else {
            // The compiler may not reorder floating-point additions, so with a single sum it can't use SIMD. With several, it
            // can add to all of them at once. The order is the same in every build, whichever SIMD instructions it has.
            constexpr size_t num_sums = 16;
            T sums[num_sums] = {};
            size_t i = 0;
            for (; i + num_sums <= len; i += num_sums) {
                for (size_t s = 0; s < num_sums; ++s) {
                    sums[s] += lhs[i + s] * rhs[i + s];
                }
            }
            T val = T(0);
            for (; i < len; ++i) {
                val += lhs[i] * rhs[i];
            }
            for (const T sum : sums) {
                val += sum;
            }
            return val;
        }
    }

    /** @brief out[i] += src[i] * scalar */
    static void addScaled(T *out, const T *src, T scalar, size_t len) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            addScaledAVX512(out, src, scalar, len);
        } else if constexpr (kCPUAccelerator == CPUAccelerator::AVX2 && std::is_same_v<T, float>) {
            addScaledAVX2(out, src, scalar, len);
        } else {
            for (size_t i = 0; i < len; ++i) {
                out[i] += src[i] * scalar;
            }
        }
    }

    /** @brief Dot products of vec with each of count rows, which are stride apart: out[r] = dot(rows + r * stride, vec). */
    static void dotEach(T *out, const T *vec, const T *rows, size_t stride, size_t len, size_t count) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            dotEachAVX512(out, vec, rows, stride, len, count);
        } else if constexpr (kCPUAccelerator == CPUAccelerator::AVX2 && std::is_same_v<T, float>) {
            dotEachAVX2(out, vec, rows, stride, len, count);
        } else {
            for (size_t r = 0; r < count; ++r) {
                out[r] = dot(rows + (r * stride), vec, len);
            }
        }
    }

    /** @brief Sum of count rows, which are stride apart, each multiplied by its weight. */
    static void weightedSum(T *out, const T *weights, const T *rows, size_t stride, size_t len, size_t count) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            weightedSumAVX512(out, weights, rows, stride, len, count);
        } else if constexpr (kCPUAccelerator == CPUAccelerator::AVX2 && std::is_same_v<T, float>) {
            weightedSumAVX2(out, weights, rows, stride, len, count);
        } else {
            std::fill_n(out, len, T(0));
            for (size_t r = 0; r < count; ++r) {
                addScaled(out, rows + (r * stride), weights[r], len);
            }
        }
    }

    // Both compute out (numRows, cols) = input (numRows, inner) @ other (inner, cols). They give the same result, and
    // differ in how other is stored.

    /** @brief For other stored column by column: each output is one dot product. */
    static void matmulByColumn(T *out, const T *input, const T *other, size_t inner, size_t cols, size_t numRows) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            if (numRows > 1) {
                matmulByColumnAVX512(out, input, other, inner, cols, numRows);
                return;
            }
        } else if constexpr (kCPUAccelerator == CPUAccelerator::AVX2 && std::is_same_v<T, float>) {
            if (numRows > 1) {
                matmulByColumnAVX2(out, input, other, inner, cols, numRows);
                return;
            }
        }
        size_t c;
#pragma omp parallel for private(c)
        for (c = 0; c < cols; c++) {
            // All input rows for one column, so that other is read from memory only once.
            for (size_t r = 0; r < numRows; r++) {
                out[(r * cols) + c] = dot(other + (c * inner), input + (r * inner), inner);
            }
        }
    }

    /** @brief For other stored row by row: each output row is a weighted sum of the rows of other. */
    static void matmulByRow(T *out, const T *input, const T *other, size_t inner, size_t cols, size_t numRows) {
        size_t r;
#pragma omp parallel for private(r) if (numRows > 1)
        for (r = 0; r < numRows; r++) {
            T *out_row = out + (r * cols);
            std::fill_n(out_row, cols, T(0));
            for (size_t i = 0; i < inner; i++) {
                addScaled(out_row, other + (i * cols), input[(r * inner) + i], cols);
            }
        }
    }

    /** @brief RMS normalization of one row. */
    static void rmsNorm(T *out, const T *src, const T *weight, size_t len) {
        const T mean_square = (dot(src, src, len) / static_cast<T>(len)) + static_cast<T>(1e-5);
        scale(out, src, static_cast<T>(1) / std::sqrt(mean_square), len);
        mul(out, out, weight, len);
    }

    /** @brief SiLU: out[i] = src[i] / (1 + exp(-src[i])), split across threads if there are many elements. */
    static void silu(T *out, const T *src, size_t len) {
        // Starting threads takes a microsecond or two. One thread computes about 8 chunks in that time with AVX2 or AVX-512.
        constexpr size_t chunk_len = 1024;
        const size_t num_chunks = (len + chunk_len - 1) / chunk_len;
        size_t i;
#pragma omp parallel for private(i) if (num_chunks > 8)
        for (i = 0; i < num_chunks; i++) {
            const size_t begin = i * chunk_len;
            siluChunk(out + begin, src + begin, std::min(chunk_len, len - begin));
        }
    }

    /** @brief SiLU of one chunk, on the calling thread. */
    static void siluChunk(T *out, const T *src, size_t len) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            siluAVX512(out, src, len);
        } else if constexpr (kCPUAccelerator == CPUAccelerator::AVX2 && std::is_same_v<T, float>) {
            siluAVX2(out, src, len);
        } else {
            for (size_t i = 0; i < len; ++i) {
                T val = src[i];
                out[i] = val / (static_cast<T>(1) + std::exp(-val));
            }
        }
    }

    /** @brief a * b + c. Always fused in builds with AVX2 or AVX-512, so that the result doesn't depend on what the compiler chooses, see avx512_ops.hpp. */
    [[nodiscard]] static T mulAdd(T a, T b, T c) {
        if constexpr (kCPUAccelerator != CPUAccelerator::NONE) {
            return std::fma(a, b, c);
        } else {
            return (a * b) + c;
        }
    }

    /** @brief Rotate one query row and one key row, each with all heads concatenated. */
    static void rope(T *query, T *key, int pos, size_t headDim, size_t embedDim, size_t kvDim) {
        for (size_t index = 0; index < headDim; index += 2) {
            // The angle depends only on the index within the head, so all heads share it.
            const T freq = static_cast<T>(1) / std::pow(static_cast<T>(10000), index / static_cast<T>(headDim));
            const T theta = static_cast<T>(pos) * freq;
            const T fcr = std::cos(theta);
            const T fci = std::sin(theta);
            const auto rotateHeads = [&](T *vec, size_t len) {
                for (size_t i = index; i < len; i += headDim) {
                    const T real = vec[i];
                    const T imag = vec[i + 1];
                    vec[i] = mulAdd(real, fcr, -(imag * fci));
                    vec[i + 1] = mulAdd(real, fci, imag * fcr);
                }
            };
            rotateHeads(query, embedDim);
            rotateHeads(key, kvDim);
        }
    }

    static void softmax(T *data, size_t len) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            softmaxAVX512(data, len);
        } else if constexpr (kCPUAccelerator == CPUAccelerator::AVX2 && std::is_same_v<T, float>) {
            softmaxAVX2(data, len);
        } else {
            T max_val = data[0];
            for (size_t i = 1; i < len; ++i) {
                if (data[i] > max_val) {
                    max_val = data[i];
                }
            }
            T sum = T(0);
            for (size_t i = 0; i < len; ++i) {
                data[i] = std::exp(data[i] - max_val);
                sum += data[i];
            }
            for (size_t i = 0; i < len; ++i) {
                data[i] /= sum;
            }
        }
    }

    /**
     * @brief Attention over views whose rows (last dimension) are contiguous; the other strides are free.
     *
     * Shapes are documented and checked in the scaledDotProductAttention() factory function.
     */
    static void scaledDotProductAttention(TensorView<T> &out, const TensorView<T> &query, const TensorView<T> &key, const TensorView<T> &value,
                                          TensorView<T> &attBuf, bool isCausal, size_t pastKeys) {
        const size_t rank = query.shape().numDims();
        const size_t batch_size = rank == 4 ? query.shape()[0] : 1;
        const size_t num_heads = query.shape()[rank - 3];
        const size_t n_queries = query.shape()[rank - 2];
        const size_t head_dim = query.shape()[rank - 1];
        const size_t n_keys = key.shape()[rank - 2];
        const size_t queries_per_kv = num_heads / key.shape()[rank - 3];
        const T scale = static_cast<T>(1) / std::sqrt(static_cast<T>(head_dim));

        // Offset of the first row of one head.
        const auto headOffset = [rank](const Shape &shape, size_t batch, size_t head) {
            return (rank == 4 ? batch * shape.stride(0) : 0) + (head * shape.stride(rank - 3));
        };
        const size_t query_stride = query.shape().stride(rank - 2);
        const size_t key_stride = key.shape().stride(rank - 2);
        const size_t value_stride = value.shape().stride(rank - 2);
        const size_t out_stride = out.shape().stride(rank - 2);

        size_t i;
#pragma omp parallel for private(i)
        for (i = 0; i < batch_size * num_heads; i++) {
            const size_t batch = i / num_heads;
            const size_t head = i % num_heads;
            const T *query_h = query.data() + headOffset(query.shape(), batch, head);
            const T *key_h = key.data() + headOffset(key.shape(), batch, head / queries_per_kv);
            const T *value_h = value.data() + headOffset(value.shape(), batch, head / queries_per_kv);
            T *out_h = out.data() + headOffset(out.shape(), batch, head);
            T *att = attBuf.data() + (i * attBuf.shape().stride(0)); // reused for every query of this head

            for (size_t q = 0; q < n_queries; q++) {
                const T *query_row = query_h + (q * query_stride);
                T *out_row = out_h + (q * out_stride);
                const size_t visible = isCausal ? std::min(pastKeys + q + 1, n_keys) : n_keys;

                dotEach(att, query_row, key_h, key_stride, head_dim, visible);
                Ops::scale(att, att, scale, visible);
                softmax(att, visible);
                weightedSum(out_row, att, value_h, value_stride, head_dim, visible);
            }
        }
    }
};

} // namespace transformers_lite
