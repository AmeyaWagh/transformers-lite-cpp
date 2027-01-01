#pragma once
#include <algorithm>
#include <cmath>
#include <type_traits>

#include "../compute/cpu.hpp"
#include "../tensor.hpp"
#include "avx2_kernels.hpp"   // IWYU pragma: keep
#include "avx512_kernels.hpp" // IWYU pragma: keep
#include "neon_kernels.hpp"   // IWYU pragma: keep
#include "plain_kernels.hpp"

namespace transformers_lite {

// The float kernels for this build. To add an instruction set, write a struct like AVX2Kernels and select it here.
#if defined(__AVX512F__)
using FloatKernels = AVX512Kernels;
#elif defined(__AVX2__) && defined(__FMA__)
using FloatKernels = AVX2Kernels;
#elif defined(__aarch64__) && defined(__ARM_NEON)
using FloatKernels = NEONKernels;
#else
using FloatKernels = PlainKernels<float>;
#endif

/** @brief The best kernels for element type T. Chosen at compile time, so calling them costs nothing extra. */
template <class T>
using CPUKernels = std::conditional_t<std::is_same_v<T, float>, FloatKernels, PlainKernels<T>>;

/** @brief The ops on the CPU: all kernels, which are inherited, and the ops that are built from them. */
template <typename T>
struct Ops<CPU, T> : CPUKernels<T> {
    using Kernels = CPUKernels<T>;

    /** @brief The same as matmulByColumn, but for other stored row by row: each output row is a weighted sum of the rows of other. */
    static void matmulByRow(T *out, const T *input, const T *other, size_t inner, size_t cols, size_t numRows) {
#pragma omp parallel for if (numRows > 1)
        for (size_t r = 0; r < numRows; r++) {
            T *out_row = out + (r * cols);
            std::fill_n(out_row, cols, T(0));
            for (size_t i = 0; i < inner; i++) {
                Kernels::addScaled(out_row, other + (i * cols), input[(r * inner) + i], cols);
            }
        }
    }

    /** @brief Add bias (cols,) to each row of out. Its values are converted to T if it is stored in another type, such as bfloat16. */
    template <ConvertsTo<T> W>
    static void addBias(T *out, const W *bias, size_t cols, size_t numRows) {
        for (size_t r = 0; r < numRows; r++) {
            T *out_row = out + (r * cols);
            for (size_t i = 0; i < cols; i++) {
                out_row[i] += static_cast<T>(bias[i]);
            }
        }
    }

    /** @brief RMS normalization of one row. */
    static void rmsNorm(T *out, const T *src, const T *weight, size_t len, T eps) {
        const T mean_square = (Kernels::dot(src, src, len) / static_cast<T>(len)) + eps;
        Kernels::scale(out, src, static_cast<T>(1) / std::sqrt(mean_square), len);
        Kernels::mul(out, out, weight, len);
    }

    /** @brief Layer normalization of one row: (src - mean) / sqrt(var + eps) * weight + bias. */
    static void layerNorm(T *out, const T *src, const T *weight, const T *bias, size_t len, T eps) {
        double sum = 0.0;
        for (size_t i = 0; i < len; ++i) {
            sum += static_cast<double>(src[i]);
        }
        const double mean = sum / static_cast<double>(len);
        double var_sum = 0.0;
        for (size_t i = 0; i < len; ++i) {
            const double diff = static_cast<double>(src[i]) - mean;
            var_sum += diff * diff;
        }
        const double inv_std = 1.0 / std::sqrt((var_sum / static_cast<double>(len)) + static_cast<double>(eps));
        for (size_t i = 0; i < len; ++i) {
            const double normalized = (static_cast<double>(src[i]) - mean) * inv_std;
            out[i] = static_cast<T>((normalized * static_cast<double>(weight[i])) + static_cast<double>(bias[i]));
        }
    }

    /** @brief SiLU: out[i] = src[i] / (1 + exp(-src[i])), split across threads if there are many elements. */
    static void silu(T *out, const T *src, size_t len) {
        // Starting threads takes a microsecond or two. One thread computes about 8 chunks in that time with AVX2 or AVX-512.
        constexpr size_t chunk_len = 1024;
        const size_t num_chunks = (len + chunk_len - 1) / chunk_len;
#pragma omp parallel for if (num_chunks > 8)
        for (size_t i = 0; i < num_chunks; i++) {
            const size_t begin = i * chunk_len;
            Kernels::silu(out + begin, src + begin, std::min(chunk_len, len - begin));
        }
    }

    /**
     * @brief a * b + c. Always fused in builds with SIMD kernels (AVX2, AVX-512 or NEON), so that the result doesn't depend on what the compiler
     * chooses, see avx512_kernels.hpp.
     */
    [[nodiscard]] static T mulAdd(T a, T b, T c) {
        if constexpr (kCPUAccelerator != CPUAccelerator::NONE) {
            return std::fma(a, b, c);
        } else {
            return (a * b) + c;
        }
    }

    /** @brief Rotate one query row and one key row, each with all heads concatenated. frequencies has headDim / 2 values. */
    static void rope(T *query, T *key, int pos, const T *frequencies, size_t headDim, size_t embedDim, size_t kvDim) {
        for (size_t index = 0; index < headDim; index += 2) {
            // The angle depends only on the index within the head, so all heads share it.
            const T theta = static_cast<T>(pos) * frequencies[index / 2];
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

#pragma omp parallel for
        for (size_t i = 0; i < batch_size * num_heads; i++) {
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

                Kernels::dotEach(att, query_row, key_h, key_stride, head_dim, visible);
                Kernels::scale(att, att, scale, visible);
                Kernels::softmax(att, visible);
                Kernels::weightedSum(out_row, att, value_h, value_stride, head_dim, visible);
            }
        }
    }
};

} // namespace transformers_lite
