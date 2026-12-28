#pragma once
#include <algorithm>
#include <cmath>
#include <type_traits>

#include "../compute/cpu.hpp"
#include "../tensor.hpp"
#include "ops_dispatch.hpp"

#ifdef __AVX512F__
#include "avx512_ops.hpp"
#endif

namespace transformers_lite {

template <typename T> struct Ops<CPU, T> {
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
        } else {
            T val = T(0);
            for (size_t i = 0; i < len; ++i) {
                val += lhs[i] * rhs[i];
            }
            return val;
        }
    }

    /** @brief out[i] += src[i] * scalar */
    static void addScaled(T *out, const T *src, T scalar, size_t len) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            addScaledAVX512(out, src, scalar, len);
        } else {
            for (size_t i = 0; i < len; ++i) {
                out[i] += src[i] * scalar;
            }
        }
    }

    static void matmul(T *out, const T *input, const T *weights, int inDim, int outDim) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            matmulAVX512(out, input, weights, inDim, outDim);
        } else {
            int i;
#pragma omp parallel for private(i)
            for (i = 0; i < outDim; i++) {
                T val = T(0);
                for (int j = 0; j < inDim; j++) {
                    val += weights[(i * inDim) + j] * input[j];
                }
                out[i] = val;
            }
        }
    }

    static void silu(T *out, const T *src, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            T val = src[i];
            out[i] = val / (static_cast<T>(1) + std::exp(-val));
        }
    }

    static void rope(T *query, T *keys, int pos, size_t headSize, size_t dim, size_t kvDim) {
        for (size_t i = 0; i < dim; i += 2) {
            size_t head_dim = i % headSize;
            T freq = static_cast<T>(1) / std::pow(static_cast<T>(10000), head_dim / static_cast<T>(headSize));
            T theta = static_cast<T>(pos) * freq;
            T fcr = std::cos(theta);
            T fci = std::sin(theta);
            size_t rotn = i < kvDim ? 2 : 1;
            for (size_t r = 0; r < rotn; r++) {
                T *vec = r == 0 ? query : keys;
                T real = vec[i];
                T imag = vec[i + 1];
                vec[i] = (real * fcr) - (imag * fci);
                vec[i + 1] = (real * fci) + (imag * fcr);
            }
        }
    }

    static void softmax(T *data, size_t len) {
        if constexpr (kCPUAccelerator == CPUAccelerator::AVX512 && std::is_same_v<T, float>) {
            softmaxAVX512(data, len);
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
                                          TensorView<T> &attBuf, bool isCausal) {
        const size_t n_heads = query.shape()[0];
        const size_t n_queries = query.shape()[1];
        const size_t head_size = query.shape()[2];
        const size_t n_keys = key.shape()[1];
        const size_t queries_per_kv = n_heads / key.shape()[0];
        const T scale = static_cast<T>(1) / std::sqrt(static_cast<T>(head_size));

        const T *key_data = key.data();
        const T *value_data = value.data();
        const size_t key_stride = key.shape().stride(1);
        const size_t value_stride = value.shape().stride(1);

        size_t h;
#pragma omp parallel for private(h)
        for (h = 0; h < n_heads; h++) {
            const T *key_h = key_data + ((h / queries_per_kv) * key.shape().stride(0));
            const T *value_h = value_data + ((h / queries_per_kv) * value.shape().stride(0));
            T *att = attBuf.data() + (h * attBuf.shape().stride(0)); // reused for every query of this head

            for (size_t q = 0; q < n_queries; q++) {
                const T *query_row = query.data() + (h * query.shape().stride(0)) + (q * query.shape().stride(1));
                T *out_row = out.data() + (h * out.shape().stride(0)) + (q * out.shape().stride(1));
                const size_t visible = isCausal ? std::min(q + 1, n_keys) : n_keys;

                for (size_t t = 0; t < visible; t++) {
                    att[t] = dot(query_row, key_h + (t * key_stride), head_size) * scale;
                }
                softmax(att, visible);

                std::fill_n(out_row, head_size, T(0));
                for (size_t t = 0; t < visible; t++) {
                    addScaled(out_row, value_h + (t * value_stride), att[t], head_size);
                }
            }
        }
    }
};

} // namespace transformers_lite
