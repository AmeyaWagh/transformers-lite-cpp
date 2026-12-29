#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "../types.hpp"

namespace transformers_lite {

/**
 * @brief Kernels as plain loops, for any CPU and element type.
 *
 * A struct for an instruction set, such as AVX2Kernels, derives from this one and replaces the kernels it can speed up.
 * The others are inherited. Ops<CPU, T> uses the best struct for the build, see cpu_ops.hpp.
 *
 * dot and matmulByColumn also take weights of another type. A derived struct inherits those with using, next to its own
 * versions for float.
 *
 * matmulByColumn must add up each output in the same order however many input rows it gets. Otherwise a whole prompt would
 * give slightly different results from one token at a time.
 */
template <class T>
struct PlainKernels {
    static void add(T *out, const T *lhs, const T *rhs, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            out[i] = lhs[i] + rhs[i];
        }
    }

    static void sub(T *out, const T *lhs, const T *rhs, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            out[i] = lhs[i] - rhs[i];
        }
    }

    static void mul(T *out, const T *lhs, const T *rhs, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            out[i] = lhs[i] * rhs[i];
        }
    }

    static void div(T *out, const T *lhs, const T *rhs, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            out[i] = lhs[i] / rhs[i];
        }
    }

    static void scale(T *out, const T *src, T scalar, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            out[i] = src[i] * scalar;
        }
    }

    /** @brief out[i] += src[i] * scalar */
    static void addScaled(T *out, const T *src, T scalar, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            out[i] += src[i] * scalar;
        }
    }

    /** @brief Dot product. lhs can be of another type, such as bfloat16 weights; its values are converted to T one by one. */
    template <ConvertsTo<T> W>
    [[nodiscard]] static T dot(const W *lhs, const T *rhs, size_t len) {
        // The compiler may not reorder floating-point additions, so with a single sum it can't use SIMD. With several, it
        // can add to all of them at once. The order is the same in every build, whichever SIMD instructions it has.
        constexpr size_t num_sums = 16;
        std::array<T, num_sums> sums{};
        size_t i = 0;
        for (; i + num_sums <= len; i += num_sums) {
            for (size_t s = 0; s < num_sums; ++s) {
                sums[s] += static_cast<T>(lhs[i + s]) * rhs[i + s];
            }
        }
        T val = T(0);
        for (; i < len; ++i) {
            val += static_cast<T>(lhs[i]) * rhs[i];
        }
        for (const T sum : sums) {
            val += sum;
        }
        return val;
    }

    /** @brief Dot products of vec with each of count rows, which are stride apart: out[r] = dot(rows + r * stride, vec). */
    static void dotEach(T *out, const T *vec, const T *rows, size_t stride, size_t len, size_t count) {
        for (size_t r = 0; r < count; ++r) {
            out[r] = dot(rows + (r * stride), vec, len);
        }
    }

    /** @brief Sum of count rows, which are stride apart, each multiplied by its weight. */
    static void weightedSum(T *out, const T *weights, const T *rows, size_t stride, size_t len, size_t count) {
        std::fill_n(out, len, T(0));
        for (size_t r = 0; r < count; ++r) {
            addScaled(out, rows + (r * stride), weights[r], len);
        }
    }

    /** @brief out (numRows, cols) = input (numRows, inner) @ other (inner, cols), for other stored column by column: each output is one dot product. */
    template <ConvertsTo<T> W>
    static void matmulByColumn(T *out, const T *input, const W *other, size_t inner, size_t cols, size_t numRows) {
#pragma omp parallel for
        for (size_t c = 0; c < cols; c++) {
            if constexpr (!std::is_same_v<W, T>) {
                if (numRows > 1) { // convert the column only once
                    const std::vector<T> column(other + (c * inner), other + ((c + 1) * inner));
                    for (size_t r = 0; r < numRows; r++) {
                        out[(r * cols) + c] = dot(column.data(), input + (r * inner), inner);
                    }
                    continue;
                }
            }
            // All input rows for one column, so that other is read from memory only once.
            for (size_t r = 0; r < numRows; r++) {
                out[(r * cols) + c] = dot(other + (c * inner), input + (r * inner), inner);
            }
        }
    }

    /** @brief SiLU: out[i] = src[i] / (1 + exp(-src[i])). */
    static void silu(T *out, const T *src, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            T val = src[i];
            out[i] = val / (static_cast<T>(1) + std::exp(-val));
        }
    }

    /** @brief In-place softmax over the first len elements of data. */
    static void softmax(T *data, size_t len) {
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
};

} // namespace transformers_lite
