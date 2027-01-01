#pragma once
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <type_traits>

#include "../rope.hpp"
#include "../tensor.hpp"
#include "../types.hpp"

namespace transformers_lite {

// ── MatMulExpr ────────────────────────────────────────────────────────────────

/** @brief Size of the last dimension; the dimensions before it are treated as a list of rows. */
inline auto rowSize(const Shape &shape) -> size_t {
    return shape.isScalar() ? 1 : shape[shape.numDims() - 1];
}

template <class Device, typename T>
struct MatMulExpr {
    TensorView<T> input; // (..., inner)
    TensorView<T> other; // (inner, cols)

    [[nodiscard]] Shape outputShape() const { return input.shape().withLastDim(other.shape()[1]); }

    void evalInto(TensorView<T> &out) const {
        const size_t inner = other.shape()[0];
        const size_t cols = other.shape()[1];
        const size_t num_rows = input.size() / inner;
        if (other.transpose(0, 1).isContiguous()) {
            Ops<Device, T>::matmulByColumn(out.data(), input.data(), other.data(), inner, cols, num_rows);
        } else {
            Ops<Device, T>::matmulByRow(out.data(), input.data(), other.data(), inner, cols, num_rows);
        }
    }
};

// ── LinearExpr ────────────────────────────────────────────────────────────────

// Uses the matmul kernel directly instead of going through matmul(input, weight.transpose(0, 1)), which was
// measurably slower for single tokens. W is the type of the weights.
template <class Device, typename T, typename W>
struct LinearExpr {
    TensorView<T> input;  // (..., in_features)
    TensorView<W> weight; // (out_features, in_features)
    TensorView<W> bias;   // (out_features,), or without data if there is none

    [[nodiscard]] Shape outputShape() const { return input.shape().withLastDim(weight.shape()[0]); }

    void evalInto(TensorView<T> &out) const {
        const size_t out_features = weight.shape()[0];
        const size_t in_features = weight.shape()[1];
        const size_t num_rows = input.size() / in_features;
        Ops<Device, T>::matmulByColumn(out.data(), input.data(), weight.data(), in_features, out_features, num_rows);
        if (bias.data() != nullptr) {
            Ops<Device, T>::addBias(out.data(), bias.data(), out_features, num_rows);
        }
    }
};

// ── RMSNormExpr ───────────────────────────────────────────────────────────────

template <class Device, typename T, typename W>
struct RMSNormExpr {
    TensorView<T> x;      // (..., n)
    TensorView<W> weight; // (n,)
    T eps;

    [[nodiscard]] Shape outputShape() const { return x.shape(); }

    void evalInto(TensorView<T> &out) const {
        if constexpr (std::is_same_v<W, T>) {
            normalizeRows(out, weight);
        } else { // convert the weights once instead of for every row
            Tensor<Device, T> converted(weight.shape());
            Device::copy(weight.data(), converted.data(), weight.size());
            normalizeRows(out, converted);
        }
    }

 private:
    void normalizeRows(TensorView<T> &out, const TensorView<T> &scale) const {
        const size_t len = scale.size();
        for (size_t offset = 0; offset < x.size(); offset += len) {
            Ops<Device, T>::rmsNorm(out.data() + offset, x.data() + offset, scale.data(), len, eps);
        }
    }
};

// ── LayerNormExpr ─────────────────────────────────────────────────────────────

template <class Device, typename T, typename W>
struct LayerNormExpr {
    TensorView<T> x;      // (..., n)
    TensorView<W> weight; // (n,)
    TensorView<W> bias;   // (n,)
    T eps;

    [[nodiscard]] Shape outputShape() const { return x.shape(); }

    void evalInto(TensorView<T> &out) const {
        if constexpr (std::is_same_v<W, T>) {
            normalizeRows(out, weight, bias);
        } else { // convert the weights once instead of for every row
            Tensor<Device, T> converted_weight(weight.shape());
            Tensor<Device, T> converted_bias(bias.shape());
            Device::copy(weight.data(), converted_weight.data(), weight.size());
            Device::copy(bias.data(), converted_bias.data(), bias.size());
            normalizeRows(out, converted_weight, converted_bias);
        }
    }

 private:
    void normalizeRows(TensorView<T> &out, const TensorView<T> &scale, const TensorView<T> &shift) const {
        const size_t len = scale.size();
        for (size_t offset = 0; offset < x.size(); offset += len) {
            Ops<Device, T>::layerNorm(out.data() + offset, x.data() + offset, scale.data(), shift.data(), len, eps);
        }
    }
};

// ── ElementwiseExpr ───────────────────────────────────────────────────────────

/** @brief a and b combined element by element. Kernel is the function that does it, e.g. Ops<Device, T>::add. */
template <class Device, typename T, auto Kernel>
struct ElementwiseExpr {
    TensorView<T> a;
    TensorView<T> b;

    [[nodiscard]] Shape outputShape() const { return a.shape(); }

    void evalInto(TensorView<T> &out) const { Kernel(out.data(), a.data(), b.data(), a.size()); }
};

// ── SiluExpr ──────────────────────────────────────────────────────────────────

template <class Device, typename T>
struct SiluExpr {
    TensorView<T> x;

    [[nodiscard]] Shape outputShape() const { return x.shape(); }

    void evalInto(TensorView<T> &out) const { Ops<Device, T>::silu(out.data(), x.data(), x.size()); }
};

// ── RopeExpr ──────────────────────────────────────────────────────────────────

template <class Device, typename T>
struct RopeExpr {
    TensorView<T> q;               // (..., seq, embed_dim) or (embed_dim,)
    mutable TensorView<T> k;       // (..., seq, kv_dim) or (kv_dim,), rotated in-place as a side effect
    int pos;                       // position of the first entry of each sequence
    Tensor<Device, T> frequencies; // (head_dim / 2,)

    [[nodiscard]] Shape outputShape() const { return q.shape(); }

    void evalInto(TensorView<T> &out) const {
        if (out.data() != q.data()) {
            Device::copy(q.data(), out.data(), q.size()); // memory op stays on Device
        }
        const size_t head_dim = 2 * frequencies.size();
        const size_t embed_dim = rowSize(q.shape());
        const size_t kv_dim = rowSize(k.shape());
        const size_t num_rows = q.size() / embed_dim;
        const size_t seq = q.shape().numDims() < 2 ? 1 : q.shape()[q.shape().numDims() - 2];
        if (num_rows == 1) {
            Ops<Device, T>::rope(out.data(), k.data(), pos, frequencies.data(), head_dim, embed_dim, kv_dim);
            return;
        }
#pragma omp parallel for
        for (size_t row = 0; row < num_rows; ++row) {
            Ops<Device, T>::rope(out.data() + (row * embed_dim), k.data() + (row * kv_dim), pos + static_cast<int>(row % seq), frequencies.data(), head_dim,
                                 embed_dim, kv_dim);
        }
    }
};

// ── ScaledDotProductAttentionExpr ─────────────────────────────────────────────

template <class Device, typename T>
struct ScaledDotProductAttentionExpr {
    TensorView<T> query;           // ([batch,] num_heads, n_queries, head_dim)
    TensorView<T> key;             // ([batch,] num_kv_heads, n_keys, head_dim)
    TensorView<T> value;           // ([batch,] num_kv_heads, n_keys, head_dim)
    mutable TensorView<T> att_buf; // (>= batch * num_heads, >= n_keys), scratch written during eval
    bool is_causal;
    size_t past_keys;

    [[nodiscard]] Shape outputShape() const { return query.shape().packed(); }

    /** @brief Follows the strides of out, so this can also write into a view whose rows are contiguous. */
    void evalInto(TensorView<T> &out) const { Ops<Device, T>::scaledDotProductAttention(out, query, key, value, att_buf, is_causal, past_keys); }
};

// ── Factory functions ──────────────────────────────────────────────────────────

/**
 * @brief Matrix product input @ other, like torch.matmul with a 2-D second argument.
 *
 * @param input (..., n), contiguous
 * @param other (n, m), contiguous or the transpose of a contiguous matrix
 * @return expression of shape (..., m)
 * @throws std::invalid_argument if the shapes or memory layouts do not fit
 */
template <class Device, typename T>
[[nodiscard]] auto matmul(const Tensor<Device, T> &input, const Tensor<Device, T> &other) -> MatMulExpr<Device, T> {
    if (other.shape().numDims() != 2 || input.shape().isScalar() || rowSize(input.shape()) != other.shape()[0]) {
        throw std::invalid_argument("matmul: input must be (..., n) and other (n, m)");
    }
    if (!other.isContiguous() && !other.transpose(0, 1).isContiguous()) {
        throw std::invalid_argument("matmul: other must be contiguous or the transpose of a contiguous matrix, make a packed copy with contiguous() first");
    }
    requireContiguous("matmul", input);
    return {TensorView<T>{input}, TensorView<T>{other}};
}

/**
 * @brief Linear transform, like torch.nn.functional.linear. Same as matmul(input, weight.transpose(0, 1)).
 *
 * @param input (..., in_features), contiguous
 * @param weight (out_features, in_features), contiguous, as in torch.nn.Linear; may be stored in another type, such as bfloat16
 * @return expression of shape (..., out_features)
 * @throws std::invalid_argument if the shapes or memory layouts do not fit
 */
template <class Device, typename T, ConvertsTo<T> W>
[[nodiscard]] auto linear(const Tensor<Device, T> &input, const Tensor<Device, W> &weight) -> LinearExpr<Device, T, W> {
    if (weight.shape().numDims() != 2 || input.shape().isScalar() || rowSize(input.shape()) != weight.shape()[1]) {
        throw std::invalid_argument("linear: input must be (..., in_features) and weight (out_features, in_features)");
    }
    requireContiguous("linear", input);
    requireContiguous("linear", weight);
    return {TensorView<T>{input}, TensorView<W>{weight}, TensorView<W>{}};
}

/**
 * @brief Same, and adds bias to each row of the result.
 *
 * @param bias (out_features,), contiguous, stored in the same type as weight
 */
template <class Device, typename T, ConvertsTo<T> W>
[[nodiscard]] auto linear(const Tensor<Device, T> &input, const Tensor<Device, W> &weight, const Tensor<Device, W> &bias) -> LinearExpr<Device, T, W> {
    LinearExpr<Device, T, W> result = linear(input, weight);
    if (bias.shape() != Shape(weight.shape()[0])) {
        throw std::invalid_argument("linear: bias must be (out_features,)");
    }
    requireContiguous("linear", bias);
    result.bias = TensorView<W>{bias};
    return result;
}

/** @brief RMS normalization of each row of input (..., n), scaled by weight (n,). */
template <class Device, typename T, ConvertsTo<T> W>
[[nodiscard]] auto rmsNorm(const Tensor<Device, T> &input, const Tensor<Device, W> &weight,
                           std::type_identity_t<T> eps = static_cast<T>(1e-5)) -> RMSNormExpr<Device, T, W> {
    if (weight.shape().numDims() != 1 || input.shape().isScalar() || rowSize(input.shape()) != weight.size()) {
        throw std::invalid_argument("rmsNorm: input must be (..., n) and weight (n,)");
    }
    requireContiguous("rmsNorm", input);
    requireContiguous("rmsNorm", weight);
    return {TensorView<T>{input}, TensorView<W>{weight}, eps};
}

/** @brief Layer normalization of each row of input (..., n), scaled by weight (n,) and shifted by bias (n,). */
template <class Device, typename T, ConvertsTo<T> W>
[[nodiscard]] auto layerNorm(const Tensor<Device, T> &input, const Tensor<Device, W> &weight, const Tensor<Device, W> &bias,
                             std::type_identity_t<T> eps = static_cast<T>(1e-5)) -> LayerNormExpr<Device, T, W> {
    if (weight.shape().numDims() != 1 || bias.shape() != weight.shape() || input.shape().isScalar() || rowSize(input.shape()) != weight.size()) {
        throw std::invalid_argument("layerNorm: input must be (..., n), weight (n,), and bias (n,)");
    }
    requireContiguous("layerNorm", input);
    requireContiguous("layerNorm", weight);
    requireContiguous("layerNorm", bias);
    return {TensorView<T>{input}, TensorView<W>{weight}, TensorView<W>{bias}, eps};
}

template <class Device, typename T>
[[nodiscard]] auto silu(const Tensor<Device, T> &input) -> SiluExpr<Device, T> {
    requireContiguous("silu", input);
    return {TensorView<T>{input}};
}

/**
 * @brief Rotary position embedding. The result is the rotated query; keys are rotated in place.
 *
 * @param query (embed_dim,) or (..., seq, embed_dim), with all heads concatenated in embed_dim
 * @param key same shape, except that the last dimension may be smaller (fewer heads)
 * @param pos position of the first entry of each sequence
 * @param frequencies (head_dim / 2,), from ropeFrequencies(). Must exist until the result is evaluated.
 */
template <class Device, typename T>
[[nodiscard]] auto rope(const Tensor<Device, T> &query, Tensor<Device, T> &key, int pos, const Tensor<Device, T> &frequencies) -> RopeExpr<Device, T> {
    if (query.shape().isScalar() || query.shape().withLastDim(1) != key.shape().withLastDim(1) || rowSize(key.shape()) > rowSize(query.shape())) {
        throw std::invalid_argument("rope: query and key must have the same shape, except for a smaller last dimension of key");
    }
    requireContiguous("rope", query, key);
    return {TensorView<T>{query}, TensorView<T>{key}, pos, Tensor<Device, T>(TensorView<T>{frequencies})};
}

/** @brief Same, with Llama 2's frequencies for heads of size headDim. */
template <class Device, typename T>
[[nodiscard]] auto rope(const Tensor<Device, T> &query, Tensor<Device, T> &key, int pos, size_t headDim) -> RopeExpr<Device, T> {
    const Tensor<Device, T> frequencies = ropeFrequencies<Device, T>(headDim);
    const RopeExpr<Device, T> expr = rope(query, key, pos, frequencies);
    return {expr.q, expr.k, expr.pos, Tensor<Device, T>(frequencies)}; // a copy that the expression owns
}

/**
 * @brief Scaled dot-product attention: softmax(query @ key^T / sqrt(head_dim)) @ value, as in PyTorch.
 *
 * query, key and value may be strided views, such as transpose(0, 1) of a (seq, heads, head_dim) tensor, as long
 * as their rows (last dimension) are contiguous. With fewer key/value heads than query heads, consecutive query
 * heads share one (grouped-query attention).
 *
 * @param query (num_heads, n_queries, head_dim), or with a batch dimension in front
 * @param key (num_kv_heads, n_keys, head_dim), where num_kv_heads divides num_heads; with the same batch dimension as query
 * @param value same shape as key
 * @param attBuf contiguous scratch of at least (batch * num_heads, n_keys); its contents afterwards are unspecified
 * @param isCausal let query i see only keys 0..pastKeys + i
 * @param pastKeys number of keys that come before the first query, e.g. those already in a KV cache; only used if isCausal
 * @return expression of the same shape as query
 * @throws std::invalid_argument if the shapes or memory layouts do not fit
 */
template <class Device, typename T>
[[nodiscard]] auto scaledDotProductAttention(const Tensor<Device, T> &query, const Tensor<Device, T> &key, const Tensor<Device, T> &value,
                                             Tensor<Device, T> &attBuf, bool isCausal = false,
                                             size_t pastKeys = 0) -> ScaledDotProductAttentionExpr<Device, T> {
    const auto check = [](bool condition, const char *message) {
        if (!condition) {
            throw std::invalid_argument(std::string("scaledDotProductAttention: ") + message);
        }
    };
    const Shape &q = query.shape();
    const Shape &k = key.shape();
    const size_t rank = q.numDims();
    check((rank == 3 || rank == 4) && k.numDims() == rank, "query and key must both be (heads, seq, head_dim) or (batch, heads, seq, head_dim)");
    check(value.shape() == k, "key and value must have the same shape");
    check(rank == 3 || q[0] == k[0], "query and key must have the same batch size");
    check(q[rank - 1] == k[rank - 1], "query and key must have the same head_dim");
    check(k[rank - 3] > 0 && q[rank - 3] % k[rank - 3] == 0, "the number of query heads must be a multiple of the number of key heads");
    check(k[rank - 2] > 0, "there must be at least one key");
    const auto rowsContiguous = [rank](const Shape &shape) { return shape[rank - 1] == 1 || shape.stride(rank - 1) == 1; };
    check(rowsContiguous(q) && rowsContiguous(k) && rowsContiguous(value.shape()), "rows (the last dimension) must be contiguous");
    const size_t heads = (rank == 4 ? q[0] : 1) * q[rank - 3];
    check(attBuf.shape().numDims() == 2 && attBuf.shape()[0] >= heads && attBuf.shape()[1] >= k[rank - 2],
          "attBuf must be at least (batch * num_heads, n_keys)");
    requireContiguous("scaledDotProductAttention", attBuf);
    return {TensorView<T>{query}, TensorView<T>{key}, TensorView<T>{value}, TensorView<T>{attBuf}, isCausal, pastKeys};
}

// ── Operator overloads ────────────────────────────────────────────────────────

/**
 * @brief Throw unless two tensors can be combined element by element.
 *
 * @throws std::invalid_argument if the shapes differ (there is no broadcasting) or a tensor is not contiguous
 */
template <typename T>
void requireElementwise(const TensorView<T> &lhs, const TensorView<T> &rhs) {
    if (lhs.shape() != rhs.shape()) {
        std::ostringstream message;
        message << "elementwise op: shapes must match (no broadcasting), got " << lhs.shape() << " and " << rhs.shape();
        throw std::invalid_argument(message.str());
    }
    requireContiguous("elementwise op", lhs, rhs);
}

template <class Device, typename T>
[[nodiscard]] auto operator+(const Tensor<Device, T> &lhs, const Tensor<Device, T> &rhs) -> ElementwiseExpr<Device, T, Ops<Device, T>::add> {
    requireElementwise(lhs, rhs);
    return {TensorView<T>{lhs}, TensorView<T>{rhs}};
}

template <class Device, typename T>
[[nodiscard]] auto operator-(const Tensor<Device, T> &lhs, const Tensor<Device, T> &rhs) -> ElementwiseExpr<Device, T, Ops<Device, T>::sub> {
    requireElementwise(lhs, rhs);
    return {TensorView<T>{lhs}, TensorView<T>{rhs}};
}

template <class Device, typename T>
[[nodiscard]] auto operator*(const Tensor<Device, T> &lhs, const Tensor<Device, T> &rhs) -> ElementwiseExpr<Device, T, Ops<Device, T>::mul> {
    requireElementwise(lhs, rhs);
    return {TensorView<T>{lhs}, TensorView<T>{rhs}};
}

template <class Device, typename T>
[[nodiscard]] auto operator/(const Tensor<Device, T> &lhs, const Tensor<Device, T> &rhs) -> ElementwiseExpr<Device, T, Ops<Device, T>::div> {
    requireElementwise(lhs, rhs);
    return {TensorView<T>{lhs}, TensorView<T>{rhs}};
}

} // namespace transformers_lite
