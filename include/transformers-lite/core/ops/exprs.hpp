#pragma once
#include <cmath>

#include "../tensor.hpp"
#include "ops_dispatch.hpp"

namespace transformers_lite {

// ── MatMulExpr ────────────────────────────────────────────────────────────────

/** @brief Size of the last dimension; the dimensions before it are treated as a list of rows. */
inline auto rowSize(const Shape &shape) -> size_t {
    return shape.isScalar() ? 1 : shape[shape.numDims() - 1];
}

template <template <class> class COMPUTE, typename T> struct MatMulExpr {
    using value_type = T;
    TensorView<T> x; // input  (..., n)
    TensorView<T> w; // weight (m, n)

    [[nodiscard]] Shape outputShape() const { return x.shape().withLastDim(w.shape()[0]); }

    void evalInto(TensorView<T> &out) const {
        const size_t in_dim = w.shape()[1];
        Ops<COMPUTE, T>::matmul(out.data(), x.data(), w.data(), in_dim, w.shape()[0], x.size() / in_dim);
    }
};

// ── RMSNormExpr ───────────────────────────────────────────────────────────────

template <template <class> class COMPUTE, typename T> struct RMSNormExpr {
    using value_type = T;
    TensorView<T> x;      // (..., n)
    TensorView<T> weight; // (n,)

    [[nodiscard]] Shape outputShape() const { return x.shape(); }

    void evalInto(TensorView<T> &out) const {
        const size_t len = weight.size();
        for (size_t offset = 0; offset < x.size(); offset += len) {
            Ops<COMPUTE, T>::rmsNorm(out.data() + offset, x.data() + offset, weight.data(), len);
        }
    }
};

// ── Primitive element-wise expression types ───────────────────────────────────

template <template <class> class COMPUTE, typename T> struct ElemwiseAddExpr {
    using value_type = T;
    TensorView<T> a;
    TensorView<T> b;

    [[nodiscard]] Shape outputShape() const { return a.shape(); }

    void evalInto(TensorView<T> &out) const { Ops<COMPUTE, T>::add(out.data(), a.data(), b.data(), a.size()); }
};

template <template <class> class COMPUTE, typename T> struct ElemwiseSubExpr {
    using value_type = T;
    TensorView<T> a;
    TensorView<T> b;

    [[nodiscard]] Shape outputShape() const { return a.shape(); }

    void evalInto(TensorView<T> &out) const { Ops<COMPUTE, T>::sub(out.data(), a.data(), b.data(), a.size()); }
};

template <template <class> class COMPUTE, typename T> struct ElemwiseMulExpr {
    using value_type = T;
    TensorView<T> a;
    TensorView<T> b;

    [[nodiscard]] Shape outputShape() const { return a.shape(); }

    void evalInto(TensorView<T> &out) const { Ops<COMPUTE, T>::mul(out.data(), a.data(), b.data(), a.size()); }
};

template <template <class> class COMPUTE, typename T> struct ElemwiseDivExpr {
    using value_type = T;
    TensorView<T> a;
    TensorView<T> b;

    [[nodiscard]] Shape outputShape() const { return a.shape(); }

    void evalInto(TensorView<T> &out) const { Ops<COMPUTE, T>::div(out.data(), a.data(), b.data(), a.size()); }
};

// ── SiluExpr ──────────────────────────────────────────────────────────────────

template <template <class> class COMPUTE, typename T> struct SiluExpr {
    using value_type = T;
    TensorView<T> x;

    [[nodiscard]] Shape outputShape() const { return x.shape(); }

    void evalInto(TensorView<T> &out) const { Ops<COMPUTE, T>::silu(out.data(), x.data(), x.size()); }
};

// ── RopeExpr ──────────────────────────────────────────────────────────────────

template <template <class> class COMPUTE, typename T> struct RopeExpr {
    using value_type = T;
    TensorView<T> q;         // (..., seq, dim) or (dim,)
    mutable TensorView<T> k; // (..., seq, kv_dim) or (kv_dim,), rotated in-place as a side effect
    int pos;                 // position of the first entry of each sequence
    size_t head_size;

    [[nodiscard]] Shape outputShape() const { return q.shape(); }

    void evalInto(TensorView<T> &out) const {
        if (out.data() != q.data()) {
            COMPUTE<T>::copy(q.data(), out.data(), q.size()); // memory op stays on COMPUTE
        }
        const size_t dim = rowSize(q.shape());
        const size_t kv_dim = rowSize(k.shape());
        const size_t num_rows = q.size() / dim;
        const size_t seq = q.shape().numDims() < 2 ? 1 : q.shape()[q.shape().numDims() - 2];
        if (num_rows == 1) {
            Ops<COMPUTE, T>::rope(out.data(), k.data(), pos, head_size, dim, kv_dim);
            return;
        }
        size_t row;
#pragma omp parallel for private(row)
        for (row = 0; row < num_rows; ++row) {
            Ops<COMPUTE, T>::rope(out.data() + (row * dim), k.data() + (row * kv_dim), pos + static_cast<int>(row % seq), head_size, dim, kv_dim);
        }
    }
};

// ── ScaledDotProductAttentionExpr ─────────────────────────────────────────────

template <template <class> class COMPUTE, typename T> struct ScaledDotProductAttentionExpr {
    using value_type = T;
    TensorView<T> query;           // ([batch,] n_heads, n_queries, head_size)
    TensorView<T> key;             // ([batch,] kv_heads, n_keys, head_size)
    TensorView<T> value;           // ([batch,] kv_heads, n_keys, head_size)
    mutable TensorView<T> att_buf; // (>= batch * n_heads, >= n_keys), scratch written during eval
    bool is_causal;
    size_t past_keys;

    [[nodiscard]] Shape outputShape() const { return query.shape().packed(); }

    /** @brief Follows the strides of out, so this can also write into a view whose rows are contiguous. */
    void evalInto(TensorView<T> &out) const { Ops<COMPUTE, T>::scaledDotProductAttention(out, query, key, value, att_buf, is_causal, past_keys); }
};

// ── Factory functions ──────────────────────────────────────────────────────────

/** @brief weights (m, n) times each row of x (..., n), giving (..., m). Like torch.nn.functional.linear(x, weights). */
template <template <class> class COMPUTE, typename T>
[[nodiscard]] auto matmul(const Tensor<COMPUTE, T> &x, const Tensor<COMPUTE, T> &weights) -> MatMulExpr<COMPUTE, T> {
    if (weights.shape().numDims() != 2 || x.shape().isScalar() || rowSize(x.shape()) != weights.shape()[1]) {
        throw std::invalid_argument("matmul: x must be (..., n) and weights (m, n)");
    }
    requireContiguous("matmul", x, weights);
    return {TensorView<T>{x}, TensorView<T>{weights}};
}

/** @brief RMS normalization of each row of x (..., n), scaled by weight (n,). */
template <template <class> class COMPUTE, typename T>
[[nodiscard]] auto rmsNorm(const Tensor<COMPUTE, T> &x, const Tensor<COMPUTE, T> &weight) -> RMSNormExpr<COMPUTE, T> {
    if (weight.shape().numDims() != 1 || x.shape().isScalar() || rowSize(x.shape()) != weight.size()) {
        throw std::invalid_argument("rmsNorm: x must be (..., n) and weight (n,)");
    }
    requireContiguous("rmsNorm", x, weight);
    return {TensorView<T>{x}, TensorView<T>{weight}};
}

template <template <class> class COMPUTE, typename T> [[nodiscard]] auto silu(const Tensor<COMPUTE, T> &x) -> SiluExpr<COMPUTE, T> {
    requireContiguous("silu", x);
    return {TensorView<T>{x}};
}

/**
 * @brief Rotary position embedding. The result is the rotated query; keys are rotated in place.
 *
 * @param query (dim,) or (..., seq, dim), with all heads concatenated in dim
 * @param keys same shape, except that the last dimension may be smaller (fewer heads)
 * @param pos position of the first entry of each sequence
 * @param headSize size of one head
 */
template <template <class> class COMPUTE, typename T>
[[nodiscard]] auto rope(const Tensor<COMPUTE, T> &query, Tensor<COMPUTE, T> &keys, int pos, size_t headSize) -> RopeExpr<COMPUTE, T> {
    if (query.shape().isScalar() || query.shape().withLastDim(1) != keys.shape().withLastDim(1) || rowSize(keys.shape()) > rowSize(query.shape())) {
        throw std::invalid_argument("rope: query and keys must have the same shape, except for a smaller last dimension of keys");
    }
    requireContiguous("rope", query, keys);
    return {TensorView<T>{query}, TensorView<T>{keys}, pos, headSize};
}

/**
 * @brief Scaled dot-product attention: softmax(query @ key^T / sqrt(head_size)) @ value, as in PyTorch.
 *
 * query, key and value may be strided views, such as transpose(0, 1) of a (seq, heads, head_size) tensor, as long
 * as their rows (last dimension) are contiguous. With fewer key/value heads than query heads, consecutive query
 * heads share one (grouped-query attention).
 *
 * @param query (n_heads, n_queries, head_size), or with a batch dimension in front
 * @param key (kv_heads, n_keys, head_size), where kv_heads divides n_heads; with the same batch dimension as query
 * @param value same shape as key
 * @param attBuf contiguous scratch of at least (batch * n_heads, n_keys); its contents afterwards are unspecified
 * @param isCausal let query i see only keys 0..pastKeys + i
 * @param pastKeys number of keys that come before the first query, e.g. those already in a KV cache; only used if isCausal
 * @return expression of the same shape as query
 * @throws std::invalid_argument if the shapes or memory layouts do not fit
 */
template <template <class> class COMPUTE, typename T>
[[nodiscard]] auto scaledDotProductAttention(const Tensor<COMPUTE, T> &query, const Tensor<COMPUTE, T> &key, const Tensor<COMPUTE, T> &value,
                                             Tensor<COMPUTE, T> &attBuf, bool isCausal = false,
                                             size_t pastKeys = 0) -> ScaledDotProductAttentionExpr<COMPUTE, T> {
    const auto check = [](bool condition, const char *message) {
        if (!condition) {
            throw std::invalid_argument(std::string("scaledDotProductAttention: ") + message);
        }
    };
    const Shape &q = query.shape();
    const Shape &k = key.shape();
    const size_t rank = q.numDims();
    check((rank == 3 || rank == 4) && k.numDims() == rank, "query and key must both be (heads, seq, head_size) or (batch, heads, seq, head_size)");
    check(value.shape() == k, "key and value must have the same shape");
    check(rank == 3 || q[0] == k[0], "query and key must have the same batch size");
    check(q[rank - 1] == k[rank - 1], "query and key must have the same head size");
    check(k[rank - 3] > 0 && q[rank - 3] % k[rank - 3] == 0, "the number of query heads must be a multiple of the number of key heads");
    check(k[rank - 2] > 0, "there must be at least one key");
    const auto rowsContiguous = [rank](const Shape &shape) { return shape[rank - 1] == 1 || shape.stride(rank - 1) == 1; };
    check(rowsContiguous(q) && rowsContiguous(k) && rowsContiguous(value.shape()), "rows (the last dimension) must be contiguous");
    const size_t heads = (rank == 4 ? q[0] : 1) * q[rank - 3];
    check(attBuf.shape().numDims() == 2 && attBuf.shape()[0] >= heads && attBuf.shape()[1] >= k[rank - 2], "attBuf must be at least (batch * n_heads, n_keys)");
    requireContiguous("scaledDotProductAttention", attBuf);
    return {TensorView<T>{query}, TensorView<T>{key}, TensorView<T>{value}, TensorView<T>{attBuf}, isCausal, pastKeys};
}

// ── Operator overloads ────────────────────────────────────────────────────────

template <template <class> class COMPUTE, typename T>
[[nodiscard]] auto operator+(const Tensor<COMPUTE, T> &lhs, const Tensor<COMPUTE, T> &rhs) -> ElemwiseAddExpr<COMPUTE, T> {
    requireContiguous("elementwise op", lhs, rhs);
    return {TensorView<T>{lhs}, TensorView<T>{rhs}};
}

template <template <class> class COMPUTE, typename T>
[[nodiscard]] auto operator-(const Tensor<COMPUTE, T> &lhs, const Tensor<COMPUTE, T> &rhs) -> ElemwiseSubExpr<COMPUTE, T> {
    requireContiguous("elementwise op", lhs, rhs);
    return {TensorView<T>{lhs}, TensorView<T>{rhs}};
}

template <template <class> class COMPUTE, typename T>
[[nodiscard]] auto operator*(const Tensor<COMPUTE, T> &lhs, const Tensor<COMPUTE, T> &rhs) -> ElemwiseMulExpr<COMPUTE, T> {
    requireContiguous("elementwise op", lhs, rhs);
    return {TensorView<T>{lhs}, TensorView<T>{rhs}};
}

template <template <class> class COMPUTE, typename T>
[[nodiscard]] auto operator/(const Tensor<COMPUTE, T> &lhs, const Tensor<COMPUTE, T> &rhs) -> ElemwiseDivExpr<COMPUTE, T> {
    requireContiguous("elementwise op", lhs, rhs);
    return {TensorView<T>{lhs}, TensorView<T>{rhs}};
}

} // namespace transformers_lite
