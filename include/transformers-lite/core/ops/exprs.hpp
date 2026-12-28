#pragma once
#include <cmath>

#include "../tensor.hpp"
#include "ops_dispatch.hpp"

namespace transformers_lite {

// ── MatMulExpr ────────────────────────────────────────────────────────────────

template <template <class> class COMPUTE, typename T> struct MatMulExpr {
    using value_type = T;
    TensorView<T> x; // input  (n,)
    TensorView<T> w; // weight (m, n)

    [[nodiscard]] Shape outputShape() const { return Shape{w.shape()[0]}; }

    void evalInto(TensorView<T> &out) const {
        Ops<COMPUTE, T>::matmul(out.data(), x.data(), w.data(), static_cast<int>(x.size()), static_cast<int>(out.size()));
    }
};

// ── RMSNormExpr ───────────────────────────────────────────────────────────────

template <template <class> class COMPUTE, typename T> struct RMSNormExpr {
    using value_type = T;
    TensorView<T> x;
    TensorView<T> weight;

    [[nodiscard]] Shape outputShape() const { return x.shape(); }

    void evalInto(TensorView<T> &out) const {
        const size_t size = x.size();
        T scale = Ops<COMPUTE, T>::dot(x.data(), x.data(), size);
        scale /= static_cast<T>(size);
        scale += static_cast<T>(1e-5);
        scale = static_cast<T>(1) / std::sqrt(scale);
        Ops<COMPUTE, T>::scale(out.data(), x.data(), scale, size);
        Ops<COMPUTE, T>::mul(out.data(), out.data(), weight.data(), size);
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
    TensorView<T> q;
    mutable TensorView<T> k; // rotated in-place as a side effect
    int pos;
    size_t head_size;

    [[nodiscard]] Shape outputShape() const { return q.shape(); }

    void evalInto(TensorView<T> &out) const {
        if (out.data() != q.data()) {
            COMPUTE<T>::copy(q.data(), out.data(), q.size()); // memory op stays on COMPUTE
        }
        Ops<COMPUTE, T>::rope(out.data(), k.data(), pos, head_size, out.size(), k.size());
    }
};

// ── ScaledDotProductAttentionExpr ─────────────────────────────────────────────

template <template <class> class COMPUTE, typename T> struct ScaledDotProductAttentionExpr {
    using value_type = T;
    TensorView<T> query;           // (n_heads, n_queries, head_size)
    TensorView<T> key;             // (kv_heads, n_keys, head_size)
    TensorView<T> value;           // (kv_heads, n_keys, head_size)
    mutable TensorView<T> att_buf; // (>= n_heads, >= n_keys), scratch written during eval
    bool is_causal;

    [[nodiscard]] Shape outputShape() const { return query.shape().packed(); }

    void evalInto(TensorView<T> &out) const { Ops<COMPUTE, T>::scaledDotProductAttention(out, query, key, value, att_buf, is_causal); }
};

// ── Factory functions ──────────────────────────────────────────────────────────

template <template <class> class COMPUTE, typename T>
[[nodiscard]] auto matmul(const Tensor<COMPUTE, T> &x, const Tensor<COMPUTE, T> &weights) -> MatMulExpr<COMPUTE, T> {
    requireContiguous("matmul", x, weights);
    return {TensorView<T>{x}, TensorView<T>{weights}};
}

template <template <class> class COMPUTE, typename T>
[[nodiscard]] auto rmsNorm(const Tensor<COMPUTE, T> &x, const Tensor<COMPUTE, T> &weight) -> RMSNormExpr<COMPUTE, T> {
    requireContiguous("rmsNorm", x, weight);
    return {TensorView<T>{x}, TensorView<T>{weight}};
}

template <template <class> class COMPUTE, typename T> [[nodiscard]] auto silu(const Tensor<COMPUTE, T> &x) -> SiluExpr<COMPUTE, T> {
    requireContiguous("silu", x);
    return {TensorView<T>{x}};
}

template <template <class> class COMPUTE, typename T>
[[nodiscard]] auto rope(const Tensor<COMPUTE, T> &query, Tensor<COMPUTE, T> &keys, int pos, size_t headSize) -> RopeExpr<COMPUTE, T> {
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
 * @param query (n_heads, n_queries, head_size)
 * @param key (kv_heads, n_keys, head_size), where kv_heads divides n_heads
 * @param value same shape as key
 * @param attBuf contiguous scratch of at least (n_heads, n_keys); its contents afterwards are unspecified
 * @param isCausal let query i see only keys 0..i. Leave it off when the keys are already limited to the past, as with a KV cache
 * @return expression of shape (n_heads, n_queries, head_size)
 * @throws std::invalid_argument if the shapes or memory layouts do not fit
 */
template <template <class> class COMPUTE, typename T>
[[nodiscard]] auto scaledDotProductAttention(const Tensor<COMPUTE, T> &query, const Tensor<COMPUTE, T> &key, const Tensor<COMPUTE, T> &value,
                                             Tensor<COMPUTE, T> &attBuf, bool isCausal = false) -> ScaledDotProductAttentionExpr<COMPUTE, T> {
    const auto check = [](bool condition, const char *message) {
        if (!condition) {
            throw std::invalid_argument(std::string("scaledDotProductAttention: ") + message);
        }
    };
    const Shape &q = query.shape();
    const Shape &k = key.shape();
    check(q.numDims() == 3 && k.numDims() == 3, "query and key must be (heads, seq, head_size)");
    check(value.shape() == k, "key and value must have the same shape");
    check(q[2] == k[2], "query and key must have the same head size");
    check(k[0] > 0 && q[0] % k[0] == 0, "the number of query heads must be a multiple of the number of key heads");
    check(k[1] > 0, "there must be at least one key");
    const auto rowsContiguous = [](const Shape &shape) { return shape[2] == 1 || shape.stride(2) == 1; };
    check(rowsContiguous(q) && rowsContiguous(k) && rowsContiguous(value.shape()), "rows (the last dimension) must be contiguous");
    check(attBuf.shape().numDims() == 2 && attBuf.shape()[0] >= q[0] && attBuf.shape()[1] >= k[1], "attBuf must be at least (n_heads, n_keys)");
    requireContiguous("scaledDotProductAttention", attBuf);
    return {TensorView<T>{query}, TensorView<T>{key}, TensorView<T>{value}, TensorView<T>{attBuf}, isCausal};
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
