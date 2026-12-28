#pragma once
#include <cassert>
#include <stdexcept>
#include <string>

#include "../core/ops.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "kv_cache.hpp"
#include "layer.hpp"
#include "linear.hpp"

namespace transformers_lite {

/**
 * @brief Multi-head attention layer with RoPE positional encoding.
 *
 * Holds no sequence state: the caller passes the KVCache to forward(). The layer does reuse internal
 * working buffers, so one instance must not be used from several threads at once.
 *
 * @tparam COMPUTE compute backend
 * @tparam T datatype
 */
template <template <class> class COMPUTE, class T> class Attention : public LayerBase<COMPUTE, T, Attention<COMPUTE, T>> {
    using Base = LayerBase<COMPUTE, T, Attention<COMPUTE, T>>;

 public:
    using typename Base::compute;
    using typename Base::ptr;
    using typename Base::value_type;

    /**
     * @brief Construct a layer that owns randomly initialized weights, see Linear.
     *
     * @param dim transformer model dimension
     * @param nHeads number of query heads
     * @param kvHeads number of key/value heads; fewer than nHeads gives grouped-query attention
     * @throws std::invalid_argument if the sizes do not divide evenly
     */
    Attention(size_t dim, size_t nHeads, size_t kvHeads)
        : m_n_heads(nHeads), m_kv_heads(kvHeads), m_head_size(checkedHeadSize(dim, nHeads, kvHeads)), m_wq(dim, dim), m_wk(dim, kvHeads * m_head_size),
          m_wv(dim, kvHeads * m_head_size), m_att(Shape(nHeads, 0)), m_out(Shape(dim)) {}

    /** @brief Same, with one key/value head per query head. */
    Attention(size_t dim, size_t nHeads) : Attention(dim, nHeads, nHeads) {}

    /** @brief Views of all weights by name: "wq.weight", "wk.weight" and "wv.weight". Valid while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict<value_type> {
        StateDict<value_type> weights;
        weights.addLayerWeights("wq", m_wq.stateDict());
        weights.addLayerWeights("wk", m_wk.stateDict());
        weights.addLayerWeights("wv", m_wv.stateDict());
        return weights;
    }

    /**
     * @brief Run the attention forward pass for a single position.
     *
     * Computes QKV projections, applies RoPE, performs multi-head attention
     * with cached keys/values. Working buffers are allocated on the first call, and again only for a longer cache.
     *
     * @param input input tensor (dim,)
     * @param cache keys/values of this sequence; row pos is written, rows 0..pos-1 must already be filled
     * @param pos current sequence position
     * @return reference to the layer-owned output buffer (dim,)
     */
    Tensor<COMPUTE, value_type> &forward(const Tensor<COMPUTE, value_type> &input, KVCache<COMPUTE, value_type> &cache, int pos) {
        const size_t seq_len = cache.keys.shape()[0];
        assert(cache.keys.shape() == Shape(seq_len, kvDim()));
        assert(cache.values.shape() == Shape(seq_len, kvDim()));
        assert(pos >= 0 && static_cast<size_t>(pos) < seq_len);
        if (m_att.shape()[1] < seq_len) {
            m_att.reShape(Shape(m_n_heads, seq_len));
        }

        Tensor<COMPUTE, value_type> keyCur(cache.keys.slice(pos));
        Tensor<COMPUTE, value_type> valCur(cache.values.slice(pos));

        Tensor<COMPUTE, value_type> &q = m_wq.forward(input);
        keyCur = matmul(input, m_wk.weight()); // straight into the cache
        valCur = matmul(input, m_wv.weight());

        q = rope(q, keyCur, pos, m_head_size);

        // One query against every position so far. All of these are views, so nothing is copied.
        const size_t length = static_cast<size_t>(pos) + 1;
        const Tensor<COMPUTE, value_type> query(q.view(Shape(m_n_heads, 1, m_head_size)));
        Tensor<COMPUTE, value_type> out(m_out.view(Shape(m_n_heads, 1, m_head_size)));
        out = scaledDotProductAttention(query, splitHeads(cache.keys, length), splitHeads(cache.values, length), m_att);
        return m_out;
    }

    /** @brief Transformer model dimension. */
    [[nodiscard]] auto dim() const -> size_t { return m_wq.inDim(); }

    /** @brief Key/value dimension per position, for creating a KVCache. */
    [[nodiscard]] auto kvDim() const -> size_t { return m_kv_heads * m_head_size; }

 private:
    static auto checkedHeadSize(size_t dim, size_t nHeads, size_t kvHeads) -> size_t {
        if (nHeads == 0 || kvHeads == 0 || dim % nHeads != 0 || nHeads % kvHeads != 0) {
            throw std::invalid_argument("Attention: dim (" + std::to_string(dim) + ") must be a multiple of nHeads (" + std::to_string(nHeads) +
                                        "), and nHeads a multiple of kvHeads (" + std::to_string(kvHeads) + ")");
        }
        const size_t head_size = dim / nHeads;
        if (head_size == 0 || head_size % 2 != 0) {
            throw std::invalid_argument("Attention: head size (dim / nHeads) must be positive and even for RoPE, got " + std::to_string(head_size));
        }
        return head_size;
    }

    /** @brief View the first `length` rows of a (seq_len, kv_dim) cache as (kv_heads, length, head_size). */
    [[nodiscard]] auto splitHeads(const Tensor<COMPUTE, value_type> &rows, size_t length) const -> Tensor<COMPUTE, value_type> {
        return {rows.view(Shape(rows.shape()[0], m_kv_heads, m_head_size)).transpose(0, 1).narrow(1, 0, length)};
    }

    size_t m_n_heads;
    size_t m_kv_heads;
    size_t m_head_size;
    Linear<COMPUTE, value_type> m_wq;  // dim -> n_heads * head_size
    Linear<COMPUTE, value_type> m_wk;  // dim -> kv_dim
    Linear<COMPUTE, value_type> m_wv;  // dim -> kv_dim
    Tensor<COMPUTE, value_type> m_att; // (n_heads, longest seq_len so far), scratch
    Tensor<COMPUTE, value_type> m_out; // (dim,) — pre-allocated at construction
};

} // namespace transformers_lite
