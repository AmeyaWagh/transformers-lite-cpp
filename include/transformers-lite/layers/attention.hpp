#pragma once
#include <algorithm>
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
template <template <class> class COMPUTE, class T> class MultiheadAttention : public LayerBase<COMPUTE, T, MultiheadAttention<COMPUTE, T>> {
    using Base = LayerBase<COMPUTE, T, MultiheadAttention<COMPUTE, T>>;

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
    MultiheadAttention(size_t dim, size_t nHeads, size_t kvHeads)
        : m_n_heads(nHeads), m_kv_heads(kvHeads), m_head_size(checkedHeadSize(dim, nHeads, kvHeads)), m_wq(dim, dim), m_wk(dim, kvHeads * m_head_size),
          m_wv(dim, kvHeads * m_head_size), m_wo(dim, dim), m_att(Shape(nHeads, 0)), m_out(Shape(dim)) {}

    /** @brief Same, with one key/value head per query head. */
    MultiheadAttention(size_t dim, size_t nHeads) : MultiheadAttention(dim, nHeads, nHeads) {}

    /** @brief Views of all weights by name: "wq.weight", "wk.weight", "wv.weight" and "wo.weight". Valid while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict<value_type> {
        StateDict<value_type> weights;
        weights.addLayerWeights("wq", m_wq.stateDict());
        weights.addLayerWeights("wk", m_wk.stateDict());
        weights.addLayerWeights("wv", m_wv.stateDict());
        weights.addLayerWeights("wo", m_wo.stateDict());
        return weights;
    }

    /**
     * @brief Causal multi-head attention with RoPE and a KV cache.
     *
     * The arguments follow torch.nn.MultiheadAttention with batch_first=True, plus the cache and position. For
     * self-attention, pass the same tensor as query, key and value. Each query sees the cached positions and those
     * of this call up to its own. Working buffers are only reallocated when a call needs larger ones.
     *
     * @param query (dim,) for one position, (seq, dim) for consecutive ones, or (batch, seq, dim)
     * @param key   same shape as query; projected and added to the cache
     * @param value same shape as query; projected and added to the cache
     * @param cache keys/values so far; positions pos..pos+seq-1 are written, 0..pos-1 must already be filled
     * @param pos position of the first query in its sequence
     * @return reference to the layer-owned output buffer, same shape as query
     * @throws std::invalid_argument if the shapes do not fit together or the positions do not fit in the cache
     */
    Tensor<COMPUTE, value_type> &forward(const Tensor<COMPUTE, value_type> &query, const Tensor<COMPUTE, value_type> &key,
                                         const Tensor<COMPUTE, value_type> &value, KVCache<COMPUTE, value_type> &cache, int pos) {
        const Shape &shape = query.shape();
        const size_t rank = shape.numDims();
        if (rank < 1 || rank > 3 || shape[rank - 1] != dim() || key.shape() != shape || value.shape() != shape) {
            throw std::invalid_argument("MultiheadAttention: query, key and value must have the same shape: (dim,), (seq, dim) or (batch, seq, dim)");
        }
        const size_t batch_size = rank == 3 ? shape[0] : 1;
        const size_t seq = rank >= 2 ? shape[rank - 2] : 1;
        const Shape cache_shape(batch_size, cache.seqLen(), kvDim());
        if (cache.keys.shape() != cache_shape || cache.values.shape() != cache_shape) {
            throw std::invalid_argument("MultiheadAttention: the cache was created for another batch size or key/value dimension");
        }
        if (pos < 0 || static_cast<size_t>(pos) + seq > cache.seqLen()) {
            throw std::invalid_argument("MultiheadAttention: positions " + std::to_string(pos) + " + " + std::to_string(seq) +
                                        " do not fit in a cache of length " + std::to_string(cache.seqLen()));
        }
        const auto past = static_cast<size_t>(pos);
        const size_t length = past + seq;
        if (m_att.shape()[0] < batch_size * m_n_heads || m_att.shape()[1] < cache.seqLen()) {
            m_att.reShape(Shape(std::max(m_att.shape()[0], batch_size * m_n_heads), std::max(m_att.shape()[1], cache.seqLen())));
        }
        if (m_out.shape() != shape) {
            m_out.reShape(shape);
        }

        Tensor<COMPUTE, value_type> &q = m_wq.forward(query);
        if (batch_size == 1) {
            // The new rows are contiguous in the cache, so compute them in place.
            const Shape rows = shape.withLastDim(kvDim());
            Tensor<COMPUTE, value_type> k(TensorView<value_type>(cache.keys.slice(0, past).data(), rows));
            Tensor<COMPUTE, value_type> v(TensorView<value_type>(cache.values.slice(0, past).data(), rows));
            k = matmul(key, m_wk.weight());
            v = matmul(value, m_wv.weight());
            q = rope(q, k, pos, m_head_size);
        } else {
            Tensor<COMPUTE, value_type> &k = m_wk.forward(key);
            const Tensor<COMPUTE, value_type> &v = m_wv.forward(value);
            q = rope(q, k, pos, m_head_size);
            const size_t count = seq * kvDim();
            for (size_t b = 0; b < batch_size; ++b) {
                COMPUTE<value_type>::copy(k.data() + (b * count), cache.keys.slice(b, past).data(), count);
                COMPUTE<value_type>::copy(v.data() + (b * count), cache.values.slice(b, past).data(), count);
            }
        }

        // (batch, seq, heads * head_size) seen as (batch, heads, seq, head_size), without copying.
        const auto splitHeads = [&](const Tensor<COMPUTE, value_type> &tensor, size_t rows, size_t heads) {
            return tensor.view(Shape(batch_size, rows, heads, m_head_size)).transpose(1, 2);
        };
        const Tensor<COMPUTE, value_type> query_heads(splitHeads(q, seq, m_n_heads));
        const Tensor<COMPUTE, value_type> key_heads(splitHeads(cache.keys, cache.seqLen(), m_kv_heads).narrow(2, 0, length));
        const Tensor<COMPUTE, value_type> value_heads(splitHeads(cache.values, cache.seqLen(), m_kv_heads).narrow(2, 0, length));
        TensorView<value_type> out_heads = splitHeads(m_out, seq, m_n_heads);
        scaledDotProductAttention(query_heads, key_heads, value_heads, m_att, true, past).evalInto(out_heads);
        return m_wo.forward(m_out);
    }

    /** @brief Transformer model dimension. */
    [[nodiscard]] auto dim() const -> size_t { return m_wq.inDim(); }

    /** @brief Key/value dimension per position, for creating a KVCache. */
    [[nodiscard]] auto kvDim() const -> size_t { return m_kv_heads * m_head_size; }

 private:
    static auto checkedHeadSize(size_t dim, size_t nHeads, size_t kvHeads) -> size_t {
        if (nHeads == 0 || kvHeads == 0 || dim % nHeads != 0 || nHeads % kvHeads != 0) {
            throw std::invalid_argument("MultiheadAttention: dim (" + std::to_string(dim) + ") must be a multiple of nHeads (" + std::to_string(nHeads) +
                                        "), and nHeads a multiple of kvHeads (" + std::to_string(kvHeads) + ")");
        }
        const size_t head_size = dim / nHeads;
        if (head_size == 0 || head_size % 2 != 0) {
            throw std::invalid_argument("MultiheadAttention: head size (dim / nHeads) must be positive and even for RoPE, got " + std::to_string(head_size));
        }
        return head_size;
    }

    size_t m_n_heads;
    size_t m_kv_heads;
    size_t m_head_size;
    Linear<COMPUTE, value_type> m_wq;  // dim -> n_heads * head_size
    Linear<COMPUTE, value_type> m_wk;  // dim -> kv_dim
    Linear<COMPUTE, value_type> m_wv;  // dim -> kv_dim
    Linear<COMPUTE, value_type> m_wo;  // n_heads * head_size -> dim
    Tensor<COMPUTE, value_type> m_att; // (batch * n_heads, seq_len) of the largest call so far, scratch
    Tensor<COMPUTE, value_type> m_out; // same shape as the last query, concatenated heads
};

} // namespace transformers_lite
