#pragma once
#include <algorithm>
#include <stdexcept>
#include <string>

#include "../core/ops.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "kv_cache.hpp"
#include "linear.hpp"
#include "module.hpp"

namespace transformers_lite {

/**
 * @brief Multi-head attention layer with RoPE positional encoding.
 *
 * Holds no sequence state: the caller passes the KVCache to forward(). The layer does reuse internal
 * working buffers, so one instance must not be used from several threads at once.
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam T datatype
 */
template <class Device, class T>
class MultiheadAttention : public Module<Device, T> {
    // Short names, so that the code below reads without template arguments.
    using Tensor = transformers_lite::Tensor<Device, T>;
    using View = TensorView<T>;
    using KVCache = transformers_lite::KVCache<Device, T>;
    using Linear = transformers_lite::Linear<Device, T>;

 public:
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
    [[nodiscard]] auto stateDict() const -> StateDict<T> override {
        StateDict<T> weights;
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
    Tensor &forward(const Tensor &query, const Tensor &key, const Tensor &value, KVCache &cache, int pos) {
        checkInputs(query, key, value, cache, pos);
        resizeBuffers(query.shape(), cache);

        Tensor &q = m_wq.forward(query);
        addToCache(q, key, value, cache, pos);

        const auto past = static_cast<size_t>(pos);
        const size_t length = past + seqLen(query.shape()); // positions in the cache, including the new ones
        const Tensor queries(splitHeads(q, m_n_heads));
        const Tensor keys(splitHeads(cache.keys, m_kv_heads).narrow(2, 0, length));
        const Tensor values(splitHeads(cache.values, m_kv_heads).narrow(2, 0, length));

        View out = splitHeads(m_out, m_n_heads); // writing the heads through this view concatenates them in m_out
        scaledDotProductAttention(queries, keys, values, m_att, /*isCausal=*/true, past).evalInto(out);
        return m_wo.forward(m_out);
    }

    /** @brief Transformer model dimension. */
    [[nodiscard]] auto dim() const -> size_t { return m_wq.inDim(); }

    /** @brief Key/value dimension per position, for creating a KVCache. */
    [[nodiscard]] auto kvDim() const -> size_t { return m_kv_heads * m_head_size; }

 private:
    // A shape is (dim,), (seq, dim) or (batch, seq, dim).
    static auto batchSize(const Shape &shape) -> size_t { return shape.numDims() == 3 ? shape[0] : 1; }
    static auto seqLen(const Shape &shape) -> size_t { return shape.numDims() == 1 ? 1 : shape[shape.numDims() - 2]; }

    /** @brief See (batch, seq, heads * head_size) as (batch, heads, seq, head_size), without copying. */
    [[nodiscard]] auto splitHeads(const Tensor &x, size_t heads) const -> View {
        return x.view(Shape(batchSize(x.shape()), seqLen(x.shape()), heads, m_head_size)).transpose(1, 2);
    }

    /** @brief Project key and value into the cache from position pos on. Applies RoPE to the new keys and to q. */
    void addToCache(Tensor &q, const Tensor &key, const Tensor &value, KVCache &cache, int pos) {
        const size_t batch_size = batchSize(key.shape());
        if (batch_size == 1) {
            // The new rows are contiguous in the cache, so compute them in place.
            const Shape rows = key.shape().withLastDim(kvDim());
            Tensor k(View(cache.keys.slice(0, pos).data(), rows));
            Tensor v(View(cache.values.slice(0, pos).data(), rows));
            k = matmul(key, m_wk.weight());
            v = matmul(value, m_wv.weight());
            q = rope(q, k, pos, m_head_size);
            return;
        }

        Tensor &k = m_wk.forward(key);
        const Tensor &v = m_wv.forward(value);
        q = rope(q, k, pos, m_head_size);
        for (size_t b = 0; b < batch_size; ++b) {
            const View k_rows = k.slice(b);
            const View v_rows = v.slice(b);
            Device::copy(k_rows.data(), cache.keys.slice(b, pos).data(), k_rows.size());
            Device::copy(v_rows.data(), cache.values.slice(b, pos).data(), v_rows.size());
        }
    }

    /** @brief Make the working buffers fit this call. Only allocates if they grow. */
    void resizeBuffers(const Shape &queryShape, const KVCache &cache) {
        const size_t heads = batchSize(queryShape) * m_n_heads;
        if (m_att.shape()[0] < heads || m_att.shape()[1] < cache.seqLen()) {
            m_att.reShape(Shape(std::max(m_att.shape()[0], heads), std::max(m_att.shape()[1], cache.seqLen())));
        }
        if (m_out.shape() != queryShape) {
            m_out.reShape(queryShape);
        }
    }

    void checkInputs(const Tensor &query, const Tensor &key, const Tensor &value, const KVCache &cache, int pos) const {
        const Shape &shape = query.shape();
        const size_t rank = shape.numDims();
        if (rank < 1 || rank > 3 || shape[rank - 1] != dim() || key.shape() != shape || value.shape() != shape) {
            throw std::invalid_argument("MultiheadAttention: query, key and value must have the same shape: (dim,), (seq, dim) or (batch, seq, dim)");
        }
        const Shape cache_shape(batchSize(shape), cache.seqLen(), kvDim());
        if (cache.keys.shape() != cache_shape || cache.values.shape() != cache_shape) {
            throw std::invalid_argument("MultiheadAttention: the cache was created for another batch size or key/value dimension");
        }
        const size_t seq = seqLen(shape);
        if (pos < 0 || static_cast<size_t>(pos) + seq > cache.seqLen()) {
            throw std::invalid_argument("MultiheadAttention: positions " + std::to_string(pos) + " + " + std::to_string(seq) +
                                        " do not fit in a cache of length " + std::to_string(cache.seqLen()));
        }
    }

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
    Linear m_wq;  // dim -> n_heads * head_size
    Linear m_wk;  // dim -> kv_dim
    Linear m_wv;  // dim -> kv_dim
    Linear m_wo;  // n_heads * head_size -> dim
    Tensor m_att; // (batch * n_heads, seq_len) of the largest call so far, scratch
    Tensor m_out; // same shape as the last query, concatenated heads
};

} // namespace transformers_lite
