#pragma once
#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string>

#include "../core/dtype.hpp"
#include "../core/ops.hpp"
#include "../core/rope.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "kv_cache.hpp"
#include "linear.hpp"
#include "module.hpp"
#include "rms_norm.hpp"

namespace transformers_lite {

/**
 * @brief Multi-head attention layer with RoPE positional encoding.
 *
 * Holds no sequence state: the caller passes the KVCache to forward(). The layer does reuse internal
 * working buffers, so one instance must not be used from several threads at once.
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam DType float, or a struct like BFloat16Weights to store the weights in another type, see dtype.hpp
 */
template <class Device, class DType>
class MultiheadAttention : public Module<Device, DType> {
    // Short names, so that the code below reads without template arguments.
    using Tensor = transformers_lite::Tensor<Device, ComputeType<DType>>;
    using StateDict = transformers_lite::StateDict<WeightType<DType>>;
    using View = TensorView<ComputeType<DType>>;
    using KVCache = transformers_lite::KVCache<Device, ComputeType<DType>>;
    using Linear = transformers_lite::Linear<Device, DType>;
    using RMSNorm = transformers_lite::RMSNorm<Device, DType>;

 public:
    /**
     * @brief Construct a layer that owns randomly initialized weights, see Linear.
     *
     * @param embedDim transformer model dimension
     * @param numHeads number of query heads
     * @param numKvHeads number of key/value heads; fewer than numHeads gives grouped-query attention
     * @param rope settings of the position embedding
     * @param headDim size of each head; 0 means embedDim / numHeads
     * @param qkNorm normalize each head of the queries and keys with an RMSNorm, before RoPE. This keeps the attention scores
     *        from growing too large in training
     * @param normEps see RMSNorm, only used with qkNorm
     * @throws std::invalid_argument if the sizes do not divide evenly
     */
    MultiheadAttention(size_t embedDim, size_t numHeads, size_t numKvHeads, const RopeConfig &rope = {}, size_t headDim = 0, bool qkNorm = false,
                       float normEps = 1e-5F)
        : m_num_heads(numHeads), m_num_kv_heads(numKvHeads), m_head_dim(checkedHeadDim(embedDim, numHeads, numKvHeads, headDim)),
          m_wq(embedDim, numHeads * m_head_dim), m_wk(embedDim, numKvHeads * m_head_dim), m_wv(embedDim, numKvHeads * m_head_dim),
          m_wo(numHeads * m_head_dim, embedDim), m_att(Shape(numHeads, 0)), m_out(Shape(1, 1, numHeads, m_head_dim)),
          m_frequencies(ropeFrequencies<Device, ComputeType<DType>>(m_head_dim, rope)) {
        if (qkNorm) {
            m_q_norm.emplace(m_head_dim, normEps);
            m_k_norm.emplace(m_head_dim, normEps);
        }
    }

    /** @brief Same, with one key/value head per query head. */
    MultiheadAttention(size_t embedDim, size_t numHeads) : MultiheadAttention(embedDim, numHeads, numHeads) {}

    /** @brief Views of all weights by name: "wq.weight", "wk.weight", "wv.weight" and "wo.weight". With qkNorm also "q_norm.weight" and
     * "k_norm.weight", which all heads share. Valid while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict override {
        StateDict weights;
        weights.addLayerWeights("wq", m_wq.stateDict());
        weights.addLayerWeights("wk", m_wk.stateDict());
        weights.addLayerWeights("wv", m_wv.stateDict());
        weights.addLayerWeights("wo", m_wo.stateDict());
        if (m_q_norm) {
            weights.addLayerWeights("q_norm", m_q_norm->stateDict());
            weights.addLayerWeights("k_norm", m_k_norm->stateDict());
        }
        return weights;
    }

    /**
     * @brief Causal multi-head attention with RoPE and a KV cache.
     *
     * The arguments follow torch.nn.MultiheadAttention with batch_first=True, plus the cache and position. For
     * self-attention, pass the same tensor as query, key and value. Each query sees the cached positions and those
     * of this call up to its own. Working buffers are only reallocated when a call needs larger ones.
     *
     * @param query (embed_dim,) for one position, (seq, embed_dim) for consecutive ones, or (batch, seq, embed_dim)
     * @param key   same shape as query; projected and added to the cache
     * @param value same shape as query; projected and added to the cache
     * @param cache keys/values so far; positions pos..pos+seq-1 are written, 0..pos-1 must already be filled
     * @param pos position of the first query in its sequence
     * @return reference to the layer-owned output buffer, same shape as query
     * @throws std::invalid_argument if the shapes do not fit together or the positions do not fit in the cache
     */
    Tensor &forward(const Tensor &query, const Tensor &key, const Tensor &value, KVCache &cache, int pos) {
        checkInputs(query, key, value, cache, pos);
        if (query.shape().numDims() != 3) {
            return forwardAsBatch(query, key, value, cache, pos);
        }
        resizeBuffers(query.shape(), cache);

        // From here on, query, key and value are (batch, seq, embed_dim).
        const auto past = static_cast<size_t>(pos);
        const size_t length = past + query.shape()[1]; // positions in the cache, including the new ones

        // PyTorch: q = self.wq(query)
        Tensor &q = m_wq(query);

        // PyTorch: k = self.wk(key)
        Tensor &k = m_wk(key);

        // PyTorch: v = self.wv(value)
        const Tensor &v = m_wv(value);

        if (m_q_norm) {
            // PyTorch: q = self.q_norm(q.unflatten(-1, (num_heads, head_dim))).flatten(-2)
            normalizeHeads(q, m_num_heads, *m_q_norm);

            // PyTorch: k = self.k_norm(k.unflatten(-1, (num_kv_heads, head_dim))).flatten(-2)
            normalizeHeads(k, m_num_kv_heads, *m_k_norm);
        }

        // PyTorch has no function for this. In Meta's Llama code: q, k = apply_rotary_emb(q, k, freqs_cis)
        q = rope(q, k, pos, m_frequencies); // changes k as well

        // PyTorch: cache.keys[:, pos : pos + seq] = k
        copyToCache(k, cache.keys, pos);

        // PyTorch: cache.values[:, pos : pos + seq] = v
        copyToCache(v, cache.values, pos);

        // PyTorch: queries = q.unflatten(-1, (num_heads, head_dim)).transpose(1, 2)
        const Tensor queries(q.unflatten(-1, {m_num_heads, m_head_dim}).transpose(1, 2));

        // PyTorch: keys = cache.keys[:, :length].unflatten(-1, (num_kv_heads, head_dim)).transpose(1, 2)
        const Tensor keys(cache.keys.narrow(1, 0, length).unflatten(-1, {m_num_kv_heads, m_head_dim}).transpose(1, 2));

        // PyTorch: values = cache.values[:, :length].unflatten(-1, (num_kv_heads, head_dim)).transpose(1, 2)
        const Tensor values(cache.values.narrow(1, 0, length).unflatten(-1, {m_num_kv_heads, m_head_dim}).transpose(1, 2));

        // PyTorch: keys = keys.repeat_interleave(num_heads // num_kv_heads, dim=1), and the same for values
        //          mask = torch.ones(seq, length, dtype=torch.bool).tril(past)
        //          heads = F.scaled_dot_product_attention(queries, keys, values, attn_mask=mask)
        View heads = m_out.transpose(1, 2); // the result is written through this view, so m_out is already transposed back
        scaledDotProductAttention(queries, keys, values, m_att, /*isCausal=*/true, past).evalInto(heads);

        // PyTorch: out = heads.transpose(1, 2).flatten(2)
        const Tensor out(m_out.flatten(2));

        // PyTorch: result = self.wo(out)
        Tensor &result = m_wo(out);
        return result;
    }
    Tensor &operator()(const Tensor &query, const Tensor &key, const Tensor &value, KVCache &cache, int pos) { return forward(query, key, value, cache, pos); }

    /** @brief Transformer model dimension. */
    [[nodiscard]] auto embedDim() const -> size_t { return m_wq.inFeatures(); }

    /** @brief Key/value dimension per position, for creating a KVCache. */
    [[nodiscard]] auto kvDim() const -> size_t { return m_num_kv_heads * m_head_dim; }

 private:
    // A shape is (embed_dim,), (seq, embed_dim) or (batch, seq, embed_dim).
    static auto batchSize(const Shape &shape) -> size_t { return shape.numDims() == 3 ? shape[0] : 1; }
    static auto seqLen(const Shape &shape) -> size_t { return shape.numDims() == 1 ? 1 : shape[shape.numDims() - 2]; }

    /** @brief Add the missing batch and sequence dimensions, and remove them from the result. */
    Tensor &forwardAsBatch(const Tensor &query, const Tensor &key, const Tensor &value, KVCache &cache, int pos) {
        const Shape batch(1, seqLen(query.shape()), embedDim());
        Tensor &result = forward(query.view(batch), key.view(batch), value.view(batch), cache, pos);
        result.setShape(query.shape().packed());
        return result;
    }

    /** @brief Normalize each head of x (batch, seq, numHeads * head_dim), in place. */
    void normalizeHeads(Tensor &x, size_t numHeads, const RMSNorm &norm) const {
        Tensor heads(x.unflatten(-1, {numHeads, m_head_dim})); // the same memory as x
        heads = rmsNorm(heads, norm.weight(), norm.eps());
    }

    /** @brief Copy the new keys or values (batch, seq, kv_dim) into the cache, from position pos on. */
    static void copyToCache(const Tensor &x, Tensor &cached, int pos) {
        for (size_t b = 0; b < x.shape()[0]; ++b) {
            const View rows = x.slice(b);
            Device::copy(rows.data(), cached.slice(b, pos).data(), rows.size());
        }
    }

    /** @brief Make the working buffers fit this call. Only allocates if they grow. */
    void resizeBuffers(const Shape &queryShape, const KVCache &cache) {
        const size_t heads = queryShape[0] * m_num_heads;
        if (m_att.shape()[0] < heads || m_att.shape()[1] < cache.seqLen()) {
            m_att.reShape(Shape(std::max(m_att.shape()[0], heads), std::max(m_att.shape()[1], cache.seqLen())));
        }
        const Shape out_shape(queryShape[0], queryShape[1], m_num_heads, m_head_dim);
        if (m_out.shape() != out_shape) {
            m_out.reShape(out_shape);
        }
    }

    void checkInputs(const Tensor &query, const Tensor &key, const Tensor &value, const KVCache &cache, int pos) const {
        const Shape &shape = query.shape();
        const size_t rank = shape.numDims();
        if (rank < 1 || rank > 3 || shape[rank - 1] != embedDim() || key.shape() != shape || value.shape() != shape) {
            throw std::invalid_argument(
                "MultiheadAttention: query, key and value must have the same shape: (embed_dim,), (seq, embed_dim) or (batch, seq, embed_dim)");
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

    static auto checkedHeadDim(size_t embedDim, size_t numHeads, size_t numKvHeads, size_t headDim) -> size_t {
        if (numHeads == 0 || numKvHeads == 0 || numHeads % numKvHeads != 0) {
            throw std::invalid_argument("MultiheadAttention: numHeads (" + std::to_string(numHeads) + ") must be a multiple of numKvHeads (" +
                                        std::to_string(numKvHeads) + ")");
        }
        if (headDim == 0 && embedDim % numHeads != 0) {
            throw std::invalid_argument("MultiheadAttention: embedDim (" + std::to_string(embedDim) + ") must be a multiple of numHeads (" +
                                        std::to_string(numHeads) + "), unless headDim is given");
        }
        const size_t head_dim = headDim == 0 ? embedDim / numHeads : headDim;
        if (head_dim == 0 || head_dim % 2 != 0) {
            throw std::invalid_argument("MultiheadAttention: head dimension must be positive and even for RoPE, got " + std::to_string(head_dim));
        }
        return head_dim;
    }

    size_t m_num_heads;
    size_t m_num_kv_heads;
    size_t m_head_dim;
    Linear m_wq;                     // embed_dim -> num_heads * head_dim
    Linear m_wk;                     // embed_dim -> kv_dim
    Linear m_wv;                     // embed_dim -> kv_dim
    Linear m_wo;                     // num_heads * head_dim -> embed_dim
    std::optional<RMSNorm> m_q_norm; // (head_dim,), only with qkNorm
    std::optional<RMSNorm> m_k_norm;
    Tensor m_att;         // (batch * num_heads, seq_len) of the largest call so far, scratch
    Tensor m_out;         // (batch, seq, num_heads, head_dim) for the last query, the result of each head
    Tensor m_frequencies; // of the position embedding, (head_dim / 2,)
};

} // namespace transformers_lite
