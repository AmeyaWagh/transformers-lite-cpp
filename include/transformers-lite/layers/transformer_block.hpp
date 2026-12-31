#pragma once
#include "../core/dtype.hpp"
#include "../core/ops.hpp" // IWYU pragma: keep (operator+)
#include "../core/rope.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "attention.hpp"
#include "feedforward.hpp"
#include "kv_cache.hpp"
#include "module.hpp"
#include "rms_norm.hpp"

namespace transformers_lite {

/**
 * @brief A single transformer block consisting of attention, feed-forward, and residual connections.
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam DType float, or a struct like BFloat16Weights to store the weights in another type, see dtype.hpp
 */
template <class Device, class DType>
class TransformerBlock : public Module<Device, DType> {
    using Tensor = transformers_lite::Tensor<Device, ComputeType<DType>>;
    using StateDict = transformers_lite::StateDict<WeightType<DType>>;
    using KVCache = transformers_lite::KVCache<Device, ComputeType<DType>>;
    using MultiheadAttention = transformers_lite::MultiheadAttention<Device, DType>;
    using FeedForward = transformers_lite::FeedForward<Device, DType>;
    using RMSNorm = transformers_lite::RMSNorm<Device, DType>;

 public:
    /**
     * @brief Construct a block that owns randomly initialized weights, see Linear. Norm weights start at 1.
     *
     * @param embedDim   transformer model dimension
     * @param numHeads   number of query heads
     * @param numKvHeads number of key/value heads
     * @param hiddenDim  FFN hidden dimension
     * @param rope       settings of the position embedding
     * @param normEps    see RMSNorm
     * @param headDim    size of each head, see MultiheadAttention
     * @param qkNorm     normalize queries and keys, see MultiheadAttention
     */
    TransformerBlock(size_t embedDim, size_t numHeads, size_t numKvHeads, size_t hiddenDim, const RopeConfig &rope = {}, float normEps = 1e-5F,
                     size_t headDim = 0, bool qkNorm = false)
        : m_attention(embedDim, numHeads, numKvHeads, rope, headDim, qkNorm, normEps), m_feedforward(embedDim, hiddenDim), m_attention_norm(embedDim, normEps),
          m_ffn_norm(embedDim, normEps) {}

    /** @brief Views of all weights by name: "attention.*" (see MultiheadAttention), "feedforward.*", "attention_norm.weight" and
     * "ffn_norm.weight". Valid while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict override {
        StateDict weights;
        weights.addLayerWeights("attention", m_attention.stateDict());
        weights.addLayerWeights("feedforward", m_feedforward.stateDict());
        weights.addLayerWeights("attention_norm", m_attention_norm.stateDict());
        weights.addLayerWeights("ffn_norm", m_ffn_norm.stateDict());
        return weights;
    }

    /**
     * @brief Forward pass through the transformer block.
     *
     * input is never modified. Working buffers are allocated on the first call and reused after.
     *
     * @param input input tensor (embed_dim,), (seq, embed_dim) or (batch, seq, embed_dim)
     * @param cache keys/values so far for this block, see MultiheadAttention::forward
     * @param pos   position of the first entry of input in its sequence
     * @return reference to the layer-owned residual output buffer, same shape as input
     */
    Tensor &forward(const Tensor &input, KVCache &cache, int pos) {
        // PyTorch: x = self.attention_norm(input)
        const Tensor &x = m_attention_norm(input);

        // PyTorch: attention = self.attention(x, x, x, cache, pos)
        const Tensor &attention = m_attention(x, x, x, cache, pos);

        // PyTorch: out = input + attention
        m_out = input + attention;

        // PyTorch: normed = self.ffn_norm(out)
        const Tensor &normed = m_ffn_norm(m_out);

        // PyTorch: feedforward = self.feedforward(normed)
        const Tensor &feedforward = m_feedforward(normed);

        // PyTorch: out = out + feedforward
        m_out = m_out + feedforward;
        return m_out;
    }
    Tensor &operator()(const Tensor &input, KVCache &cache, int pos) { return forward(input, cache, pos); }

    /** @brief Transformer model dimension. */
    [[nodiscard]] auto embedDim() const -> size_t { return m_attention.embedDim(); }

    /** @brief Key/value dimension per position, for creating a KVCache. */
    [[nodiscard]] auto kvDim() const -> size_t { return m_attention.kvDim(); }

 private:
    MultiheadAttention m_attention;
    FeedForward m_feedforward;
    RMSNorm m_attention_norm;
    RMSNorm m_ffn_norm;
    Tensor m_out; // same shape as the last input
};

} // namespace transformers_lite
