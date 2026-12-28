#pragma once
#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

#include "../core/init.hpp"
#include "../core/ops.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "attention.hpp"
#include "feedforward.hpp"
#include "kv_cache.hpp"
#include "linear.hpp"

namespace transformers_lite {

/**
 * @brief Transformer configuration
 *
 */
struct TransformerConfig {
    int dim;        // transformer dimension
    int hidden_dim; // for ffn layers
    int n_layers;   // number of layers
    int n_heads;    // number of query heads
    int n_kv_heads; // number of key/value heads (can be < query heads because
                    // of multiquery)
    int vocab_size; // vocabulary size, usually 256 (byte-level)
    int seq_len;    // max sequence length
};

/**
 * @brief Holds all weight tensors for a Transformer model.
 *
 * @tparam COMPUTE compute backend
 * @tparam T datatype
 */
template <template <class> class COMPUTE, class T> struct TransformerWeights {
    Tensor<COMPUTE, T> token_embedding_table; // (vocab_size, dim)
    Tensor<COMPUTE, T> rms_att_weight;        // (layer, dim)
    Tensor<COMPUTE, T> rms_ffn_weight;        // (layer, dim)
    Tensor<COMPUTE, T> wq;                    // (layer, dim, n_heads * head_size)
    Tensor<COMPUTE, T> wk;                    // (layer, dim, n_kv_heads * head_size)
    Tensor<COMPUTE, T> wv;                    // (layer, dim, n_kv_heads * head_size)
    Tensor<COMPUTE, T> wo;                    // (layer, n_heads * head_size, dim)
    Tensor<COMPUTE, T> w1;                    // (layer, hidden_dim, dim)
    Tensor<COMPUTE, T> w2;                    // (layer, dim, hidden_dim)
    Tensor<COMPUTE, T> w3;                    // (layer, hidden_dim, dim)
    Tensor<COMPUTE, T> rms_final_weight;      // (dim,)
    Tensor<COMPUTE, T> wcls;                  // (vocab_size, dim)

    /**
     * @brief Return all weight tensors as a flat state dict with PyTorch-style keys.
     *
     * Per-layer weights are pre-sliced. All views point into this object,
     * which must outlive the returned map.
     *
     * @param nLayers number of transformer layers
     */
    auto stateDict(size_t nLayers) const -> StateDict<T> {
        StateDict<T> sd;
        sd["token_embedding_table.weight"] = token_embedding_table;
        sd["rms_final.weight"] = rms_final_weight;
        sd["output.weight"] = wcls;
        for (size_t i = 0; i < nLayers; ++i) {
            const std::string pfx = "layers." + std::to_string(i) + ".";
            sd[pfx + "attention.wq.weight"] = wq.slice(i);
            sd[pfx + "attention.wk.weight"] = wk.slice(i);
            sd[pfx + "attention.wv.weight"] = wv.slice(i);
            sd[pfx + "attention.wo.weight"] = wo.slice(i);
            sd[pfx + "attention_norm.weight"] = rms_att_weight.slice(i);
            sd[pfx + "ffn_norm.weight"] = rms_ffn_weight.slice(i);
            sd[pfx + "feedforward.w1.weight"] = w1.slice(i);
            sd[pfx + "feedforward.w2.weight"] = w2.slice(i);
            sd[pfx + "feedforward.w3.weight"] = w3.slice(i);
        }
        return sd;
    }
};

/**
 * @brief A single transformer block consisting of attention, feed-forward, and residual connections.
 *
 * @tparam COMPUTE compute backend
 * @tparam T datatype
 */
template <template <class> class COMPUTE, class T> class TransformerBlock : public LayerBase<COMPUTE, T, TransformerBlock<COMPUTE, T>> {
    using Base = LayerBase<COMPUTE, T, TransformerBlock<COMPUTE, T>>;

 public:
    using typename Base::compute;
    using typename Base::ptr;
    using typename Base::value_type;

    /**
     * @brief Construct a block that owns randomly initialized weights, see Linear. Norm weights start at 1.
     *
     * @param dim       transformer model dimension
     * @param nHeads    number of query heads
     * @param kvHeads   number of key/value heads
     * @param hiddenDim FFN hidden dimension
     */
    TransformerBlock(size_t dim, size_t nHeads, size_t kvHeads, size_t hiddenDim)
        : m_attention(dim, nHeads, kvHeads), m_feedforward(dim, hiddenDim), m_w_rms_att(fullTensor<COMPUTE, value_type>(Shape(dim), 1)),
          m_w_rms_ffn(fullTensor<COMPUTE, value_type>(Shape(dim), 1)) {}

    /** @brief Views of all weights by name: "attention.*" (see MultiheadAttention), "feedforward.*", "attention_norm.weight" and
     * "ffn_norm.weight". Valid while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict<value_type> {
        StateDict<value_type> weights;
        weights.addLayerWeights("attention", m_attention.stateDict());
        weights.addLayerWeights("feedforward", m_feedforward.stateDict());
        weights["attention_norm.weight"] = m_w_rms_att;
        weights["ffn_norm.weight"] = m_w_rms_ffn;
        return weights;
    }

    /**
     * @brief Forward pass through the transformer block.
     *
     * x is never modified. Working buffers are allocated on the first call and reused after.
     *
     * @param x     input tensor (dim,), (seq, dim) or (batch, seq, dim)
     * @param cache keys/values so far for this block, see MultiheadAttention::forward
     * @param pos   position of the first entry of x in its sequence
     * @return reference to the layer-owned residual output buffer, same shape as x
     */
    Tensor<COMPUTE, value_type> &forward(const Tensor<COMPUTE, value_type> &x, KVCache<COMPUTE, value_type> &cache, int pos) {
        // attention branch
        m_xh = rmsNorm(x, m_w_rms_att);
        m_x = x + m_attention.forward(m_xh, m_xh, m_xh, cache, pos);

        // FFN branch
        m_xh = rmsNorm(m_x, m_w_rms_ffn);
        auto &ffn = m_feedforward.forward(m_xh);
        m_x = m_x + ffn;

        return m_x;
    }

    /** @brief Transformer model dimension. */
    [[nodiscard]] auto dim() const -> size_t { return m_attention.dim(); }

    /** @brief Key/value dimension per position, for creating a KVCache. */
    [[nodiscard]] auto kvDim() const -> size_t { return m_attention.kvDim(); }

 private:
    MultiheadAttention<COMPUTE, value_type> m_attention;
    FeedForward<COMPUTE, value_type> m_feedforward;
    Tensor<COMPUTE, value_type> m_w_rms_att; // (dim,)
    Tensor<COMPUTE, value_type> m_w_rms_ffn; // (dim,)
    Tensor<COMPUTE, value_type> m_xh;        // same shape as the input — allocated on first forward call
    Tensor<COMPUTE, value_type> m_x;         // same shape as the input — allocated on first forward call
};

/**
 * @brief Complete Transformer model composed of stacked TransformerBlocks and a final linear layer.
 *
 * @tparam COMPUTE compute backend
 * @tparam T datatype
 */
template <template <class> class COMPUTE, class T> class Transformer : public LayerBase<COMPUTE, T, Transformer<COMPUTE, T>> {
    using Base = LayerBase<COMPUTE, T, Transformer<COMPUTE, T>>;

 public:
    using typename Base::compute;
    using typename Base::ptr;
    using typename Base::value_type;
    using cache_type = std::vector<KVCache<COMPUTE, value_type>>; ///< one KVCache per layer

    /**
     * @brief Construct a model that owns randomly initialized weights.
     *
     * Embeddings are drawn from a standard normal distribution, as in torch.nn.Embedding; the rest as in TransformerBlock and Linear.
     *
     * @param config transformer hyperparameters
     */
    explicit Transformer(const TransformerConfig &config)
        : m_config(config), m_token_embedding(normalTensor<COMPUTE, value_type>(Shape(toSize(config.vocab_size), toSize(config.dim)))),
          m_rms_final(fullTensor<COMPUTE, value_type>(Shape(toSize(config.dim)), 1)), m_linear(toSize(config.dim), toSize(config.vocab_size)) {
        m_layers.reserve(toSize(config.n_layers));
        for (int l = 0; l < config.n_layers; ++l) {
            m_layers.emplace_back(toSize(config.dim), toSize(config.n_heads), toSize(config.n_kv_heads), toSize(config.hidden_dim));
        }
    }

    /**
     * @brief Construct a model and copy its weights from a state dict, see loadStateDict().
     *
     * @param config transformer hyperparameters
     * @param stateDict flat map of weight name → tensor view
     */
    Transformer(const TransformerConfig &config, const StateDict<value_type> &stateDict) : Transformer(config) { this->loadStateDict(stateDict); }

    /**
     * @brief Convenience constructor: builds the state dict from a TransformerWeights object.
     *
     * @param config transformer hyperparameters
     * @param weights pre-loaded model weights, which are copied
     */
    Transformer(const TransformerConfig &config, const TransformerWeights<COMPUTE, value_type> &weights)
        : Transformer(config, weights.stateDict(toSize(config.n_layers))) {}

    /** @brief Views of all weights by name: "token_embedding_table.weight", "layers.N.*" (see TransformerBlock), "rms_final.weight" and "output.weight". Valid
     * while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict<value_type> {
        StateDict<value_type> weights;
        weights["token_embedding_table.weight"] = m_token_embedding;
        weights["rms_final.weight"] = m_rms_final;
        weights.addLayerWeights("output", m_linear.stateDict());
        for (size_t l = 0; l < m_layers.size(); ++l) {
            weights.addLayerWeights("layers." + std::to_string(l), m_layers[l].stateDict());
        }
        return weights;
    }

    /**
     * @brief Allocate an empty cache for one sequence or a batch of them, to pass to forward().
     *
     * @param batchSize number of sequences
     */
    [[nodiscard]] auto makeCache(size_t batchSize = 1) const -> cache_type {
        cache_type caches;
        caches.reserve(m_layers.size());
        for (size_t l = 0; l < m_layers.size(); ++l) {
            caches.emplace_back(toSize(m_config.seq_len), kvDim(m_config), batchSize);
        }
        return caches;
    }

    /**
     * @brief Run the model on the next tokens, using a cache owned by this model.
     *
     * The cache is allocated on the first call. A different batch size replaces it, so it must start at position 0.
     *
     * @param tokens see the overload with caches
     * @param pos    position of the first token in its sequence
     * @return reference to the logits, see the overload with caches
     * @throws std::invalid_argument if the batch size changes at pos > 0
     */
    Tensor<COMPUTE, value_type> &forward(const TensorView<int> &tokens, int pos) {
        const size_t batch_size = tokens.shape().numDims() == 2 ? tokens.shape()[0] : 1;
        if (m_caches.empty() || m_caches.front().batchSize() != batch_size) {
            if (pos != 0) {
                throw std::invalid_argument("Transformer: a new sequence or batch size must start at position 0");
            }
            m_caches = makeCache(batch_size);
        }
        return forward(tokens, pos, m_caches);
    }

    /**
     * @brief Run the model on the next tokens of the sequences held in caches.
     *
     * Passing a whole prompt at once gives the same logits as one token at a time, but faster. Sequences in a batch
     * advance together. Other sequences can be interleaved by giving each its own caches. Working buffers are still
     * shared, so one model must not be used from several threads at once.
     *
     * Buffers are only reallocated when a call needs larger ones. Returns a reference to the output layer's
     * buffer; valid until the next forward() call, whichever caches it uses.
     *
     * @param tokens token indices: a scalar for one token, (seq,) or (batch, seq)
     * @param pos    position of the first token in its sequence
     * @param caches caches of these sequences, from makeCache()
     * @return reference to the logits: the shape of tokens followed by vocab_size
     * @throws std::invalid_argument if the shapes or positions do not fit
     */
    Tensor<COMPUTE, value_type> &forward(const TensorView<int> &tokens, int pos, cache_type &caches) {
        if (tokens.shape().numDims() > 2 || tokens.size() == 0) {
            throw std::invalid_argument("Transformer: tokens must be a scalar, (seq,) or (batch, seq), and not empty");
        }
        if (caches.size() != m_layers.size()) {
            throw std::invalid_argument("Transformer: the caches are for a model with another number of layers");
        }

        const size_t dim = m_token_embedding.shape()[1];
        const size_t rank = tokens.shape().numDims();
        const Shape input_shape = rank == 0 ? Shape(dim) : rank == 1 ? Shape(tokens.size(), dim) : Shape(tokens.shape()[0], tokens.shape()[1], dim);
        if (m_x_in.shape() != input_shape) {
            m_x_in.reShape(input_shape);
        }
        for (size_t i = 0; i < tokens.size(); ++i) {
            assert(tokens[i] >= 0);
            compute::copy(m_token_embedding.slice(static_cast<size_t>(tokens[i])).data(), m_x_in.data() + (i * dim), dim);
        }

        // Each block reads its input and returns a ref to its own output buffer.
        Tensor<COMPUTE, value_type> *x = &m_x_in;
        for (size_t l = 0; l < m_layers.size(); ++l) {
            x = &m_layers[l].forward(*x, caches[l], pos);
        }

        m_x_norm = rmsNorm(*x, m_rms_final);
        return m_linear.forward(m_x_norm);
    }

    /** @brief Run the model on one token, using a cache owned by this model. Returns logits (vocab_size,). */
    Tensor<COMPUTE, value_type> &forward(int token, int pos) { return forward(TensorView<int>(&token, Shape()), pos); }

    /** @brief Run the model on one token of the sequence held in caches. Returns logits (vocab_size,). */
    Tensor<COMPUTE, value_type> &forward(int token, int pos, cache_type &caches) { return forward(TensorView<int>(&token, Shape()), pos, caches); }

    /** @brief Get the transformer configuration. */
    [[nodiscard]] auto getConfig() const -> const TransformerConfig & { return m_config; }

 private:
    static auto toSize(int value) -> size_t {
        if (value <= 0) {
            throw std::invalid_argument("TransformerConfig: all values must be positive, got " + std::to_string(value));
        }
        return static_cast<size_t>(value);
    }

    /** @brief Key/value cache dimension per position. */
    static auto kvDim(const TransformerConfig &config) -> size_t { return toSize(config.dim) * toSize(config.n_kv_heads) / toSize(config.n_heads); }

    TransformerConfig m_config;
    Tensor<COMPUTE, value_type> m_token_embedding; // (vocab_size, dim)
    Tensor<COMPUTE, value_type> m_rms_final;       // (dim,)
    Linear<COMPUTE, value_type> m_linear;
    Tensor<COMPUTE, value_type> m_x_in;   // embeddings of the last tokens, (..., dim)
    Tensor<COMPUTE, value_type> m_x_norm; // final RMSNorm output, (..., dim)
    std::vector<TransformerBlock<COMPUTE, value_type>> m_layers;
    cache_type m_caches; // used by forward() without caches; empty until its first call
};

} // namespace transformers_lite
