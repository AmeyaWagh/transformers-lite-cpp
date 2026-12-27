#pragma once
#include <cassert>
#include <string>
#include <vector>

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
     * @brief Construct a TransformerBlock, creating Attention and FeedForward sub-layers.
     *
     * @param kvDim     key/value cache dimension per position
     * @param dim       transformer model dimension
     * @param nHeads    number of query heads
     * @param kvHeads   number of key/value heads
     * @param seqLen    maximum sequence length
     * @param hiddenDim FFN hidden dimension
     */
    explicit TransformerBlock(size_t kvDim, size_t dim, size_t nHeads, size_t kvHeads, size_t seqLen, size_t hiddenDim)
        : m_attention(kvDim, dim, nHeads, kvHeads, seqLen), m_feedforward(dim, hiddenDim), m_xh(Shape(dim)), m_xh2(Shape(dim)) {}

    /**
     * @brief Bind all weights from the per-layer state dict.
     *
     * @param stateDict per-layer StateDict (pre-sliced for this layer)
     */
    void initializeLayer(const StateDict<value_type> &stateDict) {
        m_wo = stateDict.at("attention.wo.weight");
        m_w_rms_att = stateDict.at("attention_norm.weight");
        m_w_rms_ffn = stateDict.at("ffn_norm.weight");
        m_attention.initializeLayer(stateDict.getLayerWeights("attention"));
        m_feedforward.initializeLayer(stateDict.getLayerWeights("feedforward"));
    }

    /**
     * @brief Forward pass through the transformer block.
     *
     * x is never modified. m_x is allocated on the first call and reused after.
     *
     * @param x     input tensor (dim,)
     * @param cache keys/values of this sequence for this block
     * @param pos   current sequence position
     * @return reference to the layer-owned residual output buffer (dim,)
     */
    Tensor<COMPUTE, value_type> &forward(const Tensor<COMPUTE, value_type> &x, KVCache<COMPUTE, value_type> &cache, int pos) {
        // attention branch
        m_xh = rmsNorm(x, m_w_rms_att);
        auto &attn = m_attention.forward(m_xh, cache, pos);
        m_xh2 = matmul(attn, m_wo);
        m_x = x + m_xh2;

        // FFN branch
        m_xh = rmsNorm(m_x, m_w_rms_ffn);
        auto &ffn = m_feedforward.forward(m_xh);
        m_x = m_x + ffn;

        return m_x;
    }

 private:
    Attention<COMPUTE, value_type> m_attention;
    FeedForward<COMPUTE, value_type> m_feedforward;
    Tensor<COMPUTE, value_type> m_xh;        // (dim,) — pre-allocated
    Tensor<COMPUTE, value_type> m_xh2;       // (dim,) — pre-allocated
    Tensor<COMPUTE, value_type> m_x;         // (dim,) — lazy allocated on first forward call
    Tensor<COMPUTE, value_type> m_wo;        // (n_heads * head_size, dim)
    Tensor<COMPUTE, value_type> m_w_rms_att; // (dim,)
    Tensor<COMPUTE, value_type> m_w_rms_ffn; // (dim,)
};

/**
 * @brief Complete Transformer model composed of stacked TransformerBlocks and a final linear layer.
 *
 * @tparam COMPUTE compute backend
 * @tparam T datatype
 */
template <template <class> class COMPUTE, class T> class Transformer {
 public:
    using ptr = std::unique_ptr<Transformer>;
    using value_type = T;
    using compute = COMPUTE<T>;
    using cache_type = std::vector<KVCache<COMPUTE, value_type>>; ///< one KVCache per layer

    /**
     * @brief Construct from a flat PyTorch-style state dict.
     *
     * @param config transformer hyperparameters
     * @param stateDict flat map of weight name → tensor view
     */
    Transformer(TransformerConfig &config, const StateDict<value_type> &stateDict) : m_config(config) { initializeLayers(stateDict); }

    /**
     * @brief Convenience constructor: builds the state dict from a TransformerWeights object.
     *
     * @param config transformer hyperparameters
     * @param weights pre-loaded model weights (not owned; must outlive this Transformer)
     */
    Transformer(TransformerConfig &config, TransformerWeights<COMPUTE, value_type> &weights) : m_config(config) {
        initializeLayers(weights.stateDict(static_cast<size_t>(config.n_layers)));
    }

    /**
     * @brief Build layers from a flat state dict.
     *
     * @param stateDict flat map of weight name → tensor view
     */
    void initializeLayers(const StateDict<value_type> &stateDict) {
        const size_t kv_dim = kvDim();
        auto dim = static_cast<size_t>(m_config.dim);
        auto n_heads = static_cast<size_t>(m_config.n_heads);
        auto hidden_dim = static_cast<size_t>(m_config.hidden_dim);
        auto n_kv_heads = static_cast<size_t>(m_config.n_kv_heads);
        auto seq_len = static_cast<size_t>(m_config.seq_len);

        m_token_embedding = stateDict.at("token_embedding_table.weight");
        m_rms_final = stateDict.at("rms_final.weight");

        m_layers.reserve(static_cast<size_t>(m_config.n_layers));
        for (size_t l = 0; l < static_cast<size_t>(m_config.n_layers); ++l) {
            m_layers.emplace_back(kv_dim, dim, n_heads, n_kv_heads, seq_len, hidden_dim);
            m_layers.back().initializeLayer(stateDict.getLayerWeights("layers." + std::to_string(l)));
        }

        m_linear.initializeLayer(stateDict.getLayerWeights("output"));

        m_x_in.reShape(Shape(dim));   // working buffer for token embedding copy
        m_x_norm.reShape(Shape(dim)); // output buffer for final RMSNorm
    }

    ~Transformer() = default;

    /** @brief Allocate an empty cache for one sequence, to pass to forward(). */
    [[nodiscard]] auto makeCache() const -> cache_type {
        cache_type caches;
        caches.reserve(m_layers.size());
        for (size_t l = 0; l < m_layers.size(); ++l) {
            caches.emplace_back(static_cast<size_t>(m_config.seq_len), kvDim());
        }
        return caches;
    }

    /**
     * @brief Run the full transformer forward pass for one token, using a cache owned by this model.
     *
     * Convenient for a single sequence. The cache is allocated on the first call.
     *
     * @param token input token index
     * @param pos   current sequence position
     * @return reference to the logit tensor (vocab_size,)
     */
    Tensor<COMPUTE, value_type> &forward(int token, int pos) {
        if (m_caches.empty()) {
            m_caches = makeCache();
        }
        return forward(token, pos, m_caches);
    }

    /**
     * @brief Run the full transformer forward pass for one token of the sequence held in caches.
     *
     * Several sequences can be interleaved by giving each its own caches. Working buffers are still
     * shared, so one model must not be used from several threads at once.
     *
     * No heap allocation after the first call. Returns a reference to the linear
     * layer's output buffer; valid until the next forward() call, whichever caches it uses.
     *
     * @param token  input token index
     * @param pos    current sequence position
     * @param caches this sequence's caches, from makeCache()
     * @return reference to the logit tensor (vocab_size,)
     */
    Tensor<COMPUTE, value_type> &forward(int token, int pos, cache_type &caches) {
        assert(caches.size() == m_layers.size());

        // Copy embedding row into a Tensor so downstream blocks have COMPUTE info.
        m_x_in.copyFrom(m_token_embedding.slice(token));

        // Each block reads its input and returns a ref to its own output buffer.
        Tensor<COMPUTE, value_type> *x = &m_x_in;
        for (size_t l = 0; l < m_layers.size(); ++l) {
            x = &m_layers[l].forward(*x, caches[l], pos);
        }

        m_x_norm = rmsNorm(*x, m_rms_final);
        return m_linear.forward(m_x_norm);
    }

    /** @brief Get the transformer configuration. */
    [[nodiscard]] auto getConfig() const -> const TransformerConfig & { return m_config; }

 private:
    /** @brief Key/value cache dimension per position. */
    [[nodiscard]] auto kvDim() const -> size_t { return static_cast<size_t>((m_config.dim * m_config.n_kv_heads) / m_config.n_heads); }

    TransformerConfig m_config;
    Tensor<COMPUTE, value_type> m_token_embedding; // borrows from embedding table
    Tensor<COMPUTE, value_type> m_rms_final;       // borrows from final RMSNorm weights
    Linear<COMPUTE, value_type> m_linear;
    Tensor<COMPUTE, value_type> m_x_in;   // (dim,) — token embedding working copy
    Tensor<COMPUTE, value_type> m_x_norm; // (dim,) — final RMSNorm output
    std::vector<TransformerBlock<COMPUTE, value_type>> m_layers;
    cache_type m_caches; // used by forward(token, pos); empty until its first call
};

} // namespace transformers_lite
