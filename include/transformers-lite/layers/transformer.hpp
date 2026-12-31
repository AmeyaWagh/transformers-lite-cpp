#pragma once
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/dtype.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "embedding.hpp"
#include "kv_cache.hpp"
#include "linear.hpp"
#include "module.hpp"
#include "rms_norm.hpp"
#include "transformer_block.hpp"
#include "transformer_config.hpp"

namespace transformers_lite {

/**
 * @brief Complete Transformer model composed of stacked TransformerBlocks and a final linear layer.
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam DType float, or a struct like BFloat16Weights to store the weights in another type, see dtype.hpp
 */
template <class Device, class DType>
class Transformer : public Module<Device, DType> {
    using Tensor = transformers_lite::Tensor<Device, ComputeType<DType>>;
    using StateDict = transformers_lite::StateDict<WeightType<DType>>;
    using KVCache = transformers_lite::KVCache<Device, ComputeType<DType>>;
    using Embedding = transformers_lite::Embedding<Device, DType>;
    using Linear = transformers_lite::Linear<Device, DType>;
    using RMSNorm = transformers_lite::RMSNorm<Device, DType>;
    using TransformerBlock = transformers_lite::TransformerBlock<Device, DType>;

 public:
    using cache_type = std::vector<KVCache>; ///< one KVCache per layer

    /**
     * @brief Construct a model that owns randomly initialized weights.
     *
     * See Embedding, TransformerBlock and Linear for their distributions.
     *
     * @param config transformer hyperparameters
     */
    explicit Transformer(const TransformerConfig &config)
        : m_config(config), m_token_embedding(toSize(config.vocab_size), toSize(config.embed_dim)), m_norm(toSize(config.embed_dim), config.norm_eps),
          m_output(toSize(config.embed_dim), toSize(config.vocab_size)) {
        m_layers.reserve(toSize(config.num_layers));
        for (int l = 0; l < config.num_layers; ++l) {
            m_layers.emplace_back(toSize(config.embed_dim), toSize(config.num_heads), toSize(config.num_kv_heads), toSize(config.hidden_dim), config.rope,
                                  config.norm_eps, config.head_dim == 0 ? 0 : toSize(config.head_dim), config.qk_norm);
        }
    }

    /**
     * @brief Construct a model and copy its weights from a state dict, see loadStateDict().
     *
     * @param config transformer hyperparameters
     * @param stateDict flat map of weight name → tensor view, of any element type
     */
    template <ConvertsTo<WeightType<DType>> From = WeightType<DType>>
    Transformer(const TransformerConfig &config, const transformers_lite::StateDict<From> &stateDict) : Transformer(config) {
        this->loadStateDict(stateDict);
    }

    /** @brief Views of all weights by name: "token_embedding_table.weight", "layers.N.*" (see TransformerBlock), "rms_final.weight" and "output.weight". Valid
     * while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict override {
        StateDict weights;
        weights.addLayerWeights("token_embedding_table", m_token_embedding.stateDict());
        weights.addLayerWeights("rms_final", m_norm.stateDict());
        weights.addLayerWeights("output", m_output.stateDict());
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
        for (const auto &layer : m_layers) {
            caches.emplace_back(toSize(m_config.seq_len), layer.kvDim(), batchSize);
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
    Tensor &forward(const TensorView<int> &tokens, int pos) {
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
     * @throws std::out_of_range if a token is not in the vocabulary
     */
    Tensor &forward(const TensorView<int> &tokens, int pos, cache_type &caches) {
        checkInputs(tokens, caches);

        // PyTorch: x = self.token_embedding_table(tokens)
        Tensor *x = &m_token_embedding(tokens); // a pointer, because it moves on to the output of each layer

        // PyTorch: for layer, cache in zip(self.layers, caches): x = layer(x, cache, pos)
        for (size_t l = 0; l < m_layers.size(); ++l) {
            x = &m_layers[l](*x, caches[l], pos);
        }

        // PyTorch: x = self.rms_final(x)
        x = &m_norm(*x);

        // PyTorch: logits = self.output(x)
        Tensor &logits = m_output(*x);
        return logits;
    }

    /** @brief Run the model on one token, using a cache owned by this model. Returns logits (vocab_size,). */
    Tensor &forward(int token, int pos) { return forward(TensorView<int>(&token, Shape()), pos); }

    /** @brief Run the model on one token of the sequence held in caches. Returns logits (vocab_size,). */
    Tensor &forward(int token, int pos, cache_type &caches) { return forward(TensorView<int>(&token, Shape()), pos, caches); }

    /** @brief Same as forward(), with any of its arguments. */
    template <class... Args>
    Tensor &operator()(Args &&...args) {
        return forward(std::forward<Args>(args)...);
    }

    /** @brief Get the transformer configuration. */
    [[nodiscard]] auto getConfig() const -> const TransformerConfig & { return m_config; }

 private:
    void checkInputs(const TensorView<int> &tokens, const cache_type &caches) const {
        if (tokens.shape().numDims() > 2 || tokens.size() == 0) {
            throw std::invalid_argument("Transformer: tokens must be a scalar, (seq,) or (batch, seq), and not empty");
        }
        if (caches.size() != m_layers.size()) {
            throw std::invalid_argument("Transformer: the caches are for a model with another number of layers");
        }
    }

    static auto toSize(int value) -> size_t {
        if (value <= 0) {
            throw std::invalid_argument("TransformerConfig: all values must be positive, got " + std::to_string(value));
        }
        return static_cast<size_t>(value);
    }

    TransformerConfig m_config;
    Embedding m_token_embedding;
    RMSNorm m_norm;
    Linear m_output; // embed_dim -> vocab_size
    std::vector<TransformerBlock> m_layers;
    cache_type m_caches; // used by forward() without caches; empty until its first call
};

} // namespace transformers_lite
