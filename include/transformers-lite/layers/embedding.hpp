#pragma once
#include <stdexcept>
#include <string>

#include "../core/init.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "module.hpp"

namespace transformers_lite {

/**
 * @brief Lookup table with one vector per token, like torch.nn.Embedding.
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam T datatype
 */
template <class Device, class T>
class Embedding : public Module<Device, T> {
    using Tensor = transformers_lite::Tensor<Device, T>;

 public:
    /**
     * @brief Construct a layer whose weights are drawn from a standard normal distribution, as in PyTorch. See manualSeed().
     *
     * @param numEmbeddings number of tokens
     * @param embeddingDim size of each vector
     */
    Embedding(size_t numEmbeddings, size_t embeddingDim) : m_weight(normalTensor<Device, T>(Shape(numEmbeddings, embeddingDim))) {}

    /** @brief Views of all weights by name: "weight", (num_embeddings, embedding_dim). Valid while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict<T> override {
        StateDict<T> weights;
        weights["weight"] = m_weight;
        return weights;
    }

    /**
     * @brief Look up the vector of each token.
     *
     * @param input token indices of any shape, including a scalar
     * @return reference to the layer-owned output buffer: the shape of input followed by embedding_dim
     * @throws std::out_of_range if an index is negative or too large
     */
    Tensor &forward(const TensorView<int> &input) {
        const Shape shape = input.shape().withExtraDim(embeddingDim());
        if (m_out.shape() != shape) {
            m_out.reShape(shape);
        }
        for (size_t i = 0; i < input.size(); ++i) {
            const int index = input[i];
            if (index < 0 || static_cast<size_t>(index) >= numEmbeddings()) {
                throw std::out_of_range("Embedding: index " + std::to_string(index) + " is out of range [0, " + std::to_string(numEmbeddings()) + ")");
            }
            Device::copy(m_weight.slice(static_cast<size_t>(index)).data(), m_out.data() + (i * embeddingDim()), embeddingDim());
        }
        return m_out;
    }
    Tensor &operator()(const TensorView<int> &input) { return forward(input); }

    /** @brief Number of tokens. */
    [[nodiscard]] auto numEmbeddings() const -> size_t { return m_weight.shape()[0]; }

    /** @brief Size of each vector. */
    [[nodiscard]] auto embeddingDim() const -> size_t { return m_weight.shape()[1]; }

 private:
    Tensor m_weight; // (num_embeddings, embedding_dim)
    Tensor m_out;    // the shape of the last input, followed by embedding_dim
};

} // namespace transformers_lite
