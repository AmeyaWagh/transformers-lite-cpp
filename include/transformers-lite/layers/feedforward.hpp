#pragma once

#include "../core/dtype.hpp"
#include "../core/ops.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "linear.hpp"
#include "module.hpp"

namespace transformers_lite {

/**
 * @brief Feed-forward network layer with SwiGLU activation.
 *
 * Implements: w2(silu(w1(input)) * w3(input))
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam DType float, or a struct like BFloat16Weights to store the weights in another type, see dtype.hpp
 */
template <class Device, class DType>
class FeedForward : public Module<Device, DType> {
    using Tensor = transformers_lite::Tensor<Device, ComputeType<DType>>;
    using StateDict = transformers_lite::StateDict<WeightType<DType>>;
    using Linear = transformers_lite::Linear<Device, DType>;

 public:
    /**
     * @brief Construct a layer that owns randomly initialized weights, see Linear.
     *
     * @param embedDim transformer model dimension
     * @param hiddenDim hidden layer dimension
     */
    FeedForward(size_t embedDim, size_t hiddenDim) : m_w1(embedDim, hiddenDim), m_w2(hiddenDim, embedDim), m_w3(embedDim, hiddenDim) {}

    /** @brief Views of all weights by name: "w1.weight", "w2.weight" and "w3.weight". Valid while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict override {
        StateDict weights;
        weights.addLayerWeights("w1", m_w1.stateDict());
        weights.addLayerWeights("w2", m_w2.stateDict());
        weights.addLayerWeights("w3", m_w3.stateDict());
        return weights;
    }

    /**
     * @brief Forward pass: out = w2(silu(w1(input)) * w3(input))
     *
     * Allocates the working buffers on the first call; subsequent calls reuse them.
     *
     * @param input input tensor (..., embed_dim)
     * @return reference to the layer-owned output buffer (..., embed_dim)
     */
    Tensor &forward(const Tensor &input) {
        // PyTorch: hidden = self.w1(input)
        Tensor &hidden = m_w1(input); // the steps below work in place in w1's output buffer

        // PyTorch: hidden = F.silu(hidden)
        hidden = silu(hidden);

        // PyTorch: gate = self.w3(input)
        const Tensor &gate = m_w3(input);

        // PyTorch: hidden = hidden * gate
        hidden = hidden * gate;

        // PyTorch: out = self.w2(hidden)
        Tensor &out = m_w2(hidden);
        return out;
    }
    Tensor &operator()(const Tensor &input) { return forward(input); }

    /** @brief Transformer model dimension. */
    [[nodiscard]] auto embedDim() const -> size_t { return m_w1.inFeatures(); }

 private:
    Linear m_w1; // embed_dim -> hidden_dim
    Linear m_w2; // hidden_dim -> embed_dim
    Linear m_w3; // embed_dim -> hidden_dim
};

} // namespace transformers_lite
