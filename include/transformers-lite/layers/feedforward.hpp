#pragma once

#include "../core/ops.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "linear.hpp"
#include "module.hpp"

namespace transformers_lite {

/**
 * @brief Feed-forward network layer with SwiGLU activation.
 *
 * Implements: w2(silu(w1(x)) * w3(x))
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam T datatype
 */
template <class Device, class T>
class FeedForward : public Module<Device, T> {
 public:
    using value_type = T;

    /**
     * @brief Construct a layer that owns randomly initialized weights, see Linear.
     *
     * @param dim transformer model dimension
     * @param hiddenDim hidden layer dimension
     */
    FeedForward(size_t dim, size_t hiddenDim) : m_w1(dim, hiddenDim), m_w2(hiddenDim, dim), m_w3(dim, hiddenDim) {}

    /** @brief Views of all weights by name: "w1.weight", "w2.weight" and "w3.weight". Valid while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict<value_type> override {
        StateDict<value_type> weights;
        weights.addLayerWeights("w1", m_w1.stateDict());
        weights.addLayerWeights("w2", m_w2.stateDict());
        weights.addLayerWeights("w3", m_w3.stateDict());
        return weights;
    }

    /**
     * @brief Forward pass: out = w2(silu(w1(x)) * w3(x))
     *
     * Allocates the working buffers on the first call; subsequent calls reuse them.
     *
     * @param input input tensor (..., dim)
     * @return reference to the layer-owned output buffer (..., dim)
     */
    Tensor<Device, value_type> &forward(const Tensor<Device, value_type> &input) {
        // Works in place in w1's output buffer.
        Tensor<Device, value_type> &hidden = m_w1.forward(input);
        hidden = silu(hidden);
        hidden = hidden * m_w3.forward(input);
        return m_w2.forward(hidden);
    }

    /** @brief Transformer model dimension. */
    [[nodiscard]] auto dim() const -> size_t { return m_w1.inDim(); }

 private:
    Linear<Device, value_type> m_w1; // dim -> hidden_dim
    Linear<Device, value_type> m_w2; // hidden_dim -> dim
    Linear<Device, value_type> m_w3; // dim -> hidden_dim
};

} // namespace transformers_lite
