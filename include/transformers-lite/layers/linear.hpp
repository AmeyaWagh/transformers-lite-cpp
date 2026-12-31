#pragma once
#include <cmath>
#include <optional>

#include "../core/dtype.hpp"
#include "../core/init.hpp"
#include "../core/ops.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "module.hpp"

namespace transformers_lite {

/**
 * @brief Linear (fully-connected) layer: out = input @ weight^T + bias.
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam DType float, or a struct like BFloat16Weights to store the weights in another type, see dtype.hpp
 */
template <class Device, class DType>
class Linear : public Module<Device, DType> {
    using Tensor = transformers_lite::Tensor<Device, ComputeType<DType>>;
    using Weight = transformers_lite::Tensor<Device, WeightType<DType>>;
    using StateDict = transformers_lite::StateDict<WeightType<DType>>;

 public:
    /**
     * @brief Construct a layer that owns randomly initialized weights.
     *
     * Uses the same distribution as torch.nn.Linear: uniform in +-1/sqrt(inFeatures). See manualSeed().
     *
     * @param inFeatures size of the input
     * @param outFeatures size of the output
     * @param bias add a bias to the output. Unlike in PyTorch, the default is false, because models like Llama have none
     */
    Linear(size_t inFeatures, size_t outFeatures, bool bias = false) : m_weight(randomWeight(Shape(outFeatures, inFeatures), inFeatures)) {
        if (bias) {
            m_bias.emplace(randomWeight(Shape(outFeatures), inFeatures));
        }
    }

    /** @brief Views of all weights by name: "weight", (out_features, in_features), and with bias also "bias", (out_features,). Valid
     * while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict override {
        StateDict weights;
        weights["weight"] = m_weight;
        if (m_bias) {
            weights["bias"] = *m_bias;
        }
        return weights;
    }

    /**
     * @brief Forward pass: out = input @ weight^T + bias.
     *
     * Allocates the output buffer on the first call; subsequent calls reuse it.
     *
     * @param input input tensor (..., in_features)
     * @return reference to the layer-owned output buffer (..., out_features)
     */
    Tensor &forward(const Tensor &input) {
        if (m_bias) {
            // PyTorch: out = F.linear(input, self.weight, self.bias)
            m_out = linear(input, m_weight, *m_bias);
        } else {
            // PyTorch: out = F.linear(input, self.weight)
            m_out = linear(input, m_weight);
        }
        return m_out;
    }
    Tensor &operator()(const Tensor &input) { return forward(input); }

    /** @brief Weight matrix (out_features, in_features). */
    [[nodiscard]] auto weight() const -> const Weight & { return m_weight; }

    /** @brief Input dimension (number of columns in the weight matrix). */
    [[nodiscard]] auto inFeatures() const -> size_t { return m_weight.shape()[1]; }

 private:
    static auto randomWeight(const Shape &shape, size_t inFeatures) -> Weight {
        return uniformTensor<Device, WeightType<DType>>(shape, 1 / std::sqrt(static_cast<ComputeType<DType>>(inFeatures)));
    }

    Weight m_weight;              // (out_features, in_features)
    std::optional<Weight> m_bias; // (out_features,)
    Tensor m_out;                 // (..., out_features) — allocated on first forward call
};

} // namespace transformers_lite
