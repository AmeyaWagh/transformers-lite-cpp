#pragma once
#include "../core/dtype.hpp"
#include "../core/init.hpp"
#include "../core/ops.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "module.hpp"

namespace transformers_lite {

/**
 * @brief Layer normalization over the last dimension, like torch.nn.LayerNorm with eps=1e-5 by default.
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam DType float, or a struct like BFloat16Weights to store the weights in another type, see dtype.hpp
 */
template <class Device, class DType>
class LayerNorm : public Module<Device, DType> {
    using Tensor = transformers_lite::Tensor<Device, ComputeType<DType>>;
    using Weight = transformers_lite::Tensor<Device, WeightType<DType>>;
    using StateDict = transformers_lite::StateDict<WeightType<DType>>;

 public:
    /** @brief Construct a layer whose weights are all 1 and biases are all 0. normalizedShape is the size of the last dimension. */
    explicit LayerNorm(size_t normalizedShape, float eps = 1e-5F)
        : m_weight(fullTensor<Device, WeightType<DType>>(Shape(normalizedShape), 1)), m_bias(fullTensor<Device, WeightType<DType>>(Shape(normalizedShape), 0)),
          m_eps(eps) {}

    /** @brief Views of all weights by name: "weight" and "bias", each (normalized_shape,). Valid while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict override {
        StateDict weights;
        weights["weight"] = m_weight;
        weights["bias"] = m_bias;
        return weights;
    }

    /**
     * @brief Forward pass: out = (input - mean) / sqrt(variance + eps) * weight + bias, for each row.
     *
     * @param input input tensor (..., normalized_shape)
     * @return reference to the layer-owned output buffer, same shape as input
     */
    Tensor &forward(const Tensor &input) {
        // PyTorch: out = F.layer_norm(input, self.weight.shape, self.weight, self.bias, self.eps)
        m_out = layerNorm(input, m_weight, m_bias, m_eps);
        return m_out;
    }
    Tensor &operator()(const Tensor &input) { return forward(input); }

    /** @brief Size of the last dimension. */
    [[nodiscard]] auto normalizedShape() const -> size_t { return m_weight.size(); }

 private:
    Weight m_weight; // (normalized_shape,)
    Weight m_bias;   // (normalized_shape,)
    float m_eps;
    Tensor m_out; // same shape as the last input
};

} // namespace transformers_lite
