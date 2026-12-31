#pragma once
#include "../core/dtype.hpp"
#include "../core/init.hpp"
#include "../core/ops.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "module.hpp"

namespace transformers_lite {

/**
 * @brief RMS normalization of the last dimension, like torch.nn.RMSNorm like in Llama 2 with eps=1e-5 by default.
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam DType float, or a struct like BFloat16Weights to store the weights in another type, see dtype.hpp
 */
template <class Device, class DType>
class RMSNorm : public Module<Device, DType> {
    using Tensor = transformers_lite::Tensor<Device, ComputeType<DType>>;
    using Weight = transformers_lite::Tensor<Device, WeightType<DType>>;
    using StateDict = transformers_lite::StateDict<WeightType<DType>>;

 public:
    /** @brief Construct a layer whose weights are all 1. normalizedShape is the size of the last dimension. */
    explicit RMSNorm(size_t normalizedShape, float eps = 1e-5F) : m_weight(fullTensor<Device, WeightType<DType>>(Shape(normalizedShape), 1)), m_eps(eps) {}

    /** @brief Views of all weights by name: "weight", (normalized_shape,). Valid while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict override {
        StateDict weights;
        weights["weight"] = m_weight;
        return weights;
    }

    /**
     * @brief Forward pass: out = input / rms(input) * weight, for each row.
     *
     * @param input input tensor (..., normalized_shape)
     * @return reference to the layer-owned output buffer, same shape as input
     */
    Tensor &forward(const Tensor &input) {
        // PyTorch: out = F.rms_norm(input, self.weight.shape, self.weight, self.eps)
        m_out = rmsNorm(input, m_weight, m_eps);
        return m_out;
    }
    Tensor &operator()(const Tensor &input) { return forward(input); }

    /** @brief The weight (normalized_shape,). */
    [[nodiscard]] auto weight() const -> const Weight & { return m_weight; }

    [[nodiscard]] auto eps() const -> float { return m_eps; }

    /** @brief Size of the last dimension. */
    [[nodiscard]] auto normalizedShape() const -> size_t { return m_weight.size(); }

 private:
    Weight m_weight; // (normalized_shape,)
    float m_eps;
    Tensor m_out; // same shape as the last input
};

} // namespace transformers_lite
