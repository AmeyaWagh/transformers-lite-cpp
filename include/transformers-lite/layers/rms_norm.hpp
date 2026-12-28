#pragma once
#include "../core/init.hpp"
#include "../core/ops.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "module.hpp"

namespace transformers_lite {

/**
 * @brief RMS normalization of the last dimension, like torch.nn.RMSNorm with eps=1e-5.
 *
 * @tparam Device where to store and compute, e.g. CPU
 * @tparam T datatype
 */
template <class Device, class T>
class RMSNorm : public Module<Device, T> {
    using Tensor = transformers_lite::Tensor<Device, T>;

 public:
    /** @brief Construct a layer whose weights are all 1. normalizedShape is the size of the last dimension. */
    explicit RMSNorm(size_t normalizedShape) : m_weight(fullTensor<Device, T>(Shape(normalizedShape), 1)) {}

    /** @brief Views of all weights by name: "weight", (normalized_shape,). Valid while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict<T> override {
        StateDict<T> weights;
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
        m_out = rmsNorm(input, m_weight);
        return m_out;
    }
    Tensor &operator()(const Tensor &input) { return forward(input); }

    /** @brief Size of the last dimension. */
    [[nodiscard]] auto normalizedShape() const -> size_t { return m_weight.size(); }

 private:
    Tensor m_weight; // (normalized_shape,)
    Tensor m_out;    // same shape as the last input
};

} // namespace transformers_lite
