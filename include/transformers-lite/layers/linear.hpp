#pragma once
#include <cmath>

#include "../core/init.hpp"
#include "../core/ops.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "layer.hpp"

namespace transformers_lite {

/**
 * @brief Linear (fully-connected) layer without bias: out = W * x.
 *
 * @tparam COMPUTE compute backend
 * @tparam T datatype
 */
template <template <class> class COMPUTE, class T> class Linear : public LayerBase<COMPUTE, T, Linear<COMPUTE, T>> {
    using Base = LayerBase<COMPUTE, T, Linear<COMPUTE, T>>;

 public:
    using typename Base::compute;
    using typename Base::ptr;
    using typename Base::value_type;

    /**
     * @brief Construct a layer that owns randomly initialized weights.
     *
     * Uses the same distribution as torch.nn.Linear: uniform in +-1/sqrt(inFeatures). See manualSeed().
     *
     * @param inFeatures size of the input
     * @param outFeatures size of the output
     */
    Linear(size_t inFeatures, size_t outFeatures)
        : m_weight(uniformTensor<COMPUTE, value_type>(Shape(outFeatures, inFeatures),
                                                      static_cast<value_type>(1) / std::sqrt(static_cast<value_type>(inFeatures)))) {}

    /** @brief Views of all weights by name: "weight", (out_features, in_features). Valid while this layer exists. */
    [[nodiscard]] auto stateDict() const -> StateDict<value_type> {
        StateDict<value_type> weights;
        weights["weight"] = m_weight;
        return weights;
    }

    /**
     * @brief Forward pass: out = weight * x.
     *
     * Allocates the output buffer on the first call; subsequent calls reuse it.
     *
     * @param x input tensor (..., in_features)
     * @return reference to the layer-owned output buffer (..., out_features)
     */
    Tensor<COMPUTE, value_type> &forward(const Tensor<COMPUTE, value_type> &x) {
        m_out = matmul(x, m_weight);
        return m_out;
    }

    /** @brief Weight matrix (out_features, in_features). */
    [[nodiscard]] auto weight() const -> const Tensor<COMPUTE, value_type> & { return m_weight; }

    /** @brief Input dimension (number of columns in the weight matrix). */
    [[nodiscard]] auto inDim() const -> size_t { return m_weight.shape()[1]; }

    /** @brief Output dimension (number of rows in the weight matrix). */
    [[nodiscard]] auto outDim() const -> size_t { return m_weight.shape()[0]; }

 private:
    Tensor<COMPUTE, value_type> m_weight; // (out_features, in_features)
    Tensor<COMPUTE, value_type> m_out;    // (..., out_features) — allocated on first forward call
};

} // namespace transformers_lite
