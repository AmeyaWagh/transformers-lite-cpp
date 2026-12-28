#pragma once
#include "types.hpp"

namespace transformers_lite {

// The second template argument of a layer, DType, is either one type for everything, such as float, or a struct with a
// Compute and a Weight type, such as those below. You can also write your own.

/** @brief Store weights as bfloat16, which takes half the memory, and calculate in float. */
struct BFloat16Weights {
    using Compute = float;   // inputs, outputs, KV cache and the calculations
    using Weight = bfloat16; // weights
};

/** @brief Store weights as float16, which takes half the memory, and calculate in float. */
struct Float16Weights {
    using Compute = float;
    using Weight = float16;
};

namespace detail {
template <class DType>
struct SplitDType { // one type for everything
    using Compute = DType;
    using Weight = DType;
};

template <class DType>
    requires requires {
        typename DType::Compute;
        typename DType::Weight;
    }
struct SplitDType<DType> {
    using Compute = typename DType::Compute;
    using Weight = typename DType::Weight;
};
} // namespace detail

/** @brief The type a layer calculates in: float for float, and also for BFloat16Weights. */
template <class DType>
using ComputeType = typename detail::SplitDType<DType>::Compute;

/** @brief The type a layer stores its weights in: float for float, and bfloat16 for BFloat16Weights. */
template <class DType>
using WeightType = typename detail::SplitDType<DType>::Weight;

} // namespace transformers_lite
