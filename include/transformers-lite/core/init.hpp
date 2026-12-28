#pragma once
#include <cmath>
#include <concepts>
#include <cstdint>
#include <random>

#include "tensor.hpp"

namespace transformers_lite {

/** @brief Generator behind all random weight initialization. Not thread-safe. */
inline auto defaultGenerator() -> std::mt19937_64 & {
    static std::mt19937_64 generator; // fixed default seed, so runs are reproducible
    return generator;
}

/** @brief Seed the generator used for weight initialization, like torch.manual_seed. The values differ from PyTorch's. */
inline void manualSeed(uint64_t seed) {
    defaultGenerator().seed(seed);
}

/** @brief Tensor filled with one value. */
template <template <class> class COMPUTE, std::floating_point T> [[nodiscard]] auto fullTensor(const Shape &shape, T value) -> Tensor<COMPUTE, T> {
    Tensor<COMPUTE, T> result(shape);
    COMPUTE<T>::fill(result.data(), result.size(), value);
    return result;
}

/** @brief Tensor with entries drawn uniformly from [-bound, bound). */
template <template <class> class COMPUTE, std::floating_point T> [[nodiscard]] auto uniformTensor(const Shape &shape, T bound) -> Tensor<COMPUTE, T> {
    Tensor<COMPUTE, T> result(shape);
    std::uniform_real_distribution<T> distribution(-bound, bound);
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = distribution(defaultGenerator());
    }
    return result;
}

/** @brief Tensor with entries drawn from the standard normal distribution. */
template <template <class> class COMPUTE, std::floating_point T> [[nodiscard]] auto normalTensor(const Shape &shape) -> Tensor<COMPUTE, T> {
    Tensor<COMPUTE, T> result(shape);
    std::normal_distribution<T> distribution;
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = distribution(defaultGenerator());
    }
    return result;
}

} // namespace transformers_lite
