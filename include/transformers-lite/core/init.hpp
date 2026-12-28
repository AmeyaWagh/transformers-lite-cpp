#pragma once
#include <cmath>
#include <cstdint>
#include <random>

#include "tensor.hpp"
#include "types.hpp"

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
template <class Device, RealNumber T>
[[nodiscard]] auto fullTensor(const Shape &shape, ArithmeticType<T> value) -> Tensor<Device, T> {
    Tensor<Device, T> result(shape);
    Device::fill(result.data(), result.size(), static_cast<T>(value));
    return result;
}

/** @brief Tensor with entries drawn uniformly from [-bound, bound). */
template <class Device, RealNumber T>
[[nodiscard]] auto uniformTensor(const Shape &shape, ArithmeticType<T> bound) -> Tensor<Device, T> {
    Tensor<Device, T> result(shape);
    std::uniform_real_distribution<ArithmeticType<T>> distribution(-bound, bound);
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<T>(distribution(defaultGenerator()));
    }
    return result;
}

/** @brief Tensor with entries drawn from the standard normal distribution. */
template <class Device, RealNumber T>
[[nodiscard]] auto normalTensor(const Shape &shape) -> Tensor<Device, T> {
    Tensor<Device, T> result(shape);
    std::normal_distribution<ArithmeticType<T>> distribution;
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<T>(distribution(defaultGenerator()));
    }
    return result;
}

} // namespace transformers_lite
