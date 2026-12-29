#pragma once
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>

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

/**
 * @brief While an object of this class exists, new layers leave their random weights uninitialized.
 *
 * Use it to create a layer whose weights you load right after. For a model with billions of weights, drawing random
 * numbers only to overwrite them takes many seconds:
 *
 *     Transformer<CPU, float> model = [&] {
 *         SkipRandomInit skip;
 *         return Transformer<CPU, float>(config);
 *     }();
 *     model.loadStateDict(weights);
 *
 * Weights that you don't load hold arbitrary values. Applies to uniformTensor() and normalTensor() in this thread, and
 * so to all layers that use them, but not to constant weights such as those of RMSNorm. Can be nested.
 */
class SkipRandomInit {
 public:
    [[nodiscard]] SkipRandomInit() : m_previous(std::exchange(flag(), true)) {}
    ~SkipRandomInit() { flag() = m_previous; }
    SkipRandomInit(const SkipRandomInit &) = delete;
    SkipRandomInit &operator=(const SkipRandomInit &) = delete;
    SkipRandomInit(SkipRandomInit &&) = delete;
    SkipRandomInit &operator=(SkipRandomInit &&) = delete;

    /** @brief Whether such an object exists in this thread. */
    [[nodiscard]] static auto isActive() -> bool { return flag(); }

 private:
    static auto flag() -> bool & {
        thread_local bool active = false;
        return active;
    }

    bool m_previous;
};

/** @brief Tensor filled with one value. */
template <class Device, RealNumber T>
[[nodiscard]] auto fullTensor(const Shape &shape, ArithmeticType<T> value) -> Tensor<Device, T> {
    Tensor<Device, T> result(shape);
    Device::fill(result.data(), result.size(), static_cast<T>(value));
    return result;
}

/** @brief Tensor with entries drawn uniformly from [-bound, bound). Uninitialized under SkipRandomInit. */
template <class Device, RealNumber T>
[[nodiscard]] auto uniformTensor(const Shape &shape, ArithmeticType<T> bound) -> Tensor<Device, T> {
    Tensor<Device, T> result(shape);
    if (SkipRandomInit::isActive()) {
        return result;
    }
    std::uniform_real_distribution<ArithmeticType<T>> distribution(-bound, bound);
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<T>(distribution(defaultGenerator()));
    }
    return result;
}

/** @brief Tensor with entries drawn from the standard normal distribution. Uninitialized under SkipRandomInit. */
template <class Device, RealNumber T>
[[nodiscard]] auto normalTensor(const Shape &shape) -> Tensor<Device, T> {
    Tensor<Device, T> result(shape);
    if (SkipRandomInit::isActive()) {
        return result;
    }
    std::normal_distribution<ArithmeticType<T>> distribution;
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<T>(distribution(defaultGenerator()));
    }
    return result;
}

} // namespace transformers_lite
