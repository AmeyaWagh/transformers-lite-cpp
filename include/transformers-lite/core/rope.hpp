#pragma once
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>

#include "tensor.hpp"

namespace transformers_lite {

/** @brief Llama 3.1's change to the RoPE frequencies for longer contexts, "rope_type": "llama3" in Hugging Face configs. */
struct RopeScaling {
    float factor;           // slow rotations are slowed down by this factor
    float low_freq_factor;  // fully, if they take more than original_seq_len / low_freq_factor positions
    float high_freq_factor; // not at all, if they take less than original_seq_len / high_freq_factor positions
    float original_seq_len; // context length before scaling
};

/** @brief Settings of the rotary position embedding. The defaults are those of Llama 2. */
struct RopeConfig {
    float theta = 10000; // Llama 3 uses 500000
    std::optional<RopeScaling> scaling = std::nullopt;
};

/** @brief Angle per position of each pair of values in a head, (head_dim / 2,), to pass to rope(). */
template <class Device, typename T>
[[nodiscard]] auto ropeFrequencies(size_t headDim, const RopeConfig &config = {}) -> Tensor<Device, T> {
    Tensor<Device, T> frequencies(Shape(headDim / 2));
    for (size_t i = 0; i < headDim / 2; ++i) {
        T freq = static_cast<T>(1) / std::pow(static_cast<T>(config.theta), static_cast<T>(2 * i) / static_cast<T>(headDim));
        if (config.scaling) {
            const RopeScaling &s = *config.scaling;
            const T turns = static_cast<T>(s.original_seq_len) * freq / (2 * std::numbers::pi_v<T>); // within the original context
            const T slowed = freq / static_cast<T>(s.factor);
            if (turns < static_cast<T>(s.low_freq_factor)) {
                freq = slowed;
            } else if (turns <= static_cast<T>(s.high_freq_factor)) {
                const T smooth = (turns - static_cast<T>(s.low_freq_factor)) / static_cast<T>(s.high_freq_factor - s.low_freq_factor);
                freq = ((1 - smooth) * slowed) + (smooth * freq);
            }
        }
        frequencies[i] = freq;
    }
    return frequencies;
}

} // namespace transformers_lite
