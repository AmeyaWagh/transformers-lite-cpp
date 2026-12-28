#pragma once
#include <algorithm>
#include <cstring>
#include <memory>
#include <type_traits>

#include "xpu.hpp"

namespace transformers_lite {

/** @brief CPU SIMD accelerators, auto-detected at compile time. */
enum class CPUAccelerator { NONE, AVX2, AVX512 };

#if defined(__AVX512F__)
inline constexpr CPUAccelerator kCPUAccelerator = CPUAccelerator::AVX512;
#elif defined(__AVX2__) && defined(__FMA__)
inline constexpr CPUAccelerator kCPUAccelerator = CPUAccelerator::AVX2;
#else
inline constexpr CPUAccelerator kCPUAccelerator = CPUAccelerator::NONE;
#endif

/**
 * @brief The CPU backend: allocator and low-level memory functions.
 * Compute ops live in Ops<CPU, T> (see core/ops/cpu_ops.hpp).
 */
struct CPU {
    static constexpr CPUAccelerator accelerator = kCPUAccelerator;

    template <class T>
    using Allocator = std::allocator<T>;

    template <class T>
    static void fill(T *data, size_t numElements, std::type_identity_t<T> val) {
        std::fill(data, data + numElements, val);
    }
    template <class T>
    static void copy(const T *src, T *dest, size_t numElements) {
        std::memcpy(dest, src, numElements * sizeof(T));
    }
    template <class T>
    static auto get(T *data, size_t index) -> T & {
        return data[index];
    }
};

} // namespace transformers_lite
