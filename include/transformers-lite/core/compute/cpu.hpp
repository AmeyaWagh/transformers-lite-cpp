#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>

#include "../types.hpp"
#include "xpu.hpp" // IWYU pragma: export

namespace transformers_lite {

/** @brief CPU SIMD accelerators, auto-detected at compile time. */
enum class CPUAccelerator : uint8_t { NONE, AVX2, AVX512, NEON };

#if defined(__AVX512F__)
inline constexpr CPUAccelerator kCPUAccelerator = CPUAccelerator::AVX512;
#elif defined(__AVX2__) && defined(__FMA__)
inline constexpr CPUAccelerator kCPUAccelerator = CPUAccelerator::AVX2;
#elif defined(__aarch64__) && defined(__ARM_NEON) // every 64-bit Arm CPU
inline constexpr CPUAccelerator kCPUAccelerator = CPUAccelerator::NEON;
#else
inline constexpr CPUAccelerator kCPUAccelerator = CPUAccelerator::NONE;
#endif

/** @brief Allocates memory that starts at a 64-byte cache line. SIMD kernels are faster if few of their vectors cross two lines. */
template <class T>
struct CPUAllocator {
    using value_type = T;
    static constexpr std::align_val_t kAlignment{64};

    [[nodiscard]] T *allocate(size_t numElements) { return static_cast<T *>(::operator new(numElements * sizeof(T), kAlignment)); }
    void deallocate(T *data, size_t /*numElements*/) noexcept { ::operator delete(data, kAlignment); }

    friend bool operator==(const CPUAllocator & /*lhs*/, const CPUAllocator & /*rhs*/) { return true; }
};

/**
 * @brief The CPU backend: allocator and low-level memory functions.
 * Compute ops live in Ops<CPU, T> (see core/ops/cpu_ops.hpp).
 */
struct CPU {
    static constexpr CPUAccelerator accelerator = kCPUAccelerator;

    template <class T>
    using Allocator = CPUAllocator<T>;

    template <class T>
    static void fill(T *data, size_t numElements, std::type_identity_t<T> val) {
        std::fill(data, data + numElements, val);
    }
    /** @brief Copy elements, converting them if the types differ. */
    template <class To, ConvertsTo<To> From>
    static void copy(const From *src, To *dest, size_t numElements) {
        if constexpr (std::is_same_v<From, To>) {
            std::memcpy(dest, src, numElements * sizeof(To));
        } else {
            for (size_t i = 0; i < numElements; ++i) {
                dest[i] = static_cast<To>(src[i]);
            }
        }
    }
    template <class T>
    static auto get(T *data, size_t index) -> T & {
        return data[index];
    }
};

} // namespace transformers_lite
