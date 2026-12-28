#pragma once
#include <bit>
#include <concepts>
#include <cstdint>
#include <type_traits>

namespace transformers_lite {
using float32_t = float;  ///< 32-bit floating point type alias
using float64_t = double; ///< 64-bit floating point type alias

/**
 * @brief The upper half of a float: the same range, but only 2 to 3 significant digits. For storing weights.
 *
 * Converts to float by itself, so calculations are done in float. Converting back rounds, so it must be explicit.
 * (std::bfloat16_t needs C++23.)
 */
struct bfloat16 {
    uint16_t bits;

    bfloat16() = default;

    /** @brief Round to the nearest value, and to the even one if two are equally near, like PyTorch. */
    constexpr explicit bfloat16(float value) : bits(round(std::bit_cast<uint32_t>(value))) {}

    constexpr operator float() const { return std::bit_cast<float>(static_cast<uint32_t>(bits) << 16); }

 private:
    static constexpr auto round(uint32_t x) -> uint16_t {
        const bool is_nan = (x & 0x7FFFFFFF) > 0x7F800000;
        const uint32_t is_odd = (x >> 16) & 1;
        return is_nan ? 0x7FC0 : static_cast<uint16_t>((x + 0x7FFF + is_odd) >> 16);
    }
};

/**
 * @brief IEEE half precision: 3 to 4 significant digits, and values up to 65504. For storing weights.
 *
 * Converts like bfloat16. Larger numbers become infinity. (std::float16_t needs C++23.)
 */
struct float16 {
    uint16_t bits;

    float16() = default;

    /** @brief Round to the nearest value, and to the even one if two are equally near, like PyTorch. */
    constexpr explicit float16(float value) : bits(round(std::bit_cast<uint32_t>(value))) {}

    constexpr operator float() const {
        const uint32_t sign = static_cast<uint32_t>(bits & 0x8000) << 16;
        const uint32_t x = bits & 0x7FFF;
        uint32_t result = 0;
        if (x >= 0x7C00) { // infinity or NaN
            result = 0x7F800000 | ((x & 0x3FF) << 13);
        } else if (x >= 0x400) { // the exponent is stored plus 15 here, and plus 127 in a float
            result = (x << 13) + ((127 - 15) << 23);
        } else { // zero, or a very small number: a multiple of 2^-24
            result = std::bit_cast<uint32_t>(static_cast<float>(x) * 0x1p-24F);
        }
        return std::bit_cast<float>(sign | result);
    }

 private:
    static constexpr auto round(uint32_t value) -> uint16_t {
        const uint32_t sign = (value >> 16) & 0x8000;
        const uint32_t x = value & 0x7FFFFFFF;
        uint32_t result = 0;
        if (x > 0x7F800000) { // NaN
            result = 0x7E00;
        } else if (x >= 0x477FF000) { // 65520 and more round to infinity
            result = 0x7C00;
        } else if (x >= 0x38800000) { // 2^-14, the smallest number with a normal exponent
            const uint32_t is_odd = (x >> 13) & 1;
            result = (x - ((127 - 15) << 23) + 0xFFF + is_odd) >> 13;
        } else { // in the sum with 0.5, the last bit is worth 2^-24, so the addition does the rounding
            result = std::bit_cast<uint32_t>(std::bit_cast<float>(x) + 0.5F) - std::bit_cast<uint32_t>(0.5F);
        }
        return static_cast<uint16_t>(sign | result);
    }
};

/**
 * @brief Types whose values each stand for a real number on their own, so they can be converted one by one.
 *
 * Quantized types such as int8 do not belong here: their values only mean something together with a scale. They need their
 * own loading and kernels, and do not compile without them.
 */
template <class T>
concept RealNumber = std::same_as<T, float> || std::same_as<T, double> || std::same_as<T, bfloat16> || std::same_as<T, float16>;

/** @brief Whether a From can be turned into a To with a static_cast: they are the same type, or both real numbers. */
template <class From, class To>
concept ConvertsTo = std::same_as<From, To> || (RealNumber<From> && RealNumber<To>);

/** @brief The type to calculate with for values stored as T: double for double, float for all others. */
template <RealNumber T>
using ArithmeticType = std::conditional_t<std::same_as<T, double>, double, float>;

} // namespace transformers_lite
