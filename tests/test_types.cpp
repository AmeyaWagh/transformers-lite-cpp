#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <type_traits>

#include <transformers-lite/core/dtype.hpp>
#include <transformers-lite/core/ops.hpp>
#include <transformers-lite/core/types.hpp>

using namespace transformers_lite;

static_assert(sizeof(bfloat16) == 2 && sizeof(float16) == 2);
static_assert(std::is_trivially_copyable_v<bfloat16> && std::is_trivially_copyable_v<float16>);
static_assert(!std::is_convertible_v<float, bfloat16> && !std::is_convertible_v<float, float16>); // rounding must be explicit

static_assert(std::is_same_v<ComputeType<float>, float> && std::is_same_v<WeightType<float>, float>);
static_assert(std::is_same_v<ComputeType<BFloat16Weights>, float> && std::is_same_v<WeightType<BFloat16Weights>, bfloat16>);
static_assert(std::is_same_v<ComputeType<Float16Weights>, float> && std::is_same_v<WeightType<Float16Weights>, float16>);

// int8 weights need a scale, so until there are kernels for them, using them like float must not compile.
template <class Weight>
concept WorksInLinear = requires(const Tensor<CPU, float> &input, const Tensor<CPU, Weight> &weight) { linear(input, weight); };
template <class Weight>
concept CopiesFromFloat = requires(const float *from, Weight *to) { CPU::copy(from, to, size_t{1}); };
static_assert(WorksInLinear<float> && WorksInLinear<bfloat16> && WorksInLinear<float16> && !WorksInLinear<int8_t>);
static_assert(CopiesFromFloat<float> && CopiesFromFloat<bfloat16> && CopiesFromFloat<float16> && !CopiesFromFloat<int8_t>);

static constexpr float kInf = std::numeric_limits<float>::infinity();

template <class Half>
static void expectEveryValueRoundTrips() {
    for (uint32_t bits = 0; bits <= 0xFFFF; ++bits) {
        Half half{};
        half.bits = static_cast<uint16_t>(bits);
        const float value = half;
        if (std::isnan(value)) {
            EXPECT_TRUE(std::isnan(static_cast<float>(Half(value))));
        } else {
            ASSERT_EQ(Half(value).bits, bits);
        }
    }
}

TEST(BFloat16Test, EveryValueRoundTrips) {
    expectEveryValueRoundTrips<bfloat16>();
}

// The expected bits in both rounding tests are PyTorch's.
TEST(BFloat16Test, RoundsToNearestEven) {
    EXPECT_EQ(bfloat16(1.F).bits, 0x3F80);
    EXPECT_EQ(bfloat16(-2.F).bits, 0xC000);
    EXPECT_EQ(bfloat16(-0.F).bits, 0x8000);
    EXPECT_EQ(bfloat16(1.F + 0x1p-8F).bits, 0x3F80);                     // halfway, down to even
    EXPECT_EQ(bfloat16(1.F + 0x1p-8F + 0x1p-23F).bits, 0x3F81);          // just above halfway
    EXPECT_EQ(bfloat16(1.F + 0x1p-7F + 0x1p-8F).bits, 0x3F82);           // halfway, up to even
    EXPECT_EQ(bfloat16(std::numeric_limits<float>::max()).bits, 0x7F80); // rounds up to infinity
    EXPECT_EQ(bfloat16(-kInf).bits, 0xFF80);
}

TEST(Float16Test, EveryValueRoundTrips) {
    expectEveryValueRoundTrips<float16>();
}

TEST(Float16Test, RoundsToNearestEven) {
    EXPECT_EQ(float16(1.F).bits, 0x3C00);
    EXPECT_EQ(float16(-2.F).bits, 0xC000);
    EXPECT_EQ(float16(-0.F).bits, 0x8000);
    EXPECT_EQ(float16(1.F + 0x1p-11F).bits, 0x3C00);            // halfway, down to even
    EXPECT_EQ(float16(1.F + 0x1p-11F + 0x1p-23F).bits, 0x3C01); // just above halfway
    EXPECT_EQ(float16(1.F + 0x1p-10F + 0x1p-11F).bits, 0x3C02); // halfway, up to even
    EXPECT_EQ(float16(65504.F).bits, 0x7BFF);                   // largest number
    EXPECT_EQ(float16(65519.F).bits, 0x7BFF);
    EXPECT_EQ(float16(65520.F).bits, 0x7C00); // infinity
    EXPECT_EQ(float16(-kInf).bits, 0xFC00);
    EXPECT_EQ(float16(0x1p-14F).bits, 0x0400);   // smallest number with a normal exponent
    EXPECT_EQ(float16(0x1p-24F).bits, 0x0001);   // smallest number
    EXPECT_EQ(float16(0x1p-25F).bits, 0x0000);   // halfway, down to even
    EXPECT_EQ(float16(0x1.8p-24F).bits, 0x0002); // halfway, up to even
}
