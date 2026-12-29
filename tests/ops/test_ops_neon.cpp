#include <array>
#include <gtest/gtest.h>

#include <transformers-lite/core/ops.hpp>
#include <transformers-lite/core/tensor.hpp>

using namespace transformers_lite;

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <cmath>
#include <limits>
#include <transformers-lite/core/ops/neon_kernels.hpp>

static_assert(std::is_same_v<CPUKernels<float>, NEONKernels>, "64-bit Arm builds use the NEON kernels");

// ── helpers ──────────────────────────────────────────────────────────────────

// Lengths around the 4-float vector size and the 16 floats of a dot product step. Buffers have exactly this length, so ASan catches a write past the end.
static constexpr std::array<size_t, 16> LENGTHS = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 23, 31, 32, 33, 100};

static std::vector<float> wave(size_t len, float step) {
    std::vector<float> values(len);
    for (size_t i = 0; i < len; ++i) {
        values[i] = (5.f * std::sin(step * static_cast<float>(i + 1))) + 0.01f;
    }
    return values;
}

static float expOne(float x) {
    std::array<float, 4> out{};
    vst1q_f32(out.data(), NEONKernels::exp(vdupq_n_f32(x)));
    return out[0];
}

// ── exp, silu, softmax ────────────────────────────────────────────────────────

TEST(ExpNEON, MatchesStdExp) {
    for (float x = -87.f; x < 88.7f; x += 0.00371f) {
        const double expected = std::exp(static_cast<double>(x));
        ASSERT_NEAR(expOne(x), expected, 3e-7 * expected) << x;
    }
    EXPECT_EQ(expOne(0.f), 1.f);
}

TEST(ExpNEON, HandlesExtremeValues) {
    const float inf = std::numeric_limits<float>::infinity();
    EXPECT_EQ(expOne(inf), inf);
    EXPECT_EQ(expOne(1000.f), inf);
    EXPECT_EQ(expOne(-inf), 0.f);
    EXPECT_EQ(expOne(-1000.f), 0.f);
    EXPECT_TRUE(std::isnan(expOne(std::nanf(""))));
    EXPECT_NEAR(expOne(-95.f), std::exp(-95.f), 3e-45f); // subnormal
}

TEST(SiluNEON, MatchesScalarReference) {
    for (const size_t len : LENGTHS) {
        const auto x = wave(len, 0.7f);
        std::vector<float> out(len);
        Ops<CPU, float>::silu(out.data(), x.data(), len);
        for (size_t i = 0; i < len; ++i) {
            ASSERT_NEAR(out[i], x[i] / (1.f + std::exp(-x[i])), 1e-6f) << len << " " << i;
        }
    }
}

TEST(SoftmaxNEON, MatchesScalarReference) {
    for (const size_t len : LENGTHS) {
        const auto x = wave(len, 0.7f);
        auto out = x;
        Ops<CPU, float>::softmax(out.data(), len);
        double sum = 0;
        for (const float value : x) {
            sum += std::exp(static_cast<double>(value));
        }
        for (size_t i = 0; i < len; ++i) {
            ASSERT_NEAR(out[i], std::exp(static_cast<double>(x[i])) / sum, 1e-6) << len << " " << i;
        }
    }
}

// ── arithmetic kernels ────────────────────────────────────────────────────────

TEST(ArithmeticNEON, MatchesScalarReference) {
    using O = Ops<CPU, float>;
    for (const size_t len : LENGTHS) {
        const auto a = wave(len, 0.7f);
        const auto b = wave(len, 1.3f);
        const auto check = [&](const char *name, auto kernel, auto expected) {
            std::vector<float> out = b;
            kernel(out.data());
            for (size_t i = 0; i < len; ++i) {
                ASSERT_NEAR(out[i], expected(i), 1e-5f * (1.f + std::abs(expected(i)))) << name << " " << len << " " << i;
            }
        };
        check("add", [&](float *out) { O::add(out, a.data(), b.data(), len); }, [&](size_t i) { return a[i] + b[i]; });
        check("sub", [&](float *out) { O::sub(out, a.data(), b.data(), len); }, [&](size_t i) { return a[i] - b[i]; });
        check("mul", [&](float *out) { O::mul(out, a.data(), b.data(), len); }, [&](size_t i) { return a[i] * b[i]; });
        check("div", [&](float *out) { O::div(out, a.data(), b.data(), len); }, [&](size_t i) { return a[i] / b[i]; });
        check("scale", [&](float *out) { O::scale(out, a.data(), 0.3f, len); }, [&](size_t i) { return a[i] * 0.3f; });
        check("addScaled", [&](float *out) { O::addScaled(out, a.data(), 0.3f, len); }, [&](size_t i) { return b[i] + (a[i] * 0.3f); });

        double dot = 0;
        for (size_t i = 0; i < len; ++i) {
            dot += static_cast<double>(a[i]) * b[i];
        }
        EXPECT_NEAR(O::dot(a.data(), b.data(), len), dot, 1e-3) << len;
    }
}

// ── matrix products ───────────────────────────────────────────────────────────

TEST(MatmulByColumnNEON, IsIdenticalToSingleDotProducts) {
    // Row and column counts around the block size of 4 by 4, and inner sizes around the 4 sums of 4 floats
    for (const size_t inner : {1, 3, 4, 5, 7, 8, 9, 12, 13, 15, 16, 17, 20, 24, 28, 48, 50}) {
        for (size_t rows = 1; rows <= 18; ++rows) {
            for (size_t cols = 1; cols <= 9; ++cols) {
                const auto input = wave(rows * inner, 0.7f);
                const auto other = wave(cols * inner, 1.3f);
                std::vector<float> out(rows * cols);
                Ops<CPU, float>::matmulByColumn(out.data(), input.data(), other.data(), inner, cols, rows);
                for (size_t r = 0; r < rows; ++r) {
                    for (size_t c = 0; c < cols; ++c) {
                        ASSERT_EQ(out[(r * cols) + c], NEONKernels::dot(other.data() + (c * inner), input.data() + (r * inner), inner))
                            << "inner " << inner << ", " << rows << " x " << cols << ", at " << r << " " << c;
                    }
                }
            }
        }
    }
}

// Weights stored as bfloat16 or float16 give exactly the results of the same weights stored as float.
template <class W>
static void expectSameAsFloatWeights() {
    for (const size_t inner : {3, 16, 17, 50}) {
        for (const size_t rows : {1, 5}) {
            const size_t cols = 9;
            const auto input = wave(rows * inner, 0.7f);
            std::vector<W> other(cols * inner);
            std::vector<float> other_float(cols * inner);
            const auto values = wave(cols * inner, 1.3f);
            for (size_t i = 0; i < values.size(); ++i) {
                other[i] = W(values[i]);
                other_float[i] = static_cast<float>(other[i]);
            }
            std::vector<float> out(rows * cols);
            std::vector<float> expected(rows * cols);
            Ops<CPU, float>::matmulByColumn(out.data(), input.data(), other.data(), inner, cols, rows);
            Ops<CPU, float>::matmulByColumn(expected.data(), input.data(), other_float.data(), inner, cols, rows);
            EXPECT_EQ(out, expected) << "inner " << inner << ", rows " << rows;
        }
    }
}

TEST(MatmulByColumnNEON, BFloat16WeightsMatchFloat) {
    expectSameAsFloatWeights<bfloat16>();
}
TEST(MatmulByColumnNEON, Float16WeightsMatchFloat) {
    expectSameAsFloatWeights<float16>();
}

TEST(DotEachNEON, IsIdenticalToSingleDotProducts) {
    using O = Ops<CPU, float>;
    const size_t count = 9;
    for (const size_t len : {1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 48, 64, 65}) {
        std::vector<float> rows(count * len);
        std::vector<float> vec(len);
        std::vector<float> dots(count);
        for (size_t i = 0; i < rows.size(); ++i) {
            rows[i] = std::sin(0.7f * static_cast<float>(i));
        }
        for (size_t i = 0; i < len; ++i) {
            vec[i] = std::cos(1.3f * static_cast<float>(i));
        }
        O::dotEach(dots.data(), vec.data(), rows.data(), len, len, count);
        for (size_t r = 0; r < count; ++r) {
            EXPECT_EQ(dots[r], O::dot(rows.data() + (r * len), vec.data(), len)) << "len " << len << ", row " << r;
        }
    }
}

TEST(WeightedSumNEON, MatchesScalarReference) {
    // Lengths up to past two blocks of 24 floats, and row counts around the 4 sums per output
    for (const size_t len : {1, 3, 4, 5, 23, 24, 25, 48, 64, 65}) {
        for (const size_t count : {1, 3, 4, 5, 9}) {
            const size_t stride = len + 3;
            const auto rows = wave(count * stride, 0.7f);
            const auto weights = wave(count, 1.3f);
            std::vector<float> out(len);
            Ops<CPU, float>::weightedSum(out.data(), weights.data(), rows.data(), stride, len, count);
            for (size_t i = 0; i < len; ++i) {
                double expected = 0;
                for (size_t r = 0; r < count; ++r) {
                    expected += static_cast<double>(weights[r]) * rows[(r * stride) + i];
                }
                ASSERT_NEAR(out[i], expected, 1e-4 * (1 + std::abs(expected))) << "len " << len << ", count " << count << ", at " << i;
            }
        }
    }
}

#endif // __aarch64__ && __ARM_NEON
