#include <array>
#include <gtest/gtest.h>

#include <transformers-lite/core/ops.hpp>
#include <transformers-lite/core/tensor.hpp>

using namespace transformers_lite;

#if defined(__AVX2__) && defined(__FMA__) && !defined(__AVX2F__)
#include <cmath>
#include <limits>
#include <transformers-lite/core/ops/avx2_kernels.hpp>

// ── helpers ──────────────────────────────────────────────────────────────────

// Lengths around the 8-float vector size and the 16 floats of a dot product step. Buffers have exactly this length, so ASan catches a write past the end.
static constexpr std::array<size_t, 12> LENGTHS = {1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 100};

static std::vector<float> wave(size_t len, float step) {
    std::vector<float> values(len);
    for (size_t i = 0; i < len; ++i) {
        values[i] = (5.f * std::sin(step * static_cast<float>(i + 1))) + 0.01f;
    }
    return values;
}

static float expOne(float x) {
    std::array<float, 8> out{};
    _mm256_storeu_ps(out.data(), AVX2Kernels::exp(_mm256_set1_ps(x)));
    return out[0];
}

// ── exp, silu, softmax ────────────────────────────────────────────────────────

TEST(ExpAVX2, MatchesStdExp) {
    for (float x = -87.f; x < 88.7f; x += 0.00371f) {
        const double expected = std::exp(static_cast<double>(x));
        ASSERT_NEAR(expOne(x), expected, 3e-7 * expected) << x;
    }
    EXPECT_EQ(expOne(0.f), 1.f);
}

TEST(ExpAVX2, HandlesExtremeValues) {
    const float inf = std::numeric_limits<float>::infinity();
    EXPECT_EQ(expOne(inf), inf);
    EXPECT_EQ(expOne(1000.f), inf);
    EXPECT_EQ(expOne(-inf), 0.f);
    EXPECT_EQ(expOne(-1000.f), 0.f);
    EXPECT_TRUE(std::isnan(expOne(std::nanf(""))));
    EXPECT_NEAR(expOne(-95.f), std::exp(-95.f), 3e-45f); // subnormal
}

TEST(SiluAVX2, MatchesScalarReference) {
    for (const size_t len : LENGTHS) {
        const auto x = wave(len, 0.7f);
        std::vector<float> out(len);
        Ops<CPU, float>::silu(out.data(), x.data(), len);
        for (size_t i = 0; i < len; ++i) {
            ASSERT_NEAR(out[i], x[i] / (1.f + std::exp(-x[i])), 1e-6f) << len << " " << i;
        }
    }
}

TEST(SoftmaxAVX2, MatchesScalarReference) {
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

TEST(ArithmeticAVX2, MatchesScalarReference) {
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

TEST(MatmulByColumnAVX2, IsIdenticalToSingleDotProducts) {
    // Row and column counts around the block size of 4 by 3, and the 8 rows from which blocks are used
    for (const size_t inner : {1, 7, 8, 9, 15, 16, 17, 48, 50}) {
        for (size_t rows = 1; rows <= 18; ++rows) {
            for (size_t cols = 1; cols <= 9; ++cols) {
                const auto input = wave(rows * inner, 0.7f);
                const auto other = wave(cols * inner, 1.3f);
                std::vector<float> out(rows * cols);
                Ops<CPU, float>::matmulByColumn(out.data(), input.data(), other.data(), inner, cols, rows);
                for (size_t r = 0; r < rows; ++r) {
                    for (size_t c = 0; c < cols; ++c) {
                        ASSERT_EQ(out[(r * cols) + c], AVX2Kernels::dot(other.data() + (c * inner), input.data() + (r * inner), inner))
                            << "inner " << inner << ", " << rows << " x " << cols << ", at " << r << " " << c;
                    }
                }
            }
        }
    }
}

#endif // __AVX2__ && __FMA__ && !__AVX512F__
