#include <algorithm>
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <utility>

#include <transformers-lite/core/ops.hpp>
#include <transformers-lite/core/tensor.hpp>

using namespace transformers_lite;

// ── helpers ──────────────────────────────────────────────────────────────────

static Tensor<CPU, float> makeTensor(std::initializer_list<float> vals) {
    std::vector<float> v(vals);
    return {Shape(v.size()), v};
}

// ── linear ───────────────────────────────────────────────────────────────────

TEST(LinearCPU, SquareMatrix) {
    // W(2,2) @ x(2) -> out(2)
    // W = [[1,2],[3,4]], x = [1,1] -> out = [3, 7]
    Tensor<CPU, float> w(Shape(2, 2));
    w(0, 0) = 1.f;
    w(0, 1) = 2.f;
    w(1, 0) = 3.f;
    w(1, 1) = 4.f;
    auto x = makeTensor({1.f, 1.f});
    Tensor<CPU, float> out(Shape(2));

    out = linear(x, w);

    EXPECT_FLOAT_EQ(out(0), 3.f);
    EXPECT_FLOAT_EQ(out(1), 7.f);
}

TEST(LinearCPU, RectangularMatrix) {
    // W(2,3) @ x(3) -> out(2)
    // W = [[1,2,3],[4,5,6]], x = [1,1,1] -> out = [6, 15]
    Tensor<CPU, float> w(Shape(2, 3));
    w(0, 0) = 1.f;
    w(0, 1) = 2.f;
    w(0, 2) = 3.f;
    w(1, 0) = 4.f;
    w(1, 1) = 5.f;
    w(1, 2) = 6.f;
    auto x = makeTensor({1.f, 1.f, 1.f});
    Tensor<CPU, float> out(Shape(2));

    out = linear(x, w);

    EXPECT_FLOAT_EQ(out(0), 6.f);
    EXPECT_FLOAT_EQ(out(1), 15.f);
}

TEST(LinearCPU, ZeroVector) {
    Tensor<CPU, float> w(Shape(2, 2));
    w(0, 0) = 1.f;
    w(0, 1) = 2.f;
    w(1, 0) = 3.f;
    w(1, 1) = 4.f;
    auto x = makeTensor({0.f, 0.f});
    Tensor<CPU, float> out(Shape(2));

    out = linear(x, w);

    EXPECT_FLOAT_EQ(out(0), 0.f);
    EXPECT_FLOAT_EQ(out(1), 0.f);
}

TEST(DotCPU, IsCorrectForEveryLength) {
    for (size_t len = 0; len <= 70; ++len) {
        std::vector<float> a(len);
        std::vector<float> b(len);
        float expected = 0.f;
        for (size_t i = 0; i < len; ++i) {
            a[i] = static_cast<float>(i % 7) - 3.f; // small integers, so the result is exact in any order
            b[i] = static_cast<float>(i % 5) + 1.f;
            expected += a[i] * b[i];
        }
        EXPECT_EQ((Ops<CPU, float>::dot(a.data(), b.data(), len)), expected) << len;
        const std::vector<double> c(a.begin(), a.end());
        const std::vector<double> d(b.begin(), b.end());
        EXPECT_EQ((Ops<CPU, double>::dot(c.data(), d.data(), len)), expected) << len;
    }
}

TEST(RowKernelsCPU, DotEachAndWeightedSumAreExactForEveryShape) {
    using O = Ops<CPU, float>;
    for (const size_t len : {1, 7, 8, 9, 15, 16, 17, 24, 25, 48, 63, 64, 65, 130}) {
        for (size_t count = 1; count <= 9; ++count) {
            for (const size_t stride : {len, len + 3}) {
                // Small integers, so the results are exact in any order. No space after the last row, so ASan catches reading past it.
                std::vector<float> rows(((count - 1) * stride) + len);
                std::vector<float> vec(len);
                std::vector<float> weights(count);
                for (size_t i = 0; i < rows.size(); ++i) {
                    rows[i] = static_cast<float>(i % 11) - 5.f;
                }
                for (size_t i = 0; i < len; ++i) {
                    vec[i] = static_cast<float>(i % 7) - 3.f;
                }
                for (size_t r = 0; r < count; ++r) {
                    weights[r] = static_cast<float>(r % 5) - 1.f;
                }

                std::vector<float> dots(count);
                std::vector<float> expected_dots(count, 0.f);
                std::vector<float> sum(len, 99.f);
                std::vector<float> expected_sum(len, 0.f);
                for (size_t r = 0; r < count; ++r) {
                    for (size_t i = 0; i < len; ++i) {
                        expected_dots[r] += vec[i] * rows[(r * stride) + i];
                        expected_sum[i] += weights[r] * rows[(r * stride) + i];
                    }
                }
                O::dotEach(dots.data(), vec.data(), rows.data(), stride, len, count);
                O::weightedSum(sum.data(), weights.data(), rows.data(), stride, len, count);
                EXPECT_EQ(dots, expected_dots) << "len " << len << ", count " << count << ", stride " << stride;
                EXPECT_EQ(sum, expected_sum) << "len " << len << ", count " << count << ", stride " << stride;
            }
        }
    }
}

TEST(SiluCPU, SplittingAcrossThreadsDoesNotChangeResults) {
    using O = Ops<CPU, float>;
    // Around one chunk of 1024 and the 8 chunks from which threads are used
    for (const size_t len : {0, 1, 1023, 1024, 1025, 8191, 8192, 8193, 20001}) {
        std::vector<float> x(len);
        std::vector<float> expected(len);
        std::vector<float> out(len);
        for (size_t i = 0; i < len; ++i) {
            x[i] = 8.f * std::sin(0.37f * static_cast<float>(i));
            O::silu(&expected[i], &x[i], 1);
        }
        O::silu(out.data(), x.data(), len);
        EXPECT_EQ(out, expected) << len;
        O::silu(x.data(), x.data(), len); // in place, as in FeedForward
        EXPECT_EQ(x, expected) << len;
    }
}

// ── matmul ───────────────────────────────────────────────────────────────────

TEST(MatmulCPU, MultipliesByColumnsOfOther) {
    const auto x = makeTensor({1.f, 1.f});
    std::vector<float> values{1.f, 2.f, 3.f, 4.f};
    const Tensor<CPU, float> w(Shape(2, 2), values);
    Tensor<CPU, float> out;
    out = matmul(x, w);
    EXPECT_EQ(std::vector<float>(out.data(), out.data() + 2), (std::vector<float>{4.f, 6.f}));
    out = linear(x, w); // multiplies by the rows instead
    EXPECT_EQ(std::vector<float>(out.data(), out.data() + 2), (std::vector<float>{3.f, 7.f}));
}

TEST(MatmulCPU, MatchesReferenceForEveryLayout) {
    constexpr size_t rows = 3;
    constexpr size_t inner = 18;
    constexpr size_t cols = 20; // longer than one AVX-512 vector, plus a tail
    auto numbered = [](const Shape &shape) {
        Tensor<CPU, float> t(shape);
        for (size_t i = 0; i < t.size(); ++i) {
            t[i] = static_cast<float>((i * 7) % 11) - 5.f; // small integers, so the results are exact
        }
        return t;
    };
    const auto input = numbered(Shape(rows, inner));
    const auto packed = numbered(Shape(inner, cols));
    const auto flipped = numbered(Shape(cols, inner));
    const std::array<Tensor<CPU, float>, 2> others = {packed.view(packed.shape()), flipped.transpose(0, 1)};
    ASSERT_FALSE(TensorView<float>(flipped.transpose(0, 1)).isContiguous());
    for (const auto &other : others) {
        Tensor<CPU, float> out;
        out = matmul(input, other);
        ASSERT_EQ(out.shape(), Shape(rows, cols));
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                float expected = 0.f;
                for (size_t i = 0; i < inner; ++i) {
                    expected += input(r, i) * other(i, c);
                }
                ASSERT_EQ(out(r, c), expected) << r << " " << c;
            }
        }
    }
}

TEST(MatmulCPU, RejectsBadShapesAndLayouts) {
    const Tensor<CPU, float> x(Shape(3));
    const Tensor<CPU, float> w(Shape(4, 3));
    EXPECT_NO_THROW((void)linear(x, w));
    EXPECT_THROW((void)matmul(x, w), std::invalid_argument);
    EXPECT_NO_THROW((void)matmul(x, Tensor<CPU, float>(w.transpose(0, 1))));
    EXPECT_THROW((void)matmul(x, x), std::invalid_argument);
    const Tensor<CPU, float> wide(Shape(3, 5));
    const Tensor<CPU, float> gaps(wide.narrow(1, 0, 4)); // (3, 4), part of a wider matrix
    EXPECT_THROW((void)matmul(x, gaps), std::invalid_argument);
}

// ── add ───────────────────────────────────────────────────────────────────────

TEST(AddCPU, ElementWise) {
    auto a = makeTensor({1.f, 2.f, 3.f});
    auto b = makeTensor({4.f, 5.f, 6.f});
    Tensor<CPU, float> result(Shape(3));

    result = a + b;

    EXPECT_FLOAT_EQ(result(0), 5.f);
    EXPECT_FLOAT_EQ(result(1), 7.f);
    EXPECT_FLOAT_EQ(result(2), 9.f);
}

TEST(AddCPU, ZeroTensor) {
    auto a = makeTensor({1.f, 2.f, 3.f});
    auto b = makeTensor({0.f, 0.f, 0.f});
    Tensor<CPU, float> result(Shape(3));

    result = a + b;

    EXPECT_FLOAT_EQ(result(0), 1.f);
    EXPECT_FLOAT_EQ(result(1), 2.f);
    EXPECT_FLOAT_EQ(result(2), 3.f);
}

// ── hadamard_prod ─────────────────────────────────────────────────────────────

TEST(HadamardProdCPU, ElementWise) {
    auto a = makeTensor({1.f, 2.f, 3.f});
    auto b = makeTensor({4.f, 5.f, 6.f});
    Tensor<CPU, float> result(Shape(3));

    result = a * b;

    EXPECT_FLOAT_EQ(result(0), 4.f);
    EXPECT_FLOAT_EQ(result(1), 10.f);
    EXPECT_FLOAT_EQ(result(2), 18.f);
}

TEST(HadamardProdCPU, WithZero) {
    auto a = makeTensor({1.f, 2.f, 3.f});
    auto b = makeTensor({0.f, 0.f, 0.f});
    Tensor<CPU, float> result(Shape(3));

    result = a * b;

    EXPECT_FLOAT_EQ(result(0), 0.f);
    EXPECT_FLOAT_EQ(result(1), 0.f);
    EXPECT_FLOAT_EQ(result(2), 0.f);
}

// ── elementwise shapes ───────────────────────────────────────────────────────

TEST(ElementwiseCPU, RejectsDifferentShapes) {
    const Tensor<CPU, float> a(Shape(2, 3));
    // Smaller, larger, broadcastable, and two with the same number of elements.
    for (const Shape &shape : {Shape(2, 2), Shape(3, 3), Shape(3), Shape(3, 2), Shape(6)}) {
        const Tensor<CPU, float> b(shape);
        EXPECT_THROW((void)(a + b), std::invalid_argument) << shape;
        EXPECT_THROW((void)(a - b), std::invalid_argument) << shape;
        EXPECT_THROW((void)(a * b), std::invalid_argument) << shape;
        EXPECT_THROW((void)(a / b), std::invalid_argument) << shape;
    }
    EXPECT_NO_THROW((void)(a + a));
}

// ── silu ─────────────────────────────────────────────────────────────────────

TEST(SiluCPU, ZeroIsZero) {
    auto x = makeTensor({0.f});
    x = silu(x);
    EXPECT_FLOAT_EQ(x[0], 0.f);
}

TEST(SiluCPU, PositiveInput) {
    // silu(1) = 1 * sigmoid(1) = 1 / (1 + exp(-1))
    auto x = makeTensor({1.f});
    x = silu(x);
    EXPECT_NEAR(x[0], 1.f / (1.f + std::exp(-1.f)), 1e-6f);
}

TEST(SiluCPU, NegativeInput) {
    // silu(-1) = -1 * sigmoid(-1)
    auto x = makeTensor({-1.f});
    x = silu(x);
    EXPECT_NEAR(x[0], -1.f / (1.f + std::exp(1.f)), 1e-6f);
}

TEST(SiluCPU, MultiElement) {
    auto x = makeTensor({0.f, 1.f, -1.f, 2.f});
    x = silu(x);
    EXPECT_NEAR(x[0], 0.f, 1e-6f);
    EXPECT_NEAR(x[1], 1.f / (1.f + std::exp(-1.f)), 1e-6f);
    EXPECT_NEAR(x[2], -1.f / (1.f + std::exp(1.f)), 1e-6f);
    EXPECT_NEAR(x[3], 2.f / (1.f + std::exp(-2.f)), 1e-6f);
}

// ── rope ─────────────────────────────────────────────────────────────────────

TEST(RopeCPU, ZeroPosIsIdentity) {
    // At pos=0: theta=0 -> cos=1, sin=0 -> rotation is identity
    auto q = makeTensor({1.f, 2.f, 3.f, 4.f});
    auto k = makeTensor({5.f, 6.f, 7.f, 8.f});
    q = rope(q, k, 0, 2);
    EXPECT_NEAR(q[0], 1.f, 1e-6f);
    EXPECT_NEAR(q[1], 2.f, 1e-6f);
    EXPECT_NEAR(q[2], 3.f, 1e-6f);
    EXPECT_NEAR(q[3], 4.f, 1e-6f);
    EXPECT_NEAR(k[0], 5.f, 1e-6f);
    EXPECT_NEAR(k[1], 6.f, 1e-6f);
}

TEST(RopeCPU, MatchesScalarReference) {
    // Reference: apply rotation manually for pos=3, head_dim=4
    const int pos = 3;
    const size_t head_dim = 4;
    auto q = makeTensor({1.f, 0.f, 0.f, 1.f});
    auto k = makeTensor({1.f, 0.f, 0.f, 1.f});

    auto ref_rotate = [&](float v0, float v1, size_t index) -> std::pair<float, float> {
        float freq = 1.f / std::pow(10000.f, static_cast<float>(index) / static_cast<float>(head_dim));
        float theta = pos * freq;
        return {(v0 * std::cos(theta)) - (v1 * std::sin(theta)), (v0 * std::sin(theta)) + (v1 * std::cos(theta))};
    };

    auto [q0, q1] = ref_rotate(1.f, 0.f, 0);
    auto [q2, q3] = ref_rotate(0.f, 1.f, 2);
    auto [k0, k1] = ref_rotate(1.f, 0.f, 0);

    q = rope(q, k, pos, head_dim);

    EXPECT_NEAR(q[0], q0, 1e-5f);
    EXPECT_NEAR(q[1], q1, 1e-5f);
    EXPECT_NEAR(q[2], q2, 1e-5f);
    EXPECT_NEAR(q[3], q3, 1e-5f);
    EXPECT_NEAR(k[0], k0, 1e-5f);
    EXPECT_NEAR(k[1], k1, 1e-5f);
}

TEST(RopeCPU, EveryHeadIsRotatedTheSame) {
    // 3 query heads and 2 key heads, all holding the same values
    auto q = makeTensor({1.f, 2.f, 3.f, 4.f, 1.f, 2.f, 3.f, 4.f, 1.f, 2.f, 3.f, 4.f});
    auto k = makeTensor({1.f, 2.f, 3.f, 4.f, 1.f, 2.f, 3.f, 4.f});
    auto one_q = makeTensor({1.f, 2.f, 3.f, 4.f});
    auto one_k = makeTensor({1.f, 2.f, 3.f, 4.f});
    q = rope(q, k, 5, 4);
    one_q = rope(one_q, one_k, 5, 4);
    EXPECT_NE(one_q[0], 1.f);
    for (size_t i = 0; i < q.size(); ++i) {
        EXPECT_EQ(q[i], one_q[i % 4]) << i;
    }
    for (size_t i = 0; i < k.size(); ++i) {
        EXPECT_EQ(k[i], one_q[i % 4]) << i;
    }
}

TEST(RopeCPU, KRotatedAsKVDimSideEffect) {
    // k is rotated in-place as a side effect; original q tensor also picks up the rotation
    const int pos = 1;
    const size_t head_dim = 2;
    auto q = makeTensor({1.f, 0.f});
    auto k = makeTensor({0.f, 1.f});

    float freq = 1.f / std::pow(10000.f, 0.f / 2.f); // index=0
    float theta = pos * freq;                        // = 1.0
    float expected_k0 = (0.f * std::cos(theta)) - (1.f * std::sin(theta));
    float expected_k1 = (0.f * std::sin(theta)) + (1.f * std::cos(theta));

    q = rope(q, k, pos, head_dim);

    EXPECT_NEAR(k[0], expected_k0, 1e-5f);
    EXPECT_NEAR(k[1], expected_k1, 1e-5f);
}

// ── scaledDotProductAttention ────────────────────────────────────────────────

static Tensor<CPU, float> makeWave(const Shape &shape, float step) {
    Tensor<CPU, float> t(shape);
    for (size_t i = 0; i < t.size(); ++i) {
        t[i] = std::sin(step * static_cast<float>(i + 1));
    }
    return t;
}

// Straight from the definition, using only element access.
static Tensor<CPU, float> refAttention(const Tensor<CPU, float> &q, const Tensor<CPU, float> &k, const Tensor<CPU, float> &v, bool causal) {
    const size_t heads = q.shape()[0];
    const size_t queries = q.shape()[1];
    const size_t size = q.shape()[2];
    const size_t keys = k.shape()[1];
    Tensor<CPU, float> out(q.shape());
    for (size_t h = 0; h < heads; ++h) {
        const size_t kv = h * k.shape()[0] / heads;
        for (size_t i = 0; i < queries; ++i) {
            std::vector<double> weight(causal ? std::min(i + 1, keys) : keys);
            double sum = 0;
            for (size_t t = 0; t < weight.size(); ++t) {
                double score = 0;
                for (size_t e = 0; e < size; ++e) {
                    score += static_cast<double>(q(h, i, e)) * k(kv, t, e);
                }
                weight[t] = std::exp(score / std::sqrt(static_cast<double>(size)));
                sum += weight[t];
            }
            for (size_t e = 0; e < size; ++e) {
                double result = 0;
                for (size_t t = 0; t < weight.size(); ++t) {
                    result += weight[t] / sum * v(kv, t, e);
                }
                out(h, i, e) = static_cast<float>(result);
            }
        }
    }
    return out;
}

TEST(ScaledDotProductAttentionCPU, MatchesReferenceForPackedAndStridedInputs) {
    constexpr size_t heads = 4;
    for (const size_t size : {1, 6, 16, 35}) {
        for (const size_t numKvHeads : {1, 2, 4}) {
            for (const auto &[queries, keys] : {std::pair<size_t, size_t>{1, 1}, {1, 20}, {5, 5}, {3, 20}, {20, 3}}) {
                // (seq, heads, size) in memory, seen as (heads, seq, size); one spare row must stay unused
                auto qSeq = makeWave(Shape(queries, heads, size), 0.7f);
                auto kSeq = makeWave(Shape(keys + 1, numKvHeads, size), 1.3f);
                auto vSeq = makeWave(Shape(keys + 1, numKvHeads, size), 2.1f);
                const Tensor<CPU, float> q(qSeq.transpose(0, 1));
                const Tensor<CPU, float> k(kSeq.transpose(0, 1).narrow(1, 0, keys));
                const Tensor<CPU, float> v(vSeq.transpose(0, 1).narrow(1, 0, keys));
                Tensor<CPU, float> att(Shape(heads, keys));
                for (const bool causal : {false, true}) {
                    const auto expected = refAttention(q, k, v, causal);
                    Tensor<CPU, float> strided;
                    Tensor<CPU, float> packed;
                    strided = scaledDotProductAttention(q, k, v, att, causal);
                    packed = scaledDotProductAttention(q.contiguous(), k.contiguous(), v.contiguous(), att, causal);
                    ASSERT_EQ(strided.shape(), Shape(heads, queries, size));
                    for (size_t i = 0; i < expected.size(); ++i) {
                        ASSERT_NEAR(strided[i], expected[i], 1e-5f) << "size " << size << " numKvHeads " << numKvHeads << " causal " << causal << " at " << i;
                        ASSERT_EQ(strided[i], packed[i]);
                    }
                }
            }
        }
    }
}

TEST(ScaledDotProductAttentionCPU, RejectsBadShapesAndLayouts) {
    const Tensor<CPU, float> q(Shape(4, 1, 8));
    const Tensor<CPU, float> kv(Shape(2, 5, 8));
    Tensor<CPU, float> att(Shape(4, 5));
    const auto rejects = [&](const Tensor<CPU, float> &query, const Tensor<CPU, float> &key, const Tensor<CPU, float> &value, Tensor<CPU, float> &buf) {
        EXPECT_THROW((void)scaledDotProductAttention(query, key, value, buf), std::invalid_argument);
    };
    EXPECT_NO_THROW((void)scaledDotProductAttention(q, kv, kv, att));

    const Tensor<CPU, float> flat(Shape(32));
    const Tensor<CPU, float> shortValue(Shape(2, 4, 8));
    const Tensor<CPU, float> smallHead(Shape(2, 5, 4));
    const Tensor<CPU, float> threeHeads(Shape(3, 5, 8));
    const Tensor<CPU, float> empty(Shape(2, 0, 8));
    rejects(flat, kv, kv, att);
    rejects(q, kv, shortValue, att);
    rejects(q, smallHead, smallHead, att);
    rejects(q, threeHeads, threeHeads, att);
    rejects(q, empty, empty, att);

    Tensor<CPU, float> smallBuf(Shape(4, 4));
    Tensor<CPU, float> wideBuf(Shape(5, 4));
    Tensor<CPU, float> stridedBuf(wideBuf.transpose(0, 1));
    rejects(q, kv, kv, smallBuf);
    rejects(q, kv, kv, stridedBuf);

    const Tensor<CPU, float> columns(Shape(2, 8, 5));
    const Tensor<CPU, float> badRows(columns.transpose(1, 2)); // right shape, but rows are not contiguous
    rejects(q, badRows, kv, att);
    rejects(q, kv, badRows, att);
}

// ── Weights of other types ────────────────────────────────────────────────────

// Each type has its own way to load weights, but the results must be exactly those of the same weights stored as float.
template <class W>
static void expectSameAsFloatWeights() {
    // Sizes around those of the SIMD vectors and blocks. The buffers have exactly the needed length, so ASan catches a read past the end.
    for (const size_t inner : {1, 7, 8, 9, 15, 16, 17, 31, 48, 50}) {
        for (const size_t rows : {1, 2, 5, 6, 7, 8, 9, 13}) {
            for (const size_t cols : {1, 3, 4, 5, 7}) {
                std::vector<float> input(rows * inner);
                std::vector<float> rounded(cols * inner);
                std::vector<W> weights(cols * inner);
                for (size_t i = 0; i < input.size(); ++i) {
                    input[i] = std::sin(0.7f * static_cast<float>(i + 1));
                }
                for (size_t i = 0; i < weights.size(); ++i) {
                    weights[i] = static_cast<W>(5.f * std::cos(1.3f * static_cast<float>(i)));
                    rounded[i] = static_cast<float>(weights[i]);
                }
                std::vector<float> actual(rows * cols);
                std::vector<float> expected(rows * cols);
                Ops<CPU, float>::matmulByColumn(actual.data(), input.data(), weights.data(), inner, cols, rows);
                Ops<CPU, float>::matmulByColumn(expected.data(), input.data(), rounded.data(), inner, cols, rows);
                ASSERT_EQ(actual, expected) << "inner " << inner << ", " << rows << " x " << cols;
            }
        }
    }
}

TEST(WeightTypes, MatmulByColumnIsIdenticalToFloatWeights) {
    expectSameAsFloatWeights<bfloat16>();
    expectSameAsFloatWeights<float16>();
}

template <class W>
static void expectSameRmsNormAsFloatWeights() {
    Tensor<CPU, float> input(Shape(3, 17));
    Tensor<CPU, float> rounded(Shape(17));
    Tensor<CPU, W> weights(Shape(17));
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = std::sin(0.7f * static_cast<float>(i + 1));
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = static_cast<W>(1.f + (0.3f * std::cos(1.3f * static_cast<float>(i))));
        rounded[i] = static_cast<float>(weights[i]);
    }
    Tensor<CPU, float> actual;
    Tensor<CPU, float> expected;
    actual = rmsNorm(input, weights);
    expected = rmsNorm(input, rounded);
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(actual[i], expected[i]) << i;
    }
}

TEST(WeightTypes, RmsNormIsIdenticalToFloatWeights) {
    expectSameRmsNormAsFloatWeights<bfloat16>();
    expectSameRmsNormAsFloatWeights<float16>();
}

TEST(LayerNormCPU, MatchesExpectedFor1D2D3D) {
    const float eps = 1e-5F;
    const auto w = makeTensor({1.0F, 2.0F, -1.0F, 0.5F});
    const auto b = makeTensor({0.1F, -0.2F, 0.3F, 0.0F});

    const auto checkRows = [&](const Tensor<CPU, float> &input) {
        Tensor<CPU, float> out;
        out = layerNorm(input, w, b, eps);
        ASSERT_EQ(out.shape(), input.shape());
        const size_t n = w.size();
        for (size_t offset = 0; offset < input.size(); offset += n) {
            double mean = 0.0;
            for (size_t i = 0; i < n; ++i) {
                mean += input.data()[offset + i];
            }
            mean /= static_cast<double>(n);
            double var = 0.0;
            for (size_t i = 0; i < n; ++i) {
                const double diff = input.data()[offset + i] - mean;
                var += diff * diff;
            }
            var /= static_cast<double>(n);
            const double inv_std = 1.0 / std::sqrt(var + eps);
            for (size_t i = 0; i < n; ++i) {
                const double expected = ((input.data()[offset + i] - mean) * inv_std * w.data()[i]) + b.data()[i];
                EXPECT_NEAR(out.data()[offset + i], expected, 1e-5F) << "offset=" << offset << " i=" << i;
            }
        }
    };

    checkRows(makeTensor({1.0F, 2.0F, 3.0F, 4.0F}));
    std::vector<float> vals2d = {1.0F, 3.0F, 5.0F, 7.0F, -2.0F, 0.0F, 2.0F, 4.0F};
    checkRows(Tensor<CPU, float>(Shape(2, 4), vals2d));
    std::vector<float> vals3d = {0.0F, 1.0F, 2.0F, 3.0F, 4.0F, 4.0F, 4.0F, 4.0F,
                                 -1.0F, -3.0F, 5.0F, 7.0F, 0.5F, -0.5F, 1.5F, -1.5F};
    checkRows(Tensor<CPU, float>(Shape(2, 2, 4), vals3d));
}

template <class Weight>
static void expectSameLayerNormAsFloatWeights() {
    std::vector<float> input_vals = {1.0F, 2.0F, 3.0F, 4.0F, -1.0F, 0.5F, 2.0F, 3.5F};
    const Tensor<CPU, float> input(Shape(2, 4), input_vals);
    const auto w_float = makeTensor({1.0F, 0.5F, -1.5F, 2.0F});
    const auto b_float = makeTensor({0.25F, -0.5F, 0.75F, -0.1F});
    Tensor<CPU, Weight> w_low(Shape(4));
    Tensor<CPU, Weight> b_low(Shape(4));
    Tensor<CPU, float> w_rounded(Shape(4));
    Tensor<CPU, float> b_rounded(Shape(4));
    CPU::copy(w_float.data(), w_low.data(), 4);
    CPU::copy(b_float.data(), b_low.data(), 4);
    CPU::copy(w_low.data(), w_rounded.data(), 4);
    CPU::copy(b_low.data(), b_rounded.data(), 4);
    Tensor<CPU, float> actual;
    Tensor<CPU, float> expected;
    actual = layerNorm(input, w_low, b_low);
    expected = layerNorm(input, w_rounded, b_rounded);
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(actual[i], expected[i]) << i;
    }
}

TEST(WeightTypes, LayerNormIsIdenticalToFloatWeights) {
    expectSameLayerNormAsFloatWeights<bfloat16>();
    expectSameLayerNormAsFloatWeights<float16>();
}

TEST(LayerNormCPU, ConstantLargeOffsetNormalizesToBias) {
    constexpr size_t n = 43;
    std::vector<float> vals(n, 1e8F);
    std::vector<float> w_vals(n, 1.0F);
    std::vector<float> b_vals(n, 0.25F);
    const Tensor<CPU, float> input(Shape(n), vals);
    const Tensor<CPU, float> w(Shape(n), w_vals);
    const Tensor<CPU, float> b(Shape(n), b_vals);
    Tensor<CPU, float> out;
    out = layerNorm(input, w, b);
    for (size_t i = 0; i < n; ++i) {
        EXPECT_NEAR(out[i], 0.25F, 1e-6F) << "i=" << i;
    }
}

TEST(RopeFrequencies, MatchHuggingFaceForLlama32) {
    // From transformers' ROPE_INIT_FUNCTIONS["llama3"] with the config of Llama 3.2 1B
    const std::vector<float> expected = {1.0F,
                                         0.663601279F,
                                         0.440366626F,
                                         0.292227834F,
                                         0.193922758F,
                                         0.128687382F,
                                         0.0853971019F,
                                         0.0566696189F,
                                         0.0376060307F,
                                         0.0249554086F,
                                         0.0165604409F,
                                         0.0109895291F,
                                         0.00729266508F,
                                         0.00483942125F,
                                         0.00321144611F,
                                         0.00129054801F,
                                         0.000429556705F,
                                         9.70828623e-05F,
                                         1.94616387e-05F,
                                         1.29147675e-05F,
                                         8.57025589e-06F,
                                         5.68723226e-06F,
                                         3.77405445e-06F,
                                         2.50446715e-06F,
                                         1.66196742e-06F,
                                         1.10288363e-06F,
                                         7.31874934e-07F,
                                         4.85673127e-07F,
                                         3.22293289e-07F,
                                         2.1387423e-07F,
                                         1.41927202e-07F,
                                         9.41830649e-08F};
    const RopeConfig config{.theta = 500000, .scaling = RopeScaling{.factor = 32, .low_freq_factor = 1, .high_freq_factor = 4, .original_seq_len = 8192}};
    const auto frequencies = ropeFrequencies<CPU, float>(64, config);
    ASSERT_EQ(frequencies.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(frequencies[i], expected[i], 1e-6F * expected[i]) << "i = " << i;
    }
}
