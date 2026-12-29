#include <array>
#include <gtest/gtest.h>

#include <algorithm>
#include <transformers-lite/core/ops.hpp>
#include <transformers-lite/core/tensor.hpp>

using namespace transformers_lite;

#ifdef __AVX512F__
#include <cmath>
#include <limits>
#include <transformers-lite/core/ops/avx512_kernels.hpp>

// ── helpers ──────────────────────────────────────────────────────────────────

static void refScaledDotProductAttention(float *out, const float *q, const float *keyCache, const float *valCache, float *attBuf, int pos, size_t numHeads,
                                         size_t numKvHeads, size_t headDim, size_t kvDim, size_t seqLen) {
    const size_t kv_mul = numHeads / numKvHeads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(headDim));
    for (size_t h = 0; h < numHeads; h++) {
        const float *q_h = q + (h * headDim);
        float *att_h = attBuf + (h * seqLen);
        const size_t kv_off = (h / kv_mul) * headDim;

        for (size_t t = 0; t <= static_cast<size_t>(pos); t++) {
            float dot = 0.f;
            for (size_t i = 0; i < headDim; i++) {
                dot += q_h[i] * keyCache[(t * kvDim) + kv_off + i];
            }
            att_h[t] = dot * scale;
        }

        const size_t n = static_cast<size_t>(pos) + 1;
        float max_val = att_h[0];
        for (size_t i = 1; i < n; i++) {
            max_val = std::max(att_h[i], max_val);
        }
        float sum = 0.f;
        for (size_t i = 0; i < n; i++) {
            att_h[i] = std::exp(att_h[i] - max_val);
            sum += att_h[i];
        }
        for (size_t i = 0; i < n; i++) {
            att_h[i] /= sum;
        }

        float *out_h = out + (h * headDim);
        for (size_t i = 0; i < headDim; i++) {
            out_h[i] = 0.f;
        }
        for (size_t t = 0; t <= static_cast<size_t>(pos); t++) {
            const float *v_t = valCache + (t * kvDim) + kv_off;
            for (size_t i = 0; i < headDim; i++) {
                out_h[i] += att_h[t] * v_t[i];
            }
        }
    }
}

// Configuration: head_dim=32 (2 AVX512 registers), num_heads=2, num_kv_heads=2
static constexpr size_t HEAD_SIZE = 32;
static constexpr size_t N_HEADS = 2;
static constexpr size_t KV_HEADS = 2;
static constexpr size_t KV_DIM = N_HEADS * HEAD_SIZE; // MHA: num_kv_heads == num_heads
static constexpr size_t SEQ_LEN = 64;

// Call the op on (seq_len, kv_dim) caches, the way the MultiheadAttention layer does.
static void runAttention(std::vector<float> &out, std::vector<float> &q, std::vector<float> &keyCache, std::vector<float> &valCache, size_t pos,
                         size_t numHeads, size_t numKvHeads, size_t headDim) {
    using View = TensorView<float>;
    const auto split = [&](std::vector<float> &cache) {
        return Tensor<CPU, float>(View(cache.data(), Shape(SEQ_LEN, numKvHeads, headDim)).transpose(0, 1).narrow(1, 0, pos + 1));
    };
    Tensor<CPU, float> att(Shape(numHeads, SEQ_LEN));
    Tensor<CPU, float> result(View(out.data(), Shape(numHeads, 1, headDim)));
    result = scaledDotProductAttention(Tensor<CPU, float>(View(q.data(), Shape(numHeads, 1, headDim))), split(keyCache), split(valCache), att);
}

// Lengths around the 16-float vector size. Buffers have exactly this length, so ASan catches a write past the end.
static constexpr std::array<size_t, 9> LENGTHS = {1, 2, 15, 16, 17, 31, 32, 33, 100};

static std::vector<float> wave(size_t len, float step) {
    std::vector<float> values(len);
    for (size_t i = 0; i < len; ++i) {
        values[i] = (5.f * std::sin(step * static_cast<float>(i + 1))) + 0.01f;
    }
    return values;
}

static float expOne(float x) {
    // On the heap, because with ASan GCC doesn't align a stack array as much as its own code expects.
    std::vector<float> out(16);
    _mm512_storeu_ps(out.data(), AVX512Kernels::exp(_mm512_set1_ps(x)));
    return out[0];
}

// ── exp, silu, softmax ────────────────────────────────────────────────────────

TEST(ExpAVX512, MatchesStdExp) {
    for (float x = -87.f; x < 88.7f; x += 0.00371f) {
        const double expected = std::exp(static_cast<double>(x));
        ASSERT_NEAR(expOne(x), expected, 3e-7 * expected) << x;
    }
    EXPECT_EQ(expOne(0.f), 1.f);
}

TEST(ExpAVX512, HandlesExtremeValues) {
    const float inf = std::numeric_limits<float>::infinity();
    EXPECT_EQ(expOne(inf), inf);
    EXPECT_EQ(expOne(1000.f), inf);
    EXPECT_EQ(expOne(-inf), 0.f);
    EXPECT_EQ(expOne(-1000.f), 0.f);
    EXPECT_TRUE(std::isnan(expOne(std::nanf(""))));
    EXPECT_NEAR(expOne(-95.f), std::exp(-95.f), 3e-45f); // subnormal
}

TEST(SiluAVX512, MatchesScalarReference) {
    for (const size_t len : LENGTHS) {
        const auto x = wave(len, 0.7f);
        std::vector<float> out(len);
        Ops<CPU, float>::silu(out.data(), x.data(), len);
        for (size_t i = 0; i < len; ++i) {
            ASSERT_NEAR(out[i], x[i] / (1.f + std::exp(-x[i])), 1e-6f) << len << " " << i;
        }
    }
}

TEST(SoftmaxAVX512, MatchesScalarReference) {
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

TEST(ArithmeticAVX512, MatchesScalarReference) {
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

TEST(MatmulByColumnAVX512, IsIdenticalToSingleDotProducts) {
    // Row and column counts around the block size of 6 by 4
    for (const size_t inner : {1, 15, 16, 17, 48, 50}) {
        for (size_t rows = 1; rows <= 18; ++rows) {
            for (size_t cols = 1; cols <= 9; ++cols) {
                const auto input = wave(rows * inner, 0.7f);
                const auto other = wave(cols * inner, 1.3f);
                std::vector<float> out(rows * cols);
                Ops<CPU, float>::matmulByColumn(out.data(), input.data(), other.data(), inner, cols, rows);
                for (size_t r = 0; r < rows; ++r) {
                    for (size_t c = 0; c < cols; ++c) {
                        ASSERT_EQ(out[(r * cols) + c], AVX512Kernels::dot(other.data() + (c * inner), input.data() + (r * inner), inner))
                            << "inner " << inner << ", " << rows << " x " << cols << ", at " << r << " " << c;
                    }
                }
            }
        }
    }
}

TEST(DotEachAVX512, IsIdenticalToSingleDotProducts) {
    using O = Ops<CPU, float>;
    const size_t count = 9;
    for (const size_t len : {1, 7, 8, 9, 15, 16, 17, 48, 65}) {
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

// ── attention ─────────────────────────────────────────────────────────────────────

TEST(ScaledDotProductAttentionAVX512, ZeroQKGivesUniformAttentionOverV) {
    // q=0, k=0 => all scores=0 => softmax=[1/(pos+1), ...] => output = mean of v rows
    const size_t pos = 3;
    std::vector<float> q(N_HEADS * HEAD_SIZE, 0.f);
    std::vector<float> key_cache(SEQ_LEN * KV_DIM, 0.f);
    std::vector<float> val_cache(SEQ_LEN * KV_DIM, 0.f);
    std::vector<float> out(N_HEADS * HEAD_SIZE, 0.f);

    // Fill v rows 0..pos with constant values per row: row t = (t+1)
    for (size_t t = 0; t <= pos; t++) {
        for (size_t i = 0; i < KV_DIM; i++) {
            val_cache[(t * KV_DIM) + i] = static_cast<float>(t + 1);
        }
    }

    runAttention(out, q, key_cache, val_cache, pos, N_HEADS, KV_HEADS, HEAD_SIZE);

    // Uniform attention: output = mean(1, 2, 3, 4) = 2.5
    const float expected = (1.f + 2.f + 3.f + 4.f) / 4.f;
    for (size_t i = 0; i < N_HEADS * HEAD_SIZE; i++) {
        EXPECT_NEAR(out[i], expected, 1e-4f);
    }
}

TEST(ScaledDotProductAttentionAVX512, MatchesScalarReference) {
    // Random-ish inputs; verify AVX512 output matches scalar to float tolerance
    const size_t pos = 7;
    std::vector<float> q(N_HEADS * HEAD_SIZE);
    std::vector<float> key_cache(SEQ_LEN * KV_DIM);
    std::vector<float> val_cache(SEQ_LEN * KV_DIM);
    std::vector<float> att_ref(N_HEADS * SEQ_LEN, 0.f);
    std::vector<float> out_avx(N_HEADS * HEAD_SIZE, 0.f);
    std::vector<float> out_ref(N_HEADS * HEAD_SIZE, 0.f);

    for (size_t i = 0; i < q.size(); i++) {
        q[i] = static_cast<float>(i % 7) - 3.f;
    }
    for (size_t i = 0; i < key_cache.size(); i++) {
        key_cache[i] = static_cast<float>(i % 5) - 2.f;
    }
    for (size_t i = 0; i < val_cache.size(); i++) {
        val_cache[i] = static_cast<float>(i % 3) - 1.f;
    }

    runAttention(out_avx, q, key_cache, val_cache, pos, N_HEADS, KV_HEADS, HEAD_SIZE);
    refScaledDotProductAttention(out_ref.data(), q.data(), key_cache.data(), val_cache.data(), att_ref.data(), static_cast<int>(pos), N_HEADS, KV_HEADS,
                                 HEAD_SIZE, KV_DIM, SEQ_LEN);

    for (size_t i = 0; i < out_avx.size(); i++) {
        EXPECT_NEAR(out_avx[i], out_ref[i], 1e-4f) << "mismatch at index " << i;
    }
}

TEST(ScaledDotProductAttentionAVX512, GQAHalvedKVHeads) {
    // num_kv_heads = num_heads/2 — two query heads share one KV head
    const size_t num_heads = 4;
    const size_t num_kv_heads = 2;
    const size_t kv_dim = num_kv_heads * HEAD_SIZE;
    const size_t pos = 3;

    std::vector<float> q(num_heads * HEAD_SIZE);
    std::vector<float> key_cache(SEQ_LEN * kv_dim);
    std::vector<float> val_cache(SEQ_LEN * kv_dim);
    std::vector<float> att_ref(num_heads * SEQ_LEN, 0.f);
    std::vector<float> out_avx(num_heads * HEAD_SIZE, 0.f);
    std::vector<float> out_ref(num_heads * HEAD_SIZE, 0.f);

    for (size_t i = 0; i < q.size(); i++) {
        q[i] = static_cast<float>(i % 5) - 2.f;
    }
    for (size_t i = 0; i < key_cache.size(); i++) {
        key_cache[i] = static_cast<float>(i % 4) - 1.f;
    }
    for (size_t i = 0; i < val_cache.size(); i++) {
        val_cache[i] = static_cast<float>(i % 3);
    }

    runAttention(out_avx, q, key_cache, val_cache, pos, num_heads, num_kv_heads, HEAD_SIZE);
    refScaledDotProductAttention(out_ref.data(), q.data(), key_cache.data(), val_cache.data(), att_ref.data(), static_cast<int>(pos), num_heads, num_kv_heads,
                                 HEAD_SIZE, kv_dim, SEQ_LEN);

    for (size_t i = 0; i < out_avx.size(); i++) {
        EXPECT_NEAR(out_avx[i], out_ref[i], 1e-4f) << "GQA mismatch at index " << i;
    }
}

TEST(ScaledDotProductAttentionAVX512, NonMultipleOf16HeadSize) {
    // head_dim=12 (not a multiple of 16) exercises the scalar tail paths
    const size_t head_dim = 12;
    const size_t num_heads = 2;
    const size_t num_kv_heads = 2;
    const size_t kv_dim = num_kv_heads * head_dim;
    const size_t pos = 5;

    std::vector<float> q(num_heads * head_dim);
    std::vector<float> key_cache(SEQ_LEN * kv_dim);
    std::vector<float> val_cache(SEQ_LEN * kv_dim);
    std::vector<float> att_ref(num_heads * SEQ_LEN, 0.f);
    std::vector<float> out_avx(num_heads * head_dim, 0.f);
    std::vector<float> out_ref(num_heads * head_dim, 0.f);

    for (size_t i = 0; i < q.size(); i++) {
        q[i] = static_cast<float>(i % 5) - 2.f;
    }
    for (size_t i = 0; i < key_cache.size(); i++) {
        key_cache[i] = static_cast<float>(i % 3) - 1.f;
    }
    for (size_t i = 0; i < val_cache.size(); i++) {
        val_cache[i] = static_cast<float>(i % 4) - 2.f;
    }

    runAttention(out_avx, q, key_cache, val_cache, pos, num_heads, num_kv_heads, head_dim);
    refScaledDotProductAttention(out_ref.data(), q.data(), key_cache.data(), val_cache.data(), att_ref.data(), static_cast<int>(pos), num_heads, num_kv_heads,
                                 head_dim, kv_dim, SEQ_LEN);

    for (size_t i = 0; i < out_avx.size(); i++) {
        EXPECT_NEAR(out_avx[i], out_ref[i], 1e-4f) << "tail mismatch at index " << i;
    }
}

#endif // __AVX512F__
