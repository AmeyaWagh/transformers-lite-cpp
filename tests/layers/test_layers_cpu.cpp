#include <cmath>
#include <functional>
#include <gtest/gtest.h>
#include <string>

#include <transformers-lite/core/state_dict.hpp>
#include <transformers-lite/core/tensor.hpp>
#include <transformers-lite/layers/transformer.hpp>

using namespace transformers_lite;

static constexpr size_t DIM = 4;
static constexpr size_t N_HEADS = 2;
static constexpr size_t N_KV_HEADS = 2;
static constexpr size_t KV_DIM = 4; // DIM * N_KV_HEADS / N_HEADS
static constexpr size_t HIDDEN_DIM = 8;
static constexpr size_t SEQ_LEN = 8;

// ── Helpers ───────────────────────────────────────────────────────────────────

static void fillRaw(Tensor<CPU, float> &t, float val) {
    for (size_t i = 0; i < t.size(); ++i) {
        t.data()[i] = val;
    }
}

static Tensor<CPU, float> zeros(Shape s) {
    Tensor<CPU, float> t(s);
    fillRaw(t, 0.f);
    return t;
}

static Tensor<CPU, float> filled(Shape s, float val) {
    Tensor<CPU, float> t(s);
    fillRaw(t, val);
    return t;
}

// rows×cols matrix with 1s on the leading diagonal, 0s elsewhere
static Tensor<CPU, float> eye(size_t rows, size_t cols) {
    Tensor<CPU, float> t(Shape(rows, cols));
    fillRaw(t, 0.f);
    size_t diag = std::min(rows, cols);
    for (size_t i = 0; i < diag; ++i) {
        t.data()[(i * cols) + i] = 1.f;
    }
    return t;
}

// ── Linear ────────────────────────────────────────────────────────────────────

TEST(LinearTest, ZeroWeightsGivesZeroOutput) {
    auto w = zeros(Shape(3, DIM));
    Linear<CPU, float> layer(w.shape()[1], w.shape()[0]);
    layer.loadStateDict({{"weight", w}});

    auto x = filled(Shape(DIM), 2.f);
    auto &out = layer.forward(x);

    for (size_t i = 0; i < 3; ++i) {
        EXPECT_FLOAT_EQ(out.data()[i], 0.f);
    }
}

TEST(LinearTest, IdentityWeightsPassthrough) {
    auto w = eye(DIM, DIM);
    Linear<CPU, float> layer(w.shape()[1], w.shape()[0]);
    layer.loadStateDict({{"weight", w}});

    auto x = zeros(Shape(DIM));
    x.data()[0] = 1.f;
    x.data()[1] = 2.f;
    x.data()[2] = 3.f;
    x.data()[3] = 4.f;
    auto &out = layer.forward(x);

    EXPECT_FLOAT_EQ(out.data()[0], 1.f);
    EXPECT_FLOAT_EQ(out.data()[1], 2.f);
    EXPECT_FLOAT_EQ(out.data()[2], 3.f);
    EXPECT_FLOAT_EQ(out.data()[3], 4.f);
}

TEST(LinearTest, ScaledIdentityDoublesOutput) {
    auto w = eye(DIM, DIM);
    for (size_t i = 0; i < DIM; ++i) {
        w.data()[(i * DIM) + i] = 2.f;
    }
    Linear<CPU, float> layer(w.shape()[1], w.shape()[0]);
    layer.loadStateDict({{"weight", w}});

    auto x = zeros(Shape(DIM));
    x.data()[0] = 3.f;
    x.data()[1] = 5.f;
    auto &out = layer.forward(x);

    EXPECT_FLOAT_EQ(out.data()[0], 6.f);
    EXPECT_FLOAT_EQ(out.data()[1], 10.f);
}

TEST(LinearTest, OutDimMatchesWeightRows) {
    auto w = zeros(Shape(5, DIM));
    Linear<CPU, float> layer(w.shape()[1], w.shape()[0]);
    layer.loadStateDict({{"weight", w}});
    EXPECT_EQ(layer(zeros(Shape(DIM))).shape(), Shape(5));
}

TEST(LinearTest, AddsBiasToEachRow) {
    std::vector<float> weight{1, 2, 3, 4};
    std::vector<float> bias{10, 20};
    std::vector<float> input{1, 0, 0, 1}; // two rows
    Linear<CPU, float> layer(2, 2, /*bias=*/true);
    layer.loadStateDict({{"weight", TensorView<float>(weight.data(), Shape(2, 2))}, {"bias", TensorView<float>(bias.data(), Shape(2))}});
    const auto &out = layer(Tensor<CPU, float>(Shape(2, 2), input));
    EXPECT_EQ(std::vector<float>(out.data(), out.data() + 4), (std::vector<float>{11, 23, 12, 24}));
}

// ── FeedForward ───────────────────────────────────────────────────────────────

TEST(FeedForwardTest, ZeroInputGivesZeroOutput) {
    auto w1 = zeros(Shape(HIDDEN_DIM, DIM));
    auto w2 = zeros(Shape(DIM, HIDDEN_DIM));
    auto w3 = zeros(Shape(HIDDEN_DIM, DIM));
    FeedForward<CPU, float> feedforward(w1.shape()[1], w1.shape()[0]);
    feedforward.loadStateDict({{"w1.weight", w1}, {"w2.weight", w2}, {"w3.weight", w3}});

    auto input = zeros(Shape(DIM));
    auto &out = feedforward.forward(input);

    for (size_t i = 0; i < DIM; ++i) {
        EXPECT_FLOAT_EQ(out.data()[i], 0.f);
    }
}

TEST(FeedForwardTest, ZeroGateWeightsGivesZeroOutput) {
    // w3=0 → hb2=0 → hadamard product = 0 → out = w2 @ 0 = 0
    auto w1 = eye(HIDDEN_DIM, DIM);
    auto w2 = eye(DIM, HIDDEN_DIM);
    auto w3 = zeros(Shape(HIDDEN_DIM, DIM));
    FeedForward<CPU, float> feedforward(w1.shape()[1], w1.shape()[0]);
    feedforward.loadStateDict({{"w1.weight", w1}, {"w2.weight", w2}, {"w3.weight", w3}});

    auto input = filled(Shape(DIM), 1.f);
    auto &out = feedforward.forward(input);

    for (size_t i = 0; i < DIM; ++i) {
        EXPECT_FLOAT_EQ(out.data()[i], 0.f);
    }
}

TEST(FeedForwardTest, ZeroW1GivesZeroOutput) {
    // w1=0 → hb=0 → silu(0)=0 → hadamard product = 0 → out = 0
    auto w1 = zeros(Shape(HIDDEN_DIM, DIM));
    auto w2 = eye(DIM, HIDDEN_DIM);
    auto w3 = filled(Shape(HIDDEN_DIM, DIM), 1.f);
    FeedForward<CPU, float> feedforward(w1.shape()[1], w1.shape()[0]);
    feedforward.loadStateDict({{"w1.weight", w1}, {"w2.weight", w2}, {"w3.weight", w3}});

    auto input = filled(Shape(DIM), 2.f);
    auto &out = feedforward.forward(input);

    for (size_t i = 0; i < DIM; ++i) {
        EXPECT_FLOAT_EQ(out.data()[i], 0.f);
    }
}

TEST(FeedForwardTest, KnownArithmetic) {
    // embed_dim=2, hidden_dim=2, w1=w2=w3=I(2×2), in=[1,1]
    // hb  = I @ [1,1] = [1,1]
    // hb2 = I @ [1,1] = [1,1]
    // silu(hb) = [silu(1), silu(1)]
    // hb = silu(hb) * hb2 = [silu(1), silu(1)]
    // out = I @ hb → [silu(1), silu(1)]
    constexpr size_t embed_dim = 2;
    constexpr size_t hidden_dim = 2;
    auto w1 = eye(hidden_dim, embed_dim);
    auto w2 = eye(embed_dim, hidden_dim);
    auto w3 = eye(hidden_dim, embed_dim);
    FeedForward<CPU, float> feedforward(w1.shape()[1], w1.shape()[0]);
    feedforward.loadStateDict({{"w1.weight", w1}, {"w2.weight", w2}, {"w3.weight", w3}});

    auto input = filled(Shape(embed_dim), 1.f);
    auto &out = feedforward.forward(input);

    float expected = 1.f / (1.f + std::exp(-1.f)); // silu(1) = 1 * sigmoid(1)
    EXPECT_NEAR(out.data()[0], expected, 1e-5f);
    EXPECT_NEAR(out.data()[1], expected, 1e-5f);
}

// ── MultiheadAttention ─────────────────────────────────────────────────────────────────

TEST(AttentionTest, ZeroWeightsGivesZeroOutput) {
    auto wq = zeros(Shape(DIM, DIM));
    auto wk = zeros(Shape(KV_DIM, DIM));
    auto wv = zeros(Shape(KV_DIM, DIM));
    KVCache<CPU, float> cache(SEQ_LEN, KV_DIM);
    auto wo = eye(DIM, DIM);
    MultiheadAttention<CPU, float> attn(DIM, N_HEADS, N_KV_HEADS);
    attn.loadStateDict({{"wq.weight", wq}, {"wk.weight", wk}, {"wv.weight", wv}, {"wo.weight", wo}});

    auto input = filled(Shape(DIM), 2.f);
    auto &out = attn.forward(input, input, input, cache, 0);

    for (size_t i = 0; i < DIM; ++i) {
        EXPECT_FLOAT_EQ(out.data()[i], 0.f);
    }
}

TEST(AttentionTest, OutputShapePreserved) {
    auto wq = zeros(Shape(DIM, DIM));
    auto wk = zeros(Shape(KV_DIM, DIM));
    auto wv = zeros(Shape(KV_DIM, DIM));
    KVCache<CPU, float> cache(SEQ_LEN, KV_DIM);
    auto wo = eye(DIM, DIM);
    MultiheadAttention<CPU, float> attn(DIM, N_HEADS, N_KV_HEADS);
    attn.loadStateDict({{"wq.weight", wq}, {"wk.weight", wk}, {"wv.weight", wv}, {"wo.weight", wo}});

    auto input = filled(Shape(DIM), 1.f);
    auto &out = attn.forward(input, input, input, cache, 0);

    EXPECT_EQ(out.size(), DIM);
}

TEST(AttentionTest, IdentityValueWeightPassthroughAtPos0) {
    // wq=wk=0, wv=I → q=k=0, v=in
    // At pos=0: softmax([0]) = [1.0], xb = 1.0 * v[0] = in
    auto wq = zeros(Shape(DIM, DIM));
    auto wk = zeros(Shape(KV_DIM, DIM));
    auto wv = eye(KV_DIM, DIM);
    KVCache<CPU, float> cache(SEQ_LEN, KV_DIM);
    auto wo = eye(DIM, DIM);
    MultiheadAttention<CPU, float> attn(DIM, N_HEADS, N_KV_HEADS);
    attn.loadStateDict({{"wq.weight", wq}, {"wk.weight", wk}, {"wv.weight", wv}, {"wo.weight", wo}});

    auto input = zeros(Shape(DIM));
    input.data()[0] = 1.f;
    input.data()[1] = 2.f;
    input.data()[2] = 3.f;
    input.data()[3] = 4.f;
    auto &out = attn.forward(input, input, input, cache, 0);

    EXPECT_NEAR(out.data()[0], 1.f, 1e-5f);
    EXPECT_NEAR(out.data()[1], 2.f, 1e-5f);
    EXPECT_NEAR(out.data()[2], 3.f, 1e-5f);
    EXPECT_NEAR(out.data()[3], 4.f, 1e-5f);
}

TEST(AttentionTest, KVCacheAccumulation) {
    // wq=wk=0 → all scores = 0 → softmax = uniform
    // wv=I → v[t] = in_t
    // At pos=1: softmax([0,0]) = [0.5,0.5], xb = 0.5*in0 + 0.5*in1
    auto wq = zeros(Shape(DIM, DIM));
    auto wk = zeros(Shape(KV_DIM, DIM));
    auto wv = eye(KV_DIM, DIM);
    KVCache<CPU, float> cache(SEQ_LEN, KV_DIM);
    auto wo = eye(DIM, DIM);
    MultiheadAttention<CPU, float> attn(DIM, N_HEADS, N_KV_HEADS);
    attn.loadStateDict({{"wq.weight", wq}, {"wk.weight", wk}, {"wv.weight", wv}, {"wo.weight", wo}});

    auto in0 = filled(Shape(DIM), 2.f);
    auto in1 = filled(Shape(DIM), 4.f);

    attn.forward(in0, in0, in0, cache, 0);
    auto &out = attn.forward(in1, in1, in1, cache, 1);

    for (size_t i = 0; i < DIM; ++i) {
        EXPECT_NEAR(out.data()[i], 3.f, 1e-5f);
    }
}

TEST(AttentionTest, SequencesWithSeparateCachesDoNotInterfere) {
    // Same setup as above: the output is the mean of the inputs seen so far in that cache
    auto wq = zeros(Shape(DIM, DIM));
    auto wk = zeros(Shape(KV_DIM, DIM));
    auto wv = eye(KV_DIM, DIM);
    auto wo = eye(DIM, DIM);
    MultiheadAttention<CPU, float> attn(DIM, N_HEADS, N_KV_HEADS);
    attn.loadStateDict({{"wq.weight", wq}, {"wk.weight", wk}, {"wv.weight", wv}, {"wo.weight", wo}});
    KVCache<CPU, float> cacheA(SEQ_LEN, KV_DIM);
    KVCache<CPU, float> cacheB(SEQ_LEN, KV_DIM);

    const auto attend = [&](const Tensor<CPU, float> &x, KVCache<CPU, float> &cache, int pos) -> auto & { return attn.forward(x, x, x, cache, pos); };
    attend(filled(Shape(DIM), 2.f), cacheA, 0);
    attend(filled(Shape(DIM), 10.f), cacheB, 0);
    KVCache<CPU, float> branch(cacheA);

    EXPECT_NEAR(attend(filled(Shape(DIM), 4.f), cacheA, 1).data()[0], 3.f, 1e-5f);
    EXPECT_NEAR(attend(filled(Shape(DIM), 20.f), cacheB, 1).data()[0], 15.f, 1e-5f);
    EXPECT_NEAR(attend(filled(Shape(DIM), 6.f), branch, 1).data()[0], 4.f, 1e-5f);
}

// ── TransformerBlock ──────────────────────────────────────────────────────────

static auto makeZeroBlock() {
    static auto wq = zeros(Shape(DIM, DIM));
    static auto wk = zeros(Shape(KV_DIM, DIM));
    static auto wv = zeros(Shape(KV_DIM, DIM));
    static auto wo = zeros(Shape(DIM, DIM));
    static auto w_rms_att = zeros(Shape(DIM));
    static auto w_rms_ffn = zeros(Shape(DIM));
    static auto w1 = zeros(Shape(HIDDEN_DIM, DIM));
    static auto w2 = zeros(Shape(DIM, HIDDEN_DIM));
    static auto w3 = zeros(Shape(HIDDEN_DIM, DIM));

    TransformerBlock<CPU, float> block(DIM, N_HEADS, N_KV_HEADS, HIDDEN_DIM);
    block.loadStateDict({{"attention.wo.weight", wo},
                         {"attention_norm.weight", w_rms_att},
                         {"ffn_norm.weight", w_rms_ffn},
                         {"attention.wq.weight", wq},
                         {"attention.wk.weight", wk},
                         {"attention.wv.weight", wv},
                         {"feedforward.w1.weight", w1},
                         {"feedforward.w2.weight", w2},
                         {"feedforward.w3.weight", w3}});
    return block;
}

TEST(TransformerBlockTest, ZeroWeightsPreservesInputViaResidual) {
    // rmsNorm(x, 0) = 0 → attn/FFN branches = 0 → residuals preserve x
    auto block = makeZeroBlock();
    KVCache<CPU, float> cache(SEQ_LEN, KV_DIM);

    auto x = zeros(Shape(DIM));
    x.data()[0] = 1.f;
    x.data()[1] = 2.f;
    x.data()[2] = 3.f;
    x.data()[3] = 4.f;
    auto &out = block.forward(x, cache, 0);

    EXPECT_FLOAT_EQ(out.data()[0], 1.f);
    EXPECT_FLOAT_EQ(out.data()[1], 2.f);
    EXPECT_FLOAT_EQ(out.data()[2], 3.f);
    EXPECT_FLOAT_EQ(out.data()[3], 4.f);
}

TEST(TransformerBlockTest, MultiStepForwardDoesNotCrash) {
    auto block = makeZeroBlock();
    KVCache<CPU, float> cache(SEQ_LEN, KV_DIM);
    auto x = filled(Shape(DIM), 1.f);
    for (int pos = 0; pos < static_cast<int>(SEQ_LEN) - 1; ++pos) {
        block.forward(x, cache, pos);
    }
    SUCCEED();
}

// ── Construction ──────────────────────────────────────────────────────────────

static std::string errorOf(const std::function<void()> &call) {
    try {
        call();
    } catch (const std::exception &error) {
        return error.what();
    }
    return "";
}

TEST(RandomInitTest, LinearOwnsBoundedWeightsAndIsReproducible) {
    manualSeed(7);
    const Linear<CPU, float> a(16, 5);
    const Linear<CPU, float> b(16, 5);
    manualSeed(7);
    const Linear<CPU, float> again(16, 5);
    EXPECT_EQ(a.weight().shape(), Shape(5, 16));
    bool differs = false;
    for (size_t i = 0; i < a.weight().size(); ++i) {
        EXPECT_LE(std::abs(a.weight()[i]), 0.25f); // 1 / sqrt(16)
        EXPECT_EQ(a.weight()[i], again.weight()[i]);
        differs |= a.weight()[i] != b.weight()[i];
    }
    EXPECT_TRUE(differs);
}

TEST(RandomInitTest, ModelRunsAndCanBeMoved) {
    const TransformerConfig config{.embed_dim = 8, .hidden_dim = 12, .num_layers = 2, .num_heads = 2, .num_kv_heads = 1, .vocab_size = 11, .seq_len = 6};
    Transformer<CPU, float> model(config);
    const Tensor<CPU, float> before(model.forward(3, 0));
    Transformer<CPU, float> moved(std::move(model));
    const auto &after = moved.forward(3, 0);
    ASSERT_EQ(after.shape(), Shape(11));
    for (size_t i = 0; i < after.size(); ++i) {
        EXPECT_TRUE(std::isfinite(after[i]));
        EXPECT_EQ(after[i], before[i]);
    }
    EXPECT_THROW((MultiheadAttention<CPU, float>(8, 3)), std::invalid_argument);
    EXPECT_THROW((MultiheadAttention<CPU, float>(6, 2)), std::invalid_argument); // odd head_dim
}

static const TransformerConfig kConfig{.embed_dim = 8, .hidden_dim = 12, .num_layers = 2, .num_heads = 2, .num_kv_heads = 1, .vocab_size = 11, .seq_len = 6};

static void expectSameLogits(Transformer<CPU, float> &actual, Transformer<CPU, float> &expected) {
    for (int pos = 0; pos < 3; ++pos) {
        const auto &a = actual.forward(pos + 1, pos);
        const auto &e = expected.forward(pos + 1, pos);
        for (size_t i = 0; i < e.size(); ++i) {
            ASSERT_EQ(a[i], e[i]);
        }
    }
}

TEST(RandomInitTest, SkipRandomInitDrawsNothingAndEndsWithItsScope) {
    manualSeed(7);
    const auto expected = normalTensor<CPU, float>(Shape(8));

    manualSeed(7);
    {
        const SkipRandomInit skip;
        { const SkipRandomInit nested; }
        EXPECT_TRUE(SkipRandomInit::isActive());
        const Linear<CPU, float> linear(3, 5);
        const Embedding<CPU, float> embedding(4, 6);
        const Linear<CPU, Float16Weights> half(3, 5);
        EXPECT_EQ(linear.weight().shape(), Shape(5, 3));
        EXPECT_EQ(embedding.numEmbeddings(), 4U);

        const RMSNorm<CPU, float> norm(3);
        const auto weight = norm.stateDict().at("weight");
        for (size_t i = 0; i < weight.size(); ++i) {
            EXPECT_EQ(weight[i], 1.F);
        }
    }
    EXPECT_FALSE(SkipRandomInit::isActive());

    // The generator is where it was, and random initialization works again.
    const auto actual = normalTensor<CPU, float>(Shape(8));
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(actual[i], expected[i]);
    }
}

TEST(LoadStateDictTest, FillsAModelCreatedWithSkipRandomInit) {
    Transformer<CPU, float> original(kConfig);
    Transformer<CPU, float> loaded = [] {
        const SkipRandomInit skip;
        return Transformer<CPU, float>(kConfig);
    }();
    loaded.loadStateDict(original.stateDict());
    expectSameLogits(loaded, original);
}

TEST(LoadStateDictTest, CopiesStridedAndPackedWeights) {
    Linear<CPU, float> layer(2, 3);
    {
        Tensor<CPU, float> w(Shape(2, 3));
        for (size_t i = 0; i < 6; ++i) {
            w[i] = static_cast<float>(i);
        }
        const auto result = layer.loadStateDict({{"weight", w.transpose(0, 1)}});
        EXPECT_TRUE(result.missing_keys.empty() && result.unexpected_keys.empty());
    } // the source is gone
    EXPECT_EQ(layer.weight()(2, 1), 5.f);
    EXPECT_EQ(layer.weight()(2, 0), 2.f);
}

TEST(LoadStateDictTest, RoundTripsAWholeModel) {
    Transformer<CPU, float> source(kConfig);
    Transformer<CPU, float> target(kConfig);
    EXPECT_EQ(source.stateDict().at("layers.1.attention.wk.weight").shape(), Shape(4, 8));
    target.loadStateDict(source.stateDict());
    expectSameLogits(target, source);
}

TEST(LoadStateDictTest, MappingRenamesSwapsAndSharesNestedWeights) {
    Transformer<CPU, float> source(kConfig);
    Transformer<CPU, float> expected(kConfig);
    Transformer<CPU, float> actual(kConfig);
    auto weights = source.stateDict();
    weights["output.weight"] = weights.at("token_embedding_table.weight");
    std::swap(weights["layers.0.feedforward.w1.weight"], weights["layers.0.feedforward.w3.weight"]);
    expected.loadStateDict(weights);

    StateDict<float> renamed;
    WeightMapping mapping{{"output.weight", "token_embedding_table.weight"},
                          {"layers.0.feedforward.w1.weight", "layers.0.feedforward.w3.weight"},
                          {"layers.0.feedforward.w3.weight", "layers.0.feedforward.w1.weight"},
                          {"layers.1.attention.wq.weight", "model.q"}};
    for (const auto &[name, weight] : source.stateDict()) {
        if (name != "output.weight") {
            renamed[name == "layers.1.attention.wq.weight" ? "model.q" : name] = weight;
        }
    }
    actual.loadStateDict(renamed, mapping);
    expectSameLogits(actual, expected);
}

TEST(LoadStateDictTest, ErrorsNameTheWeightAndChangeNothing) {
    Transformer<CPU, float> source(kConfig);
    Transformer<CPU, float> model(kConfig);
    Transformer<CPU, float> untouched(kConfig);
    untouched.loadStateDict(model.stateDict());
    auto weights = source.stateDict();
    weights["extra"] = weights.at("rms_final.weight");
    EXPECT_EQ(errorOf([&] { model.loadStateDict(weights); }), "loadStateDict: missing weights: [], unexpected weights: [extra]");
    weights["layers.0.feedforward.w2.weight"] = weights.at("rms_final.weight");
    EXPECT_EQ(errorOf([&] { model.loadStateDict(weights, {}, false); }),
              "loadStateDict: weight 'layers.0.feedforward.w2.weight' must have shape [8, 12], got [8]");
    expectSameLogits(model, untouched);
}

// ── Weights stored as bfloat16 or float16 ─────────────────────────────────────

template <class DType>
class WeightTypeTest : public testing::Test {};
using HalfWeights = testing::Types<BFloat16Weights, Float16Weights>;
TYPED_TEST_SUITE(WeightTypeTest, HalfWeights);

// The logits must be exactly those of a float model with the same rounded weights, because only loading the weights differs.
TYPED_TEST(WeightTypeTest, MatchesFloatModelWithTheSameWeights) {
    Transformer<CPU, float> source(kConfig);
    Transformer<CPU, float> rounded(kConfig);
    Transformer<CPU, TypeParam> model(kConfig);
    model.loadStateDict(source.stateDict());  // rounds
    rounded.loadStateDict(model.stateDict()); // exact

    const auto weights = source.stateDict();
    size_t changed = 0;
    for (const auto &[name, weight] : model.stateDict()) {
        for (size_t i = 0; i < weight.size(); ++i) {
            const float original = weights.at(name)[i];
            ASSERT_EQ(weight[i].bits, WeightType<TypeParam>(original).bits) << name;
            ASSERT_EQ(rounded.stateDict().at(name)[i], static_cast<float>(weight[i])) << name;
            changed += static_cast<float>(weight[i]) != original ? 1 : 0;
        }
    }
    EXPECT_GT(changed, 0);

    std::vector<int> ids{1, 5, 0, 10, 3, 3, 7, 2, 9, 4, 8, 6};
    const TensorView<int> tokens(ids.data(), Shape(2, 6));
    const auto &actual = model(tokens, 0);
    const auto &expected = rounded(tokens, 0);
    ASSERT_EQ(actual.shape(), expected.shape());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_EQ(actual[i], expected[i]);
    }
}

TYPED_TEST(WeightTypeTest, PromptAndBatchMatchOneTokenAtATime) {
    // Sizes that are not multiples of the SIMD width, and enough rows for the kernels that work on blocks of rows
    const size_t batch = 2;
    const size_t seq = 9;
    const size_t vocab = 37;
    Transformer<CPU, TypeParam> model(TransformerConfig{.embed_dim = 36,
                                                        .hidden_dim = 50,
                                                        .num_layers = 2,
                                                        .num_heads = 2,
                                                        .num_kv_heads = 1,
                                                        .vocab_size = static_cast<int>(vocab),
                                                        .seq_len = static_cast<int>(seq)});
    std::vector<int> ids(batch * seq);
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = static_cast<int>((i * 7) % vocab);
    }

    const Tensor<CPU, float> together(model(TensorView<int>(ids.data(), Shape(batch, seq)), 0));
    for (size_t b = 0; b < batch; ++b) {
        auto cache = model.makeCache();
        for (size_t pos = 0; pos < seq; ++pos) {
            const auto &logits = model(ids[(b * seq) + pos], static_cast<int>(pos), cache);
            for (size_t i = 0; i < vocab; ++i) {
                ASSERT_EQ(together(b, pos, i), logits[i]);
            }
        }
    }
}

TYPED_TEST(WeightTypeTest, LoadsStridedWeightsOfAnyType) {
    using Weight = WeightType<TypeParam>;
    Tensor<CPU, float> w(Shape(2, 3));
    Tensor<CPU, Weight> half(Shape(3, 2));
    for (size_t i = 0; i < 6; ++i) {
        w[i] = static_cast<float>(i);
        half[i] = static_cast<Weight>(static_cast<float>(i));
    }
    Linear<CPU, TypeParam> layer(2, 3);
    layer.loadStateDict(StateDict<float>{{"weight", w.transpose(0, 1)}});
    EXPECT_EQ(layer.weight()(2, 1), 5.f);
    EXPECT_EQ(layer.weight()(2, 0), 2.f);
    layer.loadStateDict({{"weight", half}}); // the same type as the layer
    EXPECT_EQ(layer.weight()(2, 0), 4.f);
}

// ── Sequences and batches ─────────────────────────────────────────────────────

TEST(SequenceTest, PromptAndBatchMatchOneTokenAtATime) {
    Transformer<CPU, float> model(kConfig);
    const size_t vocab = 11;
    const size_t batch = 2;
    const size_t seq = 6;
    std::vector<int> ids{1, 5, 0, 10, 3, 3, 7, 2, 9, 4, 8, 6};

    std::vector<float> expected;
    for (size_t b = 0; b < batch; ++b) {
        auto cache = model.makeCache();
        for (size_t pos = 0; pos < seq; ++pos) {
            const auto &logits = model.forward(ids[(b * seq) + pos], static_cast<int>(pos), cache);
            ASSERT_EQ(logits.shape(), Shape(vocab));
            expected.insert(expected.end(), logits.data(), logits.data() + vocab);
        }
    }
    const TensorView<int> tokens(ids.data(), Shape(batch, seq));
    const auto &all = model.forward(tokens, 0);
    ASSERT_EQ(all.shape(), Shape(batch, seq, vocab));
    for (size_t i = 0; i < all.size(); ++i) {
        EXPECT_EQ(all[i], expected[i]);
    }

    // The first sequence in two uneven parts
    auto cache = model.makeCache();
    model.forward(tokens.slice(0).narrow(0, 0, 4), 0, cache);
    const auto &rest = model.forward(tokens.slice(0).narrow(0, 4, 2), 4, cache);
    ASSERT_EQ(rest.shape(), Shape(2, vocab));
    for (size_t i = 0; i < rest.size(); ++i) {
        EXPECT_EQ(rest[i], expected[(4 * vocab) + i]);
    }
}

TEST(SequenceTest, PromptAndBatchMatchForManySizes) {
    const size_t batch = 2;
    const size_t seq = 12;
    for (const int head_dim : {2, 4, 6, 16, 18, 34}) {
        for (int repeat = 0; repeat < 5; ++repeat) { // other random weights each time
            Transformer<CPU, float> model(TransformerConfig{
                .embed_dim = 2 * head_dim, .hidden_dim = 21, .num_layers = 2, .num_heads = 2, .num_kv_heads = 1, .vocab_size = 11, .seq_len = seq});
            std::vector<int> ids(batch * seq);
            for (size_t i = 0; i < ids.size(); ++i) {
                ids[i] = static_cast<int>(((i * 7) + repeat) % 11);
            }
            const TensorView<int> tokens(ids.data(), Shape(batch, seq));
            const Tensor<CPU, float> all(model.forward(tokens, 0));
            for (size_t b = 0; b < batch; ++b) {
                const Tensor<CPU, float> prompt(model.forward(tokens.slice(b), 0));
                for (size_t pos = 0; pos < seq; ++pos) {
                    const auto &logits = model.forward(tokens(b, pos), static_cast<int>(pos));
                    for (size_t i = 0; i < logits.size(); ++i) {
                        ASSERT_EQ(logits[i], all(b, pos, i)) << "batch, head_dim " << head_dim << ", pos " << pos;
                        ASSERT_EQ(logits[i], prompt(pos, i)) << "prompt, head_dim " << head_dim << ", pos " << pos;
                    }
                }
            }
        }
    }
}

TEST(SequenceTest, RejectsInputsThatDoNotFitTheCache) {
    MultiheadAttention<CPU, float> attn(DIM, N_HEADS);
    KVCache<CPU, float> cache(SEQ_LEN, KV_DIM, 2);
    const auto run = [&](const Shape &shape, int pos) {
        const auto x = filled(shape, 1.f);
        attn.forward(x, x, x, cache, pos);
    };
    EXPECT_NO_THROW(run(Shape(2, SEQ_LEN, DIM), 0));
    EXPECT_THROW(run(Shape(2, SEQ_LEN, DIM), 1), std::invalid_argument);
    EXPECT_THROW(run(Shape(3, 1, DIM), 0), std::invalid_argument);
    EXPECT_THROW(run(Shape(1, DIM), 0), std::invalid_argument);
    EXPECT_THROW(run(Shape(2, 1, DIM + 1), 0), std::invalid_argument);
}

// ── RMSNorm, Embedding and calling layers ─────────────────────────────────────

TEST(RMSNormTest, StartsWithOnesAndNormalizesEachRow) {
    RMSNorm<CPU, float> norm(2);
    std::vector<float> values{3.f, 3.f, -5.f, 5.f};
    const Tensor<CPU, float> x(Shape(2, 2), values);
    const auto &out = norm.forward(x);
    ASSERT_EQ(out.shape(), Shape(2, 2));
    for (size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(out[i], x[i] > 0 ? 1.f : -1.f, 1e-5f);
    }
}

TEST(EmbeddingTest, LooksUpTokensOfAnyShape) {
    Embedding<CPU, float> embedding(10, 4);
    const Tensor<CPU, float> weight(embedding.stateDict().at("weight"));
    std::vector<int> ids{3, 0, 9, 3, 1, 2};
    for (const Shape &shape : {Shape(6), Shape(2, 3), Shape(1, 2, 3)}) {
        const auto &out = embedding.forward(TensorView<int>(ids.data(), shape));
        ASSERT_EQ(out.shape(), shape.withExtraDim(4));
        for (size_t i = 0; i < out.size(); ++i) {
            ASSERT_EQ(out[i], weight(ids[i / 4], i % 4));
        }
    }
    EXPECT_EQ(embedding.forward(TensorView<int>(ids.data(), Shape())).shape(), Shape(4));

    for (int bad : {-1, 10}) {
        EXPECT_THROW(embedding.forward(TensorView<int>(&bad, Shape())), std::out_of_range);
    }
}

TEST(CallOperatorTest, IsForward) {
    const auto x = normalTensor<CPU, float>(Shape(8));
    const auto expectSame = [](const Tensor<CPU, float> &expected, const Tensor<CPU, float> &actual) {
        ASSERT_EQ(expected.shape(), actual.shape());
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_EQ(expected[i], actual[i]);
        }
    };
    // The copies are needed because both calls return the same buffer.
    Linear<CPU, float> linear(8, 4);
    expectSame(Tensor<CPU, float>(linear.forward(x)), linear(x));
    RMSNorm<CPU, float> norm(8);
    expectSame(Tensor<CPU, float>(norm.forward(x)), norm(x));
    FeedForward<CPU, float> feedforward(8, 12);
    expectSame(Tensor<CPU, float>(feedforward.forward(x)), feedforward(x));

    KVCache<CPU, float> cache(4, 8);
    MultiheadAttention<CPU, float> attention(8, 2);
    expectSame(Tensor<CPU, float>(attention.forward(x, x, x, cache, 0)), attention(x, x, x, cache, 0));
    TransformerBlock<CPU, float> block(8, 2, 2, 12);
    expectSame(Tensor<CPU, float>(block.forward(x, cache, 0)), block(x, cache, 0));

    Transformer<CPU, float> model(
        TransformerConfig{.embed_dim = 8, .hidden_dim = 12, .num_layers = 1, .num_heads = 2, .num_kv_heads = 2, .vocab_size = 10, .seq_len = 4});
    auto caches = model.makeCache();
    expectSame(Tensor<CPU, float>(model.forward(3, 0)), model(3, 0));
    expectSame(Tensor<CPU, float>(model.forward(3, 0, caches)), model(3, 0, caches));
}
