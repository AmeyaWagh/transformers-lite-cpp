#include <cstdio>
#include <gtest/gtest.h>
#include <vector>

#include <transformers-lite/core/tensor.hpp>
#include <transformers-lite/layers/transformer.hpp>

using namespace transformers_lite;

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "."
#endif

static std::string data_path(const char *name) {
    return std::string(TEST_DATA_DIR) + "/" + name;
}

// ── Fixture ───────────────────────────────────────────────────────────────────

class TransformerFixture : public ::testing::Test {
 protected:
    TransformerConfig config{};
    TransformerWeights<CPU, float> weights;

    static void load(std::FILE *f, Tensor<CPU, float> &t, Shape shape) {
        t.reShape(shape);
        std::fread(t.data(), sizeof(float), t.size(), f);
    }

    void SetUp() override {
        std::FILE *f = std::fopen(data_path("weights.bin").c_str(), "rb");
        ASSERT_NE(f, nullptr) << "Cannot open weights.bin — build target 'transformer_test_data' first "
                                 "(cmake --build . --target transformer_test_data)";

        int cfg[7];
        std::fread(cfg, sizeof(int), 7, f);
        config.embed_dim = cfg[0];
        config.hidden_dim = cfg[1];
        config.num_layers = cfg[2];
        config.num_heads = cfg[3];
        config.num_kv_heads = cfg[4];
        config.vocab_size = cfg[5];
        config.seq_len = cfg[6];

        const size_t L = static_cast<size_t>(config.num_layers);
        const size_t D = static_cast<size_t>(config.embed_dim);
        const size_t H = static_cast<size_t>(config.hidden_dim);
        const size_t Nh = static_cast<size_t>(config.num_heads);
        const size_t Nk = static_cast<size_t>(config.num_kv_heads);
        const size_t V = static_cast<size_t>(config.vocab_size);
        const size_t hs = D / Nh;
        (void)hs;

        load(f, weights.token_embedding_table, Shape(V, D));
        load(f, weights.rms_att_weight, Shape(L, D));
        load(f, weights.rms_ffn_weight, Shape(L, D));
        load(f, weights.wq, Shape(L, Nh * (D / Nh), D));
        load(f, weights.wk, Shape(L, Nk * (D / Nh), D));
        load(f, weights.wv, Shape(L, Nk * (D / Nh), D));
        load(f, weights.wo, Shape(L, D, D));
        load(f, weights.w1, Shape(L, H, D));
        load(f, weights.w2, Shape(L, D, H));
        load(f, weights.w3, Shape(L, H, D));
        load(f, weights.rms_final_weight, Shape(D));
        load(f, weights.wcls, Shape(V, D));
        std::fclose(f);

        weights.stateDict(2).print();
    }
};

// ── Tests ─────────────────────────────────────────────────────────────────────

TEST_F(TransformerFixture, MatchesPythonReference) {
    std::FILE *f = std::fopen(data_path("expected.bin").c_str(), "rb");
    ASSERT_NE(f, nullptr) << "Cannot open expected.bin";

    int n_cases = 0;
    std::fread(&n_cases, sizeof(int), 1, f);
    ASSERT_GT(n_cases, 0);

    Transformer<CPU, float> model(config, weights);

    for (int c = 0; c < n_cases; ++c) {
        int token = 0, pos = 0;
        std::fread(&token, sizeof(int), 1, f);
        std::fread(&pos, sizeof(int), 1, f);

        std::vector<float> expected(static_cast<size_t>(config.vocab_size));
        std::fread(expected.data(), sizeof(float), expected.size(), f);

        auto &logits = model.forward(token, pos);

        for (int i = 0; i < config.vocab_size; ++i) {
            EXPECT_NEAR(logits.data()[i], expected[i], 1e-4f) << "case=" << c << " token=" << token << " pos=" << pos << " vocab_idx=" << i;
        }
    }

    std::fclose(f);
}

TEST_F(TransformerFixture, InterleavedSequencesMatchSeparateRuns) {
    const std::vector<int> tokensA{0, 3, 7, 1, 9};
    const std::vector<int> tokensB{5, 5, 2, 11, 4};
    const auto toVector = [](const Tensor<CPU, float> &t) { return std::vector<float>(t.data(), t.data() + t.size()); };

    // Expected: each sequence alone in its own model, using the built-in cache.
    std::vector<std::vector<float>> expectedA, expectedB;
    Transformer<CPU, float> modelA(config, weights);
    Transformer<CPU, float> modelB(config, weights);
    for (int pos = 0; pos < 5; ++pos) {
        expectedA.push_back(toVector(modelA.forward(tokensA[pos], pos)));
        expectedB.push_back(toVector(modelB.forward(tokensB[pos], pos)));
    }

    Transformer<CPU, float> model(config, weights);
    auto cacheA = model.makeCache();
    auto cacheB = model.makeCache();
    for (int pos = 0; pos < 5; ++pos) {
        EXPECT_EQ(toVector(model.forward(tokensA[pos], pos, cacheA)), expectedA[pos]) << "sequence A, pos=" << pos;
        EXPECT_EQ(toVector(model.forward(tokensB[pos], pos, cacheB)), expectedB[pos]) << "sequence B, pos=" << pos;
    }
}
