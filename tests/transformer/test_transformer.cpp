#include <array>
#include <cstdio>
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>

#include <transformers-lite/core/tensor.hpp>
#include <transformers-lite/layers/transformer.hpp>

using namespace transformers_lite;

#ifndef TEST_DATA_DIR
#define TEST_DATA_DIR "." // NOLINT(cppcoreguidelines-macro-usage): set by CMake
#endif

static std::string dataPath(const char *name) {
    return std::string(TEST_DATA_DIR) + "/" + name;
}

// ── Fixture ───────────────────────────────────────────────────────────────────

class TransformerFixture : public ::testing::Test {
 protected:
    // NOLINTBEGIN(cppcoreguidelines-non-private-member-variables-in-classes): the tests are subclasses that use these
    TransformerConfig config{};
    std::map<std::string, Tensor<CPU, float>> tensors; // owns what weights points to
    StateDict<float> weights;
    // NOLINTEND(cppcoreguidelines-non-private-member-variables-in-classes)

    void load(std::FILE *f, const std::string &name, const Shape &shape) {
        Tensor<CPU, float> &t = tensors[name];
        t.reShape(shape);
        ASSERT_EQ(std::fread(t.data(), sizeof(float), t.size(), f), t.size()) << name;
        weights[name] = t.view(t.shape());
    }

    // The file holds the same weight of all layers together.
    void loadLayers(std::FILE *f, const std::string &name, const Shape &shape) {
        for (int l = 0; l < config.num_layers; ++l) {
            load(f, "layers." + std::to_string(l) + "." + name, shape);
        }
    }

    void SetUp() override {
        std::FILE *f = std::fopen(dataPath("weights.bin").c_str(), "rb");
        ASSERT_NE(f, nullptr) << "Cannot open weights.bin — build target 'transformer_test_data' first "
                                 "(cmake --build . --target transformer_test_data)";

        std::array<int, 7> cfg{};
        std::fread(cfg.data(), sizeof(int), cfg.size(), f);
        config.embed_dim = cfg[0];
        config.hidden_dim = cfg[1];
        config.num_layers = cfg[2];
        config.num_heads = cfg[3];
        config.num_kv_heads = cfg[4];
        config.vocab_size = cfg[5];
        config.seq_len = cfg[6];

        const auto embed_dim = static_cast<size_t>(config.embed_dim);
        const auto hidden_dim = static_cast<size_t>(config.hidden_dim);
        const auto num_heads = static_cast<size_t>(config.num_heads);
        const auto num_kv_heads = static_cast<size_t>(config.num_kv_heads);
        const size_t kv_dim = num_kv_heads * (embed_dim / num_heads);
        const auto vocab_size = static_cast<size_t>(config.vocab_size);

        load(f, "token_embedding_table.weight", Shape(vocab_size, embed_dim));
        loadLayers(f, "attention_norm.weight", Shape(embed_dim));
        loadLayers(f, "ffn_norm.weight", Shape(embed_dim));
        loadLayers(f, "attention.wq.weight", Shape(embed_dim, embed_dim));
        loadLayers(f, "attention.wk.weight", Shape(kv_dim, embed_dim));
        loadLayers(f, "attention.wv.weight", Shape(kv_dim, embed_dim));
        loadLayers(f, "attention.wo.weight", Shape(embed_dim, embed_dim));
        loadLayers(f, "feedforward.w1.weight", Shape(hidden_dim, embed_dim));
        loadLayers(f, "feedforward.w2.weight", Shape(embed_dim, hidden_dim));
        loadLayers(f, "feedforward.w3.weight", Shape(hidden_dim, embed_dim));
        load(f, "rms_final.weight", Shape(embed_dim));
        load(f, "output.weight", Shape(vocab_size, embed_dim));
        std::fclose(f);
    }
};

// ── Tests ─────────────────────────────────────────────────────────────────────

TEST_F(TransformerFixture, MatchesPythonReference) {
    std::FILE *f = std::fopen(dataPath("expected.bin").c_str(), "rb");
    ASSERT_NE(f, nullptr) << "Cannot open expected.bin";

    int n_cases = 0;
    std::fread(&n_cases, sizeof(int), 1, f);
    ASSERT_GT(n_cases, 0);

    Transformer<CPU, float> model(config);
    model.loadStateDict(weights);

    for (int c = 0; c < n_cases; ++c) {
        int token = 0;
        int pos = 0;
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
    std::vector<std::vector<float>> expectedA;
    std::vector<std::vector<float>> expectedB;
    Transformer<CPU, float> modelA(config);
    modelA.loadStateDict(weights);
    Transformer<CPU, float> modelB(config);
    modelB.loadStateDict(weights);
    for (int pos = 0; pos < 5; ++pos) {
        expectedA.push_back(toVector(modelA.forward(tokensA[pos], pos)));
        expectedB.push_back(toVector(modelB.forward(tokensB[pos], pos)));
    }

    Transformer<CPU, float> model(config);
    model.loadStateDict(weights);
    auto cacheA = model.makeCache();
    auto cacheB = model.makeCache();
    for (int pos = 0; pos < 5; ++pos) {
        EXPECT_EQ(toVector(model.forward(tokensA[pos], pos, cacheA)), expectedA[pos]) << "sequence A, pos=" << pos;
        EXPECT_EQ(toVector(model.forward(tokensB[pos], pos, cacheB)), expectedB[pos]) << "sequence B, pos=" << pos;
    }
}
