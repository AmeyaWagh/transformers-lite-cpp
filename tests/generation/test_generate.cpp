#include <gtest/gtest.h>

#include <stdexcept>
#include <transformers-lite/generation/generate.hpp>
#include <transformers-lite/layers/transformer.hpp>
#include <vector>

using namespace transformers_lite;

namespace {
constexpr float kExcluded = detail::kExcluded;
} // namespace

TEST(Sampler, StepsChangeTheLogits) {
    const std::vector<float> logits{2, -1, 0.5F, 1}; // probabilities 0.61, 0.03, 0.14, 0.22

    auto scores = logits;
    applyTemperature(scores, 0.5F);
    EXPECT_EQ(scores, (std::vector<float>{4, -2, 1, 2}));

    scores = logits;
    applyRepetitionPenalty(scores, std::vector<int>{0, 1, 1}, 2);
    EXPECT_EQ(scores, (std::vector<float>{1, -2, 0.5F, 1}));

    scores = logits;
    applyTopK(scores, 2);
    EXPECT_EQ(scores, (std::vector<float>{2, kExcluded, kExcluded, 1}));

    scores = logits;
    applyTopP(scores, 0.9F);
    EXPECT_EQ(scores, (std::vector<float>{2, kExcluded, 0.5F, 1}));
}

TEST(Sampler, TemperatureZeroTakesTheMostLikely) {
    std::vector<float> logits{1, 5, 3};
    Sampler sampler({.temperature = 0});
    EXPECT_EQ(sampler(TensorView<float>(logits.data(), Shape(3))), 1);
}

TEST(Generate, ContinuesASequence) {
    TransformerConfig config;
    config.embed_dim = 8;
    config.hidden_dim = 16;
    config.num_layers = 1;
    config.num_heads = 2;
    config.num_kv_heads = 2;
    config.vocab_size = 20;
    config.seq_len = 16;
    Transformer<CPU, float> model(config);
    Sampler sampler({.temperature = 0});

    const std::vector<int> prompt{1, 2, 3};
    const auto all = generate(model, prompt, sampler, {.max_new_tokens = 6});
    ASSERT_EQ(all.size(), 6);

    // The same in two steps. The last token of the first step has not been processed yet.
    auto tokens = generate(model, prompt, sampler, {.max_new_tokens = 2});
    const auto rest = generate(model, {tokens.back()}, sampler, {.max_new_tokens = 4, .start_pos = 4});
    tokens.insert(tokens.end(), rest.begin(), rest.end());
    EXPECT_EQ(tokens, all);

    EXPECT_EQ(generate(model, prompt, sampler, {.stop_tokens = {all[0]}}), std::vector<int>{all[0]});
    EXPECT_THROW(generate(model, {}, sampler), std::invalid_argument);
}
