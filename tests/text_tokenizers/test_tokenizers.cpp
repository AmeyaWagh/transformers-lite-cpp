#include <gtest/gtest.h>

#include <string>
#include <transformers-lite/text_tokenizers/llama2_tokenizer.hpp>
#include <transformers-lite/text_tokenizers/llama3_tokenizer.hpp>
#include <transformers-lite/text_tokenizers/qwen3_tokenizer.hpp>
#include <vector>

using namespace transformers_lite;

TEST(Llama2Tokenizer, EncodesAndDecodes) {
    Vocabulary vocabulary;
    vocabulary.special_tokens = {{"<s>", 1}, {"</s>", 2}};
    vocabulary.tokens = {{"<unk>", 0}, {"<s>", 1}, {"</s>", 2}, {"▁", 259}, {"h", 260}, {"i", 261}, {"▁h", 262}, {"▁hi", 263}};
    vocabulary.merges = {{"▁", "h"}, {"▁h", "i"}};
    const std::string digits = "0123456789ABCDEF";
    for (size_t byte = 0; byte < 256; ++byte) {
        vocabulary.tokens.emplace(std::string("<0x") + digits[byte / 16] + digits[byte % 16] + ">", static_cast<int>(byte) + 3);
    }
    const Llama2Tokenizer tokenizer(vocabulary, {.is_chat_model = true});

    const auto tokens = tokenizer.encode("hi hé");
    EXPECT_EQ(tokens, (std::vector<int>{1, 263, 262, 0xC3 + 3, 0xA9 + 3})); // "é" is not in the vocabulary, so it becomes two bytes
    EXPECT_EQ(tokenizer.decode(tokens), "hi hé");
    EXPECT_EQ(tokenizer.encodeChatTurn("hi", "", true), tokenizer.encode("[INST] hi [/INST]"));
}

namespace {
/** Just the 256 bytes, each with its own value as id. */
auto byteVocabulary() -> Vocabulary {
    Vocabulary vocabulary;
    for (int byte = 0; byte < 256; ++byte) {
        vocabulary.tokens.emplace(std::string(1, static_cast<char>(byte)), byte);
    }
    vocabulary.special_tokens = {{"<|begin_of_text|>", 1000}};
    return vocabulary;
}
} // namespace

TEST(Llama3Tokenizer, EarlierMergesComeFirst) {
    Vocabulary vocabulary = byteVocabulary();
    vocabulary.tokens.insert({{"bc", 256}, {"ab", 257}, {"abc", 258}});
    vocabulary.merges = {{"b", "c"}, {"a", "b"}, {"a", "bc"}};
    const Llama3Tokenizer tokenizer(vocabulary);
    EXPECT_EQ(tokenizer.encode("abcab", false), (std::vector<int>{258, 257})); // a b c a b → a bc a b → a bc ab → abc ab
}

TEST(Llama3Tokenizer, EncodesAndDecodes) {
    Vocabulary vocabulary = byteVocabulary();
    vocabulary.tokens.insert({{"hi", 256}, {" hi", 257}});
    vocabulary.merges = {{"h", "i"}, {" ", "hi"}};
    vocabulary.special_tokens = {{"<|begin_of_text|>", 258}, {"<|start_header_id|>", 259}, {"<|end_header_id|>", 260}, {"<|eot_id|>", 261}};
    const Llama3Tokenizer tokenizer(vocabulary, {.is_chat_model = true});

    const auto tokens = tokenizer.encode("hi hi!");
    EXPECT_EQ(tokens, (std::vector<int>{258, 256, 257, '!'}));
    EXPECT_EQ(tokenizer.decode(tokens), "hi hi!");
    EXPECT_EQ(tokenizer.decode(tokenizer.encodeChatTurn("hi", "", true)), "user\n\nhiassistant\n\n"); // without the special tokens
}

TEST(Llama3Tokenizer, SplitsTextIntoWords) {
    const std::vector<std::string> expected{"I", "'m", " here", ",", " in", " ", "202", "4", "!\n", " ", " ok"};
    EXPECT_EQ(Llama3Tokenizer::splitWords("I'm here, in 2024!\n  ok"), expected);
}

TEST(Qwen3Tokenizer, EncodesAndDecodes) {
    Vocabulary vocabulary = byteVocabulary();
    vocabulary.tokens.insert({{"hi", 256}, {"12", 257}, {"<think>", 258}, {"</think>", 259}});
    vocabulary.merges = {{"h", "i"}, {"1", "2"}};
    vocabulary.special_tokens = {{"<|endoftext|>", 1000}, {"<|im_start|>", 1001}, {"<|im_end|>", 1002}};
    const Qwen3Tokenizer tokenizer(vocabulary, /*isChatModel=*/true);

    const auto tokens = tokenizer.encode("hi12");
    EXPECT_EQ(tokens, (std::vector<int>{256, '1', '2'})); // no token for the beginning, and digits are not joined
    EXPECT_EQ(tokenizer.decode(tokens), "hi12");
    EXPECT_EQ(tokenizer.decode(tokenizer.encodeChatTurn("hi", "", true)), "user\nhi\nassistant\n<think>\n\n</think>\n\n");
}
