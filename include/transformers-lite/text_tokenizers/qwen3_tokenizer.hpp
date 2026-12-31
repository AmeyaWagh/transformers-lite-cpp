#pragma once
#include <string>
#include <string_view>
#include <vector>

#include "base_tokenizer.hpp"
#include "llama3_tokenizer.hpp"

namespace transformers_lite {

/**
 * @brief The tokenizer of Qwen3.
 *
 * It works like Llama3Tokenizer, so read that one first. For example "I'm 25 llamas!":
 *
 *  1. Split the text into words. The rules are the same, except that each digit is a word of its own:
 *
 *         [I]  ['m]  [ ]  [2]  [5]  [ llamas]  [!]
 *
 *  2. Look up each word in the vocabulary. If it isn't there, start from its bytes and join them:
 *
 *         [I]  ['m]   [ ]   [2]  [5]  [ ll]  [amas]  [!]
 *         40   2776   220   17   20   9323   28089   0
 *
 * There is no token for the beginning of a text.
 *
 * Hugging Face also normalizes the text first (Unicode's NFC), which turns an "e" followed by a separate accent into "é".
 * We leave that out. Most text is written that way already. For other text, the tokens differ from Hugging Face's.
 */
class Qwen3Tokenizer : public BaseTokenizer {
 public:
    /**
     * @param vocabulary  tokens are bytes, so they may be incomplete characters
     * @param isChatModel whether the model knows the format of encodeChat()
     */
    explicit Qwen3Tokenizer(const Vocabulary &vocabulary, bool isChatModel = false)
        : BaseTokenizer(vocabulary, /*bos=*/"", {"<|endoftext|>", "<|im_end|>"}, isChatModel) {}

    [[nodiscard]] auto decodeToken(int token) const -> std::string override { return tokenName(token); }

 protected:
    [[nodiscard]] auto encodeText(std::string_view text) const -> std::vector<int> override {
        std::vector<int> tokens;
        for (const std::string &word : Llama3Tokenizer::splitWords(text, /*maxDigits=*/1)) {
            append(tokens, encodeWord(word));
        }
        return tokens;
    }

    /**
     * The model can think before it replies, between <think> and </think>. We turn that off, by letting its reply begin
     * with an empty thought:
     *
     *     <|im_start|>system
     *     Be brief.<|im_end|>
     *     <|im_start|>user
     *     What is a tensor?<|im_end|>
     *     <|im_start|>assistant
     *     <think>
     *
     *     </think>
     *
     *
     * Hugging Face removes the empty thoughts of earlier replies from the conversation. We keep them, because the model has
     * them in its cache already.
     */
    [[nodiscard]] auto encodeChat(std::string_view user, std::string_view system, bool isFirst) const -> std::vector<int> override {
        std::vector<int> tokens;
        const auto addMessage = [&](const std::string &role, std::string_view message) {
            tokens.push_back(specialToken("<|im_start|>"));
            append(tokens, encodeText(role + "\n" + std::string(message)));
            tokens.push_back(specialToken("<|im_end|>"));
            append(tokens, encodeText("\n"));
        };

        if (!isFirst) {
            append(tokens, encodeText("\n")); // after the <|im_end|> of the last reply
        } else if (!system.empty()) {
            addMessage("system", system);
        }
        addMessage("user", user);
        tokens.push_back(specialToken("<|im_start|>"));
        append(tokens, encodeText("assistant\n"));
        tokens.push_back(tokenId("<think>"));
        append(tokens, encodeText("\n\n"));
        tokens.push_back(tokenId("</think>"));
        append(tokens, encodeText("\n\n"));
        return tokens;
    }
};

} // namespace transformers_lite
