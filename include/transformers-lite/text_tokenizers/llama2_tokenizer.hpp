#pragma once
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "base_tokenizer.hpp"
#include "unicode.hpp"

namespace transformers_lite {

struct Llama2TokenizerOptions {
    bool always_add_space = true; // put a space in front of the text even if it already starts with one
    bool is_chat_model = false;   // whether the model knows the format of encodeChat()
};

/**
 * @brief The tokenizer of Llama 2.
 *
 * Text to tokens, for example "hello 🦙":
 *
 *  1. Put a space in front, and write each space as "▁", so that it can be seen:
 *
 *         ▁hello▁🦙
 *
 *  2. Split the text into characters, and look up each one in the vocabulary. A character that is not in it, like
 *     this 🦙, becomes one token for each of its bytes. So any text can be encoded:
 *
 *         ▁  h  e  l  l  o  ▁  <0xF0>  <0x9F>  <0xA6>  <0x99>
 *
 *  3. Join neighboring tokens, see mergePairs(). As "▁" marks where a word starts, words don't have to be split first:
 *
 *         ▁hello  ▁  <0xF0>  <0x9F>  <0xA6>  <0x99>
 *         22172   29871  243  162    169     156
 *
 * Tokens to text is the reverse: put the names of the tokens together, with a space for each "▁" and the byte itself
 * for names like <0xF0>. Then remove the space that step 1 put in front.
 */
class Llama2Tokenizer : public BaseTokenizer {
 public:
    inline static const std::string kSpace = "▁"; // this is not an underscore, but the character U+2581

    explicit Llama2Tokenizer(const Vocabulary &vocabulary, const Llama2TokenizerOptions &options = {})
        : BaseTokenizer(vocabulary, "<s>", {"</s>"}, options.is_chat_model), m_always_add_space(options.always_add_space) {}

    [[nodiscard]] auto decode(std::span<const int> tokens) const -> std::string override {
        const std::string text = BaseTokenizer::decode(tokens);
        return text.starts_with(' ') ? text.substr(1) : text;
    }

    [[nodiscard]] auto decodeToken(int token) const -> std::string override {
        const std::string name = tokenName(token);
        return isByteName(name) ? std::string(1, toByte(name)) : replaceAll(name, kSpace, " ");
    }

 protected:
    [[nodiscard]] auto encodeText(std::string_view text) const -> std::vector<int> override {
        if (text.empty()) {
            return {};
        }
        // 1. Mark the spaces
        std::string marked = replaceAll(text, " ", kSpace);
        if (m_always_add_space || !marked.starts_with(kSpace)) {
            marked = kSpace + marked;
        }

        // 2. Look up each character
        std::vector<int> tokens;
        for (const Utf8Char &character : decodeUtf8(marked)) {
            const std::string name(character.bytes);
            if (hasToken(name)) {
                tokens.push_back(tokenId(name));
            } else {
                for (const char byte : character.bytes) {
                    tokens.push_back(tokenId(byteName(byte)));
                }
            }
        }

        // 3. Join them
        return mergePairs(tokens);
    }

    /**
     * Each turn is a text of its own, with the instructions inside the first message:
     *
     *     <s>[INST] <<SYS>>
     *     Be brief.
     *     <</SYS>>
     *
     *     What is a tensor? [/INST]
     */
    [[nodiscard]] auto encodeChat(std::string_view user, std::string_view system, bool isFirst) const -> std::vector<int> override {
        std::string message(user);
        if (isFirst && !system.empty()) {
            message = "<<SYS>>\n" + std::string(system) + "\n<</SYS>>\n\n" + message;
        }
        return encode("[INST] " + strip(message) + " [/INST]");
    }

 private:
    /** The name of the token for a byte, for example "<0x0A>" for a newline. */
    static auto byteName(char byte) -> std::string {
        constexpr std::string_view kDigits = "0123456789ABCDEF";
        const auto value = static_cast<unsigned char>(byte);
        return std::string("<0x") + kDigits[value / 16] + kDigits[value % 16] + ">";
    }

    static auto isByteName(const std::string &name) -> bool { return name.size() == 6 && name.starts_with("<0x") && name.ends_with('>'); }

    static auto toByte(const std::string &byteName) -> char { return static_cast<char>(std::stoi(byteName.substr(3, 2), nullptr, 16)); }

    bool m_always_add_space;
};

} // namespace transformers_lite
