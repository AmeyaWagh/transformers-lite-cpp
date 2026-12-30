#pragma once
#include <array>
#include <charconv>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "base_tokenizer.hpp"
#include "unicode.hpp"

namespace transformers_lite {

struct Llama2TokenizerOptions {
    bool always_add_space = true; // put a space in front of the text even if it already starts with one
    bool is_chat_model = false;   // whether the model knows the format of encodeChatTurn()
};

/**
 * @brief The tokenizer of Llama 2.
 *
 * It starts from the characters of the whole text, with "▁" for each space and one more in front, and joins them by
 * byte pair encoding. A character that is not in the vocabulary becomes one token per byte.
 */
class Llama2Tokenizer : public BaseTokenizer {
 public:
    inline static const std::string kSpace = "\xE2\x96\x81"; // "▁", which stands for a space

    explicit Llama2Tokenizer(const Vocabulary &vocabulary, const Llama2TokenizerOptions &options = {})
        : m_merges(vocabulary), m_pieces(vocabulary.tokens.size()), m_ids(vocabulary.tokens), m_bos(vocabulary.id("<s>")), m_options(options) {
        for (const auto &[token, id] : vocabulary.tokens) {
            const bool is_special = vocabulary.special_tokens.contains(token);
            m_pieces.at(static_cast<size_t>(id)) = is_special ? "" : toText(token);
        }
        for (size_t byte = 0; byte < m_byte_tokens.size(); ++byte) {
            m_byte_tokens[byte] = vocabulary.id(byteName(byte));
        }
        setStopTokens({vocabulary.id("</s>")});
    }

    [[nodiscard]] auto bosToken() const -> int override { return m_bos; }

    [[nodiscard]] auto decode(std::span<const int> tokens) const -> std::string override {
        std::string text = BaseTokenizer::decode(tokens);
        return text.starts_with(' ') ? text.substr(1) : text; // the one that encodeText() adds
    }

    [[nodiscard]] auto decodeToken(int token) const -> std::string override { return m_pieces.at(static_cast<size_t>(token)); }

    [[nodiscard]] auto encodeChatTurn(std::string_view user, std::string_view system, bool isFirst) const -> std::vector<int> override {
        if (!m_options.is_chat_model) {
            throw std::runtime_error("this model does not use the chat format of Llama 2, or is not a chat model");
        }
        std::string message(user);
        if (isFirst && !system.empty()) {
            message = "<<SYS>>\n" + std::string(system) + "\n<</SYS>>\n\n" + message;
        }
        return encode("[INST] " + strip(message) + " [/INST]");
    }

 protected:
    void encodeText(std::string_view text, std::vector<int> &tokens) const override {
        if (text.empty()) {
            return;
        }
        std::vector<int> parts;
        parts.reserve(text.size() + 1);
        if (m_options.always_add_space || !(text.starts_with(' ') || text.starts_with(kSpace))) {
            parts.push_back(m_ids.at(kSpace));
        }
        for (const Utf8Char &c : decodeUtf8(text)) {
            const std::string_view bytes = text.substr(c.begin, c.length);
            if (const auto found = m_ids.find(bytes == " " ? kSpace : std::string(bytes)); found != m_ids.end()) {
                parts.push_back(found->second);
            } else {
                for (const char byte : bytes) {
                    parts.push_back(m_byte_tokens.at(static_cast<unsigned char>(byte)));
                }
            }
        }
        m_merges.apply(parts);
        tokens.insert(tokens.end(), parts.begin(), parts.end());
    }

 private:
    static auto byteName(size_t byte) -> std::string {
        constexpr std::string_view kDigits = "0123456789ABCDEF";
        return std::string("<0x") + kDigits[byte / 16] + kDigits[byte % 16] + ">";
    }

    /** The text of a token of the vocabulary: spaces for "▁", and a single byte for names like "<0x0A>". */
    static auto toText(const std::string &token) -> std::string {
        if (token.size() == 6 && token.starts_with("<0x") && token.ends_with('>')) {
            unsigned int byte = 0;
            std::from_chars(token.data() + 3, token.data() + 5, byte, 16);
            return {static_cast<char>(byte)};
        }
        std::string text = token;
        for (size_t at = text.find(kSpace); at != std::string::npos; at = text.find(kSpace, at)) {
            text.replace(at, kSpace.size(), " ");
        }
        return text;
    }

    BytePairMerges m_merges;
    std::vector<std::string> m_pieces;          // text of each token
    std::unordered_map<std::string, int> m_ids; // by the name in the vocabulary
    std::array<int, 256> m_byte_tokens{};       // for characters that are not in the vocabulary
    int m_bos;
    Llama2TokenizerOptions m_options;
};

} // namespace transformers_lite
