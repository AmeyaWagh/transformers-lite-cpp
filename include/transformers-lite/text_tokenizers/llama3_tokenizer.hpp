#pragma once
#include <algorithm>
#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

#include "base_tokenizer.hpp"
#include "unicode.hpp"

namespace transformers_lite {

struct Llama3TokenizerOptions {
    bool is_chat_model = false; // whether the model knows the format of encodeChat()
    std::string system_prefix;  // text in front of every system message; from Llama 3.1 on, it contains the date
};

/**
 * @brief The tokenizer of Llama 3.
 *
 * Text to tokens, for example "I'm 12345 llamas!":
 *
 *  1. Split the text into words, see splitWords(). A space belongs to the word after it:
 *
 *         [I]  ['m]  [ ]  [123]  [45]  [ llamas]  [!]
 *
 *  2. If a whole word is in the vocabulary, that is its token. Here this is so for all words except " llamas".
 *
 *  3. Otherwise start from the bytes of the word, and join them, see mergePairs(). All 256 bytes are in the vocabulary,
 *     so any text can be encoded:
 *
 *         [ ]  [l]  [l]  [a]  [m]  [a]  [s]   →   [ ll]  [amas]
 *
 *     The result:
 *
 *         [I]  ['m]   [ ]   [123]  [45]   [ ll]  [amas]  [!]
 *         40   2846   220   4513   1774   9507   29189   0
 *
 * Tokens to text is easier: a token's name in the vocabulary is its text, so put them together.
 */
class Llama3Tokenizer : public BaseTokenizer {
 public:
    /** @param vocabulary tokens are bytes, so they may be incomplete characters */
    explicit Llama3Tokenizer(const Vocabulary &vocabulary, const Llama3TokenizerOptions &options = {})
        : BaseTokenizer(vocabulary, "<|begin_of_text|>", {"<|end_of_text|>", "<|eom_id|>", "<|eot_id|>"}, options.is_chat_model),
          m_system_prefix(options.system_prefix) {}

    [[nodiscard]] auto decodeToken(int token) const -> std::string override { return tokenName(token); }

    /**
     * @brief Split text into words. Together they are the whole text, nothing is left out.
     *
     * A word is the first of these that fits:
     *
     *  1. The end of a short form: 's 't 're 've 'm 'll 'd
     *  2. Letters, with at most one space or other character in front: "llamas", " llamas", "(llamas"
     *  3. One to three digits: "123", "45"
     *  4. Other characters, with at most one space in front and any newlines after them: "!", " ...\n"
     *  5. Whitespace up to its last newline. If it has none, all of it except one space, which goes to the next word
     *
     * Llama 3 defines this by a regular expression. std::regex can't run it, as it doesn't know the letters of all languages.
     */
    [[nodiscard]] static auto splitWords(std::string_view text) -> std::vector<std::string> {
        const std::vector<Utf8Char> characters = decodeUtf8(text);
        std::string types; // one for each character
        for (const Utf8Char &character : characters) {
            types += typeOf(character.code);
        }

        std::vector<std::string> words;
        for (size_t start = 0; start < types.size();) {
            const size_t end = findWordEnd(types, start);
            std::string word;
            for (; start < end; ++start) {
                word += characters[start].bytes;
            }
            words.push_back(word);
        }
        return words;
    }

 protected:
    [[nodiscard]] auto encodeText(std::string_view text) const -> std::vector<int> override {
        std::vector<int> tokens;
        for (const std::string &word : splitWords(text)) {
            if (hasToken(word)) {
                tokens.push_back(tokenId(word));
                continue;
            }
            std::vector<int> bytes;
            for (const char byte : word) {
                bytes.push_back(tokenId(std::string(1, byte)));
            }
            append(tokens, mergePairs(bytes));
        }
        return tokens;
    }

    /**
     * Each message has a header that says who wrote it. After the last header, the model writes its reply:
     *
     *     <|begin_of_text|><|start_header_id|>system<|end_header_id|>
     *
     *     Be brief.<|eot_id|><|start_header_id|>user<|end_header_id|>
     *
     *     What is a tensor?<|eot_id|><|start_header_id|>assistant<|end_header_id|>
     *
     */
    [[nodiscard]] auto encodeChat(std::string_view user, std::string_view system, bool isFirst) const -> std::vector<int> override {
        std::vector<int> tokens;
        const auto addHeader = [&](std::string_view role) {
            tokens.push_back(specialToken("<|start_header_id|>"));
            append(tokens, encodeText(role));
            tokens.push_back(specialToken("<|end_header_id|>"));
        };
        const auto addMessage = [&](std::string_view role, const std::string &message) {
            addHeader(role);
            append(tokens, encodeText("\n\n" + message));
            tokens.push_back(specialToken("<|eot_id|>"));
        };

        if (isFirst) {
            tokens.push_back(bosToken());
            if (const std::string message = m_system_prefix + strip(system); !message.empty()) {
                addMessage("system", message);
            }
        }
        addMessage("user", strip(user));
        addHeader("assistant");
        append(tokens, encodeText("\n\n"));
        return tokens;
    }

 private:
    // Types of characters. Letters from a to z stand for themselves, because the short forms need them.
    static constexpr std::string_view kLetters = "abcdefghijklmnopqrstuvwxyzL"; // L: any other letter
    static constexpr std::string_view kDigits = "0";
    static constexpr std::string_view kNewlines = "\n";
    static constexpr std::string_view kWhitespace = " \t\n"; // \t: any other whitespace
    static constexpr std::string_view kOthers = "'.";        // .: anything else

    static auto typeOf(uint32_t code) -> char {
        if (code == '\n' || code == '\r') {
            return '\n';
        }
        if (code == ' ' || code == '\'' || (code >= 'a' && code <= 'z')) {
            return static_cast<char>(code);
        }
        if (code >= 'A' && code <= 'Z') {
            return static_cast<char>(code - 'A' + 'a');
        }
        if (code == 0x17F) { // "ſ", an old way to write s
            return 's';
        }
        if (isLetter(code)) {
            return 'L';
        }
        if (isNumber(code)) {
            return '0';
        }
        return isSpace(code) ? '\t' : '.';
    }

    /** Where the word that begins at start ends. The numbers are those of splitWords(). */
    static auto findWordEnd(std::string_view types, size_t start) -> size_t {
        const auto isAt = [&](size_t i, std::string_view set) { return i < types.size() && set.find(types[i]) != std::string_view::npos; };
        const auto skip = [&](size_t i, std::string_view set) { return std::min(types.find_first_not_of(set, i), types.size()); };

        for (const std::string_view ending : {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"}) { // 1
            if (types.substr(start).starts_with(ending)) {
                return start + ending.size();
            }
        }
        const size_t letters = isAt(start, " \t'.") ? start + 1 : start; // 2
        if (isAt(letters, kLetters)) {
            return skip(letters, kLetters);
        }
        if (isAt(start, kDigits)) { // 3
            return std::min(skip(start, kDigits), start + 3);
        }
        const size_t others = isAt(start, " ") ? start + 1 : start; // 4
        if (isAt(others, kOthers)) {
            return skip(skip(others, kOthers), kNewlines);
        }
        const size_t end = skip(start, kWhitespace); // 5
        if (const size_t newline = types.substr(start, end - start).rfind('\n'); newline != std::string_view::npos) {
            return start + newline + 1;
        }
        const bool leaves_one = end < types.size() && end - start > 1;
        return leaves_one ? end - 1 : end;
    }

    std::string m_system_prefix;
};

} // namespace transformers_lite
