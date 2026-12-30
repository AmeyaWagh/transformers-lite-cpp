#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "base_tokenizer.hpp"
#include "unicode.hpp"

namespace transformers_lite {

namespace detail {

/** @brief The regular expression by which Llama 3 splits text into words. splitWords() does the same. */
inline constexpr std::string_view kLlama3SplitPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

/**
 * @brief Splits text by kLlama3SplitPattern. std::regex can't, because it doesn't know Unicode's letters and numbers.
 *
 * There is one function per alternative of the pattern. Each returns where its match ends, or start if there is none.
 */
class Llama3WordSplitter {
 public:
    explicit Llama3WordSplitter(std::string_view text) : m_text(text), m_chars(decodeUtf8(text)) {
        m_types.reserve(m_chars.size());
        for (const Utf8Char &c : m_chars) {
            m_types.push_back(typeOf(c.code));
        }
    }

    [[nodiscard]] auto split() const -> std::vector<std::string_view> {
        std::vector<std::string_view> words;
        for (size_t start = 0; start < m_chars.size();) {
            size_t end = start;
            for (const auto match : {&Llama3WordSplitter::contraction, &Llama3WordSplitter::letters, &Llama3WordSplitter::numbers,
                                     &Llama3WordSplitter::punctuation, &Llama3WordSplitter::whitespace}) {
                end = (this->*match)(start);
                if (end > start) {
                    break;
                }
            }
            const Utf8Char &last = m_chars[end - 1];
            words.push_back(m_text.substr(m_chars[start].begin, last.begin + last.length - m_chars[start].begin));
            start = end;
        }
        return words;
    }

 private:
    enum class Type : uint8_t { kLetter, kNumber, kNewline, kSpace, kOther }; // kSpace: whitespace except \r and \n

    static auto typeOf(uint32_t code) -> Type {
        if (code == '\r' || code == '\n') {
            return Type::kNewline;
        }
        if (isLetter(code)) {
            return Type::kLetter;
        }
        if (isNumber(code)) {
            return Type::kNumber;
        }
        return isSpace(code) ? Type::kSpace : Type::kOther;
    }

    [[nodiscard]] auto is(size_t i, Type type) const -> bool { return i < m_types.size() && m_types[i] == type; }

    [[nodiscard]] auto skip(size_t i, Type type) const -> size_t {
        while (is(i, type)) {
            ++i;
        }
        return i;
    }

    // (?i:'s|'t|'re|'ve|'m|'ll|'d)
    [[nodiscard]] auto contraction(size_t start) const -> size_t {
        if (m_chars[start].code != '\'') {
            return start;
        }
        const char32_t a = lowerCase(start + 1);
        const char32_t b = lowerCase(start + 2);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') {
            return start + 2;
        }
        return (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') ? start + 3 : start;
    }

    // [^\r\n\p{L}\p{N}]?\p{L}+
    [[nodiscard]] auto letters(size_t start) const -> size_t {
        const size_t first = start + (is(start, Type::kSpace) || is(start, Type::kOther) ? 1 : 0);
        return is(first, Type::kLetter) ? skip(first, Type::kLetter) : start;
    }

    // \p{N}{1,3}
    [[nodiscard]] auto numbers(size_t start) const -> size_t { return std::min(skip(start, Type::kNumber), start + 3); }

    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    [[nodiscard]] auto punctuation(size_t start) const -> size_t {
        const size_t first = start + (m_chars[start].code == ' ' ? 1 : 0);
        return is(first, Type::kOther) ? skip(skip(first, Type::kOther), Type::kNewline) : start;
    }

    // \s*[\r\n]+|\s+(?!\S)|\s+
    [[nodiscard]] auto whitespace(size_t start) const -> size_t {
        size_t end = start;
        size_t after_newline = start;
        for (; is(end, Type::kSpace) || is(end, Type::kNewline); ++end) {
            after_newline = is(end, Type::kNewline) ? end + 1 : after_newline;
        }
        if (after_newline > start) {
            return after_newline;
        }
        const bool leaves_one = end < m_chars.size() && end - start > 1; // the last space belongs to the next word
        return leaves_one ? end - 1 : end;
    }

    [[nodiscard]] auto lowerCase(size_t i) const -> char32_t {
        const char32_t code = i < m_chars.size() ? m_chars[i].code : 0;
        if (code == 0x17F) { // "ſ", an old form of s
            return 's';
        }
        return code >= 'A' && code <= 'Z' ? code - 'A' + 'a' : code;
    }

    std::string_view m_text;
    std::vector<Utf8Char> m_chars;
    std::vector<Type> m_types;
};

} // namespace detail

struct Llama3TokenizerOptions {
    bool look_up_words = true;  // use the token of a whole word if there is one, without merging
    bool is_chat_model = false; // whether the model knows the format of encodeChatTurn()
    bool add_dates = false;     // start the system message with two dates, as Llama 3.1 and later do
};

/**
 * @brief The tokenizer of Llama 3.
 *
 * It splits the text into words, and joins the bytes of each word by byte pair encoding.
 */
class Llama3Tokenizer : public BaseTokenizer {
 public:
    static constexpr std::string_view kKnowledgeDate = "Cutting Knowledge Date: December 2023";

    /** @param vocabulary tokens are bytes, so they may be incomplete characters */
    explicit Llama3Tokenizer(const Vocabulary &vocabulary, const Llama3TokenizerOptions &options = {})
        : m_merges(vocabulary), m_pieces(vocabulary.tokens.size()), m_ids(vocabulary.tokens), m_special_tokens(vocabulary.special_tokens),
          m_bos(specialToken("<|begin_of_text|>")), m_options(options) {
        for (const auto &[token, id] : vocabulary.tokens) {
            m_pieces.at(static_cast<size_t>(id)) = token;
        }
        for (size_t byte = 0; byte < m_byte_tokens.size(); ++byte) {
            m_byte_tokens[byte] = vocabulary.id(std::string(1, static_cast<char>(byte)));
        }
        std::vector<int> stop_tokens;
        for (const char *name : {"<|end_of_text|>", "<|eom_id|>", "<|eot_id|>"}) {
            if (const auto found = m_special_tokens.find(name); found != m_special_tokens.end()) {
                stop_tokens.push_back(found->second);
            }
        }
        setStopTokens(std::move(stop_tokens));
    }

    [[nodiscard]] auto bosToken() const -> int override { return m_bos; }

    [[nodiscard]] auto decodeToken(int token) const -> std::string override {
        const auto index = static_cast<size_t>(token);
        return index < m_pieces.size() ? m_pieces[index] : ""; // special tokens come after the others
    }

    [[nodiscard]] auto encodeChatTurn(std::string_view user, std::string_view system, bool isFirst) const -> std::vector<int> override {
        if (!m_options.is_chat_model) {
            throw std::runtime_error("this model does not use the chat format of Llama 3, or is not a chat model");
        }
        std::vector<int> tokens;
        if (isFirst) {
            tokens.push_back(m_bos);
            const std::string dates = m_options.add_dates ? std::string(kKnowledgeDate) + "\nToday Date: " + today() + "\n\n" : "";
            if (const std::string text = dates + strip(system); !text.empty()) {
                addMessage("system", text, tokens);
            }
        }
        addMessage("user", strip(user), tokens);
        addHeader("assistant", tokens);
        encodeText("\n\n", tokens);
        return tokens;
    }

 protected:
    void encodeText(std::string_view text, std::vector<int> &tokens) const override {
        std::vector<int> parts;
        for (const std::string_view word : detail::Llama3WordSplitter(text).split()) {
            if (m_options.look_up_words) {
                if (const auto found = m_ids.find(std::string(word)); found != m_ids.end()) {
                    tokens.push_back(found->second);
                    continue;
                }
            }
            parts.clear();
            for (const char byte : word) {
                parts.push_back(m_byte_tokens.at(static_cast<unsigned char>(byte)));
            }
            m_merges.apply(parts);
            tokens.insert(tokens.end(), parts.begin(), parts.end());
        }
    }

 private:
    void addHeader(std::string_view role, std::vector<int> &tokens) const {
        tokens.push_back(specialToken("<|start_header_id|>"));
        encodeText(role, tokens);
        tokens.push_back(specialToken("<|end_header_id|>"));
    }

    void addMessage(std::string_view role, const std::string &text, std::vector<int> &tokens) const {
        addHeader(role, tokens);
        encodeText("\n\n" + text, tokens);
        tokens.push_back(specialToken("<|eot_id|>"));
    }

    [[nodiscard]] auto specialToken(const std::string &name) const -> int {
        const auto found = m_special_tokens.find(name);
        if (found == m_special_tokens.end()) {
            throw std::runtime_error("the vocabulary has no special token '" + name + "'");
        }
        return found->second;
    }

    /** For example "29 Dec 2026". */
    static auto today() -> std::string {
        constexpr std::string_view kMonths = "JanFebMarAprMayJunJulAugSepOctNovDec"; // strftime would use the user's language
        const std::time_t now = std::time(nullptr);
        const std::tm date = *std::localtime(&now); // NOLINT(concurrency-mt-unsafe)
        const std::string day = std::to_string(date.tm_mday);
        return (day.size() < 2 ? "0" : "") + day + " " + std::string(kMonths.substr(static_cast<size_t>(date.tm_mon) * 3, 3)) + " " +
               std::to_string(date.tm_year + 1900);
    }

    BytePairMerges m_merges;
    std::vector<std::string> m_pieces;                     // bytes of each token
    std::unordered_map<std::string, int> m_ids;            // the reverse
    std::unordered_map<std::string, int> m_special_tokens; // by name
    std::array<int, 256> m_byte_tokens{};                  // what each word starts from
    int m_bos;
    Llama3TokenizerOptions m_options;
};

} // namespace transformers_lite
