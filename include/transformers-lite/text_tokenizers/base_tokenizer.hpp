#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace transformers_lite {

/** @brief What a tokenizer learned from its training texts. AutoTokenizer reads it from a file. */
struct Vocabulary {
    std::unordered_map<std::string, int> tokens;             // the number (id) of each token
    std::vector<std::pair<std::string, std::string>> merges; // pairs of tokens to join, the most important ones first
    std::unordered_map<std::string, int> special_tokens;     // such as "<s>", which never stand for text
};

/**
 * @brief Base class of the tokenizers, which turn text into the numbers a model works with, and back.
 *
 *     const auto tokenizer = AutoTokenizer::fromPretrained("path/to/Llama-3.2-1B-Instruct");
 *     std::vector<int> tokens = tokenizer->encode("Hello world");
 *     std::string text = tokenizer->decode(tokens);
 *
 * This class has what all tokenizers share: looking up tokens, and joining them with mergePairs(). How a model prepares
 * its text is in the derived classes. Llama2Tokenizer is a good one to read first.
 *
 * To add another kind, derive from it and implement encodeText(), decodeToken() and encodeChat().
 */
class BaseTokenizer {
 public:
    virtual ~BaseTokenizer() = default;
    BaseTokenizer(const BaseTokenizer &) = delete;
    BaseTokenizer &operator=(const BaseTokenizer &) = delete;
    BaseTokenizer(BaseTokenizer &&) = delete;
    BaseTokenizer &operator=(BaseTokenizer &&) = delete;

    /**
     * @brief Turn UTF-8 text into tokens.
     *
     * Names of special tokens in the text, such as "</s>", are treated like any other text. So what a user types can't
     * end a message or start a new one. (Hugging Face turns them into the special tokens.)
     *
     * @param addBos start with the token that marks the beginning of a text, which models expect once at the start. Without
     *        effect if the model has no such token
     */
    [[nodiscard]] auto encode(std::string_view text, bool addBos = true) const -> std::vector<int> {
        std::vector<int> tokens;
        if (addBos && m_bos) {
            tokens.push_back(*m_bos);
        }
        append(tokens, encodeText(text));
        return tokens;
    }

    /** @brief Turn tokens back into text, without special tokens. */
    [[nodiscard]] virtual auto decode(std::span<const int> tokens) const -> std::string {
        std::string text;
        for (const int token : tokens) {
            text += decodeToken(token);
        }
        return text;
    }

    /**
     * @brief The text of one token, for printing a reply while it is generated. Empty for special tokens.
     *
     * A character such as an emoji can be split over several tokens. Each then returns only some of its bytes.
     */
    [[nodiscard]] virtual auto decodeToken(int token) const -> std::string = 0;

    /**
     * @brief Turn a user's message into tokens in the model's chat format, up to where its reply starts.
     *
     * @param user    what the user wrote
     * @param system  instructions for the whole conversation, may be empty; only used in the first turn
     * @param isFirst whether this message starts a conversation
     * @throws std::runtime_error if the model has no chat format, or one we don't know
     */
    [[nodiscard]] auto encodeChatTurn(std::string_view user, std::string_view system, bool isFirst) const -> std::vector<int> {
        if (!m_is_chat_model) {
            throw std::runtime_error("this is not a chat model, or it uses a chat format that we don't know");
        }
        return encodeChat(user, system, isFirst);
    }

    /** @brief Tokens with which a model ends its text or its reply. The last one ends a reply in a chat. */
    [[nodiscard]] auto stopTokens() const -> const std::vector<int> & { return m_stop_tokens; }

    [[nodiscard]] auto isStopToken(int token) const -> bool { return std::ranges::find(m_stop_tokens, token) != m_stop_tokens.end(); }

 protected:
    /**
     * @param bos         name of the special token that marks the beginning of a text, or "" if the model has none
     * @param stopTokens  names of the special tokens that end a text; those that the model doesn't have are left out
     * @param isChatModel whether the model knows the format of encodeChat()
     */
    BaseTokenizer(const Vocabulary &vocabulary, const std::string &bos, const std::vector<std::string> &stopTokens, bool isChatModel)
        : m_ids(vocabulary.tokens), m_special_tokens(vocabulary.special_tokens), m_is_chat_model(isChatModel) {
        if (!bos.empty()) {
            m_bos = specialToken(bos);
        }
        for (const auto &[name, id] : vocabulary.tokens) {
            m_names.resize(std::max(m_names.size(), static_cast<size_t>(id) + 1));
            m_names[static_cast<size_t>(id)] = m_special_tokens.contains(name) ? "" : name;
        }
        for (const auto &[left, right] : vocabulary.merges) {
            const int left_id = tokenId(left);
            const int right_id = tokenId(right);
            m_merges.emplace(pairKey(left_id, right_id), Merge{m_merges.size(), left_id, right_id, tokenId(left + right)});
        }
        for (const std::string &name : stopTokens) {
            if (m_special_tokens.contains(name)) {
                m_stop_tokens.push_back(specialToken(name));
            }
        }
    }

    /** @brief Turn text into tokens, without any special tokens. */
    [[nodiscard]] virtual auto encodeText(std::string_view text) const -> std::vector<int> = 0;

    /** @brief See encodeChatTurn(). */
    [[nodiscard]] virtual auto encodeChat(std::string_view user, std::string_view system, bool isFirst) const -> std::vector<int> = 0;

    /**
     * @brief Byte pair encoding (BPE): join neighboring tokens into longer ones, until no pair can be joined.
     *
     * When a tokenizer is trained, it starts from single characters and again and again joins the pair that is most
     * frequent in its training texts. The list of these pairs is Vocabulary::merges. To encode a text, we repeat this:
     *
     *  1. Of all neighboring tokens, find the pair that comes first in the list.
     *  2. Join it everywhere in the text.
     *
     * For example, with Llama 2 (the numbers are positions in its list):
     *
     *     ▁  h  e  l  l  o
     *     ▁  h  el  l  o       e + l        39
     *     ▁h  el  l  o         ▁ + h        44
     *     ▁h  el  lo           l + o       209
     *     ▁hel  lo             ▁h + el    1541
     *     ▁hello               ▁hel + lo 46599
     */
    [[nodiscard]] auto mergePairs(std::vector<int> tokens) const -> std::vector<int> {
        while (const Merge *merge = findFirstMerge(tokens)) {
            size_t count = 0; // tokens after joining, which are written over the old ones
            for (size_t i = 0; i < tokens.size(); ++i) {
                if (i + 1 < tokens.size() && tokens[i] == merge->left && tokens[i + 1] == merge->right) {
                    tokens[count++] = merge->joined;
                    ++i; // skip the right one
                } else {
                    tokens[count++] = tokens[i];
                }
            }
            tokens.resize(count);
        }
        return tokens;
    }

    /**
     * @brief Turn a word into tokens, for vocabularies whose tokens are bytes.
     *
     * If the whole word is in the vocabulary, that is its token. Otherwise this starts from the bytes of the word, which are
     * always in the vocabulary, and joins them with mergePairs().
     */
    [[nodiscard]] auto encodeWord(const std::string &word) const -> std::vector<int> {
        if (hasToken(word)) {
            return {tokenId(word)};
        }
        std::vector<int> bytes;
        for (const char byte : word) {
            bytes.push_back(tokenId(std::string(1, byte)));
        }
        return mergePairs(bytes);
    }

    [[nodiscard]] auto hasToken(const std::string &name) const -> bool { return m_ids.contains(name); }

    /** @brief The id of a token. Throws std::runtime_error if there is no such token. */
    [[nodiscard]] auto tokenId(const std::string &name) const -> int { return find(m_ids, name); }

    /** @brief The id of a special token. Throws std::runtime_error if there is no such token. */
    [[nodiscard]] auto specialToken(const std::string &name) const -> int { return find(m_special_tokens, name); }

    /** @brief The name of a token in the vocabulary, or "" for special tokens. */
    [[nodiscard]] auto tokenName(int token) const -> std::string {
        const auto index = static_cast<size_t>(token);
        return index < m_names.size() ? m_names[index] : "";
    }

    static void append(std::vector<int> &tokens, const std::vector<int> &more) { tokens.insert(tokens.end(), more.begin(), more.end()); }

 private:
    struct Merge {
        size_t position; // in the list of merges
        int left;
        int right;
        int joined;
    };

    /** The merge that comes first in the list, of those that apply to any neighboring tokens. Null if there is none. */
    [[nodiscard]] auto findFirstMerge(const std::vector<int> &tokens) const -> const Merge * {
        const Merge *first = nullptr;
        for (size_t i = 0; i + 1 < tokens.size(); ++i) {
            const auto found = m_merges.find(pairKey(tokens[i], tokens[i + 1]));
            if (found != m_merges.end() && (first == nullptr || found->second.position < first->position)) {
                first = &found->second;
            }
        }
        return first;
    }

    static auto pairKey(int left, int right) -> uint64_t { return (static_cast<uint64_t>(left) << 32) | static_cast<uint64_t>(right); }

    static auto find(const std::unordered_map<std::string, int> &ids, const std::string &name) -> int {
        const auto found = ids.find(name);
        if (found == ids.end()) {
            throw std::runtime_error("the vocabulary has no token '" + name + "'");
        }
        return found->second;
    }

    std::unordered_map<std::string, int> m_ids;            // by name
    std::unordered_map<std::string, int> m_special_tokens; // by name
    std::vector<std::string> m_names;                      // by id
    std::unordered_map<uint64_t, Merge> m_merges;          // by pairKey()
    std::optional<int> m_bos;
    std::vector<int> m_stop_tokens;
    bool m_is_chat_model;
};

} // namespace transformers_lite
