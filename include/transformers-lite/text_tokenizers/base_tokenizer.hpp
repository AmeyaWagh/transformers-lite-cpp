#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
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
    std::unordered_map<std::string, int> tokens;             // the number of each token
    std::vector<std::pair<std::string, std::string>> merges; // tokens to join, see BytePairMerges
    std::unordered_map<std::string, int> special_tokens;     // such as "<s>", which never stand for text

    /** @brief The number of a token. Throws std::runtime_error if there is no such token. */
    [[nodiscard]] auto id(const std::string &token) const -> int {
        const auto found = tokens.find(token);
        if (found == tokens.end()) {
            throw std::runtime_error("the vocabulary has no token '" + token + "'");
        }
        return found->second;
    }
};

/**
 * @brief Base class of the tokenizers, which turn text into the numbers a model works with, and back.
 *
 *     const auto tokenizer = AutoTokenizer::fromPretrained("path/to/Llama-3.2-1B-Instruct");
 *     std::vector<int> tokens = tokenizer->encode("Hello world");
 *     std::string text = tokenizer->decode(tokens);
 *
 * To add another kind, derive from it and implement encodeText(), decodeToken() and, for chat models, encodeChatTurn().
 */
class BaseTokenizer {
 public:
    BaseTokenizer() = default;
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
     * @param addBos start with the token that marks the beginning of a text, which models expect once at the start
     */
    [[nodiscard]] auto encode(std::string_view text, bool addBos = true) const -> std::vector<int> {
        std::vector<int> tokens;
        if (addBos) {
            tokens.push_back(bosToken());
        }
        encodeText(text, tokens);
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
     * @param user   what the user wrote
     * @param system instructions for the whole conversation, may be empty; only used in the first turn
     * @param isFirst whether this message starts a conversation
     * @throws std::runtime_error if the model has no chat format, or one we don't know
     */
    [[nodiscard]] virtual auto encodeChatTurn(std::string_view user, std::string_view system, bool isFirst) const -> std::vector<int> = 0;

    /** @brief The token that marks the beginning of a text. */
    [[nodiscard]] virtual auto bosToken() const -> int = 0;

    /** @brief Tokens with which a model ends its text or its reply. The last one ends a reply in a chat. */
    [[nodiscard]] auto stopTokens() const -> const std::vector<int> & { return m_stop_tokens; }

    [[nodiscard]] auto isStopToken(int token) const -> bool { return std::ranges::find(m_stop_tokens, token) != m_stop_tokens.end(); }

 protected:
    /** @brief Add the tokens of text to tokens. */
    virtual void encodeText(std::string_view text, std::vector<int> &tokens) const = 0;

    void setStopTokens(std::vector<int> tokens) { m_stop_tokens = std::move(tokens); }

 private:
    std::vector<int> m_stop_tokens;
};

/**
 * @brief Byte pair encoding: joins neighboring tokens into longer ones, by a fixed list of merges.
 *
 * The list is learned when the tokenizer is trained. Merges that come first in it are done first:
 *
 *     h e l l o   →   he l l o   →   he ll o   →   hello
 */
class BytePairMerges {
 public:
    explicit BytePairMerges(const Vocabulary &vocabulary) {
        for (const auto &[left, right] : vocabulary.merges) {
            m_merges.emplace(Pair{vocabulary.id(left), vocabulary.id(right)}, Merge{m_merges.size(), vocabulary.id(left + right)});
        }
    }

    /** @brief Join tokens until no merge applies. */
    void apply(std::vector<int> &tokens) const {
        while (true) {
            // Find the pair whose merge comes first in the list.
            Pair best;
            Merge merge{.rank = std::numeric_limits<size_t>::max(), .token = 0};
            for (size_t i = 0; i + 1 < tokens.size(); ++i) {
                const Pair pair{tokens[i], tokens[i + 1]};
                if (const auto found = m_merges.find(pair); found != m_merges.end() && found->second.rank < merge.rank) {
                    best = pair;
                    merge = found->second;
                }
            }
            if (merge.rank == std::numeric_limits<size_t>::max()) {
                return;
            }
            // Join it everywhere, from left to right.
            size_t count = 0;
            for (size_t i = 0; i < tokens.size(); ++i) {
                const bool is_best = i + 1 < tokens.size() && Pair{tokens[i], tokens[i + 1]} == best;
                tokens[count++] = is_best ? merge.token : tokens[i];
                i += is_best ? 1 : 0;
            }
            tokens.resize(count);
        }
    }

 private:
    using Pair = std::pair<int, int>;
    struct Merge {
        size_t rank; // position in the list
        int token;   // the joined token
    };
    struct PairHash {
        auto operator()(const Pair &pair) const -> size_t { return (static_cast<size_t>(pair.first) << 32) ^ static_cast<size_t>(pair.second); }
    };

    std::unordered_map<Pair, Merge, PairHash> m_merges;
};

} // namespace transformers_lite
