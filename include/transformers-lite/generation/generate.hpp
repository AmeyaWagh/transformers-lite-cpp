#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../core/ops.hpp"
#include "../core/tensor.hpp"

namespace transformers_lite {

/** @brief How to choose the next token. The names and the order they are applied in are those of Hugging Face's generate. */
struct SamplerOptions {
    float repetition_penalty = 1;                // above 1, tokens that already appeared become less likely
    float temperature = 1;                       // below 1 makes likely tokens even more likely; 0 always takes the most likely one
    int top_k = 0;                               // choose only among this many of the most likely tokens; 0 means all
    float top_p = 1;                             // choose only among the most likely tokens that together reach this probability
    std::optional<uint64_t> seed = std::nullopt; // the same seed gives the same choices; without one, they differ every time
};

namespace detail {
inline constexpr float kExcluded = -std::numeric_limits<float>::infinity(); // logit of a token that can't be chosen
} // namespace detail

/** @brief Turn logits, a model's raw output, into probabilities that add up to 1. */
[[nodiscard]] inline auto toProbabilities(std::span<const float> logits) -> std::vector<float> {
    std::vector<float> probabilities(logits.begin(), logits.end());
    Ops<CPU, float>::softmax(probabilities.data(), probabilities.size());
    return probabilities;
}

/** @brief Make the tokens in previous less likely, if penalty is above 1. Counts each token once. */
inline void applyRepetitionPenalty(std::span<float> logits, std::span<const int> previous, float penalty) {
    for (const int token : std::set<int>(previous.begin(), previous.end())) {
        float &logit = logits[static_cast<size_t>(token)];
        logit = logit < 0 ? logit * penalty : logit / penalty;
    }
}

/** @brief Divide by the temperature, which makes the probabilities more even above 1, and less even below 1. */
inline void applyTemperature(std::span<float> logits, float temperature) {
    std::ranges::for_each(logits, [&](float &logit) { logit /= temperature; });
}

/** @brief Exclude all but the topK most likely tokens. Keeps more if several are equally likely. */
inline void applyTopK(std::span<float> logits, size_t topK) {
    if (topK == 0 || topK >= logits.size()) {
        return;
    }
    std::vector<float> sorted(logits.begin(), logits.end());
    const auto last_kept = sorted.begin() + static_cast<std::ptrdiff_t>(topK) - 1;
    std::ranges::nth_element(sorted, last_kept, std::greater<>());
    std::ranges::replace_if(logits, [&](float logit) { return logit < *last_kept; }, detail::kExcluded);
}

/** @brief Keep only the most likely tokens, as many as it takes for their probabilities to add up to topP. */
inline void applyTopP(std::span<float> logits, float topP) {
    if (topP >= 1) {
        return;
    }
    const std::vector<float> probabilities = toProbabilities(logits);
    // Tokens this unlikely can't be kept, because even all tokens together would then add up to less than 1 - topP.
    // Leaving them out first makes sorting much faster.
    const float cutoff = (1 - topP) / static_cast<float>(logits.size());
    std::vector<size_t> tokens;
    for (size_t i = 0; i < probabilities.size(); ++i) {
        if (probabilities[i] >= cutoff) {
            tokens.push_back(i);
        }
    }
    std::ranges::sort(tokens, [&](size_t a, size_t b) { return probabilities[a] > probabilities[b]; });

    std::vector<float> kept(logits.size(), detail::kExcluded);
    float sum = 0;
    for (const size_t token : tokens) {
        kept[token] = logits[token];
        sum += probabilities[token];
        if (sum >= topP) {
            break;
        }
    }
    std::ranges::copy(kept, logits.begin());
}

/**
 * @brief Chooses the next token from a model's output.
 *
 *     Sampler sampler({.temperature = 0.6F, .top_p = 0.9F, .seed = 42});
 *     int token = sampler(logits);
 */
class Sampler {
 public:
    /** @throws std::invalid_argument if an option is out of range */
    explicit Sampler(const SamplerOptions &options = {}) : m_options(options), m_generator(options.seed ? *options.seed : std::random_device{}()) {
        const bool is_valid = options.repetition_penalty > 0 && options.temperature >= 0 && options.top_k >= 0 && options.top_p > 0;
        if (!is_valid) { // also for NaN
            throw std::invalid_argument("Sampler: repetition_penalty and top_p must be positive, and temperature and top_k not negative");
        }
    }

    /**
     * @brief Choose the next token.
     *
     * @param logits   the model's output for the last token, (vocab_size,)
     * @param previous tokens so far, for repetition_penalty
     */
    [[nodiscard]] auto sample(const TensorView<float> &logits, std::span<const int> previous = {}) -> int {
        std::vector<float> scores(logits.data(), logits.data() + logits.size());
        if (m_options.repetition_penalty != 1) {
            applyRepetitionPenalty(scores, previous, m_options.repetition_penalty);
        }
        if (m_options.temperature == 0) {
            return static_cast<int>(std::ranges::max_element(scores) - scores.begin());
        }
        applyTemperature(scores, m_options.temperature);
        applyTopK(scores, static_cast<size_t>(m_options.top_k));
        applyTopP(scores, m_options.top_p);
        return draw(scores);
    }
    [[nodiscard]] auto operator()(const TensorView<float> &logits, std::span<const int> previous = {}) -> int { return sample(logits, previous); }

 private:
    auto draw(std::span<const float> logits) -> int {
        const std::vector<float> probabilities = toProbabilities(logits);
        // std::uniform_real_distribution gives other numbers with every standard library
        double remaining = static_cast<double>(m_generator() >> 11) * 0x1p-53; // in [0, 1)
        size_t chosen = 0;
        for (size_t i = 0; i < probabilities.size(); ++i) {
            if (logits[i] == detail::kExcluded) {
                continue;
            }
            chosen = i; // stays at the last possible token if the sum is slightly below 1
            remaining -= static_cast<double>(probabilities[i]);
            if (remaining < 0) {
                break;
            }
        }
        return static_cast<int>(chosen);
    }

    SamplerOptions m_options;
    std::mt19937_64 m_generator;
};

struct GenerateOptions {
    size_t max_new_tokens = 0;    // 0 means until a stop token or the maximum sequence length
    std::vector<int> stop_tokens; // stop after any of these, see BaseTokenizer::stopTokens()
    size_t start_pos = 0;         // position of the first prompt token, to continue a sequence that the model has in its cache
};

/**
 * @brief Continue a prompt, one token at a time.
 *
 * To continue the sequence later, start the next prompt with the last token returned here, which the model has not
 * processed yet, at start_pos + prompt.size() + (number of returned tokens) - 1.
 *
 * @param model   a Transformer or AutoModel
 * @param prompt  tokens to continue, at least one
 * @param sampler chooses each token. For repetition_penalty, only this call's tokens count
 * @param onToken called with each new token except a stop token, for example to print it
 * @return the new tokens, including the stop token if there was one
 * @throws std::invalid_argument if the prompt is empty or longer than the maximum sequence length
 */
template <class Model, class OnToken>
auto generate(Model &model, const std::vector<int> &prompt, Sampler &sampler, const GenerateOptions &options, OnToken onToken) -> std::vector<int> {
    const auto seq_len = static_cast<size_t>(model.getConfig().seq_len);
    if (prompt.empty() || options.start_pos + prompt.size() > seq_len) {
        throw std::invalid_argument("generate: the prompt must have at least one token and end within the maximum sequence length, " + std::to_string(seq_len));
    }

    std::vector<int> tokens = prompt; // the prompt followed by the new tokens
    size_t processed = 0;
    while (true) {
        // The model returns logits for every token it gets, so give it a long prompt in parts to save memory.
        constexpr size_t kMaxTokens = 128;
        TensorView<float> logits;
        while (processed < tokens.size()) {
            const size_t count = std::min(kMaxTokens, tokens.size() - processed);
            const TensorView<int> input(tokens.data() + processed, Shape(count));
            logits = model.forward(input, static_cast<int>(options.start_pos + processed)).slice(count - 1); // (vocab_size,), for the last token
            processed += count;
        }

        const int token = sampler(logits, tokens);
        tokens.push_back(token);
        if (std::ranges::find(options.stop_tokens, token) != options.stop_tokens.end()) {
            break;
        }
        onToken(token);
        const size_t new_tokens = tokens.size() - prompt.size();
        if (new_tokens == options.max_new_tokens || options.start_pos + processed == seq_len) {
            break;
        }
    }
    return {tokens.begin() + static_cast<std::ptrdiff_t>(prompt.size()), tokens.end()};
}

/** @brief Same, without a function to call for each token. */
template <class Model>
auto generate(Model &model, const std::vector<int> &prompt, Sampler &sampler, const GenerateOptions &options = {}) -> std::vector<int> {
    return generate(model, prompt, sampler, options, [](int) {});
}

} // namespace transformers_lite
