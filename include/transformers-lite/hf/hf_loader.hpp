#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "../core/dtype.hpp"
#include "../core/init.hpp"
#include "../core/rope.hpp"
#include "../core/state_dict.hpp"
#include "../core/tensor.hpp"
#include "../core/types.hpp"
#include "../layers/module.hpp"
#include "../layers/transformer.hpp"
#include "../text_tokenizers/base_tokenizer.hpp"
#include "../text_tokenizers/llama2_tokenizer.hpp"
#include "../text_tokenizers/llama3_tokenizer.hpp"
#include "../text_tokenizers/qwen3_tokenizer.hpp"
#include "../text_tokenizers/unicode.hpp"
#include "json.hpp"

namespace transformers_lite {

/**
 * @brief Pre-trained weights in Hugging Face's safetensors format.
 *
 *     const Checkpoint checkpoint("path/to/model");
 *     checkpoint.loadInto(layer, {{"weight", "model.norm.weight"}}); // our name, their name
 *
 * Opening it reads only names, types and shapes. The weights then go straight from the file into the layer.
 */
class Checkpoint {
 public:
    /** @param path a .safetensors file, or a directory with model.safetensors or model-00001-of-0000N.safetensors */
    explicit Checkpoint(const std::filesystem::path &path) {
        if (!std::filesystem::is_directory(path)) {
            openFile(path);
            return;
        }
        for (const auto &file : std::filesystem::directory_iterator(path)) {
            const std::string name = file.path().filename().string();
            if (name.starts_with("model") && name.ends_with(".safetensors")) {
                openFile(file.path());
            }
        }
        if (m_entries.empty()) {
            throw std::runtime_error("no model.safetensors in " + path.string());
        }
    }

    /** @brief Whether all weights are stored in this type, such as "F32", "F16" or "BF16". */
    [[nodiscard]] auto allStoredAs(const std::string &dtype) const -> bool {
        return std::ranges::all_of(m_entries, [&](const auto &entry) { return entry.second.dtype == dtype; });
    }

    /** @brief Copy one weight into out, which must have its shape. Converts it if the types differ. */
    template <class T>
    void read(const std::string &name, TensorView<T> out) const {
        const auto found = m_entries.find(name);
        if (found == m_entries.end()) {
            throw std::runtime_error("Checkpoint: missing weight '" + name + "'");
        }
        const Entry &entry = found->second;
        if (entry.shape != out.shape()) {
            std::ostringstream message;
            message << "Checkpoint: weight '" << name << "' has shape " << entry.shape << ", expected " << out.shape();
            throw std::runtime_error(message.str());
        }
        if (entry.dtype == "F32") {
            readAs<float>(entry, out);
        } else if (entry.dtype == "F16") {
            readAs<float16>(entry, out);
        } else if (entry.dtype == "BF16") {
            readAs<bfloat16>(entry, out);
        } else {
            throw std::runtime_error("Checkpoint: weight '" + name + "' has the unsupported type " + entry.dtype);
        }
    }

    /**
     * @brief Copy weights into a layer or a whole model.
     *
     * @param weightMapping for each weight of the layer, its name in this checkpoint, if they differ
     * @return names in this checkpoint that the layer does not use
     */
    template <class Device, class DType>
    auto loadInto(Module<Device, DType> &layer, const WeightMapping &weightMapping = {}) const -> std::set<std::string> {
        std::set<std::string> unused;
        for (const auto &[name, entry] : m_entries) {
            unused.insert(name);
        }
        for (const auto &[name, weight] : layer.stateDict()) {
            const auto mapped = weightMapping.find(name);
            const std::string &source = mapped == weightMapping.end() ? name : mapped->second;
            read(source, weight);
            unused.erase(source);
        }
        return unused;
    }

 private:
    struct Entry {
        std::filesystem::path file;
        std::string dtype;
        Shape shape;
        size_t offset; // from the start of the file, in bytes
    };

    // A safetensors file is: the size of the header in 8 bytes, the header as JSON, and then the weights.
    void openFile(const std::filesystem::path &path) {
        std::ifstream file(path, std::ios::binary);
        uint64_t header_size = 0;
        file.read(reinterpret_cast<char *>(&header_size), sizeof(header_size)); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
        if (!file || header_size > std::filesystem::file_size(path)) {
            throw std::runtime_error("cannot read " + path.string() + ", or it is not a safetensors file");
        }
        std::string header(header_size, '\0');
        file.read(header.data(), static_cast<std::streamsize>(header_size));

        const Json weights = parseJson(std::move(header));
        for (const auto &[name, info] : weights.asObject()) {
            if (name == "__metadata__") {
                continue;
            }
            std::vector<size_t> shape;
            for (const Json &dim : info["shape"].asArray()) {
                shape.push_back(dim.asSize());
            }
            const size_t start = info["data_offsets"].asArray().at(0).asSize();
            m_entries.emplace(name, Entry{path, info["dtype"].asString(), Shape(shape), sizeof(header_size) + header_size + start});
        }
    }

    template <class Stored, class T>
    static void readAs(const Entry &entry, TensorView<T> &out) {
        std::ifstream file(entry.file, std::ios::binary);
        file.seekg(static_cast<std::streamoff>(entry.offset));
        const auto readValues = [&](Stored *to) {
            file.read(reinterpret_cast<char *>(to),
                      static_cast<std::streamsize>(out.size() * sizeof(Stored))); // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
        };
        if constexpr (std::is_same_v<Stored, T>) {
            readValues(out.data());
        } else {
            std::vector<Stored> values(out.size());
            readValues(values.data());
            std::ranges::transform(values, out.data(), [](Stored value) { return static_cast<T>(static_cast<float>(value)); });
        }
        if (!file) {
            throw std::runtime_error(entry.file.string() + " is incomplete");
        }
    }

    std::map<std::string, Entry> m_entries; // by name
};

namespace detail {

[[nodiscard]] inline auto readRopeConfig(const Json &config) -> RopeConfig {
    // transformers 5 writes everything into "rope_parameters", older versions into "rope_theta" and "rope_scaling"
    const Json &parameters = config.find("rope_parameters");
    const Json &scaling = parameters.isNull() ? config.find("rope_scaling") : parameters;
    const Json &theta = parameters.isNull() ? config.find("rope_theta") : parameters.find("rope_theta");
    const Json &type = scaling.find("rope_type").isNull() ? scaling.find("type") : scaling.find("rope_type");

    RopeConfig rope;
    if (!theta.isNull()) {
        rope.theta = theta.asFloat();
    }
    if (type.is("llama3")) {
        rope.scaling = RopeScaling{.factor = scaling["factor"].asFloat(),
                                   .low_freq_factor = scaling["low_freq_factor"].asFloat(),
                                   .high_freq_factor = scaling["high_freq_factor"].asFloat(),
                                   .original_seq_len = scaling["original_max_position_embeddings"].asFloat()};
    } else if (!type.isNull() && !type.is("default")) {
        throw std::runtime_error("config.json: rope_type '" + type.asString() + "' is not supported");
    }
    return rope;
}

/** @brief Throw if the model uses something that Transformer doesn't have, instead of running it wrongly. */
inline void requireSupported(const Json &config) {
    const auto require = [](bool isSupported, const std::string &what) {
        if (!isSupported) {
            throw std::runtime_error("config.json: " + what + " is not supported");
        }
    };
    require(config.find("model_type").is("llama") || config.find("model_type").is("qwen3"), "a model_type other than llama and qwen3");
    require(config.find("hidden_act").isNull() || config.find("hidden_act").is("silu"), "a hidden_act other than silu");
    require(!config.find("attention_bias").isTrue() && !config.find("mlp_bias").isTrue(), "bias");
    require(config.find("quantization_config").isNull(), "quantization");
    require(!config.find("use_sliding_window").isTrue(), "use_sliding_window");
}

/** @brief For each weight of Transformer, its name in a Hugging Face checkpoint. */
[[nodiscard]] inline auto weightMapping(const TransformerConfig &config, bool isTied) -> WeightMapping {
    WeightMapping mapping{
        {"token_embedding_table.weight", "model.embed_tokens.weight"},
        {"rms_final.weight", "model.norm.weight"},
        {"output.weight", isTied ? "model.embed_tokens.weight" : "lm_head.weight"},
    };
    for (int i = 0; i < config.num_layers; ++i) {
        const std::string ours = "layers." + std::to_string(i) + ".";
        const std::string theirs = "model.layers." + std::to_string(i) + ".";
        for (const auto &[to, from] : std::vector<std::pair<std::string, std::string>>{
                 {"attention_norm", "input_layernorm"},
                 {"attention.wq", "self_attn.q_proj"},
                 {"attention.wk", "self_attn.k_proj"},
                 {"attention.wv", "self_attn.v_proj"},
                 {"attention.wo", "self_attn.o_proj"},
                 {"ffn_norm", "post_attention_layernorm"},
                 {"feedforward.w1", "mlp.gate_proj"},
                 {"feedforward.w2", "mlp.down_proj"},
                 {"feedforward.w3", "mlp.up_proj"},
             }) {
            mapping.emplace(ours + to + ".weight", theirs + from + ".weight");
        }
        if (config.qk_norm) {
            mapping.emplace(ours + "attention.q_norm.weight", theirs + "self_attn.q_norm.weight");
            mapping.emplace(ours + "attention.k_norm.weight", theirs + "self_attn.k_norm.weight");
        }
    }
    return mapping;
}

/**
 * @brief Put the rows of a query or key weight, or the values of their norms, in the order that our rope() needs.
 *
 * RoPE rotates pairs of values. Ours are next to each other in a head: (0, 1), (2, 3) and so on. Hugging Face pairs the
 * first half of the head with the second, so its rows are ordered 0, 2, 4, ... 1, 3, 5, ...
 */
template <class Device, class T>
void reorderForRope(TensorView<T> weight, size_t headDim) {
    const Tensor<Device, T> theirs = Tensor<Device, T>(weight).contiguous();
    const size_t cols = weight.size() / weight.shape()[0]; // 1 for a norm
    for (size_t row = 0; row < weight.shape()[0]; ++row) {
        const size_t in_head = row % headDim;
        const size_t from = row - in_head + (in_head / 2) + (in_head % 2 * (headDim / 2));
        Device::copy(theirs.data() + (from * cols), weight.data() + (row * cols), cols);
    }
}

/** @brief The sizes and settings of a model, from its config.json. */
[[nodiscard]] inline auto readConfig(const Json &json, int maxSeqLen) -> TransformerConfig {
    const auto intOr = [&](const char *key, int fallback) { return json.find(key).isNull() ? fallback : json.find(key).asInt(); };

    TransformerConfig config;
    config.embed_dim = json["hidden_size"].asInt();
    config.hidden_dim = json["intermediate_size"].asInt();
    config.num_layers = json["num_hidden_layers"].asInt();
    config.num_heads = json["num_attention_heads"].asInt();
    config.num_kv_heads = intOr("num_key_value_heads", config.num_heads);
    config.vocab_size = json["vocab_size"].asInt();
    config.seq_len = std::min(intOr("max_position_embeddings", 2048), maxSeqLen);
    config.rope = readRopeConfig(json);
    config.norm_eps = json.find("rms_norm_eps").isNull() ? 1e-6F : json["rms_norm_eps"].asFloat(); // the default of Hugging Face
    config.qk_norm = json.find("model_type").is("qwen3");
    config.head_dim = config.qk_norm ? intOr("head_dim", 128) : intOr("head_dim", 0); // 128 is the default of Hugging Face's Qwen3Config
    return config;
}

/** @brief Load a model, with its weights stored as DType says. */
template <class Device, class DType>
[[nodiscard]] auto loadTransformer(const std::filesystem::path &dir, int maxSeqLen) -> Transformer<Device, DType> {
    const Json json = readJson(dir / "config.json");
    requireSupported(json);
    const TransformerConfig config = readConfig(json, maxSeqLen);
    const bool is_tied = json.find("tie_word_embeddings").isTrue(); // the output layer uses the embedding weights

    Transformer<Device, DType> model = [&] {
        const SkipRandomInit skip; // all weights are loaded below
        return Transformer<Device, DType>(config);
    }();
    const Checkpoint checkpoint(dir);
    const auto unused = checkpoint.loadInto(model, weightMapping(config, is_tied));
    for (const std::string &name : unused) {
        // Some checkpoints also store the output weights they share, or the RoPE frequencies, which we calculate.
        if (!(is_tied && name == "lm_head.weight") && !name.ends_with("rotary_emb.inv_freq")) {
            throw std::runtime_error("this model has a weight that we don't know: " + name);
        }
    }

    const auto head_dim = static_cast<size_t>(config.head_dim > 0 ? config.head_dim : config.embed_dim / config.num_heads);
    const auto weights = model.stateDict();
    for (int i = 0; i < config.num_layers; ++i) {
        const std::string attention = "layers." + std::to_string(i) + ".attention.";
        reorderForRope<Device>(weights.at(attention + "wq.weight"), head_dim);
        reorderForRope<Device>(weights.at(attention + "wk.weight"), head_dim);
        if (config.qk_norm) { // one value for each row of a head
            reorderForRope<Device>(weights.at(attention + "q_norm.weight"), head_dim);
            reorderForRope<Device>(weights.at(attention + "k_norm.weight"), head_dim);
        }
    }
    return model;
}

/** @brief The model's chat template, or "" if it has none. It is in one of two files, depending on the model's age. */
[[nodiscard]] inline auto readChatTemplate(const std::filesystem::path &dir) -> std::string {
    if (std::filesystem::exists(dir / "chat_template.jinja")) {
        return readFile(dir / "chat_template.jinja");
    }
    if (std::filesystem::exists(dir / "tokenizer_config.json")) {
        const Json config = readJson(dir / "tokenizer_config.json");
        const Json &chat_template = config.find("chat_template");
        return chat_template.isNull() || chat_template.isArray() ? "" : chat_template.asString(); // a few models have a list of them
    }
    return "";
}

/** @brief Read the vocabulary from the content of a tokenizer.json. */
[[nodiscard]] inline auto readVocabulary(const Json &root) -> Vocabulary {
    Vocabulary vocabulary;
    for (const auto &[token, id] : root["model"]["vocab"].asObject()) {
        vocabulary.tokens.emplace(token, id.asInt());
    }
    for (const Json &merge : root["model"]["merges"].asArray()) {
        if (merge.isArray()) { // ["a", "b"]
            vocabulary.merges.emplace_back(merge.asArray().at(0).asString(), merge.asArray().at(1).asString());
        } else { // "a b", in older files
            const std::string &both = merge.asString();
            const size_t space = both.find(' ');
            vocabulary.merges.emplace_back(both.substr(0, space), both.substr(space + 1));
        }
    }
    for (const Json &token : root["added_tokens"].asArray()) {
        // Some, such as Qwen3's "<think>", are part of the text that the model writes.
        auto &tokens = token["special"].isTrue() ? vocabulary.special_tokens : vocabulary.tokens;
        tokens.emplace(token["content"].asString(), token["id"].asInt());
    }
    return vocabulary;
}

/** @brief tokenizer.json writes each byte as a printable character, as GPT-2 did. Turns that back into the bytes. */
[[nodiscard]] inline auto byteLevelToBytes(std::string_view token) -> std::string {
    static const auto kBytes = [] {
        std::unordered_map<uint32_t, char> bytes; // by code point
        uint32_t replacement = 0x100;             // for the bytes that are not printable
        for (uint32_t byte = 0; byte < 256; ++byte) {
            const bool is_printable = (byte >= '!' && byte <= '~') || (byte >= 0xA1 && byte <= 0xAC) || byte >= 0xAE;
            bytes.emplace(is_printable ? byte : replacement++, static_cast<char>(byte));
        }
        return bytes;
    }();
    std::string bytes;
    for (const Utf8Char &c : decodeUtf8(token)) {
        const auto found = kBytes.find(c.code);
        if (found == kBytes.end()) {
            throw std::runtime_error("tokenizer.json: unexpected character in token '" + std::string(token) + "'");
        }
        bytes += found->second;
    }
    return bytes;
}

/** @brief Same as readVocabulary(), for files whose tokens are written by byteLevelToBytes()'s rules. */
[[nodiscard]] inline auto readByteVocabulary(const Json &root) -> Vocabulary {
    Vocabulary vocabulary = readVocabulary(root);
    std::unordered_map<std::string, int> tokens;
    for (const auto &[token, id] : vocabulary.tokens) {
        tokens.emplace(byteLevelToBytes(token), id);
    }
    vocabulary.tokens = std::move(tokens);
    for (auto &[left, right] : vocabulary.merges) {
        left = byteLevelToBytes(left);
        right = byteLevelToBytes(right);
    }
    return vocabulary;
}

// Files saved by transformers before version 5 prepare the text for Llama 2 in "normalizer", and always add a space in front.
[[nodiscard]] inline auto addsSpaceInNormalizer(const Json &root) -> bool {
    const Json &steps = root.find("normalizer").find("normalizers");
    if (!steps.isArray() || steps.asArray().size() != 2 || !root.find("pre_tokenizer").isNull()) {
        return false;
    }
    const Json &prepend = steps.asArray()[0];
    const Json &replace = steps.asArray()[1];
    return prepend.find("type").is("Prepend") && prepend.find("prepend").is(Llama2Tokenizer::kSpace) && replace.find("type").is("Replace") &&
           replace.find("pattern").find("String").is(" ") && replace.find("content").is(Llama2Tokenizer::kSpace);
}

// Later files do it in "pre_tokenizer", and add none if the text already starts with one.
[[nodiscard]] inline auto addsSpaceInPreTokenizer(const Json &root) -> bool {
    const Json &step = root.find("pre_tokenizer");
    return root.find("normalizer").isNull() && step.find("type").is("Metaspace") && step.find("replacement").is(Llama2Tokenizer::kSpace) &&
           !step.find("split").isTrue() && (step.find("prepend_scheme").is("first") || step.find("prepend_scheme").is("always"));
}

[[nodiscard]] inline auto isLlama2Tokenizer(const Json &root) -> bool {
    const Json &model = root.find("model");
    const Json &vocab = model.find("vocab");
    return model.find("type").is("BPE") && !vocab.find("<0x00>").isNull() && !vocab.find("<0xFF>").isNull() && !vocab.find("<s>").isNull() &&
           !vocab.find("</s>").isNull() && (addsSpaceInNormalizer(root) || addsSpaceInPreTokenizer(root));
}

/** @brief The regular expression by which Llama 3 splits text into words. Llama3Tokenizer::splitWords() does the same. */
inline constexpr std::string_view kLlama3SplitPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

/** @brief The same for Qwen3, with maxDigits = 1. */
inline constexpr std::string_view kQwen3SplitPattern =
    R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

/** @brief Whether a tokenizer.json splits text by this pattern, and has tokens that are bytes. */
[[nodiscard]] inline auto splitsWordsBy(std::string_view pattern, const Json &root) -> bool {
    const Json &steps = root.find("pre_tokenizer").find("pretokenizers");
    return root.find("model").find("type").is("BPE") && steps.isArray() && steps.asArray().size() == 2 &&
           steps.asArray()[0].find("pattern").find("Regex").is(pattern) && steps.asArray()[1].find("type").is("ByteLevel");
}

[[nodiscard]] inline auto isLlama3Tokenizer(const Json &root) -> bool {
    return splitsWordsBy(kLlama3SplitPattern, root) && root.find("normalizer").isNull();
}

[[nodiscard]] inline auto isQwen3Tokenizer(const Json &root) -> bool {
    return splitsWordsBy(kQwen3SplitPattern, root) && root.find("normalizer").find("type").is("NFC"); // see Qwen3Tokenizer
}

/** @brief For example "29 Dec 2026". */
[[nodiscard]] inline auto today() -> std::string {
    constexpr std::string_view kMonths = "JanFebMarAprMayJunJulAugSepOctNovDec"; // strftime would use the user's language
    const std::time_t now = std::time(nullptr);
    const std::tm date = *std::localtime(&now); // NOLINT(concurrency-mt-unsafe)
    const std::string day = std::to_string(date.tm_mday);
    return (day.size() < 2 ? "0" : "") + day + " " + std::string(kMonths.substr(static_cast<size_t>(date.tm_mon) * 3, 3)) + " " +
           std::to_string(date.tm_year + 1900);
}

// Chat templates are small programs. We don't run them, but look for text that shows which chat format they write.

[[nodiscard]] inline auto loadLlama2Tokenizer(const Json &root, const std::string &chatTemplate) -> std::unique_ptr<BaseTokenizer> {
    const Llama2TokenizerOptions options{.always_add_space = addsSpaceInNormalizer(root),
                                         .is_chat_model =
                                             (chatTemplate.find("[INST]") != std::string::npos) && (chatTemplate.find("<<SYS>>") != std::string::npos)};
    return std::make_unique<Llama2Tokenizer>(readVocabulary(root), options);
}

[[nodiscard]] inline auto loadLlama3Tokenizer(const Json &root, const std::string &chatTemplate) -> std::unique_ptr<BaseTokenizer> {
    Llama3TokenizerOptions options;
    options.is_chat_model = chatTemplate.find("<|start_header_id|>") != std::string::npos;
    const std::string knowledge_date = "Cutting Knowledge Date: December 2023"; // from Llama 3.1 on
    if (chatTemplate.find(knowledge_date) != std::string::npos) {
        options.system_prefix = knowledge_date + "\nToday Date: " + today() + "\n\n";
    }
    return std::make_unique<Llama3Tokenizer>(readByteVocabulary(root), options);
}

[[nodiscard]] inline auto loadQwen3Tokenizer(const Json &root, const std::string &chatTemplate) -> std::unique_ptr<BaseTokenizer> {
    // Qwen2.5 has the same tokens, but another chat format. It can't turn off thinking.
    const bool is_chat_model = chatTemplate.find("<|im_start|>") != std::string::npos && chatTemplate.find("enable_thinking") != std::string::npos;
    return std::make_unique<Qwen3Tokenizer>(readByteVocabulary(root), is_chat_model);
}

} // namespace detail

/**
 * @brief Loads models from Hugging Face, like AutoModel in Python. Supports Llama 2, Llama 3 and Qwen3.
 *
 *     auto model = AutoModel::fromPretrained("path/to/Llama-3.2-1B-Instruct");
 *     const auto tokenizer = AutoTokenizer::fromPretrained("path/to/Llama-3.2-1B-Instruct");
 *     Sampler sampler({.temperature = 0.6F, .top_p = 0.9F});
 *     auto tokens = generate(model, tokenizer->encode("Once upon a time"), sampler, {.max_new_tokens = 100});
 *
 * The result is a Transformer whose weights keep the type they are stored in: bfloat16, float16 or float.
 */
class AutoModel {
 public:
    /**
     * @brief Load a model that was downloaded before.
     *
     * Weights stored in more than one type become float, so nothing is rounded.
     *
     * @param dir       directory with config.json and the weights, in one or several safetensors files
     * @param maxSeqLen limit for the sequence length, because memory for all of it is reserved in advance
     * @throws std::runtime_error if a file is missing or incomplete, or the model is not supported
     */
    [[nodiscard]] static auto fromPretrained(const std::filesystem::path &dir, int maxSeqLen = 4096) -> AutoModel {
        const Checkpoint checkpoint(dir);
        if (checkpoint.allStoredAs("BF16")) {
            return AutoModel(detail::loadTransformer<CPU, BFloat16Weights>(dir, maxSeqLen));
        }
        if (checkpoint.allStoredAs("F16")) {
            return AutoModel(detail::loadTransformer<CPU, Float16Weights>(dir, maxSeqLen));
        }
        return AutoModel(detail::loadTransformer<CPU, float>(dir, maxSeqLen));
    }

    /** @brief Run the model on the next tokens, see Transformer::forward. Returns the logits. */
    auto forward(const TensorView<int> &tokens, int pos) -> Tensor<CPU, float> & {
        return std::visit([&](auto &model) -> Tensor<CPU, float> & { return model.forward(tokens, pos); }, m_model);
    }
    auto operator()(const TensorView<int> &tokens, int pos) -> Tensor<CPU, float> & { return forward(tokens, pos); }

    [[nodiscard]] auto getConfig() const -> const TransformerConfig & {
        return std::visit([](const auto &model) -> const TransformerConfig & { return model.getConfig(); }, m_model);
    }

 private:
    using AnyTransformer = std::variant<Transformer<CPU, float>, Transformer<CPU, Float16Weights>, Transformer<CPU, BFloat16Weights>>;

    explicit AutoModel(AnyTransformer model) : m_model(std::move(model)) {}

    AnyTransformer m_model;
};

/** @brief Loads tokenizers from Hugging Face, like AutoTokenizer in Python. Supports those of Llama 2, Llama 3 and Qwen3. */
class AutoTokenizer {
 public:
    /**
     * @brief Load the tokenizer of a model that was downloaded before.
     *
     * @param dir directory with tokenizer.json. For chat models also chat_template.jinja or tokenizer_config.json
     * @throws std::runtime_error if a file can't be read, or the tokenizer is not supported
     */
    [[nodiscard]] static auto fromPretrained(const std::filesystem::path &dir) -> std::unique_ptr<BaseTokenizer> {
        const Json root = readJson(dir / "tokenizer.json");
        const std::string chat_template = detail::readChatTemplate(dir);
        if (detail::isLlama2Tokenizer(root)) {
            return detail::loadLlama2Tokenizer(root, chat_template);
        }
        if (detail::isLlama3Tokenizer(root)) {
            return detail::loadLlama3Tokenizer(root, chat_template);
        }
        if (detail::isQwen3Tokenizer(root)) {
            return detail::loadQwen3Tokenizer(root, chat_template);
        }
        throw std::runtime_error((dir / "tokenizer.json").string() + ": only the tokenizers of Llama 2, Llama 3 and Qwen3 are supported");
    }
};

} // namespace transformers_lite
