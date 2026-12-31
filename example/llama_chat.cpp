// Chat with a Llama 2, Llama 3 or Qwen3 model on your own computer. See example/README.md.
#include <cstdlib>
#include <exception>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <transformers-lite/generation/generate.hpp>
#include <transformers-lite/hf/hf_loader.hpp>
#include <vector>

using namespace transformers_lite;

namespace {

constexpr const char *kUsage = R"(Usage: llama_chat MODEL_DIR [options]

MODEL_DIR is a Llama 2, Llama 3 or Qwen3 chat model downloaded from Hugging Face.

  --system TEXT      instructions for the whole conversation
  --prompt TEXT      answer this message and exit
  --context N        longest conversation, in tokens (default: 4096)
  --temperature X    lower is more predictable, 0 always takes the most likely token (default: 0.6)
  --top-p X          choose only among the most likely tokens that reach this probability (default: 0.9)
  --seed N           get the same replies every time
)";

class Chat {
 public:
    Chat(const std::string &modelDir, int context, const SamplerOptions &options, std::string system)
        : m_tokenizer(AutoTokenizer::fromPretrained(modelDir)), m_model(AutoModel::fromPretrained(modelDir, context)), m_sampler(options),
          m_system(std::move(system)) {}

    /** Print the model's reply to a message. The model keeps the conversation so far in its cache. */
    void answer(const std::string &message) {
        std::vector<int> prompt = m_unprocessed;
        for (const int token : m_tokenizer->encodeChatTurn(message, m_system, m_pos == 0)) {
            prompt.push_back(token);
        }

        const GenerateOptions options{.stop_tokens = m_tokenizer->stopTokens(), .start_pos = m_pos};
        const std::vector<int> reply =
            generate(m_model, prompt, m_sampler, options, [&](int token) { std::cout << m_tokenizer->decodeToken(token) << std::flush; });
        std::cout << "\n";

        m_pos += prompt.size() + reply.size() - 1;
        m_unprocessed = {reply.back()}; // the model has not seen its last token yet
    }

 private:
    std::unique_ptr<BaseTokenizer> m_tokenizer;
    AutoModel m_model;
    Sampler m_sampler;
    std::string m_system;
    size_t m_pos = 0; // number of tokens in the model's cache
    std::vector<int> m_unprocessed;
};

void run(const std::string &modelDir, std::map<std::string, std::string> options) {
    SamplerOptions sampling{.temperature = 0.6F, .top_p = 0.9F};
    if (options.contains("--temperature")) {
        sampling.temperature = std::stof(options["--temperature"]);
    }
    if (options.contains("--top-p")) {
        sampling.top_p = std::stof(options["--top-p"]);
    }
    if (options.contains("--seed")) {
        sampling.seed = std::stoull(options["--seed"]);
    }
    const int context = options.contains("--context") ? std::stoi(options["--context"]) : 4096;

    Chat chat(modelDir, context, sampling, options["--system"]);
    if (options.contains("--prompt")) {
        chat.answer(options["--prompt"]);
        return;
    }
    std::cout << "Type a message, or press Ctrl+D to quit.\n";
    std::string message;
    while (std::cout << "\nYou: " << std::flush && std::getline(std::cin, message)) {
        std::cout << "\nModel: ";
        chat.answer(message);
    }
    std::cout << "\n";
}

} // namespace

auto main(int argc, char **argv) -> int {
    const std::vector<std::string> args(argv + 1, argv + argc);
    std::map<std::string, std::string> options;
    for (size_t i = 1; i + 1 < args.size(); i += 2) {
        options[args[i]] = args[i + 1];
    }
    for (const auto &[name, value] : options) {
        if (std::string(kUsage).find("  " + name + " ") == std::string::npos) {
            std::cerr << "Unknown option " << name << "\n\n" << kUsage;
            return EXIT_FAILURE;
        }
    }
    if (args.size() % 2 == 0 || args[0].starts_with("-")) { // each option needs a value
        std::cerr << kUsage;
        return EXIT_FAILURE;
    }
    try {
        run(args[0], options);
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
