/**
 * Chat with a Llama 2, Llama 3 or Qwen3 model on your own computer. See example/README.md for how to run it.
 *
 * How it works:
 *
 *  1. argumentParser() reads the command line into Options.
 *  2. Chat loads the tokenizer and the model from the model's directory.
 *  3. run() reads your messages, and calls Chat::answer() for each of them.
 *  4. Chat::answer() turns the message into tokens, lets the model continue them, and prints its reply.
 *
 * A language model only does one thing: it predicts the next token of a text. To chat, we write the conversation as a text in
 * which it is the model's turn to speak. Each model was trained with its own format for this. Qwen3's looks like this:
 *
 *     <|im_start|>user
 *     Say hi.<|im_end|>
 *     <|im_start|>assistant
 *
 * The model continues with its reply, and ends it with a stop token, here <|im_end|>.
 * (For Qwen3 we also add an empty thought at the end, which turns off thinking. See Qwen3Tokenizer::encodeChat().)
 *
 * To follow the code, start with Chat::answer(). Then read generate() in generation/generate.hpp for the loop that picks one
 * token after another, and layers/transformer.hpp for the model.
 */
#include <cstdlib>
#include <exception>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <transformers-lite/generation/generate.hpp>
#include <transformers-lite/hf/hf_loader.hpp>
#include <vector>

using namespace transformers_lite;

namespace {

constexpr const char *kUsage = R"(Usage: llm_chat MODEL_DIR [options]

MODEL_DIR is a Llama 2, Llama 3 or Qwen3 chat model downloaded from Hugging Face.

  --system TEXT      instructions for the whole conversation
  --prompt TEXT      answer this message and exit
  --context N        longest conversation, in tokens (default: 4096)
  --temperature X    lower is more predictable, 0 always takes the most likely token (default: 0.6)
  --top-p X          choose only among the most likely tokens that reach this probability (default: 0.9)
  --seed N           get the same replies every time
)";

struct Options {
    std::string model_dir;
    std::string system;
    std::optional<std::string> prompt; // without one, chat until the user quits
    int context = 4096;
    SamplerOptions sampling{.temperature = 0.6F, .top_p = 0.9F};
};

/** Read the command line. Throws if it doesn't match kUsage. */
auto argumentParser(int argc, char **argv) -> Options {
    const std::vector<std::string> args(argv + 1, argv + argc);
    if (args.size() % 2 == 0 || args[0].starts_with("-")) { // MODEL_DIR, then pairs of a name and a value
        throw std::invalid_argument(std::string("expected MODEL_DIR, and a value for each option\n\n") + kUsage);
    }

    Options options;
    options.model_dir = args[0];
    for (size_t i = 1; i < args.size(); i += 2) {
        const std::string &name = args[i];
        const std::string &value = args[i + 1];
        if (name == "--system") {
            options.system = value;
        } else if (name == "--prompt") {
            options.prompt = value;
        } else if (name == "--context") {
            options.context = std::stoi(value);
        } else if (name == "--temperature") {
            options.sampling.temperature = std::stof(value);
        } else if (name == "--top-p") {
            options.sampling.top_p = std::stof(value);
        } else if (name == "--seed") {
            options.sampling.seed = std::stoull(value);
        } else {
            throw std::invalid_argument("unknown option " + name + "\n\n" + kUsage);
        }
    }
    return options;
}

/** A conversation with a model. */
class Chat {
 public:
    explicit Chat(const Options &options)
        : m_tokenizer(AutoTokenizer::fromPretrained(options.model_dir)), m_model(AutoModel::fromPretrained(options.model_dir, options.context)),
          m_sampler(options.sampling), m_system(options.system) {}

    /**
     * Print the model's reply to a message.
     *
     *  1. Turn the message into tokens, in the chat format of the model.
     *  2. Generate the reply token by token, and print each one right away.
     *  3. Remember where the conversation ends, for the next message.
     *
     * The model keeps the tokens it has processed in its cache, so it only needs the new ones each time. m_pos counts the
     * tokens in the cache. The last token of a reply is not among them: it was chosen, but never given to the model. We keep it
     * in m_unprocessed, and put it in front of the next message. For example with Qwen3 0.6B:
     *
     *     message      m_pos   prompt                            reply                            m_pos afterwards
     *     "Say hi."    0       15 tokens                         10 tokens, "Hello! How..."       0 + 15 + 10 - 1 = 24
     *     "Thanks!"    24      16 tokens, 1 from m_unprocessed   12 tokens, "You're welcome!..."  24 + 16 + 12 - 1 = 51
     */
    void answer(const std::string &message) {
        // 1. Turn the message into tokens. The system text is only added to the first message.
        std::vector<int> prompt = m_unprocessed;
        for (const int token : m_tokenizer->encodeChatTurn(message, m_system, m_pos == 0)) {
            prompt.push_back(token);
        }

        // 2. Generate the reply. generate() calls printToken for each new token, except the stop token.
        auto printToken = [&](int token) -> void { std::cout << m_tokenizer->decodeToken(token) << std::flush; };

        const GenerateOptions options{.stop_tokens = m_tokenizer->stopTokens(), .start_pos = m_pos};
        const std::vector<int> reply = generate(m_model, prompt, m_sampler, options, printToken);

        std::cout << "\n";

        // 3. Remember where the conversation ends.
        m_pos += prompt.size() + reply.size() - 1;
        m_unprocessed = {reply.back()};
    }

 private:
    std::unique_ptr<BaseTokenizer> m_tokenizer;
    AutoModel m_model;
    Sampler m_sampler;
    std::string m_system;
    size_t m_pos = 0;               // number of tokens in the model's cache
    std::vector<int> m_unprocessed; // the last token of the last reply
};

/** Answer the message given with --prompt, or chat until the user quits. */
void run(const Options &options) {
    Chat chat(options);
    if (options.prompt) {
        chat.answer(*options.prompt);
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
    try {
        const Options options = argumentParser(argc, argv);
        run(options);
    } catch (const std::exception &error) {
        std::cerr << "Error: " << error.what() << "\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
