// Helper of test_pretrained.py, called with MODEL_DIR SYSTEM MESSAGE and a text on stdin. Prints the tokens of the text, the text
// decoded from them, their logits, and the tokens of a chat that starts with MESSAGE.
#include <iostream>
#include <iterator>
#include <string>
#include <transformers-lite/hf/hf_loader.hpp>
#include <vector>

using namespace transformers_lite;

auto main(int /*argc*/, char **argv) -> int {
    const std::string text(std::istreambuf_iterator<char>(std::cin), {});
    const auto tokenizer = AutoTokenizer::fromPretrained(argv[1]);
    std::vector<int> tokens = tokenizer->encode(text);
    const std::string decoded = tokenizer->decode(tokens);
    const std::vector<int> chat = tokenizer->encodeChatTurn(argv[3], argv[2], /*isFirst=*/true);

    AutoModel model = AutoModel::fromPretrained(argv[1], /*maxSeqLen=*/512);
    const Tensor<CPU, float> &logits = model.forward(TensorView<int>(tokens.data(), Shape(tokens.size())), 0);

    // First the sizes, then the data
    std::cout << tokens.size() << " " << chat.size() << " " << decoded.size() << "\n";
    std::cout.write(reinterpret_cast<const char *>(tokens.data()), static_cast<std::streamsize>(tokens.size() * sizeof(int)));
    std::cout.write(reinterpret_cast<const char *>(chat.data()), static_cast<std::streamsize>(chat.size() * sizeof(int)));
    std::cout << decoded;
    std::cout.write(reinterpret_cast<const char *>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
    return 0;
}
