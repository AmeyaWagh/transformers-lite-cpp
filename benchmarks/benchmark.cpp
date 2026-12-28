// The C++ half of benchmark.py, which compiles and runs it. Prints one "name <tab> seconds" line per benchmark.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include <transformers-lite/layers/transformer.hpp>

using namespace transformers_lite;
using FloatTensor = Tensor<CPU, float>;
using Clock = std::chrono::steady_clock;

static double g_seconds; // time to spend on each benchmark

static double timeCalls(const std::function<void()> &call, size_t count) {
    const auto start = Clock::now();
    for (size_t i = 0; i < count; ++i) {
        call();
        asm volatile("" ::: "memory"); // stops the compiler from dropping results that nobody reads
    }
    return std::chrono::duration<double>(Clock::now() - start).count();
}

/** @brief Print the median time of one call. Same method as measure() in benchmark.py. */
static void measure(const char *name, const std::function<void()> &call) {
    timeCalls(call, 3); // warm up, and allocate the buffers
    size_t count = 1;   // calls per sample, so that a sample takes at least 0.1 ms
    while (timeCalls(call, count) < 1e-4) {
        count *= 2;
    }
    std::vector<double> samples;
    const auto start = Clock::now();
    while (samples.size() < 5 || std::chrono::duration<double>(Clock::now() - start).count() < g_seconds) {
        samples.push_back(timeCalls(call, count) / static_cast<double>(count));
    }
    std::ranges::sort(samples);
    std::printf("%s\t%.9g\n", name, samples[samples.size() / 2]);
}

static void write(std::ofstream &file, const TensorView<float> &t) {
    file.write(reinterpret_cast<const char *>(t.data()), static_cast<std::streamsize>(t.numBytes()));
}

int main(int argc, char **argv) {
    if (argc != 11) {
        std::fprintf(stderr, "Run benchmark.py instead\n");
        return 1;
    }
    const auto arg = [&](int i) { return std::atoi(argv[i]); };
    const TransformerConfig config{arg(1), arg(2), arg(3), arg(4), arg(5), arg(6), arg(7)};
    const size_t prompt = arg(8);
    g_seconds = std::atof(argv[9]);

    const size_t embed_dim = config.embed_dim, hidden_dim = config.hidden_dim;
    const size_t num_heads = config.num_heads, num_kv_heads = config.num_kv_heads, head_dim = embed_dim / num_heads;
    const auto randn = [](const auto &...dims) { return normalTensor<CPU, float>(Shape(dims...)); };

    // Ops
    const FloatTensor row = randn(embed_dim), rows = randn(prompt, embed_dim), hidden = randn(prompt, hidden_dim);
    const FloatTensor weight = randn(hidden_dim, embed_dim), other = randn(embed_dim, hidden_dim), norm = randn(embed_dim);
    FloatTensor out;
    measure("add", [&] { out = rows + rows; });
    measure("silu", [&] { out = silu(hidden); });
    measure("rms_norm", [&] { out = rmsNorm(rows, norm); });
    measure("linear, 1 row", [&] { out = linear(row, weight); });
    measure("linear", [&] { out = linear(rows, weight); });
    measure("matmul", [&] { out = matmul(rows, other); });

    const FloatTensor query = randn(num_heads, prompt, head_dim);
    const FloatTensor key = randn(num_kv_heads, prompt, head_dim), value = randn(num_kv_heads, prompt, head_dim);
    FloatTensor scratch(Shape(num_heads, prompt));
    measure("scaled_dot_product_attention", [&] { out = scaledDotProductAttention(query, key, value, scratch, /*isCausal=*/true); });

    // Layers and model
    FeedForward<CPU, float> feedforward(embed_dim, hidden_dim);
    measure("FeedForward", [&] { feedforward(rows); });

    Transformer<CPU, float> model(config);
    std::vector<int> ids(prompt + 1);
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = static_cast<int>(i * 7 % static_cast<size_t>(config.vocab_size));
    }
    const TensorView<int> tokens(ids.data(), Shape(prompt));
    measure("Transformer, prompt", [&] { model(tokens, 0); });
    measure("Transformer, next token", [&] { model(ids[prompt], static_cast<int>(prompt)); });

    // Weights and logits, so that benchmark.py can check that PyTorch computes the same.
    std::ofstream file(argv[10], std::ios::binary);
    for (const auto &[name, view] : model.stateDict()) {
        std::printf("weight\t%s\n", name.c_str());
        write(file, view);
    }
    write(file, model(tokens, 0));
    write(file, model(ids[prompt], static_cast<int>(prompt)));
    return file.good() ? 0 : 1;
}
