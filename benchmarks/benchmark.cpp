// The C++ half of benchmark.py, which compiles and runs it. Prints one "name <tab> seconds" line per benchmark.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <vector>

#include <transformers-lite/layers/transformer.hpp>

#ifdef __x86_64__
#include <immintrin.h>
#elif defined(__aarch64__)
#include <arm_neon.h>
#endif

using namespace transformers_lite;
using FloatTensor = Tensor<CPU, float>;

#ifndef BENCHMARK_DTYPE
#define BENCHMARK_DTYPE float
#endif
using DType = BENCHMARK_DTYPE; // the type of the weights, see dtype.hpp
using Weight = WeightType<DType>;

using Clock = std::chrono::steady_clock;

static double timeCalls(const std::function<void()> &call, size_t count) {
    const auto start = Clock::now();
    for (size_t i = 0; i < count; ++i) {
        call();
        asm volatile("" ::: "memory"); // stops the compiler from dropping results that nobody reads
    }
    return std::chrono::duration<double>(Clock::now() - start).count();
}

/** @brief Print the median time of one call, measured for the given number of seconds. Same method as measure() in benchmark.py. */
static void printTime(const char *name, double seconds, const std::function<void()> &call) {
    timeCalls(call, 3); // warm up, and allocate the buffers
    size_t count = 1;   // calls per sample, so that a sample takes at least 0.1 ms
    while (timeCalls(call, count) < 1e-4) {
        count *= 2;
    }
    std::vector<double> samples;
    const auto start = Clock::now();
    while (samples.size() < 5 || std::chrono::duration<double>(Clock::now() - start).count() < seconds) {
        samples.push_back(timeCalls(call, count) / static_cast<double>(count));
    }
    std::ranges::sort(samples);
    std::cout << name << '\t' << samples[samples.size() / 2] << '\n';
}

#ifdef __x86_64__
// Multiply-adds that only use registers, so that nothing but the arithmetic units limits them. There are 12 independent
// ones because each has to wait for its previous result. They return the FLOPs done; the sum keeps them from being optimized out.
[[gnu::target("avx512f")]] static double multiplyAddAVX512(size_t iterations, volatile float *sink) {
    __m512 x[12]; // NOLINT(cppcoreguidelines-avoid-c-arrays, modernize-avoid-c-arrays): GCC warns about std::array<__m512, 12>
    std::ranges::fill(x, _mm512_set1_ps(1.0F));
    const __m512 scale = _mm512_set1_ps(0.999F);
    const __m512 offset = _mm512_set1_ps(0.001F);
    for (size_t i = 0; i < iterations; ++i) {
#pragma GCC unroll 12
        for (auto &value : x) {
            value = _mm512_fmadd_ps(value, scale, offset);
        }
    }
    for (const auto &value : x) {
        *sink = *sink + _mm512_cvtss_f32(value);
    }
    return static_cast<double>(iterations) * 12 * 16 * 2;
}

[[gnu::target("avx2,fma")]] static double multiplyAddAVX2(size_t iterations, volatile float *sink) {
    __m256 x[12]; // NOLINT(cppcoreguidelines-avoid-c-arrays, modernize-avoid-c-arrays)
    std::ranges::fill(x, _mm256_set1_ps(1.0F));
    const __m256 scale = _mm256_set1_ps(0.999F);
    const __m256 offset = _mm256_set1_ps(0.001F);
    for (size_t i = 0; i < iterations; ++i) {
#pragma GCC unroll 12
        for (auto &value : x) {
            value = _mm256_fmadd_ps(value, scale, offset);
        }
    }
    for (const auto &value : x) {
        *sink = *sink + _mm256_cvtss_f32(value);
    }
    return static_cast<double>(iterations) * 12 * 8 * 2;
}
#elif defined(__aarch64__)
// The same with NEON. 24 independent ones, because Arm cores have up to 4 units for them, each with a result after 4 cycles.
static double multiplyAddNEON(size_t iterations, volatile float *sink) {
    float32x4_t x[24]; // NOLINT(cppcoreguidelines-avoid-c-arrays, modernize-avoid-c-arrays)
    std::ranges::fill(x, vdupq_n_f32(1.0F));
    const float32x4_t scale = vdupq_n_f32(0.999F);
    const float32x4_t offset = vdupq_n_f32(0.001F);
    for (size_t i = 0; i < iterations; ++i) {
#pragma GCC unroll 24
        for (auto &value : x) {
            // value += scale * offset, which one instruction computes in place. The other order, as for x86, needs a copy each time.
            value = vfmaq_f32(value, scale, offset);
            asm volatile("" : "+w"(value)); // Clang otherwise computes all iterations at compile time
        }
    }
    for (const auto &value : x) {
        *sink = *sink + vgetq_lane_f32(value, 0);
    }
    return static_cast<double>(iterations) * 24 * 4 * 2;
}
#endif

/** @brief Most FLOP/s that the threads reach together, or 0 if unknown. The best of several runs, since it is a limit. */
static double peakFlops() {
    double best = 0;
#if defined(__x86_64__) || defined(__aarch64__)
#ifdef __aarch64__
    const auto kernel = multiplyAddNEON;
#elif defined(__AVX512F__)
    const auto kernel = multiplyAddAVX512;
#else
    const auto kernel = multiplyAddAVX2;
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) {
        return 0;
    }
#endif
    const auto begin = Clock::now();
    while (std::chrono::duration<double>(Clock::now() - begin).count() < 0.3) {
        double flops = 0;
        const auto start = Clock::now();
#pragma omp parallel reduction(+ : flops)
        {
            volatile float sink = 0;
            flops += kernel(1'000'000, &sink);
        }
        best = std::max(best, flops / std::chrono::duration<double>(Clock::now() - start).count());
    }
#endif
    return best;
}

/** @brief Write a tensor as float, whatever type it is stored in. */
template <class T>
static void write(std::ofstream &file, const TensorView<T> &t) {
    std::vector<float> values(t.size());
    CPU::copy(t.data(), values.data(), values.size());
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): streams write chars
    file.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
}

int main(int argc, char **argv) {
    if (argc != 11) {
        std::cerr << "Run benchmark.py instead\n";
        return 1;
    }
    const auto arg = [&](int i) { return std::atoi(argv[i]); };
    const TransformerConfig config{
        .embed_dim = arg(1), .hidden_dim = arg(2), .num_layers = arg(3), .num_heads = arg(4), .num_kv_heads = arg(5), .vocab_size = arg(6), .seq_len = arg(7)};
    const size_t prompt = arg(8);
    const double seconds = std::atof(argv[9]); // time to spend on each benchmark
    const auto measure = [&](const char *name, const std::function<void()> &call) { printTime(name, seconds, call); };
    std::cout << std::setprecision(9);

    const size_t embed_dim = config.embed_dim;
    const size_t hidden_dim = config.hidden_dim;
    const size_t num_heads = config.num_heads;
    const size_t num_kv_heads = config.num_kv_heads;
    const size_t head_dim = embed_dim / num_heads;
    const auto randn = [](const auto &...dims) { return normalTensor<CPU, float>(Shape(dims...)); };

    std::cout << "peak\t" << peakFlops() << '\n';

    // Ops
    const FloatTensor row = randn(embed_dim);
    const FloatTensor rows = randn(prompt, embed_dim);
    const FloatTensor hidden = randn(prompt, hidden_dim);
    const FloatTensor other = randn(embed_dim, hidden_dim);
    const Tensor<CPU, Weight> weight = normalTensor<CPU, Weight>(Shape(hidden_dim, embed_dim));
    const Tensor<CPU, Weight> bias = normalTensor<CPU, Weight>(Shape(hidden_dim));
    const Tensor<CPU, Weight> norm = normalTensor<CPU, Weight>(Shape(embed_dim));
    const Tensor<CPU, Weight> norm_bias = normalTensor<CPU, Weight>(Shape(embed_dim));
    FloatTensor out;
    measure("add", [&] { out = rows + rows; });
    measure("silu", [&] { out = silu(hidden); });
    measure("rms_norm", [&] { out = rmsNorm(rows, norm); });
    measure("layer_norm", [&] { out = layerNorm(rows, norm, norm_bias); });
    measure("linear, 1 row", [&] { out = linear(row, weight); });
    measure("linear, 1 row, bias", [&] { out = linear(row, weight, bias); });
    measure("linear", [&] { out = linear(rows, weight); });
    measure("matmul", [&] { out = matmul(rows, other); });

    const FloatTensor query = randn(num_heads, prompt, head_dim);
    const FloatTensor key = randn(num_kv_heads, prompt, head_dim);
    const FloatTensor value = randn(num_kv_heads, prompt, head_dim);
    FloatTensor scratch(Shape(num_heads, prompt));
    measure("scaled_dot_product_attention", [&] { out = scaledDotProductAttention(query, key, value, scratch, /*isCausal=*/true); });

    // Layers and model
    FeedForward<CPU, DType> feedforward(embed_dim, hidden_dim);
    measure("FeedForward", [&] { feedforward(rows); });

    Transformer<CPU, DType> model(config);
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
        std::cout << "weight\t" << name << '\n';
        write(file, view);
    }
    write<float>(file, model(tokens, 0));
    write<float>(file, model(ids[prompt], static_cast<int>(prompt)));
    return file.good() ? 0 : 1;
}
