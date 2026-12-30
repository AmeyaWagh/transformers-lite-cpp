# transformers-lite

[![CI](https://github.com/AmeyaWagh/transformers-lite-cpp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AmeyaWagh/transformers-lite-cpp/actions/workflows/ci.yml?query=branch%3Amain)

Transformer inference in C++. A header-only library providing tensor operations and transformer building blocks, with names and behavior that [follow PyTorch](#coming-from-pytorch).

The library has **zero external dependencies** — it relies only on the C++ standard library. OpenMP `#pragma` directives are used in a few hot loops for optional parallelism but are silently ignored by compilers without OpenMP support.

See the [changelog](Changelog.md) for what changed in each version.

## Requirements

- CMake 3.16+
- C++20 compiler (GCC 11+, Clang 14+)

## Build

```bash
cmake -S . -B build
cmake --build build
```

CMake checks what your computer supports and picks the fastest kernels and settings, and prints them:

```
-- transformers-lite: kernels: AVX-512; threads: OpenMP; build type: Release
```

See [AVX2, AVX-512 and NEON](#avx2-avx-512-and-neon) for how to build a program that also runs on other computers.

## Build with tests

Tests use [GoogleTest](https://github.com/google/googletest) and are fetched automatically via CMake's `FetchContent` — no manual install needed.

```bash
cmake -S . -B build -DBUILD_TESTS=ON
cmake --build build
cd build && ctest --output-on-failure
```

`test_transformer` is skipped unless Python 3 with `numpy` is available.

## CMake options

| Option | Default | Description |
|---|---|---|
| `BUILD_TESTS` | `OFF` | Build the C++ tests (fetches GoogleTest) |
| `BUILD_PYTHON` | `OFF` | Build the Python bindings (fetches pybind11); requires `ENABLE_ASAN=OFF` |
| `ENABLE_ASAN` | `ON` | Build this project's targets with AddressSanitizer |
| `ENABLE_AVX2` | detected | Use the [AVX2 kernels](#avx2-avx-512-and-neon); the CPU must support AVX2 and FMA |
| `ENABLE_AVX512` | detected | Use the [AVX-512 kernels](#avx2-avx-512-and-neon) instead; the CPU must support AVX-512F |
| `ENABLE_CUDA` | `OFF` | CUDA backend, not implemented yet |

If you set `ENABLE_AVX2` or `ENABLE_AVX512`, to `ON` or `OFF`, CMake detects neither. The build type is `Release` unless you set `CMAKE_BUILD_TYPE`. CMake remembers options per build folder, so delete a build folder made by an older version, or configure it with `cmake --fresh` (CMake 3.24+), to use the detection.

## Python bindings (optional)

The bindings exist to test the library against NumPy and PyTorch. They are off by default, so the library itself stays dependency-free. Turning them on fetches [pybind11](https://github.com/pybind/pybind11) and needs the Python development headers; the tests need `numpy` and `pytest`, and use `torch` if it is installed.

The easiest way to build and test them is with [uv](https://docs.astral.sh/uv/), which creates `.venv`, installs the package and its test dependencies (including CPU-only PyTorch), and rebuilds when a C++ file changes:

```bash
uv sync           # create .venv and install everything
uv run pytest     # rebuild if needed, then run the tests
uv build          # write a wheel and source archive to dist/
```

The wheel only works with the Python version and platform it was built on, and on CPUs that support the same kernels, and links against the system's OpenMP runtime, so it isn't suitable for PyPI as is.

This uses the best kernels for your computer. To test others, pass the option to `uv run` itself:

```bash
uv run -C cmake.define.ENABLE_AVX2=ON pytest    # the AVX2 kernels
uv run -C cmake.define.ENABLE_AVX2=OFF pytest   # the plain loops
```

Or use CMake directly, with a Python that has the test dependencies installed:

```bash
cmake -S . -B build-python -DBUILD_PYTHON=ON -DENABLE_ASAN=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-python
ctest --test-dir build-python --output-on-failure
```

```python
import numpy as np
import transformers_lite as tl

t = tl.Tensor(np.ones((2, 3), dtype=np.float32))  # copies the input
t.numpy()                                          # view sharing the tensor's memory
t.transpose(0, 1).narrow(1, 0, 1)                  # tensors sharing memory, as in PyTorch

layer = tl.Linear(3, 4)                            # random weights, as in PyTorch
layer.load_state_dict({"weight": np.ones((4, 3), dtype=np.float32)})  # NumPy arrays or CPU torch tensors
layer(tl.Tensor(np.ones(3, dtype=np.float32)))     # same as layer.forward(...)
```

A whole model works the same way:

```python
config = tl.TransformerConfig(embed_dim=32, hidden_dim=64, num_layers=2, num_heads=4, num_kv_heads=2, vocab_size=100, seq_len=16)
model = tl.Transformer(config)
cache = model.make_cache()
model.forward([5, 17, 42], 0, cache)  # logits (3, 100) for positions 0 to 2
model.forward(7, 3, cache)            # logits (100,) for position 3
```

`tl.bfloat16_weights` and `tl.float16_weights` contain the same layers with weights stored in those types, for example `tl.bfloat16_weights.Transformer(config)`.

The module also exposes the ops, `RMSNorm`, `Embedding`, `FeedForward`, `MultiheadAttention`, `TransformerBlock` and `KVCache`. See `python/tests` for comparisons against PyTorch.

## Usage

The library is header-only. Link against the `transformers_lite` CMake target:

```cmake
add_subdirectory(transformers-lite)
target_link_libraries(your_target PRIVATE transformers_lite)
```

Then include the headers you need:

```cpp
#include <iostream>

#include <transformers-lite/core/ops.hpp>
#include <transformers-lite/core/tensor.hpp>

using namespace transformers_lite;

int main() {
    Tensor<CPU, float> x(Shape(2));
    x(0) = 1.0f;
    x(1) = 2.0f;

    Tensor<CPU, float> y;
    y = x + x; // evaluated on assignment

    std::cout << y(0) << " " << y(1) << "\n"; // 2 4
}
```

### Coming from PyTorch

Arguments have PyTorch's names and order where there is a counterpart: `embed_dim`, `num_heads` and `input` in Python, and the same in camelCase in C++ (`embedDim`).

| PyTorch | C++ | Python |
|---|---|---|
| `a + b`, `a - b`, `a * b`, `a / b` | same, for equal shapes (no broadcasting) | same |
| `torch.matmul(input, other)` | `matmul(input, other)`, `other` must be 2-D | `tl.matmul(input, other)` |
| `F.linear(input, weight)` | `linear(input, weight)` | `tl.linear(input, weight)` |
| `F.silu(input)` | `silu(input)` | `tl.silu(input)` |
| `F.rms_norm(input, (n,), weight, eps=1e-5)` | `rmsNorm(input, weight, 1e-5)` | `tl.rms_norm(input, weight, 1e-5)` |
| `F.scaled_dot_product_attention(q, k, v, is_causal=True)` | `scaledDotProductAttention(q, k, v, scratch, true)` | `tl.scaled_dot_product_attention(q, k, v, is_causal=True)` |
| `x.transpose(0, 1)`, `x.narrow(1, 0, 2)`, `x.view(2, 3)` | same, but `x.view(Shape(2, 3))` | same |
| `nn.Linear(in, out, bias=False)` | `Linear<CPU, float>(in, out)` | `tl.Linear(in, out)` |
| `nn.RMSNorm(n, eps=1e-5)` | `RMSNorm<CPU, float>(n, 1e-5)` | `tl.RMSNorm(n, 1e-5)` |
| `nn.Embedding(num, dim)` | `Embedding<CPU, float>(num, dim)` | `tl.Embedding(num, dim)` |
| `layer(x)` or `layer.forward(x)` | same | same |
| `nn.MultiheadAttention(embed_dim, num_heads, bias=False, batch_first=True)` | `MultiheadAttention<CPU, float>(embedDim, numHeads)` | `tl.MultiheadAttention(embed_dim, num_heads)` |
| `layer.load_state_dict(weights)` | `layer.loadStateDict(weights)` | `layer.load_state_dict(weights)` |
| `torch.manual_seed(42)` | `manualSeed(42)` | `tl.manual_seed(42)` |

The main differences:

- `MultiheadAttention` is always causal, applies rotary position embeddings (RoPE), and takes a `KVCache` and a position. Its weights are named `wq`, `wk`, `wv` and `wo`.
- `TransformerBlock` is a Llama-style decoder block: RMSNorm, attention, RMSNorm, then a SwiGLU `FeedForward`, each half with a residual connection. There is no encoder or cross-attention.
- There are no gradients, bias, dropout or attention masks.

### Views

`slice`, `transpose` and `narrow` return views that share the tensor's memory:

```cpp
std::vector<float> values{1, 2, 3, 4, 5, 6};
Tensor<CPU, float> m(Shape(2, 3), values);

Tensor<CPU, float> t(m.transpose(0, 1));    // (3, 2), borrows m's memory
Tensor<CPU, float> c(m.narrow(1, 1, 2));    // columns 1 and 2
Tensor<CPU, float> sum;
sum = c.contiguous() + c.contiguous();      // ops need contiguous tensors
```

Ops throw `std::invalid_argument` when given a view that isn't contiguous. Tensors have at most 8 dimensions. There are two exceptions.

The second argument of `matmul` can be the transpose of a contiguous matrix. As in PyTorch, `matmul(input, other)` is `input @ other`, and `linear(input, weight)` is `input @ weight.T`, which is what a `Linear` layer computes.

`scaledDotProductAttention` accepts strided inputs: like PyTorch's, it takes `(heads, seq, head_dim)` tensors, optionally with a batch dimension in front, and only their rows (the last dimension) must be contiguous. A `(seq, heads * head_dim)` tensor can therefore be used without copying:

```cpp
constexpr size_t seq = 5, heads = 2, headDim = 4;
std::vector<float> values(seq * heads * headDim, 1.0f);
Tensor<CPU, float> data(Shape(seq, heads * headDim), values);

Tensor<CPU, float> x(data.view(Shape(seq, heads, headDim)).transpose(0, 1)); // (heads, seq, headDim)
Tensor<CPU, float> scratch(Shape(heads, seq));
Tensor<CPU, float> out;
out = scaledDotProductAttention(x, x, x, scratch, /*isCausal=*/true);
```

If the key and value have fewer heads than the query, consecutive query heads share one (grouped-query attention).

### Creating layers

Constructors take sizes and initialize random weights, with the same distributions as PyTorch's `nn.Linear` and `nn.Embedding`:

```cpp
#include <transformers-lite/layers/transformer.hpp>

manualSeed(42); // optional
Linear<CPU, float> linear(16, 32);             // (inFeatures, outFeatures)
FeedForward<CPU, float> feedforward(16, 40);   // (embedDim, hiddenDim)
MultiheadAttention<CPU, float> attention(16, 4, 2); // (embedDim, numHeads, numKvHeads = numHeads)
```

To use existing weights, call `loadStateDict`, which every layer and `Transformer` have. It copies the weights into the layer and its sub-layers. If they have other names, pass a map from the layer's name to the name in the state dict:

```cpp
Tensor<CPU, float> q(Shape(16, 16)), k(Shape(8, 16)), v(Shape(8, 16)), o(Shape(16, 16)); // fill these with your weights
StateDict<float> weights{{"q_proj.weight", q}, {"k_proj.weight", k}, {"v_proj.weight", v}, {"o_proj.weight", o}};

attention.loadStateDict(weights, {{"wq.weight", "q_proj.weight"}, {"wk.weight", "k_proj.weight"},
                                  {"wv.weight", "v_proj.weight"}, {"wo.weight", "o_proj.weight"}});
```

Names are relative to the layer you call it on, such as `layers.0.attention.wq.weight` for a `Transformer`; `stateDict()` returns them all. Two names may map to the same entry, for example to load the embedding table into the output layer too. Missing or extra weights throw `std::invalid_argument`, unless you pass `strict = false` as the third argument; then they are listed in the returned `LoadResult`.

For large models, skip the random weights that you are about to overwrite: for 7 billion weights, that saves 10 to 25 seconds. Weights that you then don't load hold arbitrary values:

```cpp
Transformer<CPU, float> model = [&] {
    SkipRandomInit skip; // new layers in this scope leave their random weights uninitialized
    return Transformer<CPU, float>(config);
}();
model.loadStateDict(weights);
```

### Storing weights as bfloat16 or float16

The second template argument of a layer is usually `float`. With `BFloat16Weights` or `Float16Weights`, the weights take half the memory. Calculations, inputs, outputs and the KV cache stay in `float`:

```cpp
Transformer<CPU, float> model(config);
Transformer<CPU, BFloat16Weights> small(config);
small.loadStateDict(model.stateDict()); // rounds the weights
```

`loadStateDict` accepts weights of any of these types and converts them. Use the type your model was saved in, because then nothing is lost. `float16` is more precise, but its largest value is 65504, and larger weights become infinity. The results are exactly those of a `float` model with the same rounded weights.

### Position embedding settings

`TransformerConfig` has Llama 2's settings by default. For other models, set the RoPE base, `rope.theta`, and the epsilon of the RMSNorm layers, `norm_eps`. Llama 3.1 and later also scale the RoPE frequencies, `"rope_type": "llama3"` in Hugging Face's `config.json`. For Llama 3.2 1B:

```cpp
TransformerConfig config{.embed_dim = 2048, .hidden_dim = 8192, .num_layers = 16, .num_heads = 32, .num_kv_heads = 8, .vocab_size = 128256, .seq_len = 4096};
config.rope = {.theta = 500000, .scaling = RopeScaling{.factor = 32, .low_freq_factor = 1, .high_freq_factor = 4, .original_seq_len = 8192}};
config.norm_eps = 1e-5F;
```

With the wrong settings, a model still runs, but its output is wrong. In Python, pass `rope=tl.RopeConfig(theta=..., scaling=tl.RopeScaling(...))` and `norm_eps=...` to `tl.TransformerConfig`. `MultiheadAttention` and `TransformerBlock` take the same settings.

### Sequences and batches

Layers accept `(embed_dim,)`, `(seq, embed_dim)` or `(batch, seq, embed_dim)`. A `Transformer` takes one token, `(seq,)` or `(batch, seq)` tokens, and returns logits of the same shape followed by `vocab_size`. Passing a whole prompt at once gives the same logits as one token at a time, but faster:

```cpp
TransformerConfig config{.embed_dim = 32, .hidden_dim = 64, .num_layers = 2, .num_heads = 4, .num_kv_heads = 2, .vocab_size = 100, .seq_len = 16};
Transformer<CPU, float> model(config);

std::vector<int> prompt{5, 17, 42};
model.forward(TensorView<int>(prompt.data(), Shape(3)), 0); // (3, 100), positions 0 to 2
model.forward(7, 3);                                        // (100,), position 3
```

`forward(tokens, pos)` keeps the key/value cache inside the model. To run several sequences independently, give each its own cache. To run them together, use a batch:

```cpp
auto cacheA = model.makeCache();
auto cacheB = model.makeCache();
model.forward(5, 0, cacheA);
model.forward(9, 0, cacheB);

std::vector<int> prompts{5, 17, 42, 9, 1, 3};
auto batchCache = model.makeCache(2);
model.forward(TensorView<int>(prompts.data(), Shape(2, 3)), 0, batchCache); // (2, 3, 100)
```

Sequences in a batch advance together, so their prompts must have the same length. Feed positions in order from 0. The returned logits are overwritten by the next `forward` call, and a model must not be used from several threads at once. `MultiheadAttention` and `TransformerBlock` always take a `KVCache` argument.

To call a layer that uses attention yourself, create the cache with its sizes:

```cpp
MultiheadAttention<CPU, float> attention(16, 4);
KVCache<CPU, float> cache(/*seqLen=*/32, attention.kvDim());
Tensor<CPU, float> x = normalTensor<CPU, float>(Shape(5, 16)); // (seq, embed_dim)
attention.forward(x, x, x, cache, 0);                         // (5, 16), positions 0 to 4
```

### AVX2, AVX-512 and NEON

On x86, CMake tests whether your computer can run the AVX-512 or AVX2 kernels, and compiles everything that links to `transformers_lite` for the best ones. **Such a program crashes on CPUs without these instructions.** If it has to run on other computers too, choose the kernels yourself:

| CPUs it has to run on | CMake option | Flags, if you don't use CMake |
|---|---|---|
| With AVX-512 | `-DENABLE_AVX512=ON` | `-mavx512f` |
| Most x86 CPUs since about 2013 | `-DENABLE_AVX2=ON` | `-mavx2 -mfma -mf16c` |
| Any | `-DENABLE_AVX2=OFF` | none; several times slower on prompts |

Without CMake, nothing is detected, so set the flags yourself. When cross-compiling, CMake can't test the CPU either and uses the plain loops unless you set an option.

The kernels apply to `float` tensors, and `linear` also has them for `bfloat16` and `float16` weights. `-mf16c` is only needed for `float16`, which is much slower without it. `rope` always runs as plain C++, and simple ops such as `add` have no AVX2 kernel, because the compiler generates good code for them. Results can differ between the builds in the last digits. For the best speed, compile with optimizations (`-O3`, or `-DCMAKE_BUILD_TYPE=Release` in a project that includes this one) and OpenMP (`-fopenmp`). `-march=native` was no faster than these flags.

On 64-bit Arm, such as Apple Silicon and AWS Graviton, the NEON kernels are always used: every such CPU has NEON, so no option or flag is needed. They cover the same ops, including `bfloat16` and `float16` weights. On an Apple M4, prompts ran about twice as fast as with the plain loops, and single tokens with `float16` weights about five times. Single tokens with `float32` or `bfloat16` weights barely change, because reading the weights from memory limits them. Apple's Clang has no OpenMP of its own: install it with `brew install libomp`, which CMake then finds, or the ops run on one thread.

## Benchmark against PyTorch

```bash
uv run python benchmarks/benchmark.py
uv run python benchmarks/benchmark.py --help   # model size, prompt length, threads, ...
```

This compares the latency of the C++ ops, `FeedForward` and a whole `Transformer` with PyTorch in eager mode. The C++ code is compiled and timed as a separate program, so the Python bindings aren't involved. It uses `g++` (set `CXX` for another compiler, which needs OpenMP), and AVX-512 or AVX2 if the CPU has it. Both models get the same weights and number of threads, and the script stops if their logits differ. `--no-avx512` limits both sides to AVX2, and `--no-simd-flags` compiles the C++ code without AVX2 or AVX-512. `--weights bfloat16` or `--weights float16` stores the C++ weights in that type; the whole PyTorch model is then converted to it, because PyTorch can't store only the weights that way.

The MFU columns (model FLOPs utilization) show the share of the CPU's peak FLOP/s, measured on the same threads, that goes into the matrix products the model needs. They are the same FLOP counts and peak for both libraries. A single token has a low MFU even with fast code if the weights don't fit in the cache, because the cores wait for memory.

The results depend on the CPU. PyTorch multiplies matrices with Intel MKL, which may not use AVX-512 on AMD CPUs even when the C++ code does.

## Adding your own op and layer

You can add both in your own code, without changing the library. This example adds a leaky ReLU op, then a small layer that uses it.

### An op

An op is a struct that describes the result, plus a function that creates it:

```cpp
#include <transformers-lite/core/init.hpp>
#include <transformers-lite/core/ops.hpp>
#include <transformers-lite/layers/linear.hpp>
#include <transformers-lite/layers/rms_norm.hpp>

using namespace transformers_lite;

template <class T>
struct LeakyReluExpr {
    TensorView<T> x;
    T slope;

    // The shape of the result
    Shape outputShape() const { return x.shape(); }

    // Compute the result into out, which already has that shape
    void evalInto(TensorView<T> &out) const {
        for (size_t i = 0; i < x.size(); ++i) {
            out[i] = x[i] > 0 ? x[i] : slope * x[i];
        }
    }
};

template <class Device, class T>
auto leakyRelu(const Tensor<Device, T> &x, T slope) {
    return LeakyReluExpr<T>{x, slope};
}
```

Use it like the built-in ops. Nothing is computed until you assign the result to a `Tensor`:

```cpp
std::vector<float> values{-2.0f, -1.0f, 0.0f, 3.0f};
Tensor<CPU, float> x(Shape(4), values);
Tensor<CPU, float> y;
y = leakyRelu(x, 0.1f); // [-0.2, -0.1, 0, 3]
```

- Check the inputs in the function that creates the op, and throw `std::invalid_argument` if they don't fit.
- `x[i]` works for any view. If your op reads `x.data()` instead, call `requireContiguous("leakyRelu", x)` first.
- `x = leakyRelu(x, 0.1f)` works in place because each output element only depends on the same input element. For other ops, assign to a different tensor.

### A layer

This layer normalizes its input, passes it through two `Linear` layers and adds the input back. In PyTorch it would be:

```python
class Adapter(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.norm = nn.RMSNorm(embed_dim, eps=1e-5)
        self.down = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.up = nn.Linear(hidden_dim, embed_dim, bias=False)

    def forward(self, x):
        hidden = F.leaky_relu(self.down(self.norm(x)), 0.1)
        return x + self.up(hidden)
```

Here, derive from `Module`, list the weights in `stateDict()` and write `forward`:

```cpp
template <class Device, class T>
class Adapter : public Module<Device, T> {
    // Short names, so that the rest reads without template arguments
    using Tensor = transformers_lite::Tensor<Device, T>;
    using Linear = transformers_lite::Linear<Device, T>;
    using RMSNorm = transformers_lite::RMSNorm<Device, T>;

 public:
    Adapter(size_t embedDim, size_t hiddenDim) : m_norm(embedDim), m_down(embedDim, hiddenDim), m_up(hiddenDim, embedDim) {}

    // All weights by name, which is what loadStateDict() uses
    StateDict<T> stateDict() const override {
        StateDict<T> weights;
        weights.addLayerWeights("norm", m_norm.stateDict()); // adds "norm.weight"
        weights.addLayerWeights("down", m_down.stateDict()); // adds "down.weight"
        weights.addLayerWeights("up", m_up.stateDict());     // adds "up.weight"
        return weights;
    }

    Tensor &forward(const Tensor &x) {
        Tensor &hidden = m_down(m_norm(x));
        hidden = leakyRelu(hidden, T(0.1));
        m_out = x + m_up(hidden);
        return m_out;
    }
    Tensor &operator()(const Tensor &x) { return forward(x); } // so that adapter(x) works

 private:
    RMSNorm m_norm;
    Linear m_down; // embedDim -> hiddenDim
    Linear m_up;   // hiddenDim -> embedDim
    Tensor m_out;  // working buffer, allocated by the first forward()
};
```

It works like the built-in layers, including `loadStateDict`, sequences and batches:

```cpp
Adapter<CPU, float> adapter(16, 4); // random weights
Tensor<CPU, float> input = normalTensor<CPU, float>(Shape(2, 5, 16)); // (batch, seq, embed_dim)
Tensor<CPU, float> &output = adapter(input);                          // (2, 5, 16)
```

If your layer has a weight of its own, store it as a `Tensor` member and add it in `stateDict()` with `weights["scale"] = m_scale;`. [`linear.hpp`](include/transformers-lite/layers/linear.hpp) is a short example.

`forward` returns a reference to a buffer that the next call overwrites. Copy the result if you need to keep it. For a layer with a key/value cache, see [`attention.hpp`](include/transformers-lite/layers/attention.hpp).

### An op with its own SIMD kernel

If the compiler's own optimization of `evalInto` isn't fast enough, add a kernel to the library, as the built-in ops do:

1. Add a plain loop to `PlainKernels<T>` in `include/transformers-lite/core/ops/plain_kernels.hpp`. `Ops<CPU, T>` inherits it.
2. Add a function with the same name and arguments to `AVX512Kernels` in `avx512_kernels.hpp`, `AVX2Kernels` in `avx2_kernels.hpp`, `NEONKernels` in `neon_kernels.hpp`, or any of them. It replaces the plain loop in those builds. `AVX512Kernels::exp` computes `exp` for 16 floats at once, `AVX2Kernels::exp` for 8 and `NEONKernels::exp` for 4.
3. Give your struct a `Device` template parameter as well, and call `Ops<Device, T>::yourMethod(...)` from `evalInto`.

To support another instruction set, write a struct like `AVX2Kernels` with the kernels it can speed up, and select it at the top of `cpu_ops.hpp`.
