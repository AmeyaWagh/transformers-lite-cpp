# transformers-lite

[![CI](https://github.com/AmeyaWagh/transformers-lite-cpp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AmeyaWagh/transformers-lite-cpp/actions/workflows/ci.yml?query=branch%3Amain)

Transformer inference in C++. A header-only library providing tensor operations and transformer building blocks.

The library has **zero external dependencies** — it relies only on the C++ standard library. OpenMP `#pragma` directives are used in a few hot loops for optional parallelism but are silently ignored by compilers without OpenMP support.

## Requirements

- CMake 3.16+
- C++20 compiler (GCC 11+, Clang 14+)

## Build

```bash
cmake -S . -B build
cmake --build build
```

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
| `ENABLE_AVX512` | `OFF` | Use the AVX-512 kernels; the CPU must support AVX-512F |
| `ENABLE_CUDA` | `OFF` | CUDA backend, not implemented yet |

## Python bindings (optional)

The bindings exist to test the library against NumPy and PyTorch. They are off by default, so the library itself stays dependency-free. Turning them on fetches [pybind11](https://github.com/pybind/pybind11) and needs the Python development headers; the tests need `numpy` and `pytest`, and use `torch` if it is installed.

The easiest way to build and test them is with [uv](https://docs.astral.sh/uv/), which creates `.venv`, installs the package and its test dependencies (including CPU-only PyTorch), and rebuilds when a C++ file changes:

```bash
uv sync           # create .venv and install everything
uv run pytest     # rebuild if needed, then run the tests
uv build          # write a wheel and source archive to dist/
```

The wheel only works with the Python version and platform it was built on, and links against the system's OpenMP runtime, so it isn't suitable for PyPI as is.

To test the AVX-512 kernels, pass the option to `uv run` itself, since a plain `uv run` rebuilds without it:

```bash
uv run -C cmake.define.ENABLE_AVX512=ON pytest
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
layer.forward(tl.Tensor(np.ones(3, dtype=np.float32)))
```

The module also exposes the ops, `FeedForward`, `MultiheadAttention`, `TransformerBlock` and `Transformer`. See `python/tests` for comparisons against PyTorch.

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

Ops throw `std::invalid_argument` when given a view that isn't contiguous. Tensors have at most 8 dimensions.

`scaledDotProductAttention` is the exception: like PyTorch's, it takes `(heads, seq, head_size)` tensors, optionally with a batch dimension in front, and only their rows (the last dimension) must be contiguous. A `(seq, heads * head_size)` tensor can therefore be used without copying:

```cpp
constexpr size_t seq = 5, heads = 2, headSize = 4;
std::vector<float> values(seq * heads * headSize, 1.0f);
Tensor<CPU, float> data(Shape(seq, heads * headSize), values);

Tensor<CPU, float> x(data.view(Shape(seq, heads, headSize)).transpose(0, 1)); // (heads, seq, headSize)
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
FeedForward<CPU, float> feedforward(16, 40);   // (dim, hiddenDim)
MultiheadAttention<CPU, float> attention(16, 4, 2); // (dim, nHeads, kvHeads = nHeads)
```

To use existing weights, call `loadStateDict`, which every layer and `Transformer` have. It copies the weights into the layer and its sub-layers. If they have other names, pass a map from the layer's name to the name in the state dict:

```cpp
Tensor<CPU, float> q(Shape(16, 16)), k(Shape(8, 16)), v(Shape(8, 16)), o(Shape(16, 16)); // fill these with your weights
StateDict<float> weights{{"q_proj.weight", q}, {"k_proj.weight", k}, {"v_proj.weight", v}, {"o_proj.weight", o}};

attention.loadStateDict(weights, {{"wq.weight", "q_proj.weight"}, {"wk.weight", "k_proj.weight"},
                                  {"wv.weight", "v_proj.weight"}, {"wo.weight", "o_proj.weight"}});
```

Names are relative to the layer you call it on, such as `layers.0.attention.wq.weight` for a `Transformer`; `stateDict()` returns them all. Two names may map to the same entry, for example to load the embedding table into the output layer too. Missing or extra weights throw `std::invalid_argument`, unless you pass `strict = false` as the third argument; then they are listed in the returned `LoadResult`.

### Sequences and batches

Layers accept `(dim,)`, `(seq, dim)` or `(batch, seq, dim)`. A `Transformer` takes one token, `(seq,)` or `(batch, seq)` tokens, and returns logits of the same shape followed by `vocab_size`. Passing a whole prompt at once gives the same logits as one token at a time, but faster:

```cpp
TransformerConfig config{.dim = 32, .hidden_dim = 64, .n_layers = 2, .n_heads = 4, .n_kv_heads = 2, .vocab_size = 100, .seq_len = 16};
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

## Adding custom ops

Most custom ops only require a new **expression struct** — no changes to the library internals.

An expression must satisfy the `TensorExpr<E, COMPUTE, T>` concept:

| Method | Description |
|---|---|
| `Shape outputShape() const` | Returns the shape of the result |
| `void evalInto(TensorView<T>& out) const` | Writes the computed result into `out` |

`Tensor::operator=` detects this interface automatically, so the assignment syntax `result = myExpr(...)` just works.

### Example: element-wise clamp

```cpp
#include <transformers-lite/core/ops/exprs.hpp>

namespace transformers_lite {

template <template <class> class COMPUTE, typename T>
struct ClampExpr {
    using value_type = T;
    TensorView<T> x;
    T low, high;

    Shape outputShape() const { return x.shape(); }

    void evalInto(TensorView<T>& out) const {
        for (size_t i = 0; i < x.size(); ++i)
            out[i] = std::clamp(x[i], low, high);
    }
};

template <template <class> class COMPUTE, typename T>
auto clamp(const Tensor<COMPUTE, T>& x, T low, T high) -> ClampExpr<COMPUTE, T> {
    return {TensorView<T>{x}, low, high};
}

} // namespace transformers_lite
```

If your op reads `x.data()` directly, call `requireContiguous("clamp", x)` first, as the built-in ops do. `x[i]` works for any view.

Usage:

```cpp
std::vector<float> values{-2.f, 0.5f, 1.5f, 3.f};
Tensor<CPU, float> x(Shape(4), values);
Tensor<CPU, float> y;
y = clamp(x, 0.f, 1.f); // y == [0, 0.5, 1, 1]
```

### When you also need a new backend kernel

If the op is compute-intensive and needs an AVX-512 (or future CUDA) fast path, add the dispatch inside `evalInto` using the existing `Ops<COMPUTE, T>` pattern:

1. Add the method to `Ops<CPU, T>` in `include/transformers-lite/core/ops/cpu_ops.hpp`.
2. Add an AVX-512 implementation in `include/transformers-lite/core/ops/avx512_ops.hpp` under `#ifdef __AVX512F__`, then dispatch with `if constexpr` inside the `Ops<CPU, T>` method.
3. Call `Ops<COMPUTE, T>::yourMethod(...)` from `evalInto`.
