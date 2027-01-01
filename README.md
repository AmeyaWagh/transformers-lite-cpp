# transformers-lite

[![CI](https://github.com/AmeyaWagh/transformers-lite-cpp/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/AmeyaWagh/transformers-lite-cpp/actions/workflows/ci.yml?query=branch%3Amain)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![C++20 or newer](https://img.shields.io/badge/C%2B%2B-20%20or%20newer-blue?logo=cplusplus)](#building-and-speed)

**Write a Hugging Face-style model in C++, and load its pre-trained weights.**

transformers-lite is a header-only C++20 library with PyTorch-like layers. It is made for researchers and tinkerers who want to implement a model themselves and learn how it works.

> **This is not yet another LLM inference engine.** An engine runs models for you, as fast as possible. This library helps you write a model yourself, and understand every step of it. If you just want to chat with a model, [other projects](#something-else-may-suit-you-better) do that better.

With transformers-lite, you:

1. **Write** the model as a class made of layers, much like in PyTorch.
2. **Load** its pre-trained weights from Hugging Face, by name.
3. **Check** it against the original, layer by layer.

![The forward function of a Llama layer in PyTorch and in C++ with transformers-lite, side by side. The steps are the same, and both give the same numbers.](.github/images/pytorch-vs-cpp.png)

You can also build the [example program](#run-llama-and-qwen3) and run a model locally. This is Qwen3 0.6B on a CPU (Ryzen 9 7950X), at its real speed:

![llm_chat in a terminal: Qwen3 explains in one sentence what a tensor is, and then gives a short example](.github/images/llm_chat.gif)

**Contents:** [Features](#features) · [Write a model](#write-a-model) · [Run Llama and Qwen3](#run-llama-and-qwen3) · [Add it to your project](#add-it-to-your-project) · [Coming from PyTorch](#coming-from-pytorch) · [Tensors](#tensors) · [Layers and models](#layers-and-models) · [Your own ops and layers](#your-own-ops-and-layers) · [Building and speed](#building-and-speed) · [Contributing](#contributing) · [Development](#development)

## Features

- **Header-only.** Add the include path and you're done: there is nothing to build, install or link. You can also open any layer or op, change it, and step through it in a debugger.
- **No dependencies.** It needs only the C++20 standard library, so your model fits into any C++ project. OpenMP is optional, for using several threads.
- **Reads like PyTorch.** Layers and arguments have PyTorch's names where possible, and the model code shows the PyTorch equivalent above each step. So you can compare it with the original line by line.
- **Loads Hugging Face models.** `Checkpoint` copies `safetensors` weights into your own layers by name. A missing weight or a wrong shape is an error, because a model with a mistake in it often still runs. [Llama 2, Llama 3 and Qwen3](#run-llama-and-qwen3) are included, with their tokenizers.
- **No export step.** Train your own model in PyTorch, save its weights, and [load them straight into C++](#5-use-a-model-that-you-trained-yourself). If the results differ, you can compare the two layer by layer, which is hard with an exported graph.
- **Expressions.** `silu(x)` only describes a calculation. It runs when you assign it, `y = silu(x)`, and writes straight into `y`, without a temporary tensor. That is also why `x = silu(x)` works in place. [Your own ops](#an-op) work in the same way. Write one op per assignment: they can't be nested, as in `y = silu(a + b)`.
- **Views.** `x[{Slice(), Slice(2, 5)}]`, `transpose`, `unflatten` and others share the tensor's memory instead of copying it. Attention uses this to split its heads and to read the key/value cache.
- **Reuses memory.** Each layer keeps its output buffer. Once a model has processed its first prompt, generating tokens allocates no memory.
- **Kernels chosen at compile time.** There are [kernels for AVX2, AVX-512 and NEON](#avx2-avx-512-and-neon), and plain C++ for everything else. CMake picks the best ones for your computer, so nothing has to be decided while the model runs.
- **Small weights.** Weights can stay in [`bfloat16` or `float16`](#storing-weights-as-bfloat16-or-float16), which takes half the memory of `float`. Calculations still use `float`.
- **Python bindings.** They are [optional](#python-bindings), and let you compare your layers with PyTorch in a few lines.

**Is a layer or model missing?** [Contribute it](#contributing)!

### Supported hardware

[![x86: AVX2](https://img.shields.io/badge/x86-AVX2-success)](#avx2-avx-512-and-neon)
[![x86: AVX-512](https://img.shields.io/badge/x86-AVX--512-success)](#avx2-avx-512-and-neon)
[![Arm64: NEON](https://img.shields.io/badge/Arm64-NEON-success)](#avx2-avx-512-and-neon)
[![Apple Silicon: NEON](https://img.shields.io/badge/Apple%20Silicon-NEON-success)](#avx2-avx-512-and-neon)
[![Other CPUs: plain C++](https://img.shields.io/badge/other%20CPUs-plain%20C%2B%2B-lightgrey)](#avx2-avx-512-and-neon)

The green ones have their own fast kernels. Other CPUs use plain C++ loops, which are slower. There is no GPU support yet.

## Write a model

### 1. Write a layer

This is the feed-forward layer of Llama, in PyTorch:

```python
class LlamaMLP(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.gate_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, embed_dim, bias=False)

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        hidden = F.silu(gate)
        hidden = hidden * up
        return self.down_proj(hidden)
```

And with transformers-lite:

```cpp
#include <transformers-lite/hf/hf_loader.hpp>

using namespace transformers_lite;

class LlamaMLP : public Module<CPU, float> {
    using Tensor = transformers_lite::Tensor<CPU, float>;
    using Linear = transformers_lite::Linear<CPU, float>;

 public:
    LlamaMLP(size_t embedDim, size_t hiddenDim)
        : gate_proj(embedDim, hiddenDim), up_proj(embedDim, hiddenDim), down_proj(hiddenDim, embedDim) {}

    Tensor &forward(const Tensor &x) {
        const Tensor &gate = gate_proj(x);
        const Tensor &up = up_proj(x);
        hidden = silu(gate);
        hidden = hidden * up;
        return down_proj(hidden);
    }
    Tensor &operator()(const Tensor &x) { return forward(x); }

    // PyTorch finds the weights by itself. In C++, list them once.
    StateDict<float> stateDict() const override {
        StateDict<float> weights;
        weights.addLayerWeights("gate_proj", gate_proj.stateDict());
        weights.addLayerWeights("up_proj", up_proj.stateDict());
        weights.addLayerWeights("down_proj", down_proj.stateDict());
        return weights;
    }

 private:
    Linear gate_proj, up_proj, down_proj;
    Tensor hidden;
};
```

### 2. Load its pre-trained weights

`Checkpoint` reads Hugging Face's `safetensors` files. Tell it which weight goes where: on the left the name in your layer, on the right the name in the file. This uses the first layer of Llama 3.2 1B (see [below](#run-llama-and-qwen3) for how to download it):

```cpp
LlamaMLP mlp(2048, 8192); // the sizes of Llama 3.2 1B
const Checkpoint checkpoint("./Llama-3.2-1B-Instruct");
checkpoint.loadInto(mlp, {{"gate_proj.weight", "model.layers.0.mlp.gate_proj.weight"},
                          {"up_proj.weight", "model.layers.0.mlp.up_proj.weight"},
                          {"down_proj.weight", "model.layers.0.mlp.down_proj.weight"}});

const Tensor<CPU, float> x = fullTensor<CPU, float>(Shape(1, 2048), 0.1f);
const Tensor<CPU, float> &y = mlp(x);
std::cout << y[0] << " " << y[1] << " " << y[2] << "\n"; // -0.00236088 -0.00560578 -0.00212411
```

A missing weight or a wrong shape is an error, so you find out right away.

### 3. Check it against the original

A model with a mistake in it often still runs, and just gives worse results. So compare each layer with the original as you go. The same input in Python:

```python
import torch
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("./Llama-3.2-1B-Instruct", dtype=torch.float32)
x = torch.full((1, 2048), 0.1)
print(model.model.layers[0].mlp(x)[0, :3].tolist())
# [-0.0023608815390616655, -0.00560578191652894, -0.002124104415997863]
```

The numbers agree up to rounding, so the layer does the same as the original.

### 4. Put the layers together

A model is a layer made of other layers. This is a whole language model like Llama, made from the library's layers:

```cpp
class LanguageModel : public Module<CPU, float> {
    using Tensor = transformers_lite::Tensor<CPU, float>;
    using KVCache = transformers_lite::KVCache<CPU, float>;

 public:
    explicit LanguageModel(const TransformerConfig &config)
        : embed_tokens(config.vocab_size, config.embed_dim), norm(config.embed_dim, config.norm_eps), lm_head(config.embed_dim, config.vocab_size) {
        for (int i = 0; i < config.num_layers; ++i) {
            layers.emplace_back(config.embed_dim, config.num_heads, config.num_kv_heads, config.hidden_dim, config.rope, config.norm_eps);
            caches.emplace_back(config.seq_len, layers.back().kvDim()); // keys and values of earlier tokens
        }
    }

    // tokens: (seq,), pos: position of the first one. Returns the logits, (seq, vocab_size)
    Tensor &forward(const TensorView<int> &tokens, int pos) {
        // PyTorch: x = self.embed_tokens(tokens)
        Tensor *x = &embed_tokens(tokens); // a pointer, because it moves on to the output of each layer

        // PyTorch: for layer, cache in zip(self.layers, caches): x = layer(x, cache, pos)
        for (size_t i = 0; i < layers.size(); ++i) {
            x = &layers[i](*x, caches[i], pos);
        }

        // PyTorch: x = self.norm(x)
        x = &norm(*x);

        // PyTorch: logits = self.lm_head(x)
        Tensor &logits = lm_head(*x);
        return logits;
    }
    Tensor &operator()(const TensorView<int> &tokens, int pos) { return forward(tokens, pos); }

    StateDict<float> stateDict() const override {
        StateDict<float> weights;
        weights.addLayerWeights("embed_tokens", embed_tokens.stateDict());
        for (size_t i = 0; i < layers.size(); ++i) {
            weights.addLayerWeights("layers." + std::to_string(i), layers[i].stateDict());
        }
        weights.addLayerWeights("norm", norm.stateDict());
        weights.addLayerWeights("lm_head", lm_head.stateDict());
        return weights;
    }

 private:
    Embedding<CPU, float> embed_tokens;
    std::vector<TransformerBlock<CPU, float>> layers;
    RMSNorm<CPU, float> norm;
    Linear<CPU, float> lm_head;
    std::vector<KVCache> caches;
};
```

The library's own [`Transformer`](include/transformers-lite/layers/transformer.hpp) is written in the same way. Good files to read next are [`feedforward.hpp`](include/transformers-lite/layers/feedforward.hpp), [`transformer_block.hpp`](include/transformers-lite/layers/transformer_block.hpp) and [`attention.hpp`](include/transformers-lite/layers/attention.hpp).

If you load attention weights from Hugging Face yourself, note that it orders the rows of `q_proj` and `k_proj` differently. `reorderForRope` in [`hf_loader.hpp`](include/transformers-lite/hf/hf_loader.hpp) explains and converts this. `AutoModel`, in the next section, does it for you.

### 5. Use a model that you trained yourself

The same works for your own PyTorch models, without an export step such as ONNX. Train the model in PyTorch and save its weights:

```python
import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from torch import nn

class Multiply(nn.Module):  # learns to multiply two numbers
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(2, 32)
        self.down = nn.Linear(32, 1)

    def forward(self, x):
        hidden = self.up(x)
        hidden = F.silu(hidden)
        return self.down(hidden)

torch.manual_seed(0)
model = Multiply()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
for _ in range(1000):
    x = 4 * torch.rand(256, 2)
    loss = F.mse_loss(model(x), x[:, :1] * x[:, 1:])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

save_file(model.state_dict(), "multiply.safetensors")
print(model(torch.tensor([[2.0, 3.0]])).item())  # 6.045991897583008, close to 6
```

Then write the same model in C++ and load them:

```cpp
#include <iostream>

#include <transformers-lite/hf/hf_loader.hpp>

using namespace transformers_lite;

class Multiply : public Module<CPU, float> {
    using Tensor = transformers_lite::Tensor<CPU, float>;

 public:
    Tensor &forward(const Tensor &x) {
        Tensor &hidden = up(x);
        hidden = silu(hidden);
        return down(hidden);
    }

    StateDict<float> stateDict() const override {
        StateDict<float> weights;
        weights.addLayerWeights("up", up.stateDict());
        weights.addLayerWeights("down", down.stateDict());
        return weights;
    }

 private:
    Linear<CPU, float> up{2, 32, /*bias=*/true}; // PyTorch adds a bias by default
    Linear<CPU, float> down{32, 1, /*bias=*/true};
};

int main() {
    Multiply model;
    const auto unused = Checkpoint("multiply.safetensors").loadInto(model); // the names are the same, so no mapping
    if (!unused.empty()) {
        std::cerr << "The model does not use " << *unused.begin() << "\n"; // for example a forgotten bias
        return 1;
    }

    std::vector<float> values{2.0f, 3.0f};
    const Tensor<CPU, float> x(Shape(1, 2), values);
    std::cout << model.forward(x)[0] << "\n"; // 6.04599
}
```

After more training, save the weights again and restart the program. You only need to change the C++ code if the model itself changes. The training stays in PyTorch: this library has no gradients.

## Run Llama and Qwen3

Llama 2, Llama 3 and Qwen3 are included, as complete examples that you can take apart. Download a model from Hugging Face; this copy of Llama 3.2 1B needs no account (2.5 GB):

```bash
pip install huggingface_hub
hf download unsloth/Llama-3.2-1B-Instruct --include "*.json" --include "*.jinja" --include "*.safetensors" --local-dir ./Llama-3.2-1B-Instruct
```

`AutoModel` and `AutoTokenizer` load it, as in Python:

```cpp
#include <iostream>

#include <transformers-lite/generation/generate.hpp>
#include <transformers-lite/hf/hf_loader.hpp>

using namespace transformers_lite;

int main() {
    const auto tokenizer = AutoTokenizer::fromPretrained("./Llama-3.2-1B-Instruct");
    auto model = AutoModel::fromPretrained("./Llama-3.2-1B-Instruct");

    Sampler sampler({.temperature = 0.6f, .top_p = 0.9f});
    const auto tokens = generate(model, tokenizer->encode("The capital of France is"), sampler, {.max_new_tokens = 20});
    std::cout << tokenizer->decode(tokens) << "\n";
}
```

Or chat with it, using the program in [`example/`](example/README.md):

```bash
cmake -S . -B build-release -DBUILD_EXAMPLES=ON -DENABLE_ASAN=OFF
cmake --build build-release
./build-release/example/llm_chat ./Llama-3.2-1B-Instruct
```

- The weights keep the type they are stored in, `bfloat16`, `float16` or `float`. Other models, and quantized ones, give an error.
- `AutoModel` returns logits, like `AutoModelForCausalLM` in Python.
- To learn how text becomes tokens, read [`llama2_tokenizer.hpp`](include/transformers-lite/text_tokenizers/llama2_tokenizer.hpp). It explains each step with an example.

### From Llama to Qwen3

Qwen3 shows how small the step to another model can be. Its blocks are Llama's, except for two changes in attention: each head has its own size, `head_dim`, and queries and keys go through an `RMSNorm` before RoPE. Both are settings of `TransformerConfig`:

```cpp
TransformerConfig config{.embed_dim = 1024, .hidden_dim = 3072, .num_layers = 28, .num_heads = 16, .num_kv_heads = 8, .vocab_size = 151936, .seq_len = 4096};
config.rope.theta = 1000000;
config.norm_eps = 1e-6f;
config.head_dim = 128;  // Llama: embed_dim / num_heads, which would be 64 here
config.qk_norm = true;  // Llama: false
```

It is also a good example of why to check each step against the original. Hugging Face orders the rows of query and key weights differently, so `AutoModel` reorders them, and the weights of the two new norms need the same. Without that, the model still runs, but it writes nonsense.

To run it, download the weights of Qwen3 0.6B (1.5 GB, no account needed) and chat with the program built above:

```bash
hf download Qwen/Qwen3-0.6B --include "*.json" --include "*.safetensors" --local-dir ./Qwen3-0.6B
./build-release/example/llm_chat ./Qwen3-0.6B
```

In your own code, pass `"./Qwen3-0.6B"` to `AutoModel` and `AutoTokenizer`. The chat format turns off thinking.

### Something else may suit you better

To just chat with a model, use [Ollama](https://ollama.com). For GPUs, 4-bit weights or large language models, use [llama.cpp](https://github.com/ggml-org/llama.cpp). To run a model in C++ without reading or changing it, export it to [ONNX Runtime](https://onnxruntime.ai).

## Add it to your project

You need a C++20 compiler (GCC 11+ or Clang 14+). With CMake 3.16+, copy this repository into your project and link to the target:

```cmake
add_subdirectory(transformers-lite)
target_link_libraries(your_target PRIVATE transformers_lite)
```

Build your project with `-DCMAKE_BUILD_TYPE=Release`, because without optimizations it is many times slower. Without CMake, add `include/` to your include path and [choose the compiler flags](#building-and-speed) yourself.

## Coming from PyTorch

Arguments have PyTorch's names and order where there is a counterpart: `embed_dim`, `num_heads` and `input` in Python, and the same in camelCase in C++ (`embedDim`).

| PyTorch | C++ | Python |
|---|---|---|
| `a + b`, `a - b`, `a * b`, `a / b` | same, for equal shapes (no broadcasting) | same |
| `torch.matmul(input, other)` | `matmul(input, other)`, `other` must be 2-D | `tl.matmul(input, other)` |
| `F.linear(input, weight, bias)` | `linear(input, weight, bias)`, `bias` is optional | `tl.linear(input, weight, bias)` |
| `F.silu(input)` | `silu(input)` | `tl.silu(input)` |
| `F.rms_norm(input, (n,), weight, eps=1e-5)` | `rmsNorm(input, weight, 1e-5)` | `tl.rms_norm(input, weight, 1e-5)` |
| `F.layer_norm(input, (n,), weight, bias, eps=1e-5)` | `layerNorm(input, weight, bias, 1e-5)` | `tl.layer_norm(input, weight, bias, 1e-5)` |
| `F.scaled_dot_product_attention(q, k, v, is_causal=True)` | `scaledDotProductAttention(q, k, v, scratch, true)` | `tl.scaled_dot_product_attention(q, k, v, is_causal=True)` |
| `x.transpose(0, 1)`, `x.narrow(1, 0, 2)`, `x.view(2, 3)` | same, but `x.view(Shape(2, 3))` | same |
| `x[:, 2:5]`, `x[1:]`, `x[:, 2:5] = y` | `x[{Slice(), Slice(2, 5)}]`, `x[{Slice(1)}]`, `x[{Slice(), Slice(2, 5)}] = y` | `x.narrow(1, 2, 3)` |
| `x.unflatten(-1, (4, 8))`, `x.flatten(1)` | `x.unflatten(-1, {4, 8})`, `x.flatten(1)`, which never copies | same as in PyTorch, never copies |
| `nn.Linear(in, out)` | `Linear<CPU, float>(in, out, true)` | `tl.Linear(in, out, bias=True)` |
| `nn.Linear(in, out, bias=False)` | `Linear<CPU, float>(in, out)` | `tl.Linear(in, out)` |
| `nn.RMSNorm(n, eps=1e-5)` | `RMSNorm<CPU, float>(n, 1e-5)` | `tl.RMSNorm(n, 1e-5)` |
| `nn.LayerNorm(n, eps=1e-5)` | `LayerNorm<CPU, float>(n, 1e-5)` | `tl.LayerNorm(n, 1e-5)` |
| `nn.Embedding(num, dim)` | `Embedding<CPU, float>(num, dim)` | `tl.Embedding(num, dim)` |
| `layer(x)` or `layer.forward(x)` | same | same |
| `nn.MultiheadAttention(embed_dim, num_heads, bias=False, batch_first=True)` | `MultiheadAttention<CPU, float>(embedDim, numHeads)` | `tl.MultiheadAttention(embed_dim, num_heads)` |
| `layer.load_state_dict(weights)` | `layer.loadStateDict(weights)` | `layer.load_state_dict(weights)` |
| `torch.manual_seed(42)` | `manualSeed(42)` | `tl.manual_seed(42)` |

The main differences:

- `MultiheadAttention` can also normalize queries and keys (`qkNorm`) and have heads of any even size (`headDim`), as Qwen3 needs.
- `MultiheadAttention` is always causal, applies rotary position embeddings (RoPE), and takes a `KVCache` and a position. Its weights are named `wq`, `wk`, `wv` and `wo`.
- `TransformerBlock` is a Llama-style decoder block: RMSNorm, attention, RMSNorm, then a SwiGLU `FeedForward`, each half with a residual connection. There is no encoder or cross-attention.
- `Linear` has no bias unless you ask for it, while PyTorch adds one by default. Attention, `FeedForward` and the included models have none.
- There are no gradients, dropout or attention masks.

## Tensors

A `Tensor` owns its values. `CPU` is where they are stored, and `float` is their type. An op such as `x + x` is computed when you assign it to a `Tensor`:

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

`slice`, `transpose`, `narrow`, `unflatten` and `flatten` return views that share the tensor's memory:

```cpp
std::vector<float> values{1, 2, 3, 4, 5, 6};
Tensor<CPU, float> m(Shape(2, 3), values);

Tensor<CPU, float> t(m.transpose(0, 1));      // (3, 2), borrows m's memory
Tensor<CPU, float> c(m.narrow(1, 1, 2));      // columns 1 and 2
Tensor<CPU, float> u(m.unflatten(0, {1, 2})); // (1, 2, 3)
Tensor<CPU, float> f(m.flatten());            // (6,)
Tensor<CPU, float> sum;
sum = c.contiguous() + c.contiguous();        // ops need contiguous tensors
```

`[]` with one `Slice` per dimension also returns a view, and assigning to it copies values into the tensor:

```cpp
std::vector<float> values{1, 2, 3, 4, 5, 6};
Tensor<CPU, float> m(Shape(2, 3), values);
Tensor<CPU, float> ones = fullTensor<CPU, float>(Shape(2, 1), 1.0f);

Tensor<CPU, float> columns(m[{Slice(), Slice(1, 3)}]); // m[:, 1:3] in Python
m[{Slice(), Slice(0, 1)}] = ones;                      // m[:, 0:1] = ones
```

Ops throw `std::invalid_argument` when given a view that isn't contiguous. Tensors have at most 8 dimensions. There are two exceptions.

The second argument of `matmul` can be the transpose of a contiguous matrix. As in PyTorch, `matmul(input, other)` is `input @ other`, and `linear(input, weight)` is `input @ weight.T`, which is what a `Linear` layer computes.

`scaledDotProductAttention` accepts strided inputs: like PyTorch's, it takes `(heads, seq, head_dim)` tensors, optionally with a batch dimension in front, and only their rows (the last dimension) must be contiguous. A `(seq, heads * head_dim)` tensor can therefore be used without copying:

```cpp
constexpr size_t seq = 5, heads = 2, headDim = 4;
std::vector<float> values(seq * heads * headDim, 1.0f);
Tensor<CPU, float> data(Shape(seq, heads * headDim), values);

Tensor<CPU, float> x(data.unflatten(-1, {heads, headDim}).transpose(0, 1)); // (heads, seq, headDim)
Tensor<CPU, float> scratch(Shape(heads, seq));
Tensor<CPU, float> out;
out = scaledDotProductAttention(x, x, x, scratch, /*isCausal=*/true);
```

If the key and value have fewer heads than the query, consecutive query heads share one (grouped-query attention).

## Layers and models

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

### Storing weights as bfloat16 or float16

The second template argument of a layer is usually `float`. With `BFloat16Weights` or `Float16Weights`, the weights take half the memory. Calculations, inputs, outputs and the KV cache stay in `float`:

```cpp
Transformer<CPU, float> model(config);
Transformer<CPU, BFloat16Weights> small(config);
small.loadStateDict(model.stateDict()); // rounds the weights
```

`loadStateDict` accepts weights of any of these types and converts them. Use the type your model was saved in, because then nothing is lost. `float16` is more precise, but its largest value is 65504, and larger weights become infinity. The results are exactly those of a `float` model with the same rounded weights.

### Position embedding settings

`AutoModel` reads these from the model's `config.json`. If you create a `Transformer` yourself, set them as follows.

`TransformerConfig` has Llama 2's settings by default. For other models, set the RoPE base, `rope.theta`, and the epsilon of the RMSNorm layers, `norm_eps`. Llama 3.1 and later also scale the RoPE frequencies, `"rope_type": "llama3"` in Hugging Face's `config.json`. For Llama 3.2 1B:

```cpp
TransformerConfig config{.embed_dim = 2048, .hidden_dim = 8192, .num_layers = 16, .num_heads = 32, .num_kv_heads = 8, .vocab_size = 128256, .seq_len = 4096};
config.rope = {.theta = 500000, .scaling = RopeScaling{.factor = 32, .low_freq_factor = 1, .high_freq_factor = 4, .original_seq_len = 8192}};
config.norm_eps = 1e-5F;
```

With the wrong settings, a model still runs, but its output is wrong. In Python, pass `rope=tl.RopeConfig(theta=..., scaling=tl.RopeScaling(...))` and `norm_eps=...` to `tl.TransformerConfig`. `MultiheadAttention` and `TransformerBlock` take the same settings.

## Your own ops and layers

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

Unlike `LlamaMLP` [above](#1-write-a-layer), this layer is a template, so it also works with other types. It normalizes its input, passes it through two `Linear` layers and adds the input back. In PyTorch it would be:

```python
class Adapter(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.norm = nn.RMSNorm(embed_dim, eps=1e-5)
        self.down = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.up = nn.Linear(hidden_dim, embed_dim, bias=False)

    def forward(self, x):
        normed = self.norm(x)
        hidden = self.down(normed)
        hidden = F.leaky_relu(hidden, 0.1)
        out = self.up(hidden)
        return x + out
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
        const Tensor &normed = m_norm(x);
        Tensor &hidden = m_down(normed);
        hidden = leakyRelu(hidden, T(0.1));
        const Tensor &out = m_up(hidden);
        m_out = x + out;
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

## Building and speed

Ops use several threads if your compiler supports OpenMP, and one thread otherwise. CMake checks what your computer supports and picks the fastest kernels and settings, and prints them:

```
-- transformers-lite: kernels: AVX-512; threads: OpenMP; build type: Release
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

### CMake options

| Option | Default | Description |
|---|---|---|
| `BUILD_TESTS` | `OFF` | Build the C++ tests (fetches GoogleTest) |
| `BUILD_EXAMPLES` | `OFF` | Build the programs in [`example/`](example/README.md); use it with `ENABLE_ASAN=OFF` |
| `BUILD_PYTHON` | `OFF` | Build the Python bindings (fetches pybind11); requires `ENABLE_ASAN=OFF` |
| `ENABLE_ASAN` | `ON` | Build this project's targets with AddressSanitizer |
| `ENABLE_AVX2` | detected | Use the [AVX2 kernels](#avx2-avx-512-and-neon); the CPU must support AVX2 and FMA |
| `ENABLE_AVX512` | detected | Use the [AVX-512 kernels](#avx2-avx-512-and-neon) instead; the CPU must support AVX-512F |
| `ENABLE_CUDA` | `OFF` | CUDA backend, not implemented yet |

If you set `ENABLE_AVX2` or `ENABLE_AVX512`, to `ON` or `OFF`, CMake detects neither. The build type is `Release` unless you set `CMAKE_BUILD_TYPE`. CMake remembers options per build folder, so delete a build folder made by an older version, or configure it with `cmake --fresh` (CMake 3.24+), to use the detection.

### Benchmark against PyTorch

```bash
uv run python benchmarks/benchmark.py
uv run python benchmarks/benchmark.py --help   # model size, prompt length, threads, ...
```

This compares the latency of the C++ ops, `FeedForward` and a whole `Transformer` with PyTorch in eager mode. The C++ code is compiled and timed as a separate program, so the Python bindings aren't involved. It uses `g++` (set `CXX` for another compiler, which needs OpenMP), and AVX-512 or AVX2 if the CPU has it. Both models get the same weights and number of threads, and the script stops if their logits differ. `--no-avx512` limits both sides to AVX2, and `--no-simd-flags` compiles the C++ code without AVX2 or AVX-512. `--weights bfloat16` or `--weights float16` stores the C++ weights in that type; the whole PyTorch model is then converted to it, because PyTorch can't store only the weights that way.

The MFU columns (model FLOPs utilization) show the share of the CPU's peak FLOP/s, measured on the same threads, that goes into the matrix products the model needs. They are the same FLOP counts and peak for both libraries. A single token has a low MFU even with fast code if the weights don't fit in the cache, because the cores wait for memory.

The results depend on the CPU. PyTorch multiplies matrices with Intel MKL, which may not use AVX-512 on AMD CPUs even when the C++ code does.

## Contributing

Want more layers and models? Contribute to this library! A layer that you wrote for your own model may be just what someone else needs. Some ideas:

- **Layers and ops:** `LayerNorm`, GELU, attention masks, cross-attention
- **Models:** Gemma, Mistral, or the mixture-of-experts models of Qwen3
- **Weights:** `int8`
- **Examples and explanations:** anything that was hard to understand when you started

How to add one:

1. [Open an issue](https://github.com/AmeyaWagh/transformers-lite-cpp/issues) for larger changes, so that we can agree on the design first. For small ones, go straight to a pull request.
2. Write the layer or op as in [Your own ops and layers](#your-own-ops-and-layers): one step per line, with the PyTorch equivalent in a comment above it. The library stays header-only and without dependencies.
3. Add it to the [Python bindings](python/bindings.cpp), and a test that compares it with PyTorch to [`python/tests`](python/tests). For a model, also compare its logits with Hugging Face, and put the result in the pull request.
4. If you add or change an op, [run the benchmark](#benchmark-against-pytorch) and include the times.

Bug reports and questions are welcome too.

## Development

See the [changelog](Changelog.md) for what changed in each version.

### Tests

Tests use [GoogleTest](https://github.com/google/googletest) and are fetched automatically via CMake's `FetchContent` — no manual install needed.

```bash
cmake -S . -B build -DBUILD_TESTS=ON
cmake --build build
cd build && ctest --output-on-failure
```

`test_transformer` is skipped unless Python 3 with `numpy` is available.

These tests use small random models. To compare Qwen3 0.6B and Llama 3.2 1B with Hugging Face, including a reply of `llm_chat`, run the tests below. They need [uv](https://docs.astral.sh/uv/), and download about 4 GB to `~/.cache/transformers-cpp/tests` the first time:

```bash
uv run --group pretrained pytest -m pretrained
```

If you use the pre-commit hooks (`.githooks/install.sh`), these tests run before each commit that changes the library, `llm_chat` or the tests themselves. To commit without them, use `SKIP=pretrained-models git commit`. The CI doesn't run them.

### Python bindings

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

The module also exposes the ops, `RMSNorm`, `LayerNorm`, `Embedding`, `FeedForward`, `MultiheadAttention`, `TransformerBlock` and `KVCache`. See `python/tests` for comparisons against PyTorch.
