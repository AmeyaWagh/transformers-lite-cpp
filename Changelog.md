# Changelog

The version number is set in `CMakeLists.txt`, and the Python package uses the same one. Until 1.0.0, a new minor version (0.x.0) can contain breaking changes.

## Unreleased

### Added

- Bias for `Linear` and `linear()`, as in PyTorch, but off by default: `Linear<CPU, float>(in, out, /*bias=*/true)`. Also in Python.
- `[]` with `Slice`, to read or change part of a tensor: `x[{Slice(), Slice(2, 5)}] = y` is `x[:, 2:5] = y` in Python.
- `unflatten` and `flatten` for tensors, as in PyTorch, except that they never copy. Also in Python.
- Qwen3 models: `AutoModel`, and `Qwen3Tokenizer`, which `AutoTokenizer` returns. For other models too, `MultiheadAttention`, `TransformerBlock` and `TransformerConfig` have two new settings: the size of each head (`headDim`, `head_dim`), and an `RMSNorm` for queries and keys (`qkNorm`, `qk_norm`). The defaults are Llama's, as before. Also in Python.
- Run Llama 2 and Llama 3 models from Hugging Face:
  - `hf/hf_loader.hpp` has `AutoModel::fromPretrained(dir)` and `AutoTokenizer::fromPretrained(dir)`, which load `safetensors` weights and `tokenizer.json`. Weights stored as `bfloat16` or `float16` stay that way.
  - `Sampler`, with temperature, top-k, top-p and repetition penalty, and `generate()`.
  - `Checkpoint`, to load `safetensors` files into your own layers.
- `example/llm_chat.cpp`, a program to chat with these models. Build it with `-DBUILD_EXAMPLES=ON`.
- RoPE settings, for Llama 3 models: `RopeConfig` with the base `theta` and Llama 3.1's frequency scaling, `RopeScaling`. Set them in `TransformerConfig::rope`, or pass them to `MultiheadAttention`, `TransformerBlock` or `ropeFrequencies()`. The defaults are Llama 2's, as before.
- The epsilon of `RMSNorm` and `rmsNorm`, and `TransformerConfig::norm_eps`. The default is 1e-5, as before.
- `SkipRandomInit`, to create a model without drawing random weights that are overwritten right after. This saves 10 to 25 seconds for a model with 7 billion weights.
- AVX2 kernels for `linear`, attention, `silu` and `softmax`. Without CMake, turn them on with `-mavx2 -mfma -mf16c`.
- Weights can be stored as `bfloat16` or `float16`, which takes half the memory: `Transformer<CPU, BFloat16Weights>` or `Transformer<CPU, Float16Weights>`. Calculations stay in `float`, with AVX2 and AVX-512 kernels for both types. `loadStateDict` converts weights of other types. In Python, use the layers in `bfloat16_weights` and `float16_weights`.
- `benchmark.py --weights bfloat16` and `--weights float16`.

### Changed

- CMake detects whether your computer supports AVX-512 or AVX2 and uses the best kernels, unless you set `ENABLE_AVX2` or `ENABLE_AVX512`. Programs built this way may not run on older CPUs: use `-DENABLE_AVX2=OFF` for one that runs on any.
- The build type is `Release` if you don't set one, and CMake finds Homebrew's OpenMP on macOS.
- `Ops<CPU, T>::rope` takes the frequencies, and `Ops<CPU, T>::rmsNorm` the epsilon. The `rope()` and `rmsNorm()` functions accept the same calls as before.
- With AVX-512, `linear` on 6 or more rows is up to 2.7x faster, which makes a 128-token prompt about twice as fast. Results are identical.
- Without AVX-512, `linear` is about 6x faster with GCC, because the compiler can now use SIMD in dot products. Results change in the last digits.
- With AVX2 or AVX-512, `scaledDotProductAttention` is 1.6 to 2.8x faster on prompts. Results change in the last digits.
- `CPU` tensors are aligned to 64 bytes, and the AVX2 and AVX-512 `linear` kernels are faster. With AVX-512, a 128-token prompt with 1 thread takes about 20% less time.
- `silu` uses several threads for more than 8192 elements.
- The CPU kernels are now structs, `PlainKernels<T>`, `AVX2Kernels` and `AVX512Kernels`, and `Ops<CPU, T>` inherits the best one for the build. Include `core/ops.hpp` as before. The headers inside `core/ops/` were renamed, and `ops_dispatch.hpp` is gone.

### Removed

- `Linear::outFeatures()` and `Embedding::embeddingDim()`. The weights in `stateDict()` have these sizes in their shape.
- The `Transformer` constructor that takes a state dict. Call `loadStateDict()` after creating the model, as for every other layer.

### Fixed

- Projects that link to the `transformers_lite` CMake target are compiled as C++20 without setting it themselves.

## 0.2.0 (unreleased)

Refactors the layers to look and behave more like PyTorch's ([#5](https://github.com/AmeyaWagh/transformers-lite-cpp/pull/5)).

### Breaking changes

- **`matmul(x, weight)` is now `linear(x, weight)`.** `matmul(input, other)` is a true matrix multiply, like `torch.matmul`. An old call with a square weight still runs but gives different numbers.
- **Arguments have PyTorch's names:** `dim` is now `embed_dim`, `n_heads` is `num_heads`, `n_kv_heads` is `num_kv_heads`, `n_layers` is `num_layers` and `head_size` is `head_dim`, including in `TransformerConfig`. In C++, `dim()`, `inDim()` and `outDim()` are now `embedDim()`, `inFeatures()` and `outFeatures()`.
- `Attention` is now `MultiheadAttention`. Its `forward(query, key, value, cache, pos)` includes the output projection.
- `MultiheadAttention` and `TransformerBlock` take a `KVCache` from the caller instead of storing the sequence themselves.
- Layer constructors take sizes instead of weights. Load weights with `loadStateDict`, which copies them. `initializeLayer` is gone.
- `scaledDotProductAttention` takes `(heads, seq, head_dim)` tensors, as in PyTorch. The signatures with `pos` and explicit sizes are gone, and so are `scaledDotProductAttentionAVX512` and `matmulAVX512`.
- `TransformerWeights` and the `Transformer` constructor that took it are gone. Pass a `StateDict` instead.
- `+`, `-`, `*` and `/` need equal shapes, not only the same number of elements.
- Tensors have at most 8 dimensions, and `Shape::getNamesVec()` is gone.
- Backends such as `CPU` are plain structs: `CPU<T>::copy(...)` is now `CPU::copy(...)`.
- `layers/layer.hpp` is now `layers/module.hpp`. The `AnyLayer` and `LayerWith` concepts and the layers' `compute`, `ptr` and `value_type` aliases are gone.

### Added

- Layers and most ops accept sequences and batches: `(embed_dim,)`, `(seq, embed_dim)` or `(batch, seq, embed_dim)`. A whole prompt gives the same logits as one token at a time, but faster.
- `KVCache` and `Transformer::makeCache()`, so one model can serve several sequences.
- `loadStateDict` with name mapping and a non-strict mode, like PyTorch's `load_state_dict`.
- Random weight initialization with PyTorch's distributions, and `manualSeed`.
- `RMSNorm` and `Embedding` layers.
- `layer(x)` as a short form of `layer.forward(x)`.
- `transpose`, `narrow` and `contiguous` on tensors.
- README sections on coming from PyTorch, AVX-512, and adding your own op and layer.

### Changed

- With AVX-512, `silu` is vectorized and `softmax` fully so. `rope` is faster in all builds.
- `TransformerBlock` and `TransformerConfig` have their own headers. `transformer.hpp` still includes all layers.

### Fixed

- `+`, `-`, `*` and `/` on tensors of different sizes read past the end of the smaller one in C++. They now throw `std::invalid_argument`.
- In C++, a token outside the vocabulary now throws `std::out_of_range`. Only negative tokens were checked before, by an `assert`.

## 0.1.0

The first version, without a tagged release. Covers everything up to [#4](https://github.com/AmeyaWagh/transformers-lite-cpp/pull/4), merged on 2026-12-27.

- Header-only C++20 library without dependencies: `Tensor` and `TensorView`, ops as expression templates, and optional AVX-512 kernels.
- `Linear`, `FeedForward`, `Attention`, `TransformerBlock` and `Transformer` layers, with RoPE, a key/value cache and grouped-query attention.
- State dicts for loading weights.
- Optional Python bindings, tested against PyTorch.
- CI with GCC and Clang.
