# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build Commands

```bash
# Build library only
cmake -S . -B build
cmake --build build

# Build with tests (GoogleTest fetched automatically via FetchContent)
cmake -S . -B build -DBUILD_TESTS=ON
cmake --build build

# Run all tests
cd build && ctest --output-on-failure

# Run a single test binary
./build/tests/test_tensor

# Run a specific test case
./build/tests/test_tensor --gtest_filter=TensorTest.CreateAndAccess
```

## Benchmarks

When a change adds an op or changes an existing one, including its kernels, run the benchmark against PyTorch and put the results in the PR description:

```bash
.venv/bin/python benchmarks/benchmark.py                    # best kernels for this CPU
.venv/bin/python benchmarks/benchmark.py --no-avx512        # at most AVX2
.venv/bin/python benchmarks/benchmark.py --no-simd-flags    # the plain loops, -DENABLE_AVX2=OFF
```

- Add a new op to `benchmarks/benchmark.cpp` and `benchmarks/benchmark.py` first, next to its PyTorch equivalent.
- Run the builds that the change affects. If it affects how weights are loaded, also use `--weights bfloat16` and `--weights float16`.
- Include the CPU, the number of threads, and the times before and after the change. Report slowdowns too.
- Run nothing else at the same time. Single-token times vary by several percent between builds, so repeat a run before calling a small difference real.

## Design philosophy

This library is intentionally modelled after **Eigen**: it is **header-only**. There must never be `.cpp` files compiled into a separate object or archive. All implementation — including full function bodies and template instantiations — lives in the `.hpp` files under `include/transformers-lite/`. The CMake target is `INTERFACE`-only; users get the library by adding the include path, with no link step against a compiled artifact.

Consequences of this constraint:
- Do not introduce `.cpp` source files for library code.
- Do not split declarations into `.hpp` and definitions into `.cpp` (or `.ipp` without a good reason).
- Optional backends (CUDA, AVX2, AVX-512, NEON) are gated with `#ifdef` so a CPU-only user never pulls in backend-specific headers.
- Choose kernels at compile time only, from the compiler's flags (see `CPUKernels<T>`). `cmake/DetectHardware.cmake` picks these flags when CMake configures the build. Do not add run-time dispatch, such as CPU detection in the library, function pointers or virtual calls to select a kernel. Users compile the library for their own CPU, so switching at run time would only add binary size, compile time and compiler-specific code.

## Architecture

This is a **header-only C++20 library** (`namespace transformers_lite`) for transformer inference with zero external dependencies. All code lives in `include/transformers-lite/`: tensors and ops in `core/`, layers in `layers/`, tokenizers in `text_tokenizers/`, and the sampler in `generation/`. Only `hf/` knows about Hugging Face's model folders. No other folder may include it. Programs that use the library are in `example/`.

### Layer hierarchy (bottom-up)

| Header | Purpose |
|---|---|
| `memory.hpp` | `Memory<Device, T>` — owns a heap buffer, allocated by a backend such as `CPU` |
| `tensor.hpp` | `Shape` (row-major strides, slice/offset), `TensorView<T>` (non-owning), `Tensor<Device,T>` (owns `Memory`) |
| `ops.hpp` | Free functions operating on `TensorView<T>`: `+`, `-`, `*`, `/`, `matmul`, `linear`, `rmsNorm`, `silu`, `rope`, `scaledDotProductAttention` |
| `linear.hpp`, `rms_norm.hpp`, `embedding.hpp` | Basic layers: `Linear`, `RMSNorm`, `Embedding` |
| `attention.hpp`, `feedforward.hpp`, `transformer_block.hpp` | `MultiheadAttention`, `FeedForward`, and `TransformerBlock`, which combines them |
| `transformer.hpp`, `transformer_config.hpp` | The whole model, `Transformer`, and its `TransformerConfig`. `transformer.hpp` includes all layers |
| `kv_cache.hpp` | `KVCache` — one sequence's keys and values for one attention layer |
| `init.hpp` | Random and constant weight initialization; `manualSeed` |
| `types.hpp` | `float32_t`, `float64_t` aliases |
| `text_tokenizers/` | `BaseTokenizer` and its implementations for Llama 2, Llama 3 and Qwen3. They get a `Vocabulary` and options, and know nothing about files. Uses no tensors |
| `hf/json.hpp` | `Json`, a small reader for the files of Hugging Face models, not a general JSON library |
| `generation/generate.hpp` | `Sampler` and `generate()` |
| `hf/hf_loader.hpp` | `AutoModel::fromPretrained(dir)` and `AutoTokenizer::fromPretrained(dir)`. `Checkpoint` copies weights from `safetensors` files into any `Module` |

### Key design patterns

- **`linear` vs `matmul`**: As in PyTorch, `matmul(input, other)` is `input @ other` and `linear(input, weight)` is `input @ weight^T`, for weights stored as `(out_features, in_features)`. `linear` calls the kernel `Ops::matmulByColumn` directly, because going through the `matmul` op was measurably slower for single tokens.
- **`Tensor<Device, T>` vs `TensorView<T>`**: `Tensor` owns memory (via `Memory<Device,T>`); `TensorView` is a non-owning pointer+shape pair. Ops take `TensorView&` so they work on slices of larger tensors without copies.
- **Backend template parameter**: `Device` is an ordinary struct such as `CPU`, with an `Allocator<T>` and `fill`, `copy` and `get` functions. Only `CPU` is implemented; All ops are currently CPU-only.
- **Ops and kernels**: Expressions (`ops/exprs.hpp`) call `Ops<Device, T>`, which each backend specializes. `Ops<CPU, T>` (`ops/cpu_ops.hpp`) inherits its kernels from `CPUKernels<T>`, chosen there at compile time: `AVX512Kernels` or `AVX2Kernels` for `float` if the build allows it, `NEONKernels` on 64-bit Arm, otherwise `PlainKernels<T>`. The SIMD structs derive from `PlainKernels<float>` and replace only what they speed up. Ops that combine kernels, such as attention and `rmsNorm`, are written once in `Ops<CPU, T>` and call them as `Kernels::dot(...)`. `matmulByColumn` must add up each output in the same order for one row and for many.
- **`Shape` and strides**: Dimensions and strides are stored inline (at most `Shape::kMaxDims` = 8), so copying a `Shape` never allocates. `shape(i, j)` returns the memory offset of an element; `shape.slice(i)` and `shape.offset(i)` give the shape and element offset of a sub-tensor. `==` compares dimensions only.
- **Strided views**: `transpose`, `narrow`, `slice`, `unflatten`, `flatten` and `[]` with `Slice` return views that may not be contiguous. Kernels read raw pointers and ignore strides, so every op must call `requireContiguous` on its inputs. The exceptions are `scaledDotProductAttention`, which follows strides and only needs contiguous rows (last dimension), and the second argument of `matmul`, which may also be the transpose of a contiguous matrix. `operator()` and `operator[]` follow strides. Copying a `Tensor`, or calling `contiguous()`, gives a packed copy.
- **KV cache**: Layers hold no sequence state. The caller owns a `KVCache` (`keys` and `values`, each `(batch, seq_len, kv_dim)`) and passes it to `MultiheadAttention::forward(query, key, value, cache, pos)` and `TransformerBlock::forward`, so one set of weights can serve several sequences. `Transformer::makeCache(batchSize = 1)` returns one per layer; `Transformer::forward(tokens, pos)` uses a cache owned by the model. Layers still reuse working buffers, so an instance is not thread-safe. Cached keys already have RoPE applied. New keys and values are computed in the buffers of `wk` and `wv` and then copied into the cache.
- **Leading dimensions**: Ops and layers work on the last dimension and treat the ones before it as rows, so `(embed_dim,)`, `(seq, embed_dim)` and `(batch, seq, embed_dim)` all work. `pos` is the position of the first entry along `seq`. Output buffers are resized when the input shape changes, which only allocates if they grow.
- **Readable templates**: Layers should read like PyTorch code. At the top of a class, name the types it uses once (`using Tensor = transformers_lite::Tensor<Device, T>;`) and use the short names below. Keep `forward` to the main steps and move checks, buffer handling and cache updates into named private functions. In `forward`, give each op or layer call its own line instead of nesting calls, with the PyTorch equivalent in a comment above it: `// PyTorch: hidden = F.silu(hidden)`. This is for `layers/` and model examples, not for infrastructure such as `core/` and `hf/`. See `attention.hpp`.
- **Creating layers**: Constructors take sizes and own randomly initialized weights. `Module::loadStateDict(stateDict, weightMapping = {}, strict = true)` copies weights in, like PyTorch's `load_state_dict`. It is written once, on top of each layer's `stateDict()`, which returns views of its weights and adds sub-layers with `addLayerWeights(prefix, ...)`. A new layer derives from `Module<Device, T>`, overrides `stateDict()`, and has a one-line `operator()` that calls `forward`, so that `layer(x)` works. Layers call their sub-layers that way. The mapping goes from the layer's name to the name in the state dict.
- **`TransformerBlock` forward**: RMSNorm → MultiheadAttention (includes the output projection) → residual add → RMSNorm → FFN (SwiGLU: `silu(w1(x)) * w3(x)`) → residual add.
- **`Transformer::forward`**: Takes one token, `(seq,)` or `(batch, seq)`; runs `Embedding`, all `TransformerBlock`s, the final `RMSNorm` and the output `Linear`, and returns its output buffer.
- **Hugging Face's RoPE order**: Hugging Face orders the rows of query and key weights differently from our `rope()`. Loaders must reorder them, see `detail::reorderForRope`.
- **Unsupported models**: Loaders throw if a model needs something we don't have, such as bias in attention. Never ignore a setting or a weight, because the model would still run but give worse text.
- OpenMP `#pragma omp parallel for` is used in the `matmul` kernels, `rope` and the multi-head attention loop; silently ignored without OpenMP support.
