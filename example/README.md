# Examples

## llama_chat

Chat with a Llama 2, Llama 3 or Qwen3 model on your own computer.

1. **Download a model** from Hugging Face. This copy of Llama 3.2 1B Instruct needs no account (2.5 GB):

   ```bash
   pip install huggingface_hub
   hf download unsloth/Llama-3.2-1B-Instruct --include "*.json" --include "*.jinja" --include "*.safetensors" --local-dir ./Llama-3.2-1B-Instruct
   ```

   Or Qwen3 0.6B, which is smaller (1.5 GB) and also needs no account. Use `./Qwen3-0.6B` as the directory in step 3:

   ```bash
   hf download Qwen/Qwen3-0.6B --include "*.json" --include "*.safetensors" --local-dir ./Qwen3-0.6B
   ```

   Meta's own models, such as [Llama-2-7b-chat-hf](https://huggingface.co/meta-llama/Llama-2-7b-chat-hf), need access approval and `hf auth login`.

2. **Build**, from the root of this repository:

   ```bash
   cmake -S . -B build-release -DBUILD_EXAMPLES=ON -DENABLE_ASAN=OFF
   cmake --build build-release
   ```

3. **Chat:**

   ```bash
   ./build-release/example/llama_chat ./Llama-3.2-1B-Instruct
   ```

   Press Ctrl+D to quit. Two other things to try, and `llama_chat` without arguments lists all options:

   ```bash
   ./build-release/example/llama_chat ./Llama-3.2-1B-Instruct --system "You are a pirate."
   ./build-release/example/llama_chat ./Llama-3.2-1B-Instruct --prompt "What is a tensor?" --temperature 0
   ```

### What works

| Model | Tested | Memory for weights | Speed |
|---|---|---|---|
| Llama 3.2 1B Instruct, `bfloat16` | Same tokens as Hugging Face | about 2.5 GB | 22 tokens/s |
| Llama 2 7B Chat, `float16` | Same tokens as Hugging Face | about 13 GB | 4 tokens/s |
| Qwen3 0.6B, `bfloat16` | Same tokens as Hugging Face | about 1.5 GB | 39 tokens/s |

The speeds are from a Ryzen 9 7950X with AVX-512. The conversation needs memory as well: with the default `--context 4096`, 0.3 GB for the first model, 4.3 GB for the second and 0.9 GB for the third.

Other text models with the same architectures, such as Llama 3 and 3.1 or Qwen3 1.7B to 32B, should work but have not been tested. Qwen3's mixture-of-experts models are not supported.

For Qwen3, thinking is turned off. In a longer conversation, its replies can differ from those with Hugging Face's chat template, which removes the empty thoughts of earlier replies.

Quantized models, Llama 4 and the vision models of Llama 3.2 are not supported, and give an error.
