# Examples

## llama_chat

Chat with a Llama 2 or Llama 3 model on your own computer.

1. **Download a model** from Hugging Face. This copy of Llama 3.2 1B Instruct needs no account (2.5 GB):

   ```bash
   pip install huggingface_hub
   hf download unsloth/Llama-3.2-1B-Instruct --include "*.json" --include "*.jinja" --include "*.safetensors" --local-dir ./Llama-3.2-1B-Instruct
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

The speeds are from a Ryzen 9 7950X with AVX-512. The conversation needs memory as well: with the default `--context 4096`, 0.3 GB for the first model and 4.3 GB for the second.

Other text models with Llama's architecture, such as Llama 3 and 3.1, should work but have not been tested. Quantized models, Llama 4 and the vision models of Llama 3.2 are not supported, and give an error.
