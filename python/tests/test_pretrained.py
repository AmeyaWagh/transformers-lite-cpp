"""Compare real pre-trained models with Hugging Face's transformers: tokens, logits, and a reply of example/llm_chat.

These tests download about 4 GB the first time, so a plain `pytest` skips them, and so does the CI. Run them with

    uv run --group pretrained pytest -m pretrained
"""

import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

pytestmark = [
    pytest.mark.pretrained,
    pytest.mark.skipif("CI" in os.environ, reason="needs large downloads"),
]

ROOT = Path(__file__).parents[2]
CACHE = Path.home() / ".cache/transformers-cpp/tests"

# Neither needs an account. A fixed version, so that the tests only change when our code does.
MODELS = {
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "unsloth/Llama-3.2-1B-Instruct": "5a8abab4a5d6f164389b1079fb721cfab8d7126c",
}

TEXT = "The capital of France is Paris.\n\n  It's 2,161 km² — naïve café, 日本語 😀!\tdef f(x): return x**2"
SYSTEM, MESSAGE = "Answer in one sentence.", "Why is the sky blue?"


@pytest.fixture(scope="module")
def programs(tmp_path_factory):
    """Compile the C++ programs, both at the same time."""
    folder = tmp_path_factory.mktemp("bin")
    openmp = ["-fopenmp"] if os.uname().sysname == "Linux" else []  # Apple's Clang has none
    command = [os.environ.get("CXX", "c++"), "-std=c++20", "-O3", "-march=native", *openmp, f"-I{ROOT / 'include'}"]
    sources = [ROOT / "python/tests/pretrained.cpp", ROOT / "example/llm_chat.cpp"]
    compilers = [subprocess.Popen([*command, source, "-o", folder / source.stem]) for source in sources]
    assert [compiler.wait() for compiler in compilers] == [0, 0]
    return folder


@pytest.fixture(scope="module", params=MODELS)
def pretrained(request):
    """Download a model, unless it is there already. Returns its folder, and the tokenizer and model of transformers."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = CACHE / request.param.split("/")[1]
    files = ["*.json", "*.jinja", "*.safetensors"]
    snapshot_download(request.param, revision=MODELS[request.param], allow_patterns=files, local_dir=folder)
    return folder, AutoTokenizer.from_pretrained(folder), AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32)


def chat_prompt(tokenizer):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": MESSAGE}]
    return tokenizer.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=False, return_tensors="pt", return_dict=True)


def test_tokens_and_logits(programs, pretrained):
    folder, tokenizer, model = pretrained
    command = [programs / "pretrained", folder, SYSTEM, MESSAGE]
    output = subprocess.run(command, input=TEXT.encode(), stdout=subprocess.PIPE, check=True).stdout
    header, data = output.split(b"\n", 1)
    num_tokens, num_chat_tokens, text_size = map(int, header.split())
    tokens, chat = np.split(np.frombuffer(data, np.int32, num_tokens + num_chat_tokens), [num_tokens])
    data = data[tokens.nbytes + chat.nbytes :]
    decoded = data[:text_size].decode()
    logits = np.frombuffer(data[text_size:], np.float32).reshape(num_tokens, -1)

    expected = tokenizer(TEXT, return_tensors="pt").input_ids
    assert tokens.tolist() == expected[0].tolist()
    assert chat.tolist() == chat_prompt(tokenizer).input_ids[0].tolist()
    assert decoded == tokenizer.decode(expected[0], skip_special_tokens=True)
    with torch.no_grad():
        np.testing.assert_allclose(logits, model(expected).logits[0].numpy(), atol=1e-3)


def test_llm_chat(programs, pretrained):
    """llm_chat gives the same reply, also stopping at the same token, if both always take the most likely token."""
    folder, tokenizer, model = pretrained
    command = [programs / "llm_chat", folder, "--system", SYSTEM, "--prompt", MESSAGE, "--temperature", "0", "--context", "512"]
    reply = subprocess.run(command, stdout=subprocess.PIPE, check=True).stdout.decode()

    prompt = chat_prompt(tokenizer)
    output = model.generate(**prompt, max_new_tokens=200, do_sample=False)[0, prompt.input_ids.shape[1] :]
    assert reply == tokenizer.decode(output, skip_special_tokens=True) + "\n"
