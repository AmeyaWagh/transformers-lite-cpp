"""Compare the latency of transformers-lite (C++) and PyTorch on the CPU.

    uv run python benchmarks/benchmark.py
    uv run python benchmarks/benchmark.py --threads 1 8 --embed-dim 512 --hidden-dim 1376 --num-heads 8

The C++ side is benchmark.cpp, which this script compiles and runs. It times itself, so neither the Python bindings nor
process startup are included. PyTorch runs in eager mode and is timed from Python, as it is normally used.

MFU (model FLOPs utilization) is the share of the CPU's peak that goes into the FLOPs the model needs:

    MFU = FLOPs needed / (time * peak FLOP/s of these threads)

Both sides use the same FLOP counts (see count_flops) and the same peak, which benchmark.cpp measures with multiply-adds
that never touch memory. A low MFU can mean slow code, but also that the cores wait for memory: with one token, every
weight is loaded for just one multiply-add.

With --weights bfloat16 or float16, the C++ model stores its weights in that type and calculates in float32. PyTorch has no such
mode, so its whole model has that type, as after model.to(torch.bfloat16), which is less accurate. On CPUs with AVX512-BF16,
PyTorch multiplies bfloat16 numbers with instructions that do twice as many FLOPs as the float32 ones that the peak is
measured with, so its MFU can be above 100%.

Both sides get the same number of threads, but each chooses its own instructions. PyTorch's matrix multiplies use Intel MKL,
which may not use AVX-512 on AMD CPUs: on a Ryzen 9 7950X, MKL 2026.2 used AVX2, and only 128-bit instructions for a single row.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from statistics import median

if "--no-avx512" in sys.argv:  # PyTorch and its math libraries read these when they are loaded
    os.environ.update(ATEN_CPU_CAPABILITY="avx2", MKL_ENABLE_INSTRUCTIONS="AVX2", ONEDNN_MAX_CPU_ISA="AVX2")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent


# ── PyTorch model ─────────────────────────────────────────────────────────────
# The same model as in C++, with a KV cache. Its weights have the same names.


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.num_heads, self.num_kv_heads, self.head_dim = c.num_heads, c.num_kv_heads, c.embed_dim // c.num_heads
        kv_dim = c.num_kv_heads * self.head_dim
        self.wq = nn.Linear(c.embed_dim, c.embed_dim, bias=False)
        self.wk = nn.Linear(c.embed_dim, kv_dim, bias=False)
        self.wv = nn.Linear(c.embed_dim, kv_dim, bias=False)
        self.wo = nn.Linear(c.embed_dim, c.embed_dim, bias=False)
        self.register_buffer("keys", torch.zeros(c.num_kv_heads, c.seq_len, self.head_dim), persistent=False)
        self.register_buffer("values", torch.zeros(c.num_kv_heads, c.seq_len, self.head_dim), persistent=False)

    def forward(self, x, pos, rotation):
        seq, end = x.shape[0], pos + x.shape[0]
        q = rotate(self.wq(x).view(seq, self.num_heads, self.head_dim), rotation).transpose(0, 1)
        k = rotate(self.wk(x).view(seq, self.num_kv_heads, self.head_dim), rotation).transpose(0, 1)
        self.keys[:, pos:end] = k
        self.values[:, pos:end] = self.wv(x).view(seq, self.num_kv_heads, self.head_dim).transpose(0, 1)
        # A single token may look at everything before it, so it needs no causal mask.
        out = F.scaled_dot_product_attention(
            q, self.keys[:, :end], self.values[:, :end], is_causal=seq > 1, enable_gqa=self.num_heads != self.num_kv_heads
        )
        return self.wo(out.transpose(0, 1).reshape(seq, -1))


class FeedForward(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.w3 = nn.Linear(embed_dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attention, self.feedforward = Attention(c), FeedForward(c.embed_dim, c.hidden_dim)
        self.attention_norm, self.ffn_norm = nn.RMSNorm(c.embed_dim, eps=1e-5), nn.RMSNorm(c.embed_dim, eps=1e-5)

    def forward(self, x, pos, rotation):
        x = x + self.attention(self.attention_norm(x), pos, rotation)
        return x + self.feedforward(self.ffn_norm(x))


class Transformer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.token_embedding_table = nn.Embedding(c.vocab_size, c.embed_dim)
        self.layers = nn.ModuleList(TransformerBlock(c) for _ in range(c.num_layers))
        self.rms_final = nn.RMSNorm(c.embed_dim, eps=1e-5)
        self.output = nn.Linear(c.embed_dim, c.vocab_size, bias=False)
        head_dim = c.embed_dim // c.num_heads
        angles = torch.outer(torch.arange(c.seq_len), 10000.0 ** (-torch.arange(0, head_dim, 2) / head_dim))
        self.rotations = torch.polar(torch.ones_like(angles), angles).unsqueeze(1)  # (seq_len, 1, head_dim / 2)

    def forward(self, tokens, pos):
        x = self.token_embedding_table(tokens)
        rotation = self.rotations[pos : pos + len(tokens)]
        for layer in self.layers:
            x = layer(x, pos, rotation)
        return self.output(self.rms_final(x))


def rotate(x, rotation):
    """Apply RoPE to x (seq, heads, head_dim)."""
    pairs = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))  # there are no complex numbers of 16-bit types
    return torch.view_as_real(pairs * rotation).flatten(-2).to(x.dtype)


# ── Timing ────────────────────────────────────────────────────────────────────


def time_calls(call, count):
    start = time.perf_counter()
    for _ in range(count):
        call()
    return time.perf_counter() - start


def measure(call, seconds):
    """Median time of one call. Same method as measure() in benchmark.cpp."""
    time_calls(call, 3)
    count = 1
    while time_calls(call, count) < 1e-4:
        count *= 2
    samples, start = [], time.perf_counter()
    while len(samples) < 5 or time.perf_counter() - start < seconds:
        samples.append(time_calls(call, count) / count)
    return median(samples)


def simd_flags(no_avx512):
    """Return the compiler flags for the best kernels that this CPU can run."""
    cpuinfo = Path("/proc/cpuinfo")
    features = cpuinfo.read_text().split() if cpuinfo.exists() else []
    if "avx512f" in features and not no_avx512:
        return ["-mavx512f"]
    return ["-mavx2", "-mfma", "-mf16c"] if {"avx2", "fma", "f16c"} <= set(features) else []


def openmp_flags():
    """Return the flags for OpenMP. Apple's Clang, which is also g++ on macOS, has none of its own: use Homebrew's libomp."""
    if sys.platform != "darwin":
        return ["-fopenmp"]
    try:
        prefix = subprocess.run(["brew", "--prefix", "libomp"], check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        raise SystemExit("OpenMP is needed: brew install libomp") from None
    return ["-Xpreprocessor", "-fopenmp", f"-I{prefix}/include", f"-L{prefix}/lib", "-lomp"]


def compile_cpp(folder, flags, weights):
    if weights != "float32":
        flags = [*flags, "-DBENCHMARK_DTYPE=" + {"bfloat16": "BFloat16Weights", "float16": "Float16Weights"}[weights]]
    command = [os.environ.get("CXX", "g++"), "-std=c++20", "-O3", "-DNDEBUG", *openmp_flags(), *flags]
    binary = Path(folder) / "benchmark"
    subprocess.run([*command, f"-I{ROOT / 'include'}", ROOT / "benchmarks/benchmark.cpp", "-o", binary], check=True)
    return binary, " ".join(command)


def run_cpp(binary, c, threads):
    """Return the time of each benchmark, the peak FLOP/s, the model's weight names in file order, and the file with weights and logits."""
    dump = binary.with_name("dump.bin")
    sizes = [c.embed_dim, c.hidden_dim, c.num_layers, c.num_heads, c.num_kv_heads, c.vocab_size, c.seq_len, c.prompt]
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    output = subprocess.run([binary, *map(str, sizes), str(c.seconds), dump], env=env, check=True, capture_output=True, text=True).stdout
    lines = [line.split("\t") for line in output.splitlines()]
    times = {name: float(value) for name, value in lines if name != "weight"}
    return times, times.pop("peak"), [value for name, value in lines if name == "weight"], np.fromfile(dump, dtype=np.float32)


def load_weights(model, names, dump):
    """Copy the C++ model's weights into the PyTorch model. Returns the rest of the dump, which holds the logits."""
    shapes, weights = {name: value.shape for name, value in model.state_dict().items()}, {}
    for name in names:
        size = shapes[name].numel()
        weights[name], dump = torch.from_numpy(dump[:size].copy()).view(shapes[name]), dump[size:]
    model.load_state_dict(weights)
    return torch.from_numpy(dump)


def run_pytorch(c, names, dump, threads):
    torch.set_num_threads(threads)
    head_dim = c.embed_dim // c.num_heads
    row, rows, hidden = torch.randn(c.embed_dim), torch.randn(c.prompt, c.embed_dim), torch.randn(c.prompt, c.hidden_dim)
    weight, other, norm = torch.randn(c.hidden_dim, c.embed_dim), torch.randn(c.embed_dim, c.hidden_dim), torch.randn(c.embed_dim)
    bias = torch.randn(c.hidden_dim)
    query = torch.randn(1, c.num_heads, c.prompt, head_dim)
    key, value = torch.randn(2, 1, c.num_kv_heads, c.prompt, head_dim)
    gqa = c.num_heads != c.num_kv_heads
    feedforward, model = FeedForward(c.embed_dim, c.hidden_dim), Transformer(c)

    expected = load_weights(model, names, dump)
    ids = torch.arange(c.prompt + 1) * 7 % c.vocab_size
    prompt, token = ids[:-1], ids[-1:]
    logits = torch.cat([model(prompt, 0), model(token, c.prompt)]).flatten()
    error = (logits - expected).abs().max().item()
    if not error < 1e-3:
        raise SystemExit(f"The C++ and PyTorch models disagree: logits differ by up to {error}")

    dtype = getattr(torch, c.weights)
    norm_bias = torch.zeros(c.embed_dim, dtype=dtype)
    row, rows, hidden, weight, bias, other, norm = (x.to(dtype) for x in (row, rows, hidden, weight, bias, other, norm))
    query, key, value = (x.to(dtype) for x in (query, key, value))
    feedforward, model = feedforward.to(dtype), model.to(dtype)

    calls = {
        "add": lambda: rows + rows,
        "silu": lambda: F.silu(hidden),
        "rms_norm": lambda: F.rms_norm(rows, (c.embed_dim,), norm, 1e-5),
        "layer_norm": lambda: F.layer_norm(rows, (c.embed_dim,), norm, norm_bias, 1e-5),
        "linear, 1 row": lambda: F.linear(row, weight),
        "linear, 1 row, bias": lambda: F.linear(row, weight, bias),
        "linear": lambda: F.linear(rows, weight),
        "matmul": lambda: torch.matmul(rows, other),
        "scaled_dot_product_attention": lambda: F.scaled_dot_product_attention(query, key, value, is_causal=True, enable_gqa=gqa),
        "FeedForward": lambda: feedforward(rows),
        "Transformer, prompt": lambda: model(prompt, 0),
        "Transformer, next token": lambda: model(token, c.prompt),
    }
    return {name: measure(call, c.seconds) for name, call in calls.items()}, error


def count_flops(c):
    """FLOPs that each benchmark needs, for those that mostly multiply matrices. A multiply-add is 2 FLOPs.

    As usual for MFU, only matrix products count, not norms, activations, softmax or RoPE. Causal attention only counts the
    keys that each query may see, even if a library computes more.
    """
    head_dim = c.embed_dim // c.num_heads

    def linear(rows, inputs, outputs):
        return 2 * rows * inputs * outputs

    def attention(pairs):  # pairs of a query and a visible key: one dot product, and one row added to the output
        return 2 * linear(pairs, head_dim, 1) * c.num_heads

    def feedforward(rows):
        return 3 * linear(rows, c.embed_dim, c.hidden_dim)

    def transformer(rows, pairs):
        projections = 2 * linear(rows, c.embed_dim, c.embed_dim) + 2 * linear(rows, c.embed_dim, c.num_kv_heads * head_dim)
        layer = projections + attention(pairs) + feedforward(rows)
        return c.num_layers * layer + linear(rows, c.embed_dim, c.vocab_size)

    causal_pairs = c.prompt * (c.prompt + 1) // 2
    return {
        "linear, 1 row": linear(1, c.embed_dim, c.hidden_dim),
        "linear, 1 row, bias": linear(1, c.embed_dim, c.hidden_dim),
        "linear": linear(c.prompt, c.embed_dim, c.hidden_dim),
        "matmul": linear(c.prompt, c.embed_dim, c.hidden_dim),
        "scaled_dot_product_attention": attention(causal_pairs),
        "FeedForward": feedforward(c.prompt),
        "Transformer, prompt": transformer(c.prompt, causal_pairs),
        "Transformer, next token": transformer(1, c.prompt + 1),
    }


def format_time(seconds):
    return f"{seconds * 1e3:.2f} ms" if seconds >= 1e-3 else f"{seconds * 1e6:.2f} us"


def format_mfu(flops, seconds, peak):
    return f"{100 * flops / seconds / peak:.1f}%" if flops and peak else "-"


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter)
    # The default model has the size of Llama 2 "stories15M".
    sizes = dict(embed_dim=288, hidden_dim=768, num_layers=6, num_heads=6, num_kv_heads=6, vocab_size=32000, seq_len=256)
    for name, default in sizes.items():
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=default, help=f"default: {default}")
    parser.add_argument("--prompt", type=int, default=128, help="rows of the inputs, and tokens in the prompt (default: 128)")
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4], help="default: 1 4")
    parser.add_argument("--seconds", type=float, default=0.4, help="time to spend on each benchmark (default: 0.4)")
    parser.add_argument("--weights", choices=["float32", "bfloat16", "float16"], default="float32", help="type of the weights (default: float32)")
    parser.add_argument("--no-avx512", action="store_true", help="use at most AVX2 on both sides")
    parser.add_argument(
        "--no-simd-flags", action="store_true", help="compile the C++ code without AVX2 or AVX-512 flags, as CMake does with -DENABLE_AVX2=OFF (64-bit Arm always uses NEON)"
    )
    c = parser.parse_args()
    if not 1 < c.prompt < c.seq_len:
        parser.error("--prompt must be between 2 and --seq-len - 1")

    flops = count_flops(c)
    with tempfile.TemporaryDirectory() as folder, torch.inference_mode():
        binary, command = compile_cpp(folder, [] if c.no_simd_flags else simd_flags(c.no_avx512), c.weights)
        print(f"C++:     {command}")
        print(f"PyTorch: {torch.__version__}, eager mode, {torch.backends.cpu.get_cpu_capability()}")
        for threads in c.threads:
            cpp, peak, names, dump = run_cpp(binary, c, threads)
            pytorch, error = run_pytorch(c, names, dump, threads)
            print(f"\n{threads} thread{'s' if threads > 1 else ''} (logits agree to within {error:.0e}), peak {f'{peak / 1e9:.0f} GFLOP/s' if peak else 'unknown'}")
            print(f"{'':30}{'C++':>12}{'PyTorch':>12}   {'C++ is':15}{'C++ MFU':>8}{'PyTorch MFU':>13}")
            for name, ours in cpp.items():
                ratio = pytorch[name] / ours
                verdict = f"{ratio:.1f}x faster" if ratio >= 1 else f"{1 / ratio:.1f}x slower"
                mfu = [format_mfu(flops.get(name), seconds, peak) for seconds in (ours, pytorch[name])]
                print(f"{name:30}{format_time(ours):>12}{format_time(pytorch[name]):>12}   {verdict:15}{mfu[0]:>8}{mfu[1]:>13}")


if __name__ == "__main__":
    main()
