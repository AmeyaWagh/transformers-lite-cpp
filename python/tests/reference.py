"""PyTorch reference model whose state_dict keys match transformers-lite.

It has no KV cache: it processes whole sequences with a causal mask. Tests run it in float64 so that differences measure the library's error.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

EPS = 1e-5  # the library's default

# RoPE settings of Llama 3.2, except for a shorter original_seq_len, so that small heads have frequencies in all three ranges
LLAMA3_ROPE = dict(theta=500000.0, scaling=dict(factor=32.0, low_freq_factor=1.0, high_freq_factor=4.0, original_seq_len=128))


def rope_frequencies(head_dim, theta=10000.0, scaling=None):
    """Angles per position. scaling is applied as by apply_scaling in Meta's Llama 3.1 code."""
    freqs = (theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)).tolist()
    if scaling is None:
        return torch.tensor(freqs, dtype=torch.float64)
    low_freq_wavelen = scaling["original_seq_len"] / scaling["low_freq_factor"]
    high_freq_wavelen = scaling["original_seq_len"] / scaling["high_freq_factor"]
    result = []
    for freq in freqs:
        wavelen = 2 * math.pi / freq
        if wavelen < high_freq_wavelen:
            result.append(freq)
        elif wavelen > low_freq_wavelen:
            result.append(freq / scaling["factor"])
        else:
            smooth = (scaling["original_seq_len"] / wavelen - scaling["low_freq_factor"]) / (scaling["high_freq_factor"] - scaling["low_freq_factor"])
            result.append((1 - smooth) * freq / scaling["factor"] + smooth * freq)
    return torch.tensor(result, dtype=torch.float64)


def apply_rope(x, positions, rope=None):
    """Rotate adjacent pairs of x (..., seq, head_dim), as in Meta's Llama code. rope is None or a dict like LLAMA3_ROPE."""
    freqs = rope_frequencies(x.shape[-1], **(rope or {}))
    angles = torch.outer(positions.double(), freqs)
    pairs = torch.view_as_complex(x.double().reshape(*x.shape[:-1], -1, 2))
    rotated = pairs * torch.polar(torch.ones_like(angles), angles)
    return torch.view_as_real(rotated).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, embed_dim, num_heads, num_kv_heads, rope=None, norm_eps=EPS, head_dim=None, qk_norm=False):
        super().__init__()
        self.rope = rope
        self.num_heads, self.num_kv_heads, self.head_dim = num_heads, num_kv_heads, head_dim or embed_dim // num_heads
        kv_dim = num_kv_heads * self.head_dim
        self.wq = nn.Linear(embed_dim, num_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(embed_dim, kv_dim, bias=False)
        self.wv = nn.Linear(embed_dim, kv_dim, bias=False)
        self.wo = nn.Linear(num_heads * self.head_dim, embed_dim, bias=False)
        if qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=norm_eps)
        self.qk_norm = qk_norm

    def forward(self, x):
        """x is (seq, embed_dim) or (batch, seq, embed_dim)."""
        positions = torch.arange(x.shape[-2])

        def heads(projected, n):
            return projected.unflatten(-1, (n, self.head_dim)).transpose(-3, -2)

        q, k = heads(self.wq(x), self.num_heads), heads(self.wk(x), self.num_kv_heads)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, positions, self.rope), apply_rope(k, positions, self.rope)
        v = heads(self.wv(x), self.num_kv_heads)
        repeats = self.num_heads // self.num_kv_heads
        k, v = k.repeat_interleave(repeats, -3), v.repeat_interleave(repeats, -3)
        return self.wo(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(-3, -2).flatten(-2))


class FeedForward(nn.Module):
    def __init__(self, embed_dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(embed_dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, embed_dim, bias=False)
        self.w3 = nn.Linear(embed_dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, hidden_dim, num_heads, num_kv_heads, rope=None, norm_eps=EPS, **attention):
        super().__init__()
        self.attention = Attention(embed_dim, num_heads, num_kv_heads, rope, norm_eps, **attention)
        self.feedforward = FeedForward(embed_dim, hidden_dim)
        self.attention_norm = nn.RMSNorm(embed_dim, eps=norm_eps)
        self.ffn_norm = nn.RMSNorm(embed_dim, eps=norm_eps)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.feedforward(self.ffn_norm(x))


class Transformer(nn.Module):
    def __init__(self, embed_dim, hidden_dim, num_layers, num_heads, num_kv_heads, vocab_size, seq_len, rope=None, norm_eps=EPS, **attention):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, embed_dim)
        self.layers = nn.ModuleList(
            TransformerBlock(embed_dim, hidden_dim, num_heads, num_kv_heads, rope, norm_eps, **attention) for _ in range(num_layers)
        )
        self.rms_final = nn.RMSNorm(embed_dim, eps=norm_eps)
        self.output = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, tokens):
        x = self.token_embedding_table(tokens)
        for layer in self.layers:
            x = layer(x)
        return self.output(self.rms_final(x))
