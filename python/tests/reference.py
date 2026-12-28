"""PyTorch reference model whose state_dict keys match transformers-lite.

It has no KV cache: it processes whole sequences with a causal mask. Tests run it in float64 so that differences measure the library's error.
"""

import torch
from torch import nn
from torch.nn import functional as F

EPS = 1e-5  # hard-coded in the library's RMSNorm


def apply_rope(x, positions):
    """Rotate adjacent pairs of x (..., seq, head_size), as in Meta's Llama code."""
    head_size = x.shape[-1]
    freqs = 10000.0 ** (-torch.arange(0, head_size, 2, dtype=torch.float64) / head_size)
    angles = torch.outer(positions.double(), freqs)
    pairs = torch.view_as_complex(x.double().reshape(*x.shape[:-1], -1, 2))
    rotated = pairs * torch.polar(torch.ones_like(angles), angles)
    return torch.view_as_real(rotated).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.head_size = n_heads, n_kv_heads, dim // n_heads
        kv_dim = n_kv_heads * self.head_size
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, kv_dim, bias=False)
        self.wv = nn.Linear(dim, kv_dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        """x is (seq, dim) or (batch, seq, dim)."""
        positions = torch.arange(x.shape[-2])

        def heads(projected, n):
            return projected.unflatten(-1, (n, self.head_size)).transpose(-3, -2)

        q = apply_rope(heads(self.wq(x), self.n_heads), positions)
        k = apply_rope(heads(self.wk(x), self.n_kv_heads), positions)
        v = heads(self.wv(x), self.n_kv_heads)
        repeats = self.n_heads // self.n_kv_heads
        k, v = k.repeat_interleave(repeats, -3), v.repeat_interleave(repeats, -3)
        return self.wo(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(-3, -2).flatten(-2))


class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, dim, hidden_dim, n_heads, n_kv_heads):
        super().__init__()
        self.attention = Attention(dim, n_heads, n_kv_heads)
        self.feedforward = FeedForward(dim, hidden_dim)
        self.attention_norm = nn.RMSNorm(dim, eps=EPS)
        self.ffn_norm = nn.RMSNorm(dim, eps=EPS)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.feedforward(self.ffn_norm(x))


class Transformer(nn.Module):
    def __init__(self, dim, hidden_dim, n_layers, n_heads, n_kv_heads, vocab_size, seq_len):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList(TransformerBlock(dim, hidden_dim, n_heads, n_kv_heads) for _ in range(n_layers))
        self.rms_final = nn.RMSNorm(dim, eps=EPS)
        self.output = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, tokens):
        x = self.token_embedding_table(tokens)
        for layer in self.layers:
            x = layer(x)
        return self.output(self.rms_final(x))
