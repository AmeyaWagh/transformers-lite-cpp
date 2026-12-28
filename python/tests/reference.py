"""PyTorch reference model whose state_dict keys match transformers-lite.

It has no KV cache: it processes whole sequences with a causal mask. Tests run it in float64 so that differences measure the library's error.
"""

import torch
from torch import nn
from torch.nn import functional as F

EPS = 1e-5  # hard-coded in the library's RMSNorm


def apply_rope(x, positions):
    """Rotate adjacent pairs of x (..., seq, head_dim), as in Meta's Llama code."""
    head_dim = x.shape[-1]
    freqs = 10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = torch.outer(positions.double(), freqs)
    pairs = torch.view_as_complex(x.double().reshape(*x.shape[:-1], -1, 2))
    rotated = pairs * torch.polar(torch.ones_like(angles), angles)
    return torch.view_as_real(rotated).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, embed_dim, num_heads, num_kv_heads):
        super().__init__()
        self.num_heads, self.num_kv_heads, self.head_dim = num_heads, num_kv_heads, embed_dim // num_heads
        kv_dim = num_kv_heads * self.head_dim
        self.wq = nn.Linear(embed_dim, embed_dim, bias=False)
        self.wk = nn.Linear(embed_dim, kv_dim, bias=False)
        self.wv = nn.Linear(embed_dim, kv_dim, bias=False)
        self.wo = nn.Linear(embed_dim, embed_dim, bias=False)

    def forward(self, x):
        """x is (seq, embed_dim) or (batch, seq, embed_dim)."""
        positions = torch.arange(x.shape[-2])

        def heads(projected, n):
            return projected.unflatten(-1, (n, self.head_dim)).transpose(-3, -2)

        q = apply_rope(heads(self.wq(x), self.num_heads), positions)
        k = apply_rope(heads(self.wk(x), self.num_kv_heads), positions)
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
    def __init__(self, embed_dim, hidden_dim, num_heads, num_kv_heads):
        super().__init__()
        self.attention = Attention(embed_dim, num_heads, num_kv_heads)
        self.feedforward = FeedForward(embed_dim, hidden_dim)
        self.attention_norm = nn.RMSNorm(embed_dim, eps=EPS)
        self.ffn_norm = nn.RMSNorm(embed_dim, eps=EPS)

    def forward(self, x):
        x = x + self.attention(self.attention_norm(x))
        return x + self.feedforward(self.ffn_norm(x))


class Transformer(nn.Module):
    def __init__(self, embed_dim, hidden_dim, num_layers, num_heads, num_kv_heads, vocab_size, seq_len):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, embed_dim)
        self.layers = nn.ModuleList(TransformerBlock(embed_dim, hidden_dim, num_heads, num_kv_heads) for _ in range(num_layers))
        self.rms_final = nn.RMSNorm(embed_dim, eps=EPS)
        self.output = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, tokens):
        x = self.token_embedding_table(tokens)
        for layer in self.layers:
            x = layer(x)
        return self.output(self.rms_final(x))
