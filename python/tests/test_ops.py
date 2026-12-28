import operator

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

import transformers_lite as tl
from helpers import HEAD_CONFIGS, assert_close, randn, to_tl
from reference import EPS, apply_rope

SIZES = [1, 2, 15, 16, 17, 31, 32, 33, 100]


@pytest.mark.parametrize("op", [operator.add, operator.sub, operator.mul, operator.truediv])
@pytest.mark.parametrize("shape", [(), (1,), (15,), (16,), (17,), (3, 11)])
def test_elementwise(op, shape):
    a, b = randn(*shape, seed=1), randn(*shape, seed=2)
    assert_close(op(to_tl(a), to_tl(b)), op(a, b), atol=0, rtol=1e-6)


def test_result_does_not_depend_on_operand_lifetime():
    a, b = randn(1000, seed=1), randn(1000, seed=2)
    result = to_tl(a) + to_tl(b)
    assert_close(result, a + b, atol=0)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("m", [1, 7, 40])
def test_linear(m, n):
    x, w = randn(n, seed=1), randn(m, n, seed=2)
    assert_close(tl.linear(to_tl(x), to_tl(w)), w.double() @ x.double(), atol=1e-5)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("scale", [1e-3, 1.0, 100.0])  # 1e-3 makes eps dominate
def test_rms_norm(n, scale):
    x, w = randn(n, seed=1) * scale, randn(n, seed=2)
    expected = F.rms_norm(x.double(), (n,), w.double(), eps=EPS)
    assert_close(tl.rms_norm(to_tl(x), to_tl(w)), expected, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("shape", [(), (1,), (16,), (33,), (4, 5)])
def test_silu(shape):
    x = randn(*shape) * 5
    assert_close(tl.silu(to_tl(x)), F.silu(x.double()), atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("n", SIZES)
@pytest.mark.parametrize("shift", [0.0, 500.0, -500.0])  # overflows or underflows a naive exp
def test_softmax(n, shift):
    x = randn(n) * 3 + shift
    result = tl.softmax(to_tl(x))
    assert_close(result, F.softmax(x.double(), 0), atol=1e-6)
    np.testing.assert_allclose(result.numpy().sum(), 1, rtol=1e-6)


@pytest.mark.parametrize("embed_dim,num_heads,num_kv_heads", HEAD_CONFIGS)
@pytest.mark.parametrize("pos", [0, 1, 7, 100])
def test_rope(embed_dim, num_heads, num_kv_heads, pos):
    head_dim = embed_dim // num_heads
    q, k = randn(embed_dim, seed=1), randn(num_kv_heads * head_dim, seed=2)
    q_out, k_out = tl.rope(to_tl(q), to_tl(k), pos, head_dim)
    position = torch.tensor([pos])
    for actual, source in [(q_out, q), (k_out, k)]:
        expected = apply_rope(source.double().view(-1, 1, head_dim), position).flatten()
        assert_close(actual, expected, atol=2e-5)  # float32 angles lose precision as pos grows


def test_rope_leaves_inputs_unchanged():
    q, k = randn(8, seed=1), randn(8, seed=2)
    tl_q, tl_k = to_tl(q), to_tl(k)
    tl.rope(tl_q, tl_k, 3, 4)
    assert_close(tl_q, q, atol=0)
    assert_close(tl_k, k, atol=0)


@pytest.mark.parametrize("embed_dim,num_heads,num_kv_heads", HEAD_CONFIGS)
@pytest.mark.parametrize("queries,keys", [(1, 1), (1, 15), (1, 16), (1, 40), (17, 17), (3, 20), (20, 3)])
@pytest.mark.parametrize("is_causal", [False, True])
def test_scaled_dot_product_attention(embed_dim, num_heads, num_kv_heads, queries, keys, is_causal):
    head_dim = embed_dim // num_heads
    q = randn(queries, num_heads, head_dim, seed=1)
    k, v = (randn(keys + 2, num_kv_heads, head_dim, seed=s) for s in (2, 3))

    def heads_first(x, length):  # the same calls work on both libraries' tensors
        return x.transpose(0, 1).narrow(1, 0, length)

    result = tl.scaled_dot_product_attention(
        heads_first(to_tl(q), queries),
        heads_first(to_tl(k), keys),
        heads_first(to_tl(v), keys),
        is_causal=is_causal,
        enable_gqa=num_kv_heads != num_heads,
    )
    repeats = num_heads // num_kv_heads
    expected = F.scaled_dot_product_attention(
        heads_first(q.double(), queries),
        heads_first(k.double(), keys).repeat_interleave(repeats, 0),
        heads_first(v.double(), keys).repeat_interleave(repeats, 0),
        is_causal=is_causal,
    )
    assert result.shape == (num_heads, queries, head_dim)
    assert_close(result, expected, atol=1e-5)


def attention(query, key, value, **kwargs):
    return tl.scaled_dot_product_attention(to_tl(randn(*query)), to_tl(randn(*key)), to_tl(randn(*value)), **kwargs)


@pytest.mark.parametrize(
    "call",
    [
        lambda: to_tl(randn(3)) + to_tl(randn(4)),
        lambda: to_tl(randn(4)) * to_tl(randn(2, 2)),
        lambda: tl.linear(to_tl(randn(3)), to_tl(randn(3, 4))),
        lambda: tl.matmul(to_tl(randn(3)), to_tl(randn(4, 3))),
        lambda: tl.matmul(to_tl(randn()), to_tl(randn(3, 3))),
        lambda: tl.matmul(to_tl(randn(2, 3)), to_tl(randn(2, 3, 4))),
        lambda: tl.linear(to_tl(randn()), to_tl(randn(3, 3))),
        lambda: tl.linear(to_tl(randn(3)), to_tl(randn(3))),
        lambda: tl.rope(to_tl(randn(3, 8)), to_tl(randn(2, 8)), 0, 4),
        lambda: attention((2, 2, 3, 4), (3, 2, 3, 4), (3, 2, 3, 4)),
        lambda: attention((1, 2, 2, 3, 4), (1, 2, 2, 3, 4), (1, 2, 2, 3, 4)),
        lambda: tl.rms_norm(to_tl(randn(3)), to_tl(randn(4))),
        lambda: tl.softmax(to_tl(randn(2, 2))),
        lambda: tl.rope(to_tl(randn(6)), to_tl(randn(6)), 0, 3),
        lambda: tl.rope(to_tl(randn(8)), to_tl(randn(8)), -1, 4),
        lambda: tl.rope(to_tl(randn(4)), to_tl(randn(8)), 0, 4),
        lambda: to_tl(randn(3, 3)).transpose(0, 1) + to_tl(randn(3, 3)),
        lambda: attention((2, 1, 4), (2, 5, 4), (2, 4, 4)),
        lambda: attention((8,), (2, 5, 4), (2, 5, 4)),
        lambda: attention((2, 1, 4), (2, 5, 6), (2, 5, 6)),
        lambda: attention((4, 1, 4), (2, 5, 4), (2, 5, 4)),  # needs enable_gqa
        lambda: attention((4, 1, 4), (3, 5, 4), (3, 5, 4), enable_gqa=True),
    ],
)
def test_invalid_arguments(call):
    with pytest.raises(ValueError):
        call()


def test_attention_options_are_keyword_only():
    # PyTorch's 4th positional argument is attn_mask, which isn't supported
    x = to_tl(randn(2, 3, 4))
    with pytest.raises(TypeError):
        tl.scaled_dot_product_attention(x, x, x, True)


LEADING = [(5,), (1,), (3, 5), (2, 3, 5)]


@pytest.mark.parametrize("leading", LEADING)
def test_linear_and_rms_norm_with_leading_dims(leading):
    x, w, norm = randn(*leading, 33, seed=1), randn(20, 33, seed=2), randn(33, seed=3)
    assert_close(tl.linear(to_tl(x), to_tl(w)), F.linear(x.double(), w.double()), atol=1e-5)
    assert_close(tl.rms_norm(to_tl(x), to_tl(norm)), F.rms_norm(x.double(), (33,), norm.double(), eps=EPS), atol=1e-5)


@pytest.mark.parametrize("leading", LEADING)
def test_rope_with_leading_dims(leading):
    q, k = randn(*leading, 16, seed=1), randn(*leading, 8, seed=2)
    positions = torch.arange(7, 7 + leading[-1])
    for actual, source in zip(tl.rope(to_tl(q), to_tl(k), 7, 4), (q, k)):
        heads = source.double().unflatten(-1, (-1, 4)).transpose(-3, -2)
        assert_close(actual, apply_rope(heads, positions).transpose(-3, -2).flatten(-2), atol=2e-5)


@pytest.mark.parametrize("is_causal", [False, True])
@pytest.mark.parametrize("num_kv_heads", [1, 2, 4])
def test_batched_scaled_dot_product_attention(num_kv_heads, is_causal):
    q, k, v = randn(3, 7, 4, 18, seed=1), randn(3, 9, num_kv_heads, 18, seed=2), randn(3, 9, num_kv_heads, 18, seed=3)
    result = tl.scaled_dot_product_attention(*(to_tl(x).transpose(1, 2) for x in (q, k, v)), is_causal=is_causal, enable_gqa=True)
    k, v = (x.double().transpose(1, 2).repeat_interleave(4 // num_kv_heads, 1) for x in (k, v))
    assert_close(result, F.scaled_dot_product_attention(q.double().transpose(1, 2), k, v, is_causal=is_causal), atol=1e-5)


@pytest.mark.parametrize("leading", [(), *LEADING])
@pytest.mark.parametrize("n,m", [(1, 1), (3, 5), (16, 1), (33, 20), (1, 7)])
def test_matmul(n, m, leading):
    x, packed, flipped = randn(*leading, n, seed=1), randn(n, m, seed=2), randn(m, n, seed=3)
    assert_close(tl.matmul(to_tl(x), to_tl(packed)), x.double() @ packed.double(), atol=1e-5)
    # A transposed view uses the other kernel
    assert_close(tl.matmul(to_tl(x), to_tl(flipped).transpose(0, 1)), x.double() @ flipped.double().T, atol=1e-5)
