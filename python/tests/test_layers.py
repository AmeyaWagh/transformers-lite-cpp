import pytest

torch = pytest.importorskip("torch")
from torch import nn

import reference
import transformers_lite as tl
from helpers import HEAD_CONFIGS, assert_close, load, randn, randomize, to_tl, weights_of

SEQ_LEN = 40


def attend(layer, x, cache, pos):
    """Self-attention."""
    return layer.forward(x, x, x, cache, pos)


def test_linear():
    layer = randomize(nn.Linear(33, 20, bias=False))
    actual = load(tl.Linear(33, 20), layer.state_dict())
    x = randn(33)
    assert_close(actual.forward(to_tl(x)), layer.double()(x.double()), atol=1e-5)


@pytest.mark.parametrize("module", [tl, tl.bfloat16_weights, tl.float16_weights])
@pytest.mark.parametrize("leading", [(), (5,), (2, 5)])
def test_linear_with_bias(module, leading):
    layer = randomize(nn.Linear(33, 20))
    dtype = {tl.bfloat16_weights: torch.bfloat16, tl.float16_weights: torch.float16}.get(module, torch.float32)
    weights = {name: weight.to(dtype).float() for name, weight in weights_of(layer).items()}
    layer.load_state_dict(weights)
    actual = load(module.Linear(33, 20, bias=True), weights)
    x = randn(*leading, 33)
    assert_close(actual.forward(to_tl(x)), layer.double()(x.double()), atol=1e-5)


def test_linear_bias_is_never_ignored():
    with pytest.raises(ValueError, match="bias"):
        load(tl.Linear(3, 2), weights_of(nn.Linear(3, 2)))
    with pytest.raises(ValueError, match="bias"):
        load(tl.Linear(3, 2, bias=True), weights_of(nn.Linear(3, 2, bias=False)))


@pytest.mark.parametrize("embed_dim,hidden_dim", [(8, 16), (16, 40), (33, 17)])
def test_feedforward(embed_dim, hidden_dim):
    layer = randomize(reference.FeedForward(embed_dim, hidden_dim))
    actual = load(tl.FeedForward(embed_dim, hidden_dim), layer.state_dict())
    x = randn(embed_dim)
    assert_close(actual.forward(to_tl(x)), layer.double()(x.double()), atol=1e-5)


@pytest.mark.parametrize("embed_dim,num_heads,num_kv_heads", HEAD_CONFIGS)
def test_attention(embed_dim, num_heads, num_kv_heads):
    layer = randomize(reference.Attention(embed_dim, num_heads, num_kv_heads))
    actual = load(tl.MultiheadAttention(embed_dim, num_heads, num_kv_heads), weights_of(layer))
    cache = tl.KVCache(SEQ_LEN, embed_dim // num_heads * num_kv_heads)
    x = randn(SEQ_LEN, embed_dim)
    expected = layer.double()(x.double())
    for pos in range(SEQ_LEN):
        assert_close(attend(actual, to_tl(x[pos]), cache, pos), expected[pos], atol=2e-5)


@pytest.mark.parametrize("embed_dim,num_heads,num_kv_heads", HEAD_CONFIGS)
def test_transformer_block(embed_dim, num_heads, num_kv_heads):
    layer = randomize(reference.TransformerBlock(embed_dim, 3 * embed_dim, num_heads, num_kv_heads))
    actual = load(tl.TransformerBlock(embed_dim, num_heads, num_kv_heads, 3 * embed_dim), weights_of(layer))
    cache = tl.KVCache(SEQ_LEN, embed_dim // num_heads * num_kv_heads)
    x = randn(SEQ_LEN, embed_dim)
    expected = layer.double()(x.double())
    for pos in range(SEQ_LEN):
        assert_close(actual.forward(to_tl(x[pos]), cache, pos), expected[pos], atol=5e-5)


def test_forward_result_survives_next_call():
    layer = tl.Linear(4, 4)
    first = layer.forward(to_tl(randn(4, seed=1)))
    before = first.numpy().copy()
    layer.forward(to_tl(randn(4, seed=2)))
    assert (first.numpy() == before).all()


def test_weights_are_copied():
    weight = torch.ones(2, 2)
    layer = load(tl.Linear(2, 2), {"weight": weight})
    weight.zero_()
    assert layer.forward(to_tl(torch.ones(2))).numpy().tolist() == [2, 2]


def test_wrong_input_shape():
    with pytest.raises(ValueError, match="shape"):
        tl.Linear(3, 4).forward(to_tl(randn(4)))


def make_attention():
    layer = randomize(reference.Attention(16, 2, 1))
    return load(tl.MultiheadAttention(16, 2, 1), weights_of(layer)), layer.double()


def test_attention_with_separate_query_key_value():
    actual, layer = make_attention()
    query, key, value = (randn(SEQ_LEN, 16, seed=s) for s in (1, 2, 3))
    positions = torch.arange(SEQ_LEN)

    def heads(x, n):
        return x.view(SEQ_LEN, n, 8).transpose(0, 1)

    q = reference.apply_rope(heads(layer.wq(query.double()), 2), positions)
    k = reference.apply_rope(heads(layer.wk(key.double()), 1), positions).expand(2, -1, -1)
    v = heads(layer.wv(value.double()), 1).expand(2, -1, -1)
    expected = layer.wo(nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).flatten(1))
    cache = tl.KVCache(SEQ_LEN, 8)
    for pos in range(SEQ_LEN):
        out = actual.forward(query=to_tl(query[pos]), key=to_tl(key[pos]), value=to_tl(value[pos]), cache=cache, pos=pos)
        assert_close(out, expected[pos], atol=2e-5)


def test_attention_interleaves_sequences():
    actual, layer = make_attention()
    sequences = [randn(SEQ_LEN, 16, seed=s) for s in (1, 2)]
    expected = [layer(x.double()) for x in sequences]
    caches = [tl.KVCache(SEQ_LEN, 8) for _ in sequences]
    for pos in range(SEQ_LEN):
        for x, cache, y in zip(sequences, caches, expected):
            assert_close(attend(actual, to_tl(x[pos]), cache, pos), y[pos], atol=2e-5)


def test_cache_length_and_copy():
    actual, _ = make_attention()
    cache = tl.KVCache(SEQ_LEN, 8)
    assert cache.length == 0
    attend(actual, to_tl(randn(16)), cache, 0)
    copy = cache.copy()
    attend(actual, to_tl(randn(16)), cache, 1)
    assert (cache.length, copy.length) == (2, 1)


def test_invalid_cache():
    actual, _ = make_attention()
    x = to_tl(randn(16))
    with pytest.raises(ValueError, match="cache"):
        attend(actual, x, tl.KVCache(SEQ_LEN, 16), 0)
    with pytest.raises(ValueError, match="skips"):
        attend(actual, x, tl.KVCache(SEQ_LEN, 8), 1)
    with pytest.raises(IndexError):
        attend(actual, x, tl.KVCache(SEQ_LEN, 8), SEQ_LEN)
    for shape in [(0, 8), (-1, 8), (8, 0), (8, -1)]:
        with pytest.raises(ValueError, match="positive"):
            tl.KVCache(*shape)


def test_attention_works_with_caches_of_any_length():
    actual, layer = make_attention()
    for seq_len in (3, 20, 5):
        x, cache = randn(seq_len, 16, seed=seq_len), tl.KVCache(seq_len, actual.kv_dim)
        expected = layer(x.double())
        for pos in range(seq_len):
            assert_close(attend(actual, to_tl(x[pos]), cache, pos), expected[pos], atol=2e-5)


def test_random_linear_has_torch_distribution():
    tl.manual_seed(0)
    weight = torch.from_numpy(tl.Linear(400, 300).weight.numpy())
    expected = nn.Linear(400, 300, bias=False).weight
    assert weight.shape == expected.shape
    assert weight.abs().max() <= 400**-0.5
    assert weight.mean().item() == pytest.approx(0, abs=1e-3)
    assert weight.std().item() == pytest.approx(expected.std().item(), rel=0.02)


def test_manual_seed():
    def sample():
        return tl.Linear(5, 4).weight.numpy()

    tl.manual_seed(1)
    first, second = sample(), sample()
    tl.manual_seed(1)
    assert (sample() == first).all()
    assert (first != second).any()


def test_random_layers_run():
    x = to_tl(randn(16))
    assert tl.FeedForward(16, 40).forward(x).shape == (16,)
    assert tl.MultiheadAttention(16, 4).kv_dim == 16
    attention, block = tl.MultiheadAttention(16, 4, 2), tl.TransformerBlock(16, 4, 2, 40)
    for layer, inputs in ((attention, (x, x, x)), (block, (x,))):
        assert layer.kv_dim == 8
        cache = tl.KVCache(SEQ_LEN, layer.kv_dim)
        for pos in range(3):
            out = torch.from_numpy(layer.forward(*inputs, cache, pos).numpy())
            assert out.shape == (16,) and out.isfinite().all() and out.abs().max() > 0


def rename(weights, names):
    """Rename weights as another model format would, and return the mapping that undoes it."""

    def new_name(name):
        for old, new in names.items():
            name = name.replace(old, new)
        return name

    mapping = {name: new_name(name) for name in weights if new_name(name) != name}
    return {new_name(name): value for name, value in weights.items()}, mapping


LLAMA_NAMES = {
    "attention.wq": "self_attn.q_proj",
    "attention.wk": "self_attn.k_proj",
    "attention.wv": "self_attn.v_proj",
    "attention.wo": "self_attn.o_proj",
    "feedforward.w1": "mlp.gate_proj",
    "feedforward.w2": "mlp.down_proj",
    "feedforward.w3": "mlp.up_proj",
    "attention_norm": "input_layernorm",
}


def test_weight_mapping():
    weights = weights_of(randomize(reference.TransformerBlock(16, 40, 4, 2)))
    renamed, mapping = rename(weights, LLAMA_NAMES)
    assert len(mapping) == 8  # ffn_norm keeps its name
    x = to_tl(randn(16))

    def run(weights, **kwargs):
        block = load(tl.TransformerBlock(16, 4, 2, 40), weights, **kwargs)
        return block.forward(x, tl.KVCache(SEQ_LEN, 8), 0).numpy()

    assert (run(renamed, weight_mapping=mapping) == run(weights)).all()
    with pytest.raises(ValueError, match="attention.wq.weight.*unexpected.*self_attn.q_proj.weight"):
        run(renamed)


def test_load_state_dict_replaces_weights_in_place():
    layer, weight = tl.Linear(3, 2), randn(2, 3)
    result = layer.load_state_dict({"weight": weight})
    assert (result.missing_keys, result.unexpected_keys) == ([], [])
    assert_close(layer.weight, weight, atol=0)


def test_load_state_dict_not_strict():
    layer = tl.FeedForward(4, 6)
    x = to_tl(randn(4))
    result = layer.load_state_dict({"w1.weight": torch.zeros(6, 4), "extra": randn(2)}, strict=False)
    assert result.missing_keys == ["w2.weight", "w3.weight"]
    assert result.unexpected_keys == ["extra"]
    assert not layer.forward(x).numpy().any()  # w1 was loaded


@pytest.mark.parametrize(
    "weights,kwargs,message",
    [
        ({}, {}, "missing weights: .w1.weight, w2.weight, w3.weight"),
        ({"w1.weight": randn(6, 4), "w2.weight": randn(4, 6), "w3.weight": randn(4, 6)}, {}, "'w3.weight' must have shape"),
        ({"w3.weight": randn(4, 6)}, {"strict": False}, "'w3.weight' must have shape"),
        ({}, {"weight_mapping": {"w4.weight": "x"}, "strict": False}, "w4.weight"),
        ({}, {"weight_mapping": {"w1.weight": "x"}}, "w1.weight .mapped to x."),
    ],
)
def test_failed_load_changes_nothing(weights, kwargs, message):
    layer, x = tl.FeedForward(4, 6), to_tl(randn(4))
    before = layer.forward(x).numpy()
    with pytest.raises(ValueError, match=message):
        layer.load_state_dict(weights, **kwargs)
    assert (layer.forward(x).numpy() == before).all()


@pytest.mark.parametrize(
    "create",
    [
        lambda: tl.Linear(0, 3),
        lambda: tl.FeedForward(4, -1),
        lambda: tl.MultiheadAttention(16, 3),
        lambda: tl.MultiheadAttention(16, 4, 3),
        lambda: tl.MultiheadAttention(6, 2),  # odd head_dim
    ],
)
def test_invalid_sizes(create):
    with pytest.raises(ValueError):
        create()


# How to split 40 positions into calls: a prompt then single tokens, uneven chunks, and all at once.
CHUNKS = [[33] + [1] * 7, [5, 17, 1, 17], [SEQ_LEN]]


def run_in_chunks(forward, chunks):
    outputs, pos = [], 0
    for length in chunks:
        outputs.append(torch.from_numpy(forward(pos, length).numpy()))
        pos += length
    return torch.cat(outputs, dim=-2)


@pytest.mark.parametrize("leading", [(), (1,), (3,)])
@pytest.mark.parametrize("chunks", CHUNKS)
@pytest.mark.parametrize("embed_dim,num_heads,num_kv_heads", HEAD_CONFIGS)
def test_sequences_and_batches(embed_dim, num_heads, num_kv_heads, chunks, leading):
    attention = randomize(reference.Attention(embed_dim, num_heads, num_kv_heads))
    block = randomize(reference.TransformerBlock(embed_dim, 3 * embed_dim, num_heads, num_kv_heads))
    tl_attention = load(tl.MultiheadAttention(embed_dim, num_heads, num_kv_heads), weights_of(attention))
    tl_block = load(tl.TransformerBlock(embed_dim, num_heads, num_kv_heads, 3 * embed_dim), weights_of(block))
    x = randn(*leading, SEQ_LEN, embed_dim)
    for actual, layer, copies in ((tl_attention, attention, 3), (tl_block, block, 1)):
        cache = tl.KVCache(SEQ_LEN, actual.kv_dim, *leading)
        result = run_in_chunks(lambda pos, n: actual.forward(*[to_tl(x.narrow(-2, pos, n))] * copies, cache, pos), chunks)
        assert cache.length == SEQ_LEN
        assert_close(result, layer.double()(x.double()), atol=5e-5)


@pytest.mark.parametrize("leading", [(5,), (2, 5)])
def test_linear_and_feedforward_with_leading_dims(leading):
    x = randn(*leading, 33)
    for layer, actual in (
        (nn.Linear(33, 20, bias=False), tl.Linear(33, 20)),
        (reference.FeedForward(33, 17), tl.FeedForward(33, 17)),
    ):
        load(actual, weights_of(randomize(layer)))
        assert_close(actual.forward(to_tl(x)), layer.double()(x.double()), atol=1e-5)


def test_failed_forward_does_not_advance_cache():
    actual, _ = make_attention()
    cache = tl.KVCache(6, 8, batch_size=2)
    good = to_tl(randn(2, 4, 16))
    attend(actual, good, cache, 0)
    for bad, error in [(randn(3, 1, 16), ValueError), (randn(1, 16), ValueError), (randn(2, 1, 8), ValueError), (randn(2, 3, 16), IndexError)]:
        with pytest.raises(error):
            attend(actual, to_tl(bad), cache, 4)
    with pytest.raises(ValueError, match="key"):
        actual.forward(good, to_tl(randn(2, 3, 16)), good, cache, 0)
    assert cache.length == 4


@pytest.mark.parametrize("shape", [(8,), (3, 8), (2, 3, 8)])
@pytest.mark.parametrize("eps", [1e-5, 0.1])
def test_rms_norm_layer(shape, eps):
    x, weight = randn(*shape, seed=1), randn(8, seed=2)
    layer, expected = tl.RMSNorm(8, eps), torch.nn.RMSNorm(8, eps=eps)
    assert_close(layer(to_tl(x)), expected(x), atol=1e-5)  # weights start at 1 in both
    for each in (layer, expected):
        each.load_state_dict({"weight": weight})
    assert_close(layer(to_tl(x)), expected(x), atol=1e-5)


@pytest.mark.parametrize("shape", [(8,), (3, 8), (2, 3, 8)])
@pytest.mark.parametrize("eps", [1e-5, 0.1])
def test_layer_norm_layer(shape, eps):
    x, weight, bias = randn(*shape, seed=1), randn(8, seed=2), randn(8, seed=3)
    layer, expected = tl.LayerNorm(8, eps), torch.nn.LayerNorm(8, eps=eps)
    assert_close(layer(to_tl(x)), expected(x), atol=1e-5)  # weights start at 1, bias at 0 in both
    for each in (layer, expected):
        each.load_state_dict({"weight": weight, "bias": bias})
    assert_close(layer(to_tl(x)), expected(x), atol=1e-5)


@pytest.mark.parametrize("ids", [3, [0], [3, 0, 9, 3], [[1, 2, 3], [4, 5, 6]], [[[1], [2]]]])
def test_embedding(ids):
    layer, expected = tl.Embedding(10, 4), torch.nn.Embedding(10, 4)
    layer.load_state_dict({"weight": expected.weight.detach()})
    assert_close(layer(ids), expected(torch.tensor(ids)), atol=0)
    assert_close(layer(torch.tensor(ids)), expected(torch.tensor(ids)), atol=0)


def test_embedding_rejects_bad_input():
    layer = tl.Embedding(10, 4)
    for bad in (-1, 10, [0, 10]):
        with pytest.raises(IndexError):
            layer(bad)
    with pytest.raises(TypeError):
        layer(1.5)


def test_layers_can_be_called():
    x = to_tl(randn(8))
    config = tl.TransformerConfig(embed_dim=8, hidden_dim=12, num_layers=1, num_heads=2, num_kv_heads=2, vocab_size=10, seq_len=4)
    block, attention, model = tl.TransformerBlock(8, 2, 2, 12), tl.MultiheadAttention(8, 2), tl.Transformer(config)
    for layer, args in [
        (tl.Linear(8, 4), lambda: (x,)),
        (tl.FeedForward(8, 12), lambda: (x,)),
        (attention, lambda: (x, x, x, tl.KVCache(4, 8), 0)),
        (block, lambda: (x, tl.KVCache(4, 8), 0)),
        (model, lambda: (3, 0)),
    ]:
        assert (layer(*args()).numpy() == layer.forward(*args()).numpy()).all()
