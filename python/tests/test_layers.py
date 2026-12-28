import pytest

torch = pytest.importorskip("torch")
from torch import nn

import reference
import transformers_lite as tl
from helpers import HEAD_CONFIGS, assert_close, load, randn, randomize, to_tl, weights_of

SEQ_LEN = 40


def test_linear():
    layer = randomize(nn.Linear(33, 20, bias=False))
    actual = load(tl.Linear(33, 20), layer.state_dict())
    x = randn(33)
    assert_close(actual.forward(to_tl(x)), layer.double()(x.double()), atol=1e-5)


@pytest.mark.parametrize("dim,hidden_dim", [(8, 16), (16, 40), (33, 17)])
def test_feedforward(dim, hidden_dim):
    layer = randomize(reference.FeedForward(dim, hidden_dim))
    actual = load(tl.FeedForward(dim, hidden_dim), layer.state_dict())
    x = randn(dim)
    assert_close(actual.forward(to_tl(x)), layer.double()(x.double()), atol=1e-5)


@pytest.mark.parametrize("dim,n_heads,n_kv_heads", HEAD_CONFIGS)
def test_attention(dim, n_heads, n_kv_heads):
    layer = randomize(reference.Attention(dim, n_heads, n_kv_heads))
    weights = {name: value for name, value in weights_of(layer).items() if name != "wo.weight"}
    actual = load(tl.Attention(dim, n_heads, n_kv_heads), weights)
    cache = tl.KVCache(SEQ_LEN, dim // n_heads * n_kv_heads)
    x = randn(SEQ_LEN, dim)
    expected = layer.double().heads(x.double())
    for pos in range(SEQ_LEN):
        assert_close(actual.forward(to_tl(x[pos]), cache, pos), expected[pos], atol=2e-5)


@pytest.mark.parametrize("dim,n_heads,n_kv_heads", HEAD_CONFIGS)
def test_transformer_block(dim, n_heads, n_kv_heads):
    layer = randomize(reference.TransformerBlock(dim, 3 * dim, n_heads, n_kv_heads))
    actual = load(tl.TransformerBlock(dim, n_heads, n_kv_heads, 3 * dim), weights_of(layer))
    cache = tl.KVCache(SEQ_LEN, dim // n_heads * n_kv_heads)
    x = randn(SEQ_LEN, dim)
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
    weights = {name: value for name, value in weights_of(layer).items() if name != "wo.weight"}
    return load(tl.Attention(16, 2, 1), weights), layer.double()


def test_attention_interleaves_sequences():
    actual, layer = make_attention()
    sequences = [randn(SEQ_LEN, 16, seed=s) for s in (1, 2)]
    expected = [layer.heads(x.double()) for x in sequences]
    caches = [tl.KVCache(SEQ_LEN, 8) for _ in sequences]
    for pos in range(SEQ_LEN):
        for x, cache, y in zip(sequences, caches, expected):
            assert_close(actual.forward(to_tl(x[pos]), cache, pos), y[pos], atol=2e-5)


def test_cache_length_and_copy():
    actual, _ = make_attention()
    cache = tl.KVCache(SEQ_LEN, 8)
    assert cache.length == 0
    actual.forward(to_tl(randn(16)), cache, 0)
    copy = cache.copy()
    actual.forward(to_tl(randn(16)), cache, 1)
    assert (cache.length, copy.length) == (2, 1)


def test_invalid_cache():
    actual, _ = make_attention()
    x = to_tl(randn(16))
    with pytest.raises(ValueError, match="cache"):
        actual.forward(x, tl.KVCache(SEQ_LEN, 16), 0)
    with pytest.raises(ValueError, match="skips"):
        actual.forward(x, tl.KVCache(SEQ_LEN, 8), 1)
    with pytest.raises(IndexError):
        actual.forward(x, tl.KVCache(SEQ_LEN, 8), SEQ_LEN)
    for shape in [(0, 8), (-1, 8), (8, 0), (8, -1)]:
        with pytest.raises(ValueError, match="positive"):
            tl.KVCache(*shape)


def test_attention_works_with_caches_of_any_length():
    actual, layer = make_attention()
    for seq_len in (3, 20, 5):
        x, cache = randn(seq_len, 16, seed=seq_len), tl.KVCache(seq_len, actual.kv_dim)
        expected = layer.heads(x.double())
        for pos in range(seq_len):
            assert_close(actual.forward(to_tl(x[pos]), cache, pos), expected[pos], atol=2e-5)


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
    assert tl.Attention(16, 4).kv_dim == 16
    for layer in (tl.Attention(16, 4, 2), tl.TransformerBlock(16, 4, 2, 40)):
        assert layer.kv_dim == 8
        cache = tl.KVCache(SEQ_LEN, layer.kv_dim)
        for pos in range(3):
            out = torch.from_numpy(layer.forward(x, cache, pos).numpy())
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
        lambda: tl.Attention(16, 3),
        lambda: tl.Attention(16, 4, 3),
        lambda: tl.Attention(6, 2),  # odd head size
    ],
)
def test_invalid_sizes(create):
    with pytest.raises(ValueError):
        create()
