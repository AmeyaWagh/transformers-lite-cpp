import pytest

torch = pytest.importorskip("torch")
from torch import nn

import reference
import transformers_lite as tl
from helpers import HEAD_CONFIGS, assert_close, randn, randomize, to_tl, weights_of

SEQ_LEN = 40


def test_linear():
    layer = randomize(nn.Linear(33, 20, bias=False))
    actual = tl.Linear(layer.state_dict())
    x = randn(33)
    assert_close(actual.forward(to_tl(x)), layer.double()(x.double()), atol=1e-5)


@pytest.mark.parametrize("dim,hidden_dim", [(8, 16), (16, 40), (33, 17)])
def test_feedforward(dim, hidden_dim):
    layer = randomize(reference.FeedForward(dim, hidden_dim))
    actual = tl.FeedForward(layer.state_dict())
    x = randn(dim)
    assert_close(actual.forward(to_tl(x)), layer.double()(x.double()), atol=1e-5)


@pytest.mark.parametrize("dim,n_heads,n_kv_heads", HEAD_CONFIGS)
def test_attention(dim, n_heads, n_kv_heads):
    layer = randomize(reference.Attention(dim, n_heads, n_kv_heads))
    weights = {name: value for name, value in weights_of(layer).items() if name != "wo.weight"}
    actual = tl.Attention(weights, n_heads, n_kv_heads, SEQ_LEN)
    x = randn(SEQ_LEN, dim)
    expected = layer.double().heads(x.double())
    for pos in range(SEQ_LEN):
        assert_close(actual.forward(to_tl(x[pos]), pos), expected[pos], atol=2e-5)


@pytest.mark.parametrize("dim,n_heads,n_kv_heads", HEAD_CONFIGS)
def test_transformer_block(dim, n_heads, n_kv_heads):
    layer = randomize(reference.TransformerBlock(dim, 3 * dim, n_heads, n_kv_heads))
    actual = tl.TransformerBlock(weights_of(layer), n_heads, n_kv_heads, SEQ_LEN)
    x = randn(SEQ_LEN, dim)
    expected = layer.double()(x.double())
    for pos in range(SEQ_LEN):
        assert_close(actual.forward(to_tl(x[pos]), pos), expected[pos], atol=5e-5)


def test_forward_result_survives_next_call():
    layer = tl.Linear({"weight": randn(4, 4)})
    first = layer.forward(to_tl(randn(4, seed=1)))
    before = first.numpy().copy()
    layer.forward(to_tl(randn(4, seed=2)))
    assert (first.numpy() == before).all()


def test_weights_are_copied():
    weight = torch.ones(2, 2)
    layer = tl.Linear({"weight": weight})
    weight.zero_()
    assert layer.forward(to_tl(torch.ones(2))).numpy().tolist() == [2, 2]


def test_wrong_input_shape():
    with pytest.raises(ValueError, match="shape"):
        tl.Linear({"weight": randn(4, 3)}).forward(to_tl(randn(4)))
