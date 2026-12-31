import pytest

torch = pytest.importorskip("torch")

import reference
import transformers_lite as tl
from helpers import HEAD_CONFIGS, assert_close, load, randomize, to_tl_rope, weights_of

VOCAB_SIZE, SEQ_LEN = 50, 40


def make_config(embed_dim=16, num_heads=2, num_kv_heads=1):
    return dict(
        embed_dim=embed_dim, hidden_dim=2 * embed_dim + 5, num_layers=3, num_heads=num_heads, num_kv_heads=num_kv_heads, vocab_size=VOCAB_SIZE, seq_len=SEQ_LEN
    )


def make_model(**kwargs):
    config = make_config(**kwargs)
    model = randomize(reference.Transformer(**config))
    return load(tl.Transformer(tl.TransformerConfig(**config)), weights_of(model)), model.double()


def random_tokens(seed=0):
    return torch.randint(VOCAB_SIZE, (SEQ_LEN,), generator=torch.Generator().manual_seed(seed))


def check_sequence(actual, model, tokens):
    expected = model(tokens)
    for pos, token in enumerate(tokens.tolist()):
        assert_close(actual.forward(token, pos), expected[pos], atol=1e-4)


@pytest.mark.parametrize("embed_dim,num_heads,num_kv_heads", HEAD_CONFIGS)
def test_logits(embed_dim, num_heads, num_kv_heads):
    actual, model = make_model(embed_dim=embed_dim, num_heads=num_heads, num_kv_heads=num_kv_heads)
    check_sequence(actual, model, random_tokens())


@pytest.mark.parametrize("module", [tl, tl.bfloat16_weights])
def test_llama3_rope_and_norm_eps(module):
    config, extra = make_config(embed_dim=128), dict(rope=reference.LLAMA3_ROPE, norm_eps=0.1)
    model = randomize(reference.Transformer(**config, **extra))
    weights = {name: weight.bfloat16().float() for name, weight in weights_of(model).items()}  # so that both types hold the same
    model.load_state_dict(weights)
    tl_config = tl.TransformerConfig(**config, rope=to_tl_rope(reference.LLAMA3_ROPE), norm_eps=0.1)
    actual, tokens = load(module.Transformer(tl_config), weights), random_tokens()
    expected = model.double()(tokens)
    assert_close(actual.forward(tokens, 0), expected, atol=1e-4)

    # the settings make a difference that this test would notice
    default = load(module.Transformer(tl.TransformerConfig(**config)), weights)
    assert abs(default.forward(tokens, 0).numpy() - expected.detach().numpy()).max() > 1e-2


@pytest.mark.parametrize("module", [tl, tl.bfloat16_weights])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("head_dim,qk_norm", [(None, True), (24, False), (24, True), (4, True)])
def test_head_dim_and_qk_norm(module, batch_size, head_dim, qk_norm):
    """As in Qwen3, where the heads together can be wider or narrower than embed_dim."""
    config = make_config(embed_dim=32, num_heads=4, num_kv_heads=2) | dict(head_dim=head_dim, qk_norm=qk_norm, norm_eps=1e-3)
    model = randomize(reference.Transformer(**config))
    weights = {name: weight.bfloat16().float() for name, weight in weights_of(model).items()}
    model.load_state_dict(weights)
    actual = load(module.Transformer(tl.TransformerConfig(**config)), weights)
    tokens = torch.stack([random_tokens(seed) for seed in range(batch_size)])
    expected = model.double()(tokens)
    cache = actual.make_cache(batch_size)
    assert_close(actual.forward(tokens[:, :30], 0, cache), expected[:, :30], atol=1e-4)
    for pos in range(30, SEQ_LEN):
        assert_close(actual.forward(tokens[:, pos : pos + 1], pos, cache), expected[:, pos : pos + 1], atol=1e-4)


def test_restarting_at_position_zero():
    actual, model = make_model()
    check_sequence(actual, model, random_tokens(seed=1))
    check_sequence(actual, model, random_tokens(seed=2))


def test_interleaved_sequences():
    """Two explicit caches and the model's own cache, all advancing through one model."""
    actual, model = make_model()
    sequences = [random_tokens(seed=s) for s in (1, 2, 3)]
    caches = [actual.make_cache(), actual.make_cache(), None]
    expected = [model(tokens) for tokens in sequences]
    for pos in range(SEQ_LEN):
        for tokens, cache, logits in zip(sequences, caches, expected):
            assert_close(actual.forward(int(tokens[pos]), pos, cache), logits[pos], atol=1e-4)


def test_branching_from_a_shared_prompt():
    actual, model = make_model()
    prompt, endings = random_tokens(seed=1)[:20], [random_tokens(seed=s)[:20] for s in (2, 3)]
    cache = actual.make_cache()
    for pos, token in enumerate(prompt.tolist()):
        actual.forward(token, pos, cache)
    branches = [cache.copy() for _ in endings]
    assert [branch.length for branch in branches] == [20, 20]
    expected = [model(torch.cat([prompt, ending])) for ending in endings]
    for pos in range(20):
        for ending, branch, logits in zip(endings, branches, expected):
            assert_close(actual.forward(int(ending[pos]), 20 + pos, branch), logits[20 + pos], atol=1e-4)


def test_cache_from_another_model():
    actual, _ = make_model()
    for other in [{"embed_dim": 32}, {"num_layers": 2}, {"seq_len": 10}]:
        config = {**make_config(), **other}
        model = load(tl.Transformer(tl.TransformerConfig(**config)), weights_of(reference.Transformer(**config)))
        with pytest.raises(ValueError, match="cache"):
            actual.forward(0, 0, model.make_cache())


def test_out_of_range():
    actual, _ = make_model()
    for token, pos in [(-1, 0), (VOCAB_SIZE, 0), (0, -1), (0, SEQ_LEN)]:
        with pytest.raises(IndexError):
            actual.forward(token, pos)


def test_skipping_positions():
    actual, _ = make_model()
    actual.forward(0, 0)
    with pytest.raises(ValueError, match="skips"):
        actual.forward(0, 2)


@pytest.mark.parametrize("change", [{"embed_dim": 0}, {"num_heads": 3}, {"num_kv_heads": 3}, {"embed_dim": 6}, {"seq_len": -1}, {"head_dim": 5}, {"head_dim": -2}, {"norm_eps": -1.0}, {"rope": tl.RopeConfig(theta=-1.0)}])
def test_invalid_config(change):
    with pytest.raises(ValueError):
        tl.TransformerConfig(**{**make_config(), **change})


def test_invalid_state_dict():
    config = make_config()
    weights = weights_of(reference.Transformer(**config))
    name = "layers.1.attention.wk.weight"

    def build(changed):
        return load(tl.Transformer(tl.TransformerConfig(**config)), changed)

    with pytest.raises(ValueError, match=name):
        build({k: v for k, v in weights.items() if k != name})
    with pytest.raises(ValueError, match=name):
        build({**weights, name: weights[name].T})
    with pytest.raises(ValueError, match="extra"):
        build({**weights, "extra": weights[name]})
    with pytest.raises(TypeError, match="float32"):
        build({**weights, name: weights[name].double()})


def test_tied_weights_and_mapping():
    """The output layer can share the embedding table, as many models do."""
    config = make_config()
    model = randomize(reference.Transformer(**config))
    model.output.weight = model.token_embedding_table.weight
    weights = weights_of(model)
    del weights["output.weight"]
    mapping = {"output.weight": "token_embedding_table.weight"}
    actual = load(tl.Transformer(tl.TransformerConfig(**config)), weights, weight_mapping=mapping)
    check_sequence(actual, model.double(), random_tokens())


def test_random_model_runs():
    model = tl.Transformer(tl.TransformerConfig(**make_config()))
    for pos, token in enumerate(random_tokens().tolist()):
        logits = torch.from_numpy(model.forward(token, pos).numpy())
        assert logits.shape == (VOCAB_SIZE,) and logits.isfinite().all()


@pytest.mark.parametrize("batch_size", [None, 1, 3])
@pytest.mark.parametrize("own_cache", [False, True])
def test_prompt_then_single_tokens(batch_size, own_cache):
    actual, model = make_model()
    tokens = torch.stack([random_tokens(seed=s) for s in range(batch_size or 1)])
    if batch_size is None:
        tokens = tokens[0]
    cache = None if own_cache else actual.make_cache(batch_size or 1)
    expected = model(tokens)
    assert_close(actual.forward(tokens[..., :30], 0, cache), expected[..., :30, :], atol=1e-4)
    for pos in range(30, SEQ_LEN):
        assert_close(actual.forward(tokens[..., pos : pos + 1], pos, cache), expected[..., pos : pos + 1, :], atol=1e-4)


def test_own_cache_switches_batch_size_only_at_start():
    actual, model = make_model()
    tokens = random_tokens()
    actual.forward(tokens[:4], 0)
    with pytest.raises(ValueError, match="batch size"):
        actual.forward(tokens[:4].view(2, 2), 4)
    batch = tokens[:8].view(2, 4)
    assert_close(actual.forward(batch, 0), model(batch), atol=1e-4)


def test_token_types():
    actual, _ = make_model()
    expected = actual.forward(3, 0).numpy()
    assert (actual.forward([3], 0).numpy() == expected).all()
    for tokens, error in [(1.0, TypeError), ([0.5], TypeError), ([], (TypeError, ValueError)), ([[[1]]], ValueError), ([1, VOCAB_SIZE], IndexError)]:
        with pytest.raises(error):
            actual.forward(tokens, 0)
    with pytest.raises(IndexError):
        actual.forward([1] * (SEQ_LEN + 1), 0)


WEIGHT_TYPES = [(tl.bfloat16_weights, torch.bfloat16), (tl.float16_weights, torch.float16)]


@pytest.mark.parametrize("module,dtype", WEIGHT_TYPES)
def test_weight_types(module, dtype):
    """Logits are those of PyTorch with the same rounded weights, and exactly those of a float32 model with them."""
    config = make_config(embed_dim=36)
    model = randomize(reference.Transformer(**config))
    weights = weights_of(model)
    rounded = {name: value.to(dtype).float() for name, value in weights.items()}
    model.load_state_dict(rounded)

    actual = load(module.Transformer(tl.TransformerConfig(**config)), weights)  # rounds the weights itself
    exact = load(tl.Transformer(tl.TransformerConfig(**config)), rounded)
    tokens = random_tokens()
    logits = actual(tokens, 0).numpy()
    assert (logits == exact(tokens, 0).numpy()).all()
    assert_close(actual(tokens, 0), model.double()(tokens), atol=1e-4)
    check_sequence(actual, model, tokens)


@pytest.mark.parametrize("module,dtype", WEIGHT_TYPES)
def test_weights_are_rounded_like_pytorch(module, dtype):
    weight = torch.randn(300, 100) * torch.logspace(-9, 6, 100)  # some are too small or too large for float16
    layer = load(module.Linear(100, 300), {"weight": weight})
    assert (layer.weight.numpy() == weight.to(dtype).float().numpy()).all()


def test_loading_float16_weights():
    weight = torch.randn(3, 4).half()
    for module in (tl, tl.bfloat16_weights, tl.float16_weights):
        layer = load(module.Linear(4, 3), {"weight": weight})
        expected = weight.bfloat16() if module is tl.bfloat16_weights else weight
        assert (layer.weight.numpy() == expected.float().numpy()).all()
