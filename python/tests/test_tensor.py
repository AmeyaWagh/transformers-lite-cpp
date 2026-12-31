import gc

import numpy as np
import pytest

import transformers_lite as tl


@pytest.mark.parametrize("shape", [(), (1,), (17,), (3, 4), (2, 3, 5), (2, 1, 3, 4)])
def test_round_trip(shape):
    expected = np.random.default_rng(0).standard_normal(shape).astype(np.float32)
    expected = np.asarray(expected)
    tensor = tl.Tensor(expected)

    assert tensor.shape == shape
    assert tensor.ndim == len(shape)
    assert tensor.size == expected.size
    assert tensor.numel() == expected.size
    assert tensor.numpy().dtype == np.float32
    np.testing.assert_array_equal(tensor.numpy(), expected)


@pytest.mark.parametrize("layout", [lambda a: a.T, lambda a: a[:, ::2], lambda a: a[::-1], np.asfortranarray])
def test_non_contiguous_input(layout):
    array = layout(np.arange(12, dtype=np.float32).reshape(3, 4))
    np.testing.assert_array_equal(tl.Tensor(array).numpy(), array)


def test_input_is_copied():
    array = np.ones(3, dtype=np.float32)
    tensor = tl.Tensor(array)
    array[0] = 5
    np.testing.assert_array_equal(tensor.numpy(), [1, 1, 1])


def test_numpy_shares_memory():
    tensor = tl.Tensor(np.zeros(3, dtype=np.float32))
    tensor.numpy()[1] = 7
    np.testing.assert_array_equal(tensor.numpy(), [0, 7, 0])


def test_numpy_view_keeps_tensor_alive():
    view = tl.Tensor(np.arange(10_000, dtype=np.float32)).numpy()
    gc.collect()
    np.testing.assert_array_equal(view, np.arange(10_000, dtype=np.float32))


@pytest.mark.parametrize("method", ["copy", "clone"])
def test_copy_is_independent(method):
    tensor = tl.Tensor(np.zeros(3, dtype=np.float32))
    copy = getattr(tensor, method)()
    tensor.numpy()[0] = 1
    np.testing.assert_array_equal(copy.numpy(), [0, 0, 0])


@pytest.mark.parametrize("dtype", [np.float64, np.int32, np.float16])
def test_rejects_other_dtypes(dtype):
    with pytest.raises(TypeError, match="float32"):
        tl.Tensor(np.ones(3, dtype=dtype))


@pytest.mark.parametrize("shape", [(0,), (3, 0), (0, 3)])
def test_rejects_empty_arrays(shape):
    with pytest.raises(ValueError, match="empty"):
        tl.Tensor(np.zeros(shape, dtype=np.float32))


def test_repr():
    assert repr(tl.Tensor(np.zeros((2, 3), dtype=np.float32))) == "Tensor(shape=[2, 3], dtype=float32)"


def test_torch_round_trip():
    torch = pytest.importorskip("torch")
    expected = torch.randn(4, 5, generator=torch.Generator().manual_seed(0))
    tensor = tl.Tensor(expected.numpy())
    assert torch.equal(torch.from_numpy(tensor.numpy()), expected)


VIEWS = [
    lambda x: x.transpose(0, 1),
    lambda x: x.transpose(-1, 0),
    lambda x: x.narrow(1, 1, 2),
    lambda x: x.narrow(-1, 2, 3),
    lambda x: x.transpose(0, 1).narrow(1, 0, 1).transpose(1, 2),
    lambda x: x.view(6, 5),
    lambda x: x.view(2, 15).transpose(0, 1),
    lambda x: x.view(6, 5).transpose(0, 1).unflatten(-1, (2, 3)),
    lambda x: x.flatten(1),
    lambda x: x.transpose(0, 1).flatten(-1),
]


@pytest.mark.parametrize("make_view", VIEWS)
def test_views_match_torch(make_view):
    torch = pytest.importorskip("torch")
    source = torch.arange(30, dtype=torch.float32).view(2, 3, 5)
    expected = make_view(source.clone())
    tensor = tl.Tensor(source.numpy())
    view = make_view(tensor)

    assert view.shape == tuple(expected.shape)
    assert view.is_contiguous() == expected.is_contiguous()
    np.testing.assert_array_equal(view.numpy(), expected.numpy())
    packed = view.contiguous()
    assert packed.is_contiguous()
    np.testing.assert_array_equal(packed.numpy(), expected.numpy())

    assert np.shares_memory(view.numpy(), tensor.numpy())
    assert not np.shares_memory(packed.numpy(), tensor.numpy())


def test_view_keeps_original_alive():
    view = tl.Tensor(np.arange(10_000, dtype=np.float32).reshape(100, 100)).transpose(0, 1).narrow(0, 5, 3)
    gc.collect()
    np.testing.assert_array_equal(view.numpy(), np.arange(10_000, dtype=np.float32).reshape(100, 100).T[5:8])


@pytest.mark.parametrize(
    "call,error",
    [
        (lambda t: t.transpose(0, 2), IndexError),
        (lambda t: t.transpose(-3, 0), IndexError),
        (lambda t: t.narrow(0, 1, 2), IndexError),
        (lambda t: t.narrow(0, -1, 1), ValueError),
        (lambda t: t.narrow(0, 0, 0), ValueError),
        (lambda t: t.view(5), ValueError),
        (lambda t: t.view(-1), ValueError),
        (lambda t: t.transpose(0, 1).view(6), ValueError),
    ],
)
def test_invalid_views(call, error):
    with pytest.raises(error):
        call(tl.Tensor(np.zeros((2, 3), dtype=np.float32)))
