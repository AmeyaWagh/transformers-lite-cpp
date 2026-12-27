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
