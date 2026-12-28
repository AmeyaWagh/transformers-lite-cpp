import numpy as np
import torch

import transformers_lite as tl

# (embed_dim, num_heads, num_kv_heads). Head dimensions fall on both sides of the 16-wide AVX-512 vectors,
# and the heads cover full, grouped and multi-query attention.
HEAD_CONFIGS = [(8, 2, 2), (32, 2, 2), (36, 2, 1), (64, 4, 2), (48, 8, 1), (16, 1, 1)]


def randn(*shape, seed=0):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed))


def to_tl(tensor):
    return tl.Tensor(tensor.detach().numpy())


def randomize(module, seed=0):
    """Give every weight random values (norm weights default to ones, which would hide bugs)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            if param.ndim == 1:
                param.uniform_(0.5, 1.5, generator=generator)
            else:
                param.normal_(0, param.shape[-1] ** -0.5, generator=generator)
    return module


def weights_of(module):
    """The module's float32 weights; call before converting the module to float64."""
    return {name: value.clone() for name, value in module.state_dict().items()}


def assert_close(actual, expected, atol, rtol=0.0):
    np.testing.assert_allclose(actual.numpy(), expected.detach().numpy(), atol=atol, rtol=rtol)


def load(layer, weights, **kwargs):
    """Load weights into a transformers_lite layer and return the layer."""
    layer.load_state_dict(weights, **kwargs)
    return layer


def to_tl_rope(rope):
    """RopeConfig from None or a dict like reference.LLAMA3_ROPE."""
    rope = dict(rope or {})
    if rope.get("scaling"):
        rope["scaling"] = tl.RopeScaling(**rope["scaling"])
    return tl.RopeConfig(**rope)
