import pytest
import torch

import infini.ops

from tests.utils import empty_strided, get_stream, randn_strided


_SHAPE_CASES = (
    (1, 64),
    (4, 256),
    (8, 1024),
    (2, 8, 128),
)

_DTYPE_CASES = (
    (torch.float32, 1e-4, 1e-4),
    (torch.float16, 2e-3, 2e-3),
    (torch.bfloat16, 1.5e-2, 1.5e-2),
)


@pytest.mark.parametrize("shape", _SHAPE_CASES)
@pytest.mark.parametrize(("dtype", "rtol", "atol"), _DTYPE_CASES)
def test_gelutanh_and_mul(shape, dtype, rtol, atol, device, implementation_index):
    hidden = shape[-1] * 2
    packed_shape = shape[:-1] + (hidden,)
    out_shape = shape

    x = randn_strided(packed_shape, None, dtype=dtype, device=device)
    out = empty_strided(out_shape, None, dtype=dtype, device=device)

    infini.ops.gelutanh_and_mul(
        x,
        out,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
    )

    half = hidden // 2
    xf = x.detach().to("cpu", torch.float64)
    gate, up = xf[..., :half], xf[..., half:]
    gelu = (
        0.5
        * gate
        * (1.0 + torch.tanh(0.7978845608028654 * (gate + 0.044715 * gate**3)))
    )
    boost = gelu * up
    torch.testing.assert_close(
        out.detach().to("cpu"), boost.to(dtype), rtol=rtol, atol=atol
    )
