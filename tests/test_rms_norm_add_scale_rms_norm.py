import pytest
import torch

import infini.ops

from tests.utils import empty_strided, get_stream, randn_strided


_SHAPE_CASES = (
    (1, 256),
    (4, 1024),
    (64, 3840),
    (2, 3, 128),
)

_DTYPE_CASES = (
    (torch.float32, 1e-4, 1e-4),
    (torch.float16, 2e-3, 2e-3),
    (torch.bfloat16, 1.5e-2, 1.5e-2),
)

_EPS = 1e-6
_SCALARS = (1.234567, -0.5)


@pytest.mark.parametrize("scalar", _SCALARS)
@pytest.mark.parametrize("shape", _SHAPE_CASES)
@pytest.mark.parametrize(("dtype", "rtol", "atol"), _DTYPE_CASES)
def test_rms_norm_add_scale_rms_norm(
    shape, scalar, dtype, rtol, atol, device, implementation_index
):
    dim = shape[-1]
    x = randn_strided(shape, None, dtype=dtype, device=device)
    residual = randn_strided(shape, None, dtype=dtype, device=device)
    w1 = randn_strided((dim,), None, dtype=dtype, device=device)
    w2 = randn_strided((dim,), None, dtype=dtype, device=device)
    out_scaled = empty_strided(shape, None, dtype=dtype, device=device)
    out_norm = empty_strided(shape, None, dtype=dtype, device=device)

    infini.ops.rms_norm_add_scale_rms_norm(
        x,
        residual,
        w1,
        w2,
        _EPS,
        scalar,
        out_scaled,
        out_norm,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
    )

    xf = x.detach().to("cpu", torch.float64)
    rf = residual.detach().to("cpu", torch.float64)
    w1f = w1.detach().to("cpu", torch.float64)
    w2f = w2.detach().to("cpu", torch.float64)
    rms = torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) / dim + _EPS)
    n = (xf * w1f) * rms
    s = rf + n
    y = (s * scalar).to(dtype)
    yf = y.to(torch.float64)
    rms2 = torch.rsqrt((yf * yf).sum(dim=-1, keepdim=True) / dim + _EPS)
    z = ((yf * w2f) * rms2).to(dtype)
    torch.testing.assert_close(out_scaled.detach().to("cpu"), y, rtol=rtol, atol=atol)
    torch.testing.assert_close(out_norm.detach().to("cpu"), z, rtol=rtol, atol=atol)
