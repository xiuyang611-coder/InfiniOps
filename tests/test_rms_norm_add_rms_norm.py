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


def _rms(xf, wf, eps):
    dim = xf.shape[-1]
    r = torch.rsqrt((xf * xf).sum(dim=-1, keepdim=True) / dim + eps)
    return (xf * wf) * r


@pytest.mark.parametrize("shape", _SHAPE_CASES)
@pytest.mark.parametrize(("dtype", "rtol", "atol"), _DTYPE_CASES)
def test_rms_norm_add_rms_norm(shape, dtype, rtol, atol, device, implementation_index):
    dim = shape[-1]
    x = randn_strided(shape, None, dtype=dtype, device=device)
    residual = randn_strided(shape, None, dtype=dtype, device=device)
    w1 = randn_strided((dim,), None, dtype=dtype, device=device)
    w2 = randn_strided((dim,), None, dtype=dtype, device=device)
    out_sum = empty_strided(shape, None, dtype=dtype, device=device)
    out_norm = empty_strided(shape, None, dtype=dtype, device=device)

    infini.ops.rms_norm_add_rms_norm(
        x,
        residual,
        w1,
        w2,
        _EPS,
        out_sum,
        out_norm,
        stream=get_stream(x.device),
        implementation_index=implementation_index,
    )

    xf = x.detach().to("cpu", torch.float64)
    rf = residual.detach().to("cpu", torch.float64)
    n = _rms(xf, w1.detach().to("cpu", torch.float64), _EPS)
    s = rf + n
    z = _rms(s, w2.detach().to("cpu", torch.float64), _EPS)
    torch.testing.assert_close(
        out_sum.detach().to("cpu"), s.to(dtype), rtol=rtol, atol=atol
    )
    torch.testing.assert_close(
        out_norm.detach().to("cpu"), z.to(dtype), rtol=rtol, atol=atol
    )
