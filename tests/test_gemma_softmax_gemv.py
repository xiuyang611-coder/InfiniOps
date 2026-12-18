import pytest
import torch

import infini.ops

from tests.utils import empty_strided, get_stream, randn_strided


_SHAPE_CASES = (
    # (num_heads, kv_heads, value_dim, kv_len, cache_len)
    (16, 8, 240, 97, 128),
    (16, 1, 512, 128, 160),
    (8, 4, 64, 5, 8),
    (2, 1, 32, 1, 8),
)

_DTYPE_CASES = (
    (torch.float32, 1e-4, 1e-4),
    (torch.float16, 2e-3, 2e-3),
    (torch.bfloat16, 1.5e-2, 1.5e-2),
)

_VEC_CASES = (1, 2)


def _reference(scores, v, num_heads, kv_heads, value_dim, kv_len):
    """float64 reference: row softmax -> GQA-weighted V row sum."""
    sc = scores.detach().to("cpu", torch.float64)
    vf = v.detach().to("cpu", torch.float64)
    group = num_heads // kv_heads
    p = torch.softmax(sc, dim=-1)
    out = torch.empty((num_heads, value_dim), dtype=torch.float64)
    for h in range(num_heads):
        out[h] = p[h] @ vf[h // group]
    return out


@pytest.mark.parametrize("case", _SHAPE_CASES)
@pytest.mark.parametrize(("dtype", "rtol", "atol"), _DTYPE_CASES)
@pytest.mark.parametrize("vec", _VEC_CASES)
def test_gemma_softmax_gemv(case, dtype, rtol, atol, vec, device, implementation_index):
    num_heads, kv_heads, value_dim, kv_len, cache_len = case
    offset = 3

    scores = randn_strided((num_heads, kv_len), None, dtype=dtype, device=device) * 4.0
    v_full = randn_strided(
        (kv_heads, cache_len, value_dim), None, dtype=dtype, device=device
    )
    v = v_full[:, offset : offset + kv_len, :]
    out = empty_strided((num_heads, value_dim), None, dtype=dtype, device=device)

    infini.ops.gemma_softmax_gemv(
        scores,
        v,
        vec,
        out,
        stream=get_stream(scores.device),
        implementation_index=implementation_index,
    )

    ref = _reference(scores, v, num_heads, kv_heads, value_dim, kv_len)
    torch.testing.assert_close(
        out.detach().to("cpu"), ref.to(dtype), rtol=rtol, atol=atol
    )
