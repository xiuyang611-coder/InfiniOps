import pytest
import torch

import infini.ops

from tests.utils import empty_strided, get_stream, randn_strided


_SHAPE_CASES = (
    # (num_heads, kv_heads, head_dim)
    (16, 8, 240),
    (16, 1, 512),
    (8, 4, 64),
    (2, 1, 128),
)

_DTYPE_CASES = (
    (torch.float32, 1e-4, 1e-4),
    (torch.float16, 2e-3, 2e-3),
    (torch.bfloat16, 1.5e-2, 1.5e-2),
)


def _reference(q, k, v, qw, kw, cos_row, sin_row, eps):
    """float64 reference: RMSNorm -> RoPE (GPT_NEOX half-split, scale-free v)."""
    head_dim = q.shape[-1]
    half = head_dim // 2

    def rms(x, w):
        xf = x.detach().to("cpu", torch.float64)
        wf = w.detach().to("cpu", torch.float64).reshape(-1)
        r = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
        return (xf * wf) * r

    def rope(x):
        x0 = x[..., :half]
        x1 = x[..., half:]
        c = cos_row.detach().to("cpu", torch.float64).reshape(-1)
        s = sin_row.detach().to("cpu", torch.float64).reshape(-1)
        return torch.cat([x0 * c - x1 * s, x1 * c + x0 * s], dim=-1)

    ones = torch.ones(q.shape[-1], dtype=torch.float64)
    return rope(rms(q, qw)), rope(rms(k, kw)), rms(v, ones)


@pytest.mark.parametrize("case", _SHAPE_CASES)
@pytest.mark.parametrize(("dtype", "rtol", "atol"), _DTYPE_CASES)
def test_gemma_qkv_post(case, dtype, rtol, atol, device, implementation_index):
    heads, kv_heads, head_dim = case
    max_seq = 64
    pos_value = 37
    cache_len = 64
    eps = 1e-6

    q = randn_strided((heads, head_dim), None, dtype=dtype, device=device)
    k = randn_strided((kv_heads, head_dim), None, dtype=dtype, device=device)
    v = randn_strided((kv_heads, head_dim), None, dtype=dtype, device=device)
    qw = randn_strided((head_dim,), None, dtype=dtype, device=device)
    kw = randn_strided((head_dim,), None, dtype=dtype, device=device)
    packed = randn_strided((max_seq, head_dim), None, dtype=dtype, device=device)
    pos = torch.full((1,), pos_value, dtype=torch.int64, device=device)
    k_cache_full = torch.zeros(
        (1, kv_heads, cache_len, head_dim), dtype=dtype, device=device
    )
    v_cache_full = torch.zeros(
        (1, kv_heads, cache_len, head_dim), dtype=dtype, device=device
    )
    k_cache = k_cache_full[:, :, pos_value : pos_value + 1, :]
    v_cache = v_cache_full[:, :, pos_value : pos_value + 1, :]
    out = empty_strided((heads, head_dim), None, dtype=dtype, device=device)

    infini.ops.gemma_qkv_post(
        q,
        k,
        v,
        qw,
        kw,
        packed[:, : head_dim // 2],
        packed[:, head_dim // 2 :],
        pos,
        k_cache,
        v_cache,
        eps,
        out,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    rq, rk, rv = _reference(
        q,
        k,
        v,
        qw,
        kw,
        packed[pos_value, : head_dim // 2],
        packed[pos_value, head_dim // 2 :],
        eps,
    )
    torch.testing.assert_close(
        out.detach().to("cpu"), rq.to(dtype), rtol=rtol, atol=atol
    )
    torch.testing.assert_close(
        k_cache_full[0, :, pos_value, :].detach().to("cpu"),
        rk.to(dtype),
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(
        v_cache_full[0, :, pos_value, :].detach().to("cpu"),
        rv.to(dtype),
        rtol=rtol,
        atol=atol,
    )
    keep = torch.ones(cache_len, dtype=torch.bool, device=device)
    keep[pos_value] = False
    assert bool((k_cache_full[0, :, keep, :] == 0).all().item())
    assert bool((v_cache_full[0, :, keep, :] == 0).all().item())


@pytest.mark.parametrize(
    "case",
    (
        (16, 8, 256),
        (16, 8, 512),
    ),
)
@pytest.mark.parametrize(("dtype", "rtol", "atol"), _DTYPE_CASES)
def test_gemma_qkv_post_ring_slot(
    case, dtype, rtol, atol, device, implementation_index
):
    heads, kv_heads, head_dim = case
    max_seq = 64
    cache_cap = 16
    pos_value = 37
    slot = pos_value % cache_cap
    eps = 1e-6

    q = randn_strided((heads, head_dim), None, dtype=dtype, device=device)
    k = randn_strided((kv_heads, head_dim), None, dtype=dtype, device=device)
    v = randn_strided((kv_heads, head_dim), None, dtype=dtype, device=device)
    qw = randn_strided((head_dim,), None, dtype=dtype, device=device)
    kw = randn_strided((head_dim,), None, dtype=dtype, device=device)
    packed = randn_strided((max_seq, head_dim), None, dtype=dtype, device=device)
    pos = torch.full((1,), pos_value, dtype=torch.int64, device=device)
    k_cache_full = torch.zeros(
        (1, kv_heads, cache_cap, head_dim), dtype=dtype, device=device
    )
    v_cache_full = torch.zeros(
        (1, kv_heads, cache_cap, head_dim), dtype=dtype, device=device
    )
    out = empty_strided((heads, head_dim), None, dtype=dtype, device=device)

    infini.ops.gemma_qkv_post(
        q,
        k,
        v,
        qw,
        kw,
        packed[:, : head_dim // 2],
        packed[:, head_dim // 2 :],
        pos,
        k_cache_full,
        v_cache_full,
        eps,
        out,
        stream=get_stream(q.device),
        implementation_index=implementation_index,
    )

    rq, rk, rv = _reference(
        q,
        k,
        v,
        qw,
        kw,
        packed[pos_value, : head_dim // 2],
        packed[pos_value, head_dim // 2 :],
        eps,
    )
    torch.testing.assert_close(
        out.detach().to("cpu"), rq.to(dtype), rtol=rtol, atol=atol
    )
    torch.testing.assert_close(
        k_cache_full[0, :, slot, :].detach().to("cpu"),
        rk.to(dtype),
        rtol=rtol,
        atol=atol,
    )
    torch.testing.assert_close(
        v_cache_full[0, :, slot, :].detach().to("cpu"),
        rv.to(dtype),
        rtol=rtol,
        atol=atol,
    )
    keep = torch.ones(cache_cap, dtype=torch.bool, device=device)
    keep[slot] = False
    assert bool((k_cache_full[0, :, keep, :] == 0).all().item())
    assert bool((v_cache_full[0, :, keep, :] == 0).all().item())
