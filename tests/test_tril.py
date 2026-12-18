"""Tests for tril: upstream tests plus extended coverage of stride-carrying
shapes and the full diagonal range."""

import infini.ops
import pytest
import torch

from tests.utils import (
    Payload,
    empty_strided,
    get_stream,
    randn_strided,
)

_FLOAT_DTYPE_CASES = (
    (torch.float32, 1e-6, 1e-6),
    (torch.float16, 1e-3, 1e-3),
    (torch.bfloat16, 1e-2, 5e-3),
)

_SHAPES = (
    (13, 4),
    (13, 4, 4),
    (16, 5632),
    (4, 4, 5632),
)


_DIAGONAL_CASES = (0, 1, -2)


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("shape", _SHAPES + ((7, 7),))
@pytest.mark.parametrize("diagonal", _DIAGONAL_CASES)
@pytest.mark.parametrize("dtype, rtol, atol", _FLOAT_DTYPE_CASES)
def test_tril(shape, diagonal, dtype, device, rtol, atol):
    input = randn_strided(shape, None, dtype=dtype, device=device)
    out = empty_strided(shape, None, dtype=dtype, device=device)

    return Payload(
        lambda input, out: _tril(input, out, diagonal),
        lambda input, out: _torch_tril(input, out, diagonal),
        (input, out),
        {},
        rtol=rtol,
        atol=atol,
    )


def _tril(input, out, diagonal=0, **kwargs):
    infini.ops.tril(input, diagonal, out, stream=get_stream(input.device), **kwargs)

    return out


def _torch_tril(input, out, diagonal):
    out.copy_(torch.tril(input, diagonal))

    return out


# --- extended coverage: stride-carrying shapes and full diagonal range -----

_EXTRA_SHAPE_CASES = (
    ((8, 8), None, None),
    ((13, 17), None, None),
    ((4, 16, 16), None, None),
    ((2, 5, 9), None, None),
)

_EXTRA_DIAGONAL_CASES = (-2, -1, 0, 1, 2)


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("shape, input_strides, out_strides", _EXTRA_SHAPE_CASES)
@pytest.mark.parametrize("diagonal", _EXTRA_DIAGONAL_CASES)
@pytest.mark.parametrize("dtype, rtol, atol", _FLOAT_DTYPE_CASES)
def test_tril_extended(
    shape, input_strides, out_strides, diagonal, dtype, device, rtol, atol
):
    input = randn_strided(shape, input_strides, dtype=dtype, device=device)
    out = empty_strided(shape, out_strides, dtype=dtype, device=device)

    return Payload(
        lambda input, out: _tril(input, out, diagonal),
        lambda input, out: _torch_tril(input, out, diagonal),
        (input, out),
        {},
        rtol=rtol,
        atol=atol,
    )


@pytest.mark.smoke
@pytest.mark.parametrize("dtype, rtol, atol", _FLOAT_DTYPE_CASES)
def test_tril_repeated_calls_consistent(dtype, device, rtol, atol):
    # The per-geometry cached executor must stay correct across repeated
    # calls with fresh data (same geometry) and across changing geometries.
    stream = get_stream(device)
    torch.manual_seed(0)

    def check(input, diagonal, out):
        op = getattr(torch, "tril")
        infini.ops.tril(input, diagonal, out, stream=stream)
        torch.testing.assert_close(out, op(input, diagonal), rtol=rtol, atol=atol)

    for i in range(16):
        input = randn_strided((16, 16), None, dtype=dtype, device=device)
        out = empty_strided((16, 16), None, dtype=dtype, device=device)
        check(input, 0, out)

    for i in range(16):
        n = 3 + i % 7
        m = 3 + (i * 5) % 7
        input = randn_strided((n, m), None, dtype=dtype, device=device)
        out = empty_strided((n, m), None, dtype=dtype, device=device)
        check(input, i % 3 - 1, out)
