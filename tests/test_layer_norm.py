import infini.ops
import pytest
import torch

from tests.utils import Payload, empty_strided, get_stream, randn_strided

_SHAPE_CASES = (
    ((13, 4), None, None),
    ((13, 4), (10, 1), (10, 1)),
    ((4, 4, 5632), None, None),
)

_FLOAT_DTYPE_CASES = (
    (torch.float32, 1e-5, 1e-6),
    (torch.float16, 1e-3, 1e-3),
    (torch.bfloat16, 1e-2, 5e-3),
)

_BIAS_CASES = (False, True)
_EPS_CASES = (1e-5, 1e-6)


@pytest.mark.auto_act_and_assert
@pytest.mark.parametrize("shape, input_strides, out_strides", _SHAPE_CASES)
@pytest.mark.parametrize("with_bias", _BIAS_CASES)
@pytest.mark.parametrize("eps", _EPS_CASES)
@pytest.mark.parametrize(("dtype", "rtol", "atol"), _FLOAT_DTYPE_CASES)
def test_layer_norm(
    shape,
    input_strides,
    out_strides,
    with_bias,
    eps,
    dtype,
    device,
    implementation_index,
    rtol,
    atol,
):
    input = randn_strided(shape, input_strides, dtype=dtype, device=device)
    out = empty_strided(shape, out_strides, dtype=dtype, device=device)
    normalized_shape = (shape[-1],)
    weight = torch.randn(normalized_shape, dtype=dtype, device=device)
    bias = (
        torch.randn(normalized_shape, dtype=dtype, device=device) if with_bias else None
    )

    return Payload(
        lambda *args: _layer_norm(*args, implementation_index=implementation_index),
        _torch_layer_norm,
        (input, weight, bias, eps, out),
        {},
        rtol=rtol,
        atol=atol,
    )


def _layer_norm(input, weight, bias, eps, out, *, implementation_index=0):
    infini.ops.layer_norm(
        input,
        weight,
        bias,
        eps,
        out,
        stream=get_stream(input.device),
        implementation_index=implementation_index,
    )

    return out


def _torch_layer_norm(input, weight, bias, eps, out):
    out.copy_(
        torch.nn.functional.layer_norm(input, (input.shape[-1],), weight, bias, eps)
    )

    return out
