#ifndef INFINI_OPS_CUDA_GELUTANH_AND_MUL_KERNEL_CUH_
#define INFINI_OPS_CUDA_GELUTANH_AND_MUL_KERNEL_CUH_

#include <cmath>
#include <cstddef>
#include <type_traits>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

namespace {

// Same approximation and precision path as `gelutanh_infinilm` (Gelu op with
// approximation="tanh"): fp32 math, rounded back to T.
template <Device::Type kDev, typename T>
__device__ __forceinline__ T GeluTanhApproxAndMul(T gate, T up) {
  if constexpr (std::is_same_v<T, double>) {
    const double v = gate;
    const double inner = 0.7978845608028654 * (v + 0.044715 * v * v * v);
    const double y = 0.5 * v * (1.0 + tanh(inner));
    return y * up;
  } else {
    const float v = Caster<kDev>::template Cast<float>(gate);
    const float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    const float y = 0.5f * v * (1.0f + tanhf(inner));
    const T rounded = Caster<kDev>::template Cast<T>(y);
    return Caster<kDev>::template Cast<T>(
        __fmul_rn(Caster<kDev>::template Cast<float>(rounded),
                  Caster<kDev>::template Cast<float>(up)));
  }
}

}  // namespace

template <Device::Type kDev, typename T, unsigned int BLOCK_SIZE>
__global__ void GelutanhAndMulKernel(
    T* __restrict__ out, const T* __restrict__ input,
    const size_t* __restrict__ out_shape,
    const size_t* __restrict__ input_shape,
    const ptrdiff_t* __restrict__ out_strides,
    const ptrdiff_t* __restrict__ input_strides, size_t output_size,
    size_t ndim, size_t hidden_size, bool out_contiguous,
    bool input_contiguous) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

  if (idx < output_size) {
    size_t out_idx =
        out_contiguous ? idx : IndexToOffset(idx, ndim, out_shape, out_strides);

    const size_t row = idx / hidden_size;
    const size_t column = idx % hidden_size;
    const size_t gate_logical_idx = row * 2 * hidden_size + column;
    const size_t up_logical_idx = gate_logical_idx + hidden_size;
    const size_t gate_idx =
        input_contiguous
            ? gate_logical_idx
            : IndexToOffset(gate_logical_idx, ndim, input_shape, input_strides);
    const size_t up_idx =
        input_contiguous
            ? up_logical_idx
            : IndexToOffset(up_logical_idx, ndim, input_shape, input_strides);

    out[out_idx] = GeluTanhApproxAndMul<kDev>(input[gate_idx], input[up_idx]);
  }
}

}  // namespace infini::ops

#endif
