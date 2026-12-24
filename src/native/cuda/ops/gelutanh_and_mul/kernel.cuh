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

#if defined(INFINI_OPS_MARS_CASTER__H_) || defined(INFINI_OPS_NVIDIA_CASTER__H_)
template <Device::Type kDev, typename Bf16T, typename Bf162T>
__global__ void GelutanhAndMulBf16U4Kernel(uint4* __restrict__ out,
                                           const uint4* __restrict__ input,
                                           size_t output_size8,
                                           size_t hidden_size8) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= output_size8) return;

  const size_t row = idx / hidden_size8;
  const size_t col = idx % hidden_size8;
  const size_t gate_idx = row * 2 * hidden_size8 + col;
  const uint4 gate_u4 = input[gate_idx];
  const uint4 up_u4 = input[gate_idx + hidden_size8];
  const Bf162T* gb = reinterpret_cast<const Bf162T*>(&gate_u4);
  const Bf162T* ub = reinterpret_cast<const Bf162T*>(&up_u4);

  uint4 out_u4;
  Bf162T* ob = reinterpret_cast<Bf162T*>(&out_u4);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float2 gf = __bfloat1622float2(gb[j]);
    const float2 uf = __bfloat1622float2(ub[j]);
    const float ix =
        0.7978845608028654f * (gf.x + 0.044715f * gf.x * gf.x * gf.x);
    const float iy =
        0.7978845608028654f * (gf.y + 0.044715f * gf.y * gf.y * gf.y);
    const Bf16T rx =
        Caster<kDev>::template Cast<Bf16T>(0.5f * gf.x * (1.0f + tanhf(ix)));
    const Bf16T ry =
        Caster<kDev>::template Cast<Bf16T>(0.5f * gf.y * (1.0f + tanhf(iy)));
    const Bf16T ox = Caster<kDev>::template Cast<Bf16T>(
        __fmul_rn(Caster<kDev>::template Cast<float>(rx), uf.x));
    const Bf16T oy = Caster<kDev>::template Cast<Bf16T>(
        __fmul_rn(Caster<kDev>::template Cast<float>(ry), uf.y));
    ob[j] = __halves2bfloat162(ox, oy);
  }
  out[idx] = out_u4;
}
#endif

}  // namespace infini::ops

#endif
