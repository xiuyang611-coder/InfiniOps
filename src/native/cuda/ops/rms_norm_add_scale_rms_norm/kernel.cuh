#ifndef INFINI_OPS_CUDA_RMS_NORM_ADD_SCALE_RMS_NORM_KERNEL_CUH_
#define INFINI_OPS_CUDA_RMS_NORM_ADD_SCALE_RMS_NORM_KERNEL_CUH_

#include <cstddef>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

namespace {

template <int kBlock, Device::Type kDev, typename T>
__device__ __forceinline__ float BlockSumChained(float value, float* scratch) {
  scratch[threadIdx.x] = value;
  __syncthreads();
  for (int s = kBlock >> 1; s > 0; s >>= 1) {
    if (threadIdx.x < s) scratch[threadIdx.x] += scratch[threadIdx.x + s];
    __syncthreads();
  }
  // All threads must read the result before a later stage reuses `scratch`;
  // without this barrier the reuse below is a shared-memory race.
  const float result = scratch[0];
  __syncthreads();
  return result;
}

}  // namespace

// One block per token row; four stages, each rounding back to T exactly like
// the standalone kernels (equivalent up to reduction-order ULPs).
template <int kBlock, Device::Type kDev, typename T>
__global__ void RmsNormAddScaleRmsNormKernel(T* __restrict__ out_scaled,
                                             T* __restrict__ out_norm,
                                             const T* __restrict__ input,
                                             const T* __restrict__ residual,
                                             const T* __restrict__ weight1,
                                             const T* __restrict__ weight2,
                                             int dim, float eps, float scalar) {
  __shared__ float scratch[kBlock];
  const long row = blockIdx.x;
  const T* xrow = input + row * dim;
  const T* rrow = residual + row * dim;
  T* yrow = out_scaled + row * dim;
  T* zrow = out_norm + row * dim;

  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += kBlock) {
    const float v = Caster<kDev>::template Cast<float>(xrow[i]);
    ss += v * v;
  }
  const float rms = rsqrtf(BlockSumChained<kBlock, kDev, T>(ss, scratch) /
                               static_cast<float>(dim) +
                           eps);

  float ss2 = 0.0f;
  for (int i = threadIdx.x; i < dim; i += kBlock) {
    const float v = Caster<kDev>::template Cast<float>(xrow[i]);
    const float w1v = Caster<kDev>::template Cast<float>(weight1[i]);
    const T n = Caster<kDev>::template Cast<T>((v * w1v) * rms);
    const float s = Caster<kDev>::template Cast<float>(rrow[i]) +
                    Caster<kDev>::template Cast<float>(n);
    const T st = Caster<kDev>::template Cast<T>(s);
    const T y = Caster<kDev>::template Cast<T>(
        __fmul_rn(Caster<kDev>::template Cast<float>(st), scalar));
    yrow[i] = y;
    const float yf = Caster<kDev>::template Cast<float>(y);
    ss2 += yf * yf;
  }
  const float rms2 = rsqrtf(BlockSumChained<kBlock, kDev, T>(ss2, scratch) /
                                static_cast<float>(dim) +
                            eps);

  for (int i = threadIdx.x; i < dim; i += kBlock) {
    const float yf = Caster<kDev>::template Cast<float>(yrow[i]);
    const float w2v = Caster<kDev>::template Cast<float>(weight2[i]);
    zrow[i] = Caster<kDev>::template Cast<T>((yf * w2v) * rms2);
  }
}

#if defined(INFINI_OPS_MARS_CASTER__H_)
__device__ __forceinline__ float RmsAddScaleWaveSum64(float v) {
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) {
    v += __shfl_down_sync(0xffffffffffffffffULL, v, off, 64);
  }
  return v;
}

template <int kBlock>
__global__ void RmsNormAddScaleRmsNormWaveMarsBf16(
    __hpcc_bfloat16* __restrict__ out_scaled,
    __hpcc_bfloat16* __restrict__ out_norm,
    const __hpcc_bfloat16* __restrict__ input,
    const __hpcc_bfloat16* __restrict__ residual,
    const __hpcc_bfloat16* __restrict__ weight1,
    const __hpcc_bfloat16* __restrict__ weight2, int dim, float eps,
    float scalar) {
  constexpr int kWaves = kBlock / 64;
  __shared__ float red[kWaves];
  const int tid = threadIdx.x;
  const int lane = tid & 63;
  const int wave = tid >> 6;
  const int dim8 = dim >> 3;
  const long row = blockIdx.x;
  const uint4* xv = reinterpret_cast<const uint4*>(input + row * dim);
  const uint4* rv = reinterpret_cast<const uint4*>(residual + row * dim);
  const uint4* w1v = reinterpret_cast<const uint4*>(weight1);
  const uint4* w2v = reinterpret_cast<const uint4*>(weight2);
  uint4* yv = reinterpret_cast<uint4*>(out_scaled + row * dim);
  uint4* zv = reinterpret_cast<uint4*>(out_norm + row * dim);

  uint4 xreg{};
  float ss = 0.0f;
  if (tid < dim8) {
    xreg = xv[tid];
    const __hpcc_bfloat162* b = reinterpret_cast<const __hpcc_bfloat162*>(&xreg);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(b[j]);
      ss += f.x * f.x + f.y * f.y;
    }
  }
  ss = RmsAddScaleWaveSum64(ss);
  if (lane == 0) red[wave] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int i = 0; i < kWaves; ++i) tot += red[i];
  const float rms = rsqrtf(tot / static_cast<float>(dim) + eps);

  uint4 yreg{};
  float ss2 = 0.0f;
  if (tid < dim8) {
    const uint4 rreg = rv[tid];
    const uint4 wreg = w1v[tid];
    const __hpcc_bfloat162* xb =
        reinterpret_cast<const __hpcc_bfloat162*>(&xreg);
    const __hpcc_bfloat162* rb =
        reinterpret_cast<const __hpcc_bfloat162*>(&rreg);
    const __hpcc_bfloat162* wb =
        reinterpret_cast<const __hpcc_bfloat162*>(&wreg);
    __hpcc_bfloat162* yb = reinterpret_cast<__hpcc_bfloat162*>(&yreg);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(xb[j]);
      const float2 rf = __bfloat1622float2(rb[j]);
      const float2 wf = __bfloat1622float2(wb[j]);
      const __hpcc_bfloat16 n0 = __float2bfloat16((xf.x * wf.x) * rms);
      const __hpcc_bfloat16 n1 = __float2bfloat16((xf.y * wf.y) * rms);
      const __hpcc_bfloat16 s0 =
          __float2bfloat16(rf.x + __bfloat162float(n0));
      const __hpcc_bfloat16 s1 =
          __float2bfloat16(rf.y + __bfloat162float(n1));
      const __hpcc_bfloat16 y0 =
          __float2bfloat16(__fmul_rn(__bfloat162float(s0), scalar));
      const __hpcc_bfloat16 y1 =
          __float2bfloat16(__fmul_rn(__bfloat162float(s1), scalar));
      yb[j] = __halves2bfloat162(y0, y1);
      const float f0 = __bfloat162float(y0);
      const float f1 = __bfloat162float(y1);
      ss2 += f0 * f0 + f1 * f1;
    }
    yv[tid] = yreg;
  }
  ss2 = RmsAddScaleWaveSum64(ss2);
  __syncthreads();
  if (lane == 0) red[wave] = ss2;
  __syncthreads();
  tot = 0.0f;
#pragma unroll
  for (int i = 0; i < kWaves; ++i) tot += red[i];
  const float rms2 = rsqrtf(tot / static_cast<float>(dim) + eps);

  if (tid < dim8) {
    const uint4 wreg = w2v[tid];
    uint4 zreg;
    const __hpcc_bfloat162* yb =
        reinterpret_cast<const __hpcc_bfloat162*>(&yreg);
    const __hpcc_bfloat162* wb =
        reinterpret_cast<const __hpcc_bfloat162*>(&wreg);
    __hpcc_bfloat162* zb = reinterpret_cast<__hpcc_bfloat162*>(&zreg);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 yf = __bfloat1622float2(yb[j]);
      const float2 wf = __bfloat1622float2(wb[j]);
      zb[j] = __halves2bfloat162(__float2bfloat16((yf.x * wf.x) * rms2),
                                 __float2bfloat16((yf.y * wf.y) * rms2));
    }
    zv[tid] = zreg;
  }
}
#endif

}  // namespace infini::ops

#endif
