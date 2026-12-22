#ifndef INFINI_OPS_CUDA_RMS_NORM_ADD_RMS_NORM_KERNEL_CUH_
#define INFINI_OPS_CUDA_RMS_NORM_ADD_RMS_NORM_KERNEL_CUH_

#include <cstddef>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

namespace {

template <int kBlock, Device::Type kDev, typename T>
__device__ __forceinline__ float BlockSumChain(float value, float* scratch) {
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

// One thread block per token row; three fused stages over the row. Each stage
// rounds back to T exactly like the standalone kernels, so the sequence is
// numerically equivalent up to reduction-order ULPs.
template <int kBlock, Device::Type kDev, typename T>
__global__ void RmsNormAddRmsNormKernel(T* __restrict__ out_sum,
                                        T* __restrict__ out_norm,
                                        const T* __restrict__ input,
                                        const T* __restrict__ residual,
                                        const T* __restrict__ weight1,
                                        const T* __restrict__ weight2, int dim,
                                        float eps) {
  __shared__ float scratch[kBlock];
  const long row = blockIdx.x;
  const T* xrow = input + row * dim;
  const T* rrow = residual + row * dim;
  T* srow = out_sum + row * dim;
  T* zrow = out_norm + row * dim;

  float ss = 0.0f;
  for (int i = threadIdx.x; i < dim; i += kBlock) {
    const float v = Caster<kDev>::template Cast<float>(xrow[i]);
    ss += v * v;
  }
  const float rms1 = rsqrtf(BlockSumChain<kBlock, kDev, T>(ss, scratch) /
                                static_cast<float>(dim) +
                            eps);

  float ss2 = 0.0f;
  for (int i = threadIdx.x; i < dim; i += kBlock) {
    const float v = Caster<kDev>::template Cast<float>(xrow[i]);
    const float w1 = Caster<kDev>::template Cast<float>(weight1[i]);
    const T n = Caster<kDev>::template Cast<T>((v * w1) * rms1);
    const float s = Caster<kDev>::template Cast<float>(rrow[i]) +
                    Caster<kDev>::template Cast<float>(n);
    const T st = Caster<kDev>::template Cast<T>(s);
    srow[i] = st;
    // Contract (base/rms_norm_add_rms_norm.h): the second-stage variance is
    // computed on the rounded sum - the same value the portable fallback
    // reads back and the sibling rms_norm_add_scale_rms_norm kernel uses.
    const float stf = Caster<kDev>::template Cast<float>(st);
    ss2 += stf * stf;
  }
  const float rms2 = rsqrtf(BlockSumChain<kBlock, kDev, T>(ss2, scratch) /
                                static_cast<float>(dim) +
                            eps);

  for (int i = threadIdx.x; i < dim; i += kBlock) {
    const float st = Caster<kDev>::template Cast<float>(srow[i]);
    const float w2 = Caster<kDev>::template Cast<float>(weight2[i]);
    zrow[i] = Caster<kDev>::template Cast<T>((st * w2) * rms2);
  }
}

#if defined(INFINI_OPS_MARS_CASTER__H_)
__device__ __forceinline__ float RmsAddWaveSum64(float v) {
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) {
    v += __shfl_down_sync(0xffffffffffffffffULL, v, off, 64);
  }
  return v;
}

// Mars wave-64 fast path (dim % 8 == 0 && dim <= 4096): 512 threads (8 waves),
// 1 uint4 per thread kept in registers (no global re-read of input or out_sum),
// 3 barriers total instead of 24. Exact BF16 round-back boundaries preserved.
template <int kBlock>
__global__ void RmsNormAddRmsNormWaveMarsBf16(
    __hpcc_bfloat16* __restrict__ out_sum,
    __hpcc_bfloat16* __restrict__ out_norm,
    const __hpcc_bfloat16* __restrict__ input,
    const __hpcc_bfloat16* __restrict__ residual,
    const __hpcc_bfloat16* __restrict__ weight1,
    const __hpcc_bfloat16* __restrict__ weight2, int dim, float eps) {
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
  uint4* sv = reinterpret_cast<uint4*>(out_sum + row * dim);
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
  ss = RmsAddWaveSum64(ss);
  if (lane == 0) red[wave] = ss;
  __syncthreads();
  float tot = 0.0f;
#pragma unroll
  for (int i = 0; i < kWaves; ++i) tot += red[i];
  const float rms1 = rsqrtf(tot / static_cast<float>(dim) + eps);

  uint4 sreg{};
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
    __hpcc_bfloat162* sb = reinterpret_cast<__hpcc_bfloat162*>(&sreg);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(xb[j]);
      const float2 rf = __bfloat1622float2(rb[j]);
      const float2 wf = __bfloat1622float2(wb[j]);
      const __hpcc_bfloat16 n0 = __float2bfloat16((xf.x * wf.x) * rms1);
      const __hpcc_bfloat16 n1 = __float2bfloat16((xf.y * wf.y) * rms1);
      const __hpcc_bfloat16 s0 =
          __float2bfloat16(rf.x + __bfloat162float(n0));
      const __hpcc_bfloat16 s1 =
          __float2bfloat16(rf.y + __bfloat162float(n1));
      sb[j] = __halves2bfloat162(s0, s1);
      const float f0 = __bfloat162float(s0);
      const float f1 = __bfloat162float(s1);
      ss2 += f0 * f0 + f1 * f1;
    }
    sv[tid] = sreg;
  }
  ss2 = RmsAddWaveSum64(ss2);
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
    const __hpcc_bfloat162* sb =
        reinterpret_cast<const __hpcc_bfloat162*>(&sreg);
    const __hpcc_bfloat162* wb =
        reinterpret_cast<const __hpcc_bfloat162*>(&wreg);
    __hpcc_bfloat162* zb = reinterpret_cast<__hpcc_bfloat162*>(&zreg);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 sf = __bfloat1622float2(sb[j]);
      const float2 wf = __bfloat1622float2(wb[j]);
      zb[j] = __halves2bfloat162(__float2bfloat16((sf.x * wf.x) * rms2),
                                 __float2bfloat16((sf.y * wf.y) * rms2));
    }
    zv[tid] = zreg;
  }
}
#endif

}  // namespace infini::ops

#endif
