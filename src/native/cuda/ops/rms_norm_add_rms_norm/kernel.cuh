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

}  // namespace infini::ops

#endif
