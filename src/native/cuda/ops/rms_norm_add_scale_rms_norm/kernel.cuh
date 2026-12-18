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

}  // namespace infini::ops

#endif
