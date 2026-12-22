#ifndef INFINI_OPS_CUDA_GEMMA_SOFTMAX_GEMV_INFINILM_KERNEL_CUH_
#define INFINI_OPS_CUDA_GEMMA_SOFTMAX_GEMV_INFINILM_KERNEL_CUH_

#include <cstddef>
#include <cstdint>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

namespace {

constexpr int kGemvDt = 64;              // output columns per CTA slice
constexpr int kGemvBlock = kGemvDt * 8;  // 512 threads (= DT x splits)
constexpr int kGemvKvBound = 4096;       // static attn cache capacity

template <int kBlock>
__device__ __forceinline__ float GemvBlockMax(float v, float* red) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
  }
  constexpr int kWarps = kBlock / 32;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    red[warp] = v;
  }
  __syncthreads();
  v = red[0];
#pragma unroll
  for (int i = 1; i < kWarps; ++i) {
    v = fmaxf(v, red[i]);
  }
  __syncthreads();
  return v;
}

template <int kBlock>
__device__ __forceinline__ float GemvBlockSum(float v, float* red) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  constexpr int kWarps = kBlock / 32;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    red[warp] = v;
  }
  __syncthreads();
  v = red[0];
#pragma unroll
  for (int i = 1; i < kWarps; ++i) {
    v += red[i];
  }
  __syncthreads();
  return v;
}

#if defined(INFINI_OPS_METAX_CASTER__H_)
__device__ __forceinline__ float2 GemvLoad2F(const __maca_bfloat16* p) {
  const __maca_bfloat162 v = *reinterpret_cast<const __maca_bfloat162*>(p);
  return __bfloat1622float2(v);
}
#elif defined(INFINI_OPS_MARS_CASTER__H_)
__device__ __forceinline__ float2 GemvLoad2F(const __hpcc_bfloat16* p) {
  const __hpcc_bfloat162 v = *reinterpret_cast<const __hpcc_bfloat162*>(p);
  return __bfloat1622float2(v);
}
#elif defined(INFINI_OPS_NVIDIA_CASTER__H_)
__device__ __forceinline__ float2 GemvLoad2F(const __nv_bfloat16* p) {
  const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(p);
  return __bfloat1622float2(v);
}
#endif

__device__ __forceinline__ float2 GemvLoad2F(const __half* p) {
  const __half2 v = *reinterpret_cast<const __half2*>(p);
  return __half22float2(v);
}

__device__ __forceinline__ float2 GemvLoad2F(const float* p) {
  return *reinterpret_cast<const float2*>(p);
}

}  // namespace

// One CTA per (head, value-dim tile of kGemvDt * kVec columns).
// Softmax stage reproduces the `Softmax` kernel numerically: fp32 row max,
// e_j = expf(s_j - max) accumulated to the row sum in fp32, e_j rounded to T,
// p_j = T(float(e_j_T) / sum). GEMV stage reproduces the second `Gemm`
// boundary: fp32 accumulation over the kv interleavings, single T rounding.
template <Device::Type kDev, typename T, int kVec>
__global__ void GemmaSoftmaxGemvKernel(T* __restrict__ out,
                                       const T* __restrict__ scores,
                                       const T* __restrict__ v, int num_heads,
                                       int kv_heads, int value_dim, int kv_len,
                                       long scores_rs, long v_hs, long v_rs,
                                       long o_hs) {
  __shared__ T prob[kGemvKvBound];
  __shared__ float red[32];
  __shared__ float part[kGemvBlock * kVec];

  const int n_dt = (value_dim + kGemvDt * kVec - 1) / (kGemvDt * kVec);
  const int h = blockIdx.x / n_dt;
  const int d0 = (blockIdx.x % n_dt) * kGemvDt * kVec;
  const int group = num_heads / kv_heads;
  const int g = h / group;
  const int tid = threadIdx.x;
  const T* srow = scores + static_cast<long>(h) * scores_rs;

  // ---- softmax（与引擎 Softmax 同数值语义） ----
  float lmax = -3.0e38f;
  for (int j = tid; j < kv_len; j += kGemvBlock) {
    lmax = fmaxf(lmax, Caster<kDev>::template Cast<float>(srow[j]));
  }
  const float row_max = GemvBlockMax<kGemvBlock>(lmax, red);
  float lsum = 0.0f;
  for (int j = tid; j < kv_len; j += kGemvBlock) {
    const float e = expf(Caster<kDev>::template Cast<float>(srow[j]) - row_max);
    prob[j] = Caster<kDev>::template Cast<T>(e);
    lsum += e;
  }
  const float row_sum = GemvBlockSum<kGemvBlock>(lsum, red);
  for (int j = tid; j < kv_len; j += kGemvBlock) {
    prob[j] = Caster<kDev>::template Cast<T>(
        Caster<kDev>::template Cast<float>(prob[j]) / row_sum);
  }
  __syncthreads();

  // ---- GEMV（kGemvSplits=8 路 kv 交织，fp32 累加，一次回舍） ----
  const int s = tid / kGemvDt;
  const int dl = tid % kGemvDt;
  const int d = d0 + dl * kVec;
  float acc[kVec];
#pragma unroll
  for (int q = 0; q < kVec; ++q) {
    acc[q] = 0.0f;
  }
  const T* vbase = v + static_cast<long>(g) * v_hs;
  if (d < value_dim) {
#pragma unroll 8
    for (int j = s; j < kv_len; j += 8) {
      const float pf = Caster<kDev>::template Cast<float>(prob[j]);
      const T* vrow = vbase + static_cast<long>(j) * v_rs + d;
      if constexpr (kVec == 2) {
        const float2 f2 = GemvLoad2F(vrow);
        acc[0] += pf * f2.x;
        acc[1] += pf * f2.y;
      } else {
        acc[0] += pf * Caster<kDev>::template Cast<float>(vrow[0]);
      }
    }
  }
#pragma unroll
  for (int q = 0; q < kVec; ++q) {
    part[tid * kVec + q] = acc[q];
  }
  __syncthreads();
  if (s == 0) {
    T* orow = out + static_cast<long>(h) * o_hs;
#pragma unroll
    for (int q = 0; q < kVec; ++q) {
      if (d + q < value_dim) {
        float t = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          t += part[(r * kGemvDt + dl) * kVec + q];
        }
        orow[d + q] = Caster<kDev>::template Cast<T>(t);
      }
    }
  }
}

}  // namespace infini::ops

#endif
