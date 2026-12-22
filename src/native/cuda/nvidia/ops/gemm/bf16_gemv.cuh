#ifndef INFINI_OPS_NVIDIA_GEMM_BF16_GEMV_CUH_
#define INFINI_OPS_NVIDIA_GEMM_BF16_GEMV_CUH_

#if defined(__CUDACC__)
#include <cuda_bf16.h>

#include <cstdint>

namespace infini::ops::nvidia_gemv {

__device__ __forceinline__ uint4 LdStreamU4(const uint4* p) {
  uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
#else
  asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
#endif
  return v;
}

// Generic FP32-accumulate BF16 GEMV for single-token decode (M=1, Y = X @ W^T).
// W is [N, K] contiguous row-major, X is [K], Y is [N].
// Preconditions: K % 8 == 0, all pointers 16-byte aligned, N > 0, K > 0.
template <int kThreadsPerRow, int kUnroll>
__global__ void Bf16GemvStreamU4(const __nv_bfloat16* __restrict__ w,
                                 const __nv_bfloat16* __restrict__ x,
                                 __nv_bfloat16* __restrict__ y, int n, int k) {
  const int row = blockIdx.x;
  if (row >= n) return;
  const int lane = threadIdx.x;

  const int k8 = k >> 3;
  const uint4* wv = reinterpret_cast<const uint4*>(
      w + static_cast<size_t>(row) * static_cast<size_t>(k));
  const uint4* xv = reinterpret_cast<const uint4*>(x);

  float acc = 0.0f;
  int i = lane;
  for (; i + (kUnroll - 1) * kThreadsPerRow < k8;
       i += kUnroll * kThreadsPerRow) {
    uint4 wr[kUnroll];
    uint4 xr[kUnroll];
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      wr[u] = LdStreamU4(wv + i + u * kThreadsPerRow);
      xr[u] = __ldg(xv + i + u * kThreadsPerRow);
    }
#pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      const __nv_bfloat162* wb =
          reinterpret_cast<const __nv_bfloat162*>(&wr[u]);
      const __nv_bfloat162* xb =
          reinterpret_cast<const __nv_bfloat162*>(&xr[u]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 wf = __bfloat1622float2(wb[j]);
        const float2 xf = __bfloat1622float2(xb[j]);
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
      }
    }
  }
  for (; i < k8; i += kThreadsPerRow) {
    const uint4 wr = LdStreamU4(wv + i);
    const uint4 xr = __ldg(xv + i);
    const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wr);
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xr);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 wf = __bfloat1622float2(wb[j]);
      const float2 xf = __bfloat1622float2(xb[j]);
      acc = fmaf(wf.x, xf.x, acc);
      acc = fmaf(wf.y, xf.y, acc);
    }
  }

  constexpr int kNumWarps = kThreadsPerRow / 32;
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, off);
  }
  __shared__ float smem[kNumWarps];
  if ((lane & 31) == 0) smem[lane >> 5] = acc;
  __syncthreads();
  if (lane == 0) {
    float sum = 0.0f;
#pragma unroll
    for (int wi = 0; wi < kNumWarps; ++wi) sum += smem[wi];
    y[row] = __float2bfloat16(sum);
  }
}

inline void LaunchBf16Gemv(const void* w, const void* x, void* y, int n, int k,
                           cudaStream_t stream) {
  auto* wp = reinterpret_cast<const __nv_bfloat16*>(w);
  auto* xp = reinterpret_cast<const __nv_bfloat16*>(x);
  auto* yp = reinterpret_cast<__nv_bfloat16*>(y);
  Bf16GemvStreamU4<256, 2>
      <<<static_cast<unsigned>(n), 256, 0, stream>>>(wp, xp, yp, n, k);
}

}  // namespace infini::ops::nvidia_gemv

#endif  // __CUDACC__
#endif
