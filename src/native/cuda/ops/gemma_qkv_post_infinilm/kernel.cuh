#ifndef INFINI_OPS_CUDA_GEMMA_QKV_POST_INFINILM_KERNEL_CUH_
#define INFINI_OPS_CUDA_GEMMA_QKV_POST_INFINILM_KERNEL_CUH_

#include <cstddef>
#include <cstdint>

#include "native/cuda/caster.cuh"
#include "native/cuda/kernel_commons.cuh"

namespace infini::ops {

// One warp per "role": warps [0, H) handle q heads, [H, H+K) k heads,
// [H+K, H+2K) v heads. Norm math matches RmsNormKernel (fp32 accumulate,
// rsqrt(sum/D + eps), (x*w)*rms, cast to T); rope math matches the GPT_NEOX
// rotary kernel (pairs (i, i + D/2), fp32 rotation on the T-rounded normed
// values, T-cast cos/sin table lookups). The norm output round-trips through
// shared memory as T to reproduce the kernel boundary of the unfused path.
template <Device::Type kDev, typename T>
__global__ void GemmaQkvPostKernel(
    T* __restrict__ q_out, const T* __restrict__ q, const T* __restrict__ k,
    const T* __restrict__ v, const T* __restrict__ qw, const T* __restrict__ kw,
    const T* __restrict__ cos_t, const T* __restrict__ sin_t,
    const int64_t* __restrict__ pos_ptr, T* __restrict__ k_cache,
    T* __restrict__ v_cache, int num_heads, int kv_heads, int head_dim,
    long q_sh, long k_sh, long v_sh, long o_sh, long cos_rs, long sin_rs,
    long kc_rs, long vc_rs, float eps) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  const int wl = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int wid = blockIdx.x * (blockDim.x >> 5) + wl;
  const int total = num_heads + 2 * kv_heads;
  if (wid >= total) {
    return;
  }
  T* srow = reinterpret_cast<T*>(smem_raw) + static_cast<long>(wl) * head_dim;

  const int half = head_dim >> 1;
  const long pos = static_cast<long>(pos_ptr[0]);

  if (wid < num_heads) {
    // -------- q head: weighted RMSNorm + rope -> q_out --------
    const int h = wid;
    const T* xrow = q + static_cast<long>(h) * q_sh;
    float ss = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
      float xv = Caster<kDev>::template Cast<float>(xrow[i]);
      ss += xv * xv;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    float rms = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    rms = __shfl_sync(0xffffffffu, rms, 0);
    for (int i = lane; i < head_dim; i += 32) {
      float xv = Caster<kDev>::template Cast<float>(xrow[i]);
      float wv = Caster<kDev>::template Cast<float>(qw[i]);
      srow[i] = Caster<kDev>::template Cast<T>((xv * wv) * rms);
    }
    __syncwarp();
    T* orow = q_out + static_cast<long>(h) * o_sh;
    const T* crow = cos_t + pos * cos_rs;
    const T* srow_t = sin_t + pos * sin_rs;
    for (int i = lane; i < half; i += 32) {
      float x0 = Caster<kDev>::template Cast<float>(srow[i]);
      float x1 = Caster<kDev>::template Cast<float>(srow[i + half]);
      float c = Caster<kDev>::template Cast<float>(crow[i]);
      float s = Caster<kDev>::template Cast<float>(srow_t[i]);
      orow[i] = Caster<kDev>::template Cast<T>(x0 * c - x1 * s);
      orow[i + half] = Caster<kDev>::template Cast<T>(x1 * c + x0 * s);
    }
  } else if (wid < num_heads + kv_heads) {
    // -------- k head: weighted RMSNorm + rope -> k cache row --------
    const int g = wid - num_heads;
    const T* xrow = k + static_cast<long>(g) * k_sh;
    float ss = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
      float xv = Caster<kDev>::template Cast<float>(xrow[i]);
      ss += xv * xv;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    float rms = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    rms = __shfl_sync(0xffffffffu, rms, 0);
    for (int i = lane; i < head_dim; i += 32) {
      float xv = Caster<kDev>::template Cast<float>(xrow[i]);
      float wv = Caster<kDev>::template Cast<float>(kw[i]);
      srow[i] = Caster<kDev>::template Cast<T>((xv * wv) * rms);
    }
    __syncwarp();
    T* krow = k_cache + static_cast<long>(g) * kc_rs;
    const T* crow = cos_t + pos * cos_rs;
    const T* srow_t = sin_t + pos * sin_rs;
    for (int i = lane; i < half; i += 32) {
      float x0 = Caster<kDev>::template Cast<float>(srow[i]);
      float x1 = Caster<kDev>::template Cast<float>(srow[i + half]);
      float c = Caster<kDev>::template Cast<float>(crow[i]);
      float s = Caster<kDev>::template Cast<float>(srow_t[i]);
      krow[i] = Caster<kDev>::template Cast<T>(x0 * c - x1 * s);
      krow[i + half] = Caster<kDev>::template Cast<T>(x1 * c + x0 * s);
    }
  } else {
    // -------- v head: scale-free RMSNorm (no rope) -> v cache row --------
    const int g = wid - num_heads - kv_heads;
    const T* xrow = v + static_cast<long>(g) * v_sh;
    float ss = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
      float xv = Caster<kDev>::template Cast<float>(xrow[i]);
      ss += xv * xv;
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
      ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    float rms = rsqrtf(ss / static_cast<float>(head_dim) + eps);
    rms = __shfl_sync(0xffffffffu, rms, 0);
    T* vrow = v_cache + static_cast<long>(g) * vc_rs;
    for (int i = lane; i < head_dim; i += 32) {
      float xv = Caster<kDev>::template Cast<float>(xrow[i]);
      vrow[i] = Caster<kDev>::template Cast<T>(xv * rms);
    }
  }
}

}  // namespace infini::ops

#endif
