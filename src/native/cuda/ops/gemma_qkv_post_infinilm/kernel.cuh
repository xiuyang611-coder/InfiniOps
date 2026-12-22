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
    long kc_rs, long vc_rs, long cache_cap, long kc_ss, long vc_ss, float eps) {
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
  const long kv_slot = (pos >= 0 && cache_cap > 1) ? (pos % cache_cap) : 0;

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
    T* krow = k_cache + kv_slot * kc_ss + static_cast<long>(g) * kc_rs;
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
    T* vrow = v_cache + kv_slot * vc_ss + static_cast<long>(g) * vc_rs;
    for (int i = lane; i < head_dim; i += 32) {
      float xv = Caster<kDev>::template Cast<float>(xrow[i]);
      vrow[i] = Caster<kDev>::template Cast<T>(xv * rms);
    }
  }
}

#if defined(INFINI_OPS_MARS_CASTER__H_)
__device__ __forceinline__ float GemmaQkvWaveSum64(float v) {
#pragma unroll
  for (int off = 32; off >= 1; off >>= 1) {
    v += __shfl_down_sync(0xffffffffffffffffULL, v, off, 64);
  }
  return v;
}

// Mars wave-64 fast path: 1 head per CTA (64 threads), zero smem, zero
// __syncthreads(), vectorized bfloat162 loads/stores, exact BF16 round-back
// norm->RoPE boundary and pos % cache_cap slot indexing.
__global__ void GemmaQkvPostWaveMarsBf16(
    __hpcc_bfloat16* __restrict__ q_out, const __hpcc_bfloat16* __restrict__ q,
    const __hpcc_bfloat16* __restrict__ k,
    const __hpcc_bfloat16* __restrict__ v,
    const __hpcc_bfloat16* __restrict__ qw,
    const __hpcc_bfloat16* __restrict__ kw,
    const __hpcc_bfloat16* __restrict__ cos_t,
    const __hpcc_bfloat16* __restrict__ sin_t,
    const int64_t* __restrict__ pos_ptr, __hpcc_bfloat16* __restrict__ k_cache,
    __hpcc_bfloat16* __restrict__ v_cache, int num_heads, int kv_heads,
    int head_dim, long q_sh, long k_sh, long v_sh, long o_sh, long cos_rs,
    long sin_rs, long kc_rs, long vc_rs, long cache_cap, long kc_ss, long vc_ss,
    float eps) {
  const int wid = blockIdx.x;
  const int lane = threadIdx.x;
  const int half = head_dim >> 1;
  const long pos = static_cast<long>(pos_ptr[0]);
  const long kv_slot = (pos >= 0 && cache_cap > 1) ? (pos % cache_cap) : 0;

  if (wid < num_heads + kv_heads) {
    const bool is_q = (wid < num_heads);
    const int h = is_q ? wid : (wid - num_heads);
    const __hpcc_bfloat16* xrow = is_q ? (q + static_cast<long>(h) * q_sh)
                                       : (k + static_cast<long>(h) * k_sh);
    const __hpcc_bfloat16* wrow = is_q ? qw : kw;
    __hpcc_bfloat16* orow =
        is_q ? (q_out + static_cast<long>(h) * o_sh)
             : (k_cache + kv_slot * kc_ss + static_cast<long>(h) * kc_rs);
    const __hpcc_bfloat16* crow = cos_t + pos * cos_rs;
    const __hpcc_bfloat16* srow = sin_t + pos * sin_rs;

    const int n_it = half >> 7;  // 1 for head_dim=256, 2 for head_dim=512
    __hpcc_bfloat162 lo_b[2], hi_b[2];
    float ss = 0.0f;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      if (t < n_it) {
        const int i2 = t * 64 + lane;
        lo_b[t] = reinterpret_cast<const __hpcc_bfloat162*>(xrow)[i2];
        hi_b[t] = reinterpret_cast<const __hpcc_bfloat162*>(xrow + half)[i2];
        const float2 lf = __bfloat1622float2(lo_b[t]);
        const float2 hf = __bfloat1622float2(hi_b[t]);
        ss += lf.x * lf.x + lf.y * lf.y + hf.x * hf.x + hf.y * hf.y;
      }
    }
    ss = GemmaQkvWaveSum64(ss);
    const float rms = rsqrtf(__shfl_sync(0xffffffffffffffffULL, ss, 0, 64) /
                                 static_cast<float>(head_dim) +
                             eps);
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      if (t < n_it) {
        const int i2 = t * 64 + lane;
        const float2 lf = __bfloat1622float2(lo_b[t]);
        const float2 hf = __bfloat1622float2(hi_b[t]);
        const float2 wl = __bfloat1622float2(
            reinterpret_cast<const __hpcc_bfloat162*>(wrow)[i2]);
        const float2 wh = __bfloat1622float2(
            reinterpret_cast<const __hpcc_bfloat162*>(wrow + half)[i2]);
        const float2 cf = __bfloat1622float2(
            reinterpret_cast<const __hpcc_bfloat162*>(crow)[i2]);
        const float2 sf = __bfloat1622float2(
            reinterpret_cast<const __hpcc_bfloat162*>(srow)[i2]);
        const float x0a =
            __bfloat162float(__float2bfloat16((lf.x * wl.x) * rms));
        const float x0b =
            __bfloat162float(__float2bfloat16((lf.y * wl.y) * rms));
        const float x1a =
            __bfloat162float(__float2bfloat16((hf.x * wh.x) * rms));
        const float x1b =
            __bfloat162float(__float2bfloat16((hf.y * wh.y) * rms));
        reinterpret_cast<__hpcc_bfloat162*>(orow)[i2] =
            __halves2bfloat162(__float2bfloat16(x0a * cf.x - x1a * sf.x),
                               __float2bfloat16(x0b * cf.y - x1b * sf.y));
        reinterpret_cast<__hpcc_bfloat162*>(orow + half)[i2] =
            __halves2bfloat162(__float2bfloat16(x1a * cf.x + x0a * sf.x),
                               __float2bfloat16(x1b * cf.y + x0b * sf.y));
      }
    }
  } else {
    const int g = wid - num_heads - kv_heads;
    const __hpcc_bfloat162* x2 = reinterpret_cast<const __hpcc_bfloat162*>(
        v + static_cast<long>(g) * v_sh);
    __hpcc_bfloat162* o2 = reinterpret_cast<__hpcc_bfloat162*>(
        v_cache + kv_slot * vc_ss + static_cast<long>(g) * vc_rs);
    const int n_it = head_dim >> 7;  // 2 for head_dim=256, 4 for head_dim=512
    __hpcc_bfloat162 xv[4];
    float ss = 0.0f;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < n_it) {
        xv[t] = x2[t * 64 + lane];
        const float2 f = __bfloat1622float2(xv[t]);
        ss += f.x * f.x + f.y * f.y;
      }
    }
    ss = GemmaQkvWaveSum64(ss);
    const float rms = rsqrtf(__shfl_sync(0xffffffffffffffffULL, ss, 0, 64) /
                                 static_cast<float>(head_dim) +
                             eps);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      if (t < n_it) {
        const float2 f = __bfloat1622float2(xv[t]);
        o2[t * 64 + lane] = __halves2bfloat162(__float2bfloat16(f.x * rms),
                                               __float2bfloat16(f.y * rms));
      }
    }
  }
}
#endif

}  // namespace infini::ops

#endif
