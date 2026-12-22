#ifndef INFINI_OPS_CUDA_GEMMA_QKV_POST_KERNEL_H_
#define INFINI_OPS_CUDA_GEMMA_QKV_POST_KERNEL_H_

#include <cstddef>
#include <cstdint>

#include "base/gemma_qkv_post.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/ops/gemma_qkv_post_infinilm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaGemmaQkvPost : public GemmaQkvPost {
 public:
  using GemmaQkvPost::GemmaQkvPost;

  void operator()(const Tensor q, const Tensor k, const Tensor v,
                  const Tensor q_weight, const Tensor k_weight,
                  const Tensor cos_table, const Tensor sin_table,
                  const Tensor pos, const Tensor k_cache, const Tensor v_cache,
                  float eps, Tensor out) const override {
    if (num_heads_ == 0 || kv_heads_ == 0 || head_dim_ == 0) {
      return;
    }
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const int total = static_cast<int>(num_heads_ + 2 * kv_heads_);
#if defined(INFINI_OPS_MARS_CASTER__H_)
    if constexpr (Backend::kDeviceType == Device::Type::kMars) {
      const bool aligned = ((reinterpret_cast<uintptr_t>(out.data()) |
                             reinterpret_cast<uintptr_t>(q.data()) |
                             reinterpret_cast<uintptr_t>(k.data()) |
                             reinterpret_cast<uintptr_t>(v.data()) |
                             reinterpret_cast<uintptr_t>(q_weight.data()) |
                             reinterpret_cast<uintptr_t>(k_weight.data()) |
                             reinterpret_cast<uintptr_t>(cos_table.data()) |
                             reinterpret_cast<uintptr_t>(sin_table.data()) |
                             reinterpret_cast<uintptr_t>(k_cache.data()) |
                             reinterpret_cast<uintptr_t>(v_cache.data())) &
                            3u) == 0;
      const bool strides_even =
          ((q_stride_head_ | k_stride_head_ | v_stride_head_ | o_stride_head_ |
            cos_stride_row_ | sin_stride_row_ | k_cache_stride_head_ |
            v_cache_stride_head_ | k_cache_stride_seq_ | v_cache_stride_seq_) &
           1) == 0;
      if (out_type_ == DataType::kBFloat16 &&
          (head_dim_ == 256 || head_dim_ == 512) && aligned && strides_even) {
        GemmaQkvPostWaveMarsBf16<<<static_cast<unsigned>(total), 64, 0,
                                   cuda_stream>>>(
            reinterpret_cast<__hpcc_bfloat16*>(out.data()),
            reinterpret_cast<const __hpcc_bfloat16*>(q.data()),
            reinterpret_cast<const __hpcc_bfloat16*>(k.data()),
            reinterpret_cast<const __hpcc_bfloat16*>(v.data()),
            reinterpret_cast<const __hpcc_bfloat16*>(q_weight.data()),
            reinterpret_cast<const __hpcc_bfloat16*>(k_weight.data()),
            reinterpret_cast<const __hpcc_bfloat16*>(cos_table.data()),
            reinterpret_cast<const __hpcc_bfloat16*>(sin_table.data()),
            reinterpret_cast<const int64_t*>(pos.data()),
            reinterpret_cast<__hpcc_bfloat16*>(
                const_cast<void*>(k_cache.data())),
            reinterpret_cast<__hpcc_bfloat16*>(
                const_cast<void*>(v_cache.data())),
            static_cast<int>(num_heads_), static_cast<int>(kv_heads_),
            static_cast<int>(head_dim_), static_cast<long>(q_stride_head_),
            static_cast<long>(k_stride_head_),
            static_cast<long>(v_stride_head_),
            static_cast<long>(o_stride_head_),
            static_cast<long>(cos_stride_row_),
            static_cast<long>(sin_stride_row_),
            static_cast<long>(k_cache_stride_head_),
            static_cast<long>(v_cache_stride_head_),
            static_cast<long>(cache_cap_),
            static_cast<long>(k_cache_stride_seq_),
            static_cast<long>(v_cache_stride_seq_), eps);
        return;
      }
    }
#endif
    constexpr int kWarpsPerBlock = 4;
    dim3 grid(
        static_cast<unsigned>((total + kWarpsPerBlock - 1) / kWarpsPerBlock));
    dim3 block(32 * kWarpsPerBlock);

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>>(
        {static_cast<int64_t>(out_type_)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          const size_t smem =
              static_cast<size_t>(kWarpsPerBlock) * head_dim_ * sizeof(T);
          GemmaQkvPostKernel<Backend::kDeviceType, T>
              <<<grid, block, smem, cuda_stream>>>(
                  reinterpret_cast<T*>(out.data()),
                  reinterpret_cast<const T*>(q.data()),
                  reinterpret_cast<const T*>(k.data()),
                  reinterpret_cast<const T*>(v.data()),
                  reinterpret_cast<const T*>(q_weight.data()),
                  reinterpret_cast<const T*>(k_weight.data()),
                  reinterpret_cast<const T*>(cos_table.data()),
                  reinterpret_cast<const T*>(sin_table.data()),
                  reinterpret_cast<const int64_t*>(pos.data()),
                  reinterpret_cast<T*>(const_cast<void*>(k_cache.data())),
                  reinterpret_cast<T*>(const_cast<void*>(v_cache.data())),
                  static_cast<int>(num_heads_), static_cast<int>(kv_heads_),
                  static_cast<int>(head_dim_),
                  static_cast<long>(q_stride_head_),
                  static_cast<long>(k_stride_head_),
                  static_cast<long>(v_stride_head_),
                  static_cast<long>(o_stride_head_),
                  static_cast<long>(cos_stride_row_),
                  static_cast<long>(sin_stride_row_),
                  static_cast<long>(k_cache_stride_head_),
                  static_cast<long>(v_cache_stride_head_),
                  static_cast<long>(cache_cap_),
                  static_cast<long>(k_cache_stride_seq_),
                  static_cast<long>(v_cache_stride_seq_), eps);
        },
        "CudaGemmaQkvPost::operator()");
  }
};

}  // namespace infini::ops

#endif
