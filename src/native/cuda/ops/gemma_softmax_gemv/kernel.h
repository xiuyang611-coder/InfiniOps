#ifndef INFINI_OPS_CUDA_GEMMA_SOFTMAX_GEMV_KERNEL_H_
#define INFINI_OPS_CUDA_GEMMA_SOFTMAX_GEMV_KERNEL_H_

#include <cstddef>
#include <cstdint>

#include "base/gemma_softmax_gemv.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/ops/gemma_softmax_gemv_infinilm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaGemmaSoftmaxGemv : public GemmaSoftmaxGemv {
 public:
  using GemmaSoftmaxGemv::GemmaSoftmaxGemv;

  void operator()(const Tensor scores, const Tensor v, const int64_t vec,
                  Tensor out) const override {
    (void)vec;  // geometry resolved at construction (vec_)
    if (num_heads_ == 0 || kv_len_ == 0 || value_dim_ == 0) {
      return;
    }
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    const int width = kGemvDt * static_cast<int>(vec_);
    const int n_dt = (static_cast<int>(value_dim_) + width - 1) / width;
    dim3 grid(static_cast<unsigned>(num_heads_ * n_dt));
    dim3 block(static_cast<unsigned>(kGemvBlock));

    DispatchFunc<ConcatType<List<DataType::kFloat32>, ReducedFloatTypes>>(
        {static_cast<int64_t>(out_type_)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          if (vec_ == 2) {
            GemmaSoftmaxGemvKernel<Backend::kDeviceType, T, 2>
                <<<grid, block, 0, cuda_stream>>>(
                    reinterpret_cast<T*>(out.data()),
                    reinterpret_cast<const T*>(scores.data()),
                    reinterpret_cast<const T*>(v.data()),
                    static_cast<int>(num_heads_), static_cast<int>(kv_heads_),
                    static_cast<int>(value_dim_), static_cast<int>(kv_len_),
                    static_cast<long>(scores_stride_row_),
                    static_cast<long>(v_stride_head_),
                    static_cast<long>(v_stride_row_),
                    static_cast<long>(o_stride_head_));
          } else {
            GemmaSoftmaxGemvKernel<Backend::kDeviceType, T, 1>
                <<<grid, block, 0, cuda_stream>>>(
                    reinterpret_cast<T*>(out.data()),
                    reinterpret_cast<const T*>(scores.data()),
                    reinterpret_cast<const T*>(v.data()),
                    static_cast<int>(num_heads_), static_cast<int>(kv_heads_),
                    static_cast<int>(value_dim_), static_cast<int>(kv_len_),
                    static_cast<long>(scores_stride_row_),
                    static_cast<long>(v_stride_head_),
                    static_cast<long>(v_stride_row_),
                    static_cast<long>(o_stride_head_));
          }
        },
        "CudaGemmaSoftmaxGemv::operator()");
  }
};

}  // namespace infini::ops

#endif
