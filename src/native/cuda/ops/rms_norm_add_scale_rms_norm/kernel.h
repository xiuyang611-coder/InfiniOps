#ifndef INFINI_OPS_CUDA_RMS_NORM_ADD_SCALE_RMS_NORM_KERNEL_H_
#define INFINI_OPS_CUDA_RMS_NORM_ADD_SCALE_RMS_NORM_KERNEL_H_

#include <cstdint>

#include "base/rms_norm_add_scale_rms_norm.h"
#include "data_type.h"
#include "dispatcher.h"
#include "native/cuda/ops/rms_norm_add_scale_rms_norm/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaRmsNormAddScaleRmsNorm : public RmsNormAddScaleRmsNorm {
 public:
  using RmsNormAddScaleRmsNorm::RmsNormAddScaleRmsNorm;

  void operator()(const Tensor input, const Tensor residual,
                  const Tensor weight1, const Tensor weight2, float eps,
                  float scalar, Tensor out_scaled,
                  Tensor out_norm) const override {
    if (rows_ == 0 || dim_ == 0) {
      return;
    }
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    dim3 grid(static_cast<unsigned>(rows_));
#if defined(INFINI_OPS_MARS_CASTER__H_)
    if constexpr (Backend::kDeviceType == Device::Type::kMars) {
      const bool aligned = ((reinterpret_cast<uintptr_t>(out_scaled.data()) |
                             reinterpret_cast<uintptr_t>(out_norm.data()) |
                             reinterpret_cast<uintptr_t>(input.data()) |
                             reinterpret_cast<uintptr_t>(residual.data()) |
                             reinterpret_cast<uintptr_t>(weight1.data()) |
                             reinterpret_cast<uintptr_t>(weight2.data())) &
                            15u) == 0;
      if (dtype_ == DataType::kBFloat16 && (dim_ & 7) == 0 && dim_ <= 4096 &&
          aligned) {
        RmsNormAddScaleRmsNormWaveMarsBf16<512><<<grid, 512, 0, cuda_stream>>>(
            reinterpret_cast<__hpcc_bfloat16*>(out_scaled.data()),
            reinterpret_cast<__hpcc_bfloat16*>(out_norm.data()),
            reinterpret_cast<const __hpcc_bfloat16*>(input.data()),
            reinterpret_cast<const __hpcc_bfloat16*>(residual.data()),
            reinterpret_cast<const __hpcc_bfloat16*>(weight1.data()),
            reinterpret_cast<const __hpcc_bfloat16*>(weight2.data()),
            static_cast<int>(dim_), eps, scalar);
        return;
      }
    }
#endif
    constexpr int kBlock = 1024;

    DispatchFunc<AllFloatTypes>(
        {static_cast<int64_t>(dtype_)},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          RmsNormAddScaleRmsNormKernel<kBlock, Backend::kDeviceType, T>
              <<<grid, kBlock, 0, cuda_stream>>>(
                  reinterpret_cast<T*>(out_scaled.data()),
                  reinterpret_cast<T*>(out_norm.data()),
                  reinterpret_cast<const T*>(input.data()),
                  reinterpret_cast<const T*>(residual.data()),
                  reinterpret_cast<const T*>(weight1.data()),
                  reinterpret_cast<const T*>(weight2.data()),
                  static_cast<int>(dim_), eps, scalar);
        },
        "CudaRmsNormAddScaleRmsNorm::operator()");
  }
};

}  // namespace infini::ops

#endif
