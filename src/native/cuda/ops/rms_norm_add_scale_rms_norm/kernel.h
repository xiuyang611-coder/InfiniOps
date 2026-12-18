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
    constexpr int kBlock = 1024;
    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
    dim3 grid(static_cast<unsigned>(rows_));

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
