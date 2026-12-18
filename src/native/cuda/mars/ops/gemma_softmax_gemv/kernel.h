#ifndef INFINI_OPS_MARS_GEMMA_SOFTMAX_GEMV_KERNEL_H_
#define INFINI_OPS_MARS_GEMMA_SOFTMAX_GEMV_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/gemma_softmax_gemv/kernel.h"

namespace infini::ops {

// mars `GemmaSoftmaxGemv` operator registration (slot 0).
template <>
class Operator<GemmaSoftmaxGemv, Device::Type::kMars>
    : public CudaGemmaSoftmaxGemv<Runtime<Device::Type::kMars>> {
 public:
  using CudaGemmaSoftmaxGemv<
      Runtime<Device::Type::kMars>>::CudaGemmaSoftmaxGemv;
};

}  // namespace infini::ops

#endif
