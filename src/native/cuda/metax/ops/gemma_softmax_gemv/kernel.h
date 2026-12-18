#ifndef INFINI_OPS_METAX_GEMMA_SOFTMAX_GEMV_KERNEL_H_
#define INFINI_OPS_METAX_GEMMA_SOFTMAX_GEMV_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/gemma_softmax_gemv/kernel.h"

namespace infini::ops {

// metax `GemmaSoftmaxGemv` operator registration (slot 0).
template <>
class Operator<GemmaSoftmaxGemv, Device::Type::kMetax>
    : public CudaGemmaSoftmaxGemv<Runtime<Device::Type::kMetax>> {
 public:
  using CudaGemmaSoftmaxGemv<
      Runtime<Device::Type::kMetax>>::CudaGemmaSoftmaxGemv;
};

}  // namespace infini::ops

#endif
