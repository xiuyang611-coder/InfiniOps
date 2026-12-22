#ifndef INFINI_OPS_NVIDIA_GEMMA_SOFTMAX_GEMV_KERNEL_H_
#define INFINI_OPS_NVIDIA_GEMMA_SOFTMAX_GEMV_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/gemma_softmax_gemv/kernel.h"

namespace infini::ops {

template <>
class Operator<GemmaSoftmaxGemv, Device::Type::kNvidia>
    : public CudaGemmaSoftmaxGemv<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaGemmaSoftmaxGemv<
      Runtime<Device::Type::kNvidia>>::CudaGemmaSoftmaxGemv;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
