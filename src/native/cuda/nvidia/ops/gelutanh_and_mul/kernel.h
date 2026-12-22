#ifndef INFINI_OPS_NVIDIA_GELUTANH_AND_MUL_KERNEL_H_
#define INFINI_OPS_NVIDIA_GELUTANH_AND_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/gelutanh_and_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GelutanhAndMul, Device::Type::kNvidia>
    : public CudaGelutanhAndMul<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaGelutanhAndMul<Runtime<Device::Type::kNvidia>>::CudaGelutanhAndMul;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
