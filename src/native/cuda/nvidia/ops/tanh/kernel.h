#ifndef INFINI_OPS_NVIDIA_TANH_KERNEL_H_
#define INFINI_OPS_NVIDIA_TANH_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/tanh/kernel.h"

namespace infini::ops {

// nvidia `Tanh` operator registration (slot 0; mirrors the nvidia `Sigmoid`
// wrapper; the device code is the shared CUDA-family `CudaTanh` template).
template <>
class Operator<Tanh, Device::Type::kNvidia>
    : public CudaTanh<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaTanh<Runtime<Device::Type::kNvidia>>::CudaTanh;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
