#ifndef INFINI_OPS_MARS_GELUTANH_AND_MUL_KERNEL_H_
#define INFINI_OPS_MARS_GELUTANH_AND_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/gelutanh_and_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GelutanhAndMul, Device::Type::kMars>
    : public CudaGelutanhAndMul<Runtime<Device::Type::kMars>> {
 public:
  using CudaGelutanhAndMul<Runtime<Device::Type::kMars>>::CudaGelutanhAndMul;
};

}  // namespace infini::ops

#endif
