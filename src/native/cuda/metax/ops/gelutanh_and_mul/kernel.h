#ifndef INFINI_OPS_METAX_GELUTANH_AND_MUL_KERNEL_H_
#define INFINI_OPS_METAX_GELUTANH_AND_MUL_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/gelutanh_and_mul/kernel.h"

namespace infini::ops {

template <>
class Operator<GelutanhAndMul, Device::Type::kMetax>
    : public CudaGelutanhAndMul<Runtime<Device::Type::kMetax>> {
 public:
  using CudaGelutanhAndMul<Runtime<Device::Type::kMetax>>::CudaGelutanhAndMul;
};

}  // namespace infini::ops

#endif
