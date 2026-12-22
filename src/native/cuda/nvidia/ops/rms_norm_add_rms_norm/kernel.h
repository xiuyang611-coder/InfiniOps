#ifndef INFINI_OPS_NVIDIA_RMS_NORM_ADD_RMS_NORM_KERNEL_H_
#define INFINI_OPS_NVIDIA_RMS_NORM_ADD_RMS_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/rms_norm_add_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNormAddRmsNorm, Device::Type::kNvidia>
    : public CudaRmsNormAddRmsNorm<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaRmsNormAddRmsNorm<
      Runtime<Device::Type::kNvidia>>::CudaRmsNormAddRmsNorm;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
