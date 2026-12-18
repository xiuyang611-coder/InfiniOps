#ifndef INFINI_OPS_MARS_RMS_NORM_ADD_SCALE_RMS_NORM_KERNEL_H_
#define INFINI_OPS_MARS_RMS_NORM_ADD_SCALE_RMS_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/rms_norm_add_scale_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNormAddScaleRmsNorm, Device::Type::kMars>
    : public CudaRmsNormAddScaleRmsNorm<Runtime<Device::Type::kMars>> {
 public:
  using CudaRmsNormAddScaleRmsNorm<
      Runtime<Device::Type::kMars>>::CudaRmsNormAddScaleRmsNorm;
};

}  // namespace infini::ops

#endif
