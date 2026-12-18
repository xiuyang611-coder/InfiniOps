#ifndef INFINI_OPS_METAX_RMS_NORM_ADD_SCALE_RMS_NORM_KERNEL_H_
#define INFINI_OPS_METAX_RMS_NORM_ADD_SCALE_RMS_NORM_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/rms_norm_add_scale_rms_norm/kernel.h"

namespace infini::ops {

template <>
class Operator<RmsNormAddScaleRmsNorm, Device::Type::kMetax>
    : public CudaRmsNormAddScaleRmsNorm<Runtime<Device::Type::kMetax>> {
 public:
  using CudaRmsNormAddScaleRmsNorm<
      Runtime<Device::Type::kMetax>>::CudaRmsNormAddScaleRmsNorm;
};

}  // namespace infini::ops

#endif
