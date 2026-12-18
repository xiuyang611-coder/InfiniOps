#ifndef INFINI_OPS_MARS_GEMMA_QKV_POST_KERNEL_H_
#define INFINI_OPS_MARS_GEMMA_QKV_POST_KERNEL_H_

#include <utility>

#include "native/cuda/mars/caster.cuh"
#include "native/cuda/mars/runtime_.h"
#include "native/cuda/ops/gemma_qkv_post/kernel.h"

namespace infini::ops {

// mars `GemmaQkvPost` operator registration (slot 0).
template <>
class Operator<GemmaQkvPost, Device::Type::kMars>
    : public CudaGemmaQkvPost<Runtime<Device::Type::kMars>> {
 public:
  using CudaGemmaQkvPost<Runtime<Device::Type::kMars>>::CudaGemmaQkvPost;
};

}  // namespace infini::ops

#endif
