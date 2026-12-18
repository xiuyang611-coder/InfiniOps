#ifndef INFINI_OPS_METAX_GEMMA_QKV_POST_KERNEL_H_
#define INFINI_OPS_METAX_GEMMA_QKV_POST_KERNEL_H_

#include <utility>

#include "native/cuda/metax/caster.cuh"
#include "native/cuda/metax/runtime_.h"
#include "native/cuda/ops/gemma_qkv_post/kernel.h"

namespace infini::ops {

// metax `GemmaQkvPost` operator registration (slot 0).
template <>
class Operator<GemmaQkvPost, Device::Type::kMetax>
    : public CudaGemmaQkvPost<Runtime<Device::Type::kMetax>> {
 public:
  using CudaGemmaQkvPost<Runtime<Device::Type::kMetax>>::CudaGemmaQkvPost;
};

}  // namespace infini::ops

#endif
