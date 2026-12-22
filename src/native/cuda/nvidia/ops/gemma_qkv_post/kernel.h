#ifndef INFINI_OPS_NVIDIA_GEMMA_QKV_POST_KERNEL_H_
#define INFINI_OPS_NVIDIA_GEMMA_QKV_POST_KERNEL_H_

#include <utility>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "native/cuda/ops/gemma_qkv_post/kernel.h"

namespace infini::ops {

template <>
class Operator<GemmaQkvPost, Device::Type::kNvidia>
    : public CudaGemmaQkvPost<Runtime<Device::Type::kNvidia>> {
 public:
  using CudaGemmaQkvPost<Runtime<Device::Type::kNvidia>>::CudaGemmaQkvPost;
  bool capture_safe() const override { return true; }
};

}  // namespace infini::ops

#endif
