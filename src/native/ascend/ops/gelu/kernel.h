#ifndef INFINI_OPS_ASCEND_GELU_KERNEL_H_
#define INFINI_OPS_ASCEND_GELU_KERNEL_H_

#include <cstdint>
#include <string>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_gelu.h"
#include "aclnnop/aclnn_gelu_v2.h"
#include "base/gelu.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

// ACLNN thin wrapper for `Gelu` (slot 0).
// `aclnnGeluV2` takes the approximation mode as an attribute:
//   0 -> "none" (erf-based), 1 -> "tanh" (gelu_pytorch_tanh, HF MLP semantics).
//
// Executed fresh on every call (per-call descriptors + executor, repeatable,
// stream-drained then destroyed). CANN 9.0/910B silently ignores
// `AclSet*TensorAddr` rebinds and re-planned executors for 16-bit kernels
// once cheaper buffer reuse was attempted; repeated calls intermittently
// consumed the previous call's buffers (fp32 unaffected). The per-call
// pattern is the canonical ACLNN usage and is immune to that defect at a
// negligible host cost. See triu/kernel.h for the full experiment matrix.
template <>
class Operator<Gelu, Device::Type::kAscend> : public Gelu {
 public:
  Operator(const Tensor input, const std::string approximate, Tensor out)
      : Gelu(input, approximate, out) {}

  bool capture_safe() const override { return false; }

  void operator()(const Tensor input, const std::string approximate,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    ascend::AclTensorCache in_cache(input);
    ascend::AclTensorCache out_cache(out);
    auto t_in = in_cache.get(const_cast<void*>(input.data()));
    auto t_out = out_cache.get(out.data());
    const int64_t mode = approximate == "tanh" ? 1 : 0;

    aclOpExecutor* executor = nullptr;
    uint64_t ws_size = 0;

    // Mode 0 (erf exact) uses the classic `aclnnGelu` kernel: the V2 mode-0
    // path shows ~1e-4 fp32 error against torch, while classic `aclnnGelu`
    // matches torch at fp32 tolerance. Mode 1 (tanh) uses `aclnnGeluV2`.
    if (mode == 0) {
      ascend::CheckAcl(
          aclnnGeluGetWorkspaceSize(t_in, t_out, &ws_size, &executor),
          "Gelu workspace query");
    } else {
      ascend::CheckAcl(
          aclnnGeluV2GetWorkspaceSize(t_in, mode, t_out, &ws_size, &executor),
          "GeluV2 workspace query");
    }
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor),
                     "Gelu repeatable executor");

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size, "gelu");
    if (mode == 0) {
      ascend::CheckAcl(aclnnGelu(arena.buf, ws_size, executor, stream),
                       "Gelu execution");
    } else {
      ascend::CheckAcl(aclnnGeluV2(arena.buf, ws_size, executor, stream),
                       "GeluV2 execution");
    }

    ascend::CheckAcl(aclrtSynchronizeDevice(), "Gelu device drain");

    if (ascend::IsAclRuntimeAlive()) {
      aclDestroyAclOpExecutor(executor);
    }
  }
};

}  // namespace infini::ops

#endif
