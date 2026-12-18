#ifndef INFINI_OPS_ASCEND_TANH_KERNEL_H_
#define INFINI_OPS_ASCEND_TANH_KERNEL_H_

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_tanh.h"
#include "base/tanh.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

// ACLNN thin wrapper for `Tanh` (slot 0, torch.tanh semantics).
//
// Executed fresh on every call (per-call descriptors + executor, repeatable,
// stream-drained then destroyed). CANN 9.0/910B silently ignores
// `AclSet*TensorAddr` rebinds for 16-bit kernels once cheaper buffer reuse
// was attempted — the second call of the same geometry read the first
// call's buffers (fp32 unaffected). See triu/kernel.h for the full matrix.
template <>
class Operator<Tanh, Device::Type::kAscend> : public Tanh {
 public:
  Operator(const Tensor input, Tensor out) : Tanh(input, out) {}

  bool capture_safe() const override { return false; }

  void operator()(const Tensor input, Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);
    ascend::AclTensorCache in_cache(input);
    ascend::AclTensorCache out_cache(out);
    auto t_in = in_cache.get(const_cast<void*>(input.data()));
    auto t_out = out_cache.get(out.data());

    aclOpExecutor* executor = nullptr;
    uint64_t ws_size = 0;
    ascend::CheckAcl(
        aclnnTanhGetWorkspaceSize(t_in, t_out, &ws_size, &executor),
        "Tanh workspace query");
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor),
                     "Tanh repeatable executor");

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size, "tanh");
    ascend::CheckAcl(aclnnTanh(arena.buf, ws_size, executor, stream),
                     "Tanh execution");

    ascend::CheckAcl(aclrtSynchronizeDevice(), "Tanh device drain");

    if (ascend::IsAclRuntimeAlive()) {
      aclDestroyAclOpExecutor(executor);
    }
  }
};

}  // namespace infini::ops

#endif
