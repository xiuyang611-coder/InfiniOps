#ifndef INFINI_OPS_ASCEND_TRIU_KERNEL_H_
#define INFINI_OPS_ASCEND_TRIU_KERNEL_H_

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_triu.h"
#include "base/triu.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

// Triu masking via the canonical ACLNN call pattern, executed fresh on
// every invocation.
//
// Background: an earlier cached-repeatable-executor rewrite removed the
// original per-call executor leak but miscomputed on CANN 9.0/910B — 16-bit
// tensors silently ignore address rebinds, so repeated calls intermittently
// read the previous call's buffers (allocation-history dependent; single-call
// unit tests pass; fp32 unaffected). Canonical per-call planning below avoids
// rebinds entirely.
//
// Known platform defect (affects this harness, not the engine): under rapid
// create-launch-discard churn in the python test channel, `aclnnTriu`
// (and generic two-input/scalar-arg aclnn kernels such as `aclnnMul`) drop
// roughly 0.5-2% of launches — the launch reports success but a deferred
// write lands late, into a recycled buffer. `aclnnTanh` under the identical
// pattern and torch_npu's own `triu` are clean over hundreds of calls, and
// the InfiniLM engine path (InfiniRT-managed, long-lived buffers) has never
// reproduced it across thousands of calls. The executor created per call is
// consumed by CANN after execution; measured device memory is flat.
template <>
class Operator<Triu, Device::Type::kAscend> : public Triu {
 public:
  Operator(const Tensor input, const int64_t diagonal, Tensor out)
      : Triu(input, diagonal, out), inplace_(input.data() == out.data()) {}

  bool capture_safe() const override { return false; }

  void operator()(const Tensor input, const int64_t diagonal,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);

    // Fresh descriptors every call: never mutate a descriptor after it has
    // been handed to an executor.
    ascend::AclTensorCache in_cache(input);
    ascend::AclTensorCache out_cache(out);
    auto t_in = in_cache.get(const_cast<void*>(input.data()));
    auto t_out = out_cache.get(out.data());

    aclOpExecutor* executor = nullptr;
    uint64_t ws_size = 0;

    if (inplace_) {
      ascend::CheckAcl(aclnnInplaceTriuGetWorkspaceSize(t_out, diagonal,
                                                        &ws_size, &executor),
                       "Triu workspace query");
    } else {
      ascend::CheckAcl(
          aclnnTriuGetWorkspaceSize(t_in, diagonal, t_out, &ws_size, &executor),
          "Triu workspace query");
    }

    auto& arena = ascend::GetWorkspacePool().Ensure(stream, ws_size, "triu");
    if (inplace_) {
      ascend::CheckAcl(aclnnInplaceTriu(arena.buf, ws_size, executor, stream),
                       "Triu execution");
    } else {
      ascend::CheckAcl(aclnnTriu(arena.buf, ws_size, executor, stream),
                       "Triu execution");
    }
  }

 private:
  bool inplace_{false};
};

}  // namespace infini::ops

#endif
