#ifndef INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_
#define INFINI_OPS_ASCEND_LAYER_NORM_KERNEL_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "acl/acl.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_copy.h"
#include "aclnnop/aclnn_layer_norm.h"
#include "base/layer_norm.h"
#include "native/ascend/common.h"
#include "native/ascend/error_.h"
#include "native/ascend/workspace_pool_.h"
#include "operator.h"

namespace infini::ops {

// ACLNN thin wrapper for `LayerNorm` (slot 0): inference LayerNorm over the
// last dimension with weight and optional bias (torch.nn.functional.layer_norm
// semantics; the vision patch tower uses eps=1e-5).
//
// Executed fresh on every call (per-call descriptors + repeatable executor,
// all executors drained on the stream and destroyed together). This avoids
// both the non-repeatable-executor ownership ambiguity ("consumed by CANN" is
// implementation-specific and was disproved for triu/tril) and the CANN
// 9.0/910B 16-bit rebind defect that makes cached-executor reuse unsafe (see
// triu/kernel.h for the experiment matrix). Staging copies for strided
// inputs/outputs use the same per-call ownership.
template <>
class Operator<LayerNorm, Device::Type::kAscend> : public LayerNorm {
 public:
  Operator(const Tensor input, const Tensor weight,
           const std::optional<Tensor> bias, float eps, Tensor out)
      : LayerNorm(input, weight, bias, eps, out), has_bias_(bias.has_value()) {
    assert(input.ndim() >= 1 && "`LayerNorm` Ascend path requires rank >= 1");
    assert(weight.ndim() == 1 && "`LayerNorm` weight must be 1-D");
    assert(input.strides().back() == 1 && out.strides().back() == 1 &&
           "`LayerNorm` Ascend path requires a contiguous last dimension");
    assert(weight.dtype() == input.dtype() &&
           "`LayerNorm` Ascend path requires weight dtype == input dtype");
    if (has_bias_) {
      assert(bias->ndim() == 1 && "`LayerNorm` bias must be 1-D");
      assert(bias->dtype() == input.dtype() &&
             "`LayerNorm` Ascend path requires bias dtype == input dtype");
    }

    dim_ = weight.numel();
    assert(dim_ > 0 && static_cast<int64_t>(input.shape().back()) == dim_ &&
           "`LayerNorm` normalizes over the last dimension (== weight numel)");
    tensor_bytes_ = input.numel() * kDataTypeToSize.at(input.dtype());

    needs_input_staging_ = !input.IsContiguous();
    needs_out_staging_ = !out.IsContiguous();

    normalized_shape_.assign(weight.shape().begin(), weight.shape().end());
    normalized_shape_arr_ =
        aclCreateIntArray(normalized_shape_.data(), normalized_shape_.size());
    assert(normalized_shape_arr_ != nullptr &&
           "`LayerNorm` normalizedShape creation failed");
  }

  ~Operator() {
    if (!ascend::IsAclRuntimeAlive()) return;

    if (normalized_shape_arr_) {
      aclDestroyIntArray(normalized_shape_arr_);
      normalized_shape_arr_ = nullptr;
    }
  }

  bool capture_safe() const override { return false; }

  void operator()(const Tensor input, const Tensor weight,
                  const std::optional<Tensor> bias, float eps,
                  Tensor out) const override {
    auto stream = static_cast<aclrtStream>(stream_);

    // Fresh descriptors every call; never mutate one after it has been handed
    // to an executor. The contiguous staging descriptors live for the whole
    // call and die only after the stream has been drained.
    ascend::AclTensorCache in_cache(input);
    ascend::AclTensorCache out_cache(out);
    std::optional<ascend::AclTensorCache> contig_in_cache;
    std::optional<ascend::AclTensorCache> contig_out_cache;

    std::vector<aclOpExecutor*> executors;

    aclTensor* t_in = nullptr;
    if (needs_input_staging_) {
      auto& staging = ascend::GetWorkspacePool().Ensure(stream, tensor_bytes_,
                                                        "layer_norm_input");
      contig_in_cache.emplace(
          std::vector<int64_t>(input.shape().begin(), input.shape().end()),
          ascend::ToAclDtype(input.dtype()), nullptr);
      t_in = contig_in_cache->get(staging.buf);
      EnqueueCopy(t_in, in_cache.get(const_cast<void*>(input.data())), stream,
                  executors);
    } else {
      t_in = in_cache.get(const_cast<void*>(input.data()));
    }

    ascend::AclTensorCache weight_cache(weight);
    std::optional<ascend::AclTensorCache> bias_cache;
    aclTensor* t_bias = nullptr;
    if (bias.has_value()) {
      bias_cache.emplace(bias.value());
      t_bias = bias_cache->get(const_cast<void*>(bias->data()));
    }

    aclTensor* t_out = out_cache.get(out.data());
    aclTensor* t_norm_out = t_out;
    if (needs_out_staging_) {
      auto& staging = ascend::GetWorkspacePool().Ensure(stream, tensor_bytes_,
                                                        "layer_norm_output");
      contig_out_cache.emplace(
          std::vector<int64_t>(out.shape().begin(), out.shape().end()),
          ascend::ToAclDtype(out.dtype()), nullptr);
      t_norm_out = contig_out_cache->get(staging.buf);
    }

    uint64_t ws_size = 0;
    aclOpExecutor* executor = nullptr;
    ascend::CheckAcl(aclnnLayerNormGetWorkspaceSize(
                         t_in, normalized_shape_arr_,
                         weight_cache.get(const_cast<void*>(weight.data())),
                         t_bias, static_cast<double>(eps), t_norm_out, nullptr,
                         nullptr, &ws_size, &executor),
                     "LayerNorm workspace query");
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor),
                     "LayerNorm repeatable executor");
    auto& arena =
        ascend::GetWorkspacePool().Ensure(stream, ws_size, "layer_norm");
    ascend::CheckAcl(aclnnLayerNorm(arena.buf, ws_size, executor, stream),
                     "LayerNorm execution");
    executors.push_back(executor);

    if (needs_out_staging_) {
      EnqueueCopy(t_out, t_norm_out, stream, executors);
    }

    ascend::CheckAcl(aclrtSynchronizeDevice(), "LayerNorm device drain");

    if (ascend::IsAclRuntimeAlive()) {
      for (auto* ep : executors) {
        aclDestroyAclOpExecutor(ep);
      }
    }
  }

 private:
  void EnqueueCopy(aclTensor* dst, aclTensor* src, aclrtStream stream,
                   std::vector<aclOpExecutor*>& executors) const {
    aclOpExecutor* executor = nullptr;
    uint64_t workspace_size = 0;
    ascend::CheckAcl(
        aclnnInplaceCopyGetWorkspaceSize(dst, src, &workspace_size, &executor),
        "LayerNorm copy workspace query");
    ascend::CheckAcl(aclSetAclOpExecutorRepeatable(executor),
                     "LayerNorm copy repeatable executor");
    auto& arena = ascend::GetWorkspacePool().Ensure(stream, workspace_size,
                                                    "layer_norm_copy");
    ascend::CheckAcl(
        aclnnInplaceCopy(arena.buf, workspace_size, executor, stream),
        "LayerNorm staging copy");
    executors.push_back(executor);
  }

  bool needs_input_staging_{false};
  bool needs_out_staging_{false};
  bool has_bias_{false};
  int64_t dim_{0};
  uint64_t tensor_bytes_{0};
  std::vector<int64_t> normalized_shape_;
  aclIntArray* normalized_shape_arr_{nullptr};
};

}  // namespace infini::ops

#endif
