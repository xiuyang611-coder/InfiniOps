#ifndef INFINI_OPS_BASE_GEMMA_QKV_POST_H_
#define INFINI_OPS_BASE_GEMMA_QKV_POST_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {

// Fused decode-time q/k/v post-projection step for gemma4_unified (batch=1,
// seq=1):
//   q_out = RoPE(RMSNorm(q, q_weight)) -> out [num_heads, head_dim]
//   k_cache row at `pos` = RoPE(RMSNorm(k, k_weight)) (direct cache write)
//   v_cache row at `pos` = RMSNorm(v) (scale-free, no rope)
// Semantics replicate the engine op sequence bit-faithfully:
//   infini::ops::RmsNorm (fp32 accumulation, rsqrt(mean(x^2)+eps), (x*w)*rms,
//   cast back to T) followed by the GPT_NEOX half-split rotation (pairs
//   (i, i + head_dim/2), rotation in fp32 from the T-rounded norm output,
//   cos/sin read from T-typed tables) as in `RotaryEmbedding`.
// Rotation angle tables: `cos_table`/`sin_table` are [max_seq, head_dim/2]
// contiguous-row strided views of the packed [cos | sin] cache row layout.
// KV-cache tensors are views narrowed to the target token position, shape
// [1, kv_heads, 1, head_dim]; the op writes those rows (side effect).
class GemmaQkvPost : public Operator<GemmaQkvPost> {
 public:
  GemmaQkvPost(const Tensor q, const Tensor k, const Tensor v,
               const Tensor q_weight, const Tensor k_weight,
               const Tensor cos_table, const Tensor sin_table, const Tensor pos,
               const Tensor k_cache, const Tensor v_cache, float eps,
               Tensor out)
      : num_heads_{q.size(0)},
        kv_heads_{k.size(0)},
        head_dim_{q.size(1)},
        q_stride_head_{static_cast<Tensor::Stride>(q.stride(0))},
        k_stride_head_{static_cast<Tensor::Stride>(k.stride(0))},
        v_stride_head_{static_cast<Tensor::Stride>(v.stride(0))},
        o_stride_head_{static_cast<Tensor::Stride>(out.stride(0))},
        cos_stride_row_{static_cast<Tensor::Stride>(cos_table.stride(0))},
        sin_stride_row_{static_cast<Tensor::Stride>(sin_table.stride(0))},
        k_cache_stride_head_{static_cast<Tensor::Stride>(k_cache.stride(1))},
        v_cache_stride_head_{static_cast<Tensor::Stride>(v_cache.stride(1))},
        cache_cap_{k_cache.size(2)},
        k_cache_stride_seq_{static_cast<Tensor::Stride>(k_cache.stride(2))},
        v_cache_stride_seq_{static_cast<Tensor::Stride>(v_cache.stride(2))},
        eps_{eps},
        out_type_{out.dtype()},
        device_index_{out.device().index()} {
    assert(q.ndim() == 2 && k.ndim() == 2 && v.ndim() == 2 && out.ndim() == 2 &&
           "`GemmaQkvPost` expects q/k/v/out with 2 dimensions");
    assert(num_heads_ != 0 && kv_heads_ != 0 && num_heads_ % kv_heads_ == 0 &&
           head_dim_ != 0 && (head_dim_ % 2) == 0 &&
           "`GemmaQkvPost` geometry is invalid");
    assert(k.size(0) == kv_heads_ && k.size(1) == head_dim_ &&
           v.size(0) == kv_heads_ && v.size(1) == head_dim_ &&
           out.size(0) == num_heads_ && out.size(1) == head_dim_ &&
           "`GemmaQkvPost` tensor shapes do not match");
    assert(q_weight.ndim() == 1 && q_weight.size(0) == head_dim_ &&
           k_weight.ndim() == 1 && k_weight.size(0) == head_dim_ &&
           "`GemmaQkvPost` norm weights must be [head_dim]");
    assert(cos_table.ndim() == 2 && cos_table.size(1) == head_dim_ / 2 &&
           sin_table.ndim() == 2 && sin_table.size(1) == head_dim_ / 2 &&
           "`GemmaQkvPost` cos/sin tables must be [max_seq, head_dim/2]");
    assert(pos.dtype() == DataType::kInt64 && pos.numel() >= 1 &&
           "`GemmaQkvPost` requires int64 positions");
    assert(k_cache.ndim() == 4 && k_cache.size(1) == kv_heads_ &&
           k_cache.size(2) >= 1 && k_cache.size(3) == head_dim_ &&
           "`GemmaQkvPost` k_cache must be [1, kv_heads, cap>=1, head_dim]");
    assert(v_cache.ndim() == 4 && v_cache.size(1) == kv_heads_ &&
           v_cache.size(2) == cache_cap_ && v_cache.size(3) == head_dim_ &&
           "`GemmaQkvPost` v_cache must be [1, kv_heads, cap, head_dim]");
    assert(q.dtype() == k.dtype() && q.dtype() == v.dtype() &&
           q.dtype() == q_weight.dtype() && q.dtype() == k_weight.dtype() &&
           q.dtype() == cos_table.dtype() && q.dtype() == sin_table.dtype() &&
           q.dtype() == k_cache.dtype() && q.dtype() == v_cache.dtype() &&
           q.dtype() == out.dtype() &&
           "`GemmaQkvPost` requires all float tensors to share one dtype");
    assert(q.stride(1) == 1 && k.stride(1) == 1 && v.stride(1) == 1 &&
           out.stride(1) == 1 && cos_table.stride(1) == 1 &&
           sin_table.stride(1) == 1 && k_cache.stride(3) == 1 &&
           v_cache.stride(3) == 1 && q_weight.stride(0) == 1 &&
           k_weight.stride(0) == 1 &&
           "`GemmaQkvPost` requires unit inner strides");
    assert(q.device() == k.device() && q.device() == v.device() &&
           q.device() == out.device() && q.device() == k_cache.device() &&
           q.device() == v_cache.device() && q.device() == q_weight.device() &&
           q.device() == k_weight.device() && q.device() == pos.device() &&
           "`GemmaQkvPost` requires all tensors on one device");
  }

  virtual void operator()(const Tensor q, const Tensor k, const Tensor v,
                          const Tensor q_weight, const Tensor k_weight,
                          const Tensor cos_table, const Tensor sin_table,
                          const Tensor pos, const Tensor k_cache,
                          const Tensor v_cache, float eps,
                          Tensor out) const = 0;

 protected:
  Tensor::Size num_heads_;

  Tensor::Size kv_heads_;

  Tensor::Size head_dim_;

  Tensor::Stride q_stride_head_;

  Tensor::Stride k_stride_head_;

  Tensor::Stride v_stride_head_;

  Tensor::Stride o_stride_head_;

  Tensor::Stride cos_stride_row_;

  Tensor::Stride sin_stride_row_;

  Tensor::Stride k_cache_stride_head_;

  Tensor::Stride v_cache_stride_head_;

  Tensor::Size cache_cap_{1};

  Tensor::Stride k_cache_stride_seq_{0};

  Tensor::Stride v_cache_stride_seq_{0};

  float eps_{1e-6f};

  DataType out_type_;

  int device_index_{0};
};

}  // namespace infini::ops

#endif
