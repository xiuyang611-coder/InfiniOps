#ifndef INFINI_OPS_BASE_GEMMA_SOFTMAX_GEMV_H_
#define INFINI_OPS_BASE_GEMMA_SOFTMAX_GEMV_H_

#include <cassert>

#include "operator.h"

namespace infini::ops {

// Fused decode-time softmax + attention-output GEMV for gemma4_unified
// (batch=1, seq=1). Replaces the Softmax -> Gemm pair of the decode attention
// core with one kernel:
//   p_h = softmax(scores_h)                      (row-wise, fp32 internals)
//   out_h = sum_j p_h[j] * V[h / group, j, :]    (fp32 accumulation)
// `scores` is [num_heads, kv_len] row-major: the head-major flattening of the
// engine attn_weight tensor [kv_heads, group, kv_len] (group =
// num_heads/kv_heads). `v` is [kv_heads, kv_len, value_dim] with an arbitrary
// head stride (a KV-cache slice view) and unit innermost stride. `out` is
// [num_heads, value_dim].
//
// Numerics replicate the engine op sequence kernel-boundary for
// kernel-boundary: per-row fp32 max and fp32 sum over expf; e_j is rounded to
// T before the final division (as in `Softmax` which stores exp to the output
// buffer first); p_j = T(float(e_j) / sum). The GEMV accumulates in fp32 over
// `kGemvSplits` kv interleavings and rounds once to T on store (the same
// rounding boundary as the batched `Gemm` second matmul). `vec` selects the
// GEMV load width (1 or 2 elements per thread; performance tuning of the
// kernels, 2 requires value_dim even).
class GemmaSoftmaxGemv : public Operator<GemmaSoftmaxGemv> {
 public:
  GemmaSoftmaxGemv(const Tensor scores, const Tensor v, const int64_t vec,
                   Tensor out)
      : num_heads_{scores.size(0)},
        kv_len_{scores.size(1)},
        kv_heads_{v.size(0)},
        value_dim_{v.size(2)},
        scores_stride_row_{static_cast<Tensor::Stride>(scores.stride(0))},
        v_stride_head_{static_cast<Tensor::Stride>(v.stride(0))},
        v_stride_row_{static_cast<Tensor::Stride>(v.stride(1))},
        o_stride_head_{static_cast<Tensor::Stride>(out.stride(0))},
        vec_{vec},
        out_type_{out.dtype()},
        device_index_{out.device().index()} {
    assert(scores.ndim() == 2 && v.ndim() == 3 && out.ndim() == 2 &&
           "`GemmaSoftmaxGemv` expects scores/out with 2 and v with 3 "
           "dimensions");
    assert(num_heads_ != 0 && kv_heads_ != 0 && num_heads_ % kv_heads_ == 0 &&
           kv_len_ != 0 && value_dim_ != 0 &&
           "`GemmaSoftmaxGemv` geometry is invalid");
    assert(
        kv_len_ <= kMaxKvLen &&
        "`GemmaSoftmaxGemv` kv_len exceeds the static attention cache bound");
    assert(v.size(1) == kv_len_ && out.size(0) == num_heads_ &&
           out.size(1) == value_dim_ &&
           "`GemmaSoftmaxGemv` tensor shapes do not match");
    assert((vec_ == 1 || vec_ == 2) && "`GemmaSoftmaxGemv` vec must be 1 or 2");
    assert(value_dim_ % static_cast<Tensor::Size>(vec_) == 0 &&
           "`GemmaSoftmaxGemv` value_dim must be divisible by vec");
    assert(scores.stride(1) == 1 && v.stride(2) == 1 && out.stride(1) == 1 &&
           "`GemmaSoftmaxGemv` requires unit inner strides");
    assert(scores.dtype() == v.dtype() && scores.dtype() == out.dtype() &&
           "`GemmaSoftmaxGemv` requires scores/v/out to share one dtype");
    assert(scores.device() == v.device() && scores.device() == out.device() &&
           "`GemmaSoftmaxGemv` requires all tensors on one device");
  }

  virtual void operator()(const Tensor scores, const Tensor v,
                          const int64_t vec, Tensor out) const = 0;

  // Upper bound of the decode key/value length (static cache capacity).
  static constexpr Tensor::Size kMaxKvLen = 4096;

  // kv interleavings of the GEMV stage (launch geometry constant).
  static constexpr int kGemvSplits = 8;

 protected:
  Tensor::Size num_heads_;

  Tensor::Size kv_len_;

  Tensor::Size kv_heads_;

  Tensor::Size value_dim_;

  Tensor::Stride scores_stride_row_;

  Tensor::Stride v_stride_head_;

  Tensor::Stride v_stride_row_;

  Tensor::Stride o_stride_head_;

  int64_t vec_{1};

  DataType out_type_;

  int device_index_{0};
};

}  // namespace infini::ops

#endif
