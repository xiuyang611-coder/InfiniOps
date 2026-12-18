#ifndef INFINI_OPS_BASE_RMS_NORM_ADD_RMS_NORM_H_
#define INFINI_OPS_BASE_RMS_NORM_ADD_RMS_NORM_H_

#include <cassert>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Fused decode/prefill chain used by gemma4_unified decoder layers, with every
// stage replicating the corresponding standalone kernel bit-faithfully:
//   n = T(RMSNorm(input, weight1, eps));          // as RmsNorm
//   s = T(float(residual) + float(n));            // as Add
//   z = T(RMSNorm(s, weight2, eps));              // as RmsNorm
// `out_sum` receives s (the new residual stream), `out_norm` receives z.
// Custom operator: no single upstream counterpart; decomposition maps to
// torch `rms_norm` -> `add` -> `rms_norm` (see the PR alignment table).
class RmsNormAddRmsNorm : public Operator<RmsNormAddRmsNorm> {
 public:
  RmsNormAddRmsNorm(const Tensor input, const Tensor residual,
                    const Tensor weight1, const Tensor weight2, float eps,
                    Tensor out_sum, Tensor out_norm)
      : rows_{input.numel() / input.size(-1)},
        dim_{input.size(-1)},
        eps_{eps},
        dtype_{input.dtype()} {
    assert(input.ndim() == residual.ndim() && input.ndim() == out_sum.ndim() &&
           input.ndim() == out_norm.ndim() &&
           "`RmsNormAddRmsNorm` rank mismatch");
    assert(input.shape() == residual.shape() &&
           input.shape() == out_sum.shape() &&
           input.shape() == out_norm.shape() &&
           "`RmsNormAddRmsNorm` shape mismatch");
    assert(weight1.ndim() == 1 && weight1.size(0) == dim_ &&
           weight2.ndim() == 1 && weight2.size(0) == dim_ &&
           "`RmsNormAddRmsNorm` weight size mismatch");
    assert(
        input.dtype() == residual.dtype() && input.dtype() == weight1.dtype() &&
        input.dtype() == weight2.dtype() && input.dtype() == out_sum.dtype() &&
        input.dtype() == out_norm.dtype() &&
        "`RmsNormAddRmsNorm` dtype mismatch");
    assert(input.IsContiguous() && residual.IsContiguous() &&
           out_sum.IsContiguous() && out_norm.IsContiguous() &&
           weight1.IsContiguous() && weight2.IsContiguous() &&
           "`RmsNormAddRmsNorm` requires contiguous tensors");
    assert(input.device() == residual.device() &&
           input.device() == out_sum.device() &&
           "`RmsNormAddRmsNorm` device mismatch");
  }

  virtual void operator()(const Tensor input, const Tensor residual,
                          const Tensor weight1, const Tensor weight2, float eps,
                          Tensor out_sum, Tensor out_norm) const = 0;

 protected:
  Tensor::Size rows_{0};

  Tensor::Size dim_{0};

  float eps_{1e-6f};

  DataType dtype_;
};

}  // namespace infini::ops

#endif
