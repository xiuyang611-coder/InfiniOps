#ifndef INFINI_OPS_BASE_RMS_NORM_ADD_SCALE_RMS_NORM_H_
#define INFINI_OPS_BASE_RMS_NORM_ADD_SCALE_RMS_NORM_H_

#include <cassert>

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Fused cross-layer decoder tail: every stage replicates the corresponding
// standalone kernel bit-faithfully:
//   n = T(RMSNorm(input, weight1, eps));   // as RmsNorm
//   s = T(float(residual) + float(n));     // as Add
//   y = T(float(s) * scalar);              // as Mul with a dtype-rounded
//   scalar z = T(RMSNorm(y, weight2, eps));       // as RmsNorm
// `out_scaled` receives y (the new residual stream), `out_norm` receives z
// (the next layer's normalized input). Custom operator with no single upstream
// counterpart; decomposition maps to torch `rms_norm` -> `add` -> scalar `mul`
// -> `rms_norm` (see the PR alignment table).
class RmsNormAddScaleRmsNorm : public Operator<RmsNormAddScaleRmsNorm> {
 public:
  RmsNormAddScaleRmsNorm(const Tensor input, const Tensor residual,
                         const Tensor weight1, const Tensor weight2, float eps,
                         float scalar, Tensor out_scaled, Tensor out_norm)
      : rows_{input.numel() / input.size(-1)},
        dim_{input.size(-1)},
        eps_{eps},
        scalar_{scalar},
        dtype_{input.dtype()} {
    assert(input.ndim() == residual.ndim() &&
           input.ndim() == out_scaled.ndim() &&
           input.ndim() == out_norm.ndim() &&
           "`RmsNormAddScaleRmsNorm` rank mismatch");
    assert(input.shape() == residual.shape() &&
           input.shape() == out_scaled.shape() &&
           input.shape() == out_norm.shape() &&
           "`RmsNormAddScaleRmsNorm` shape mismatch");
    assert(weight1.ndim() == 1 && weight1.size(0) == dim_ &&
           weight2.ndim() == 1 && weight2.size(0) == dim_ &&
           "`RmsNormAddScaleRmsNorm` weight size mismatch");
    assert(input.dtype() == residual.dtype() &&
           input.dtype() == weight1.dtype() &&
           input.dtype() == weight2.dtype() &&
           input.dtype() == out_scaled.dtype() &&
           input.dtype() == out_norm.dtype() &&
           "`RmsNormAddScaleRmsNorm` dtype mismatch");
    assert(input.IsContiguous() && residual.IsContiguous() &&
           out_scaled.IsContiguous() && out_norm.IsContiguous() &&
           weight1.IsContiguous() && weight2.IsContiguous() &&
           "`RmsNormAddScaleRmsNorm` requires contiguous tensors");
    assert(input.device() == residual.device() &&
           input.device() == out_scaled.device() &&
           "`RmsNormAddScaleRmsNorm` device mismatch");
  }

  virtual void operator()(const Tensor input, const Tensor residual,
                          const Tensor weight1, const Tensor weight2, float eps,
                          float scalar, Tensor out_scaled,
                          Tensor out_norm) const = 0;

 protected:
  Tensor::Size rows_{0};

  Tensor::Size dim_{0};

  float eps_{1e-6f};

  float scalar_{1.0f};

  DataType dtype_;
};

}  // namespace infini::ops

#endif
