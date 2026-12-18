#ifndef INFINI_OPS_BASE_GELUTANH_AND_MUL_H_
#define INFINI_OPS_BASE_GELUTANH_AND_MUL_H_

#include "data_type.h"
#include "operator.h"

namespace infini::ops {

// Fused GELU(gelu_pytorch_tanh) * up over a packed [.., 2d] input:
//   out[.., j] = gelu_tanh(x[.., j]) * x[.., j + d]
// Interface/shape contract 1:1 aligned with vLLM
// `vllm/model_executor/layers/activation.py` `GeluAndMul`
// (torch.ops._C.gelu_tanh_and_mul). Numerics replicate the two-kernel
// Gelu(tanh) -> Mul sequence bit-faithfully: gelu computed in fp32, rounded
// back to T, then multiplied by the second half in fp32 and rounded to T.
class GelutanhAndMul : public Operator<GelutanhAndMul> {
 public:
  GelutanhAndMul(const Tensor input, Tensor out)
      : ndim_{out.ndim()},
        output_size_{out.numel()},
        input_type_{input.dtype()},
        out_type_{out.dtype()},
        input_shape_{input.shape()},
        out_shape_{out.shape()},
        input_strides_{input.strides()},
        out_strides_{out.strides()},
        hidden_size_{out.size(-1)},
        is_input_contiguous_{input.IsContiguous()},
        is_out_contiguous_{out.IsContiguous()} {
    assert(input.ndim() == out.ndim() &&
           "`GelutanhAndMul` requires input and output ranks to match");
    assert(input_type_ == out_type_ &&
           "`GelutanhAndMul` requires input and output dtypes to match");
    assert(input.size(-1) == 2 * hidden_size_ &&
           "`GelutanhAndMul` requires input last dimension to be twice the "
           "output last dimension");
    for (Tensor::Size i = 0; i + 1 < ndim_; ++i) {
      assert(input.size(i) == out.size(i) &&
             "`GelutanhAndMul` requires matching leading dimensions");
    }
  }

  virtual void operator()(const Tensor input, Tensor out) const = 0;

 protected:
  Tensor::Size ndim_{0};

  Tensor::Size output_size_{0};

  DataType input_type_;

  DataType out_type_;

  Tensor::Shape input_shape_;

  Tensor::Shape out_shape_;

  Tensor::Strides input_strides_;

  Tensor::Strides out_strides_;

  Tensor::Size hidden_size_{0};

  bool is_input_contiguous_{false};

  bool is_out_contiguous_{false};
};

}  // namespace infini::ops

#endif
