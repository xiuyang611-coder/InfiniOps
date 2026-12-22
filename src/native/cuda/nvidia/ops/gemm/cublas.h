#ifndef INFINI_OPS_NVIDIA_GEMM_CUBLAS_H_
#define INFINI_OPS_NVIDIA_GEMM_CUBLAS_H_

#include <cstdint>
#include <cstdlib>

#include "native/cuda/nvidia/blas.h"
#include "native/cuda/nvidia/ops/gemm/bf16_gemv.cuh"
#include "native/cuda/nvidia/ops/gemm/handle_owner.h"
#include "native/cuda/ops/gemm/blas.h"

namespace infini::ops {

template <>
class Operator<Gemm, Device::Type::kNvidia, 0>
    : public BlasGemm<Blas<Device::Type::kNvidia>> {
 public:
  template <typename... Tail>
  static bool supports(const Config& config, const Tensor a, const Tensor b,
                       const Tail&... tail) {
    static_assert(sizeof...(Tail) == 1 || sizeof...(Tail) == 6);
    const auto& y = std::get<sizeof...(Tail) - 1>(std::tie(tail...));
    return GemmConfig::SupportsMetadata(config, a, b, y);
  }

  Operator(const Tensor a, const Tensor b, const std::optional<Tensor> c,
           std::optional<float> alpha, std::optional<float> beta,
           std::optional<int> trans_a, std::optional<int> trans_b, Tensor y)
      : BlasGemm<Blas<Device::Type::kNvidia>>{a,    b,       c,       alpha,
                                              beta, trans_a, trans_b, y},
        handle_{NvidiaGemmHandle::Acquire(
            y.device().index(),
            static_cast<cublasMath_t>(
                CUBLAS_DEFAULT_MATH |
                CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION))} {}

  Operator(const Tensor a, const Tensor b, Tensor y)
      : Operator{a,
                 b,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 std::nullopt,
                 y} {}

  bool capture_safe() const override { return true; }

  using BlasGemm<Blas<Device::Type::kNvidia>>::operator();

  void operator()(const Tensor a, const Tensor b, const std::optional<Tensor> c,
                  std::optional<float> alpha, std::optional<float> beta,
                  std::optional<int> trans_a, std::optional<int> trans_b,
                  Tensor y) const override {
    static const bool gemv_disabled = [] {
      const char* v = std::getenv("INFINI_DISABLE_NVIDIA_GEMV");
      return v != nullptr && v[0] == '1';
    }();
    const float alpha_value = alpha.value_or(alpha_);
    const float beta_value = EffectiveBeta(c, beta);
    const int trans_a_value = trans_a.value_or(trans_a_);
    const int trans_b_value = trans_b.value_or(trans_b_);
    const bool aligned = ((reinterpret_cast<uintptr_t>(a.data()) |
                           reinterpret_cast<uintptr_t>(b.data()) |
                           reinterpret_cast<uintptr_t>(y.data())) &
                          15u) == 0;
    const bool use_gemv =
        !gemv_disabled && !c.has_value() && alpha_value == 1.0f &&
        beta_value == 0.0f && batch_count_ == 1 && m_ == 1 && k_ >= 1024 &&
        n_ >= 1024 && (k_ & 7) == 0 && ldb_ == k_ &&
        a.dtype() == DataType::kBFloat16 && b.dtype() == DataType::kBFloat16 &&
        y.dtype() == DataType::kBFloat16 && swaps_a_and_b() &&
        a_is_col_major() && !trans_a_value &&
        (b_is_col_major() == (trans_b_value != 0)) && aligned;
#if defined(__CUDACC__)
    if (use_gemv) {
      nvidia_gemv::LaunchBf16Gemv(b.data(), a.data(), y.data(),
                                  static_cast<int>(n_), static_cast<int>(k_),
                                  static_cast<cudaStream_t>(stream_));
      return;
    }
#else
    (void)use_gemv;
#endif
    BlasGemm<Blas<Device::Type::kNvidia>>::operator()(a, b, c, alpha, beta,
                                                      trans_a, trans_b, y);
  }

 protected:
  cublasHandle_t GetHandle() const override { return handle_->get(); }

 private:
  std::shared_ptr<NvidiaGemmHandle> handle_;
};

}  // namespace infini::ops

#endif
