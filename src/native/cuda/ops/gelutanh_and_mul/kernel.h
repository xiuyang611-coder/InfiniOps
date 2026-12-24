#ifndef INFINI_OPS_CUDA_GELUTANH_AND_MUL_KERNEL_H_
#define INFINI_OPS_CUDA_GELUTANH_AND_MUL_KERNEL_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "base/gelutanh_and_mul.h"
#include "common/generic_utils.h"
#include "native/cuda/device_buffer.h"
#include "native/cuda/ops/gelutanh_and_mul/kernel.cuh"
#include "native/cuda/runtime_utils.h"

namespace infini::ops {

template <typename Backend>
class CudaGelutanhAndMul : public GelutanhAndMul {
 public:
  CudaGelutanhAndMul(const Tensor input, Tensor out)
      : GelutanhAndMul{input, out} {
    if (output_size_ == 0 || (is_input_contiguous_ && is_out_contiguous_))
      return;

    size_t shape_size = ndim_ * sizeof(*d_input_shape_);
    size_t strides_size = ndim_ * sizeof(*d_input_strides_);

    const size_t metadata_size = 2 * (shape_size + strides_size);
    std::vector<std::byte> metadata(metadata_size);

    auto* d_metadata_ = metadata_.Allocate(metadata_size);

    size_t offset = 0;
    d_input_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_shape_.data(), shape_size);
    offset += shape_size;

    d_out_shape_ = reinterpret_cast<Tensor::Size*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_shape_.data(), shape_size);
    offset += shape_size;

    d_input_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, input_strides_.data(), strides_size);
    offset += strides_size;

    d_out_strides_ = reinterpret_cast<Tensor::Stride*>(d_metadata_ + offset);
    std::memcpy(metadata.data() + offset, out_strides_.data(), strides_size);

    if (Backend::Memcpy(d_metadata_, metadata.data(), metadata_size,
                        Backend::kMemcpyHostToDevice) != Backend::kSuccess)
      throw std::runtime_error("CudaGelutanhAndMul metadata copy failed");
  }

  void operator()(const Tensor input, Tensor out) const override {
    if (output_size_ == 0) {
      return;
    }

    auto cuda_stream =
        static_cast<typename Backend::Stream>(stream_ ? stream_ : 0);
#if defined(INFINI_OPS_MARS_CASTER__H_) || defined(INFINI_OPS_NVIDIA_CASTER__H_)
    if (is_input_contiguous_ && is_out_contiguous_ &&
        out_type_ == DataType::kBFloat16 && (hidden_size_ & 7) == 0 &&
        (output_size_ & 7) == 0 &&
        (((reinterpret_cast<uintptr_t>(out.data()) |
           reinterpret_cast<uintptr_t>(input.data())) &
          15u) == 0)) {
      const size_t output_size8 = output_size_ >> 3;
      const size_t hidden_size8 = hidden_size_ >> 3;
      const unsigned int threads = static_cast<unsigned int>(
          std::min<size_t>(256, output_size8));
      const unsigned int blocks = static_cast<unsigned int>(
          utils::CeilDiv(output_size8, static_cast<size_t>(threads)));
#if defined(INFINI_OPS_MARS_CASTER__H_)
      if constexpr (Backend::kDeviceType == Device::Type::kMars) {
        GelutanhAndMulBf16U4Kernel<Backend::kDeviceType, __hpcc_bfloat16,
                                   __hpcc_bfloat162>
            <<<blocks, threads, 0, cuda_stream>>>(
                reinterpret_cast<uint4*>(out.data()),
                reinterpret_cast<const uint4*>(input.data()), output_size8,
                hidden_size8);
        return;
      }
#endif
#if defined(INFINI_OPS_NVIDIA_CASTER__H_)
      if constexpr (Backend::kDeviceType == Device::Type::kNvidia) {
        GelutanhAndMulBf16U4Kernel<Backend::kDeviceType, __nv_bfloat16,
                                   __nv_bfloat162>
            <<<blocks, threads, 0, cuda_stream>>>(
                reinterpret_cast<uint4*>(out.data()),
                reinterpret_cast<const uint4*>(input.data()), output_size8,
                hidden_size8);
        return;
      }
#endif
    }
#endif

    DispatchFunc<AllFloatTypes, AllCudaBlockSizes>(
        {static_cast<int64_t>(out_type_), block_size_},
        [&](auto list_tag) {
          using T = TypeMapType<Backend::kDeviceType, ListGet<0>(list_tag)>;
          constexpr int kBlockSize = ListGet<1>(list_tag);

          dim3 blockDims(
              std::min(static_cast<Tensor::Size>(block_size_), output_size_));
          dim3 gridDims(utils::CeilDiv(output_size_, blockDims.x));

          T* d_out = reinterpret_cast<T*>(out.data());
          const T* d_input = reinterpret_cast<const T*>(input.data());
          GelutanhAndMulKernel<Backend::kDeviceType, T, kBlockSize>
              <<<gridDims, blockDims, 0, cuda_stream>>>(
                  d_out, d_input, d_out_shape_, d_input_shape_, d_out_strides_,
                  d_input_strides_, output_size_, ndim_, hidden_size_,
                  is_out_contiguous_, is_input_contiguous_);
        },
        "CudaGelutanhAndMul::operator()");
  }

 private:
  const int block_size_ =
      RuntimeUtils<Backend::kDeviceType>::GetOptimalBlockSize();
  CudaDeviceBuffer<Backend> metadata_;

  Tensor::Size* d_input_shape_{nullptr};
  Tensor::Size* d_out_shape_{nullptr};
  Tensor::Stride* d_input_strides_{nullptr};
  Tensor::Stride* d_out_strides_{nullptr};
};

}  // namespace infini::ops

#endif
