// SPDX-License-Identifier: Apache-2.0
// Derived from vllm-project/humming (Apache-2.0) csrc/launcher/torch_api.h.
// Modified by Ora Computing (2026) to add torch_narrow, make_tensor_from_blob,
// and torch_zero_ helpers for standalone ora-vllm exact-wire dispatch.

#pragma once

#include <cstdint>

#ifndef USE_TORCH_STABLE_API
#define USE_TORCH_STABLE_API 0
#endif

#if USE_TORCH_STABLE_API

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor_inl.h>

using Tensor = torch::stable::Tensor;
using IntArrayRef = torch::headeronly::IntHeaderOnlyArrayRef;
using ScalarType = torch::headeronly::ScalarType;
using Device = torch::stable::Device;
using DeviceType = torch::headeronly::DeviceType;
using CudaDeviceGuard = torch::stable::accelerator::DeviceGuard;

#define ASSERT_CHECK STD_TORCH_CHECK
#define COMMON_TORCH_LIBRARY STABLE_TORCH_LIBRARY
#define COMMON_TORCH_LIBRARY_IMPL STABLE_TORCH_LIBRARY_IMPL
#define COMMON_TORCH_BOX TORCH_BOX
#define DTYPE_TO_STRING torch::headeronly::toString

inline Tensor torch_empty(IntArrayRef shape, ScalarType dtype, Device device) {
  return torch::stable::empty(shape, dtype, std::nullopt, device, std::nullopt, std::nullopt);
};
inline Tensor torch_view_shape(const Tensor tensor, IntArrayRef shape) {
  return torch::stable::view(tensor, shape);
};
inline Tensor torch_contiguous(const Tensor tensor) {
  return torch::stable::contiguous(tensor);
};
inline Tensor torch_narrow(Tensor tensor, int64_t dim, int64_t start, int64_t length) {
  return torch::stable::narrow(tensor, dim, start, length);
};
inline Tensor make_tensor_from_blob(
    void *data, IntArrayRef sizes, IntArrayRef strides, Device device, ScalarType dtype) {
  return torch::stable::from_blob(data, sizes, strides, device, dtype);
};
inline void torch_zero_(Tensor &tensor) {
  (void)torch::stable::zero_(tensor);
};

#else

#include <ATen/EmptyTensor.h>
#include <ATen/core/Tensor.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/from_blob.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/library.h>

using Tensor = at::Tensor;
using IntArrayRef = at::IntArrayRef;
using ScalarType = at::ScalarType;
using Device = at::Device;
using DeviceType = c10::DeviceType;
using CudaDeviceGuard = c10::cuda::CUDAGuard;

#define ASSERT_CHECK TORCH_CHECK
#define COMMON_TORCH_LIBRARY TORCH_LIBRARY
#define COMMON_TORCH_LIBRARY_IMPL TORCH_LIBRARY_IMPL
#define COMMON_TORCH_BOX
#define DTYPE_TO_STRING at::toString

inline Tensor torch_empty(IntArrayRef shape, ScalarType dtype, Device device) {
  return at::empty(shape, dtype, std::nullopt, device, std::nullopt, std::nullopt);
};
inline Tensor torch_view_shape(const Tensor tensor, IntArrayRef shape) {
  return tensor.view(shape);
};
inline Tensor torch_contiguous(const Tensor tensor) {
  return tensor.contiguous();
};
inline Tensor torch_narrow(Tensor tensor, int64_t dim, int64_t start, int64_t length) {
  return tensor.narrow(dim, start, length);
};
inline Tensor make_tensor_from_blob(
    void *data, IntArrayRef sizes, IntArrayRef strides, Device device, ScalarType dtype) {
  return at::from_blob(data, sizes, strides, at::TensorOptions().dtype(dtype).device(device));
};
inline void torch_zero_(Tensor &tensor) {
  (void)tensor.zero_();
};

#endif

inline void check_tensor_data_alignment(const Tensor &tensor, const char *name, uintptr_t alignment = 16) {
  ASSERT_CHECK(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % alignment == 0, name, ".data_ptr() must be ", alignment, "-byte aligned");
}

inline int64_t scalar_type_element_size(ScalarType st) {
  switch (st) {
    case ScalarType::Byte:
    case ScalarType::Char:
    case ScalarType::Bool:
    case ScalarType::Float8_e4m3fn:
    case ScalarType::Float8_e5m2:
    case ScalarType::Float8_e8m0fnu:
      return 1;
    case ScalarType::Short:
    case ScalarType::Half:
    case ScalarType::BFloat16:
      return 2;
    case ScalarType::Int:
    case ScalarType::Float:
      return 4;
    case ScalarType::Long:
    case ScalarType::Double:
      return 8;
    default:
      ASSERT_CHECK(false, "unsupported scalar type for byte-span check: ", DTYPE_TO_STRING(st));
      return 0;
  }
}
