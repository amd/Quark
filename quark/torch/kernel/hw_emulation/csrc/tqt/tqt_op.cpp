//
// Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Stable ABI version for pre-compiled distribution.
//

#include <math.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/macros/Macros.h>

#include <cmath>
#include <stdexcept>
#include <tuple>

#include "device_guard.h"
#include "stable_ops.h"

#ifdef USE_CUDA
void tqt_backward_kernel(
  const int N, float* x, float* scale, float* quant_min, float* quant_max,
  float* grad_logt, float* grad_output
);
#endif

namespace quark {
namespace hw_emulation {

namespace ops = quark::torch_stable;

namespace {

// CPU path expressed in stable-ABI ops; used for CPU inputs under any build.
std::tuple<torch::stable::Tensor, torch::stable::Tensor> tqt_backward_cpu(
  const torch::stable::Tensor& x, const torch::stable::Tensor& scale,
  const torch::stable::Tensor& quant_max,
  const torch::stable::Tensor& quant_min, const torch::stable::Tensor& logt,
  const torch::stable::Tensor& grad_output
) {
  auto scaled_x = ops::div(x, scale);
  // Half-to-even, matching the forward fake quantization.
  auto rounded_scaled_x = ops::round(scaled_x);

  auto is_lt_min = ops::lt(rounded_scaled_x, quant_min);
  auto is_gt_max = ops::gt(rounded_scaled_x, quant_max);
  auto is_ge_min_and_le_max =
    ops::logical_and(ops::logical_not(is_lt_min), ops::logical_not(is_gt_max));

  auto log2_val = ops::full_like(scale, log(2.0));
  auto grad_logt_result = ops::mul(ops::mul(grad_output, scale), log2_val);

  auto diff_rounded = ops::sub(rounded_scaled_x, scaled_x);
  auto grad_logt_in_range = ops::mul(grad_logt_result, diff_rounded);
  grad_logt_result =
    ops::where(is_ge_min_and_le_max, grad_logt_in_range, grad_logt_result);

  auto grad_logt_lt_min = ops::mul(grad_logt_result, quant_min);
  grad_logt_result = ops::where(is_lt_min, grad_logt_lt_min, grad_logt_result);

  auto grad_logt_gt_max = ops::mul(grad_logt_result, quant_max);
  grad_logt_result = ops::where(is_gt_max, grad_logt_gt_max, grad_logt_result);

  auto sum_grad_logt = ::torch::stable::sum(grad_logt_result);
  grad_logt_result = ops::expand_as(sum_grad_logt, logt);

  auto grad_x = ::torch::stable::clone(grad_output);
  auto zero_grad = ops::zeros_like(grad_x);
  grad_x = ops::where(is_ge_min_and_le_max, grad_x, zero_grad);

  return std::make_tuple(grad_x, grad_logt_result);
}

}  // namespace

std::tuple<torch::stable::Tensor, torch::stable::Tensor> tqt_backward_impl(
  const torch::stable::Tensor& x, const torch::stable::Tensor& scale,
  const torch::stable::Tensor& quant_max,
  const torch::stable::Tensor& quant_min, const torch::stable::Tensor& logt,
  torch::stable::Tensor& grad_output
) {
#ifdef USE_CUDA
  if (x.is_cpu()) {
    return tqt_backward_cpu(x, scale, quant_max, quant_min, logt, grad_output);
  }
  quark::OptionalDeviceGuard device_guard(x);

  // The kernel indexes raw float buffers element-wise.
  constexpr auto kFloat = torch::headeronly::ScalarType::Float;
  STD_TORCH_CHECK(
    x.scalar_type() == kFloat && scale.scalar_type() == kFloat &&
      grad_output.scalar_type() == kFloat,
    "tqt_backward: the CUDA path only supports float32 x, scale and "
    "grad_output"
  );
  auto x_contig = ::torch::stable::contiguous(x);
  // The kernel writes grad_x in place; never write into autograd's
  // grad_output, which may be shared or have zero strides.
  auto grad_x =
    ::torch::stable::clone(::torch::stable::contiguous(grad_output));

  auto log2_val = ops::full_like(scale, log(2.0));
  auto grad_logt_result = ops::mul(ops::mul(grad_x, scale), log2_val);

  auto quant_max_float = ::torch::stable::to(quant_max, kFloat);
  auto quant_min_float = ::torch::stable::to(quant_min, kFloat);

  tqt_backward_kernel(
    static_cast<int>(x_contig.numel()),
    static_cast<float*>(x_contig.data_ptr()),
    static_cast<float*>(const_cast<void*>(scale.data_ptr())),
    static_cast<float*>(quant_min_float.data_ptr()),
    static_cast<float*>(quant_max_float.data_ptr()),
    static_cast<float*>(grad_logt_result.data_ptr()),
    static_cast<float*>(grad_x.data_ptr())
  );

  auto sum_grad_logt = ::torch::stable::sum(grad_logt_result);
  grad_logt_result = ops::expand_as(sum_grad_logt, logt);

  return std::make_tuple(grad_x, grad_logt_result);
#else
  return tqt_backward_cpu(x, scale, quant_max, quant_min, logt, grad_output);
#endif
}

}  // namespace hw_emulation
}  // namespace quark
