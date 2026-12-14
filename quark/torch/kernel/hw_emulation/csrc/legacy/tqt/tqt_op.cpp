//
// Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//

#include <math.h>
#include <torch/extension.h>

#include <cmath>
#include <iostream>

#ifdef USE_CUDA
#include <c10/cuda/CUDAGuard.h>
#endif

void tqt_backward_kernel(
  const int N, float* x, float* scale, float* quant_min, float* quant_max,
  float* grad_logt, float* grad_output
);

namespace {

// CPU implementation. Used both when CUDA is unavailable and when the
// inputs are CPU tensors at runtime under a CUDA build.
std::vector<at::Tensor> tqt_backward_cpu(
  const at::Tensor& x, const at::Tensor& scale, const at::Tensor& quant_max,
  const at::Tensor& quant_min, const at::Tensor& logt,
  const at::Tensor& grad_output
) {
  auto scaled_x = x / scale;
  // Half-to-even, matching the forward fake quantization.
  auto rounded_scaled_x = torch::round(scaled_x);
  auto is_lt_min = rounded_scaled_x < quant_min;
  auto is_gt_max = rounded_scaled_x > quant_max;
  auto is_ge_min_and_le_max = ~is_lt_min & ~is_gt_max;
  auto grad_logt = grad_output * scale * log(2);
  grad_logt = torch::where(
    is_ge_min_and_le_max, grad_logt * (rounded_scaled_x - scaled_x), grad_logt
  );
  grad_logt = torch::where(is_lt_min, grad_logt * quant_min, grad_logt);
  grad_logt = torch::where(is_gt_max, grad_logt * quant_max, grad_logt);
  grad_logt = grad_logt.sum().expand_as(logt);
  auto grad_x = grad_output.clone();
  grad_x = torch::where(is_ge_min_and_le_max, grad_x, 0 * grad_x);
  return {grad_x, grad_logt};
}

}  // namespace

std::vector<at::Tensor> tqt_backward(
  at::Tensor& x, at::Tensor& scale, at::Tensor& quant_max,
  at::Tensor& quant_min, at::Tensor& logt, at::Tensor& grad_output
) {
#ifdef USE_CUDA
  if (x.device().is_cpu()) {
    return tqt_backward_cpu(x, scale, quant_max, quant_min, logt, grad_output);
  }
  // The kernel indexes raw float buffers element-wise.
  TORCH_CHECK(
    x.scalar_type() == at::kFloat && scale.scalar_type() == at::kFloat &&
      grad_output.scalar_type() == at::kFloat,
    "tqt_backward: the CUDA path only supports float32 x, scale and "
    "grad_output"
  );
  auto x_contig = x.contiguous();
  // The kernel writes grad_x in place; never write into autograd's
  // grad_output, which may be shared or have zero strides.
  auto grad_x = grad_output.contiguous().clone();
  auto grad_logt = grad_x * scale * log(2);
  quant_max = quant_max.toType(at::kFloat);
  quant_min = quant_min.toType(at::kFloat);
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  tqt_backward_kernel(
    x_contig.numel(), x_contig.data_ptr<float>(), scale.data_ptr<float>(),
    quant_min.data_ptr<float>(), quant_max.data_ptr<float>(),
    grad_logt.data_ptr<float>(), grad_x.data_ptr<float>()
  );

  grad_logt = grad_logt.sum().expand_as(logt);
  return {grad_x, grad_logt};
#else
  return tqt_backward_cpu(x, scale, quant_max, quant_min, logt, grad_output);
#endif
}
