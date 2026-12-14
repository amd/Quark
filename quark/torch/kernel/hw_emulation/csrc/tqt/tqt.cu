//
// Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//

#include "cu_utils.h"

__global__ static void _tqt_backward_kernel(
  const int N, float *x, float *scale, float *quant_min, float *quant_max,
  float *grad_logt, float *grad_output
) {
  QUARK_KERNEL_LOOP(idx, N) {
    float scaled_x = x[idx] / *scale;
    // Half-to-even, matching the forward fake quantization.
    float rounded_scaled_x = nearbyintf(scaled_x);

    if (rounded_scaled_x < *quant_min) {
      grad_logt[idx] *= *quant_min;
      grad_output[idx] = 0;
    } else if (rounded_scaled_x > *quant_max) {
      grad_logt[idx] *= *quant_max;
      grad_output[idx] = 0;
    } else {
      grad_logt[idx] *= (rounded_scaled_x - scaled_x);
    }
  }
}

void tqt_backward_kernel(
  const int N, float *x, float *scale, float *quant_min, float *quant_max,
  float *grad_logt, float *grad_output
) {
  if (N == 0) {
    return;
  }
  _tqt_backward_kernel<<<QUARK_GET_BLOCKS(N), QUARK_CUDA_NUM_THREADS>>>(
    N, x, scale, quant_min, quant_max, grad_logt, grad_output
  );
}
