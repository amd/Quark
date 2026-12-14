//
// Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//

#pragma once

#include <stdint.h>

namespace quark_onnx {

typedef union value_convert_gpu {
  uint32_t u;
  int32_t i;
  float f;
} value_convert_gpu_t;

inline __device__ uint32_t f_to_u_gpu(float data) {
  value_convert_gpu_t vc{};
  vc.f = data;
  return vc.u;
}

inline __device__ float u_to_f_gpu(uint32_t data) {
  value_convert_gpu_t vc{};
  vc.u = data;
  return vc.f;
}

// fp32->bf16 round-to-nearest-even constants.
constexpr uint32_t kBf16RoundingBit_gpu = 0x00008000u;
constexpr uint32_t kBf16LowMask_gpu = 0x0000FFFFu;
constexpr uint32_t kBf16Lsb_gpu = 0x00010000u;
constexpr uint32_t kBf16HighMask_gpu = 0xFFFF0000u;

// Mode 0: round half away from zero (symmetric_inf).
inline __device__ float Float2BfloatGpuStdRound(const float x) {
  uint32_t itmp = f_to_u_gpu(x);
  if ((itmp & kBf16LowMask_gpu) > kBf16RoundingBit_gpu) {
    itmp += kBf16Lsb_gpu;
  } else if ((itmp & kBf16LowMask_gpu) == kBf16RoundingBit_gpu) {
    itmp += kBf16Lsb_gpu;
  }
  itmp &= kBf16HighMask_gpu;
  return u_to_f_gpu(itmp);
}

// Mode 1: round half upward (ties toward +inf).
inline __device__ float Float2BfloatGpuDpuRound(const float x) {
  uint32_t itmp = f_to_u_gpu(x);
  uint32_t sign = itmp & 0x80000000u;
  if ((itmp & kBf16LowMask_gpu) > kBf16RoundingBit_gpu) {
    itmp += kBf16Lsb_gpu;
  } else if ((itmp & kBf16LowMask_gpu) == kBf16RoundingBit_gpu) {
    if (!sign) itmp += kBf16Lsb_gpu;
  }
  itmp &= kBf16HighMask_gpu;
  return u_to_f_gpu(itmp);
}

// Mode 2: round half to even (RNE, IEEE 754 default).
inline __device__ float Float2BfloatGpuPy3Round(const float x) {
  uint32_t itmp = f_to_u_gpu(x);
  if ((itmp & kBf16RoundingBit_gpu) == kBf16RoundingBit_gpu) {
    if ((itmp & kBf16LowMask_gpu) > kBf16RoundingBit_gpu ||
        (((itmp & kBf16LowMask_gpu) == kBf16RoundingBit_gpu) &&
         (itmp & kBf16Lsb_gpu) == kBf16Lsb_gpu)) {
      itmp += kBf16Lsb_gpu;
    }
  }
  itmp &= kBf16HighMask_gpu;
  return u_to_f_gpu(itmp);
}

// Mode 3: truncate (round toward zero).
inline __device__ float Float2BfloatGpuTruncate(const float x) {
  uint32_t itmp = f_to_u_gpu(x);
  itmp &= kBf16HighMask_gpu;
  return u_to_f_gpu(itmp);
}

// Dispatch by rounding mode: 0=std_round, 1=dpu_round, 2=half_even, 3=truncate.
inline __device__ float Float2BfloatGpuWithMode(const float x, const int mode) {
  uint32_t itmp = f_to_u_gpu(x);
  // A NaN must stay NaN: rounding can carry its payload into the sign (CUDA's
  // canonical NaN 0x7FFFFFFF would become -0.0), and truncation can clear it
  // (0x7F800001 would become inf).
  if ((itmp & 0x7FFFFFFFu) > 0x7F800000u) {
    return u_to_f_gpu((itmp | 0x00400000u) & kBf16HighMask_gpu);
  }
  float result;
  switch (mode) {
    case 0:
      result = Float2BfloatGpuStdRound(x);
      break;
    case 1:
      result = Float2BfloatGpuDpuRound(x);
      break;
    case 2:
      result = Float2BfloatGpuPy3Round(x);
      break;
    case 3:
      result = Float2BfloatGpuTruncate(x);
      break;
    default:
      result = Float2BfloatGpuPy3Round(x);  // RNE as default
      break;
  }
  return result;
}

}  // namespace quark_onnx
