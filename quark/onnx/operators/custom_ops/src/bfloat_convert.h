//
// Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// BFloat16 conversion utility shared between BFP kernels and instance norm.
//

#pragma once

#include <stdint.h>

namespace quark_onnx {

typedef union value_convert {
  uint32_t u;
  int32_t i;
  float f;
} value_convert_t;

static inline uint32_t f_to_u(float data) {
  value_convert_t vc{};
  vc.f = data;
  return vc.u;
}

static inline float u_to_f(uint32_t data) {
  value_convert_t vc{};
  vc.u = data;
  return vc.f;
}

static inline int32_t f_to_i(float data) {
  value_convert_t vc{};
  vc.f = data;
  return vc.i;
}

static inline float i_to_f(int32_t data) {
  value_convert_t vc{};
  vc.i = data;
  return vc.f;
}

// fp32->bf16 round-to-nearest-even constants.
constexpr uint32_t kBf16RoundingBit = 0x00008000u;
constexpr uint32_t kBf16LowMask = 0x0000FFFFu;
constexpr uint32_t kBf16Lsb = 0x00010000u;
constexpr uint32_t kBf16HighMask = 0xFFFF0000u;

// Mode 0: round half away from zero (symmetric_inf).
static inline float Float2BfloatCpuStdRound(const float x) {
  uint32_t itmp = f_to_u(x);
  if ((itmp & kBf16LowMask) > kBf16RoundingBit) {
    itmp += kBf16Lsb;
  } else if ((itmp & kBf16LowMask) == kBf16RoundingBit) {
    // Tie: round away from zero unconditionally.
    itmp += kBf16Lsb;
  }
  itmp &= kBf16HighMask;
  return u_to_f(itmp);
}

// Mode 1: round half upward (ties toward +inf).
static inline float Float2BfloatCpuDpuRound(const float x) {
  uint32_t itmp = f_to_u(x);
  uint32_t sign = itmp & 0x80000000u;
  if ((itmp & kBf16LowMask) > kBf16RoundingBit) {
    itmp += kBf16Lsb;
  } else if ((itmp & kBf16LowMask) == kBf16RoundingBit) {
    // Tie: round up (toward +inf) only for positive numbers.
    if (sign == 0) {
      itmp += kBf16Lsb;
    }
  }
  itmp &= kBf16HighMask;
  return u_to_f(itmp);
}

// Mode 2: round half to even (RNE, IEEE 754 default).
static inline float Float2BfloatCpuPy3Round(const float x) {
  uint32_t itmp = f_to_u(x);
  if ((itmp & kBf16RoundingBit) == kBf16RoundingBit) {
    if ((itmp & kBf16LowMask) > kBf16RoundingBit ||
        (((itmp & kBf16LowMask) == kBf16RoundingBit) &&
         ((itmp & kBf16Lsb) == kBf16Lsb))) {
      itmp += kBf16Lsb;
    }
  }
  itmp &= kBf16HighMask;
  return u_to_f(itmp);
}

// Mode 3: truncate (round toward zero).
static inline float Float2BfloatCpuTruncate(const float x) {
  uint32_t itmp = f_to_u(x);
  itmp &= kBf16HighMask;
  return u_to_f(itmp);
}

// Dispatch by rounding mode: 0=std_round, 1=dpu_round, 2=half_even, 3=truncate.
static inline float Float2BfloatCpuWithMode(const float x, const int mode) {
  uint32_t itmp = f_to_u(x);
  // A NaN must stay NaN: rounding can carry its payload into the sign (CUDA's
  // canonical NaN 0x7FFFFFFF would become -0.0), and truncation can clear it
  // (0x7F800001 would become inf).
  if ((itmp & 0x7FFFFFFFu) > 0x7F800000u) {
    return u_to_f((itmp | 0x00400000u) & kBf16HighMask);
  }
  float result;
  switch (mode) {
    case 0:
      result = Float2BfloatCpuStdRound(x);
      break;
    case 1:
      result = Float2BfloatCpuDpuRound(x);
      break;
    case 2:
      result = Float2BfloatCpuPy3Round(x);
      break;
    case 3:
      result = Float2BfloatCpuTruncate(x);
      break;
    default:
      result = Float2BfloatCpuPy3Round(x);  // RNE as default
      break;
  }
  return result;
}

// Backward-compatible alias for existing callers (instance_norm.h,
// custom_op_in.cc).
static inline float float2bfloat_cpu(const float x) {
  return Float2BfloatCpuPy3Round(x);
}

}  // namespace quark_onnx
