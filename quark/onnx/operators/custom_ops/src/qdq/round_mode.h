//
// Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//

#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>

namespace quark_onnx {

// std::bit_cast is C++20; provide a C++17-compatible equivalent via memcpy.
template <typename To, typename From>
static inline To bit_cast_compat(From from) {
  static_assert(sizeof(To) == sizeof(From), "bit_cast_compat: size mismatch");
  To result;
  std::memcpy(&result, &from, sizeof(result));
  return result;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
#define QUARK_ONNX_HOST_DEVICE __host__ __device__
#else
#define QUARK_ONNX_HOST_DEVICE
#endif

// float -> int64 is UB for NaN/Inf/huge values (QUARK-1598): saturate first.
QUARK_ONNX_HOST_DEVICE inline int64_t SaturatingToInt64(float v) {
  constexpr float kLimit = 4611686018427387904.0f;  // 2^62, exact in float
  if (!(v > -kLimit)) return -(int64_t{1} << 62);   // NaN, -Inf
  if (v > kLimit) return int64_t{1} << 62;
  return static_cast<int64_t>(v);
}

// round_mode attribute values for CustomQuantizeLinear (BF16 path for now).
enum class QDQRoundMode {
  kUp,        // "up"        — nearest value away from zero
  kDown,      // "down"      — nearest value towards zero (truncate)
  kNearest,   // "nearest"   — nearest value, ties round up (toward +inf)
  kHalfUp,    // "half_up"   — nearest value, ties away from zero
  kHalfEven,  // "half_even" — nearest value, ties to even (IEEE 754 default)
};

// Parse the "round_mode" attribute string. Returns kHalfEven for unrecognised
// input.
inline QDQRoundMode ParseRoundMode(const std::string& s) {
  if (s == "up") return QDQRoundMode::kUp;
  if (s == "down") return QDQRoundMode::kDown;
  if (s == "nearest") return QDQRoundMode::kNearest;
  if (s == "half_up") return QDQRoundMode::kHalfUp;
  if (s == "half_even") return QDQRoundMode::kHalfEven;
  return QDQRoundMode::kHalfEven;
}

// Round a float32 value to the nearest bfloat16 representable value using
// the requested rounding mode.  The result is still a float32 whose lower
// 16 mantissa bits are zero, ready to be reinterpreted as BFloat16.
inline float RoundToBF16(float v, QDQRoundMode mode) {
  // BF16 keeps the top 16 bits of a float32.  The lower 16 bits are the
  // "rounding residual" that must be handled according to the selected mode.
  uint32_t bits = bit_cast_compat<uint32_t>(v);
  uint32_t low16 = bits & 0x0000FFFFu;
  uint32_t high16 = bits & 0xFFFF0000u;
  // The "midpoint" between the two adjacent BF16 values is 0x8000.
  constexpr uint32_t half = 0x8000u;
  // float32 is sign-magnitude: dropping low16 truncates toward zero, and adding
  // one BF16 ulp to high16 moves away from zero, whatever the sign
  // (QUARK-1701).
  const float toward_zero = bit_cast_compat<float>(high16);
  const float away_from_zero = bit_cast_compat<float>(high16 + 0x10000u);

  switch (mode) {
    case QDQRoundMode::kUp:
      // Away from zero: any residual moves to the next BF16 magnitude.
      return low16 == 0 ? v : away_from_zero;

    case QDQRoundMode::kDown:
      // Toward zero: drop the residual.
      return toward_zero;

    case QDQRoundMode::kNearest:
      // Ties round toward +inf: away from zero for a positive value, toward
      // zero for a negative one.
      if (low16 > half || (low16 == half && !std::signbit(v)))
        return away_from_zero;
      return toward_zero;

    case QDQRoundMode::kHalfUp:
      // Ties round away from zero.
      return low16 >= half ? away_from_zero : toward_zero;

    case QDQRoundMode::kHalfEven: {
      // Round half to even (IEEE 754 default).
      if (low16 < half) return toward_zero;
      if (low16 > half) return away_from_zero;
      // Exact tie: round to even BF16 mantissa bit.
      // Bit 16 of `bits` is the least-significant bit of the BF16 mantissa.
      bool lsb_is_odd = (high16 >> 16) & 1u;
      return lsb_is_odd ? away_from_zero : toward_zero;
    }

    default:
      return toward_zero;
  }
}

}  // namespace quark_onnx
