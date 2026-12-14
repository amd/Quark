//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT
//
// Copyright (c) 2023-2026 The ggml authors
// SPDX-License-Identifier: MIT
//
// Ported from ggml/src/ggml-quants.c of llama.cpp
// (https://github.com/ggml-org/llama.cpp).
//
// Fused GPU encoders of the GGUF block formats Q4_K, Q5_K, Q5_1, IQ4_NL and
// Q8_0 (each with and without importance matrix). They reproduce the PyTorch
// reference encoders in quark/torch/kernel/hw_emulation/gguf_formats op by op,
// so the encoded bytes are identical; they only fuse the thousands of tiny
// elementwise ops of the reference into one launch per tensor. One thread
// encodes one block (or one 32-wide sub-block).
//
// The kernels are bit-exact with the reference on ROCm (verified on gfx1151).
// They compile for CUDA but are not bit-exact there (verified on an H100), so
// gpu_encoders.py uses them on ROCm only.
//
// Bit-exactness rules: every float32 multiplication and division goes through
// MUL / DIV, which are never contracted into an FMA and are correctly rounded,
// so the result does not depend on the compiler's contraction / fast-math
// flags.
//

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/ScalarType.h>

#include <cstdint>

#include "device_guard.h"
#include "gpu_stream.h"

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
// clang: forbid fusing a*b+c; HIP divides are correctly rounded by default.
#pragma clang fp contract(off)
#define MUL(a, b) ((a) * (b))
#define DIV(a, b) ((a) / (b))
#else
#define MUL(a, b) __fmul_rn((a), (b))
#define DIV(a, b) __fdiv_rn((a), (b))
#endif

namespace quark {
namespace hw_emulation {
namespace {

constexpr int kN = 32;  // weights per sub-block / small block
typedef unsigned char u8;

// ------------------------------------------------------------------------------------------------
// helpers ggml nearest_int: float magic-number rounding; NaN maps to 0 like the
// CPU reference.
__device__ __forceinline__ int nearest_int_f(float t) {
  float shifted = t + 12582912.0f;
  if (shifted != shifted) {
    return 0;
  }
  int b = __float_as_int(shifted);
  return (b & 0x007FFFFF) - 0x00400000;
}

__device__ __forceinline__ uint16_t f16_bits(float f) {
  return (uint16_t)__half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ float bits_f16(uint16_t b) {
  return __half2float(__ushort_as_half((unsigned short)b));
}

// C sqrtf: sqrt in float64, then round to float32 (innocuous double rounding).
__device__ __forceinline__ float sqrtf_exact(float v) {
  return (float)sqrt((double)v);
}

// The first element equal to `ext`: ggml keeps the first of tied values, which
// matters for -0.0 vs +0.0.
__device__ __forceinline__ float first_eq(const float* x, float ext) {
  for (int i = 0; i < kN; ++i) {
    if (x[i] == ext) {
      return x[i];
    }
  }
  return ext;
}

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }

// ------------------------------------------------------------------------------------------------
// make_qkx{2,3}_quants
__device__ __forceinline__ float weighted_error(
  const float* w, const float* x, const float* lv, float scale, float off
) {
  float acc = 0.0f;
  for (int i = 0; i < kN; ++i) {
    float diff = (MUL(scale, lv[i]) + off) - x[i];
    acc = acc + MUL(w[i], MUL(diff, diff));
  }
  return acc;
}

// Shared body of make_qkx2_quants (v3 == false) and make_qkx3_quants (v3 ==
// true), squared error only, for one 32-element sub-block. Outputs scale,
// neg_min and the float levels (zero for degenerate blocks).
__device__ void fit_min_scale(
  const float* x, const float* w, int nmax, float rmin, float rdelta, int nstep,
  bool v3, float* scale_o, float* negmin_o, float* best_lv
) {
  float lv[kN];
  float mn = x[0], mx = x[0];
  for (int i = 1; i < kN; ++i) {
    mn = x[i] < mn ? x[i] : mn;
    mx = x[i] > mx ? x[i] : mx;
  }
  float min_val = first_eq(x, mn);
  min_val = (min_val > 0.0f) ? 0.0f : min_val;
  float max_val = first_eq(x, mx);
  bool degenerate = v3 ? (max_val <= min_val) : (max_val == min_val);
  const float one = 1.0f;

  float sum_w = w[0];
  float sum_x = MUL(w[0], x[0]);
  for (int i = 1; i < kN; ++i) {
    sum_w = sum_w + w[i];
    sum_x = sum_x + MUL(w[i], x[i]);
  }

  float span = degenerate ? one : (max_val - min_val);
  float iscale = DIV((float)nmax, span);
  float scale = DIV(one, iscale);
  for (int i = 0; i < kN; ++i) {
    int q = nearest_int_f(MUL(iscale, x[i] - min_val));
    q = q < 0 ? 0 : (q > nmax ? nmax : q);
    best_lv[i] = (float)q;
  }
  float best_error = weighted_error(w, x, best_lv, scale, min_val);
  float best_min = min_val;

  for (int step = 0; step <= nstep; ++step) {
    // Each float32 operation is rounded separately, like the C expression `rmin
    // + rdelta*is + nmax`.
    float numerator = (rmin + MUL(rdelta, (float)step)) + (float)nmax;
    // min changes whenever a step wins; later steps are searched relative to
    // the updated min.
    float step_span = degenerate ? one : (max_val - best_min);
    float ratio = DIV(numerator, step_span);
    for (int i = 0; i < kN; ++i) {
      float v = MUL(ratio, x[i] - best_min);
      if (v3) {
        // v can be inf or NaN once min approaches max, so C guards nearest_int.
        float capped = (v < (float)nmax) ? v : (float)nmax;
        lv[i] = (v > 0.0f) ? (float)nearest_int_f(capped) : 0.0f;
      } else {
        int q = nearest_int_f(v);
        q = q < 0 ? 0 : (q > nmax ? nmax : q);
        lv[i] = (float)q;
      }
    }
    float sum_l = 0.0f, sum_l2 = 0.0f, sum_xl = 0.0f;
    for (int i = 0; i < kN; ++i) {
      sum_l = sum_l + MUL(w[i], lv[i]);
    }
    for (int i = 0; i < kN; ++i) {
      float wl = MUL(w[i], lv[i]);
      sum_l2 = sum_l2 + MUL(wl, lv[i]);
    }
    for (int i = 0; i < kN; ++i) {
      float wl = MUL(w[i], lv[i]);
      sum_xl = sum_xl + MUL(wl, x[i]);
    }

    float det = MUL(sum_w, sum_l2) - MUL(sum_l, sum_l);
    bool valid = det > 0.0f;
    float safe_det = valid ? det : one;
    float this_scale = DIV(MUL(sum_w, sum_xl) - MUL(sum_x, sum_l), safe_det);
    float this_min = DIV(MUL(sum_l2, sum_x) - MUL(sum_l, sum_xl), safe_det);
    if (this_min > 0.0f) {
      this_scale = DIV(sum_xl, sum_l2);
      this_min = 0.0f;
    }

    float error = weighted_error(w, x, lv, this_scale, this_min);
    if (valid && error < best_error) {
      best_error = error;
      scale = this_scale;
      best_min = this_min;
      for (int i = 0; i < kN; ++i) {
        best_lv[i] = lv[i];
      }
    }
  }
  if (degenerate) {
    scale = 0.0f;
    for (int i = 0; i < kN; ++i) {
      best_lv[i] = 0.0f;
    }
  }
  *scale_o = scale;
  *negmin_o = -best_min;
}

// ------------------------------------------------------------------------------------------------
// make_qp_quants (n = 8)
__device__ __forceinline__ float qp_squared_error(
  const float* x, const float* w, float scale, const int* lv
) {
  float acc = 0.0f;
  for (int i = 0; i < 8; ++i) {
    float diff = x[i] - MUL(scale, (float)lv[i]);
    acc = acc + MUL(MUL(w[i], diff), diff);
  }
  return acc;
}

// Levels are returned as the C uint8_t array holds them, i.e. wrapped modulo
// 256.
__device__ void make_qp_quants8(
  const float* x, const float* w, int nmax, float* scale_o, int* levels
) {
  float mv = x[0];
  for (int i = 1; i < 8; ++i) {
    mv = x[i] > mv ? x[i] : mv;
  }
  float max_val = mv < 0.0f ? 0.0f : mv;
  if (max_val < 1e-15f) {
    *scale_o = 0.0f;
    for (int i = 0; i < 8; ++i) {
      levels[i] = 0;
    }
    return;
  }
  int lv[8];
  float iscale = DIV((float)nmax, max_val);
  for (int i = 0; i < 8; ++i) {
    lv[i] = nearest_int_f(MUL(iscale, x[i])) & 0xFF;
  }
  float best_mse = qp_squared_error(x, w, DIV(1.0f, iscale), lv);
  for (int step = -4; step <= 4; ++step) {
    if (step == 0) {
      continue;
    }
    float numer = MUL(0.1f, (float)step) + (float)nmax;
    float iscale_step = DIV(numer, max_val);
    int ls[8];
    for (int i = 0; i < 8; ++i) {
      ls[i] = imin(nearest_int_f(MUL(iscale_step, x[i])), nmax);
    }
    float mse = qp_squared_error(x, w, DIV(1.0f, iscale_step), ls);
    if (mse < best_mse) {
      best_mse = mse;
      iscale = iscale_step;
    }
  }
  int exact[8];
  float wx[8];
  for (int i = 0; i < 8; ++i) {
    exact[i] = imin(nearest_int_f(MUL(iscale, x[i])), nmax);
    wx[i] = MUL(w[i], x[i]);
  }
  float sumlx = 0.0f, suml2 = 0.0f;
  for (int i = 0; i < 8; ++i) {
    sumlx = sumlx + MUL(wx[i], (float)exact[i]);
  }
  for (int i = 0; i < 8; ++i) {
    suml2 = suml2 + MUL(MUL(w[i], (float)exact[i]), (float)exact[i]);
  }
  for (int i = 0; i < 8; ++i) {
    lv[i] = exact[i] & 0xFF;
  }

  for (int t = 0; t < 5; ++t) {
    bool changed = false;
    for (int i = 0; i < 8; ++i) {
      float xi = x[i], wi = w[i], wxi = wx[i];
      int cur = lv[i];
      float slx = sumlx - MUL(wxi, (float)cur);
      float sl2 = suml2 - MUL(MUL(wi, (float)cur), (float)cur);
      bool cand = (slx > 0.0f) && (sl2 > 0.0f);
      int new_l =
        imin(nearest_int_f(DIV(MUL(xi, sl2), cand ? slx : 1.0f)), nmax);
      float new_slx = slx + MUL(wxi, (float)new_l);
      float new_sl2 = sl2 + MUL(MUL(wi, (float)new_l), (float)new_l);
      bool accept =
        cand && (new_l != cur) &&
        (MUL(MUL(new_slx, new_slx), suml2) > MUL(MUL(sumlx, sumlx), new_sl2));
      if (accept) {
        lv[i] = new_l & 0xFF;
        sumlx = new_slx;
        suml2 = new_sl2;
        changed = true;
      }
    }
    // C stops after a try without changes; the next try would be identical.
    if (!changed) {
      break;
    }
  }
  *scale_o = (suml2 > 0.0f) ? DIV(sumlx, suml2) : 0.0f;
  for (int i = 0; i < 8; ++i) {
    levels[i] = lv[i];
  }
}

// ------------------------------------------------------------------------------------------------
// Q4_K / Q5_K Stage 1, one thread per 32-wide sub-block: search weights and
// make_qkx{2,3}_quants (+ their sum for stage 2).
__global__ void kquant_fit_kernel(
  const float* __restrict__ X, const float* __restrict__ IMP,
  float* __restrict__ scale_out, float* __restrict__ negmin_out,
  u8* __restrict__ lv_out, float* __restrict__ sw_out, int64_t M, int64_t K,
  int64_t rows, int has_imp, int level_max, float rmin, float rdelta, int nstep,
  int v3
) {
  int64_t t = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= M) {
    return;
  }
  float x[kN], w[kN], lv[kN];
  const float* xs = X + t * kN;
  for (int i = 0; i < kN; ++i) {
    x[i] = xs[i];
  }
  if (has_imp) {
    // quantize_row_q{4,5}_K_impl: sigma2 is the mean square over the 256-wide
    // super-block (x2).
    const float* sbx = X + (t >> 3) * 256;
    float s = 0.0f;
    for (int i = 0; i < 256; ++i) {
      s = s + MUL(sbx[i], sbx[i]);
    }
    float sigma2 = DIV(MUL(2.0f, s), 256.0f);
    int64_t e0 = t * kN;
    int64_t row = e0 / K, col = e0 % K, mat = row / rows;
    const float* ip = IMP + mat * K + col;
    for (int i = 0; i < kN; ++i) {
      float xx = MUL(x[i], x[i]);
      w[i] = MUL(ip[i], sqrtf_exact(sigma2 + xx));
    }
    float s2 = 0.0f;
    for (int i = 0; i < kN; ++i) {
      s2 = s2 + w[i];
    }
    sw_out[t] = s2;
  } else {
    // quantize_row_q{4,5}_K_ref: weights av_x + |x|.
    float s = 0.0f;
    for (int i = 0; i < kN; ++i) {
      s = s + MUL(x[i], x[i]);
    }
    float av = sqrtf_exact(DIV(s, 32.0f));
    for (int i = 0; i < kN; ++i) {
      w[i] = av + fabsf(x[i]);
    }
    sw_out[t] = 0.0f;
  }
  float sc, nm;
  fit_min_scale(x, w, level_max, rmin, rdelta, nstep, v3 != 0, &sc, &nm, lv);
  scale_out[t] = sc;
  negmin_out[t] = nm;
  for (int i = 0; i < kN; ++i) {
    lv_out[t * kN + i] = (u8)(int)lv[i];
  }
}

// Stage 2, one thread per 256-wide super-block: scale quantization, packing,
// refit against the stored scales.
__global__ void kquant_finish_kernel(
  const float* __restrict__ X, const float* __restrict__ scale_in,
  const float* __restrict__ negmin_in, const u8* __restrict__ lv_in,
  const float* __restrict__ sw_in, u8* __restrict__ out, int64_t NB,
  int has_imp, int level_max, int is_q5, int clamp_impl
) {
  int64_t sb = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (sb >= NB) {
    return;
  }
  float sc[8], nm[8], swv[8];
  for (int j = 0; j < 8; ++j) {
    sc[j] = scale_in[sb * 8 + j];
    nm[j] = negmin_in[sb * 8 + j];
    swv[j] = sw_in[sb * 8 + j];
  }
  float d, dmin;
  int sq[8], mq[8];
  if (has_imp) {
    make_qp_quants8(sc, swv, 63, &d, sq);
    make_qp_quants8(nm, swv, 63, &dmin, mq);
    if (clamp_impl) {
      for (int j = 0; j < 8; ++j) {
        sq[j] = imin(sq[j], 63);
        mq[j] = imin(mq[j], 63);
      }
    }
  } else {
    float max_scale = 0.0f, max_min = 0.0f;
    for (int j = 0; j < 8; ++j) {
      float a = sc[j] > 0.0f ? sc[j] : 0.0f;
      max_scale = a > max_scale ? a : max_scale;
      float b = nm[j] > 0.0f ? nm[j] : 0.0f;
      max_min = b > max_min ? b : max_min;
    }
    float inv_scale = max_scale > 0.0f ? DIV(63.0f, max_scale) : 0.0f;
    float inv_min = max_min > 0.0f ? DIV(63.0f, max_min) : 0.0f;
    for (int j = 0; j < 8; ++j) {
      sq[j] = imin(nearest_int_f(MUL(inv_scale, sc[j])) & 0xFF, 63);
      mq[j] = imin(nearest_int_f(MUL(inv_min, nm[j])) & 0xFF, 63);
    }
    d = DIV(max_scale, 63.0f);
    dmin = DIV(max_min, 63.0f);
  }
  // Pack the 6-bit scales and mins (int32 math, stored as uint8: out-of-range
  // values wrap modulo 256).
  int pk[12];
  for (int i = 0; i < 4; ++i) {
    pk[i] = (sq[i] | ((sq[4 + i] >> 4) << 6)) & 0xFF;
    pk[4 + i] = (mq[i] | ((mq[4 + i] >> 4) << 6)) & 0xFF;
    pk[8 + i] = ((sq[4 + i] & 0x0F) | ((mq[4 + i] & 0x0F) << 4)) & 0xFF;
  }
  uint16_t d_b = f16_bits(d), dmin_b = f16_bits(dmin);
  float dh = bits_f16(d_b), dminh = bits_f16(dmin_b);
  // ggml get_scale_min_k4
  int sst[8], mst[8];
  for (int i = 0; i < 4; ++i) {
    sst[i] = pk[i] & 63;
    mst[i] = pk[4 + i] & 63;
    sst[4 + i] = (pk[8 + i] & 0x0F) | ((pk[i] >> 6) << 4);
    mst[4 + i] = (pk[8 + i] >> 4) | ((pk[4 + i] >> 6) << 4);
  }
  // Re-quantize against the stored (rounded) scales; sub-blocks with a zero
  // scale keep the search levels.
  int lev[8][kN];
  for (int j = 0; j < 8; ++j) {
    float step = MUL(dh, (float)sst[j]);
    float offset = MUL(dminh, (float)mst[j]);
    bool has_scale = step != 0.0f;
    float safe = has_scale ? step : 1.0f;
    for (int i = 0; i < kN; ++i) {
      if (has_scale) {
        int q = nearest_int_f(DIV(X[sb * 256 + j * kN + i] + offset, safe));
        lev[j][i] = q < 0 ? 0 : (q > level_max ? level_max : q);
      } else {
        lev[j][i] = (int)lv_in[(sb * 8 + j) * kN + i];
      }
    }
  }
  u8* o = out + sb * (is_q5 ? 176 : 144);
  o[0] = d_b & 0xFF;
  o[1] = d_b >> 8;
  o[2] = dmin_b & 0xFF;
  o[3] = dmin_b >> 8;
  for (int i = 0; i < 12; ++i) {
    o[4 + i] = (u8)pk[i];
  }
  u8* qs = o + 16;
  if (is_q5) {
    // Bit 2*g of qh[j] is the fifth bit of the first sub-block of group g, bit
    // 2*g+1 that of the second.
    u8* qh = o + 16;
    qs = o + 48;
    for (int j = 0; j < kN; ++j) {
      int v = 0;
      for (int g = 0; g < 4; ++g) {
        v |= ((lev[2 * g][j] >> 4) << (2 * g)) |
             ((lev[2 * g + 1][j] >> 4) << (2 * g + 1));
      }
      qh[j] = (u8)v;
    }
  }
  for (int g = 0; g < 4; ++g) {
    for (int j = 0; j < kN; ++j) {
      qs[g * kN + j] =
        (u8)((lev[2 * g][j] & 0x0F) | ((lev[2 * g + 1][j] & 0x0F) << 4));
    }
  }
}

// ------------------------------------------------------------------------------------------------
// Q5_1
__global__ void q5_1_kernel(
  const float* __restrict__ X, const float* __restrict__ IMP,
  u8* __restrict__ out, int64_t NB, int64_t K, int64_t rows, int has_imp
) {
  int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= NB) {
    return;
  }
  float x[kN];
  const float* xs = X + b * kN;
  for (int i = 0; i < kN; ++i) {
    x[i] = xs[i];
  }
  float d, m;
  int lev[kN];
  if (!has_imp) {
    float mn = x[0], mx = x[0];
    for (int i = 1; i < kN; ++i) {
      mn = x[i] < mn ? x[i] : mn;
      mx = x[i] > mx ? x[i] : mx;
    }
    float min_val = first_eq(x, mn), max_val = first_eq(x, mx);
    d = DIV(max_val - min_val, 31.0f);
    float inv_d = d != 0.0f ? DIV(1.0f, d) : 0.0f;
    for (int i = 0; i < kN; ++i) {
      float t = truncf(MUL(x[i] - min_val, inv_d) + 0.5f);
      t = t > 31.0f ? 31.0f : t;
      lev[i] = (int)t;
    }
    m = min_val;
  } else {
    // quantize_row_q5_1_impl: sigma2 is the mean square of the whole row of K
    // weights.
    int64_t e0 = b * kN;
    int64_t row = e0 / K, col = e0 % K, mat = row / rows;
    const float* xr = X + row * K;
    float s = 0.0f;
    for (int64_t i = 0; i < K; ++i) {
      s = s + MUL(xr[i], xr[i]);
    }
    float sigma2 = DIV(s, (float)K);
    const float* ip = IMP + mat * K + col;
    float w[kN], lv[kN];
    for (int i = 0; i < kN; ++i) {
      float xx = MUL(x[i], x[i]);
      w[i] = MUL(ip[i], sqrtf_exact(sigma2 + xx));
    }
    float sc, nm;
    fit_min_scale(x, w, 31, -0.9f, 0.05f, 36, true, &sc, &nm, lv);
    d = sc;
    m = -nm;
    for (int i = 0; i < kN; ++i) {
      lev[i] = (int)lv[i];
    }
  }
  u8* o = out + b * 24;
  uint16_t db = f16_bits(d), mb = f16_bits(m);
  o[0] = db & 0xFF;
  o[1] = db >> 8;
  o[2] = mb & 0xFF;
  o[3] = mb >> 8;
  uint32_t qh = 0;
  for (int j = 0; j < 16; ++j) {
    int lo = lev[j], hi = lev[j + 16];
    o[8 + j] = (u8)((lo & 0x0F) | ((hi & 0x0F) << 4));
    qh |= ((uint32_t)(lo >> 4) << j) | ((uint32_t)(hi >> 4) << (j + 16));
  }
  o[4] = qh & 0xFF;
  o[5] = (qh >> 8) & 0xFF;
  o[6] = (qh >> 16) & 0xFF;
  o[7] = (qh >> 24) & 0xFF;
}

// ------------------------------------------------------------------------------------------------
// IQ4_NL ggml kvalues_iq4nl
__constant__ float kKvalues[16] = {-127.f, -104.f, -83.f, -65.f, -49.f, -35.f,
                                   -22.f,  -10.f,  1.f,   13.f,  25.f,  38.f,
                                   53.f,   69.f,   89.f,  113.f};

// ggml best_index_int8 on the torch.bucketize(right=True) rules (a NaN lands
// above the table).
__device__ __forceinline__ int best_index(float x) {
  int lo = 0, hi = 16;
  while (lo < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if (!(kKvalues[mid] > x)) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  int mu = lo < 1 ? 1 : (lo > 15 ? 15 : lo);
  float lower = kKvalues[mu - 1], upper = kKvalues[mu];
  int idx = (x - lower < upper - x) ? mu - 1 : mu;
  if (x <= kKvalues[0]) {
    idx = 0;
  }
  if (x >= kKvalues[15]) {
    idx = 15;
  }
  return idx;
}

__device__ __forceinline__ void iq4_fit(
  const float* w, const float* x, float id, float* sumqx, float* sumq2
) {
  float a = 0.0f, b = 0.0f;
  for (int i = 0; i < kN; ++i) {
    float q = kKvalues[best_index(MUL(id, x[i]))];
    a = a + MUL(MUL(w[i], q), x[i]);
    b = b + MUL(MUL(w[i], q), q);
  }
  *sumqx = a;
  *sumq2 = b;
}

__global__ void iq4_nl_kernel(
  const float* __restrict__ X, const float* __restrict__ IMP,
  u8* __restrict__ out, int64_t NB, int64_t K, int64_t rows, int has_imp
) {
  int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= NB) {
    return;
  }
  float x[kN], w[kN];
  const float* xs = X + b * kN;
  for (int i = 0; i < kN; ++i) {
    x[i] = xs[i];
  }
  if (has_imp) {
    float s = 0.0f;
    for (int i = 0; i < kN; ++i) {
      s = s + MUL(x[i], x[i]);
    }
    float sigma2 = MUL(s, 0.0625f);
    int64_t e0 = b * kN;
    int64_t row = e0 / K, col = e0 % K, mat = row / rows;
    const float* ip = IMP + mat * K + col;
    for (int i = 0; i < kN; ++i) {
      float xx = MUL(x[i], x[i]);
      w[i] = MUL(ip[i], sqrtf_exact(sigma2 + xx));
    }
  } else {
    for (int i = 0; i < kN; ++i) {
      w[i] = MUL(x[i], x[i]);
    }
  }
  float amax = -1.0f;
  int imax = 0;
  for (int i = 0; i < kN; ++i) {
    float a = fabsf(x[i]);
    if (a > amax) {
      amax = a;
      imax = i;
    }
  }
  float mx =
    x[imax];  // signed value of the largest magnitude, first one on ties
  float d0 = DIV(-mx, kKvalues[0]);
  float sumqx, sumq2;
  iq4_fit(w, x, DIV(1.0f, d0), &sumqx, &sumq2);
  float d = sumq2 > 0.0f ? DIV(sumqx, sumq2) : 0.0f;
  float best = MUL(d, sumqx);
  for (int c = 0; c < 15; ++c) {
    float id = DIV((float)(c - 7) + kKvalues[0], mx);
    float cqx, cq2;
    iq4_fit(w, x, id, &cqx, &cq2);
    bool better = (cq2 > 0.0f) && (MUL(cqx, cqx) > MUL(best, cq2));
    float d_new = DIV(cqx, cq2);
    if (better) {
      d = d_new;
      best = MUL(d_new, cqx);
    }
  }
  if (amax < 1e-15f) {
    d = 0.0f;
  }
  // Indices come from the unrounded float scale; only the stored scale is
  // rounded to fp16.
  float inv_d = d != 0.0f ? DIV(1.0f, d) : 0.0f;
  int idx[kN];
  for (int i = 0; i < kN; ++i) {
    idx[i] = best_index(MUL(inv_d, x[i]));
  }
  u8* o = out + b * 18;
  uint16_t db = f16_bits(d);
  o[0] = db & 0xFF;
  o[1] = db >> 8;
  for (int j = 0; j < 16; ++j) {
    o[2 + j] = (u8)(idx[j] | (idx[j + 16] << 4));
  }
}

// ------------------------------------------------------------------------------------------------
// Q8_0
__global__ void q8_0_kernel(
  const float* __restrict__ X, u8* __restrict__ out, int64_t NB
) {
  int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (b >= NB) {
    return;
  }
  float x[kN];
  const float* xs = X + b * kN;
  float amax = 0.0f;
  for (int i = 0; i < kN; ++i) {
    x[i] = xs[i];
    float a = fabsf(x[i]);
    amax = a > amax ? a : amax;
  }
  float d = DIV(amax, 127.0f);
  float inv_d = d != 0.0f ? DIV(1.0f, d) : 0.0f;
  u8* o = out + b * 34;
  uint16_t db = f16_bits(d);
  o[0] = db & 0xFF;
  o[1] = db >> 8;
  for (int i = 0; i < kN; ++i) {
    // C roundf: ties go away from zero.
    float t = MUL(x[i], inv_d);
    float tr = truncf(t);
    float away = fabsf(t - tr) >= 0.5f
                   ? (t > 0.0f ? 1.0f : (t < 0.0f ? -1.0f : 0.0f))
                   : 0.0f;
    o[2 + i] = (u8)(int8_t)(int)(tr + away);
  }
}

// ------------------------------------------------------------------------------------------------
// host side
constexpr int kThreads = 64;

inline unsigned num_blocks(int64_t n) {
  return (unsigned)((n + kThreads - 1) / kThreads);
}

void check_float_input(const torch::stable::Tensor& t, const char* what) {
  STD_TORCH_CHECK(
    t.scalar_type() == torch::headeronly::ScalarType::Float,
    "gguf encoder: ", what, " must be float32"
  );
  STD_TORCH_CHECK(
    t.is_contiguous(), "gguf encoder: ", what, " must be contiguous"
  );
}

// `importance` is either empty (no importance matrix) or the compact (mats, K)
// float32 vector of every matrix.
const float* importance_ptr(
  const torch::stable::Tensor& importance, int64_t K
) {
  if (importance.numel() == 0) {
    return nullptr;
  }
  check_float_input(importance, "importance");
  STD_TORCH_CHECK(
    importance.numel() % K == 0, "gguf encoder: importance does not fit K"
  );
  return static_cast<const float*>(importance.const_data_ptr());
}

int64_t last_dim(const torch::stable::Tensor& x) {
  return x.sizes()[x.dim() - 1];
}

torch::stable::Tensor new_bytes(
  const torch::stable::Tensor& like, int64_t rows, int64_t cols
) {
  return torch::stable::new_empty(
    like, {rows, cols}, torch::headeronly::ScalarType::Byte
  );
}

torch::stable::Tensor new_floats(const torch::stable::Tensor& like, int64_t n) {
  return torch::stable::new_empty(
    like, {n}, torch::headeronly::ScalarType::Float
  );
}

}  // namespace

// x: float32 (..., K) with K a multiple of 256; returns uint8 (numel / 256, 144
// or 176).
torch::stable::Tensor gguf_encode_kquant_impl(
  const torch::stable::Tensor& x, const torch::stable::Tensor& importance,
  int64_t rows, int64_t level_max, double ref_rmin, int64_t ref_nstep,
  int64_t clamp_impl, int64_t is_q5
) {
  quark::DeviceGuard guard(x);
  check_float_input(x, "input");
  int64_t K = last_dim(x);
  STD_TORCH_CHECK(
    K % 256 == 0 && rows > 0,
    "gguf k-quant encoder: K must be a multiple of 256"
  );
  const float* imp = importance_ptr(importance, K);
  int64_t nb = x.numel() / 256;
  int64_t m = nb * 8;
  auto out = new_bytes(x, nb, is_q5 ? 176 : 144);
  if (nb == 0) {
    return out;
  }
  auto scale = new_floats(x, m);
  auto negmin = new_floats(x, m);
  auto sw = new_floats(x, m);
  auto lv = new_bytes(x, m, kN);
  const cudaStream_t stream = getCurrentStream();
  bool has_imp = imp != nullptr;
  float rmin = has_imp ? -0.9f : (float)ref_rmin;
  float rdelta = has_imp ? 0.05f : 0.1f;
  int nstep = has_imp ? 36 : (int)ref_nstep;
  kquant_fit_kernel<<<num_blocks(m), kThreads, 0, stream>>>(
    static_cast<const float*>(x.const_data_ptr()), imp,
    static_cast<float*>(scale.data_ptr()),
    static_cast<float*>(negmin.data_ptr()), static_cast<u8*>(lv.data_ptr()),
    static_cast<float*>(sw.data_ptr()), m, K, rows, has_imp ? 1 : 0,
    (int)level_max, rmin, rdelta, nstep, has_imp ? 1 : 0
  );
  kquant_finish_kernel<<<num_blocks(nb), kThreads, 0, stream>>>(
    static_cast<const float*>(x.const_data_ptr()),
    static_cast<const float*>(scale.const_data_ptr()),
    static_cast<const float*>(negmin.const_data_ptr()),
    static_cast<const u8*>(lv.const_data_ptr()),
    static_cast<const float*>(sw.const_data_ptr()),
    static_cast<u8*>(out.data_ptr()), nb, has_imp ? 1 : 0, (int)level_max,
    (int)is_q5, (int)clamp_impl
  );
  return out;
}

// x: float32 (..., K) with K a multiple of 32; returns uint8 (numel / 32, 24).
torch::stable::Tensor gguf_encode_q5_1_impl(
  const torch::stable::Tensor& x, const torch::stable::Tensor& importance,
  int64_t rows
) {
  quark::DeviceGuard guard(x);
  check_float_input(x, "input");
  int64_t K = last_dim(x);
  STD_TORCH_CHECK(K % 32 == 0 && rows > 0, "gguf q5_1 encoder: bad K");
  const float* imp = importance_ptr(importance, K);
  int64_t nb = x.numel() / 32;
  auto out = new_bytes(x, nb, 24);
  if (nb == 0) {
    return out;
  }
  q5_1_kernel<<<num_blocks(nb), kThreads, 0, getCurrentStream()>>>(
    static_cast<const float*>(x.const_data_ptr()), imp,
    static_cast<u8*>(out.data_ptr()), nb, K, rows, imp != nullptr ? 1 : 0
  );
  return out;
}

// x: float32 (..., K) with K a multiple of 32; returns uint8 (numel / 32, 18).
torch::stable::Tensor gguf_encode_iq4_nl_impl(
  const torch::stable::Tensor& x, const torch::stable::Tensor& importance,
  int64_t rows
) {
  quark::DeviceGuard guard(x);
  check_float_input(x, "input");
  int64_t K = last_dim(x);
  STD_TORCH_CHECK(K % 32 == 0 && rows > 0, "gguf iq4_nl encoder: bad K");
  const float* imp = importance_ptr(importance, K);
  int64_t nb = x.numel() / 32;
  auto out = new_bytes(x, nb, 18);
  if (nb == 0) {
    return out;
  }
  iq4_nl_kernel<<<num_blocks(nb), kThreads, 0, getCurrentStream()>>>(
    static_cast<const float*>(x.const_data_ptr()), imp,
    static_cast<u8*>(out.data_ptr()), nb, K, rows, imp != nullptr ? 1 : 0
  );
  return out;
}

// x: float32 (..., K) with K a multiple of 32; returns uint8 (numel / 32, 34).
torch::stable::Tensor gguf_encode_q8_0_impl(const torch::stable::Tensor& x) {
  quark::DeviceGuard guard(x);
  check_float_input(x, "input");
  STD_TORCH_CHECK(last_dim(x) % 32 == 0, "gguf q8_0 encoder: bad K");
  int64_t nb = x.numel() / 32;
  auto out = new_bytes(x, nb, 34);
  if (nb == 0) {
    return out;
  }
  q8_0_kernel<<<num_blocks(nb), kThreads, 0, getCurrentStream()>>>(
    static_cast<const float*>(x.const_data_ptr()),
    static_cast<u8*>(out.data_ptr()), nb
  );
  return out;
}

}  // namespace hw_emulation
}  // namespace quark
