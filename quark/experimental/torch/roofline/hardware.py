#
# Portions of this file are adapted from AMD Hyperloom:
# https://github.com/AMD-AGI/Hyperloom/blob/main/src/hyperloom/orchestrator/kernel/roofline_ceiling.py
#
# MIT License
#
# Copyright (c) 2026 Advanced Micro Devices, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Modifications copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Hardware bandwidth and achievable compute profiles shared by roofline callers."""

from typing import Any

HW_HBM_BW_GBPS: dict[str, float] = {
    "mi300x": 5300.0,
    "mi325x": 6000.0,
    "mi355x": 8000.0,
}

# Max-achievable (sustained) TFLOPS copied from Hyperloom's TraceLens-backed
# table. Unlike vendor peak, these values are suitable for the per-op time
# estimate used to rank candidate configs.
HW_ACHIEVABLE_TFLOPS: dict[str, dict[str, float]] = {
    "mi300x": {
        "bf16": 708.0,
        "fp16": 654.0,
        "fp8": 1273.0,
        "fp32": 163.0,
    },
    "mi325x": {
        "bf16": 843.0,
        "fp16": 794.0,
        "fp8": 1519.0,
        "fp32": 194.0,
    },
    "mi355x": {
        "bf16": 1686.0,
        "fp16": 1686.0,
        "fp8": 3567.0,
        "mxfp4": 5663.0,
        "fp32": 137.0,
    },
}


def instruction_issue_rates(runtime: dict[str, Any]) -> dict[str, float]:
    """Return whole-device CDNA issue envelopes using the device-reported clock.

    Model one full-wave VALU issue and one SALU issue per CU-clock, without
    dual-issue credit. Slower opcodes and dependencies still require source
    evidence in the cost tree; these are not sustained instruction benchmarks.
    LDS read bandwidth is 128 B/CU-clock on CDNA 3 and 256 on CDNA 4:
    https://www.amd.com/content/dam/amd/en/documents/instinct-tech-docs/white-papers/amd-cdna-4-architecture-whitepaper.pdf
    """
    arch = runtime.get("device_arch", "").split(":", 1)[0]
    lds_bytes = {"gfx942": 128, "gfx950": 256}.get(arch, 0)
    cycles = runtime.get("device_compute_units", 0) * runtime.get("device_clock_khz", 0) * 1000
    if not lds_bytes or cycles <= 0:
        return {}
    return {
        "vector_lane_issues_per_s": 64 * cycles,
        "scalar_issues_per_s": cycles,
        "lds_bytes_per_s": lds_bytes * cycles,
    }


def _compute_tag_for_activation(input_bpe: float) -> str:
    """Map the GEMM input-activation width to an achievable-TFLOPS table key.

    On AMD MFMA the matmul runs at the *input activation* precision, so a W4A8
    op (mxfp4 weight, fp8 activation) executes at the fp8 rate rather than the
    mxfp4 rate its weight width alone would imply. Weights are quantized at
    least as aggressively as activations here, so the activation is the wider
    operand that sets the instruction throughput.
    """
    if input_bpe <= 0.5:
        return "mxfp4"
    if input_bpe <= 1.0:
        return "fp8"
    if input_bpe <= 2.0:
        return "bf16"
    return "fp32"


def _resolve_achievable_tflops(gpu_type: str, input_compute_bpe: float) -> float:
    """Return the sustained compute peak for one operator's input precision."""
    table = HW_ACHIEVABLE_TFLOPS.get((gpu_type or "").strip().lower(), {})
    tag = _compute_tag_for_activation(input_compute_bpe)
    value = table.get(tag, 0.0)
    if value > 0:
        return value
    # A low-precision mode on an older target should not normally be generated,
    # but bf16 is a safe degradation path for direct API callers.
    return table.get("bf16", 0.0)
