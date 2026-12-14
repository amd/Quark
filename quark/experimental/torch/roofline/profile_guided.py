#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Preserve measured fixed costs and scale only mapped GEMM execution regions."""

from __future__ import annotations

import fnmatch
from dataclasses import asdict, dataclass, replace
from typing import Any

from quark.torch.quantization.config.config import QLayerConfig

from .hardware import HW_ACHIEVABLE_TFLOPS, HW_HBM_BW_GBPS, _compute_tag_for_activation
from .operators import OpDtypeInfo
from .profile import PerformanceProfile, ProfileGemm, _positive
from .quant_config import LayerConfigResolver, QuantConfigInput, first_tensor_config, load_quant_config, tensor_payload


def _target_dtype(
    row: ProfileGemm, resolver: LayerConfigResolver, kv_outputs: dict[str, Any] | None = None
) -> OpDtypeInfo:
    dtypes = []
    configs = []
    for name in row.module_names:
        layer = resolver.resolve(name, row.module_type_names)
        if layer is not None and kv_outputs:
            for pattern, kv_layer in kv_outputs.items():
                if fnmatch.fnmatchcase(name, pattern):
                    output_spec = first_tensor_config(layer.output_tensors)
                    cache_spec = first_tensor_config(kv_layer.output_tensors)
                    if output_spec is not None and output_spec == cache_spec:
                        # Runtime cache conversion is charged to its cache
                        # region; projection GEMM output remains native.
                        layer = replace(layer, output_tensors=None)
                    break
        configs.append((layer or QLayerConfig()).to_dict())
        source = row.source_dtype
        if layer is None:
            dtypes.append(source)
            continue
        weight_spec = first_tensor_config(layer.weight)
        weight, weight_name = tensor_payload(weight_spec, source.weight_bpe, source.weight_dtype)
        activation, activation_name = tensor_payload(
            first_tensor_config(layer.input_tensors), source.input_compute_bpe, source.input_dtype
        )
        output, output_name = tensor_payload(
            first_tensor_config(layer.output_tensors), source.output_bpe, source.output_dtype
        )
        if output != source.output_bpe:
            raise ValueError(f"Profile roofline cannot change output/KV precision of {name}")
        weight = min(weight, source.weight_bpe)
        # A measured packed source can upconvert before its GEMM. Reapplying
        # the same weight payload does not establish a different dispatch.
        # Preserve that observed compute floor instead of inventing FP4 compute.
        retained_upconversion = source.weight_compute_bpe > source.weight_bpe and weight == source.weight_bpe
        # An excluded/empty target preserves the source, including packed sources.
        dtypes.append(
            replace(
                source,
                weight_bpe=weight,
                weight_compute_bpe=(
                    source.weight_compute_bpe
                    if weight_spec is None or retained_upconversion
                    else min(weight, source.weight_compute_bpe)
                ),
                input_compute_bpe=max(activation, source.input_compute_bpe) if retained_upconversion else activation,
                weight_dtype=weight_name,
                input_dtype=activation_name,
                output_dtype=output_name,
            )
        )
    widths = {(x.weight_bpe, x.weight_compute_bpe, x.input_compute_bpe, x.output_bpe) for x in dtypes}
    if len(widths) != 1 or any(config != configs[0] for config in configs[1:]):
        raise ValueError(f"Candidate splits the precision of fused execution region {row.name}: {row.module_names}")
    return dtypes[0]


def _reference_time(row: ProfileGemm, dtype: OpDtypeInfo, gpu_type: str) -> float:
    tag = _compute_tag_for_activation(max(dtype.weight_compute_bpe, dtype.input_compute_bpe))
    peak = HW_ACHIEVABLE_TFLOPS[gpu_type].get(tag)
    if peak is None:
        raise ValueError(f"No {tag} compute profile for {gpu_type}")
    traffic = (
        row.weight_elements * dtype.weight_bpe
        + row.input_elements * dtype.input_bpe
        + row.output_elements * dtype.output_bpe
    )
    return max(row.flops / (peak * 1e12), traffic / (HW_HBM_BW_GBPS[gpu_type] * 1e9))


@dataclass(frozen=True)
class GemmPrediction:
    name: str
    module_names: tuple[str, ...]
    measured_native_time_s: float
    native_roofline_time_s: float
    target_roofline_time_s: float
    predicted_time_s: float
    # This follows the resolved candidate QConfig, not kernel names or whether
    # the ideal time changes. Excluded/native GEMMs still retain three times.
    is_quantized: bool = False
    # No target checkpoint is measured during scoring. Changed compute widths
    # are an assumption about backend dispatch, not confirmed kernel precision.
    target_compute_assumed: bool = False


@dataclass(frozen=True)
class ProfilePrediction:
    profile_id: str
    phase: str
    baseline_time_s: float
    fixed_time_s: float
    predicted_time_s: float
    baseline_tok_per_sec: float
    predicted_tok_per_sec: float
    predicted_speedup: float
    gemms: tuple[GemmPrediction, ...]
    assumptions: tuple[str, ...]
    cache_regions: tuple[dict[str, Any], ...] = ()

    @property
    def quantized_gemm_time_s(self) -> float:
        """Original measured time of mapped GEMMs quantized by this candidate."""
        return sum(row.measured_native_time_s for row in self.gemms if row.is_quantized)

    @property
    def non_quantized_gemm_time_s(self) -> float:
        """Original measured time of mapped GEMMs kept native or excluded."""
        return sum(row.measured_native_time_s for row in self.gemms if not row.is_quantized)

    @property
    def unchanged_time_s(self) -> float:
        """Native/excluded GEMMs plus residual work held fixed in the estimate.

        The residual can contain quantizable GEMMs without reliable attribution;
        it must not be interpreted as entirely non-quantizable work.
        """
        return self.fixed_time_s + self.non_quantized_gemm_time_s

    def to_dict(self) -> dict[str, Any]:
        """Return three-time evidence and candidate-specific time categories."""
        return {
            **asdict(self),
            "quantized_gemm_time_s": self.quantized_gemm_time_s,
            "non_quantized_gemm_time_s": self.non_quantized_gemm_time_s,
            "unchanged_time_s": self.unchanged_time_s,
        }


def predict_profile_roofline(
    profile: PerformanceProfile,
    quant_config: QuantConfigInput = None,
    *,
    added_quantization_time_s: float = 0.0,
    kv_cache_prediction: dict[str, Any] | None = None,
) -> ProfilePrediction:
    """Estimate a candidate using a measured baseline and per-GEMM roofline ratios.

    :param profile: Validated evidence for the exact deployment workload.
    :param quant_config: Standard Quark QConfig or exported Quark JSON.
    :param added_quantization_time_s: Additional online cost over the same window.
        Zero means unmodeled overhead, not a measurement of zero overhead.
    :return: Predicted performance, fixed costs, and all three GEMM times.
    :param kv_cache_prediction: Validated source-only prediction for this exact
        profile, produced before candidate scoring. Required for FP8 KV changes.
    :raises ValueError: If KV evidence is missing/incompatible or a fusion breaks.
    """
    _positive("added_quantization_time_s", added_quantization_time_s, allow_zero=True)
    config = load_quant_config(quant_config)
    cache_regions: tuple[dict[str, Any], ...] = ()
    fixed = profile.fixed_time_s
    if config.kv_cache_quant_config:
        if not kv_cache_prediction or kv_cache_prediction.get("profile_id") != profile.artifact_id:
            raise ValueError("profile_roofline KV changes require source evidence for this exact profile")
        if (
            kv_cache_prediction.get("status") != "complete"
            or kv_cache_prediction.get("target_timings_used") is not False
        ):
            raise ValueError("KV prediction must be complete and source-only")
        if kv_cache_prediction.get("target_kv_dtype") != "fp8":
            raise ValueError("KV prediction must describe the FP8 target dispatch")
        if set(config.kv_cache_quant_config) != set(kv_cache_prediction.get("quant_config_patterns", [])):
            raise ValueError("KV prediction does not cover this candidate's cache projection patterns")
        for layer in config.kv_cache_quant_config.values():
            width, dtype = tensor_payload(first_tensor_config(layer.output_tensors), 2)
            if width != 1 or "fp8" not in dtype:
                raise ValueError("KV prediction currently supports FP8 cache specifications")
        cache_regions = tuple(kv_cache_prediction["regions"])
        if any(
            kernel == gemm.source_kernel and kernel
            for region in cache_regions
            for kernel in region["dispatch"]["native"]["kernels"]
            for gemm in profile.gemms
        ):
            raise ValueError("KV and GEMM execution regions overlap")
        fixed -= sum(region["native_time_s"] for region in cache_regions)
        _positive("remaining fixed time after KV attribution", fixed, allow_zero=True)
    resolver = LayerConfigResolver(config, exported=True)
    rows = []
    for row in profile.gemms:
        target_dtype = _target_dtype(row, resolver, config.kv_cache_quant_config if cache_regions else None)
        native = _reference_time(row, row.source_dtype, profile.scenario.gpu_type)
        target = _reference_time(row, target_dtype, profile.scenario.gpu_type)
        is_quantized = any(
            layer is not None
            and any(
                first_tensor_config(getattr(layer, field)) is not None
                for field in ("weight", "input_tensors", "output_tensors")
            )
            for layer in (resolver.resolve(name, row.module_type_names) for name in row.module_names)
        )
        rows.append(
            GemmPrediction(
                row.name,
                row.module_names,
                row.measured_time_s,
                native,
                target,
                row.measured_time_s * target / native,
                is_quantized,
                (target_dtype.weight_compute_bpe, target_dtype.input_compute_bpe)
                != (row.source_dtype.weight_compute_bpe, row.source_dtype.input_compute_bpe),
            )
        )
    predicted = fixed + sum(row.predicted_time_s for row in rows) + added_quantization_time_s
    predicted += sum(region["predicted_time_s"] for region in cache_regions)
    return ProfilePrediction(
        profile.artifact_id,
        profile.phase,
        profile.total_time_s,
        fixed,
        predicted,
        profile.token_count / profile.total_time_s,
        profile.token_count / predicted,
        profile.total_time_s / predicted,
        tuple(rows),
        (
            "GEMM efficiency relative to roofline is assumed unchanged",
            "Changed target compute widths are inferred from QConfig; backend dispatch is not verified",
            "Observed source upconversion is retained when the weight payload is unchanged",
            "Remaining fixed execution regions, scheduling, routing and overlap are assumed unchanged",
            *(kv_cache_prediction["assumptions"] if cache_regions else []),
            *(
                [
                    "Source-described attention input/output interfaces and dispatch are assumed unchanged by weight-only candidate quantization"
                ]
                if cache_regions
                else []
            ),
            "Reference traffic excludes scale buffers and extra quantization traffic",
            "Additional online quantization cost is unmodeled"
            if not added_quantization_time_s
            else "Additional online quantization cost supplied by caller",
            *profile.notes,
        ),
        cache_regions,
    )
