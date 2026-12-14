#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Profile collection and candidate scoring adapter for module search."""

from __future__ import annotations

import importlib
import logging
import tempfile
from pathlib import Path
from typing import Any

from quark.experimental.torch.roofline import RooflineCalculator, RooflineScenario
from quark.experimental.torch.roofline.collect import collect_baseline_profile, profile_runtime_identity
from quark.experimental.torch.roofline.profile import PerformanceProfile
from quark.experimental.torch.roofline.profile_guided import predict_profile_roofline

from .config import MixPrecisionConfig, RooflineMetrics
from .utils import create_qconfig_from_quant_config

logger = logging.getLogger(__name__)


def score_profile_candidates(
    configs: list[Any],
    *,
    model: Any,
    model_path: str,
    config: MixPrecisionConfig,
    gpu_type: str,
    num_gpus: int,
    runtime_args: list[str],
    source_weight_bitwidth_by_layer: dict[str, int] | None = None,
) -> tuple[list[float], dict[int, RooflineMetrics], dict[str, Any]]:
    """Prepare baseline evidence once and score all standard candidate QConfigs."""
    scenario = RooflineScenario(
        **(
            config.roofline_scenario
            or {
                "gpu_type": gpu_type,
                "num_gpus": num_gpus,
                "include_prefill": False,
                "kv_cache_dtype": "auto",
            }
        )
    )
    directory = config.roofline_profile_dir or tempfile.mkdtemp(prefix="quark-roofline-")
    profile_path = str(Path(directory) / "profile.json")
    if not Path(profile_path).is_file():
        metadata = RooflineCalculator.from_model(model).metadata
        names = {name for row in metadata.linear_ops for name in (row.module_names or (row.name,))}
        names.update(projection.config_name for row in metadata.moe_ops for projection in row.projections)
        profile_path = collect_baseline_profile(
            model_path,
            scenario,
            directory,
            runtime_args=config.roofline_runtime_args if config.roofline_runtime_args is not None else runtime_args,
            canonical_names=sorted(names),
            runtime_env=config.roofline_runtime_env,
        )
    # A retry may already have completed profiling before search failed.
    # Reuse only after checkpoint, workload and runtime compatibility checks.
    profile = PerformanceProfile.load(profile_path)
    if scenario.num_gpus != num_gpus or scenario.gpu_type != gpu_type:
        raise ValueError("Profile hardware/TP does not match the search target")
    if profile.phase != "decode":
        raise ValueError("Module search currently requires a decode performance profile")
    profile.validate_compatibility(
        model_path,
        scenario,
        runtime=profile_runtime_identity(
            model_path,
            scenario,
            config.roofline_runtime_args if config.roofline_runtime_args is not None else runtime_args,
            runtime_env=config.roofline_runtime_env,
        ),
    )
    kv_prediction = None
    if config.kv_cache_quant:
        provider_path = config.roofline_kv_analysis_provider
        if provider_path is None:
            raise ValueError("profile_roofline KV search requires a source-analysis provider")
        module_name, function_name = provider_path.split(":", 1)
        provider = getattr(importlib.import_module(module_name), function_name)
        kv_prediction = provider(profile, options=config.roofline_kv_analysis_options or {})
    metrics = {}
    raw = []
    for rank, candidate in enumerate([None, *configs]):
        kwargs = (
            {"source_weight_bitwidth_by_layer": source_weight_bitwidth_by_layer}
            if source_weight_bitwidth_by_layer is not None
            else {}
        )
        qconfig = (
            None
            if candidate is None
            else create_qconfig_from_quant_config(
                model,
                candidate,
                exclude_patterns=config.exclude_patterns,
                min_kv_scale=config.min_kv_scale,
                **kwargs,
            )
        )
        prediction = predict_profile_roofline(profile, qconfig, kv_cache_prediction=kv_prediction)
        metrics[rank] = RooflineMetrics(
            {scenario.batch_size: prediction.predicted_tok_per_sec},
            None,
            source="profile_roofline",
            predicted_speedup=prediction.predicted_speedup,
            profile_prediction=prediction.to_dict(),
        )
        if rank:
            raw.append(prediction.predicted_tok_per_sec)
        logger.info(
            "profile_roofline rank=%d: %.1f decode tok/s, predicted %.3fx, "
            "quantized GEMM %.1f%%, non-quantized GEMM %.1f%%, residual fixed %.1f%%",
            rank,
            prediction.predicted_tok_per_sec,
            prediction.predicted_speedup,
            100 * prediction.quantized_gemm_time_s / prediction.baseline_time_s,
            100 * prediction.non_quantized_gemm_time_s / prediction.baseline_time_s,
            100 * prediction.fixed_time_s / prediction.baseline_time_s,
        )
    low, high = min(raw), max(raw)
    scores = [1.0] * len(raw) if high == low else [(value - low) / (high - low) for value in raw]
    context = {
        "method": "profile_roofline",
        "profile_path": str(Path(profile_path).resolve()),
        "profile_id": profile.artifact_id,
        "gpu_type": scenario.gpu_type,
        "num_gpus": scenario.num_gpus,
        "score_batch": scenario.batch_size,
        "isl": scenario.isl,
        "osl": scenario.osl,
        **({"kv_cache_analysis_packet_id": kv_prediction["packet_id"]} if kv_prediction else {}),
    }
    return scores, metrics, context
