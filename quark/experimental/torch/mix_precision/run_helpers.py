#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Runtime helpers for mix-precision search scripts (model loading, vLLM engine args, result display)."""

from __future__ import annotations

import inspect
import logging
from dataclasses import dataclass
from typing import Any

import torch

from quark.experimental.torch.roofline import RooflineCalculator, RooflineScenario, theoretical_speedup
from quark.experimental.torch.roofline.model import ModelPerfMeta

from .config import (
    ConfigEvalResult,
    HardwareTarget,
    RooflineMetrics,
    SearchResult,
    get_partition_mode,
    normalize_quant_mode,
)
from .hardware import get_hardware_info
from .model_loading import _isolate_vllm_configs, _transformers_output_recorder_compatibility
from .moe_backend import split_moe_backend_args
from .utils import categorize_layers, create_qconfig_from_quant_config
from .vllm_args import VllmArgs, parse_vllm_args

logger = logging.getLogger(__name__)

# Display the concurrency sweep separately from the representative search point.
ROOFLINE_BATCH_SIZES: tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)
ROOFLINE_SCORE_BATCH: int = 128
ROOFLINE_ISL: int = 8192
ROOFLINE_OSL: int = 1024


def _op_roofline_workload(scenario: dict[str, Any] | None) -> dict[str, Any]:
    """Keep standalone defaults while honoring a caller's scoring workload."""
    scenario = scenario or {}
    return {
        "score_batch": scenario.get("batch_size", ROOFLINE_SCORE_BATCH),
        "isl": scenario.get("isl", ROOFLINE_ISL),
        "osl": scenario.get("osl", ROOFLINE_OSL),
    }


@dataclass(frozen=True)
class _HardwareSearchPolicy:
    """Hardware-specific inputs for the shared roofline search algorithm."""

    gpu_type: str
    anchor_mode: str
    other_layer_mode: str = "native"


def _get_hardware_search_policy(hardware: HardwareTarget | str) -> _HardwareSearchPolicy:
    """Return the roofline policy for a supported hardware target."""
    info = get_hardware_info(hardware)
    return _HardwareSearchPolicy(info.roofline_gpu_type, info.anchor_mode, info.other_layer_mode)


def extract_tp_from_vllm_args(vllm_cli_args: list[str]) -> int:
    """Use the native parser's TP value for resource and roofline calculations."""
    return int(parse_vllm_args(vllm_cli_args).get("tensor_parallel_size", 1))


@_isolate_vllm_configs()
def load_transformers_model(
    model_path: str,
    *,
    torch_dtype: str | torch.dtype = "auto",
    device_map: str | None = None,
    trust_remote_code: bool = True,
) -> torch.nn.Module:
    """Load a Hugging Face model or a metadata-only skeleton for search."""
    if device_map == "meta":
        from quark.experimental.torch.roofline.model import load_model_skeleton

        # QConfig probing needs logical layer shapes, not packed checkpoint
        # storage (e.g. DeepSeek V4's FP4 experts inside HF FP8Experts).
        with _transformers_output_recorder_compatibility():
            return load_model_skeleton(model_path, trust_remote_code=trust_remote_code)

    if isinstance(torch_dtype, torch.dtype):
        dtype_map = {
            torch.float16: "float16",
            torch.bfloat16: "bfloat16",
            torch.float32: "float32",
        }
        data_type = dtype_map.get(torch_dtype)
        if data_type is None:
            raise ValueError(f"Unsupported torch_dtype: {torch_dtype}")
    else:
        data_type = torch_dtype

    from quark.torch.utils.llm import get_model

    with _transformers_output_recorder_compatibility():
        model, _ = get_model(
            model_path,
            data_type=data_type,
            device=device_map or "cuda",
            multi_gpu=False,
            multi_device=False,
            attn_implementation="eager",
            trust_remote_code=trust_remote_code,
        )
    return model


def _validate_moe_backend(vllm_cli_args: list[str]) -> list[str]:
    """Validate arguments; search workers negotiate concrete plugin adapters."""
    split_moe_backend_args(vllm_cli_args)
    return list(vllm_cli_args)


def resolve_search_memory_args(args: list[str], override: float | None = None) -> tuple[list[str], float]:
    """Search memory: phase override > explicit native argument > 0.75."""
    engine_args, _ = split_moe_backend_args(args)
    values = parse_vllm_args(engine_args)
    utilization = float(values.get("gpu_memory_utilization", 0.75) if override is None else override)
    if not 0 < utilization <= 1:
        raise ValueError("search gpu-memory-utilization must be finite and in (0, 1]")
    return list(args), utilization


def is_out_of_memory(error: BaseException) -> bool:
    """Recognize local and RPC-wrapped allocator OOMs, including exception causes."""
    seen: set[int] = set()
    while id(error) not in seen:
        seen.add(id(error))
        text = f"{type(error).__name__}: {error}".lower()
        if isinstance(error, torch.OutOfMemoryError) or any(
            marker in text for marker in ("outofmemoryerror", "out of memory", "hiperroroutofmemory")
        ):
            return True
        cause = error.__cause__
        if cause is None and not error.__suppress_context__:
            cause = error.__context__
        if cause is None:
            break
        error = cause
    return False


def build_vllm_engine_kwargs(vllm_cli_args: list[str], llm_cls: type) -> dict[str, Any]:
    """Parse extra vLLM CLI args and return kwargs suitable for LLM()."""

    vllm_cli_args, memory = resolve_search_memory_args(vllm_cli_args)
    vllm_cli_args = _validate_moe_backend(vllm_cli_args)
    kwargs = VllmArgs(vllm_cli_args).resolve(required={"enforce_eager": True})
    llm_signature = inspect.signature(llm_cls.__init__)
    accepts_var_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in llm_signature.parameters.values())
    if not accepts_var_kwargs:
        valid_keys = {
            name
            for name, param in llm_signature.parameters.items()
            if name != "self" and param.kind != inspect.Parameter.VAR_POSITIONAL
        }
        unsupported = sorted(set(kwargs) - valid_keys)
        if unsupported:
            raise ValueError(
                "Parsed vLLM args are not accepted by LLM(): "
                + ", ".join(f"--{name.replace('_', '-')}" for name in unsupported)
            )

    kwargs["gpu_memory_utilization"] = memory
    return kwargs


def extend_vllm_server_cmd(cmd: list[str], vllm_cli_args: list[str]) -> None:
    """Append validated vLLM args and enforce eager execution."""
    VllmArgs(_validate_moe_backend(vllm_cli_args)).resolve(required={"enforce_eager": True})
    cmd.extend(vllm_cli_args)
    cmd.append("--enforce-eager")


# ---------------------------------------------------------------------------
# Result display helpers
# ---------------------------------------------------------------------------


def _format_metric(value: object) -> str:
    if isinstance(value, int | float):
        return f"{value:.4f}"
    return str(value)


def _numeric_metric(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def _get_result_partitions(config: dict[str, str]) -> list[str]:
    partition_order = [
        "linear_attn",
        "self_attn",
        "dense_mlp",
        "routed_moe",
        "shared_expert",
        "kv_cache",
        "attention",
    ]
    partitions = [p for p in partition_order if f"{p}_mode" in config]
    if "mlp_mode" in config and not any(p in partitions for p in ("dense_mlp", "routed_moe")):
        partitions.insert(2, "mlp")
    return partitions


def _render_results_table_lines(
    sorted_results: list[ConfigEvalResult],
    metric_name: str,
    best_config: dict[str, str] | None,
    partitions: list[str],
    *,
    score_batch: int = ROOFLINE_SCORE_BATCH,
) -> list[str]:
    """Render the accuracy results table (one config per row, by rank)."""
    if not sorted_results:
        return []

    rows: list[list[str]] = []
    for res in sorted_results:
        raw = res.metrics.get(metric_name, "")
        metric_str = f"{float(raw):.4f}" if isinstance(raw, int | float) else str(raw)
        modes = [normalize_quant_mode(str(res.config.get(f"{p}_mode", "native"))) for p in partitions]
        is_best = res.rank != 0 and best_config is not None and res.config == best_config
        speedup = res.roofline.theoretical_speedup if res.roofline is not None else None
        rows.append(
            [
                str(res.rank),
                metric_str,
                *modes,
                f"{speedup:.3f}x" if speedup is not None else "—",
                "YES" if is_best else "NO",
            ]
        )

    headers = ["Rank", metric_name, *partitions, f"Theo speedup@bs{score_batch}", "is_best_config"]
    widths = [max(len(h), max((len(r[i]) for r in rows), default=0)) + 2 for i, h in enumerate(headers)]

    def fmt_row(cells: list[str]) -> str:
        return "".join(c.ljust(w) for c, w in zip(cells, widths, strict=True))

    sep = "-" * sum(widths)
    return [sep, fmt_row(headers), sep, *[fmt_row(r) for r in rows], sep]


def _render_metric_dot_plot(
    sorted_results: list[ConfigEvalResult],
    baseline_metric: object,
    metric_name: str,
    best_config: dict[str, str] | None,
) -> list[str]:
    numeric_points = []
    for res in sorted_results:
        metric_val = _numeric_metric(res.metrics.get(metric_name))
        if metric_val is None:
            continue
        numeric_points.append(
            {
                "rank": res.rank,
                "metric": metric_val,
                "is_best": best_config is not None and res.config == best_config,
            }
        )

    if not numeric_points:
        return []

    baseline_val = _numeric_metric(baseline_metric)
    y_values = [point["metric"] for point in numeric_points]
    if baseline_val is not None:
        y_values.append(baseline_val)

    y_min = min(y_values)
    y_max = max(y_values)
    if y_max == y_min:
        pad = max(abs(y_max) * 0.01, 0.001)
    else:
        pad = max((y_max - y_min) * 0.1, 0.001)
    y_min -= pad
    y_max += pad

    rows = 10
    cell_width = max(3, len(str(max(point["rank"] for point in numeric_points))) + 1)
    chart_width = len(numeric_points) * cell_width
    x_positions = [idx * cell_width + cell_width // 2 for idx in range(len(numeric_points))]
    grid = [[" " for _ in range(chart_width)] for _ in range(rows)]

    def _metric_to_row(metric_val: float) -> int:
        if y_max == y_min:
            return rows // 2
        scaled = (y_max - metric_val) / (y_max - y_min)
        return min(rows - 1, max(0, round(scaled * (rows - 1))))

    if baseline_val is not None:
        baseline_row = _metric_to_row(baseline_val)
        for idx in range(chart_width):
            grid[baseline_row][idx] = "-"

    for x_pos, point in zip(x_positions, numeric_points, strict=True):
        marker = "@" if point["is_best"] else "o"
        grid[_metric_to_row(point["metric"])][x_pos] = marker

    axis_width = len(f"{y_max:.4f}")
    chart_lines = [f"{metric_name} dot plot by rank (o=config, @=best, -=baseline)"]
    for row_idx, row in enumerate(grid):
        tick_val = y_max - (y_max - y_min) * row_idx / (rows - 1)
        chart_lines.append(f"{tick_val:>{axis_width}.4f} |{''.join(row)}")

    chart_lines.append(f"{'':>{axis_width}} +{'-' * chart_width}")

    rank_chars = [" " for _ in range(chart_width)]
    for x_pos, point in zip(x_positions, numeric_points, strict=True):
        rank_str = str(point["rank"])
        start = min(chart_width - len(rank_str), max(0, x_pos - len(rank_str) // 2))
        for idx, char in enumerate(rank_str):
            rank_chars[start + idx] = char
    chart_lines.append(f"{'rank':>{axis_width}}  {''.join(rank_chars)}")
    return chart_lines


def compute_roofline_scores(
    configs: list[Any],
    *,
    model: Any,
    gpu_type: str,
    num_gpus: int,
    exclude_patterns: list[str] | None,
    isl: int = 8192,
    osl: int = 1024,
) -> list[float]:
    """Compute normalized roofline scores [0, 1] for each config.

    Uses ROOFLINE_SCORE_BATCH (currently batch=128) as the representative decode point.
    Score 1.0 = highest tok/s config, 0.0 = lowest. All-equal configs get 1.0.
    Returns a list parallel to ``configs``; returns [0.0, ...] if roofline
    meta cannot be loaded.
    """
    if not configs:
        return []
    results = [
        ConfigEvalResult(config=cfg, metrics={}, relative_change={}, is_valid=True, rank=index + 1)
        for index, cfg in enumerate(configs)
    ]
    tps = _compute_roofline_tps_by_batch(
        results,
        model_path=None,
        model=model,
        gpu_type=gpu_type,
        num_gpus=num_gpus,
        exclude_patterns=exclude_patterns,
        batch_sizes=(ROOFLINE_SCORE_BATCH,),
        isl=isl,
        osl=osl,
    )
    if not tps:
        return [0.0] * len(configs)
    raw = [tps[index + 1][ROOFLINE_SCORE_BATCH] for index in range(len(configs))]
    lo, hi = min(raw), max(raw)
    if hi == lo:
        return [1.0] * len(raw)
    return [(v - lo) / (hi - lo) for v in raw]


def _render_simple_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Render a left-justified fixed-width table (header + separator lines)."""
    if not rows:
        return []
    widths = [max(len(h), max((len(r[i]) for r in rows), default=0)) + 2 for i, h in enumerate(headers)]

    def fmt(cells: list[str]) -> str:
        return "".join(c.ljust(w) for c, w in zip(cells, widths, strict=True))

    sep = "-" * sum(widths)
    return [sep, fmt(headers), sep, *[fmt(r) for r in rows], sep]


def _with_original_model(
    results: list[ConfigEvalResult],
    *,
    metrics: dict[str, Any] | None = None,
    roofline: RooflineMetrics | None = None,
) -> list[ConfigEvalResult]:
    """Prepend a reference row without inserting it into the search space."""
    candidates = [row for row in results if row.rank != 0]
    original = next((row for row in results if row.rank == 0), None)
    if original is None:
        original = ConfigEvalResult(
            config={key: "native" for row in candidates for key in row.config if key.endswith("_mode")},
            metrics=dict(metrics or {}),
            relative_change={},
            is_valid=True,
            rank=0,
            roofline=roofline,
        )
    return [original, *candidates]


def _attach_roofline_metrics(
    results: list[ConfigEvalResult],
    roofline_tps: dict[int, dict[int, float]],
    prefill_scores: dict[int, Any],
    *,
    score_batch: int,
) -> dict[int, RooflineMetrics]:
    """Retain absolute ceilings and baseline ratios in serializable results."""
    baseline_tps = roofline_tps.get(0, {}).get(score_batch)
    baseline_prefill = getattr(prefill_scores.get(0), "prefill_tok_per_sec", None)
    metrics_by_rank = {}
    for row in results:
        decode_tps = roofline_tps.get(row.rank)
        if decode_tps is None:
            row.roofline = None
            continue
        prefill_tps = getattr(prefill_scores.get(row.rank), "prefill_tok_per_sec", None)
        row.roofline = RooflineMetrics(
            decode_tok_per_sec=dict(decode_tps),
            theoretical_speedup=theoretical_speedup(decode_tps.get(score_batch), baseline_tps),
            prefill_tok_per_sec=prefill_tps if prefill_tps is not None and prefill_tps > 0 else None,
            prefill_theoretical_speedup=theoretical_speedup(prefill_tps, baseline_prefill),
        )
        metrics_by_rank[row.rank] = row.roofline
    return metrics_by_rank


def compute_and_display_roofline(
    configs: list[Any],
    *,
    model: Any,
    gpu_type: str,
    num_gpus: int,
    exclude_patterns: list[str] | None,
    score_batch: int = ROOFLINE_SCORE_BATCH,
    batch_sizes: tuple[int, ...] = ROOFLINE_BATCH_SIZES,
    isl: int = ROOFLINE_ISL,
    osl: int = ROOFLINE_OSL,
    roofline_results: dict[int, RooflineMetrics] | None = None,
    roofline_meta: ModelPerfMeta | None = None,
) -> list[float]:
    """Compute the per-op decode roofline for every candidate config, log
    summary and operator detail tables, and return normalized [0, 1] scores
    (parallel to ``configs``).

    Table 1 — peak tok/s per config across ``batch_sizes``, rendered by the
              same ``_compute_roofline_tps_by_batch`` / ``_render_roofline_table_lines``
              helpers used at the end of a run (Rank + one column per batch).
    Table 2 — batch-1 prefill op/memory/aggregate-compute projections; report
              only and never used by the search score.
    Table 3 — the batch used for scoring (``score_batch``), with the qconfig
              mode columns plus final/memory/compute tok/s, bound and normalized
              score at that batch (1.0 = fastest).
    Table 4 — per-op decode breakdown for the fastest config at ``score_batch``.

    Returns ``[0.0, ...]`` when the model meta cannot be loaded.
    """
    if roofline_results is not None:
        roofline_results.clear()
    if not configs:
        return []

    # Wrap the candidate configs as rank-ordered results (rank = idx + 1) so we
    # can reuse the verified tok/s computation + renderer. Metrics are empty —
    # this runs before any eval.
    results = _with_original_model(
        [
            ConfigEvalResult(config=cfg, metrics={}, relative_change={}, is_valid=True, rank=i + 1)
            for i, cfg in enumerate(configs)
        ]
    )

    # Score the roofline over the display batches plus the scoring batch (so the
    # score column is always available even if score_batch ∉ batch_sizes).
    tps_batches = tuple(sorted(set(batch_sizes) | {score_batch}))
    score_details: dict[tuple[int, int], Any] = {}
    prefill_scores: dict[int, Any] = {}
    roofline_tps = _compute_roofline_tps_by_batch(
        results,
        model_path=None,
        gpu_type=gpu_type,
        num_gpus=num_gpus,
        batch_sizes=tps_batches,
        isl=isl,
        osl=osl,
        model=model,
        roofline_meta=roofline_meta,
        exclude_patterns=exclude_patterns,
        score_details=score_details,
        prefill_scores=prefill_scores,
    )
    if not roofline_tps:
        logger.warning("roofline scoring: cannot load model meta; scores default to 0")
        return [0.0] * len(configs)

    metrics_by_rank = _attach_roofline_metrics(results, roofline_tps, prefill_scores, score_batch=score_batch)
    if roofline_results is not None:
        roofline_results.update(metrics_by_rank)
    logger.info(
        "Rank 0 is the original model; theoretical speedup = candidate tok/s / original tok/s at the same workload."
    )

    # ── Table 1: tok/s per config per batch (identical to the end-of-run table) ──
    logger.info("")
    logger.info(
        "Per-op decode roofline tok/s (aggregate-memory fallback; gpu=%s x %d, isl=%d, osl=%d)",
        gpu_type,
        num_gpus,
        isl,
        osl,
    )
    for line in _render_roofline_table_lines(results, roofline_tps, batch_sizes):
        logger.info(line)

    prefill_lines = _render_prefill_roofline_table_lines(results, prefill_scores)
    if prefill_lines:
        logger.info("")
        logger.info(
            "Prefill roofline tok/s (batch=1; gpu=%s x %d, isl=%d, osl=%d; not used for ranking)",
            gpu_type,
            num_gpus,
            isl,
            osl,
        )
        for line in prefill_lines:
            logger.info(line)

    # ── normalized scores at the scoring batch ──
    raw_score = [roofline_tps[i + 1].get(score_batch, 0.0) for i in range(len(configs))]
    lo, hi = min(raw_score), max(raw_score)
    scores = [1.0] * len(raw_score) if hi == lo else [(v - lo) / (hi - lo) for v in raw_score]

    # ── Table 2: qconfig modes + tok/s + normalized score at the scoring batch ──
    partitions = _get_result_partitions(configs[0])
    logger.info("")
    logger.info("Roofline normalized score (scoring batch bs=%d; 1.0 = fastest)", score_batch)
    headers2 = [
        "Rank",
        *partitions,
        f"tok/s@bs{score_batch}",
        "agg-mem",
        "op",
        "op-mem",
        "op-cmp",
        "selected",
        "Theo speedup",
        "score",
    ]
    rows2: list[list[str]] = []
    for res in results:
        cfg = res.config
        detail = score_details.get((res.rank, score_batch))
        speedup = metrics_by_rank[res.rank].theoretical_speedup
        rows2.append(
            [
                str(res.rank),
                *[normalize_quant_mode(str(cfg.get(f"{p}_mode", "native"))) for p in partitions],
                f"{roofline_tps[res.rank][score_batch]:.1f}",
                f"{detail.aggregate_memory_tok_per_sec:.1f}" if detail is not None else "—",
                f"{detail.op_roofline_tok_per_sec:.1f}" if detail is not None and detail.uses_op_model else "—",
                f"{detail.mem_tok_per_sec:.1f}" if detail is not None else "—",
                (f"{detail.compute_tok_per_sec:.1f}" if detail is not None and detail.compute_tok_per_sec > 0 else "—"),
                str(detail.selected_source) if detail is not None else "unknown",
                f"{speedup:.3f}x" if speedup is not None else "—",
                f"{scores[res.rank - 1]:.4f}" if res.rank > 0 else "reference",
            ]
        )
    for line in _render_simple_table(headers2, rows2):
        logger.info(line)

    fastest_index = max(range(len(raw_score)), key=raw_score.__getitem__)
    fastest_detail = score_details.get((fastest_index + 1, score_batch))
    if fastest_detail is not None and fastest_detail.ops:
        logger.info("")
        logger.info(
            "Per-op decode breakdown for fastest config (rank=%d, bs=%d)",
            fastest_index + 1,
            score_batch,
        )
        for line in _render_op_roofline_lines(fastest_detail.ops):
            logger.info(line)

    return scores


def _find_hardware_start_config(
    configs: list[Any],
    scores: list[float] | None,
    anchor_mode: str,
    *,
    other_layer_mode: str = "native",
) -> int:
    """Return the hardware anchor, with deterministic user-config fallbacks.

    Routed MoE uses ``anchor_mode``; other layer partitions use
    ``other_layer_mode``. Shared experts, KV cache and attention operations
    remain native. When other layers stay native, dense models use
    ``anchor_mode`` for their MLP. If ``--search_configs`` removes the
    requested recipe, prefer an available anchor-partition-only candidate.
    Roofline scores select the fastest anchor or, if no anchor exists, the
    lowest-score config. Without scores, preserve candidate order within these
    fallbacks.
    """
    if not configs:
        raise ValueError("hardware search requires at least one candidate config")
    if scores is not None and len(configs) != len(scores):
        raise ValueError(f"config/score length mismatch: {len(configs)} configs, {len(scores)} scores")

    if any("routed_moe_mode" in cfg for cfg in configs):
        anchor_partition = "routed_moe"
    elif any("dense_mlp_mode" in cfg for cfg in configs):
        anchor_partition = "dense_mlp"
    else:
        anchor_partition = "mlp"  # Legacy externally supplied configs.

    preferred_mode = (
        anchor_mode if anchor_partition == "routed_moe" or other_layer_mode == "native" else other_layer_mode
    )
    fixed_modes = {"shared_expert_mode", "kv_cache_mode", "attention_mode"}

    def matches_recipe(cfg: Any, mode: str | None = None, layer_mode: str = "native") -> bool:
        anchor_key = f"{anchor_partition}_mode"
        partition_mode = get_partition_mode(cfg, anchor_partition)
        if (
            mode is not None
            and (anchor_key in cfg or layer_mode == "native")
            and partition_mode != normalize_quant_mode(mode)
        ):
            return False
        if mode is None and partition_mode == "native":
            return False
        return all(
            key == anchor_key
            or not key.endswith("_mode")
            or normalize_quant_mode(str(value)) == ("native" if key in fixed_modes else layer_mode)
            for key, value in cfg.items()
        )

    preferred = [i for i, cfg in enumerate(configs) if matches_recipe(cfg, preferred_mode, other_layer_mode)]
    if preferred:
        return max(preferred, key=lambda i: (scores[i], i)) if scores is not None else preferred[0]

    anchor_only = [i for i, cfg in enumerate(configs) if matches_recipe(cfg)]
    if anchor_only:
        fallback = max(anchor_only, key=lambda i: (scores[i], i)) if scores is not None else anchor_only[0]
        logger.warning(
            "Preferred hardware anchor (%s=%s, other layers=%s, shared/KV/attention=native) is unavailable; "
            "using anchor-only candidate idx=%d instead: %s",
            anchor_partition,
            preferred_mode,
            other_layer_mode,
            fallback,
            configs[fallback],
        )
        return fallback

    fallback = min(range(len(configs)), key=lambda i: (scores[i], i)) if scores is not None else 0
    logger.warning(
        "No feed-forward-only hardware anchor is available; using fallback candidate idx=%d: %s",
        fallback,
        configs[fallback],
    )
    return fallback


def _next_roofline_neighbor(
    *,
    scores: list[float],
    visited: set[int],
    current_idx: int,
    move_higher: bool,
) -> int | None:
    """Return the nearest unvisited roofline neighbour in one direction.

    ``(score, original_index)`` forms a total order so equal-score configs are
    still visited deterministically. Moving higher after a valid evaluation is
    deliberately incremental; choosing the maximum score here would skip the
    accuracy frontier that early-stop is supposed to locate.
    """
    if current_idx < 0 or current_idx >= len(scores):
        raise IndexError(f"current_idx {current_idx} is out of range for {len(scores)} roofline scores")

    ordered = sorted(range(len(scores)), key=lambda i: (scores[i], i))
    current_pos = ordered.index(current_idx)
    step = 1 if move_higher else -1
    pos = current_pos + step
    while 0 <= pos < len(ordered):
        candidate_idx = ordered[pos]
        if candidate_idx not in visited:
            return candidate_idx
        pos += step
    return None


def _next_roofline_candidate(
    *,
    scores: list[float],
    visited: set[int],
    current_idx: int,
    move_higher: bool,
    is_valid: bool,
) -> tuple[int | None, bool]:
    """Find a valid fallback, then search higher scores without reversing again.

    The initial result chooses the direction. While descending, the first valid
    result or exhaustion of lower neighbours switches the direction to higher.
    Return the direction with the candidate so later invalid results cannot
    cause another reversal.
    """
    move_higher = move_higher or is_valid
    next_idx = _next_roofline_neighbor(
        scores=scores,
        visited=visited,
        current_idx=current_idx,
        move_higher=move_higher,
    )
    if next_idx is not None or move_higher:
        return next_idx, move_higher
    return _next_roofline_neighbor(
        scores=scores,
        visited=visited,
        current_idx=current_idx,
        move_higher=True,
    ), True


def _should_stop_search_early(
    *,
    early_stop: bool,
    is_valid: bool,
    current_idx: int,
    scores: list[float],
    visited: set[int],
    has_valid_config: bool,
) -> bool:
    """Return whether an evaluated config should terminate the search.

    An invalid config above an already-valid config closes the accuracy
    frontier and can stop immediately. If no valid config has been found yet,
    the search may stop only after exhausting lower roofline neighbours.
    """
    if not early_stop or is_valid:
        return False
    if has_valid_config:
        return True

    current_key = (scores[current_idx], current_idx)
    return not any(index not in visited and (score, index) < current_key for index, score in enumerate(scores))


def _compute_roofline_tps_by_batch(
    sorted_results: list[ConfigEvalResult],
    *,
    model_path: str | None,
    gpu_type: str,
    num_gpus: int,
    batch_sizes: tuple[int, ...],
    isl: int,
    osl: int,
    model: object | None = None,
    roofline_meta: ModelPerfMeta | None = None,
    exclude_patterns: list[str] | None = None,
    score_details: dict[tuple[int, int], Any] | None = None,
    prefill_scores: dict[int, Any] | None = None,
) -> dict[int, dict[int, float]]:
    """Score each evaluated config with the per-op decode roofline at
    every batch size.

    ``roofline_meta`` reuses prepared geometry while ``model`` supplies the
    original QConfig layer identities. Candidates use the standard QConfig
    builder and resolve once for all batches. A caller can instead supply
    ``model_path`` to create a structural model on meta.

    Returns a ``rank -> {batch -> tok/s}`` map; returns ``{}`` when the
    model meta can't be loaded (so the caller can degrade silently and
    omit the table rather than render bogus values).
    """
    if model is None and model_path:
        from quark.torch.utils.llm import preprocess_for_quantization

        model = load_transformers_model(model_path, device_map="meta", trust_remote_code=False)
        preprocess_for_quantization(model, reload=True)
    if model is None or getattr(model, "config", None) is None:
        logger.warning(
            "roofline: cannot load model meta (model=%s, path=%s); table omitted.",
            type(model).__name__ if model is not None else None,
            model_path,
        )
        return {}
    meta = roofline_meta or getattr(model, "roofline_meta", None)
    if meta is None and hasattr(model, "roofline_meta"):
        logger.warning("roofline: prepared geometry is unavailable; table omitted.")
        return {}
    if meta is None:
        labels = {
            name: partition
            for partition, names in categorize_layers(model, exclude_patterns=[]).items()
            for name in names
        }
        calculator = RooflineCalculator.from_model(model, layer_partitions=labels)
    else:
        calculator = RooflineCalculator(meta)
    meta = calculator.metadata
    logger.info(
        "Roofline backend: standard Quark QConfig; precision resolved by full layer name before operator aggregation."
    )
    logger.debug(
        "roofline meta (native GiB): self_attn=%.2f linear_attn=%.2f mlp_dense=%.2f "
        "moe_expert=%.2f shared_expert=%.2f other=%.2f",
        meta.self_attn_bytes_native / 2**30,
        meta.linear_attn_bytes_native / 2**30,
        meta.mlp_dense_bytes_native / 2**30,
        meta.moe_expert_bytes_native / 2**30,
        meta.shared_expert_bytes_native / 2**30,
        meta.other_bytes_native / 2**30,
    )
    out: dict[int, dict[int, float]] = {}
    for res in _with_original_model(sorted_results):
        qconfig = (
            None
            if res.rank == 0
            else create_qconfig_from_quant_config(
                model,
                res.config,
                exclude_patterns=exclude_patterns,
            )
        )
        resolved = calculator.resolve_config(qconfig)
        per_batch: dict[int, float] = {}
        for batch_index, batch in enumerate(batch_sizes):
            score = calculator.score(
                resolved,
                RooflineScenario(
                    gpu_type=gpu_type,
                    num_gpus=num_gpus,
                    batch_size=batch,
                    isl=isl,
                    osl=osl,
                    include_prefill=prefill_scores is not None and batch_index == 0,
                ),
            )
            per_batch[batch] = score.peak_tok_per_sec
            if score_details is not None:
                score_details[(res.rank, batch)] = score
            if prefill_scores is not None and batch_index == 0:
                prefill_scores[res.rank] = score
        out[res.rank] = per_batch
    return out


def _render_prefill_roofline_table_lines(
    sorted_results: list[ConfigEvalResult],
    prefill_scores: dict[int, Any],
) -> list[str]:
    """Render per-config prefill op/memory/aggregate-compute projections."""
    if not sorted_results or not prefill_scores:
        return []
    rows: list[list[str]] = []
    baseline_tps = getattr(prefill_scores.get(0), "prefill_tok_per_sec", None)
    results = _with_original_model(sorted_results) if 0 in prefill_scores else sorted_results
    for res in results:
        score = prefill_scores.get(res.rank)
        speedup = theoretical_speedup(getattr(score, "prefill_tok_per_sec", None), baseline_tps)
        rows.append(
            [
                str(res.rank),
                f"{score.prefill_tok_per_sec:.1f}" if score is not None and score.prefill_tok_per_sec > 0 else "—",
                (
                    f"{score.prefill_mem_tok_per_sec:.1f}"
                    if score is not None and score.prefill_mem_tok_per_sec > 0
                    else "—"
                ),
                (
                    f"{score.prefill_compute_tok_per_sec:.1f}"
                    if score is not None and score.prefill_compute_tok_per_sec > 0
                    else "—"
                ),
                str(score.prefill_bound_kind) if score is not None else "unknown",
                f"{speedup:.3f}x" if speedup is not None else "—",
            ]
        )
    return _render_simple_table(
        ["Rank", "Op tok/s", "Memory-only tok/s", "Aggregate compute tok/s", "Bound", "Theo speedup"],
        rows,
    )


def _render_op_roofline_lines(ops: tuple[Any, ...], *, limit: int = 20) -> list[str]:
    """Render the highest-time decode operators from an op roofline result."""
    if not ops:
        return []
    rows = [
        [
            str(op.name),
            str(op.op_type),
            str(op.partition),
            str(op.mode),
            f"{op.weight_bpe:g}/{op.input_bpe:g}/{op.input_compute_bpe:g}/{op.output_bpe:g}",
            f"{op.weight_dtype}/{op.input_dtype}/{op.output_dtype}",
            f"{op.flops / 1e9:.2f}",
            f"{op.bytes_moved / 2**30:.3f}",
            f"{op.ai:.2f}",
            str(op.bound),
            f"{op.pct_time * 100:.2f}",
        ]
        for op in sorted(ops, key=lambda item: item.time_s, reverse=True)[:limit]
    ]
    return _render_simple_table(
        [
            "Op",
            "Type",
            "Partition",
            "Mode",
            "W/Aread/Acompute/O BPE",
            "W/Acompute/O dtype",
            "GFLOPs",
            "GiB",
            "FLOP/B",
            "Bound",
            "Time%",
        ],
        rows,
    )


def _render_roofline_table_lines(
    sorted_results: list[ConfigEvalResult],
    roofline_tps: dict[int, dict[int, float]],
    batch_sizes: tuple[int, ...],
) -> list[str]:
    """Render the per-op roofline tok/s table (one config per row, by
    rank), with one column per batch size."""
    if not sorted_results or not roofline_tps:
        return []

    rows: list[list[str]] = []
    results = _with_original_model(sorted_results) if 0 in roofline_tps else sorted_results
    for res in results:
        per_batch = roofline_tps.get(res.rank, {})
        cells = [str(res.rank)]
        for batch in batch_sizes:
            tps = per_batch.get(batch)
            speedup = theoretical_speedup(tps, roofline_tps.get(0, {}).get(batch))
            cell = f"{tps:.1f}" if isinstance(tps, int | float) and tps > 0 else "—"
            if speedup is not None:
                cell += f" ({speedup:.3f}x)"
            cells.append(cell)
        rows.append(cells)

    headers = ["Rank", *[f"bs={b}" for b in batch_sizes]]
    widths = [max(len(h), max((len(r[i]) for r in rows), default=0)) + 2 for i, h in enumerate(headers)]

    def fmt_row(cells: list[str]) -> str:
        return "".join(c.ljust(w) for c, w in zip(cells, widths, strict=True))

    sep = "-" * sum(widths)
    return [sep, fmt_row(headers), sep, *[fmt_row(r) for r in rows], sep]


def display_results(
    result: SearchResult,
    metric_name: str,
    *,
    model_path: str | None = None,
    gpu_type: str | None = None,
    num_gpus: int = 1,
    batch_sizes: tuple[int, ...] = ROOFLINE_BATCH_SIZES,
    isl: int = ROOFLINE_ISL,
    osl: int = ROOFLINE_OSL,
    score_batch: int = ROOFLINE_SCORE_BATCH,
    model: object | None = None,
    exclude_patterns: list[str] | None = None,
) -> None:
    """Log search results: accuracy table, roofline table, and a dot plot.

    When ``gpu_type`` is provided, a separate per-op roofline tok/s table
    is logged after the accuracy table. It is sorted by rank (same order as
    the accuracy table) with one column per batch size.

    Pass ``model`` (the loaded meta model) plus ``exclude_patterns`` for exact
    operator geometry. ``model_path`` is retained for diagnostics only.
    """
    baseline_metric = result.baseline_metrics.get(metric_name, "N/A")
    logger.info(f"Original model {metric_name}: {_format_metric(baseline_metric)}")
    if result.roofline_context.get("method") == "profile_roofline":
        # Recomputing analytical scores here would overwrite the search evidence.
        rows = _with_original_model(
            result.all_results, metrics=result.baseline_metrics, roofline=result.baseline_roofline
        )
        logger.info("Profile-guided decode predictions; profile=%s", result.roofline_context.get("profile_path"))
        for row in rows:
            metrics = row.roofline
            logger.info(
                "Rank %d: accuracy=%s, valid=%s, predicted_speedup=%s, decode_tok/s=%s",
                row.rank,
                row.metrics,
                row.is_valid,
                metrics.predicted_speedup if metrics else None,
                metrics.decode_tok_per_sec if metrics else None,
            )
        return
    if result.all_results:
        sorted_results = sorted(result.all_results, key=lambda r: r.rank)
        display_rows = _with_original_model(
            sorted_results, metrics=result.baseline_metrics, roofline=result.baseline_roofline
        )
        roofline_tps: dict[int, dict[int, float]] = {}
        prefill_scores: dict[int, Any] = {}
        if gpu_type and (model is not None or model_path):
            roofline_tps = _compute_roofline_tps_by_batch(
                display_rows,
                model_path=model_path,
                gpu_type=gpu_type,
                num_gpus=num_gpus,
                batch_sizes=tuple(sorted(set(batch_sizes) | {score_batch})),
                isl=isl,
                osl=osl,
                model=model,
                exclude_patterns=exclude_patterns,
                prefill_scores=prefill_scores,
            )
            metrics_by_rank = _attach_roofline_metrics(
                display_rows, roofline_tps, prefill_scores, score_batch=score_batch
            )
            result.baseline_roofline = metrics_by_rank.get(0)
            result.roofline_context = {
                "gpu_type": gpu_type,
                "num_gpus": num_gpus,
                "score_batch": score_batch,
                "isl": isl,
                "osl": osl,
            }
        logger.info("Rank 0 is the original model (reference only; excluded from candidate ranking).")
        if result.roofline_context:
            logger.info(
                "Theoretical speedup = decode candidate tok/s / original tok/s; "
                "gpu=%s x %s, batch=%s, isl=%s, osl=%s. This is a roofline projection.",
                result.roofline_context.get("gpu_type"),
                result.roofline_context.get("num_gpus"),
                result.roofline_context.get("score_batch"),
                result.roofline_context.get("isl"),
                result.roofline_context.get("osl"),
            )
        partitions = _get_result_partitions(sorted_results[0].config)
        for line in _render_results_table_lines(
            display_rows,
            metric_name,
            result.best_config,
            partitions,
            score_batch=score_batch,
        ):
            logger.info(line)

        if roofline_tps:
            roofline_lines = _render_roofline_table_lines(
                display_rows,
                roofline_tps,
                batch_sizes,
            )
            if roofline_lines:
                logger.info("")
                logger.info(
                    f"Per-op decode roofline tok/s (aggregate-memory fallback; "
                    f"gpu={gpu_type} x {num_gpus}, isl={isl}, osl={osl})"
                )
                for line in roofline_lines:
                    logger.info(line)
            prefill_lines = _render_prefill_roofline_table_lines(display_rows, prefill_scores)
            if prefill_lines:
                logger.info("")
                logger.info(
                    f"Prefill roofline tok/s (batch=1; gpu={gpu_type} x {num_gpus}, "
                    f"isl={isl}, osl={osl}; not used for ranking)"
                )
                for line in prefill_lines:
                    logger.info(line)

        logger.info("")
        for line in _render_metric_dot_plot(sorted_results, baseline_metric, metric_name, result.best_config):
            logger.info(line)
