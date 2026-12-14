#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Compatibility adapter for legacy module-mode roofline callers.

New code should use :mod:`quark.experimental.torch.roofline`, whose inputs are
a model path, standard Quark QConfig/JSON and an explicit RooflineScenario.
The operator math and model extraction live in that shared package.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

from quark.experimental.torch.roofline.estimator import (
    PerfScore,
    RooflineCalculator,
    RooflineScenario,
    theoretical_speedup,
)
from quark.experimental.torch.roofline.hardware import (
    HW_ACHIEVABLE_TFLOPS,
    HW_HBM_BW_GBPS,
    _compute_tag_for_activation,
    _resolve_achievable_tflops,
)
from quark.experimental.torch.roofline.model import (
    ExpertProjectionMeta,
    LinearOpMeta,
    ModelPerfMeta,
    MoeOpMeta,
    _is_shared_expert,
    _kv_geometry_from_config,
    _linear_runtime_weight_storage,
    _resolve_native_dtype_bytes,
    _routed_expert_scope,
    _unwrap_text_config,
    load_model_metadata,
)
from quark.experimental.torch.roofline.operators import (
    OpBreakdown,
    OpDtypeInfo,
    OpRooflineResult,
    _fused_moe_bytes,
    _fused_moe_flops,
    _gemm_bytes,
    _gemm_flops,
    _linear_attention_bytes,
    _linear_attention_flops,
    _sdpa_bytes,
    _sdpa_flops,
)
from quark.experimental.torch.roofline.quant_config import first_tensor_config as _first_tensor_config
from quark.experimental.torch.roofline.quant_config import resolve_dtype_info
from quark.experimental.torch.roofline.quant_config import tensor_payload as _tensor_config_bpe
from quark.torch.quantization.config.config import QConfig, QLayerConfig

from .config import QuantConfig, get_layer_config, get_partition_mode, normalize_quant_mode

logger = logging.getLogger(__name__)

MODE_BYTES_PER_ELEM: dict[str, float] = {
    "native": 2.0,  # bf16
    "fp8": 1.0,
    "ptpc_fp8": 1.0,  # per-tensor-per-channel fp8 -> still 1 byte / elem
    "mxfp6_e2m3": 0.75,  # 6-bit mantissa+exp; ignore block-scale overhead
    "mxfp4_fp8": 0.5,  # weights mxfp4, activations fp8 -> weight IO is mxfp4
    "mxfp4": 0.5,
}


def _resolve_op_dtype_info(
    mode: str,
    *,
    native_weight_bpe: float,
    native_activation_bpe: float,
) -> tuple[QLayerConfig | None, OpDtypeInfo]:
    layer = get_layer_config(normalize_quant_mode(mode) or "native")
    return layer, resolve_dtype_info(
        layer, native_weight_bpe=native_weight_bpe, native_activation_bpe=native_activation_bpe
    )


def _kv_cache_bpe(mode: str | None, native_bytes: float) -> float:
    """Resolve KV-cache payload width; the current search supports native/FP8."""
    return 1.0 if normalize_quant_mode(mode) == "fp8" else native_bytes


def _partition_mode(config: QuantConfig, partition: str) -> str:
    """Return the normalized quantization mode for an operator partition."""
    if partition not in {
        "linear_attn",
        "self_attn",
        "dense_mlp",
        "routed_moe",
        "kv_cache",
        "attention",
        "shared_expert",
    }:
        return "native"
    return get_partition_mode(config, partition)


def load_model_perf_meta_from_model(
    model: Any,
    *,
    exclude_patterns: list[str] | None = None,
    model_type: str | None = None,
) -> ModelPerfMeta | None:
    """Legacy partition view; standard-QConfig callers use load_model_metadata."""
    from .utils import _should_exclude, categorize_layers

    if getattr(model, "config", None) is None:
        return None
    categories = categorize_layers(model, model_type=model_type, exclude_patterns=exclude_patterns)
    labels = {name: "other" for name, _ in model.named_modules()}
    labels.update({name: part for part, names in categories.items() for name in names})
    try:
        meta = load_model_metadata(model, layer_partitions=labels)
    except ValueError as error:
        if "No supported Linear" in str(error):
            return None
        raise
    moe_ops = []
    fixed_numel = fixed_bytes = 0
    for op in meta.moe_ops:
        projections = []
        for projection in op.projections:
            excluded = _should_exclude(projection.config_name, exclude_patterns) or _should_exclude(
                projection.name, exclude_patterns
            )
            projections.append(replace(projection, quantizable=not excluded))
            if excluded:
                fixed_numel += projection.numel
                fixed_bytes += int(projection.numel * projection.native_weight_bpe)
        moe_ops.append(replace(op, projections=tuple(projections)))
    return replace(
        meta, moe_ops=tuple(moe_ops), moe_expert_fixed_numel=fixed_numel, moe_expert_fixed_bytes_native=fixed_bytes
    )


def _legacy_config(meta: ModelPerfMeta, config: QuantConfig) -> tuple[ModelPerfMeta, QConfig]:
    """Translate historical partition modes, including hand-built legacy metadata."""
    from .utils import _get_fp8_output_spec

    layers: dict[str, QLayerConfig] = {}
    linear_ops = []
    for index, op in enumerate(meta.linear_ops):
        names = op.module_names or (f"__legacy__.linear_{index}",) * op.repeat
        linear_ops.append(replace(op, module_names=names))
        layer = get_layer_config(_partition_mode(config, op.partition)) or QLayerConfig()
        layers.update(dict.fromkeys(names, layer))
    moe_ops = meta.moe_ops
    if not moe_ops and meta.moe_layers and meta.num_experts and meta.experts_per_tok:
        projections = []
        for label, numel, native_bytes, quantizable in (
            (
                "quantized",
                meta.moe_expert_numel - meta.moe_expert_fixed_numel,
                meta.moe_expert_bytes_native - meta.moe_expert_fixed_bytes_native,
                True,
            ),
            ("fixed", meta.moe_expert_fixed_numel, meta.moe_expert_fixed_bytes_native, False),
        ):
            if numel:
                name = "__legacy__.experts_" + label
                projections.append(
                    ExpertProjectionMeta(
                        name,
                        name,
                        numel // meta.moe_layers,
                        native_bytes / numel,
                        native_quant_mode=meta.moe_native_quant_mode,
                        quantizable=quantizable,
                    )
                )
        moe_ops = tuple(
            MoeOpMeta(
                f"__legacy__.moe_{index}",
                tuple(projections),
                meta.num_experts,
                meta.experts_per_tok,
                meta.hidden_size,
                meta.moe_intermediate_size,
            )
            for index in range(meta.moe_layers)
        )
    routed_layer = get_layer_config(_partition_mode(config, "routed_moe")) or QLayerConfig()
    for op in moe_ops:
        for projection in op.projections:
            layers[projection.config_name] = routed_layer if projection.quantizable else QLayerConfig()
    kv_names = (
        [(op.k_proj_name, op.v_proj_name) for op in meta.attention_ops]
        if meta.attention_ops
        else list(meta.attention_kv_names)
    )
    kv_names.extend(
        (f"__legacy__.attn_{index}.k_proj", f"__legacy__.attn_{index}.v_proj")
        for index in range(len(kv_names), meta.full_attn_layers)
    )
    # Named core metadata can have an unknown projection (e.g. expanded MLA).
    # Keep the legacy uniform KV-mode override for those synthetic sources.
    kv_names = [
        (k_name or f"__legacy__.attn_{index}.k_proj", v_name or f"__legacy__.attn_{index}.v_proj")
        for index, (k_name, v_name) in enumerate(kv_names)
    ]
    attention_ops = (
        tuple(
            replace(op, k_proj_name=k_name, v_proj_name=v_name)
            for op, (k_name, v_name) in zip(meta.attention_ops, kv_names, strict=True)
        )
        if meta.attention_ops
        else ()
    )
    if _partition_mode(config, "kv_cache") == "fp8":
        output = _get_fp8_output_spec()
        for pair in kv_names:
            for name in pair:
                if name:
                    layers[name] = replace(layers.get(name, QLayerConfig()), output_tensors=output)
    return replace(
        meta,
        linear_ops=tuple(linear_ops),
        moe_ops=moe_ops,
        attention_kv_names=tuple(kv_names),
        attention_ops=attention_ops,
    ), QConfig(global_quant_config=QLayerConfig(), layer_quant_config=layers)


def _partition_bytes(mode: str | None, numel: int, native_bytes: int) -> int:
    """Weight IO for a partition under ``mode``.

    ``native`` keeps the on-checkpoint byte budget (per-module dtype, which
    may already be fp8/fp16/fp32). A quant mode uses
    ``numel * MODE_BYTES_PER_ELEM[mode]`` but is capped at ``native_bytes``
    via ``min`` — quantizing never makes a weight larger than it already is.
    """
    if normalize_quant_mode(mode) == "native" or numel <= 0:
        return native_bytes
    quant_elem = MODE_BYTES_PER_ELEM.get(normalize_quant_mode(mode))
    if quant_elem is None:
        return native_bytes
    return min(int(numel * quant_elem), native_bytes)


def compute_effective_weight_bytes(
    meta: ModelPerfMeta,
    config: QuantConfig,
    *,
    batch: int = 1,
) -> tuple[int, dict[str, int]]:
    """Per-decode-step weight IO under ``config``.

    Returns ``(effective_bytes, breakdown)`` where ``breakdown`` shows
    the bytes contributed by each partition. MoE expert union uses
    Hyperloom's uniform-routing coupon expectation:

        activated_fraction = 1 - (1 - experts_per_tok / num_experts) ** batch
    """
    self_attn_mode = config.get("self_attn_mode", "native")
    linear_attn_mode = config.get("linear_attn_mode", "native")
    dense_mlp_mode = get_partition_mode(config, "dense_mlp")
    routed_moe_mode = get_partition_mode(config, "routed_moe")
    shared_expert_mode = config.get("shared_expert_mode", "native")
    # ``kv_cache_mode`` / ``attention_mode`` don't change weight bytes
    # — kv_cache shows up in the KV term, attention is activation-only.

    self_attn_b = _partition_bytes(self_attn_mode, meta.self_attn_numel, meta.self_attn_bytes_native)
    linear_attn_b = _partition_bytes(linear_attn_mode, meta.linear_attn_numel, meta.linear_attn_bytes_native)
    mlp_dense_b = _partition_bytes(dense_mlp_mode, meta.mlp_dense_numel, meta.mlp_dense_bytes_native)
    shared_expert_b = _partition_bytes(shared_expert_mode, meta.shared_expert_numel, meta.shared_expert_bytes_native)

    # Routed experts: only ``activated_fraction`` of the pool gets read
    # per decode step at this batch.
    if meta.num_experts > 0 and meta.experts_per_tok > 0 and meta.moe_expert_bytes_native > 0:
        activated = 1.0 - (1.0 - meta.experts_per_tok / meta.num_experts) ** max(batch, 1)
        fixed_numel = min(meta.moe_expert_fixed_numel, meta.moe_expert_numel)
        fixed_bytes = min(meta.moe_expert_fixed_bytes_native, meta.moe_expert_bytes_native)
        quant_numel = meta.moe_expert_numel - fixed_numel
        quant_native_bytes = meta.moe_expert_bytes_native - fixed_bytes
        moe_full = fixed_bytes + _partition_bytes(routed_moe_mode, quant_numel, quant_native_bytes)
        moe_b = int(moe_full * activated)
    else:
        moe_b = 0

    # "Other" (embeddings/router/norms/vision) is always-active, native.
    other_b = meta.other_bytes_native

    effective = self_attn_b + linear_attn_b + mlp_dense_b + moe_b + shared_expert_b + other_b
    return effective, {
        "self_attn": self_attn_b,
        "linear_attn": linear_attn_b,
        "mlp_dense": mlp_dense_b,
        "moe_expert": moe_b,
        "shared_expert": shared_expert_b,
        "other": other_b,
    }


def compute_kv_bytes_per_token(
    meta: ModelPerfMeta,
    kv_cache_mode: str | None,
) -> int:
    """KV cache bytes per generated token across full_attn layers."""
    bytes_per_elem = _kv_cache_bpe(kv_cache_mode, meta.native_dtype_bytes)
    if meta.attention_ops:
        return int(sum(op.cache_bytes_per_token(bytes_per_elem, bytes_per_elem) for op in meta.attention_ops))
    return int(
        meta.full_attn_layers
        * meta.num_kv_heads
        * ((meta.qk_head_dim or meta.head_dim) + (meta.v_head_dim or meta.head_dim))
        * bytes_per_elem
    )


def _legacy_op_modes(ops: tuple[OpBreakdown, ...], config: QuantConfig) -> tuple[OpBreakdown, ...]:
    """Keep historical mode labels without quantizing native attention/BMMs."""
    rows = []
    for op in ops:
        mode = _partition_mode(config, op.partition)
        if op.op_type in {"sdpa", "linear_attention", "mla_decode", "mla_bmm", "mla_cache_write"}:
            mode = "native"
        elif mode == "native" and op.weight_dtype == "fp8_e4m3":
            mode = "fp8"
        rows.append(replace(op, mode=mode))
    return tuple(rows)


def compute_op_roofline(
    meta: ModelPerfMeta,
    config: QuantConfig,
    *,
    gpu_type: str,
    num_gpus: int = 1,
    batch: int = 1,
    isl: int = 8192,
    osl: int = 1024,
    include_prefill: bool = False,
) -> OpRooflineResult | None:
    if gpu_type.lower().strip() not in HW_HBM_BW_GBPS:
        return None
    if not (meta.linear_ops or meta.moe_layers or meta.full_attn_layers or meta.linear_attn_layers):
        return None
    metadata, qconfig = _legacy_config(meta, config)
    score = RooflineCalculator(metadata).score(
        qconfig,
        RooflineScenario(
            gpu_type, max(num_gpus, 1), max(batch, 1), max(isl, 1), max(osl, 1), include_prefill=include_prefill
        ),
    )

    return OpRooflineResult(
        score.peak_tok_per_sec,
        score.mem_tok_per_sec,
        score.compute_tok_per_sec,
        _legacy_op_modes(score.ops, config),
        score.bound_kind,
        score.prefill_tok_per_sec,
        score.prefill_mem_tok_per_sec,
        score.prefill_compute_tok_per_sec,
        score.prefill_bound_kind,
        _legacy_op_modes(score.prefill_ops, config),
    )


def compute_perf_score(
    meta: ModelPerfMeta,
    config: QuantConfig,
    *,
    gpu_type: str,
    num_gpus: int = 1,
    batch: int = 1,
    isl: int = 8192,
    osl: int = 1024,
    include_prefill: bool = False,
) -> PerfScore:
    """Decode tok/sec ceiling for a single mix-precision config.

    Loaded-model metadata produces both the aggregate memory diagnostic and
    the bottom-up operator ceiling. A valid operator result is the ranking
    value; metadata without ``linear_ops`` retains the aggregate Hyperloom
    memory-side fallback:

        bytes_per_token = effective_weight / batch + kv_bytes * kv_seq_len
        peak_tok_per_sec = (HBM_BW * num_gpus) / bytes_per_token
    """
    bw_gbps = HW_HBM_BW_GBPS.get((gpu_type or "").strip().lower(), 0.0)
    if bw_gbps <= 0:
        return PerfScore(config, 0.0, 0, 0, {})
    if any(op.kv_lora_rank for op in meta.attention_ops):
        # MLA needs the shared runtime weight layout and replicated cache for
        # both the operator estimate and the aggregate diagnostic. Invalid
        # MLA/TP metadata must not silently fall back to expanded attention.
        metadata, qconfig = _legacy_config(meta, config)
        score = RooflineCalculator(metadata).score(
            qconfig,
            RooflineScenario(
                gpu_type, max(num_gpus, 1), max(batch, 1), max(isl, 1), max(osl, 1), include_prefill=include_prefill
            ),
        )
        return replace(
            score,
            config=config,
            ops=_legacy_op_modes(score.ops, config),
            prefill_ops=_legacy_op_modes(score.prefill_ops, config),
        )
    bw_total = bw_gbps * 1e9 * max(num_gpus, 1)

    eff_weight, breakdown = compute_effective_weight_bytes(meta, config, batch=batch)
    kv_bytes = compute_kv_bytes_per_token(meta, config.get("kv_cache_mode"))
    kv_seq_len = max(int(isl) + int(osl) // 2, 1)
    bytes_per_token = eff_weight / max(batch, 1) + kv_bytes * kv_seq_len
    aggregate_memory_tps = bw_total / bytes_per_token if bytes_per_token > 0 else 0.0

    try:
        op_roofline = compute_op_roofline(
            meta,
            config,
            gpu_type=gpu_type,
            num_gpus=num_gpus,
            batch=batch,
            isl=isl,
            osl=osl,
            include_prefill=include_prefill,
        )
    except Exception as exc:  # noqa: BLE001 - aggregate memory is the supported fallback
        logger.warning("Per-op roofline failed; falling back to aggregate memory: %s", exc)
        op_roofline = None
    if op_roofline is not None:
        op_tps = op_roofline.decode_tok_per_s
        return PerfScore(
            config=config,
            peak_tok_per_sec=op_tps,
            effective_weight_bytes=eff_weight,
            kv_bytes_per_token=kv_bytes,
            breakdown=breakdown,
            aggregate_memory_tok_per_sec=aggregate_memory_tps,
            op_roofline_tok_per_sec=op_tps,
            mem_tok_per_sec=op_roofline.decode_mem_tok_per_s,
            compute_tok_per_sec=op_roofline.decode_cmp_tok_per_s,
            bound_kind=op_roofline.bound_kind,
            selected_source="op_roofline",
            ops=op_roofline.ops,
            uses_op_model=True,
            prefill_tok_per_sec=op_roofline.prefill_tok_per_s,
            prefill_mem_tok_per_sec=op_roofline.prefill_mem_tok_per_s,
            prefill_compute_tok_per_sec=op_roofline.prefill_cmp_tok_per_s,
            prefill_bound_kind=op_roofline.prefill_bound_kind,
            prefill_ops=op_roofline.prefill_ops,
        )

    if bytes_per_token <= 0:
        return PerfScore(config, 0.0, eff_weight, kv_bytes, breakdown)
    return PerfScore(
        config=config,
        peak_tok_per_sec=aggregate_memory_tps,
        effective_weight_bytes=eff_weight,
        kv_bytes_per_token=kv_bytes,
        breakdown=breakdown,
        aggregate_memory_tok_per_sec=aggregate_memory_tps,
        mem_tok_per_sec=aggregate_memory_tps,
        bound_kind="memory",
        selected_source="aggregate_memory",
    )


def rank_configs_by_perf(
    meta: ModelPerfMeta,
    configs: list[QuantConfig],
    *,
    gpu_type: str,
    num_gpus: int = 1,
    batch: int = 1,
    isl: int = 8192,
    osl: int = 1024,
) -> list[PerfScore]:
    """Score and sort configs from fastest to slowest (descending tok/s)."""
    scored = [
        compute_perf_score(
            meta,
            c,
            gpu_type=gpu_type,
            num_gpus=num_gpus,
            batch=batch,
            isl=isl,
            osl=osl,
        )
        for c in configs
    ]
    scored.sort(key=lambda s: s.peak_tok_per_sec, reverse=True)
    return scored


def format_perf_rank_table(
    scored: list[PerfScore],
    *,
    limit: int = 50,
    partitions: list[str] | None = None,
    baseline: PerfScore | None = None,
) -> str:
    """Render a perf rank table, with the original model at rank 0 when supplied.

    ``baseline`` must use the same GPU, TP, batch, ISL and OSL as ``scored``.
    Without a baseline, speedup is unavailable rather than relative to the
    fastest candidate.
    """
    if not scored:
        return "(no configs to display)"
    if partitions is None:
        # Auto-detect partitions present in the first config.
        partition_order = [
            "linear_attn",
            "self_attn",
            "dense_mlp",
            "routed_moe",
            "shared_expert",
            "kv_cache",
            "attention",
        ]
        partitions = [p for p in partition_order if f"{p}_mode" in scored[0].config]

    headers = [
        "Rank",
        "Tok/s",
        "Theo speedup",
        "AggMem",
        "Op",
        "OpMem",
        "OpCmp",
        "Selected",
        "Weight(GiB)",
        "KV/tok(B)",
        *partitions,
    ]
    rows: list[list[str]] = []
    ranked = list(enumerate(scored[:limit], 1))
    if baseline is not None:
        ranked.insert(0, (0, baseline))
    baseline_tps = baseline.peak_tok_per_sec if baseline is not None else None
    for rank, s in ranked:
        modes = [normalize_quant_mode(str(s.config.get(f"{p}_mode", "native"))) for p in partitions]
        speedup = theoretical_speedup(s.peak_tok_per_sec, baseline_tps)
        rows.append(
            [
                str(rank),
                f"{s.peak_tok_per_sec:.1f}",
                f"{speedup:.3f}x" if speedup is not None else "—",
                f"{s.aggregate_memory_tok_per_sec:.1f}" if s.aggregate_memory_tok_per_sec > 0 else "—",
                f"{s.op_roofline_tok_per_sec:.1f}" if s.op_roofline_tok_per_sec > 0 else "—",
                f"{s.mem_tok_per_sec:.1f}" if s.mem_tok_per_sec > 0 else "—",
                f"{s.compute_tok_per_sec:.1f}" if s.compute_tok_per_sec > 0 else "—",
                s.selected_source,
                f"{s.effective_weight_bytes / 2**30:.2f}",
                f"{s.kv_bytes_per_token:>5d}",
                *modes,
            ]
        )
    widths = [max(len(h), max((len(r[i]) for r in rows), default=0)) + 2 for i, h in enumerate(headers)]

    def fmt_row(cells: list[str]) -> str:
        return "".join(c.ljust(w) for c, w in zip(cells, widths, strict=True))

    sep = "-" * sum(widths)
    lines = [sep, fmt_row(headers), sep, *[fmt_row(r) for r in rows], sep]
    if len(scored) > limit:
        lines.append(f"... ({len(scored) - limit} more)")
    return "\n".join(lines)


__all__ = [
    "_compute_tag_for_activation",
    "_resolve_achievable_tflops",
    "_is_shared_expert",
    "_kv_geometry_from_config",
    "_linear_runtime_weight_storage",
    "_resolve_native_dtype_bytes",
    "_routed_expert_scope",
    "_unwrap_text_config",
    "_fused_moe_bytes",
    "_fused_moe_flops",
    "_gemm_bytes",
    "_gemm_flops",
    "_linear_attention_bytes",
    "_linear_attention_flops",
    "_sdpa_bytes",
    "_sdpa_flops",
    "_first_tensor_config",
    "_tensor_config_bpe",
    "HW_ACHIEVABLE_TFLOPS",
    "MODE_BYTES_PER_ELEM",
    "LinearOpMeta",
    "ModelPerfMeta",
    "OpBreakdown",
    "OpDtypeInfo",
    "OpRooflineResult",
    "PerfScore",
    "load_model_perf_meta_from_model",
    "compute_effective_weight_bytes",
    "compute_kv_bytes_per_token",
    "compute_op_roofline",
    "compute_perf_score",
    "rank_configs_by_perf",
    "format_perf_rank_table",
    "theoretical_speedup",
]
