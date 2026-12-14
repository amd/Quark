#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Reusable standard-QConfig roofline estimator for a specified benchmark scenario."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any

from quark.torch.quantization.model_transformation import _assert_no_fused_expert_subtarget

from .hardware import HW_ACHIEVABLE_TFLOPS, HW_HBM_BW_GBPS, _resolve_achievable_tflops
from .model import AttentionOpMeta, LinearOpMeta, ModelPerfMeta, MoeOpMeta, load_model_metadata, load_model_skeleton
from .operators import (
    OpBreakdown,
    OpDtypeInfo,
    _gemm_bytes,
    _gemm_flops,
    _linear_attention_bytes,
    _linear_attention_flops,
    _mla_decode_bytes,
    _mla_decode_flops,
    _sdpa_bytes,
    _sdpa_flops,
)
from .quant_config import (
    LayerConfigResolver,
    QuantConfigInput,
    dtype_mode,
    effective_layer_config,
    first_tensor_config,
    load_quant_config,
    resolve_dtype_info,
    tensor_payload,
)


@dataclass(frozen=True)
class PerfScore:
    """Ceilings and diagnostics for one resolved configuration.

    ``kv_bytes_per_token`` is logical cache storage before TP replication.
    ``effective_weight_bytes`` is the decode runtime group-wide weight traffic;
    it includes explicit MLA replication and native absorbed BMM weights.
    """

    config: dict[str, Any]
    peak_tok_per_sec: float
    effective_weight_bytes: int
    kv_bytes_per_token: int
    breakdown: dict[str, int]
    aggregate_memory_tok_per_sec: float = 0.0
    op_roofline_tok_per_sec: float = 0.0
    mem_tok_per_sec: float = 0.0
    compute_tok_per_sec: float = 0.0
    bound_kind: str = "unknown"
    selected_source: str = "unknown"
    ops: tuple[OpBreakdown, ...] = ()
    uses_op_model: bool = False
    prefill_tok_per_sec: float = 0.0
    prefill_mem_tok_per_sec: float = 0.0
    prefill_compute_tok_per_sec: float = 0.0
    prefill_bound_kind: str = "unknown"
    prefill_ops: tuple[OpBreakdown, ...] = ()


def theoretical_speedup(tok_per_sec: float | None, baseline_tok_per_sec: float | None) -> float | None:
    """Return a throughput ratio only when both ceilings are finite and positive.

    :param tok_per_sec: Candidate throughput for the same workload as the baseline.
    :param baseline_tok_per_sec: Original-model throughput, not the fastest candidate.
    :return: Candidate / original throughput, or ``None`` when unavailable.
    """
    if tok_per_sec is None or baseline_tok_per_sec is None:
        return None
    if any(not math.isfinite(value) or value <= 0 for value in (tok_per_sec, baseline_tok_per_sec)):
        return None
    return tok_per_sec / baseline_tok_per_sec


@dataclass(frozen=True)
class RooflineScenario:
    """Benchmark workload shared by original and quantized model estimates.

    :param gpu_type: Hardware profile (mi300x, mi325x or mi355x).
    :param num_gpus: TP size. DeepSeek MLA uses explicit replicated/sharded
        placement; other operators retain ideal scaling. Communication is omitted.
    :param batch_size: Number of simultaneous sequences during decode.
    :param isl: Input sequence length.
    :param osl: Output sequence length; decode uses average KV length isl + osl//2.
    :param prefill_batch_size: Prefill batch, independent of decode batch.
    :param include_prefill: Include the prefill ceiling and breakdown.
    :param kv_cache_dtype: Optional runtime cache override: "auto" uses the
        model activation dtype, "fp8" uses one byte. None follows QConfig.
        This changes cache storage without quantizing projection outputs.
    """

    gpu_type: str = "mi355x"
    num_gpus: int = 1
    batch_size: int = 128
    isl: int = 8192
    osl: int = 1024
    prefill_batch_size: int = 1
    include_prefill: bool = True
    kv_cache_dtype: str | None = None

    def __post_init__(self) -> None:
        gpu = self.gpu_type.lower().strip()
        gpu = {"mi300": "mi300x", "mi325": "mi325x", "mi355": "mi355x"}.get(gpu, gpu)
        if gpu not in HW_HBM_BW_GBPS or gpu not in HW_ACHIEVABLE_TFLOPS:
            raise ValueError(f"Unsupported roofline hardware profile {self.gpu_type!r}.")
        object.__setattr__(self, "gpu_type", gpu)
        if self.kv_cache_dtype not in (None, "auto", "fp8"):
            raise ValueError(f"Unsupported roofline runtime KV cache dtype {self.kv_cache_dtype!r}.")
        for field in ("num_gpus", "batch_size", "isl", "osl", "prefill_batch_size"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"Roofline {field} must be a positive integer; got {value!r}.")


@dataclass(frozen=True)
class ResolvedLinear:
    op: LinearOpMeta
    dtype: OpDtypeInfo


@dataclass(frozen=True)
class ResolvedMoe:
    op: MoeOpMeta
    # Each member may use a different weight/activation specification.
    projections: tuple[tuple[int, OpDtypeInfo], ...]


@dataclass(frozen=True)
class ResolvedModelConfig:
    """Prepared per-layer precision assignment, reusable across benchmark batches."""

    config: dict[str, Any]
    linear_ops: tuple[ResolvedLinear, ...]
    moe_ops: tuple[ResolvedMoe, ...]
    kv_payloads: tuple[tuple[float, float], ...]
    attention_ops: tuple[AttentionOpMeta, ...] = ()
    mla_fused_a: tuple[str, ...] = ()


@dataclass(frozen=True)
class RooflineResult:
    """Original and quantized ceilings for one identical benchmark scenario."""

    scenario: RooflineScenario
    baseline: PerfScore
    quantized: PerfScore
    theoretical_speedup: float | None
    prefill_theoretical_speedup: float | None

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable results, including operator details."""
        return asdict(self)


def _resolve_config(meta: ModelPerfMeta, quant_config: QuantConfigInput) -> ResolvedModelConfig:
    config = load_quant_config(quant_config)
    resolver = LayerConfigResolver(config)
    source_resolver = (
        LayerConfigResolver(load_quant_config(meta.source_quant_config), exported=True)
        if meta.source_quant_config is not None
        else None
    )
    activation_bpe = max(meta.native_dtype_bytes, 2.0)
    linear_ops = []
    layer_configs = {}
    for op in meta.linear_ops:
        groups: dict[OpDtypeInfo, list[str]] = {}
        # Exact names survive geometry grouping; resolve before combining time.
        names = op.module_names or (op.name,) * op.repeat
        for name in names:
            source_layer = (
                source_resolver.resolve(name, op.module_type_names)
                if source_resolver is not None and op.native_quant_mode == "quark"
                else None
            )
            layer_config = effective_layer_config(resolver.resolve(name, op.module_type_names), source_layer)
            layer_configs[name] = layer_config
            dtype = resolve_dtype_info(
                layer_config,
                native_weight_bpe=op.native_weight_bpe,
                native_activation_bpe=activation_bpe,
                native_quant_mode=op.native_quant_mode,
            )
            groups.setdefault(dtype, []).append(name)
        for dtype, members in groups.items():
            linear_ops.append(ResolvedLinear(replace(op, repeat=len(members), module_names=tuple(members)), dtype))
    moe_ops = []
    checked_containers: set[str] = set()
    for op in meta.moe_ops:
        projections = []
        for projection in op.projections:
            if projection.packed and projection.config_name not in checked_containers:
                _assert_no_fused_expert_subtarget(
                    config.layer_quant_config, projection.config_name, "layer_quant_config"
                )
                _assert_no_fused_expert_subtarget(config.exclude, projection.config_name, "exclude")
                checked_containers.add(projection.config_name)
            source_layer = (
                source_resolver.resolve(projection.config_name, projection.module_type_names)
                if source_resolver is not None and projection.native_quant_mode == "quark"
                else None
            )
            layer = effective_layer_config(
                resolver.resolve(projection.config_name, projection.module_type_names), source_layer
            )
            dtype = resolve_dtype_info(
                layer,
                native_weight_bpe=projection.native_weight_bpe,
                native_activation_bpe=activation_bpe,
                native_quant_mode=projection.native_quant_mode,
            )
            projections.append((projection.numel, dtype))
        moe_ops.append(ResolvedMoe(op, tuple(projections)))
    attention_ops = meta.attention_ops
    if not attention_ops:
        # Hand-built legacy metadata has one shared geometry. Do not truncate
        # an ambiguous list containing other attention types into full layers.
        if len(meta.attention_kv_names) > meta.full_attn_layers:
            raise ValueError("KV projection names must correspond only to the modeled full-attention layers.")
        kv_names = meta.attention_kv_names + (("", ""),) * (meta.full_attn_layers - len(meta.attention_kv_names))
        attention_ops = tuple(
            AttentionOpMeta(
                f"full_attention.{index}",
                index,
                meta.num_attention_heads,
                meta.num_kv_heads,
                meta.qk_head_dim or meta.head_dim,
                meta.v_head_dim or meta.head_dim,
                k_name,
                v_name,
            )
            for index, (k_name, v_name) in enumerate(kv_names)
        )

    def cache_payload(name: str) -> float:
        layer = layer_configs.get(name)
        if layer is None:
            return resolver.cache_payload(name, activation_bpe)
        return tensor_payload(first_tensor_config(layer.output_tensors), activation_bpe)[0]

    kv_payloads = tuple((cache_payload(op.k_proj_name), cache_payload(op.v_proj_name)) for op in attention_ops)
    # Equal payload widths alone do not imply compatible fusion: compare the
    # complete resolved configs (including exclusions and output overrides).
    mla_fused_a = tuple(
        op.name
        for op in attention_ops
        if op.kv_lora_rank
        and op.q_lora_rank
        and f"{op.name}.q_a_proj" in layer_configs
        and layer_configs[f"{op.name}.q_a_proj"] == layer_configs.get(f"{op.name}.kv_a_proj_with_mqa")
    )
    return ResolvedModelConfig(
        config.to_dict(), tuple(linear_ops), tuple(moe_ops), kv_payloads, attention_ops, mla_fused_a
    )


@dataclass(frozen=True)
class _RuntimeLinear:
    item: ResolvedLinear
    op_type: str = "gemm"
    tp_layout: str = "ideal_sharded"

    def group_multiplier(self, num_gpus: int) -> int:
        # Existing linears describe group-wide work; explicit MLA shapes
        # describe one rank, including replicated operands.
        return 1 if self.tp_layout == "ideal_sharded" else num_gpus


def _runtime_linears(
    resolved: ResolvedModelConfig, num_gpus: int, native_bpe: float, *, prefill: bool
) -> tuple[_RuntimeLinear, ...]:
    """Replace only recognized MLA projections, after resolving exact names."""
    mla_ops = [op for op in resolved.attention_ops if op.kv_lora_rank]
    replaced_names = {name for op in mla_ops for name in op.mla_projection_names}
    sources = {}
    result = []
    for item in resolved.linear_ops:
        names = item.op.module_names or (item.op.name,) * item.op.repeat
        remaining = []
        for name in names:
            if name in replaced_names:
                sources[name] = item
            else:
                remaining.append(name)
        if remaining:
            result.append(
                _RuntimeLinear(replace(item, op=replace(item.op, module_names=tuple(remaining), repeat=len(remaining))))
            )
    native_dtype = resolve_dtype_info(None, native_weight_bpe=native_bpe, native_activation_bpe=native_bpe)
    for attention in mla_ops:
        if attention.num_attention_heads % num_gpus:
            raise ValueError(f"MLA query heads must be divisible by TP size {num_gpus}: {attention.name}.")
        missing = set(attention.mla_projection_names) - sources.keys()
        if missing:
            raise ValueError(f"Compressed MLA metadata is missing projection operators: {sorted(missing)}.")
        heads = attention.num_attention_heads // num_gpus

        def add(
            suffix: str,
            layout: str,
            *,
            in_features: int | None = None,
            out_features: int | None = None,
            name: str | None = None,
            dtype: OpDtypeInfo | None = None,
            repeat: int = 1,
            op_type: str = "gemm",
            prefix: str = attention.name,
        ) -> None:
            source = sources[f"{prefix}.{suffix}"]
            runtime_name = f"{prefix}.{name or suffix}"
            op = replace(
                source.op,
                name=runtime_name,
                module_names=(runtime_name,),
                in_features=in_features if in_features is not None else source.op.in_features,
                out_features=out_features if out_features is not None else source.op.out_features,
                repeat=repeat,
            )
            result.append(_RuntimeLinear(ResolvedLinear(op, dtype or source.dtype), op_type, layout))

        kv_a = sources[f"{attention.name}.kv_a_proj_with_mqa"]
        if attention.q_lora_rank:
            q_a = sources[f"{attention.name}.q_a_proj"]
            if (
                attention.name in resolved.mla_fused_a
                and q_a.dtype == kv_a.dtype
                and q_a.op.partition == kv_a.op.partition
            ):
                add(
                    "q_a_proj",
                    "replicated",
                    out_features=q_a.op.out_features + kv_a.op.out_features,
                    name="fused_qkv_a_proj",
                )
            else:
                add("q_a_proj", "replicated")
                add("kv_a_proj_with_mqa", "replicated")
            add("q_b_proj", "column_sharded", out_features=heads * attention.qk_head_dim)
        else:
            add("kv_a_proj_with_mqa", "replicated")
            add("q_proj", "column_sharded", out_features=heads * attention.qk_head_dim)
        if prefill:
            add("kv_b_proj", "column_sharded", out_features=heads * (attention.qk_nope_head_dim + attention.v_head_dim))
        else:
            # kv_b is dequantized for the native absorbed BMM fallback. Its
            # checkpoint QConfig must not implicitly select FP8/FP4 runtime BMMs.
            for name, k, n in (
                ("query_to_latent_bmm", attention.qk_nope_head_dim, attention.kv_lora_rank),
                ("latent_to_value_bmm", attention.kv_lora_rank, attention.v_head_dim),
            ):
                add(
                    "kv_b_proj",
                    "local_heads",
                    in_features=k,
                    out_features=n,
                    name=name,
                    dtype=native_dtype,
                    repeat=heads,
                    op_type="mla_bmm",
                )
        add("o_proj", "row_sharded", in_features=heads * attention.v_head_dim)
    return tuple(result)


def _weight_bytes(
    meta: ModelPerfMeta, resolved: ResolvedModelConfig, batch: int, num_gpus: int = 1
) -> tuple[int, dict[str, int]]:
    # Preserve the aggregate diagnostic, including non-operator native state.
    native_linear_other = sum(
        op.in_features * op.out_features * op.native_weight_bpe * op.repeat
        for op in meta.linear_ops
        if op.partition == "other"
    )
    breakdown: dict[str, float] = {"other": max(meta.other_bytes_native - native_linear_other, 0.0)}
    for runtime in _runtime_linears(resolved, num_gpus, max(meta.native_dtype_bytes, 2.0), prefill=False):
        item = runtime.item
        op = item.op
        key = {"dense_mlp": "mlp_dense", "routed_moe": "moe_expert"}.get(op.partition, op.partition)
        breakdown[key] = breakdown.get(key, 0.0) + (
            op.in_features * op.out_features * item.dtype.weight_bpe * op.repeat * runtime.group_multiplier(num_gpus)
        )
    for moe in resolved.moe_ops:
        moe_op = moe.op
        activated = 1.0 - (1.0 - moe_op.experts_per_tok / moe_op.num_experts) ** batch
        breakdown["moe_expert"] = breakdown.get("moe_expert", 0.0) + activated * sum(
            numel * dtype.weight_bpe for numel, dtype in moe.projections
        )
    result = {name: int(value) for name, value in breakdown.items()}
    return sum(result.values()), result


def _forward(
    meta: ModelPerfMeta,
    resolved: ResolvedModelConfig,
    scenario: RooflineScenario,
    batch: int,
    query_seq: int,
    kv_seq: int,
    *,
    prefill: bool = False,
) -> tuple[float, float, float, tuple[OpBreakdown, ...]]:
    tokens = batch * query_seq
    bandwidth = HW_HBM_BW_GBPS[scenario.gpu_type] * 1e9 * scenario.num_gpus
    native_bpe = max(meta.native_dtype_bytes, 2.0)
    rows: list[OpBreakdown] = []
    total_memory = total_compute = 0.0

    def compute_seconds(flops: float, dtype: OpDtypeInfo) -> float:
        # Weight-only quantization still executes at the activation precision.
        operand_bpe = max(dtype.weight_compute_bpe, dtype.input_compute_bpe)
        peak = _resolve_achievable_tflops(scenario.gpu_type, operand_bpe) * scenario.num_gpus
        return flops / (peak * 1e12)

    def record(
        name: str,
        op_type: str,
        partition: str,
        dtype: OpDtypeInfo,
        flops: float,
        traffic: float,
        *,
        repeat: int = 1,
        compute_time: float | None = None,
        mode: str | None = None,
        tp_layout: str = "ideal_sharded",
    ) -> None:
        nonlocal total_memory, total_compute
        memory = traffic / bandwidth
        compute = compute_seconds(flops, dtype) if compute_time is None else compute_time
        total_memory += memory * repeat
        total_compute += compute * repeat
        rows.append(
            OpBreakdown(
                name=name,
                op_type=op_type,
                partition=partition,
                mode=mode or dtype_mode(dtype),
                weight_bpe=dtype.weight_bpe,
                input_bpe=dtype.input_bpe,
                input_compute_bpe=dtype.input_compute_bpe,
                output_bpe=dtype.output_bpe,
                weight_dtype=dtype.weight_dtype,
                input_dtype=dtype.input_dtype,
                output_dtype=dtype.output_dtype,
                flops=flops * repeat,
                bytes_moved=traffic * repeat,
                ai=flops / traffic if traffic else 0.0,
                time_s=max(memory, compute) * repeat,
                bound="memory" if memory > compute else "compute",
                pct_time=0.0,
                tp_layout=tp_layout,
            )
        )

    for runtime in _runtime_linears(resolved, scenario.num_gpus, native_bpe, prefill=prefill):
        item = runtime.item
        op, dtype = item.op, item.dtype
        flops = _gemm_flops(tokens, op.out_features, op.in_features)
        traffic = _gemm_bytes(
            tokens, op.out_features, op.in_features, dtype.weight_bpe, dtype.input_bpe, dtype.output_bpe
        )
        multiplier = runtime.group_multiplier(scenario.num_gpus)
        record(
            op.name,
            runtime.op_type,
            op.partition,
            dtype,
            flops * multiplier,
            traffic * multiplier,
            repeat=op.repeat,
            tp_layout=runtime.tp_layout,
        )

    for moe in resolved.moe_ops:
        moe_op = moe.op
        activated = 1.0 - (1.0 - moe_op.experts_per_tok / moe_op.num_experts) ** tokens
        weight_numel = sum(numel for numel, _ in moe.projections)
        weight_bytes = sum(numel * dtype.weight_bpe for numel, dtype in moe.projections)
        flops = 0.0
        compute = 0.0
        for numel, dtype in moe.projections:
            projection_flops = 2.0 * tokens * numel * moe_op.experts_per_tok / moe_op.num_experts
            flops += projection_flops
            compute += compute_seconds(projection_flops, dtype)
        # Fused expert aggregation follows the existing ideal MoE model.
        aggregation = tokens * moe_op.hidden_size * (2 * moe_op.experts_per_tok - 1)
        dtypes = [dtype for _, dtype in moe.projections]
        widest = max(dtypes, key=lambda dtype: max(dtype.weight_bpe, dtype.input_compute_bpe))
        compute += compute_seconds(aggregation, widest)
        flops += aggregation
        dtype = replace(
            widest,
            weight_bpe=weight_bytes / weight_numel,
            input_bpe=max(dtype.input_bpe for dtype in dtypes),
            output_bpe=max(dtype.output_bpe for dtype in dtypes),
        )
        traffic = activated * weight_bytes + tokens * moe_op.hidden_size * (dtype.input_bpe + dtype.output_bpe)
        mode = dtype_mode(widest) if all(dtype == dtypes[0] for dtype in dtypes) else "mixed"
        record(
            moe_op.name + ".experts", "fused_moe", "routed_moe", dtype, flops, traffic, compute_time=compute, mode=mode
        )

    for attention, (k_bpe, v_bpe) in zip(resolved.attention_ops, resolved.kv_payloads, strict=True):
        if not (
            attention.num_attention_heads and attention.num_kv_heads and attention.qk_head_dim and attention.v_head_dim
        ):
            continue
        dtype = OpDtypeInfo(0.0, native_bpe, native_bpe, native_bpe, "none", "native", "native")
        if attention.kv_lora_rank:
            tp = scenario.num_gpus
            local_heads = attention.num_attention_heads // tp
            # Compressed cache is replicated under ordinary TP (no DCP).
            # Multiply per-rank traffic by TP for the group-wide record API.
            record(
                attention.name + ".kv_cache_write",
                "mla_cache_write",
                "attention",
                dtype,
                0.0,
                tokens * attention.cache_bytes_per_token(k_bpe, v_bpe) * tp,
                mode="native",
                tp_layout="replicated",
            )
            if not prefill:
                record(
                    attention.name,
                    "mla_decode",
                    "attention",
                    dtype,
                    _mla_decode_flops(batch, local_heads, kv_seq, attention.kv_lora_rank, attention.qk_rope_head_dim)
                    * tp,
                    _mla_decode_bytes(
                        batch,
                        local_heads,
                        kv_seq,
                        attention.kv_lora_rank,
                        attention.qk_rope_head_dim,
                        native_bpe,
                        k_bpe,
                        v_bpe,
                    )
                    * tp,
                    mode="native",
                    tp_layout="replicated_cache",
                )
                continue
            # Fresh prefill expands K/V into local heads. Cache precision only
            # controls the separate compressed write, not the expanded tensors.
            k_bpe = v_bpe = native_bpe
        flops = _sdpa_flops(
            batch,
            query_seq,
            attention.num_attention_heads,
            kv_seq,
            attention.num_kv_heads,
            attention.qk_head_dim,
            attention.v_head_dim,
            prefill,
        )
        traffic = _sdpa_bytes(
            batch,
            query_seq,
            attention.num_attention_heads,
            kv_seq,
            attention.num_kv_heads,
            attention.qk_head_dim,
            attention.v_head_dim,
            prefill,
            native_bpe,
            kv_bpe=0.0,
        )
        traffic += (
            batch * kv_seq * attention.num_kv_heads * (attention.qk_head_dim * k_bpe + attention.v_head_dim * v_bpe)
        )
        record(attention.name, "sdpa", "attention", dtype, flops, traffic, mode="native")

    if (
        meta.linear_attn_layers
        and meta.linear_num_key_heads
        and meta.linear_num_value_heads
        and meta.linear_key_head_dim
        and meta.linear_value_head_dim
    ):
        flops = _linear_attention_flops(
            batch,
            query_seq,
            meta.linear_num_key_heads,
            meta.linear_num_value_heads,
            meta.linear_key_head_dim,
            meta.linear_value_head_dim,
        )
        traffic = _linear_attention_bytes(
            batch,
            query_seq,
            meta.linear_num_key_heads,
            meta.linear_num_value_heads,
            meta.linear_key_head_dim,
            meta.linear_value_head_dim,
            native_bpe,
            native_bpe,
        )
        dtype = OpDtypeInfo(0.0, native_bpe, 4.0, native_bpe, "none", "bf16+fp32_state", "native")
        record(
            "linear_attn_decode" if query_seq == 1 else "linear_attn_prefill",
            "linear_attention",
            "attention",
            dtype,
            flops,
            traffic,
            repeat=meta.linear_attn_layers,
            mode="native",
        )
    total = sum(row.time_s for row in rows)
    if total <= 0:
        raise ValueError("No supported roofline operators produced a positive estimate.")
    # Aggregate only identical operator descriptions, after their max(C, M)
    # has been evaluated. This keeps heterogeneous layers mathematically exact.
    grouped: dict[tuple[Any, ...], OpBreakdown] = {}
    for row in rows:
        key = (
            row.name if row.op_type != "fused_moe" else "moe_fused",
            row.op_type,
            row.partition,
            row.mode,
            row.weight_bpe,
            row.input_bpe,
            row.input_compute_bpe,
            row.output_bpe,
            row.weight_dtype,
            row.input_dtype,
            row.output_dtype,
            row.bound,
            row.tp_layout,
        )
        old = grouped.get(key)
        if old is not None:
            row = replace(
                old,
                flops=old.flops + row.flops,
                bytes_moved=old.bytes_moved + row.bytes_moved,
                time_s=old.time_s + row.time_s,
            )
        grouped[key] = replace(
            row, name=key[0], ai=row.flops / row.bytes_moved if row.bytes_moved else 0.0, pct_time=row.time_s / total
        )
    return total, total_memory, total_compute, tuple(grouped.values())


def _compute_score(meta: ModelPerfMeta, resolved: ResolvedModelConfig, scenario: RooflineScenario) -> PerfScore:
    if scenario.kv_cache_dtype is not None:
        cache_bpe = 1.0 if scenario.kv_cache_dtype == "fp8" else max(meta.native_dtype_bytes, 2.0)
        resolved = replace(resolved, kv_payloads=((cache_bpe, cache_bpe),) * len(resolved.attention_ops))
    total, memory, compute, ops = _forward(
        meta, resolved, scenario, scenario.batch_size, 1, scenario.isl + scenario.osl // 2
    )
    effective_weight, breakdown = _weight_bytes(meta, resolved, scenario.batch_size, scenario.num_gpus)
    kv_bytes = int(
        sum(
            op.cache_bytes_per_token(k, v)
            for op, (k, v) in zip(resolved.attention_ops, resolved.kv_payloads, strict=True)
        )
    )
    group_kv_bytes = sum(
        op.cache_bytes_per_token(k, v) * (scenario.num_gpus if op.kv_lora_rank else 1)
        for op, (k, v) in zip(resolved.attention_ops, resolved.kv_payloads, strict=True)
    )
    bytes_per_token = effective_weight / scenario.batch_size + group_kv_bytes * (scenario.isl + scenario.osl // 2)
    aggregate = (
        HW_HBM_BW_GBPS[scenario.gpu_type] * 1e9 * scenario.num_gpus / bytes_per_token if bytes_per_token else 0.0
    )
    score = PerfScore(
        config=resolved.config,
        peak_tok_per_sec=scenario.batch_size / total,
        effective_weight_bytes=effective_weight,
        kv_bytes_per_token=kv_bytes,
        breakdown=breakdown,
        aggregate_memory_tok_per_sec=aggregate,
        op_roofline_tok_per_sec=scenario.batch_size / total,
        mem_tok_per_sec=scenario.batch_size / memory if memory else 0.0,
        compute_tok_per_sec=scenario.batch_size / compute if compute else 0.0,
        bound_kind="memory" if memory >= compute else "compute",
        selected_source="op_roofline",
        ops=ops,
        uses_op_model=True,
    )
    if scenario.include_prefill:
        total, memory, compute, ops = _forward(
            meta, resolved, scenario, scenario.prefill_batch_size, scenario.isl, scenario.isl, prefill=True
        )
        tokens = scenario.prefill_batch_size * scenario.isl
        score = replace(
            score,
            prefill_tok_per_sec=tokens / total,
            prefill_mem_tok_per_sec=tokens / memory if memory else 0.0,
            prefill_compute_tok_per_sec=tokens / compute if compute else 0.0,
            prefill_bound_kind="memory" if memory >= compute else "compute",
            prefill_ops=ops,
        )
    return score


class RooflineCalculator:
    """Load model structure once and evaluate any standard Quark configuration.

    :param metadata: Layer-addressable metadata from ``load_model_metadata``.
    """

    def __init__(self, metadata: ModelPerfMeta) -> None:
        self.metadata = metadata
        self._baseline: dict[RooflineScenario, PerfScore] = {}

    @classmethod
    def from_model(cls, model: Any, *, layer_partitions: dict[str, str] | None = None) -> RooflineCalculator:
        """Construct from an existing structural model without retaining its weights."""
        return cls(load_model_metadata(model, layer_partitions=layer_partitions))

    @classmethod
    def from_model_path(cls, model_path: str, *, trust_remote_code: bool = False) -> RooflineCalculator:
        """Load and preprocess on meta; never materialize checkpoint tensors.

        :param model_path: Hugging Face directory or model identifier.
        :param trust_remote_code: Forwarded to Hugging Face config and model loading.
        :return: Calculator reusable across quantization configurations and scenarios.
        """
        from quark.torch.utils.llm import preprocess_for_quantization

        model = load_model_skeleton(model_path, trust_remote_code=trust_remote_code)
        preprocess_for_quantization(model, reload=True)
        if any(not parameter.is_meta for parameter in model.parameters()):
            raise ValueError("Roofline model loading unexpectedly materialized a parameter.")
        return cls.from_model(model)

    def resolve_config(self, quant_config: QuantConfigInput = None) -> ResolvedModelConfig:
        """Resolve exact layer precision once for use across multiple scenarios."""
        return _resolve_config(self.metadata, quant_config)

    def score(self, quant_config: QuantConfigInput | ResolvedModelConfig, scenario: RooflineScenario) -> PerfScore:
        """Return absolute ceilings for a config; accepts an already resolved config."""
        resolved = quant_config if isinstance(quant_config, ResolvedModelConfig) else self.resolve_config(quant_config)
        return _compute_score(self.metadata, resolved, scenario)

    def calculate(
        self, quant_config: QuantConfigInput = None, *, scenario: RooflineScenario | None = None
    ) -> RooflineResult:
        """Compare the requested config with the original model at the same workload."""
        scenario = scenario or RooflineScenario()
        if scenario not in self._baseline:
            self._baseline[scenario] = self.score(None, scenario)
        baseline = self._baseline[scenario]
        quantized = self.score(quant_config, scenario) if quant_config is not None else baseline
        return RooflineResult(
            scenario,
            baseline,
            quantized,
            theoretical_speedup(quantized.peak_tok_per_sec, baseline.peak_tok_per_sec),
            theoretical_speedup(quantized.prefill_tok_per_sec, baseline.prefill_tok_per_sec),
        )


def calculate_roofline(
    model_path: str,
    quant_config: QuantConfigInput = None,
    *,
    scenario: RooflineScenario | None = None,
    trust_remote_code: bool = False,
) -> RooflineResult:
    """Calculate roofline from model path, standard quant config and scenario.

    :param model_path: Model directory/identifier, loaded on the meta device.
    :param quant_config: QConfig, standard JSON dictionary, JSON file, or None.
    :param scenario: Explicit benchmark scenario; defaults to MI355X, BS128, 8192/1024.
    :param trust_remote_code: Allow custom Hugging Face model code when requested.
    :return: Original/quantized ceilings and their throughput ratios.
    """
    return RooflineCalculator.from_model_path(model_path, trust_remote_code=trust_remote_code).calculate(
        quant_config, scenario=scenario
    )
