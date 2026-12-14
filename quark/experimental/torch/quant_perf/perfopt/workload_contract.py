#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Trace-derived workload contracts for GEAK kernel optimization."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Any

_BASELINE_RELATIVE_TOLERANCE = 0.25
_CASE_FIELDS = (
    "dims",
    "dtypes",
    "count",
    "baseline_latency_ms",
    "service_trace_latency_ms",
    "weight",
    "weight_source",
    "serving_regime",
    "trace_count",
)

# Alternative (shape, dtype) operand lists, call count and latency.
_CaseEvidence = tuple[tuple[tuple[tuple[str, str], ...], ...], int, float | None]
_MAX_REPRESENTATIVE_CASES = 6
_MAX_DTYPE_PROJECTIONS = 64
_SCALAR_DTYPE_NAMES = {
    "bool",
    "int",
    "int32",
    "int64",
    "long",
    "scalar",
    "size_t",
    "uint32",
    "uint64",
}
_AMBIGUOUS_SCALAR_DTYPE_NAMES = {
    "double",
    "float",
    "float32",
    "float64",
    "half",
}
# Profiler input types, torch dtype names and harness shorthand for one dtype.
_DTYPE_ALIASES = {
    "bf16": "bfloat16",
    "half": "float16",
    "fp16": "float16",
    "float": "float32",
    "fp32": "float32",
    "double": "float64",
    "fp64": "float64",
    "long int": "int64",
    "long": "int64",
    "int": "int32",
    "short int": "int16",
    "short": "int16",
    "signed char": "int8",
    "unsigned char": "uint8",
}


def _case_mismatch(subject: str) -> str:
    return (
        f"{subject} workload case dimensions/counts or latencies are not valid for the supplied workload specification"
    )


def _normalized_dtype(value: Any) -> str:
    return str(value).strip().lower()


def _same_dtype(left: str, right: str) -> bool:
    def canonical(value: str) -> str:
        name = value.removeprefix("torch.").removeprefix("c10::")
        if name.startswith("fp8_"):
            name = "float8_" + name.removeprefix("fp8_")
        return _DTYPE_ALIASES.get(name, name)

    return canonical(left) == canonical(right)


def _is_scalar_dtype(value: str) -> bool:
    normalized = value.removeprefix("torch.").removeprefix("c10::")
    return normalized in _SCALAR_DTYPE_NAMES


def _is_explicit_scalar_dtype(value: str) -> bool:
    normalized = value.removeprefix("torch.").removeprefix("c10::")
    return "scalar" in normalized or normalized == "size_t"


def _is_ambiguous_scalar_dtype(value: str) -> bool:
    normalized = value.removeprefix("torch.").removeprefix("c10::")
    return normalized in _AMBIGUOUS_SCALAR_DTYPE_NAMES


def _tensor_dtype_projections(
    dims: list[Any],
    dtypes: list[Any],
) -> tuple[tuple[str, ...], ...]:
    normalized = tuple(_normalized_dtype(value) for value in dtypes)
    if len(normalized) == len(dims):
        return (normalized,)
    surplus = len(normalized) - len(dims)
    if surplus <= 0:
        return ()
    explicit_scalar_indices = [index for index, dtype in enumerate(normalized) if _is_explicit_scalar_dtype(dtype)]
    if len(explicit_scalar_indices) > surplus:
        always_removed: list[int] = []
        scalar_indices = explicit_scalar_indices
    else:
        always_removed = explicit_scalar_indices
        scalar_indices = [
            index
            for index, dtype in enumerate(normalized)
            if index not in explicit_scalar_indices and (_is_scalar_dtype(dtype) or _is_ambiguous_scalar_dtype(dtype))
        ]
    remaining = surplus - len(always_removed)
    if len(scalar_indices) < remaining or math.comb(len(scalar_indices), remaining) > _MAX_DTYPE_PROJECTIONS:
        return ()
    projections = {
        tuple(dtype for index, dtype in enumerate(normalized) if index not in removed)
        for removed in ({*always_removed, *chosen} for chosen in combinations(scalar_indices, remaining))
    }
    return tuple(sorted(projections))


def _workload_cases(
    raw_cases: list[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Copy every trace case that carries usable shape evidence."""
    return tuple(
        {key: case[key] for key in _CASE_FIELDS if key in case}
        for case in raw_cases
        if isinstance(case, dict) and case.get("dims")
    )


def _case_weight(case: dict[str, Any]) -> float:
    try:
        weight = float(case.get("weight") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return weight if math.isfinite(weight) else 0.0


def _cases_by_weight(raw_cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Order the trace cases that carry usable shape evidence by impact."""
    return sorted(_workload_cases(raw_cases), key=_case_weight, reverse=True)


def _representative_cases(
    raw_cases: list[dict[str, Any]],
) -> tuple[dict[str, Any], ...]:
    """Keep the highest-impact trace cases that carry usable shape evidence."""
    return tuple(_cases_by_weight(raw_cases)[:_MAX_REPRESENTATIVE_CASES])


def _operands_match(
    measured: tuple[tuple[str, str], ...],
    expected: tuple[tuple[str, str], ...],
) -> bool:
    # Each measured shape/dtype pair must occur in trace order; treating operands
    # as a bag can swap activation and weight.
    expected_index = 0
    for measured_shape, measured_dtype in measured:
        match_index = next(
            (
                index
                for index in range(expected_index, len(expected))
                if expected[index][0] == measured_shape
                and (not expected[index][1] or _same_dtype(expected[index][1], measured_dtype))
            ),
            None,
        )
        if match_index is None:
            return False
        expected_index = match_index + 1
    return True


def _measured_case_matches_expected(
    measured: _CaseEvidence,
    expected: _CaseEvidence,
) -> bool:
    """Match the kernel operands reported by a harness to a full trace case."""
    measured_alternatives, measured_count, _ = measured
    expected_alternatives, expected_count, _ = expected
    # A trace can include parent-op inputs that the isolated kernel harness
    # does not consume. Every measured shape must still come from the trace.
    return measured_count == expected_count and any(
        _operands_match(measured_operands, expected_operands)
        for measured_operands in measured_alternatives
        for expected_operands in expected_alternatives
    )


def _decode_flydsl_mixed_moe_stage2(
    kernel: dict[str, Any],
    source_binding: dict[str, Any],
) -> dict[str, Any]:
    compiler = str(source_binding.get("compiler") or "").lower()
    builder = str(source_binding.get("builder_symbol") or "")
    source = str(source_binding.get("source_relpath") or source_binding.get("source_file") or "")
    runtime_name = str(kernel.get("name") or "").lower()
    if (
        compiler != "flydsl"
        or builder != "compile_mixed_moe_gemm"
        or not source.endswith("mixed_moe_gemm_2stage.py")
        or "moe2" not in runtime_name
    ):
        return {}

    cases = kernel.get("cases")
    if not isinstance(cases, list) or not cases:
        return {}

    token_buckets: list[int] = []
    fixed_geometry: tuple[int, int, int, int] | None = None
    for case in cases:
        if not isinstance(case, dict):
            return {}
        dims = case.get("dims")
        dtypes = case.get("dtypes")
        if not isinstance(dims, list) or len(dims) < 4 or not isinstance(dtypes, list) or len(dtypes) < 3:
            return {}
        activation, _w1_packed, w2_packed, routing = dims[:4]
        if (
            not isinstance(activation, list)
            or len(activation) != 2
            or not isinstance(w2_packed, list)
            or len(w2_packed) != 3
            or not isinstance(routing, list)
            or len(routing) != 2
            or "float4_e2m1fn_x2" not in str(dtypes[2]).lower()
        ):
            return {}

        token, model_dim = activation
        experts, w2_model_dim, packed_inter_dim = w2_packed
        routing_token, topk = routing
        if token != routing_token or model_dim != w2_model_dim:
            return {}
        geometry = (
            int(model_dim),
            int(packed_inter_dim) * 2,
            int(experts),
            int(topk),
        )
        if fixed_geometry is None:
            fixed_geometry = geometry
        elif fixed_geometry != geometry:
            return {}
        token_buckets.append(int(token))

    if fixed_geometry is None:
        return {}
    model_dim, inter_dim, experts, topk = fixed_geometry
    return {
        "operator_family": "flydsl_mixed_moe_stage2",
        "model_dim": model_dim,
        "inter_dim": inter_dim,
        "experts": experts,
        "topk": topk,
        "token_buckets": token_buckets,
        "packed_fp4x2_last_dim_multiplier": 2,
    }


def _decode_flydsl_a16wmix_stage2(
    kernel: dict[str, Any],
    source_binding: dict[str, Any],
) -> dict[str, Any]:
    """Decode fixed production geometry embedded in A16W4 stage-2 symbols."""
    compiler = str(source_binding.get("compiler") or "").lower()
    builder = str(source_binding.get("builder_symbol") or "")
    source = str(source_binding.get("source_relpath") or source_binding.get("source_file") or "")
    runtime_name = str(kernel.get("name") or "").lower()
    if (
        compiler != "flydsl"
        or builder
        not in {
            "compile_gemm2_a16w4_port",
            "launch_gemm2",
        }
        or not source.endswith("moe_2stage_a16wmix/gemm2.py")
    ):
        return {}
    match = re.search(
        r"gemm2_a16w4(?:_(?P<weight_dtype>int4|bf16))?_port_ne(?P<experts>\d+)_h(?P<model_dim>\d+)"
        r"_i(?P<inter_dim>\d+)_bm(?P<block_m>\d+)_tn(?P<tile_n>\d+)",
        runtime_name,
    )
    # The reduce epilogue writes one row per routed slot for a separate
    # moe_reduce instead of the routing-weighted scatter described here.
    if match is None or "_reduce_tk" in runtime_name:
        return {}
    geometry = {key: int(match[key]) for key in ("experts", "model_dim", "inter_dim", "block_m", "tile_n")}
    return {
        "operator_family": "flydsl_a16wmix_moe_stage2",
        **geometry,
        "weight_dtype": match["weight_dtype"] or "mxfp4",
        "activation_dtype": "bf16",
        "epilogue": "routing_weighted_atomic_scatter",
    }


def _fp8_dtype_name(dtype: Any) -> str:
    return _normalized_dtype(dtype).removeprefix("torch.").removeprefix("c10::").replace("float8", "fp8", 1)


def _decode_flydsl_fp8_preshuffle(
    kernel: dict[str, Any],
    source_binding: dict[str, Any],
) -> dict[str, Any]:
    """Decode A8W8 preshuffle GEMM shapes from trace operand evidence."""
    compiler = str(source_binding.get("compiler") or "").lower()
    builder = str(source_binding.get("builder_symbol") or "")
    source = str(source_binding.get("source_relpath") or source_binding.get("source_file") or "")
    if (
        compiler != "flydsl"
        or builder
        not in {
            "compile_preshuffle_gemm",
            "launch_gemm",
        }
        or not source.endswith("preshuffle_gemm.py")
    ):
        return {}

    shape_buckets: list[dict[str, int]] = []
    operand_dtypes: tuple[str, str] | None = None
    raw_cases = kernel.get("cases") or []
    if not isinstance(raw_cases, list):
        return {}
    for case in _cases_by_weight(raw_cases):
        dims = case.get("dims")
        dtypes = case.get("dtypes")
        if not isinstance(dims, list) or len(dims) < 2 or not isinstance(dtypes, list) or len(dtypes) < 2:
            continue
        activation, weight = dims[:2]
        case_dtypes = (_fp8_dtype_name(dtypes[0]), _fp8_dtype_name(dtypes[1]))
        if (
            not isinstance(activation, list)
            or len(activation) != 2
            or not isinstance(weight, list)
            or len(weight) != 2
            or not all(dtype.startswith("fp8") for dtype in case_dtypes)
        ):
            continue
        if operand_dtypes is not None and case_dtypes != operand_dtypes:
            continue
        m, k = (int(value) for value in activation)
        n, weight_k = (int(value) for value in weight)
        if k != weight_k:
            continue
        operand_dtypes = case_dtypes
        shape = {"M": m, "N": n, "K": k}
        if shape not in shape_buckets:
            shape_buckets.append(shape)
    if operand_dtypes is None:
        return {}
    activation_dtype, weight_dtype = operand_dtypes
    return {
        "operator_family": "flydsl_fp8_preshuffle_gemm",
        "shape_buckets": shape_buckets,
        "activation_dtype": activation_dtype,
        "weight_dtype": f"{weight_dtype}_preshuffled",
        "scale_dtype": "fp32",
        "output_dtype": "bf16",
    }


@dataclass(frozen=True)
class ServingWorkload:
    """End-to-end benchmark whose throughput a kernel patch must raise."""

    isl: int
    osl: int
    concurrency: int
    num_prompts: int
    kv_cache_dtype: str = "auto"
    model_attention: dict[str, Any] = field(default_factory=dict)

    def passes_per_wave(self, prefill_tokens_per_pass: int) -> dict[str, int]:
        """Forward passes one wave of ``concurrency`` requests runs, by pass type."""
        tokens = max(prefill_tokens_per_pass, self.isl, 1)
        return {"prefill": math.ceil(self.concurrency * self.isl / tokens), "decode": self.osl}


def _leading_tokens(case: dict[str, Any]) -> int | None:
    dims = case.get("dims")
    first = dims[0] if isinstance(dims, list) and dims else None
    if isinstance(first, list) and first and type(first[0]) is int and first[0] > 0:
        return first[0]
    return None


def scale_cases_to_serving_wave(
    kernel: dict[str, Any],
    serving: ServingWorkload,
    calls_per_pass: float | None,
) -> bool:
    """Rescale a kernel's trace case counts to one serving wave of prefill and decode passes.

    A short profiling window over-samples whichever pass type it caught, while the
    end-to-end gain follows the serving mix. A case's leading dim is the pass's new-token
    count, so a pass with at most ``concurrency`` tokens is a decode pass.
    """
    cases = [case for case in kernel.get("cases") or [] if isinstance(case, dict) and case.get("dims")]
    tokens = [value for value in map(_leading_tokens, cases) if value is not None]
    if not cases or len(tokens) != len(cases):
        return False
    regimes = ["decode" if value <= serving.concurrency else "prefill" for value in tokens]
    prefill_tokens = max(
        (value for value, regime in zip(tokens, regimes, strict=True) if regime == "prefill"),
        default=serving.isl,
    )
    passes = serving.passes_per_wave(prefill_tokens)
    trace_counts = {
        regime: sum(int(case.get("count") or 0) for case, kind in zip(cases, regimes, strict=True) if kind == regime)
        for regime in sorted(set(regimes))
    }
    for case, regime in zip(cases, regimes, strict=True):
        count = int(case.get("count") or 0)
        if count <= 0:
            continue
        scaled = max(1, round(passes[regime] * (calls_per_pass or 1.0) * count / trace_counts[regime]))
        case.update(trace_count=count, count=scaled, serving_regime=regime)
        latency = case.get("service_trace_latency_ms")
        if isinstance(latency, int | float) and not isinstance(latency, bool) and math.isfinite(latency):
            case.update(weight=round(scaled * latency * 1000.0, 3), weight_source="serving_wave")
    weights = [case["weight"] for case in cases if type(case.get("weight")) in (int, float)]
    total = sum(weights)
    if total > 0:
        for case in cases:
            if type(case.get("weight")) in (int, float):
                case["weight_norm"] = round(case["weight"] / total, 6)
    kernel["serving_wave"] = {
        "prefill_passes": passes["prefill"],
        "decode_passes": passes["decode"],
        "prefill_tokens_per_pass": prefill_tokens,
        "calls_per_pass": calls_per_pass,
        "trace_counts": trace_counts,
    }
    return True


@dataclass(frozen=True)
class WorkloadContract:
    spec_path: str
    schema: str
    kernel_name: str
    cases: tuple[dict[str, Any], ...]
    logical_semantics: dict[str, Any]
    managed_sources: tuple[str, ...]
    baseline_relative_tolerance: float = _BASELINE_RELATIVE_TOLERANCE
    serving: ServingWorkload | None = None
    serving_wave: dict[str, Any] = field(default_factory=dict)
    launcher_source: str = ""
    live_launches: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_spec(
        cls,
        workload_spec_path: str,
        source_binding: dict[str, Any] | None,
        serving: ServingWorkload | None = None,
    ) -> WorkloadContract | None:
        if not workload_spec_path:
            return None
        try:
            workload = json.loads(Path(workload_spec_path).read_text())
            kernel = workload["kernels"][0]
            raw_cases = kernel["cases"]
        except (KeyError, IndexError, OSError, TypeError, ValueError):
            return None
        if not isinstance(raw_cases, list):
            return None

        cases = _workload_cases(raw_cases)
        if not cases:
            return None

        binding = source_binding or {}
        managed_sources = tuple(
            str(binding[key])
            for key in (
                "source_repo",
                "source_file",
                "launcher_source_file",
            )
            if binding.get(key)
        )
        declared_semantics = kernel.get("logical_semantics")
        logical_semantics = (
            (dict(declared_semantics) if isinstance(declared_semantics, dict) else {})
            or _decode_flydsl_a16wmix_stage2(
                kernel,
                binding,
            )
            or _decode_flydsl_mixed_moe_stage2(
                kernel,
                binding,
            )
            or _decode_flydsl_fp8_preshuffle(
                kernel,
                binding,
            )
        )
        serving_wave = kernel.get("serving_wave")
        live_launches = kernel.get("live_launches")
        return cls(
            spec_path=str(workload_spec_path),
            schema=str(workload.get("schema") or "workload-v1"),
            kernel_name=str(kernel.get("name") or ""),
            cases=cases,
            logical_semantics=logical_semantics,
            managed_sources=managed_sources,
            serving=serving,
            serving_wave=dict(serving_wave) if isinstance(serving_wave, dict) else {},
            launcher_source=str(binding.get("launcher_source_file") or ""),
            live_launches=dict(live_launches) if isinstance(live_launches, dict) else {},
        )

    def _serving_contract(self) -> str:
        serving = self.serving
        if serving is None:
            return ""
        prefill_tokens = int(self.serving_wave.get("prefill_tokens_per_pass") or serving.isl)
        passes = serving.passes_per_wave(prefill_tokens)
        kv_dtype = serving.kv_cache_dtype if serving.kv_cache_dtype not in ("", "auto") else "auto (model dtype)"
        full_context = serving.isl + serving.osl
        parts = [
            f"Serving workload behind the end-to-end gate: {serving.num_prompts} requests of {serving.isl} input and "
            f"{serving.osl} output tokens at {serving.concurrency} concurrent sequences, KV cache dtype `{kv_dtype}`. "
            f"Each wave runs {passes['prefill']} prefill passes of about {prefill_tokens} new tokens "
            f"({max(1, prefill_tokens // max(serving.isl, 1))} sequences of {serving.isl} tokens, no cached context) "
            f"and {passes['decode']} decode passes (one new token per running sequence over "
            f"{serving.isl}-{full_context} cached tokens).",
        ]
        if self.serving_wave:
            parts.append(
                "Case counts are scaled to one such wave: `serving_regime` marks each case's pass type and "
                "`trace_count` keeps the profiled count."
            )
        parts.append(
            "Tensor dims and dtypes describe only the new-token batch (query, new keys and values, output). When a "
            "kernel's cost depends on per-sequence context (attention, KV-cache reads or writes), reproduce the "
            f"engine's sequence metadata: a decode case with T tokens is T sequences of 1 query token over "
            f"{serving.isl + serving.osl // 2} cached tokens each (also report {serving.isl} and {full_context}); a "
            f"prefill case splits its tokens into sequences of {serving.isl} query tokens with no cached context. The "
            f"paged KV cache the kernel reads is stored as `{kv_dtype}` whatever the new-token dtypes are; build it "
            "that way with its scales, and pass the attention parameters the serving path passes per layer. Scatter "
            "each sequence's blocks across a pool of several GiB, as a long-running server's allocator leaves them: "
            "contiguous blocks hide the page-walk cost that dominates long decode. Derive dispatch inputs (2D vs "
            "split-KV thresholds, scratch buffers, block size) the way the serving backend derives them for that "
            "layer, not from model-level defaults."
        )
        if serving.model_attention:
            parts.append(f"Model attention config: `{json.dumps(serving.model_attention, sort_keys=True)}`.")
        parts.append(
            "A pristine baseline more than 3x away from a case's service_trace_latency_ms means the inputs do not "
            "reproduce the serving call; fix them before optimizing."
        )
        return " ".join(parts) + "\n"

    def _live_launch_contract(self) -> str:
        launches = self.live_launches
        if not launches.get("signatures"):
            return ""
        return (
            f"Live launches: {launches.get('total_launches')} launches of this kernel in "
            f"{launches.get('total_signatures')} distinct signatures were recorded inside the serving engine during "
            f"the profiled requests ({self.spec_path} `live_launches`, most-launched first). Each `record_file` holds "
            "every argument of one signature and `values_file` its saved small tensors (block tables, sequence "
            "lengths, query offsets, scales). Use them as the inputs of the matching workload cases instead of "
            "reconstructing them: rebuild each tensor argument with its recorded dtype, shape, stride and storage "
            "offset over a storage of the recorded size (arguments with the same `storage` index share one storage; "
            "a cache may be trimmed to the bytes its recorded block ids reach), load `values_file` with torch.load, "
            "fill the remaining tensors with random data of the recorded dtype, and pass the recorded scalars, "
            "constexprs, launch options and grid. Workload case counts remain the weights. Before optimizing, "
            "confirm the pristine harness issues the recorded launches (same constexprs, launch options and grid), "
            "and time decode cases by capturing them in a HIP graph and timing graph replays, as the engine does.\n"
        )

    def prompt_suffix(self) -> str:
        prompt_cases = _representative_cases(list(self.cases))
        contract: dict[str, Any] = {
            "schema": self.schema,
            "kernel": self.kernel_name,
            "cases": list(prompt_cases),
            "total_case_count": len(self.cases),
            "cases_are_representative": len(prompt_cases) < len(self.cases),
            "workload_spec_path": self.spec_path,
        }
        if self.logical_semantics:
            contract["logical_semantics"] = self.logical_semantics
        provenance = (
            "\nManaged source provenance:\n- " + "\n- ".join(self.managed_sources) if self.managed_sources else ""
        )
        tolerance_pct = int(self.baseline_relative_tolerance * 100)
        has_isolated_baseline = any(case.get("baseline_latency_ms") is not None for case in self.cases)
        has_service_trace_reference = any(case.get("service_trace_latency_ms") is not None for case in self.cases)
        if has_isolated_baseline:
            baseline_contract = (
                "Before optimization, each pristine isolated baseline latency "
                f"must be within {tolerance_pct}% of baseline_latency_ms for "
                "that case. If not, fix the harness or record "
                "workload_aligned=false and stop optimization.\n"
            )
        elif has_service_trace_reference:
            baseline_contract = (
                "Measure the pristine isolated baseline and every candidate "
                "in the same harness session. service_trace_latency_ms is "
                "advisory serving evidence, not an isolated latency target; "
                "do not reject a harness merely because those two latency "
                "domains differ. Set workload_aligned from shape, dtype, count "
                "and logical semantics.\n"
            )
        else:
            baseline_contract = (
                "Measure the pristine isolated baseline and every candidate "
                "in the same harness session. Set workload_aligned from shape, "
                "dtype, count and logical semantics.\n"
            )
        case_contract = "Build and benchmark the harness with these exact tensor dimensions and call counts. "
        case_scope = (
            "The JSON cases are only a highest-impact preview. The complete "
            f"workload at {self.spec_path} is authoritative; benchmark and "
            f"report all {len(self.cases)} cases. "
            if len(prompt_cases) < len(self.cases)
            else ""
        )
        editable = (
            f"the target kernel source or its launcher `{self.launcher_source}` (dispatch, grid, launch options "
            "and scratch buffers are chosen there)"
            if self.launcher_source
            else "the target kernel source"
        )
        return (
            "\nAuthoritative workload contract (trace-derived):\n"
            "These cases override source examples and default model "
            "dimensions. When logical_semantics is present, use it directly "
            "instead of re-decoding packed storage dimensions. "
            f"{case_scope}{case_contract}"
            f"{baseline_contract}"
            f"{self._serving_contract()}"
            f"{self._live_launch_contract()}"
            f"```json\n{json.dumps(contract)}\n```"
            f"{provenance}\n"
            "Do not use another checkout, installed package source, or "
            "example model dimensions in place of the managed source "
            "provenance above.\n"
            f"The deliverable patch must edit {editable} and may only modify files tracked at baseline; new files "
            "such as tuned-config JSON are rejected, so express tuning in source (for example the kernel's "
            "default-config selection)."
        )

    def validate_alignment(
        self,
        eval_dir: str,
    ) -> tuple[bool, str]:
        timing_path = Path(eval_dir) / "baseline_timing.json"
        try:
            timing = json.loads(timing_path.read_text())
        except (OSError, ValueError) as exc:
            return False, f"missing workload alignment evidence: {exc}"
        alignment_confirmed = timing.get("workload_aligned") is True
        unconfirmed_reason = "GEAK did not confirm workload_aligned=true for the supplied workload specification"
        measured_cases = timing.get("test_cases")
        if not isinstance(measured_cases, list):
            return False, _case_mismatch("GEAK") if alignment_confirmed else unconfirmed_reason
        mismatch = self.case_mismatch(measured_cases, subject="GEAK")
        if mismatch:
            return False, mismatch
        # Report measured violations before falling back to GEAK's alignment flag.
        if not alignment_confirmed:
            return False, unconfirmed_reason
        return True, "GEAK workload alignment confirmed"

    def case_mismatch(self, measured_cases: list[Any], *, subject: str, latency_key: str = "latency_ms") -> str:
        """Why the cases a harness measured do not reproduce this workload one to one, or "" when they do.

        Each measured case reports the ``dims``, ``dtypes`` and ``count`` it ran with and its
        pristine baseline latency under ``latency_key``. Every workload case must be measured
        exactly once, and a declared isolated baseline latency must be reproduced within the
        contract's tolerance.
        """
        mismatch = _case_mismatch(subject)
        expected = [self._case_evidence(case, "baseline_latency_ms") for case in self.cases]
        measured = [self._case_evidence(case, latency_key) for case in measured_cases]
        if any(item is None for item in expected + measured):
            return mismatch
        if len(expected) != len(measured):
            return mismatch

        unmatched = list(expected)
        for case_index, measured_case in enumerate(measured):
            case = measured_cases[case_index]
            case_description = f"dims={case['dims']}, dtypes={case.get('dtypes')}, count={case['count']}"
            _, _, measured_latency = measured_case
            match_index = next(
                (
                    index
                    for index, expected_case in enumerate(unmatched)
                    if _measured_case_matches_expected(measured_case, expected_case)
                ),
                None,
            )
            if match_index is None:
                expected_cases = [
                    {"dims": case["dims"], "dtypes": case.get("dtypes"), "count": case["count"]} for case in self.cases
                ]
                return f"{mismatch}: {case_description}; expected={expected_cases}"
            _, _, expected_latency = unmatched.pop(match_index)
            if expected_latency is not None and measured_latency is None:
                return (
                    f"{subject} baseline latency is missing for a trace workload case: "
                    f"{case_description}, baseline={expected_latency * 1000:.6f} us"
                )
            if (
                expected_latency is not None
                and measured_latency is not None
                and abs(measured_latency - expected_latency) / expected_latency > self.baseline_relative_tolerance
            ):
                return (
                    f"{subject} baseline latency differs by more than "
                    f"{int(self.baseline_relative_tolerance * 100)}% from "
                    f"the declared isolated workload baseline: {case_description}, "
                    f"baseline={expected_latency * 1000:.6f} us, measured={measured_latency * 1000:.6f} us, "
                    f"deviation={(measured_latency / expected_latency - 1) * 100:+.4f}%, "
                    f"tolerance=+/-{self.baseline_relative_tolerance * 100:g}%"
                )
        if unmatched:
            return mismatch
        return ""

    def analysis_violation(self, eval_dir: str) -> str:
        if not self.logical_semantics:
            return ""
        analysis_path = Path(eval_dir) / "analysis.json"
        if not analysis_path.is_file():
            return ""
        try:
            analysis = json.loads(analysis_path.read_text())
        except (OSError, ValueError):
            return ""

        missing = object()

        def find_value(
            value: Any,
            keys: tuple[str, ...],
        ) -> Any:
            if isinstance(value, dict):
                for key in keys:
                    if key in value:
                        return value[key]
                for child in value.values():
                    found = find_value(child, keys)
                    if found is not missing:
                        return found
            elif isinstance(value, list):
                for child in value:
                    found = find_value(child, keys)
                    if found is not missing:
                        return found
            return missing

        scalar_checks = (
            ("model_dim", ("model_dim_N", "model_dim")),
            ("inter_dim", ("inter_dim_K", "inter_dim")),
            ("experts", ("experts", "num_experts")),
            ("topk", ("topk", "top_k")),
        )
        for semantic_key, analysis_keys in scalar_checks:
            expected = self.logical_semantics.get(semantic_key)
            actual = find_value(analysis, analysis_keys)
            if expected is None or actual is missing:
                continue
            try:
                normalized_actual = int(actual)
            except (TypeError, ValueError):
                continue
            if normalized_actual != int(expected):
                return (
                    f"analysis {semantic_key}={normalized_actual} conflicts "
                    f"with workload {semantic_key}={int(expected)}"
                )

        expected_tokens = self.logical_semantics.get("token_buckets")
        actual_tokens = find_value(
            analysis,
            ("cases_tokens", "token_buckets"),
        )
        if expected_tokens and actual_tokens is not missing:
            try:
                normalized_actual_tokens = sorted(int(value) for value in actual_tokens)
                normalized_expected_tokens = sorted(int(value) for value in expected_tokens)
            except (TypeError, ValueError):
                normalized_actual_tokens = []
                normalized_expected_tokens = []
            if normalized_actual_tokens != normalized_expected_tokens:
                return (
                    "analysis token_buckets="
                    f"{normalized_actual_tokens} conflicts with workload "
                    f"token_buckets={normalized_expected_tokens}"
                )
        return ""

    def baseline_violation(self, eval_dir: str) -> str:
        timing_path = Path(eval_dir) / "baseline_timing.json"
        if not timing_path.is_file():
            return ""
        valid, reason = self.validate_alignment(eval_dir)
        return "" if valid else reason

    @staticmethod
    def _case_evidence(
        case: dict[str, Any],
        latency_key: str,
    ) -> _CaseEvidence | None:
        if not isinstance(case, dict):
            return None
        dims = case.get("dims")
        dtypes = case.get("dtypes")
        count = case.get("count")
        # parse_profile writes an empty list when a trace has no type signature.
        if not dtypes and isinstance(dims, list):
            dtypes = [""] * len(dims)
        if not isinstance(dims, list) or not dims or not isinstance(dtypes, list) or count is None:
            return None
        # parse_profile omits scalar argument shapes but can retain their
        # dtypes. Keep every alignment that drops only scalar-like dtypes; a
        # harness case may match any of them.
        dtype_projections = _tensor_dtype_projections(dims, dtypes)
        if not dtype_projections:
            return None
        try:
            normalized_count = int(count)
        except (TypeError, ValueError):
            return None
        latency = case.get(latency_key)
        if latency is not None:
            if isinstance(latency, bool):
                return None
            try:
                latency = float(latency)
            except (TypeError, ValueError):
                return None
            if not math.isfinite(latency) or latency <= 0:
                return None
        shapes = [json.dumps(dim, separators=(",", ":")) for dim in dims]
        return (
            tuple(tuple(zip(shapes, projection, strict=True)) for projection in dtype_projections),
            normalized_count,
            latency,
        )
