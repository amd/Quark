#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Strict structural attribution of replay kernels to an auxiliary forward.

Only signatures and execution structure are transferred. Auxiliary durations
never participate in the prediction. Anonymous compiled work stays fixed;
changes to the remaining structural sequence fail closed.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

from ._trace_types import AttributedKernel, TraceEvent, TraceStream

_MATRIX = re.compile(
    r"gemm|matmul|scaled_mm|Cijk|wvSplitK|wvSpltK|gemv|^_mxfp8_linear_kernel|"
    r"fused_moe_kernel|fmoe.*stage[12]|(?:^|::)fmoe_(?:bf16|fp16)_.*_1tg_|mfma_moe[12]_",
    re.IGNORECASE,
)
_ANCHOR = re.compile(r"attention|flash|fmha|mla|moe_sort|moe_align|topk", re.IGNORECASE)
_POINTWISE = re.compile(
    r"^(?:void )?at::native::(?:vectorized_|unrolled_|index_)?elementwise_kernel(?:<|_)|"
    r"^(?:void )?at::native::(?:\(anonymous namespace\)::)?(?:indexSelectSmallIndex|indexSelectLargeIndex|CatArrayBatchedCopy(?:_contig)?)<|"
    r"^(?:void )?at::native::reduce_kernel<.*at::native::MeanOps<|"
    r"^(?:void )?at::native::vectorized_gather_kernel<|"
    r"^ncclDevKernel_|^__amd_rocclr_(?:copyBuffer|fillBufferAligned)$",
    re.IGNORECASE,
)
# AITER/CK families verified against the deployed kernel sources. vLLM fuses
# communication, normalization and activation quantization across module
# boundaries. These kernels stay in the fixed residual, whether fused or not.
_NON_MATRIX_RUNTIME = re.compile(
    r"^_ZN5aiter(?:33reduce_scatter_cross_device_store|25local_device_load_rmsnorm|31local_device_load_rmsnorm_naive|"
    r"26cross_device_reduce_[12]stage|30allreduce_fusion_kernel_1stage|"
    r"35fused_qk_rmsnorm_group_quant_kernel|23fused_qk_rmsnorm_kernel|"
    r"37dynamic_per_token_scaled_quant_kernel|37dynamic_per_group_scaled_quant_kernel|24add_rmsnorm_quant_kernel)I|"
    r"^_fused_add_rmsnorm_pad$|"
    r"^_act_mul_and_dynamic_fp8_group_quant_kernel$|"
    r"^_ZN7ck_tile6kentryILi\d+ENS_12Rmsnorm2dFwdI"
)
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_OPAQUE_COMPILED = re.compile(r"^triton_(?:poi|red|per|tem)_fused_", re.IGNORECASE)


def is_opaque_compiled_kernel(name: str) -> bool:
    """Identify anonymous Inductor work whose module attribution is unavailable.

    This is not a non-matrix classification: these kernels can contain GEMMs.
    They always stay fixed, even when their names or source suggest a matrix op.
    """
    return bool(_OPAQUE_COMPILED.match(name))


def _signature(row: AttributedKernel) -> str:
    return row[0]["name"].removesuffix(".kd")


def _structural(row: AttributedKernel) -> bool:
    name = _signature(row)
    if is_opaque_compiled_kernel(name):
        return False
    if _MATRIX.search(name) or _ANCHOR.search(name) or re.search(r"(?:^|_)b?mm(?:_|$)|linear", name):
        return True
    # Unknown kernels are structural until explicitly identified as pointwise
    # or communication work. Never silently filter an unrecognized GEMM.
    return not (_POINTWISE.search(name) or _NON_MATRIX_RUNTIME.search(name))


def _layer(region: TraceEvent | None) -> int | None:
    match = _LAYER.search(region["name"]) if region else None
    return int(match[1]) if match else None


def _stream(row: AttributedKernel) -> TraceStream:
    args = row[0].get("args", {})
    return args.get("device"), args.get("stream")


def _forward_rows(
    trace: dict[str, Any],
    *,
    overlap_evidence: list[dict[str, Any]] | None = None,
    allow_stream_partition: bool = False,
    use_durations: bool = True,
) -> dict[int, list[AttributedKernel]]:
    grouped: dict[int, list[AttributedKernel]] = defaultdict(list)
    for row in trace["attributed"]:
        if "roofline_forward" in row[0]:
            grouped[row[1]["step"]].append(row)
    # Production traces carry the annotation inventory, including forwards
    # with no GPU kernels. Check it before discarding any pointwise events.
    inventory = trace.get("forward_invocations")
    if inventory is not None:
        step_ids = {step["info"]["step"] for step in trace["steps"]}
        if set(inventory) != step_ids or set(grouped) != step_ids:
            raise ValueError("Incomplete forward coverage of sampled decode steps")
    for step, rows in grouped.items():
        forwards = {id(row[0]["roofline_forward"]) for row in rows}
        if inventory is not None:
            forwards.update(id(info) for info in inventory[step])
        if len(forwards) != 1 or (inventory is not None and len(inventory[step]) != 1):
            raise ValueError("Multiple forward invocations occur in one sampled decode step")
        rows = [row for row in rows if _structural(row)]
        if not rows:
            raise ValueError("Forward has no structural compute events")
        grouped[step] = rows
        rows.sort(key=lambda row: row[0]["ts"])
        streams = {_stream(row) for row in rows}
        if len(streams) != 1 and not allow_stream_partition:
            raise ValueError("Structural attribution currently requires a single compute stream per forward")
        if len({stream[0] for stream in streams}) != 1:
            raise ValueError("A rank trace contains structural kernels from multiple devices")
        overlaps: list[tuple[AttributedKernel, AttributedKernel]] = []
        for stream in streams:
            serial = [row for row in rows if _stream(row) == stream]
            if any(a[0]["ts"] >= b[0]["ts"] for a, b in zip(serial, serial[1:], strict=False)):
                raise ValueError("Structural kernel start order is ambiguous within a stream")
            overlaps.extend(
                (a, b) for a, b in zip(serial, serial[1:], strict=False) if a[0]["ts"] + a[0]["dur"] > b[0]["ts"] + 0.1
            )
        if overlaps and use_durations:
            if overlap_evidence is None:
                raise ValueError("Overlapping structural kernels require fixed-cost accounting")
            overlap_evidence.extend(
                {
                    "step": step,
                    "stream": list(_stream(a)),
                    "kernels": [_signature(a), _signature(b)],
                    "overlap_us": a[0]["ts"] + a[0]["dur"] - b[0]["ts"],
                }
                for a, b in overlaps
            )
    return grouped


def _complete_preparation_launches(trace: dict[str, Any], step: int, prefix: list[AttributedKernel]) -> list[str]:
    """Prove a dynamic preparation sequence complete using CPU API inventory."""
    producing = {"hipMemcpyAsync", "hipModuleLaunchKernel", "hipLaunchKernel"}
    nonproducing = {
        "hipEventQuery",
        "hipDevicePrimaryCtxGetState",
        "hipCtxGetCurrent",
        "hipStreamIsCapturing",
        "hipEventRecordWithFlags",
        "hipPointerGetAttribute",
        "hipPointerGetAttributes",
        "hipGetDevicePropertiesR0600",
        "hipDeviceGetAttribute",
        "hipEventSynchronize",
        "hipEventRecord",
    }
    inventory = trace.get("pre_forward_runtime", {}).get(step)
    if not inventory or any(
        event["name"] not in producing | nonproducing or "correlation" not in event.get("args", {})
        for event in inventory
    ):
        raise ValueError("Dynamic pre-forward preparation requires a complete known CPU API inventory")
    launches = [event for event in inventory if event["name"] in producing]
    correlations = [event["args"]["correlation"] for event in launches]
    devices: dict[Any, list[TraceEvent]] = defaultdict(list)
    for event in trace.get("device_events", []):
        devices[event.get("args", {}).get("correlation")].append(event)
    if len(set(correlations)) != len(correlations) or any(
        len(devices[correlation]) != 1 for correlation in correlations
    ):
        raise ValueError("A preparation launch has missing or multiple device events")
    if any(
        devices[correlation][0].get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset") for correlation in correlations
    ):
        raise ValueError("Unknown preparation device activity category")
    # ROCtracer emits DMA as gpu_memcpy; ROCProfiler may emit the same copy
    # as a copyBuffer kernel. Account for both, proving every CPU operation
    # complete before selecting the first kernel used by the decode window.
    expected_kernels = [correlation for correlation in correlations if devices[correlation][0]["cat"] == "kernel"]
    observed = [row[3]["args"]["correlation"] for row in prefix]
    if observed != expected_kernels:
        raise ValueError("Pre-forward CPU launches and GPU kernels are not one-to-one in order")
    # The non-launch API allowlist must not accidentally discard device work.
    excluded = {event["args"]["correlation"] for event in inventory if event["name"] in nonproducing}
    if any(event.get("args", {}).get("correlation") in excluded for event in trace.get("device_events", [])):
        raise ValueError("Unexpected GPU work associated with a non-launch preparation API")
    return [event["name"] for event in launches]


def _guard_start_evidence(trace: dict[str, Any], steps: dict[int, list[AttributedKernel]]) -> dict[str, Any]:
    """Verify an independent GPU boundary before a truncated final replay.

    Runtime preparation kernels have ordinary launch correlations outside the
    model forward. Require their entire unfiltered sequence to repeat on every
    step, so missing replay kernels cannot move the measured window boundary.
    """
    signatures = None
    guard = None
    preparations: list[tuple[int, list[AttributedKernel]]] = []
    changed = False
    for step in sorted(steps):
        rows = [row for row in trace["attributed"] if row[1]["step"] == step]
        launches = [row[3]["ts"] for row in rows if "roofline_forward" in row[0] and row[3] and "ts" in row[3]]
        if not launches:
            raise ValueError("Partial graph guard has no independent GPU start evidence")
        prefix = sorted(
            (
                row
                for row in rows
                if "roofline_forward" not in row[0] and row[3] and row[3].get("ts", float("inf")) < min(launches)
            ),
            key=lambda row: row[0]["ts"],
        )
        if not prefix or any("GraphLaunch" in row[3]["name"] for row in prefix):
            raise ValueError("Partial graph guard requires a complete ordinary pre-forward launch sequence")
        if min(rows, key=lambda row: row[0]["ts"])[0] is not prefix[0][0]:
            raise ValueError("Pre-forward guard does not anchor the earliest GPU event of its step")
        streams = {(row[0].get("args", {}).get("device"), row[0].get("args", {}).get("stream")) for row in prefix}
        if len(streams) != 1 or any(
            a[0]["ts"] + a[0]["dur"] > b[0]["ts"] + 0.1 for a, b in zip(prefix, prefix[1:], strict=False)
        ):
            raise ValueError("Pre-forward guard launch sequence is not serial")
        current = [(_signature(row), row[3]["name"], *next(iter(streams))) for row in prefix]
        changed |= signatures is not None and current != signatures
        preparations.append((step, prefix))
        signatures = current
        guard = {"step": step, "gpu_timestamp_us": prefix[0][0]["ts"]}
    assert guard is not None
    if changed or "pre_forward_runtime" in trace:
        inventory = {step: _complete_preparation_launches(trace, step, prefix) for step, prefix in preparations}
        return {"method": "complete_cpu_gpu_preparation_inventory", "launches_by_step": inventory, **guard}
    return {"method": "complete_repeated_pre_forward_launches", "kernels": signatures, **guard}


def match_graph_structure(
    graph: dict[str, Any], template: dict[str, Any]
) -> tuple[list[AttributedKernel], dict[str, Any]]:
    """Match complete ordered compute/anchor sequences, keeping graph timings.

    Anonymous compiled work stays fixed outside the structural sequence.
    No remaining structural kernel may be skipped to recover alignment.
    """
    overlap_evidence: list[dict[str, Any]] = []
    target_steps = _forward_rows(graph, overlap_evidence=overlap_evidence, allow_stream_partition=True)
    source_steps = _forward_rows(template, allow_stream_partition=True, use_durations=False)
    if len(target_steps) < 4 or len(source_steps) < 4:
        raise ValueError("Need at least four complete forward templates and graph replay steps")
    source = source_steps[sorted(source_steps)[1]]
    if graph.get("regions", {}) != template.get("regions", {}):
        raise ValueError("Graph and auxiliary module geometry/source precision metadata differ")
    expected = [_signature(row) for row in source]
    expected_mapping = [(row[2]["name"], row[2]["m"]) if row[2] else None for row in source]
    reference_forward = source[0][0]["roofline_forward"]
    if not reference_forward.get("template") or reference_forward["mode"] == "NONE":
        raise ValueError("Auxiliary trace must describe the deployment graph as a structure-only execution")
    if not any(expected_mapping):
        raise ValueError("Structural template has no mapped compute regions")
    partial_guards: dict[str, list[int]] = {"graph": [], "template": []}
    source_partition: dict[str, set[TraceStream]] = defaultdict(set)
    for row in source:
        source_partition[_signature(row)].add(_stream(row))
    if any(len(streams) != 1 for streams in source_partition.values()):
        raise ValueError("Kernel signatures shared by auxiliary streams are ambiguous")
    source_streams = {_stream(row) for row in source}
    for step, rows in source_steps.items():
        if rows[0][0]["roofline_forward"] != reference_forward:
            raise ValueError("Auxiliary forward execution descriptor changes between sampled steps")
        # The final step supplies only the start timestamp of the end guard;
        # profile_from_trace excludes all of its durations. Old ROCtracer can
        # omit its tail while fully recording every scored step. Allow only
        # an exact nonempty prefix there, never holes in the scored window.
        tail_guard = step == max(source_steps) and 0 < len(rows) < len(source)
        if {_stream(row) for row in rows} != source_streams:
            raise ValueError("Auxiliary stream set changes between sampled steps")
        for stream in source_streams:
            serial = [row for row in rows if _stream(row) == stream]
            indexes = [index for index, row in enumerate(source) if _stream(row) == stream]
            if tail_guard:
                indexes = indexes[: len(serial)]
            mapping = [(row[2]["name"], row[2]["m"]) if row[2] else None for row in serial]
            if [_signature(row) for row in serial] != [expected[index] for index in indexes] or mapping != [
                expected_mapping[index] for index in indexes
            ]:
                raise ValueError("Auxiliary forward structure changes between sampled steps")
        if tail_guard:
            partial_guards["template"].append(step)
    layer_order = [layer for row in source if (layer := _layer(row[2])) is not None]
    for stream in source_streams:
        serial_layers = [layer for row in source if _stream(row) == stream and (layer := _layer(row[2])) is not None]
        if serial_layers != sorted(serial_layers):
            raise ValueError("Auxiliary template does not follow decoder layer order")
    expected_layers = {
        index
        for region in template.get("regions", {}).values()
        if not any(part in region["name"].split(".") for part in ("visual", "vision", "mtp"))
        and (index := _layer(region)) is not None
    }
    if expected_layers and set(layer_order) != expected_layers:
        raise ValueError("Auxiliary template does not cover every decoder layer in the runtime model")
    # Repeated serial layers are distinguishable by their position in the
    # complete forward. Equal signatures on different modules within one
    # layer have no reliable identity. Keep every affected invocation fixed rather than
    # fabricating a module assignment or discarding the rest of the profile.
    # Their events still participate in complete sequence and overlap checks.
    seen: dict[tuple[int | None, str], list[str]] = defaultdict(list)
    ambiguous_regions: set[str] = set()
    ambiguous_signatures = []
    for row in source:
        if row[2] is None:
            continue
        key = (_layer(row[2]), _signature(row))
        name = row[2]["name"]
        seen[key].append(name)
    for (layer, signature), names in seen.items():
        if len(set(names)) > 1:
            ambiguous_regions.update(names)
            ambiguous_signatures.append({"layer": layer, "kernel": signature, "candidate_regions": sorted(set(names))})
    opaque_regions = {
        row[2]["name"]
        for row in template["attributed"]
        if row[2] is not None and is_opaque_compiled_kernel(_signature(row))
    }

    replacements: dict[int, AttributedKernel] = {}
    evidence = []
    guard_evidence = None
    # Runtime may put routed experts on a separate stream. Accept only a
    # disjoint signature partition, with every stream's complete subsequence
    # identical to the auxiliary template. Never use relative start times to
    # interleave independent streams or resolve same-name kernels.
    signature_streams: dict[str, set[TraceStream]] = defaultdict(set)
    for row in target_steps[sorted(target_steps)[1]]:
        signature_streams[_signature(row)].add(_stream(row))
    if any(len(streams) != 1 for streams in signature_streams.values()):
        raise ValueError("Kernel signatures shared by graph streams cannot be attributed unambiguously")
    partition = {name: next(iter(streams)) for name, streams in signature_streams.items()}
    multi_stream = len(set(partition.values())) > 1
    if multi_stream and set(partition) != set(expected):
        raise ValueError("Graph stream signature partition differs from the auxiliary template")
    stream_positions = {
        stream: [index for index, name in enumerate(expected) if partition.get(name) == stream]
        for stream in set(partition.values())
    }
    for step, rows in sorted(target_steps.items()):
        if {_stream(row) for row in rows} != set(stream_positions):
            raise ValueError("Graph stream structure mismatch: stream set changes between steps")
        actual = [_signature(row) for row in rows]
        tail_guard = step == max(target_steps) and 0 < len(rows) < len(source)
        positions = list(range(len(rows)))
        if multi_stream:
            if {_stream(row) for row in rows} != set(stream_positions) or any(
                partition.get(_signature(row)) != _stream(row) for row in rows
            ):
                raise ValueError("Graph stream signature partition changes between steps")
            indexed_rows: list[tuple[int, AttributedKernel]] = []
            for stream, indexes in stream_positions.items():
                serial = [row for row in rows if _stream(row) == stream]
                wanted = indexes[: len(serial)] if tail_guard else indexes
                if [_signature(row) for row in serial] != [expected[index] for index in wanted]:
                    raise ValueError(f"Graph stream structure mismatch at step {step}, stream {stream}")
                indexed_rows.extend(zip(wanted, serial, strict=True))
            indexed_rows.sort(key=lambda item: item[0])
            positions = [index for index, row in indexed_rows]
            rows = [row for index, row in indexed_rows]
            actual = [_signature(row) for row in rows]
        elif actual != (expected[: len(rows)] if tail_guard else expected):
            first = next(
                (i for i, (a, b) in enumerate(zip(actual, expected, strict=False)) if a != b),
                min(len(actual), len(expected)),
            )
            raise ValueError(
                f"Graph structure mismatch at step {step}, index {first}: "
                f"graph={actual[first : first + 2]}, template={expected[first : first + 2]}; "
                f"counts {len(actual)} !=/vs {len(expected)}"
            )
        if tail_guard:
            # A signature prefix alone cannot distinguish a missing head in
            # repeated layers. The GPU endpoint must be independently anchored
            # by complete ordinary runtime launches before this forward.
            guard_evidence = _guard_start_evidence(graph, target_steps)
            partial_guards["graph"].append(step)
        forward = rows[0][0]["roofline_forward"]
        if forward.get("template") or forward["mode"] == "NONE":
            raise ValueError("Structural target must execute deployment graph mode")
        for field in ("input_tokens", "batch_descriptor", "mode"):
            if forward[field] != reference_forward[field]:
                raise ValueError(f"Graph/template forward {field} differs")
        if not any(row[3] and "GraphLaunch" in row[3].get("name", "") for row in rows):
            raise ValueError("Forward is marked for graphs but no replay was recorded")
        invocation_ids: dict[tuple[str, Any], int] = {}
        for index, target in zip(positions, rows, strict=True):
            reference = source[index]
            # Guard durations never participate in scoring; a partial graph
            # guard has a verified start boundary, not verified module names.
            region = None if tail_guard else reference[2]
            if region is not None and region["name"] in ambiguous_regions | opaque_regions:
                # Fix the entire module invocation, including other stages
                # with unique signatures; partial scaling would mix scopes.
                region = None
            if region is not None:
                region = dict(region)
                original_call = (region["name"], region.get("invocation"))
                call = invocation_ids.setdefault(original_call, len(invocation_ids))
                region["invocation"] = f"graph:{step}:{call}"
            replacements[id(target[0])] = (target[0], target[1], region, target[3])
            if step == sorted(target_steps)[1]:
                evidence.append({"position": index, "kernel": _signature(target), "region": region})
    report = {
        "method": "ordered_forward_structure",
        "steps": len(target_steps),
        "scored_steps": sorted(target_steps)[1:-1],
        "partial_guard_steps": partial_guards,
        "guard_start_evidence": guard_evidence,
        "structural_overlap_evidence": overlap_evidence,
        "ambiguous_regions_retained_as_fixed": sorted(ambiguous_regions),
        "ambiguous_signature_evidence": ambiguous_signatures,
        "opaque_compiled_kernels": graph.get("opaque_compiled_kernels", {}),
        "opaque_regions_retained_as_fixed": sorted(opaque_regions),
        "stream_signature_partition": {name: list(stream) for name, stream in partition.items()}
        if multi_stream
        else None,
        "structural_kernels_per_forward": len(expected),
        "layers": sorted(set(layer_order)),
        "auxiliary_timings_used": False,
        "forwards": [target_steps[step][0][0]["roofline_forward"] for step in sorted(target_steps)],
        "reference": evidence,
    }
    # Keep nonstructural events and all device intervals for overlap detection.
    return [replacements.get(id(row[0]), row) for row in graph["attributed"]], report
