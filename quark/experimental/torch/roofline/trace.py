#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Parse annotated Kineto traces without discarding module/shape provenance."""

from __future__ import annotations

import base64
import bisect
import json
import re
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from ._trace_types import AttributedKernel, TraceEvent
from .estimator import RooflineScenario
from .operators import OpDtypeInfo
from .profile import PerformanceProfile, ProfileGemm
from .structure import is_opaque_compiled_kernel

_GEMM_KERNEL = re.compile(
    r"gemm|matmul|scaled_mm|Cijk|wvSplitK|wvSpltK|gemv|^_mxfp8_linear_kernel(?:\.kd)?$", re.IGNORECASE
)
_NON_GEMM_KERNEL = re.compile(r"quant|dequant|sort|reduce|reduction|softmax|norm|attention|fmha", re.IGNORECASE)


def read_attributed_trace(trace_path: str | Path, rank: int = 0) -> dict[str, Any]:
    """Read device events and their step/module/forward provenance."""
    document = json.loads(Path(trace_path).read_text())
    events = document["traceEvents"]
    annotation_path = Path(trace_path).with_name(f"rank{rank}.annotations.json")
    if annotation_path.is_file():
        base_ns = document["baseTimeNanoseconds"]
        for span in json.loads(annotation_path.read_text()):
            events.append(
                {
                    "name": span["name"],
                    "cat": "user_annotation",
                    "tid": span["tid"],
                    "ts": (span["start_ns"] - base_ns) / 1000,
                    "dur": (span["end_ns"] - span["start_ns"]) / 1000,
                }
            )
    mapping_path = Path(trace_path).with_name(f"rank{rank}.mapping.json")
    mapping = json.loads(mapping_path.read_text()) if mapping_path.is_file() else {}
    region_metadata = mapping.get("regions", {})
    annotations: dict[Any, list[TraceEvent]] = defaultdict(list)
    steps = []
    ops = {}
    launches = {}
    runtime_events = []
    kernels = []
    device_events = []
    opaque_compiled_kernels: dict[str, int] = defaultdict(int)
    for event in events:
        name = event.get("name", "")
        args = event.get("args", {})
        if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and event.get("dur", 0) > 0:
            device_events.append(event)
        if name.startswith("quark_roofline_") and event.get("dur", 0) > 0:
            payload = name.split(":", 1)[1]
            event = {
                **event,
                "info": json.loads(payload if payload.startswith("{") else base64.urlsafe_b64decode(payload)),
            }
            if "region" in event["info"]:
                info = event["info"]
                event["info"] = {**region_metadata[info["region"]], **info}
            annotations[event.get("tid")].append(event)
            if name.startswith("quark_roofline_step:"):
                steps.append(event)
        elif event.get("cat") == "cpu_op" and "External id" in args:
            ops[args["External id"]] = event
        elif event.get("cat") in ("cuda_runtime", "hip_runtime"):
            if "correlation" in args:
                launches[args["correlation"]] = event
            runtime_events.append(event)
        elif event.get("cat") == "kernel" and event.get("dur", 0) > 0:
            kernels.append(event)
            if is_opaque_compiled_kernel(name):
                opaque_compiled_kernels[name] += 1
    starts = {}
    for tid, values in annotations.items():
        values.sort(key=lambda item: item["ts"])
        starts[tid] = [item["ts"] for item in values]

    def parents(cpu: TraceEvent | None) -> tuple[TraceEvent | None, TraceEvent | None, TraceEvent | None]:
        if cpu is None:
            return None, None, None
        tid, timestamp = cpu.get("tid"), cpu["ts"]
        values = annotations.get(tid, [])
        step: TraceEvent | None = None
        region: TraceEvent | None = None
        forward: TraceEvent | None = None
        index = bisect.bisect_right(starts.get(tid, []), timestamp) - 1
        while index >= 0:
            entry = values[index]
            if entry["ts"] <= timestamp <= entry["ts"] + entry["dur"]:
                if entry["name"].startswith("quark_roofline_step:"):
                    step = entry["info"]
                    break
                if entry["name"].startswith("quark_roofline_forward:"):
                    forward = entry["info"]
                elif region is None and entry["name"].startswith("quark_roofline_gemm:"):
                    region = entry["info"]
            index -= 1
        return step, region, forward

    forward_invocations = defaultdict(list)
    pre_forward_runtime = {}
    step_starts = {step["info"]["step"]: step["ts"] for step in steps}
    for values in annotations.values():
        for entry in values:
            if entry["name"].startswith("quark_roofline_forward:"):
                step, _, _ = parents(entry)
                if step is None:
                    raise ValueError("Forward annotation has no enclosing sampled step")
                forward_invocations[step["step"]].append(entry["info"])
                pre_forward_runtime[step["step"]] = sorted(
                    (
                        event
                        for event in runtime_events
                        if event.get("tid") == entry.get("tid")
                        and step_starts[step["step"]] <= event["ts"] < entry["ts"]
                    ),
                    key=lambda event: event["ts"],
                )

    attributed: list[AttributedKernel] = []
    by_step = defaultdict(list)
    for event in kernels:
        args = event.get("args", {})
        # A custom op's external ID can begin outside a nested GEMM region.
        # The launch timestamp identifies the actual innermost invocation.
        cpu = launches.get(args.get("correlation"))
        if cpu is None:
            cpu = ops.get(args.get("External id"))
        step, region, forward = parents(cpu)
        if forward is not None:
            event["roofline_forward"] = forward
        if step is None:
            continue
        by_step[step["step"]].append(event)
        attributed.append((event, step, region, cpu))
    return {
        "attributed": attributed,
        "steps": steps,
        "by_step": by_step,
        "device_events": device_events,
        "regions": region_metadata,
        "forward_invocations": dict(forward_invocations),
        "opaque_compiled_kernels": dict(opaque_compiled_kernels),
        "pre_forward_runtime": pre_forward_runtime,
    }


def profile_from_trace(
    trace_path: str | Path,
    *,
    scenario: RooflineScenario,
    checkpoint_fingerprint: str,
    runtime: dict[str, Any],
    rank: int = 0,
) -> PerformanceProfile:
    """Extract complete interior decode steps with exclusive GEMM attribution.

    :param trace_path: Trace collected with the internal roofline worker.
    :param scenario: Exact collection workload.
    :param checkpoint_fingerprint: Identity of the original checkpoint.
    :param runtime: Effective deployment configuration and version information.
    :param rank: Tensor parallel rank represented by this trace.
    :return: Profile whose residual includes all unscaled work and idle gaps.
    """
    trace = read_attributed_trace(trace_path, rank)
    attributed, steps = trace["attributed"], trace["steps"]
    by_step, device_events = trace["by_step"], trace["device_events"]
    graph_launches = [row for row in attributed if row[3] and "GraphLaunch" in row[3].get("name", "")]
    ambiguous_regions = []
    if graph_launches:
        from .structure import match_graph_structure

        template_path = Path(trace_path).parent / "template" / Path(trace_path).name
        if not template_path.is_file():
            raise ValueError("Graph replay requires a corresponding structural template trace")
        attributed, match_report = match_graph_structure(trace, read_attributed_trace(template_path, rank))
        ambiguous_regions = match_report["ambiguous_regions_retained_as_fixed"]
        Path(trace_path).with_name(f"rank{rank}.structural_match.json").write_text(
            json.dumps(match_report, indent=2) + "\n"
        )
    elif runtime.get("collector_version", 0) >= 2 and not runtime.get("engine_options", {}).get("enforce_eager", False):
        raise ValueError("Deployment graph profile requested but no graph replay was observed")
    step_infos = {step["info"]["step"]: step["info"] for step in steps}
    available = sorted(by_step)
    if len(available) < 4:
        raise ValueError(f"Need at least four complete annotated decode steps: {trace_path}")
    selected = available[1:-1]
    if any(not step_infos[index]["decode"] or step_infos[index]["tokens"] != scenario.batch_size for index in selected):
        raise ValueError("Profile contains mixed phases or a different decode batch")
    begin = min(event["ts"] for event in by_step[selected[0]])
    end = min(event["ts"] for event in by_step[available[-1]])
    token_count = sum(step_infos[index]["tokens"] for index in selected)

    # Any cross-stream overlap involving an accelerated event would invalidate
    # simple subtraction. Keep that event fixed, and explicitly report it.
    sorted_kernels = sorted(device_events, key=lambda event: event["ts"])
    overlapping = set()
    active: list[TraceEvent] = []
    for event in sorted_kernels:
        active = [other for other in active if other["ts"] + other["dur"] > event["ts"] + 0.1]
        for other in active:
            overlapping.add(id(event))
            overlapping.add(id(other))
        active.append(event)
    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    compute_by_group: dict[tuple[str, int], dict[str, Any]] = {}
    mixed_groups = set()
    overlap_time = 0.0
    unmapped_gemm_time = 0.0
    mixed_compute_time = 0.0
    refined_regions = set()
    overlapping_invocations = set()
    opaque_invocations = {
        (region["name"], region.get("invocation", step["step"]))
        for event, step, region, cpu in attributed
        if region is not None and step["step"] in selected and is_opaque_compiled_kernel(event["name"])
    }
    opaque_time = 0.0
    isolated_candidates = []
    for event, step, region, cpu in attributed:
        if step["step"] not in selected:
            continue
        name = event["name"]
        if is_opaque_compiled_kernel(name):
            opaque_time += event["dur"] * 1e-6
            continue
        is_gemm = (_GEMM_KERNEL.search(name) and not _NON_GEMM_KERNEL.search(name)) or (
            cpu is not None and cpu.get("name") in ("aten::mm", "aten::addmm", "aten::_scaled_mm")
        )
        if (
            region is not None
            and region["moe"]
            and (
                name.startswith("fused_moe_kernel")
                or re.search(r"fmoe.*stage[12]", name, re.IGNORECASE)
                # AITER's one-stage gated MoE includes both GEMMs and SiLU.
                # Sorting/quantization launches in the same span stay fixed.
                or re.search(r"(?:^|::)fmoe_(?:bf16|fp16)_.*_1tg_", name, re.IGNORECASE)
                # AITER FlyDSL MXFP4 uses separately launched GEMM stages.
                or re.match(r"mfma_moe[12]_", name, re.IGNORECASE)
            )
        ):
            is_gemm = True
        if not is_gemm:
            continue
        if region is None:
            unmapped_gemm_time += event["dur"] * 1e-6
            continue
        if event["ts"] < begin or event["ts"] + event["dur"] > end:
            raise ValueError("Kernel crosses selected profile window")
        source = OpDtypeInfo(**region["source_dtype"])
        if region["moe"] and re.match(r"^gemm[12]_a16w4_port(?:_|\.)", name):
            # AITER can select this path for a declared W4A4 scheme at small M.
            # Weights stay packed in HBM but are upconverted for BF16 MFMA.
            source = replace(source, input_compute_bpe=2.0, weight_compute_bpe=2.0, input_dtype="bf16")
            refined_regions.add(region["name"])
        region = {**region, "source_dtype": asdict(source)}
        key = (region["name"], region["m"])
        invocation = region.get("invocation", step["step"])
        if (region["name"], invocation) in opaque_invocations:
            unmapped_gemm_time += event["dur"] * 1e-6
            continue
        if compute_by_group.setdefault(key, region["source_dtype"]) != region["source_dtype"]:
            mixed_groups.add(key)
        # Overlapping stages still carry precision evidence for their group.
        if id(event) in overlapping:
            overlap_time += event["dur"] * 1e-6
            overlapping_invocations.add((key, invocation))
            continue
        isolated_candidates.append((key, invocation, region, event))
    for key, invocation, region, event in isolated_candidates:
        # MoE and split-K linears can launch multiple GEMM stages. Scaling a
        # remaining stage using the whole invocation's theoretical work would
        # mix different measured/reference scopes. Keep the entire affected
        # invocation fixed until per-stage geometry is available.
        if (key, invocation) in overlapping_invocations:
            overlap_time += event["dur"] * 1e-6
            continue
        row = grouped.setdefault(key, {"info": region, "time": 0.0, "instances": set(), "kernels": set()})
        row["time"] += event["dur"] * 1e-6
        row["instances"].add(invocation)
        row["kernels"].add(event["name"])
    rows = []
    for (name, m), item in sorted(grouped.items()):
        if (name, m) in mixed_groups:
            # The aggregate MoE work model cannot give each differently typed
            # stage a full 6MNK workload. Keep the whole group fixed instead.
            mixed_compute_time += item["time"]
            continue
        info = item["info"]
        n, k = info["n"], info["k"]
        calls = len(item["instances"])
        if info["moe"]:
            topk, experts = info["topk"], info["experts"]
            active_experts = experts * (1 - ((experts - topk) / experts) ** m)
            flops = 6.0 * m * n * k * topk
            weights = 3.0 * active_experts * n * k
            inputs = outputs = float(m * k)
        else:
            flops = 2.0 * m * n * k
            weights, inputs, outputs = float(n * k), float(m * k), float(m * n)
        rows.append(
            ProfileGemm(
                f"{name}@M{m}",
                tuple(info["module_names"]),
                OpDtypeInfo(**info["source_dtype"]),
                item["time"],
                flops * calls,
                weights * calls,
                inputs * calls,
                outputs * calls,
                calls,
                (m, n, k),
                " | ".join(sorted(item["kernels"])),
            )
        )
    if not rows:
        raise ValueError(
            "Profile contains no mapped GEMMs after conservative attribution: "
            f"ambiguous module regions={len(ambiguous_regions)}, "
            f"unmapped GEMM time={unmapped_gemm_time:.9g} s, "
            f"overlapping GEMM time={overlap_time:.9g} s, "
            f"opaque compiled time={opaque_time:.9g} s. "
            "Use op_roofline when the deployment trace has insufficient attribution."
        )
    return PerformanceProfile(
        scenario,
        checkpoint_fingerprint,
        runtime,
        "decode",
        (end - begin) * 1e-6,
        token_count,
        tuple(rows),
        rank,
        str(Path(trace_path).resolve()),
        (
            ("CUDA Graph" if graph_launches else "Eager")
            + " device timeline, interior steady decode steps; not end-to-end serving throughput",
            "MoE GEMM regions use aggregate ideal work and expected distinct experts; routing kernels remain fixed",
            f"Unmapped GEMM time retained as fixed: {unmapped_gemm_time:.9g} s",
            f"Ambiguous module regions retained entirely as fixed: {len(ambiguous_regions)}",
            f"Opaque compiler-generated kernel time retained as fixed: {opaque_time:.9g} s",
            f"Overlapping GEMM time retained as fixed: {overlap_time:.9g} s",
            "Overlap fixes entire GEMM invocations, including all stages of an affected MoE invocation",
            f"Mixed-compute GEMM regions retained as fixed: {mixed_compute_time:.9g} s",
            f"Regions with kernel-derived BF16 compute precision: {len(refined_regions)}",
        ),
    )
