#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Managed, source-only LLM analysis of native KV execution evidence."""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from quark.experimental.torch.quant_perf import config
from quark.experimental.torch.quant_perf.llm.audit import append_llm_call
from quark.experimental.torch.quant_perf.llm.client import direct_api_call
from quark.experimental.torch.quant_perf.llm.usage import Invocation
from quark.experimental.torch.roofline.kv_cache import document_id, evaluate_analysis, number

_SOURCE_SUFFIXES = {
    ".py",
    ".c",
    ".cpp",
    ".cc",
    ".cu",
    ".hip",
    ".h",
    ".hpp",
    ".ttir",
    ".ttgir",
    ".amdgcn",
    ".s",
    ".S",
    ".asm",
    ".ptx",
    ".ll",
    ".json",
}
_PER_CALL_WORKLOAD_FIELDS = {
    "decode_step",
    "min_sequence_length",
    "max_sequence_length",
    "total_sequence_length",
}


def parse_analysis_answer(answer: str) -> dict[str, Any]:
    """Accept one JSON object, including a single fenced JSON response."""
    fenced = re.findall(r"```(?:json)?\s*\n(.*?)\n```", answer, flags=re.DOTALL)
    if len(fenced) > 1:
        raise ValueError("KV analysis returned multiple JSON artifacts")
    if "```" in answer and not fenced:
        raise ValueError("JSON response is incomplete; return compact JSON with shared evidence and no prose")
    value = json.loads(fenced[0] if fenced else answer)
    if not isinstance(value, dict):
        raise ValueError("KV analysis requires a JSON object")
    return value


def render_packet(packet: dict[str, Any]) -> str:
    """Present source text and a compact index of the lossless native calls."""
    metadata = {key: value for key, value in packet.items() if key != "sources"}
    source_catalog: dict[str, Any] = {}
    for source in packet.get("source_catalog", []):
        path = Path(source)
        directory = source_catalog
        for part in path.parts[:-1]:
            directory = directory.setdefault(part, {})
        directory.setdefault(".", []).append(path.name)
    if source_catalog:
        metadata["source_catalog"] = source_catalog
    if packet.get("schema_version") == 2:
        index: dict[str, dict[str, Any]] = {}
        for event in packet["events"]:
            context = [
                {**scope, "info": {key: value for key, value in scope["info"].items() if key != "invocation"}}
                for scope in event["contexts"]
                if scope["kind"] != "quark_roofline_workload"
            ]
            header = {
                "kernel": event["kernel"],
                "geometry": event["geometry"],
                "workload": {
                    key: value
                    for key, value in event["workload"].items()
                    if key not in _PER_CALL_WORKLOAD_FIELDS and key != "sequence_lengths"
                },
                "per_call_workload_fields": sorted(
                    key
                    for key, value in event["workload"].items()
                    if key in _PER_CALL_WORKLOAD_FIELDS
                    and isinstance(value, int | float)
                    and not isinstance(value, bool)
                ),
                "contexts": context,
                "launch_name": event["launch_name"],
                "overlapping": event["timeline_weight"] == 0,
            }
            group = index.setdefault(document_id(header), {**header, "calls_by_step": {}})
            calls = group["calls_by_step"].setdefault(str(event["step"]), [])
            calls.append(
                [
                    event["call_ordinal"],
                    event["stream_call_ordinal"],
                    event["sequence_index"],
                    event["stream_sequence_index"],
                ]
            )
        metadata["events"] = list(index.values())
        metadata["event_index_columns"] = [
            "call_ordinal",
            "stream_call_ordinal",
            "sequence_index",
            "stream_sequence_index",
        ]
        metadata["event_index_policy"] = (
            "Display index only; every native call and its duration remain separate in packet.json. "
            "Select calls by exact kernel, steps, ordinals and optional geometry; durations are not analysis inputs."
        )
    sections = [json.dumps(metadata, separators=(",", ":"))]
    sections.extend(
        f"\n<source path={json.dumps(path)}>\n{text}\n</source>" for path, text in packet["sources"].items()
    )
    return "\n".join(sections)


def _source_file(path: Path) -> bool:
    return (
        path.is_file()
        and path.suffix in _SOURCE_SUFFIXES
        and not any(
            word in path.name
            for word in (
                ".trace.",
                ".annotations.",
                "prediction",
                "analysis",
                "results",
                "report",
                "unprofiled",
                "benchmark",
                "metrics",
                "timings",
                "measurement",
            )
        )
    )


def trace_packet(request: dict[str, Any]) -> dict[str, Any]:
    """Extract native interior decode events without attention-name rules.

    Preserve each call's duration, stream order and annotation context.
    Source-backed workload mapping must precede any timing aggregation.
    """
    path = Path(request["native_trace_path"])
    rank = request.get("rank", 0)
    document = json.loads(path.read_text())
    raw = document["traceEvents"]
    spans = []
    contexts = []
    annotation_path = path.with_name(f"rank{rank}.annotations.json")
    annotations = json.loads(annotation_path.read_text())
    for span in annotations:
        if span["name"].startswith("quark_roofline_"):
            payload = span["name"].split(":", 1)[1]
            info = json.loads(payload if payload.startswith("{") else base64.urlsafe_b64decode(payload))
            scope = {
                **info,
                "tid": span["tid"],
                "start": (span["start_ns"] - document["baseTimeNanoseconds"]) / 1000,
                "end": (span["end_ns"] - document["baseTimeNanoseconds"]) / 1000,
            }
            if span["name"].startswith("quark_roofline_step:"):
                spans.append(scope)
            else:
                contexts.append({"kind": span["name"].split(":", 1)[0], "info": info, "scope": scope})
    launches = {
        row["args"]["correlation"]: row
        for row in raw
        if row.get("cat") in ("hip_runtime", "cuda_runtime") and "correlation" in row.get("args", {})
    }
    contexts_by_thread = defaultdict(list)
    launches_by_thread = defaultdict(list)
    for context in contexts:
        contexts_by_thread[context["scope"]["tid"]].append(context)
    for launch in launches.values():
        launches_by_thread[launch["tid"]].append(launch)
    launch_contexts = {}
    for tid, thread_launches in launches_by_thread.items():
        scopes = sorted(contexts_by_thread[tid], key=lambda item: item["scope"]["start"])
        position = 0
        active_scopes: list[dict[str, Any]] = []
        for launch in sorted(thread_launches, key=lambda item: item["ts"]):
            active_scopes = [scope for scope in active_scopes if scope["scope"]["end"] >= launch["ts"]]
            while position < len(scopes) and scopes[position]["scope"]["start"] <= launch["ts"]:
                scope = scopes[position]
                if scope["scope"]["end"] >= launch["ts"]:
                    active_scopes.append(scope)
                position += 1
            launch_contexts[id(launch)] = [{"kind": scope["kind"], "info": scope["info"]} for scope in active_scopes]
    steps: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in raw:
        if row.get("cat") != "kernel" or row.get("dur", 0) <= 0:
            continue
        launch = launches.get(row.get("args", {}).get("correlation"))
        if launch is None:
            continue
        parents = [
            span for span in spans if span["tid"] == launch["tid"] and span["start"] <= launch["ts"] <= span["end"]
        ]
        if len(parents) > 1:
            raise ValueError("Ambiguous native decode attribution")
        if parents:
            steps[parents[0]["step"]].append(row)
    available = sorted(steps)
    selected = request.get("scored_steps", available[1:-1])
    if len(available) < 4 or not selected or selected != available[1:-1]:
        raise ValueError("KV analysis requires complete interior decode steps")
    selected_info = {span["step"]: span for span in spans if span["step"] in selected}
    batch = request["scenario"]["batch_size"]
    if any(not selected_info[step].get("decode") or selected_info[step]["tokens"] != batch for step in selected):
        raise ValueError("KV analysis requires a constant native decode batch")
    begin = min(row["ts"] for row in steps[selected[0]])
    end = min(row["ts"] for row in steps[available[-1]])
    baseline = number(request["baseline_time_s"], positive=True)
    factor = baseline / ((end - begin) * 1e-6)
    overlapping: set[int] = set()
    active: list[dict[str, Any]] = []
    device = sorted(
        (row for row in raw if row.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and row.get("dur", 0) > 0),
        key=lambda row: row["ts"],
    )
    for row in device:
        active = [other for other in active if other["ts"] + other["dur"] > row["ts"] + 0.1]
        for other in active:
            overlapping.update((id(row), id(other)))
        active.append(row)
    events: list[dict[str, Any]] = []
    for step in selected:
        ordinals: dict[str, int] = defaultdict(int)
        stream_ordinals: dict[str, int] = defaultdict(int)
        stream_sequences: dict[str, int] = defaultdict(int)
        for sequence_index, row in enumerate(sorted(steps[step], key=lambda row: row["ts"])):
            if row["ts"] < begin or row["ts"] + row["dur"] > end:
                raise ValueError("Native kernel crosses the selected decode window")
            ordinal = ordinals[row["name"]]
            ordinals[row["name"]] += 1
            supplied = request.get("event_workloads", {}).get(f"{step}/{row['name']}/{ordinal}")
            if supplied is not None and not isinstance(supplied, dict):
                raise ValueError("Prepared KV workload must be a field dictionary")
            launch = launches[row["args"]["correlation"]]
            native_contexts = launch_contexts[id(launch)]
            recorded = [scope["info"] for scope in native_contexts if scope["kind"] == "quark_roofline_workload"]
            if len(recorded) > 1:
                raise ValueError("Ambiguous native workload attribution")
            workload = {"batch_size": batch, "decode_step": step, **(recorded[0] if recorded else {})}
            if any(key in (supplied or {}) and supplied[key] != value for key, value in workload.items()):
                raise ValueError("Prepared KV workload conflicts with native batch/step")
            workload.update(supplied or {})
            geometry = {key: row.get("args", {}).get(key) for key in ("device", "grid", "block", "stream")}
            stream = document_id([geometry["device"], geometry["stream"]])
            stream_kernel = document_id([stream, row["name"]])
            weight = 0.0 if id(row) in overlapping else factor
            events.append(
                {
                    "id": f"event_{len(events)}",
                    "kernel": row["name"],
                    "calls": 1,
                    "time_s": row["dur"] * 1e-6,
                    "timeline_weight": weight,
                    "geometry": geometry,
                    "workload": workload,
                    "step": step,
                    "call_ordinal": ordinal,
                    "stream_call_ordinal": stream_ordinals[stream_kernel],
                    "sequence_index": sequence_index,
                    "stream_sequence_index": stream_sequences[stream],
                    "launch_name": launch.get("name", ""),
                    "launch_correlation": row["args"]["correlation"],
                    "contexts": native_contexts,
                }
            )
            stream_ordinals[stream_kernel] += 1
            stream_sequences[stream] += 1
    return {
        "schema_version": 2,
        "event_policy": "individual_calls",
        "profile_id": request.get("profile_id", ""),
        "native_trace_path": str(path.resolve()),
        "native_trace_id": document_id(document),
        "native_annotations_path": str(annotation_path.resolve()),
        "native_annotations_id": document_id(annotations),
        "scenario": request["scenario"],
        "runtime": request["runtime"],
        "scored_steps": selected,
        "target_kv_dtype": request.get("target_kv_dtype", "fp8"),
        "target_runtime": request.get("target_runtime", {}),
        "baseline_time_s": baseline,
        "events": events,
        "rates": request["rates"],
        "rate_scope": request.get("rate_scope", "entire_gpu"),
        "required_cost_rates": request.get("required_cost_rates", {}),
        "quant_config_patterns": request.get("quant_config_patterns", []),
        "workload_constants": request.get("workload_constants", {}),
        "sources": {},
        "overlap_policy": "Native overlapping calls have zero window attribution; their raw costs are still reported. Target overlap/scheduling is assumed unchanged.",
    }


def analyze_request(
    request: dict[str, Any],
    output_dir: str | Path,
    *,
    call: Any = None,
    session_dir: str | Path | None = None,
    previous_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run the bounded source-analysis task and persist its evidence and prediction.

    :param request: Native trace, workload, source catalog and hardware capacities.
    :param output_dir: Session-local artifact directory.
    :param call: Optional model-call dependency for offline verification.
    :param session_dir: Parent Quant-Perf session for usage accounting.
    :param previous_analysis: Optional source-only candidate to recheck and repair.
    :return: Validated source-derived prediction.
    """
    directory = Path(output_dir)
    usage_dir = Path(session_dir) if session_dir else directory
    directory.mkdir(parents=True, exist_ok=True)
    packet = trace_packet(request)
    catalog = {str(Path(path).resolve()) for path in request.get("source_paths", []) if _source_file(Path(path))}
    for root in request.get("source_roots", []):
        catalog.update(str(path.resolve()) for path in Path(root).rglob("*") if _source_file(path))
    if not catalog:
        raise ValueError("KV analysis requires framework/kernel source evidence")
    packet["source_catalog"] = sorted(catalog)
    for source in request.get("initial_sources", request.get("source_paths", [])):
        source = str(Path(source).resolve())
        if source not in catalog:
            raise ValueError("Initial KV source is outside the source catalog")
        packet["sources"][source] = Path(source).read_text()
    instruction = Path(__file__).parents[1] / "agent-instructions" / "KV_CACHE_ANALYSIS.md"
    system = instruction.read_text()
    packet["instruction_id"] = document_id(system)
    (directory / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    model = config.codegen_model()
    prediction = None
    if previous_analysis is not None:
        try:
            prediction = evaluate_analysis(previous_analysis, packet)
        except (ValueError, KeyError, TypeError) as exc:
            packet["validation_feedback"] = str(exc)
            packet["previous_analysis"] = previous_analysis
        else:
            (directory / "packet.json").write_text(json.dumps(packet, indent=2) + "\n")
            (directory / "analysis.json").write_text(json.dumps(previous_analysis, indent=2) + "\n")
            (directory / "prediction.json").write_text(json.dumps(prediction, indent=2) + "\n")
            return prediction
    for turn in range(4):
        prompt = render_packet(packet)
        (directory / "packet.json").write_text(json.dumps(packet, indent=2) + "\n")
        (directory / f"prompt_{turn}.txt").write_text(prompt + "\n")
        usage = Invocation(
            usage_dir, stage="roofline_kv_cache", call_type="source_analysis", source="kv_cache_analysis", model=model
        )
        try:
            answer = (call or direct_api_call)(
                tag=f"kv_cache_analysis_{document_id(request)[:12]}_{turn}",
                system=system,
                user=prompt,
                model=model,
                max_tokens=32768,
                round_id=turn,
                usage=usage,
            )
        finally:
            if not usage.finished:
                usage.finish("unknown", complete=False)
        (directory / f"response_{turn}.txt").write_text(answer)
        append_llm_call(
            usage_dir,
            call_type="kv_cache_source_analysis",
            model=model,
            round_id=turn,
            prompt=system + prompt,
            output=answer,
            outcome="returned",
            invocation_id=usage.invocation_id,
        )
        if not answer.strip():
            reason = "LLM source analysis returned no content; verify the configured gateway and model"
            (directory / "failure.json").write_text(json.dumps({"status": "failed", "reason": reason}, indent=2) + "\n")
            raise ValueError(reason)
        try:
            analysis = parse_analysis_answer(answer)
        except (ValueError, TypeError) as exc:
            packet["validation_feedback"] = f"Return exactly one complete JSON object: {exc}"
            continue
        if analysis.get("status") == "complete":
            (directory / f"analysis_{turn}.json").write_text(json.dumps(analysis, indent=2) + "\n")
            try:
                prediction = evaluate_analysis(analysis, packet)
            except (ValueError, KeyError, TypeError) as exc:
                packet["validation_feedback"] = str(exc)
                packet["previous_analysis"] = analysis
                continue
            break
        if analysis.get("status") != "need_sources":
            raise ValueError(f"Unsupported KV analysis: {analysis.get('reason', analysis.get('status'))}")
        paths = analysis.get("paths")
        if not isinstance(paths, list) or not paths:
            raise ValueError("KV source request is empty")
        for source in paths:
            if source not in catalog:
                raise ValueError("KV task requested a file outside its source catalog")
            packet["sources"][source] = Path(source).read_text()
    (directory / "packet.json").write_text(json.dumps(packet, indent=2) + "\n")
    if prediction is None:
        reason = packet.get("validation_feedback", "KV analysis exhausted source requests")
        (directory / "failure.json").write_text(json.dumps({"status": "failed", "reason": reason}, indent=2) + "\n")
        raise ValueError(f"KV analysis failed validation after four calls: {reason}")
    (directory / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    (directory / "prediction.json").write_text(json.dumps(prediction, indent=2) + "\n")
    return prediction


def validate_saved_kv_analysis(directory: str | Path) -> dict[str, Any]:
    """Recheck native trace, source evidence and task instructions before reuse."""
    directory = Path(directory)
    packet = json.loads((directory / "packet.json").read_text())
    instruction = Path(__file__).parents[1] / "agent-instructions" / "KV_CACHE_ANALYSIS.md"
    if packet.get("instruction_id") != document_id(instruction.read_text()):
        raise ValueError("KV source-analysis instructions changed")
    if document_id(json.loads(Path(packet["native_trace_path"]).read_text())) != packet["native_trace_id"]:
        raise ValueError("KV native trace changed")
    if document_id(json.loads(Path(packet["native_annotations_path"]).read_text())) != packet["native_annotations_id"]:
        raise ValueError("KV native attribution annotations changed")
    if any(Path(path).read_text() != text for path, text in packet["sources"].items()):
        raise ValueError("KV source evidence changed")
    return evaluate_analysis(json.loads((directory / "analysis.json").read_text()), packet)


def _profile_kv_analysis_request(profile: Any, options: dict[str, Any]) -> dict[str, Any]:
    """Build current workload and source facts independently of saved requests."""
    from dataclasses import asdict

    from quark.experimental.torch.mix_precision.utils import _KV_PROJ_PATTERNS
    from quark.experimental.torch.roofline.hardware import (
        HW_ACHIEVABLE_TFLOPS,
        HW_HBM_BW_GBPS,
        instruction_issue_rates,
    )

    source_roots = []
    for option, module_name in (("framework_repo", profile.runtime["framework"]), ("kernel_repo", "aiter")):
        root = options.get(option)
        if root:
            source_roots.append(root)
        else:
            module = importlib.util.find_spec(module_name)
            if module:
                source_roots.extend(module.submodule_search_locations or [])
    table = HW_ACHIEVABLE_TFLOPS[profile.scenario.gpu_type]
    request = {
        "source_roots": source_roots,
        "source_paths": [str(Path(__file__).parents[2] / "roofline" / "_vllm_profile.py")],
        "runtime": profile.runtime,
        "scenario": asdict(profile.scenario),
        "rates": {
            "hbm_bytes_per_s": HW_HBM_BW_GBPS[profile.scenario.gpu_type] * 1e9,
            **instruction_issue_rates(profile.runtime),
            **{name + "_flops_per_s": value * 1e12 for name, value in table.items()},
        },
        "target_kv_dtype": "fp8",
        "target_runtime": {"kv_cache_dtype": "fp8"},
        "quant_config_patterns": list(_KV_PROJ_PATTERNS),
        "native_trace_path": profile.trace_path,
        "profile_id": profile.artifact_id,
        "baseline_time_s": profile.total_time_s,
        "rank": profile.rank,
    }
    model_config = Path(options["model_path"]) / "config.json"
    if model_config.is_file():
        request["source_paths"].append(str(model_config))
    return request


def validate_profile_kv_analysis(profile: Any, *, options: dict[str, Any]) -> dict[str, Any]:
    """Reject saved rankings when their KV workload or runtime sources changed."""
    directory = Path(options["output_dir"])
    saved_request = json.loads((directory / "request.json").read_text())
    if document_id(saved_request) != document_id(_profile_kv_analysis_request(profile, options)):
        raise ValueError("KV profile request changed; collect matching source-analysis evidence")
    return validate_saved_kv_analysis(directory)


def analyze_profile_kv_cache(profile: Any, *, options: dict[str, Any]) -> dict[str, Any]:
    """Provide cache evidence once, after baseline collection and before scoring."""
    directory = Path(options["output_dir"])
    prepared = directory / "request.json"
    request = _profile_kv_analysis_request(profile, options)
    fingerprint = document_id(request)
    result_path = directory / "prediction.json"
    if result_path.is_file() and prepared.is_file():
        saved_request = json.loads(prepared.read_text())
        if document_id(saved_request) == fingerprint:
            prediction = validate_saved_kv_analysis(directory)
            if prediction["profile_id"] == profile.artifact_id:
                return prediction
    return analyze_request(request, directory, session_dir=options.get("session_dir"))


def run_kv_cache_analysis_command(argv: list[str]) -> int:
    """Replay the managed source-analysis stage on a saved native trace."""
    parser = argparse.ArgumentParser(prog="quark-quant-perf kv-cache-analysis")
    parser.add_argument("--request", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--previous-analysis", help="Recheck and repair a saved source-only candidate")
    args = parser.parse_args(argv)
    config.load_env()
    previous = json.loads(Path(args.previous_analysis).read_text()) if args.previous_analysis else None
    result = analyze_request(json.loads(Path(args.request).read_text()), args.output_dir, previous_analysis=previous)
    print(json.dumps({key: result[key] for key in ("status", "predicted_speedup", "predicted_time_s")}, indent=2))
    return 0
