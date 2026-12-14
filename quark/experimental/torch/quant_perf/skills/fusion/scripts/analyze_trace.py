#!/usr/bin/env python3
#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Summarize a PyTorch Chrome trace and list repeated adjacent kernel sequences."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

GPU_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-csv", type=Path)
    parser.add_argument("--output-md", type=Path)
    parser.add_argument("--min-occurrences", type=int, default=4)
    parser.add_argument("--small-kernel-us", type=float, default=20.0)
    parser.add_argument("--max-gap-us", type=float, default=5.0)
    parser.add_argument("--max-sequence-len", type=int, choices=(2, 3, 4), default=3)
    parser.add_argument("--top", type=int, default=50)
    return parser.parse_args()


def load_trace(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", errors="replace") as stream:
        payload = json.load(stream)
    if isinstance(payload, list):
        return {}, payload
    if not isinstance(payload, dict) or not isinstance(payload.get("traceEvents"), list):
        raise TypeError("Expected a Chrome trace object with a traceEvents list")
    return payload, payload["traceEvents"]


def family_name(name: str) -> str:
    """Collapse unstable compiler suffixes while retaining the operation family."""
    value = re.sub(r"\s+", " ", name.strip())
    value = re.sub(r"0x[0-9a-fA-F]+", "0x#", value)
    if value.startswith("void "):
        value = value[5:]
    if value.startswith(("at::", "ck::", "rocprim::", "cub::")) and "<" in value:
        value = value.split("<", 1)[0]
    value = re.sub(r"(_(?:run|kernel|fused|poi|red|persistent)?_?)[0-9]+$", r"\1#", value)
    return value


def _number(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_source_context(
    events: Iterable[dict[str, Any]],
) -> tuple[dict[Any, list[str]], dict[Any, Any]]:
    external_to_ops: dict[Any, list[str]] = defaultdict(list)
    correlation_to_external: dict[Any, Any] = {}
    for event in events:
        args_value = event.get("args")
        args = args_value if isinstance(args_value, dict) else {}
        external_id = args.get("External id")
        category = str(event.get("cat", "")).lower()
        if external_id is not None and category in {
            "cpu_op",
            "user_annotation",
            "python_function",
        }:
            name = str(event.get("name", ""))
            if name and name not in external_to_ops[external_id]:
                external_to_ops[external_id].append(name)
        correlation = args.get("correlation")
        if correlation is not None and external_id is not None:
            correlation_to_external[correlation] = external_id
    return external_to_ops, correlation_to_external


def extract_gpu_events(events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    event_list = list(events)
    external_to_ops, correlation_to_external = build_source_context(event_list)
    result: list[dict[str, Any]] = []
    for event in event_list:
        category = str(event.get("cat", "")).lower()
        if event.get("ph") != "X" or category not in GPU_CATEGORIES:
            continue
        duration = _number(event.get("dur"))
        if duration < 0:
            continue
        args_value = event.get("args")
        args = args_value if isinstance(args_value, dict) else {}
        name = str(event.get("name", "<unnamed>"))
        correlation = args.get("correlation")
        external_id = args.get("External id")
        if external_id is None:
            external_id = correlation_to_external.get(correlation)
        result.append(
            {
                "name": name,
                "family": family_name(name),
                "category": category,
                "ts_us": _number(event.get("ts")),
                "dur_us": duration,
                "pid": event.get("pid"),
                "tid": event.get("tid"),
                "device": args.get("device"),
                "stream": args.get("stream"),
                "external_id": external_id,
                "correlation": correlation,
                "source_ops": external_to_ops.get(external_id, [])[:8],
            }
        )
    return result


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(fraction * len(ordered)) - 1))
    return ordered[index]


def summarize_kernels(gpu_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in gpu_events:
        grouped[event["family"]].append(event)
    total = sum(event["dur_us"] for event in gpu_events)
    rows = []
    for family, items in grouped.items():
        durations = [item["dur_us"] for item in items]
        variants = sorted({item["name"] for item in items})
        source_counts = Counter(source_op for item in items for source_op in item.get("source_ops", []))
        duration_sum = sum(durations)
        rows.append(
            {
                "family": family,
                "operation_count": len(items),
                "mean_us": duration_sum / len(items),
                "median_us": percentile(durations, 0.5),
                "p95_us": percentile(durations, 0.95),
                "sum_us": duration_sum,
                "percentage": 100.0 * duration_sum / total if total else 0.0,
                "categories": sorted({item["category"] for item in items}),
                "devices": sorted({str(item["device"]) for item in items}),
                "streams": sorted({str(item["stream"]) for item in items}),
                "exact_variants": variants[:8],
                "variant_count": len(variants),
                "likely_source_ops": [name for name, _count in source_counts.most_common(8)],
            }
        )
    rows.sort(key=lambda item: item["sum_us"], reverse=True)
    return rows


def profile_mode(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    names = [
        str(event.get("name", ""))
        for event in events
        if str(event.get("cat", "")).lower() in {"cuda_runtime", "hip_runtime"}
    ]
    graph_launches = sum("graphlaunch" in name.lower() for name in names)
    eager_launches = sum(
        token in name.lower() for name in names for token in ("launchkernel", "launchcooperativekernel")
    )
    if graph_launches == 0 and eager_launches == 0:
        mode = "unknown"
    elif graph_launches == 0:
        mode = "eager_only"
    elif eager_launches:
        mode = "graph_with_eager_activity"
    else:
        mode = "graph_only"
    return {
        "mode": mode,
        "graph_launches": graph_launches,
        "eager_kernel_launches": eager_launches,
    }


def find_sequences(
    gpu_events: list[dict[str, Any]],
    kernel_summary: list[dict[str, Any]],
    *,
    min_occurrences: int,
    small_kernel_us: float,
    max_gap_us: float,
    max_sequence_len: int,
) -> list[dict[str, Any]]:
    counts = {item["family"]: item["operation_count"] for item in kernel_summary}
    lanes: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for event in gpu_events:
        lane = (event["device"], event["stream"], event["pid"], event["tid"])
        lanes[lane].append(event)
    observations: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for lane_events in lanes.values():
        lane_events.sort(key=lambda item: item["ts_us"])
        for start in range(len(lane_events)):
            for length in range(2, max_sequence_len + 1):
                window = lane_events[start : start + length]
                if len(window) != length:
                    continue
                gaps = [
                    max(0.0, right["ts_us"] - (left["ts_us"] + left["dur_us"]))
                    for left, right in zip(window, window[1:], strict=False)
                ]
                if any(gap > max_gap_us for gap in gaps):
                    break
                key = tuple(item["family"] for item in window)
                observations[key].append(
                    {
                        "duration_us": sum(item["dur_us"] for item in window),
                        "gap_us": sum(gaps),
                        "max_kernel_us": max(item["dur_us"] for item in window),
                        "min_kernel_us": min(item["dur_us"] for item in window),
                        "source_ops": [source_op for item in window for source_op in item.get("source_ops", [])],
                    }
                )

    candidates = []
    for sequence, items in observations.items():
        occurrences = len(items)
        if occurrences < min_occurrences:
            continue
        median_max = percentile([item["max_kernel_us"] for item in items], 0.5)
        median_min = percentile([item["min_kernel_us"] for item in items], 0.5)
        if median_min > small_kernel_us:
            continue
        minimum_family_count = min(counts.get(name, occurrences) for name in sequence)
        adjacency_ratio = occurrences / minimum_family_count if minimum_family_count else 0.0
        launches_removed = occurrences * (len(sequence) - 1)
        component_time = sum(item["duration_us"] for item in items)
        source_counts = Counter(source_op for item in items for source_op in item.get("source_ops", []))
        candidates.append(
            {
                "sequence": list(sequence),
                "occurrences": occurrences,
                "adjacency_ratio": adjacency_ratio,
                "mean_chain_us": component_time / occurrences,
                "mean_gap_us": sum(item["gap_us"] for item in items) / occurrences,
                "median_max_kernel_us": median_max,
                "median_min_kernel_us": median_min,
                "component_time_sum_us": component_time,
                "potential_launches_removed": launches_removed,
                "likely_source_ops": [name for name, _count in source_counts.most_common(8)],
            }
        )
    candidates.sort(key=lambda item: (item["potential_launches_removed"], item["component_time_sum_us"]), reverse=True)
    return candidates


def analyze(
    path: Path,
    *,
    min_occurrences: int = 4,
    small_kernel_us: float = 20.0,
    max_gap_us: float = 5.0,
    max_sequence_len: int = 3,
) -> dict[str, Any]:
    payload, events = load_trace(path)
    gpu_events = extract_gpu_events(events)
    if not gpu_events:
        raise ValueError(f"No GPU kernel/memcpy/memset events found in {path}")
    mode = profile_mode(events)
    kernel_summary = summarize_kernels(gpu_events)
    candidates = find_sequences(
        gpu_events,
        kernel_summary,
        min_occurrences=min_occurrences,
        small_kernel_us=small_kernel_us,
        max_gap_us=max_gap_us,
        max_sequence_len=max_sequence_len,
    )
    return {
        "trace": str(path.resolve()),
        "trace_name": payload.get("traceName"),
        "event_time_unit": "us",
        "display_time_unit_hint": payload.get("displayTimeUnit"),
        "stage_hint": "DECODE"
        if "DECODE" in path.name.upper()
        else "EXTEND"
        if "EXTEND" in path.name.upper()
        else "unknown",
        "profile_mode": mode,
        "gpu_event_count": len(gpu_events),
        "aggregate_kernel_time_us": sum(event["dur_us"] for event in gpu_events),
        "device_count": len({event["device"] for event in gpu_events}),
        "stream_count": len({(event["device"], event["stream"]) for event in gpu_events}),
        "parameters": {
            "min_occurrences": min_occurrences,
            "small_kernel_us": small_kernel_us,
            "max_gap_us": max_gap_us,
            "max_sequence_len": max_sequence_len,
        },
        "kernel_summary": kernel_summary,
        "fusion_candidates": candidates,
        "caveat": (
            "Candidates are same-stream temporal adjacency, not proof of tensor dependency. "
            "Confirm producer/consumer edges, aliases, shapes, dtypes, and side effects in source/FX graphs."
        ),
    }


def write_csv(path: Path, summary: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "family",
        "operation_count",
        "mean_us",
        "median_us",
        "p95_us",
        "sum_us",
        "percentage",
        "variant_count",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in summary["kernel_summary"]:
            writer.writerow({field: row[field] for field in fields})


def write_markdown(path: Path, summary: dict[str, Any], top: int) -> None:
    lines = [
        "# Inference Trace Fusion Analysis",
        "",
        f"- Trace: `{summary['trace']}`",
        f"- Stage hint: `{summary['stage_hint']}`",
        f"- Profile mode: `{summary['profile_mode']['mode']}` "
        f"(graph={summary['profile_mode']['graph_launches']}, eager={summary['profile_mode']['eager_kernel_launches']})",
        f"- GPU events: `{summary['gpu_event_count']}`",
        f"- Aggregate kernel time: `{summary['aggregate_kernel_time_us']:.3f} us`",
        "",
        "> Aggregate kernel time is a sum across events and is not wall time when streams overlap.",
        "",
        "## Top Kernel Families",
        "",
        "| Kernel family | Count | Mean us | P95 us | Sum us | Share |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["kernel_summary"][:top]:
        lines.append(
            f"| `{row['family']}` | {row['operation_count']} | {row['mean_us']:.3f} | "
            f"{row['p95_us']:.3f} | {row['sum_us']:.3f} | {row['percentage']:.2f}% |"
        )
    lines.extend(
        [
            "",
            "## Repeated Adjacent Sequences",
            "",
            "| Sequence | Occurrences | Adjacency | Mean chain us | Potential nodes removed |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in summary["fusion_candidates"][:top]:
        sequence = " → ".join(f"`{name}`" for name in row["sequence"])
        lines.append(
            f"| {sequence} | {row['occurrences']} | "
            f"{row['adjacency_ratio']:.2f} | {row['mean_chain_us']:.3f} | "
            f"{row['potential_launches_removed']} |"
        )
    lines.extend(["", "## Caveat", "", summary["caveat"], ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def main() -> None:
    args = parse_args()
    summary = analyze(
        args.trace,
        min_occurrences=args.min_occurrences,
        small_kernel_us=args.small_kernel_us,
        max_gap_us=args.max_gap_us,
        max_sequence_len=args.max_sequence_len,
    )
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if args.output_csv:
        write_csv(args.output_csv, summary)
    if args.output_md:
        write_markdown(args.output_md, summary, args.top)
    if not args.output_json and not args.output_csv and not args.output_md:
        print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
