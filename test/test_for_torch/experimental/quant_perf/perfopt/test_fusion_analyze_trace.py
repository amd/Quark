#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import gzip
import importlib.util
import json
import sys
from pathlib import Path


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


SCRIPTS = Path(__file__).resolve().parents[5] / "quark/experimental/torch/quant_perf/skills/fusion/scripts"
ANALYZE = load_module("fusion_trace_analyzer", SCRIPTS / "analyze_trace.py")


def event(name: str, ts: float, dur: float, *, category: str = "kernel") -> dict:
    return {
        "ph": "X",
        "cat": category,
        "name": name,
        "pid": 2,
        "tid": 7,
        "ts": ts,
        "dur": dur,
        "args": {"device": 0, "stream": 7},
    }


def make_trace(path: Path, *, fused: bool) -> None:
    events = [
        {
            "ph": "X",
            "cat": "cuda_runtime",
            "name": "hipGraphLaunch",
            "ts": 0,
            "dur": 1,
        }
    ]
    ts = 10.0
    for _ in range(6):
        if fused:
            events.append(event("fused_rms_norm_fp8_quant", ts, 7.0))
            ts += 8.0
        else:
            events.append(event("rms_norm_kernel", ts, 5.0))
            events.append(event("act_quant_kernel", ts + 5.5, 4.0))
            ts += 10.0
        events.append(event("gemm_kernel", ts, 40.0))
        ts += 45.0
    payload = {"displayTimeUnit": "ms", "traceEvents": events}
    if path.suffix == ".gz":
        with gzip.open(path, "wt") as stream:
            json.dump(payload, stream)
    else:
        path.write_text(json.dumps(payload))


def test_analyzer_finds_repeated_norm_quant_sequence_in_gzip(tmp_path: Path) -> None:
    trace = tmp_path / "sample-TP-0-DECODE.trace.json.gz"
    make_trace(trace, fused=False)

    summary = ANALYZE.analyze(trace, min_occurrences=4)

    assert summary["profile_mode"]["mode"] == "graph_only"
    assert summary["stage_hint"] == "DECODE"
    candidate = next(
        item for item in summary["fusion_candidates"] if item["sequence"] == ["rms_norm_kernel", "act_quant_kernel"]
    )
    assert candidate["mean_gap_us"] == 0.5
    assert candidate["occurrences"] == 6
    assert candidate["potential_launches_removed"] == 6


def test_analyzer_keeps_same_stream_gap_as_a_gate(tmp_path: Path) -> None:
    trace = tmp_path / "gap.trace.json"
    trace.write_text(
        json.dumps(
            {
                "traceEvents": [
                    event("rms_norm_kernel", 0.0, 2.0),
                    event("act_quant_kernel", 50.0, 2.0),
                ]
            }
        )
    )

    summary = ANALYZE.analyze(trace, min_occurrences=1, max_gap_us=5.0)

    assert summary["fusion_candidates"] == []
