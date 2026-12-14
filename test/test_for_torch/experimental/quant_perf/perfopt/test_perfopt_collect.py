#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import quark.experimental.torch.quant_perf.perfopt._tracelens as tracelens
import quark.experimental.torch.quant_perf.perfopt.collect as collect
from quark.experimental.torch.quant_perf.perfopt.collect import select_engine_rank0_trace


def test_select_engine_rank0_trace_ignores_frontend_and_accepts_rank0(tmp_path):
    frontend = tmp_path / "host_123.async_llm.1.pt.trace.json.gz"
    engine = tmp_path / "dp0_pp0_tp0_dcp0_ep0_rank0.2.pt.trace.json.gz"
    frontend.touch()
    engine.touch()

    assert select_engine_rank0_trace([frontend, engine]) == engine


def test_select_engine_rank0_trace_accepts_rank_0_and_is_order_independent(
    tmp_path,
):
    rank1 = tmp_path / "worker_rank_1.pt.trace.json.gz"
    rank0 = tmp_path / "worker_rank_0.pt.trace.json.gz"
    rank1.touch()
    rank0.touch()

    assert select_engine_rank0_trace([rank1, rank0]) == rank0
    assert select_engine_rank0_trace([rank0, rank1]) == rank0


def test_select_engine_rank0_trace_reads_atom_rank_directory(tmp_path):
    rank0 = tmp_path / "rank_0" / "model_ts_20260912.pt.trace.json.gz"
    rank1 = tmp_path / "rank_1" / "model_ts_20260912.pt.trace.json.gz"
    rank0.parent.mkdir()
    rank1.parent.mkdir()
    rank0.touch()
    rank1.touch()

    assert select_engine_rank0_trace([rank1, rank0]) == rank0


def test_select_engine_rank0_trace_waits_when_only_frontend_exists(tmp_path):
    frontend = Path(tmp_path / "host_123.async_llm.1.pt.trace.json.gz")
    frontend.touch()

    assert select_engine_rank0_trace([frontend]) is None


def test_split_steady_state_skips_subprocess_without_tracelens(monkeypatch, tmp_path):
    raw_trace = tmp_path / "rank0.pt.trace.json.gz"
    raw_trace.touch()
    subprocess_calls = []

    monkeypatch.setattr(tracelens.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(
        collect.subprocess,
        "run",
        lambda *args, **kwargs: subprocess_calls.append((args, kwargs)) or SimpleNamespace(returncode=0),
    )

    assert collect._split_steady_state(raw_trace) == raw_trace
    assert subprocess_calls == []


def test_split_timeout_scales_with_trace_size(tmp_path):
    small = tmp_path / "small.pt.trace.json.gz"
    small.write_bytes(b"x")
    large = tmp_path / "large.pt.trace.json.gz"
    with open(large, "wb") as handle:
        handle.truncate(2 * 1024**3)

    assert collect.split_timeout_s(small) == collect._SPLIT_MIN_TIMEOUT_S
    assert collect.split_timeout_s(large) == 2 * collect._SPLIT_TIMEOUT_S_PER_GIB


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "short",
        "mixed_decode",
        "no_gpu",
        "missing_metadata",
        "invalid_metadata",
        "invalid_steps",
        "mixed_fallback",
        "timeout",
        "failed",
    ],
)
def test_split_steady_state_requires_measured_window_coverage(tmp_path, monkeypatch, caplog, fault):
    raw = tmp_path / "worker.rank0.pt.trace.json.gz"
    raw.write_bytes(b"raw trace remains available")
    steady = tmp_path / "steady_state"
    steady.mkdir()
    stale = steady / "decode_only_steady_state_old.json.gz"
    stale.write_bytes(b"old trace")

    def split(command, **kwargs):
        assert 300 < kwargs["timeout"] <= 900
        if fault == "timeout":
            raise subprocess.TimeoutExpired(command, kwargs["timeout"])
        if fault == "failed":
            return SimpleNamespace(returncode=1, stderr="split failed")
        directory = Path(command[command.index("-o") + 1])
        trace = directory / "decode_only_steady_state_new.json.gz"
        trace.write_bytes(b"new trace")
        count = 24 if fault in {"short", "mixed_fallback"} else 32
        records = [
            {
                "output_path": str(trace),
                "steps": "x" * count if fault == "invalid_steps" else [{}] * count,
                "phase": {"num_decode": count, "num_prefilldecode": int(fault == "mixed_decode")},
                "num_gpu_events": 0 if fault == "no_gpu" else 1,
            }
        ]
        if fault == "mixed_fallback":
            mixed = directory / "mixed_steady_state_new.json.gz"
            mixed.write_bytes(b"mixed trace")
            records.append({"output_path": str(mixed), "steps": [{}] * 32, "phase": {}, "num_gpu_events": 1})
        if fault != "missing_metadata":
            (directory / "execution_details.json").write_text(
                "invalid JSON" if fault == "invalid_metadata" else json.dumps(records)
            )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(collect, "is_tracelens_available", lambda: True)
    monkeypatch.setattr(collect.subprocess, "run", split)
    selected = collect._split_steady_state(raw)
    if fault in {None, "mixed_fallback"}:
        prefix = "mixed" if fault else "decode_only"
        assert selected == steady / f"{prefix}_steady_state_new.json.gz"
        assert selected.read_bytes() in {b"new trace", b"mixed trace"}
    else:
        assert selected == raw
        assert "using raw trace" in caplog.text
    assert stale.read_bytes() == b"old trace"
    if fault:
        assert not (steady / "decode_only_steady_state_new.json.gz").exists()


def test_collect_trace_separates_request_concurrency_from_decode_steps(
    monkeypatch,
    tmp_path,
):
    calls = []
    raw_trace = tmp_path / "rank_0" / "worker.pt.trace.json.gz"
    split_args = {}

    def fake_completion(*_args):
        calls.append(1)
        if len(calls) > 2:
            raw_trace.parent.mkdir(exist_ok=True)
            raw_trace.touch()

    def fake_split(path, num_steps):
        split_args.update(path=path, num_steps=num_steps)
        return path

    monkeypatch.setattr(collect, "get_model_id", lambda _port: "model")
    monkeypatch.setattr(collect, "_completions_request", fake_completion)
    monkeypatch.setattr(
        collect.requests,
        "post",
        lambda *_args, **_kwargs: SimpleNamespace(status_code=200),
    )
    monkeypatch.setattr(collect, "_split_steady_state", fake_split)

    result = collect.collect_trace(
        8080,
        str(tmp_path),
        isl=1024,
        osl=128,
        warmup_steps=2,
        profile_steps=3,
        profile_concurrency=5,
        trace_wait_s=1,
    )

    assert result == raw_trace
    assert len(calls) == 7
    assert split_args == {"path": raw_trace, "num_steps": 3}


@pytest.mark.parametrize("tp", [2, 4])
def test_select_all_tp_traces_accepts_rank_directories_and_excludes_frontend(tp):
    traces = [Path(f"profile/rank_{rank}/worker.pt.trace.json.gz") for rank in range(tp)]
    result = collect.select_engine_rank_traces(
        [Path("profile/async_llm.rank0.pt.trace.json.gz"), *reversed(traces)], tp
    )
    assert result == dict(enumerate(traces))


@pytest.mark.parametrize("fault", ["missing", "duplicate", "unranked", "foreign", "conflicting_rank"])
def test_select_all_tp_traces_rejects_incomplete_or_ambiguous_rank_evidence(fault):
    traces = [Path("profile/worker.rank0.pt.trace.json.gz"), Path("profile/worker.rank1.pt.trace.json.gz")]
    if fault == "missing":
        traces.pop()
    elif fault == "duplicate":
        traces.append(Path("profile/other.rank1.pt.trace.json.gz"))
    elif fault == "unranked":
        traces[1] = Path("profile/worker.pt.trace.json.gz")
    elif fault == "foreign":
        traces[1] = Path("profile/worker.rank2.pt.trace.json.gz")
    else:
        traces[1] = Path("profile/rank_0/worker.rank1.pt.trace.json.gz")
    with pytest.raises(ValueError):
        collect.select_engine_rank_traces(traces, 2)
