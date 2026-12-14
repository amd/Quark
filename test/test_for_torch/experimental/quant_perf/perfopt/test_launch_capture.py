#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from quark.experimental.torch.quant_perf.perfopt import launch_capture
from quark.experimental.torch.quant_perf.perfopt.launch_capture import (
    CAPTURE_ENV,
    LaunchRecorder,
    _AfterImport,
    capture_runtime_env,
    install_from_env,
    launches_per_decode_step,
    load_live_launches,
    patch_profiler,
    patch_record_function,
    patch_triton,
)


def _jit_class():
    class FakeJITFunction:
        def __init__(self, name, arg_names, constexprs):
            self.__name__ = name
            self.arg_names = arg_names
            self.constexprs = constexprs
            self.launches = []

        def run(self, *args, grid, warmup, **kwargs):
            self.launches.append((args, grid, warmup, kwargs))
            return "launched"

    return FakeJITFunction


def _attention_launch(kernel, num_seqs, *, tokens=4, block_size=16, warmup=False, **options):
    cache = torch.zeros(2, 32, block_size, 8)
    return kernel.run(
        torch.zeros(tokens, 128),
        cache[0],
        cache[1],
        torch.arange(9, dtype=torch.int32).reshape(3, 3),
        torch.tensor([0.5]),
        num_seqs,
        block_size,
        grid=(num_seqs, 2),
        warmup=warmup,
        num_warps=4,
        **options,
    )


_ARG_NAMES = ["query_ptr", "key_cache_ptr", "value_cache_ptr", "block_tables_ptr", "k_scale", "num_seqs", "BLOCK_SIZE"]


def test_recorder_keeps_one_record_per_launch_signature(tmp_path):
    jit = _jit_class()
    recorder = LaunchRecorder(["attn.kd"], tmp_path / "capture")
    patch_triton(jit, recorder)
    kernel = jit("attn", _ARG_NAMES, [6])
    other = jit("other", _ARG_NAMES, [6])

    assert _attention_launch(kernel, 3) == "launched"
    recorder.open_window()
    _attention_launch(kernel, 3)
    _attention_launch(kernel, 5)
    _attention_launch(kernel, 5, tokens=8)
    _attention_launch(kernel, 5, block_size=32)
    _attention_launch(kernel, 5, warmup=True)
    _attention_launch(other, 5)
    recorder.close_window()
    _attention_launch(kernel, 7)

    assert len(kernel.launches) == 7
    launches = load_live_launches(tmp_path / "capture", "attn.kd")
    assert launches["total_signatures"] == 3
    assert launches["total_launches"] == 4
    top = launches["signatures"][0]
    assert top["count"] == 2
    assert top["constexprs"] == {"BLOCK_SIZE": 16}
    assert top["options"] == {"num_warps": 4}
    assert top["grid"] == [3, 2]
    assert top["tensor_shapes"]["block_tables_ptr"] == [3, 3]
    record = json.loads(Path(top["record_file"]).read_text())
    assert record["scalar_ranges"] == {"num_seqs": [3, 5]}
    key, value = record["args"]["key_cache_ptr"], record["args"]["value_cache_ptr"]
    assert key["storage"] == value["storage"] != record["args"]["query_ptr"]["storage"]
    assert (key["storage_offset"], value["storage_offset"]) == (0, 32 * 16 * 8)
    assert key["storage_bytes"] == 2 * 32 * 16 * 8 * 4
    assert record["saved_values"] == ["block_tables_ptr", "k_scale"]
    saved = torch.load(top["values_file"])
    assert saved["block_tables_ptr"].tolist() == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    assert load_live_launches(tmp_path / "capture", "other") is None


def test_recorder_stops_saving_values_past_the_kernel_budget(tmp_path, monkeypatch):
    monkeypatch.setattr(launch_capture, "_SAVED_BYTES_PER_KERNEL", 40)
    jit = _jit_class()
    recorder = LaunchRecorder(["attn"], tmp_path / "capture")
    patch_triton(jit, recorder)
    kernel = jit("attn", _ARG_NAMES, [6])

    recorder.open_window()
    _attention_launch(kernel, 3)
    _attention_launch(kernel, 3, tokens=8)
    recorder.close_window()

    launches = load_live_launches(tmp_path / "capture", "attn")
    assert launches["total_signatures"] == 2
    assert sorted(bool(entry["values_file"]) for entry in launches["signatures"]) == [False, True]


def test_recorder_skips_graph_capture_and_reports_dropped_and_failed_launches(tmp_path, monkeypatch):
    monkeypatch.setattr(launch_capture, "_MAX_SIGNATURES_PER_KERNEL", 1)
    monkeypatch.setattr(launch_capture, "_FLUSH_INTERVAL_S", -1.0)
    capturing = [True]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    jit = _jit_class()
    recorder = LaunchRecorder(["attn"], tmp_path / "capture")
    patch_triton(jit, recorder)
    kernel = jit("attn", _ARG_NAMES, [6])

    recorder.open_window()
    _attention_launch(kernel, 3)
    capturing[0] = False
    _attention_launch(kernel, 3, hints={"stages": (2, "auto")}, pre_hook=print)
    launches = load_live_launches(tmp_path / "capture", "attn")
    _attention_launch(kernel, 3, tokens=8)
    _attention_launch(jit("attn", _ARG_NAMES, None), 3)
    recorder.close_window()

    assert launches["total_launches"] == 1
    assert launches["signatures"][0]["options"] == {
        "hints": {"stages": [2, "auto"]},
        "num_warps": 4,
        "pre_hook": str(print),
    }
    summary = json.loads(next((tmp_path / "capture").glob("*.summary.json")).read_text())
    assert summary["dropped_launches"] == {"attn": 1}
    assert summary["errors"] == ["attn: TypeError: 'NoneType' object is not iterable"]


def test_live_launches_survive_unreadable_records_and_failed_flushes(tmp_path, capsys):
    jit = _jit_class()
    recorder = LaunchRecorder(["attn"], tmp_path / "capture")
    patch_triton(jit, recorder)
    recorder.open_window()
    _attention_launch(jit("attn", _ARG_NAMES, [6]), 3)
    recorder.close_window()
    (tmp_path / "capture" / "attn" / "torn.json").write_text("{")
    (tmp_path / "capture" / "torn.summary.json").write_text("{")

    launches = load_live_launches(tmp_path / "capture", "attn")

    assert (launches["total_signatures"], launches["steps"]) == (1, {})
    blocked = tmp_path / "blocked"
    blocked.write_text("")
    other_jit = _jit_class()
    failing = LaunchRecorder(["attn"], blocked)
    patch_triton(other_jit, failing)
    failing.open_window()
    _attention_launch(other_jit("attn", _ARG_NAMES, [6]), 3)
    failing.close_window()
    assert "quark launch capture: flush failed" in capsys.readouterr().err


def test_engine_step_annotations_split_launches_by_phase(tmp_path):
    class FakeRecordFunction:
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    jit = _jit_class()
    recorder = LaunchRecorder(["attn"], tmp_path / "capture")
    patch_triton(jit, recorder)
    patch_record_function(FakeRecordFunction, recorder)
    kernel = jit("attn", _ARG_NAMES, [6])

    recorder.open_window()
    with FakeRecordFunction("execute_context_1(8194)_generation_0(0)"):
        _attention_launch(kernel, 1, tokens=8)
    for _ in range(2):
        with FakeRecordFunction("execute_64_context_0(sq0sk0sqsq0sqsk0)_generation_64(sq64sk1sqsq64sqsk1)"):
            _attention_launch(kernel, 3)
            _attention_launch(kernel, 3)
    with FakeRecordFunction("sample"):
        _attention_launch(kernel, 3)
    recorder.close_window()

    launches = load_live_launches(tmp_path / "capture", "attn")
    assert launches["steps"] == {"prefill": 1, "decode": 2}
    assert launches["phase_launches"] == {"prefill": 1, "decode": 5}
    assert launches["signatures"][0]["phase_counts"] == {"decode": 5}
    assert launches_per_decode_step(launches) == 2.5


def test_profiler_start_and_stop_bound_the_recording_window(tmp_path):
    class FakeProfile:
        def start(self):
            self.started = True

        def stop(self):
            self.stopped = True

    recorder = LaunchRecorder(["attn"], tmp_path / "capture")
    patch_profiler(FakeProfile, recorder)
    profile = FakeProfile()

    profile.start()
    assert recorder.window_open and profile.started
    profile.stop()
    assert not recorder.window_open and profile.stopped


def test_install_from_env_patches_loaded_modules_and_defers_the_rest(tmp_path, monkeypatch):
    class FakeProfile:
        def start(self):
            pass

        def stop(self):
            pass

    class FakeRecordFunction:
        def __enter__(self):
            return self

    monkeypatch.delenv(CAPTURE_ENV, raising=False)
    assert install_from_env() is None

    monkeypatch.setitem(sys.modules, "torch.profiler.profiler", SimpleNamespace(profile=FakeProfile))
    monkeypatch.setitem(sys.modules, "torch.autograd.profiler", SimpleNamespace(record_function=FakeRecordFunction))
    monkeypatch.delitem(sys.modules, "triton.runtime.jit", raising=False)
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    exit_hooks = []
    monkeypatch.setattr(launch_capture.atexit, "register", exit_hooks.append)
    monkeypatch.setenv(CAPTURE_ENV, json.dumps({"kernels": ["attn.kd"], "out": str(tmp_path / "capture")}))

    recorder = install_from_env()

    assert recorder.kernels == {"attn"} and exit_hooks == [recorder.flush]
    assert (FakeProfile.start.__name__, FakeRecordFunction.__enter__.__name__) == ("recorded_start", "recorded_enter")
    assert isinstance(sys.meta_path[0], _AfterImport)
    assert sys.meta_path[0].find_spec("torch.profiler.profiler") is None


def test_after_import_hook_patches_a_module_once_it_has_executed(tmp_path, monkeypatch, capsys):
    (tmp_path / "hooked_kernels.py").write_text("def run():\n    return 'original'\n")
    (tmp_path / "unpatchable_kernels.py").write_text("VALUE = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))

    def patch_run(module):
        module.run = lambda: "patched"

    def fail(module):
        raise RuntimeError("boom")

    finder = _AfterImport({"hooked_kernels": patch_run, "unpatchable_kernels": fail, "absent_kernels": patch_run})

    def execute(name):
        spec = finder.find_spec(name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    assert finder.find_spec("json") is None
    assert finder.find_spec("absent_kernels") is None
    assert execute("hooked_kernels").run() == "patched"
    assert finder.find_spec("hooked_kernels") is None
    assert execute("unpatchable_kernels").VALUE == 1
    assert "patching unpatchable_kernels failed: boom" in capsys.readouterr().err


def test_capture_env_patches_triton_and_torch_profiler_on_import(tmp_path):
    pytest.importorskip("triton")
    shadowed = tmp_path / "site"
    shadowed.mkdir()
    (shadowed / "sitecustomize.py").write_text("import os\nos.environ['SHADOWED_SITECUSTOMIZE'] = '1'\n")
    env = capture_runtime_env(
        ["kernel_unified_attention.kd"],
        tmp_path / "capture",
        tmp_path / "hook",
        pythonpath=os.pathsep.join([str(shadowed), os.environ.get("PYTHONPATH", "")]),
    )
    assert json.loads(env[CAPTURE_ENV])["kernels"] == ["kernel_unified_attention"]
    script = (
        "import os, sys\n"
        "assert 'triton' not in sys.modules and 'torch' not in sys.modules\n"
        "import torch.profiler, triton\n"
        "from triton.runtime.jit import JITFunction\n"
        "print(os.environ.get('SHADOWED_SITECUSTOMIZE'), JITFunction.run.__name__,"
        " torch.profiler.profile.start.__name__, torch.profiler.profile.stop.__name__,"
        " torch.autograd.profiler.record_function.__enter__.__name__)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["1", "recorded_run", "recorded_start", "recorded_stop", "recorded_enter"]
