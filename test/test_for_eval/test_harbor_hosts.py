# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Where the Harbor backend runs: Linux, not Windows. Runs on every OS (tests/test_harbor.py skips on
Windows): on Windows, and on a machine said to be Windows, quark-eval refuses a Harbor workload
before any work, dry runs included, saying why."""

from __future__ import annotations

import subprocess

import pytest

from quark_eval import EvalRequest, Evaluator
from quark_eval.backends.harbor import HarborBackend
from quark_eval.errors import ConfigError
from quark_eval.host import Host

_REQUEST = {
    "services": {"m": {"engine": {"type": "api", "url": "http://h:8000/v1", "id": "Qwen3-8B"}}},
    "workloads": [
        {
            "runtime": {"kind": "subprocess"},
            "backend": "harbor",
            "tasks": ["hello-world"],
            "args": {"agents": [{"name": "oracle"}]},
        }
    ],
}


def test_harbor_declares_it_does_not_run_on_windows():
    assert set(HarborBackend.unsupported_hosts) == {"Windows"}
    assert "Linux containers" in HarborBackend.unsupported_hosts["Windows"]


def test_a_harbor_workload_on_windows_is_refused_before_any_work(monkeypatch, tmp_path):
    here = Host.current()
    windows = type("PretendWindows", (type(here),), {"name": "Windows"})()  # this machine, said to be Windows
    monkeypatch.setattr(Host, "current", staticmethod(lambda: windows))

    def no_process(*a, **kw):
        raise AssertionError(f"started a process: {a}")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    request = EvalRequest.model_validate({**_REQUEST, "output_dir": str(tmp_path)})
    with pytest.raises(ConfigError, match="backend 'harbor' does not run on Windows: Harbor runs every trial"):
        Evaluator().plan(request)
    assert not any(tmp_path.iterdir())
