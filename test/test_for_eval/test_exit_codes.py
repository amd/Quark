# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Each exit code of ``quark-eval``, and that every ``--help`` lists them."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.cli import ExitCode, cli
from quark_eval.result import BackendRun

pytestmark = pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")


class _Failing(BackendAdapter):
    """A plugin backend whose one phase exits non-zero, as a backend that fails does."""

    layers = frozenset()

    def pins(self, request, wl):
        return {}

    name = "failing"

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities()

    def build_invocation(self, request, wl, workdir):
        argv = [sys.executable, "-c", "import sys; sys.exit('the backend failed')"]
        return Invocation(phases=[Phase(argv=argv)], cwd=workdir)

    def parse_output(self, request, wl, run_dir):  # pragma: no cover - never reached
        return BackendRun(backend={"name": self.name}, status="completed")


_ECHO_AND_FAILING = [{"backend": "echo", "tasks": ["a"]}, {"backend": "failing", "tasks": ["t"]}]


@pytest.fixture
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)


def _invoke(*args):
    return CliRunner().invoke(cli, [str(a) for a in args])


def test_0_when_every_workload_completed(tmp_path, _cache):
    assert _invoke("echo", "run", "--tasks", "a", "-o", tmp_path / "out").exit_code == ExitCode.OK == 0
    assert _invoke("echo", "run", "--tasks", "a", "-o", tmp_path / "dry", "--dry-run").exit_code == 0


def test_1_when_the_request_is_refused(tmp_path):
    result = _invoke("run", "--dry-run", "--backend-plugin", "test_exit_codes:_Failing", "-O", "workloads=[]")
    assert result.exit_code == ExitCode.ERROR == 1 and result.output.startswith("Error: ")
    assert _invoke("nope", "info").exit_code == 1


def test_2_when_the_command_line_is_wrong():
    assert _invoke("run", "--ouput-dir", "x").exit_code == ExitCode.USAGE == 2
    assert _invoke("envs", "clean", "--all").exit_code in (0, 2)  # without a terminal it asks for --force


def test_3_when_a_workload_failed_after_writing_the_result(tmp_path, _cache):
    config = tmp_path / "c.yaml"
    out = tmp_path / "out"
    config.write_text(
        yaml.safe_dump(
            {
                "output_dir": str(out),
                "workloads": _ECHO_AND_FAILING,
            }
        )
    )
    result = _invoke("run", "-C", config, "--backend-plugin", "test_exit_codes:_Failing")
    assert result.exit_code == ExitCode.FAILED == 3, result.output
    written = yaml.safe_load((out / "quark_eval_result.yaml").read_text())
    assert [run["status"] for run in written["runs"]] == ["completed", "failed"]
    assert f"1 of 2 workload(s) failed: failing; their errors are under runs[] in {out / 'quark_eval_result.yaml'}" in (
        result.output
    )


@pytest.mark.parametrize("command", [[], ["run"], ["echo", "run"]])
def test_help_lists_every_exit_code(command):
    text = _invoke(*command, "--help").output
    assert "Exit codes:" in text
    for code in ExitCode:
        assert f"  {code.value}  {code.meaning.split()[0]}" in text


def test_run_with_a_config_and_a_plugin_runs_the_config(tmp_path, _cache):
    """``run -C <config> --backend-plugin`` loads the config, workloads and all; only without a
    config does the plugin's backend become a one-workload run."""
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({"workloads": _ECHO_AND_FAILING}))
    result = _invoke("run", "-C", config, "--backend-plugin", "test_exit_codes:_Failing", "--dry-run")
    assert result.exit_code == 0, result.output
    assert "backend 'echo'" in result.output and "backend 'failing'" in result.output
