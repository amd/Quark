# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``interrupted``, the status of a workload whose server was lost: apart from ``failed`` in the
result and the Python API, and exit code 4 on the command line, which wins over 3."""

from __future__ import annotations

import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from quark_eval import cli as cli_module
from quark_eval.cli import ExitCode, cli
from quark_eval.errors import BackendRunError
from quark_eval.result import BackendRun, QuarkResult, RunStatus


def _result(*statuses: str) -> QuarkResult:
    return QuarkResult(
        runs=[
            BackendRun(
                id=f"w{i}", backend={"name": "echo"}, status=status, error=None if status == "completed" else "why"
            )
            for i, status in enumerate(statuses)
        ]
    )


def test_failed_and_interrupted_are_apart():
    result = _result("completed", "failed", "interrupted")
    assert [run.id for run in result.failed] == ["w1"]
    assert [run.id for run in result.interrupted] == ["w2"]


def test_the_statuses_are_a_closed_set_and_the_file_holds_their_values(tmp_path):
    assert [status.value for status in RunStatus] == ["completed", "failed", "interrupted"]
    with pytest.raises(ValidationError, match="status"):
        BackendRun(backend={"name": "echo"}, status="error")
    result = _result("completed", "interrupted")
    result.runs[0].status = "failed"  # an assignment is not validated: it is still written as its value
    path = result.write(tmp_path)
    assert [run["status"] for run in yaml.safe_load(path.read_text())["runs"]] == ["failed", "interrupted"]
    assert [run.status for run in QuarkResult.load(path).runs] == [RunStatus.FAILED, RunStatus.INTERRUPTED]


def test_raise_for_failures_names_both_and_which_is_which():
    with pytest.raises(BackendRunError) as caught:
        _result("completed", "failed", "interrupted").raise_for_failures()
    assert [run.id for run in caught.value.runs] == ["w1", "w2"]
    assert str(caught.value) == "1 workload(s) failed, 1 interrupted:\nw1: why\nw2 (interrupted): why"
    with pytest.raises(BackendRunError) as caught:
        _result("interrupted").raise_for_failures()
    assert str(caught.value) == "1 workload(s) interrupted:\nw0 (interrupted): why"
    with pytest.raises(BackendRunError) as caught:
        _result("failed").raise_for_failures()
    assert str(caught.value) == "1 workload(s) failed:\nw0: why"
    _result("completed").raise_for_failures()


@pytest.mark.parametrize(
    ("statuses", "code"),
    [
        (("completed",), ExitCode.OK),
        (("completed", "failed"), ExitCode.FAILED),
        (("completed", "interrupted"), ExitCode.INTERRUPTED),
        (("failed", "interrupted"), ExitCode.INTERRUPTED),  # 4 wins
    ],
)
def test_the_exit_code_tells_an_interrupted_run_from_a_failed_one(tmp_path, monkeypatch, statuses, code):
    monkeypatch.setattr(cli_module.Evaluator, "run", lambda self, request, **kw: _result(*statuses))
    outcome = CliRunner().invoke(
        cli, ["echo", "run", "--runtime", "subprocess", "--tasks", "a", "-o", str(tmp_path / "out")]
    )
    assert outcome.exit_code == code, outcome.output
    if "interrupted" in statuses:
        assert "workload(s) were interrupted (their server was lost): " in outcome.output
    assert ExitCode.INTERRUPTED == 4
