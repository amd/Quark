# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Resume: each workload's record in its working directory, and a rerun in the same
``output_dir`` that reuses what finished, runs again what did not, and stops when what finished
was configured otherwise."""

from __future__ import annotations

import logging
import re
import shutil
import sys
import warnings
from pathlib import Path

import pytest
import yaml

from quark_eval import EvalRequest, Evaluator, envs, orchestrator
from quark_eval.backends.echo import EchoBackend
from quark_eval.errors import ConfigError, FreshUnusedWarning, MovedOutputDirWarning, OutputDirInUseWarning
from quark_eval.extensions import ExtensionInstaller
from quark_eval.resume import RECORD_FILE, WorkloadRecord

FAILING: set[str] = set()
"""Tasks the echo backend reports failed, for these tests."""


@pytest.fixture(autouse=True)
def _echo(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)
    calls: list[str] = []
    parse = EchoBackend.parse_output

    def parse_output(self, request, wl, run_dir):
        calls.append(wl.name)
        run = parse(self, request, wl, run_dir)
        if FAILING & set(wl.tasks):
            run.status, run.error = "failed", "boom"
        return run

    monkeypatch.setattr(EchoBackend, "parse_output", parse_output)
    FAILING.clear()
    return calls


def _request(out, *workloads, **service):
    body = {
        "output_dir": str(out),
        "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", **wl} for wl in workloads],
    }
    if service:
        body["services"] = {"main": {"engine": {"type": "api", "url": "http://h/v1", "id": "M", **service}}}
    return EvalRequest.model_validate(body)


def _run(request):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OutputDirInUseWarning)  # every rerun is in the same output_dir
        return Evaluator().run(request)


def _record(out, id):
    return WorkloadRecord.load(out / "workloads" / id)


A, B = {"id": "a", "tasks": ["x"]}, {"id": "b", "tasks": ["y"]}


def test_each_workload_has_a_record_of_what_it_ran_and_how_it_ended(tmp_path):
    out = tmp_path / "out"
    result = _run(_request(out, A, B))
    record = _record(out, "a")
    assert record is not None and record.status == "completed" and record.rerun_of is None
    assert record.config == {
        "workload": {
            "backend": "echo",
            "tasks": ["x"],
            "args": {},
            "runtime": {"kind": "subprocess", "env": {}, "port": "auto"},  # as the snapshot writes it
            "extra_args": [],
        }
    }
    assert record.config_hash.startswith("sha256:") and record.config_hash != _record(out, "b").config_hash
    assert set(record.ran_from) == {"backend"} and record.ran_from["backend"].startswith("venv echo-")
    assert Path(record.output_dir) == out and record.started and record.finished
    assert record.run == result.runs[0]
    assert not list((out / "workloads" / "a").glob(f".{RECORD_FILE}.*"))  # the temporary file was renamed


def test_a_rerun_reuses_what_finished(tmp_path, _echo, caplog):
    out = tmp_path / "out"
    first = _run(_request(out, A, B))
    _echo.clear()
    with caplog.at_level(logging.INFO, logger="quark_eval"):
        again = _run(_request(out, A, B))
    assert _echo == []  # nothing ran
    assert f"resuming: 2 of 2 workloads finished in {out}, nothing left to run" in caplog.text
    for before, now in zip(first.runs, again.runs, strict=True):
        assert now.reused_from is not None
        assert Path(now.reused_from["record"]) == out / "workloads" / now.id / RECORD_FILE
        assert now.model_copy(update={"reused_from": None}) == before
    assert (out / "quark_eval_result.yaml").is_file()


def test_a_rerun_runs_again_what_failed_and_says_so(tmp_path, _echo, caplog):
    out = tmp_path / "out"
    FAILING.add("y")
    _run(_request(out, A, B))
    assert _record(out, "b").status == "failed"
    FAILING.clear()
    _echo.clear()
    with caplog.at_level(logging.INFO, logger="quark_eval"):
        again = _run(_request(out, A, B))
    assert _echo == ["b"]
    assert [run.status for run in again.runs] == ["completed", "completed"]
    assert again.runs[0].reused_from is not None and again.runs[1].reused_from is None
    assert _record(out, "b").rerun_of == "failed"
    assert f"resuming: 1 of 2 workloads finished in {out}, running b; again: b (failed earlier)" in caplog.text


def test_a_workload_cut_off_while_running_runs_again(tmp_path, _echo):
    out = tmp_path / "out"
    _run(_request(out, A))
    path = WorkloadRecord.path(out / "workloads" / "a")
    path.write_text(path.read_text().replace("status: completed", "status: running", 1))
    _echo.clear()
    _run(_request(out, A))
    assert _echo == ["a"] and _record(out, "a").rerun_of == "interrupted"  # a cut attempt counts as interrupted (§6.1)


def test_the_record_says_running_from_just_before_the_workload_runs(tmp_path, monkeypatch):
    out = tmp_path / "out"
    seen: dict[str, list[object]] = {"prepared": [], "ran": []}
    prepare, run_phases = orchestrator.RunOrchestrator._prepare, orchestrator._run_phases

    def _prepare(plan, planned, *args):
        seen["prepared"].append(_record(out, planned.id))
        return prepare(plan, planned, *args)

    def _run_phases(adapter, request, wl, workdir, *args, **kwargs):
        record = WorkloadRecord.load(workdir)
        seen["ran"].append((record.status, record.started is not None, record.finished, record.run))
        return run_phases(adapter, request, wl, workdir, *args, **kwargs)

    monkeypatch.setattr(orchestrator.RunOrchestrator, "_prepare", staticmethod(_prepare))
    monkeypatch.setattr(orchestrator, "_run_phases", _run_phases)
    _run(_request(out, A, B))
    assert seen["prepared"] == [None, None]  # preparing a backend starts no workload
    assert seen["ran"] == [("running", True, None, None)] * 2
    assert _record(out, "a").status == "completed"


def test_a_run_cut_while_a_workload_runs_runs_it_and_the_ones_behind_it_again(tmp_path, _echo, monkeypatch, caplog):
    out = tmp_path / "out"
    C = {"id": "c", "tasks": ["z"]}
    run_phases = orchestrator._run_phases

    def cut_in_b(adapter, request, wl, *args, **kwargs):
        if wl.tasks == ["y"]:
            raise KeyboardInterrupt
        return run_phases(adapter, request, wl, *args, **kwargs)

    monkeypatch.setattr(orchestrator, "_run_phases", cut_in_b)
    with pytest.raises(KeyboardInterrupt):
        _run(_request(out, A, B, C))
    assert _record(out, "a").status == "completed" and _record(out, "b").status == "running"
    assert _record(out, "c") is None  # it never started
    assert not (out / "quark_eval_result.yaml").exists()

    monkeypatch.setattr(orchestrator, "_run_phases", run_phases)
    with caplog.at_level(logging.INFO, logger="quark_eval"):
        again = _run(_request(out, A, B, C))
    assert _echo[-2:] == ["b", "c"] and _echo.count("a") == 1
    assert f"resuming: 1 of 3 workloads finished in {out}, running b, c; again: b (interrupted earlier)" in caplog.text
    assert [run.status for run in again.runs] == ["completed"] * 3
    assert [run.reused_from is not None for run in again.runs] == [True, False, False]
    assert _record(out, "b").rerun_of == "interrupted" and _record(out, "c").rerun_of is None


def test_a_finished_workload_is_not_prepared_again(tmp_path, monkeypatch):
    out = tmp_path / "out"
    FAILING.add("y")
    _run(_request(out, A, B))
    FAILING.clear()
    prepared: list[str] = []
    prepare = orchestrator.RunOrchestrator._prepare

    def _prepare(plan, planned, *args):
        prepared.append(planned.id)
        return prepare(plan, planned, *args)

    monkeypatch.setattr(orchestrator.RunOrchestrator, "_prepare", staticmethod(_prepare))
    _run(_request(out, A, B))
    assert prepared == ["b"]


def test_a_workload_whose_backend_cannot_be_prepared_is_recorded_failed_and_runs_again(tmp_path, _echo, monkeypatch):
    out = tmp_path / "out"
    stale = out / "workloads" / "a" / "from_another_tool.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")

    ensure = orchestrator._Interpreters.ensure

    def no_venv(self, interpreter):
        raise RuntimeError("no venv for it")

    monkeypatch.setattr(orchestrator._Interpreters, "ensure", no_venv)
    result = _run(_request(out, A))
    record = _record(out, "a")
    assert _echo == [] and result.runs[0].status == "failed"
    assert record.status == "failed" and record.run == result.runs[0] and record.run.error == "no venv for it"
    assert record.started is None and record.finished  # it never started
    assert not stale.exists()  # no record vouched for it

    monkeypatch.setattr(orchestrator._Interpreters, "ensure", ensure)
    again = _run(_request(out, A))
    assert _echo == ["a"] and again.runs[0].status == "completed"
    assert _record(out, "a").rerun_of == "failed" and _record(out, "a").started


def test_a_workload_that_never_started_keeps_the_files_its_run_points_to(tmp_path, monkeypatch):
    out, ext = tmp_path / "out", tmp_path / "ext"
    ext.mkdir()
    (ext / "manifest.yaml").write_text("extensions: []\n")
    stale = out / "workloads" / "a" / "from_another_tool.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")

    def install(self, manifest, python, backend):  # the venv is there by now, so what it holds is recorded
        raise RuntimeError("could not install the bundle")

    monkeypatch.setattr(ExtensionInstaller, "install", install)
    request = EvalRequest.model_validate(
        {
            "output_dir": str(out),
            "ext": str(ext),
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", **A}],
        }
    )
    [run] = _run(request).runs
    assert run.status == "failed" and run.error == "could not install the bundle"
    assert _record(out, "a").run == run and _record(out, "a").started is None
    environment = run.provenance["environment"]
    assert Path(environment["installed"]).is_file() and Path(environment["environ"]).is_file()
    assert not stale.exists()  # cleared before the run's files were written, not after


def test_a_plan_run_twice_reuses_what_its_first_run_finished(tmp_path, _echo, caplog):
    out = tmp_path / "out"
    evaluator = Evaluator()
    plan = evaluator.plan(_request(out, A, B))
    FAILING.add("y")
    first = evaluator.run(plan)
    assert [run.status for run in first.runs] == ["completed", "failed"]
    kept = out / "workloads" / "a" / "kept_from_the_first_run.txt"
    kept.write_text("x")
    FAILING.clear()
    _echo.clear()
    with caplog.at_level(logging.INFO, logger="quark_eval"):
        second = evaluator.run(plan)  # the plan says "no earlier results"; the records say otherwise
    assert _echo == ["b"] and kept.is_file()
    assert second.runs[0].reused_from is not None and second.runs[1].status == "completed"
    assert f"resuming: 1 of 2 workloads finished in {out}, running b; again: b (failed earlier)" in caplog.text
    assert _record(out, "b").rerun_of == "failed" and _record(out, "b").started


def test_a_plan_run_after_its_workload_finished_configured_otherwise_stops(tmp_path, _echo):
    out = tmp_path / "out"
    plan = Evaluator().plan(_request(out, {**A, "tasks": ["x", "z"]}))
    _run(_request(out, A))  # another run finishes `a` there first
    before = WorkloadRecord.path(out / "workloads" / "a").read_text()
    _echo.clear()
    with pytest.raises(ConfigError, match="'a' finished in .* with another config: tasks: "):
        _run(plan)
    assert _echo == [] and WorkloadRecord.path(out / "workloads" / "a").read_text() == before


def test_a_finished_workload_configured_otherwise_stops_the_run_before_anything_runs(tmp_path, _echo):
    out = tmp_path / "out"
    _run(_request(out, A, B))
    before = WorkloadRecord.path(out / "workloads" / "a").read_text()
    _echo.clear()
    with pytest.raises(ConfigError) as caught:
        _run(_request(out, {**A, "tasks": ["x", "z"]}, {**B, "tasks": ["w"]}))
    message = str(caught.value)
    assert f"'a' finished in {out / 'workloads' / 'a'} with another config: tasks: " in message
    assert '["x"] → ["x", "z"]' in message and '["y"] → ["w"]' in message
    assert "To run it again, add --fresh a (in Python, fresh=['a'])." in message
    assert _echo == [] and WorkloadRecord.path(out / "workloads" / "a").read_text() == before


def test_another_interpreter_for_the_same_config_stops_the_run_too(tmp_path, monkeypatch):
    out = tmp_path / "out"
    _run(_request(out, A))
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", sys.executable)
    with (
        warnings.catch_warnings(),
        pytest.raises(ConfigError, match=r"its backend runs from interpreter .*, not venv echo-") as caught,
    ):
        warnings.simplefilter("ignore")
        Evaluator().plan(_request(out, A))
    assert "with another config: its backend runs from" in str(caught.value)


@pytest.mark.parametrize(("first", "then"), [("out", "{tmp}/out"), ("{tmp}/out", "out")], ids=["relative", "absolute"])
def test_the_same_directory_spelled_another_way_is_resumed(tmp_path, monkeypatch, _echo, first, then):
    monkeypatch.chdir(tmp_path)
    _run(_request(first.format(tmp=tmp_path), A))
    _echo.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error", MovedOutputDirWarning)  # it did not move
        again = _run(_request(then.format(tmp=tmp_path), A))
    assert _echo == [] and again.runs[0].reused_from is not None
    assert "stale_paths" not in again.runs[0].reused_from
    assert Path(again.runs[0].reused_from["output_dir"]) == tmp_path / "out"  # recorded in full


def test_another_cache_directory_does_not_stop_a_rerun(tmp_path, monkeypatch, _echo):
    out = tmp_path / "out"
    _run(_request(out, A))
    _echo.clear()
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "another-cache"))  # the venv has the same name there
    again = _run(_request(out, A))
    assert _echo == [] and again.runs[0].reused_from is not None


def test_what_is_not_part_of_a_workload_does_not_stop_it_from_being_reused(tmp_path, _echo):
    out = tmp_path / "out"
    _run(_request(out, A))
    _echo.clear()
    again = _run(_request(out, A, B))  # another workload added
    assert _echo == ["b"] and again.runs[0].reused_from is not None


def test_secrets_are_neither_kept_nor_hashed(tmp_path, _echo):
    out = tmp_path / "out"
    _run(_request(out, A, api_key="one"))
    record = _record(out, "a")
    assert "one" not in WorkloadRecord.path(out / "workloads" / "a").read_text()
    assert record.secrets == ["service.engine.api_key"]
    _echo.clear()
    _run(_request(out, A, api_key="two"))  # another key: the same evaluation
    assert _echo == []


def test_a_workload_left_out_of_the_config_is_left_alone_and_named(tmp_path, caplog):
    out = tmp_path / "out"
    _run(_request(out, A, B))
    with caplog.at_level(logging.INFO, logger="quark_eval"):
        _run(_request(out, A, {"id": "c", "tasks": ["z"]}))
    assert "running c; not in this config, left alone: b" in caplog.text
    assert _record(out, "b").status == "completed"


def test_a_working_directory_no_record_vouches_for_is_cleared(tmp_path):
    out = tmp_path / "out"
    stale = out / "workloads" / "a" / "from_another_tool.json"
    stale.parent.mkdir(parents=True)
    stale.write_text("{}")
    _run(_request(out, A))
    assert not stale.exists() and _record(out, "a").status == "completed"


@pytest.mark.parametrize("relative", [False, True], ids=["absolute", "relative"])
def test_a_moved_output_dir_is_reused_and_says_its_paths_are_stale(tmp_path, monkeypatch, _echo, relative):
    monkeypatch.chdir(tmp_path)
    first, moved = (Path("first"), Path("moved")) if relative else (tmp_path / "first", tmp_path / "moved")
    _run(_request(first, A))
    was = first.resolve()
    shutil.move(first, moved)
    _echo.clear()
    with pytest.warns(MovedOutputDirWarning, match=re.escape(f"a finished in {was}, now {moved}")):
        again = _run(_request(moved, A))
    assert _echo == []
    assert again.runs[0].reused_from["stale_paths"] is True
    assert Path(again.runs[0].reused_from["output_dir"]) == was


def test_a_record_quark_eval_cannot_read_stops_the_run(tmp_path):
    out = tmp_path / "out"
    _run(_request(out, A))
    WorkloadRecord.path(out / "workloads" / "a").write_text("status: [")
    with pytest.raises(ConfigError, match="is not a workload record quark-eval can read"):
        Evaluator().plan(_request(out, A))


def test_a_record_status_outside_the_closed_set_stops_the_run(tmp_path):
    # running, or a run's status (RunStatus): a status a hand edit or another tool made up is not
    # read as one of them.
    out = tmp_path / "out"
    _run(_request(out, A))
    path = WorkloadRecord.path(out / "workloads" / "a")
    path.write_text(path.read_text().replace("status: completed", "status: skipped", 1))
    with pytest.raises(ConfigError, match="is not a workload record quark-eval can read"):
        Evaluator().plan(_request(out, A))


def test_a_dry_run_says_what_it_would_reuse_and_writes_nothing(tmp_path, caplog):
    out = tmp_path / "out"
    with caplog.at_level(logging.INFO, logger="quark_eval"):
        plan = Evaluator().plan(_request(out, A, B))
    assert f"no earlier results in {out}, running all 2" in caplog.text
    assert plan.resume is not None and not (out / "workloads").exists()


def test_the_record_round_trips_as_yaml(tmp_path):
    out = tmp_path / "out"
    _run(_request(out, A))
    data = yaml.safe_load(WorkloadRecord.path(out / "workloads" / "a").read_text())
    assert list(data)[:3] == ["api_version", "id", "status"]
    assert WorkloadRecord.model_validate(data) == _record(out, "a")


def test_fresh_runs_what_finished_again_and_says_what_it_replaces(tmp_path, _echo, caplog):
    out = tmp_path / "out"
    _run(_request(out, A, B))
    _echo.clear()
    replaces = r"this run replaces what a finished \(--fresh\)"
    with caplog.at_level(logging.INFO, logger="quark_eval"), pytest.warns(OutputDirInUseWarning, match=replaces):
        again = Evaluator().run(_request(out, A, B), fresh=["a"])
    assert _echo == ["a"] and again.runs[0].reused_from is None and again.runs[1].reused_from is not None
    assert _record(out, "a").rerun_of == "completed"
    assert "running a; again: a (fresh)" in caplog.text
    _echo.clear()
    with pytest.warns(OutputDirInUseWarning):
        Evaluator().run(_request(out, A, B), fresh=True)
    assert _echo == ["a", "b"]


def test_fresh_takes_a_finished_workload_configured_otherwise(tmp_path, _echo):
    out = tmp_path / "out"
    _run(_request(out, A, B))
    _echo.clear()
    with pytest.warns(OutputDirInUseWarning):
        again = Evaluator().run(_request(out, {**A, "tasks": ["w"]}, B), fresh=["a"])
    assert _echo == ["a"] and again.runs[0].results[0].task == "w"


def test_fresh_names_only_workloads_the_config_has(tmp_path):
    with pytest.raises(ConfigError, match="--fresh nope: no such workload; ids: a, b"):
        Evaluator().plan(_request(tmp_path / "out", A, B), fresh=["nope"])
    plan = Evaluator().plan(_request(tmp_path / "out", A))
    with pytest.raises(ValueError, match="fresh is decided when planning"):
        Evaluator().run(plan, fresh=True)


def test_a_rerun_starts_from_an_empty_directory_and_keeps_the_earlier_logs(tmp_path):
    out = tmp_path / "out"
    FAILING.add("y")
    _run(_request(out, B))
    workdir = out / "workloads" / "b"
    (workdir / "partial.json").write_text("{}")  # what the failed attempt left
    earlier_logs = sorted(p.name for p in (workdir / "_logs").iterdir())
    FAILING.clear()
    _run(_request(out, B))
    assert not (workdir / "partial.json").exists()
    assert sorted(p.name for p in (workdir / "_logs.1").iterdir()) == earlier_logs
    assert (workdir / "_logs").is_dir() and _record(out, "b").status == "completed"


def test_every_earlier_attempts_logs_stay_newest_first(tmp_path):
    # §6.1: the previous attempt's _logs is moved aside as _logs.1, ...; none is overwritten.
    out = tmp_path / "out"
    workdir = out / "workloads" / "b"
    FAILING.add("y")
    attempts = []
    for _ in range(3):
        _run(_request(out, B))
        marker = workdir / "_logs" / "attempt.txt"
        marker.write_text(str(len(attempts)))
        attempts.append(marker.read_text())
    FAILING.clear()
    _run(_request(out, B))
    assert [(workdir / f"_logs.{n}" / "attempt.txt").read_text() for n in (1, 2, 3)] == ["2", "1", "0"]
    assert not (workdir / "_logs.4").exists() and _record(out, "b").status == "completed"


def test_a_plain_resume_does_not_warn_about_the_output_dir(tmp_path):
    out = tmp_path / "out"
    _run(_request(out, A))
    with warnings.catch_warnings():
        warnings.simplefilter("error", OutputDirInUseWarning)
        Evaluator().run(_request(out, A, B))


def test_files_no_record_vouches_for_are_named_before_they_are_cleared(tmp_path):
    out = tmp_path / "out"
    _run(_request(out, A))
    (out / "workloads" / "b").mkdir()
    (out / "workloads" / "b" / "mine.txt").write_text("x")
    unvouched = re.escape(f"the files in {out / 'workloads' / 'b'}, which no workload record vouches")
    with pytest.warns(OutputDirInUseWarning, match=unvouched):
        Evaluator().plan(_request(out, A, B))


def test_an_output_dir_without_records_still_warns_as_before(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "notes.txt").write_text("x")
    with pytest.warns(OutputDirInUseWarning, match="already holds files"):
        Evaluator().plan(_request(out, A))


@pytest.mark.parametrize(("flag", "ran"), [([], []), (["--fresh"], ["a", "b"]), (["--fresh", "b"], ["b"])])
def test_the_command_line_takes_fresh(tmp_path, _echo, flag, ran):
    from click.testing import CliRunner

    from quark_eval.cli import cli

    config = tmp_path / "eval.yaml"
    config.write_text(yaml.safe_dump(_request(tmp_path / "out", A, B).model_dump(mode="json", exclude_none=True)))
    assert CliRunner().invoke(cli, ["run", "-C", str(config)]).exit_code == 0
    _echo.clear()
    outcome = CliRunner().invoke(cli, ["run", "-C", str(config), *flag])
    assert outcome.exit_code == 0, outcome.output
    assert _echo == ran


def test_an_edited_ext_bundle_stops_the_reuse_of_what_finished_with_the_old_one(tmp_path):
    # The bundle's digest is compared like the venv: an edited bundle is another evaluation.
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.yaml").write_text("extensions:\n  - {name: quark_contains, kind: scorer, backends: [nemo]}\n")
    out = tmp_path / "out"
    _run(EvalRequest.model_validate({**_request(out, A).model_dump(exclude_none=True), "ext": str(bundle)}))
    assert _record(out, "a").ran_from["extensions"].startswith("bundle sha256:")
    (bundle / "scorer.py").write_text("# edited after the run\n")
    with pytest.raises(ConfigError, match=r"'a' finished .* its extensions runs from bundle sha256:\w+, not bundle"):
        Evaluator().plan(
            EvalRequest.model_validate({**_request(out, A).model_dump(exclude_none=True), "ext": str(bundle)})
        )


def test_a_record_keeps_the_machine_and_a_reused_run_says_where_it_ran(tmp_path):
    out = tmp_path / "out"
    _run(_request(out, A))
    machine = _record(out, "a").machine
    assert machine is not None and "accelerator" in machine
    again = _run(_request(out, A))
    assert again.runs[0].reused_from is not None and again.runs[0].reused_from["machine"] == machine


def test_fresh_naming_a_workload_that_has_not_finished_is_an_error(tmp_path):
    # It runs anyway, so naming it changes nothing (no silent input).
    out = tmp_path / "out"
    FAILING.add("y")
    _run(_request(out, A, B))
    with pytest.raises(ConfigError, match=r"--fresh b: not finished in .*, so it runs anyway; leave it out of --fresh"):
        Evaluator().plan(_request(out, A, B), fresh=["b"])
    Evaluator().plan(_request(out, A, B), fresh=["a"])  # a finished: fresh means something


def test_a_bare_fresh_where_nothing_finished_warns_that_it_changes_nothing(tmp_path):
    out = tmp_path / "out"
    with pytest.warns(FreshUnusedWarning, match="no workload has finished in"):
        plan = Evaluator().plan(_request(out, A, B), fresh=True)
    assert any(isinstance(w, FreshUnusedWarning) for w in plan.warnings)
    _run(_request(out, A))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FreshUnusedWarning)
        Evaluator().plan(_request(out, A, B), fresh=True)  # a finished: --fresh discards it
