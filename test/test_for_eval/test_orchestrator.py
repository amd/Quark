# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Orchestration: the capability gate (tier 1) and verbatim backend-error relay (tier 2)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.config import ContainersConfig, EvalRequest, engines
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.envs import override_var
from quark_eval.errors import (
    ConfigError,
    EvaluatorMismatchWarning,
    InterpreterOverrideError,
    OutputDirInUseWarning,
    UnmanagedInterpreterWarning,
)
from quark_eval.host import Host, HostSupport
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.registry import BackendRegistry


def _plan(registry, request):
    """``--dry-run``: the request checked and built, nothing run."""
    return RunOrchestrator(registry).plan(request)


def _run(registry, request):
    orchestrator = RunOrchestrator(registry)
    return orchestrator.run(orchestrator.plan(request))


# The fakes run in this interpreter, not a managed venv; the tests about that warning expect it.
pytestmark = [
    pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning"),
    pytest.mark.filterwarnings("ignore::quark_eval.errors.UnvalidatedArgsWarning"),  # extra_args tests
]


class _FakeBackend(BackendAdapter):
    """A backend whose single phase runs an arbitrary Python snippet, so we can drive
    exit codes / stdout / stderr deterministically without a real evaluator."""

    layers = frozenset()

    def pins(self, request, wl):
        return {}

    def __init__(self, name="fake", *, needs_url=False, snippet="pass", env=None):
        self.name = name
        self._needs_url = needs_url
        self._snippet = snippet
        self._env = env or {}

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities(creates_containers=False, needs_url=self._needs_url)

    def build_invocation(self, request, wl, workdir):
        argv = [sys.executable, "-c", self._snippet]
        return Invocation(phases=[Phase(argv=argv, env=self._env)], cwd=workdir)

    def parse_output(self, request, wl, run_dir):  # pragma: no cover - only on success path
        from quark_eval.result import BackendRun

        return BackendRun(backend={"name": self.name}, status="completed")


def _registry(backend):
    reg = BackendRegistry()
    reg._extra[backend.name] = lambda b=backend: b
    return reg


def _request(backend_name, service, tmp_path):
    return EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", **service}}},
            "output_dir": str(tmp_path / "out"),
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": backend_name, "service": "m", "tasks": ["t"]}],
        }
    )


def test_needs_url_gate_fails_before_running(tmp_path):
    # Tier 1: broker pre-validates the one universal requirement, no subprocess spawned.
    be = _FakeBackend("needy", needs_url=True, snippet="raise SystemExit('should not run')")
    r = EvalRequest.model_validate(  # no service, hence no url
        {
            "output_dir": str(tmp_path / "out"),
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "needy", "tasks": ["t"]}],
        }
    )
    with pytest.raises(ValueError, match="served endpoint"):
        _run(_registry(be), r)


def _in_process_request(backend_name, tmp_path):
    return EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "pytorch", "model": "/m"}}},
            "output_dir": str(tmp_path / "out"),
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": backend_name, "service": "m", "tasks": ["t"]}],
        }
    )


def test_an_in_process_service_runs_without_launching_anything(tmp_path):
    be = _FakeBackend("local", snippet="pass")
    assert "via=in-process" in _plan(_registry(be), _in_process_request("local", tmp_path)).overview()
    assert _run(_registry(be), _in_process_request("local", tmp_path)).runs[0].status == "completed"


def test_needs_url_gate_rejects_an_in_process_service(tmp_path):
    be = _FakeBackend("needy", needs_url=True, snippet="raise SystemExit('should not run')")
    with pytest.raises(ValueError, match="served endpoint"):
        _run(_registry(be), _in_process_request("needy", tmp_path))


def test_needs_url_gate_passes_when_url_present(tmp_path):
    be = _FakeBackend("needy", needs_url=True, snippet="pass")
    r = _request("needy", {"url": "http://h/v1"}, tmp_path)
    res = _run(_registry(be), r)
    assert res.runs[0].status == "completed"


class _ContainerBackend(_FakeBackend):
    """A backend that starts containers of its own (a sandbox, say), with or without the labels."""

    def __init__(self, name, *, honors):
        super().__init__(name, snippet="raise SystemExit('should not run')")
        self._honors = honors

    def capabilities(self):
        return Capabilities(creates_containers=True, honors_container_labels=self._honors)


def test_a_backend_whose_containers_would_miss_the_runs_labels_is_refused_on_a_dry_run(tmp_path):
    r = _request("boxed", {"url": "http://h/v1"}, tmp_path)
    r.containers = ContainersConfig(labels={"spur_job_id": "42"})
    with pytest.raises(ConfigError, match="backend 'boxed' starts containers of its own without containers.labels"):
        _plan(_registry(_ContainerBackend("boxed", honors=False)), r)
    assert _plan(_registry(_ContainerBackend("boxed", honors=True)), r)
    r.containers = None  # no labels: nothing for its containers to miss
    assert _plan(_registry(_ContainerBackend("boxed", honors=False)), r)


def test_backend_failure_relayed_verbatim_from_stderr_tail(tmp_path):
    # Tier 2: the broker didn't pre-catch it → relay the backend's own error, tail-first.
    snippet = (
        "import sys; print('noise on stdout'); "
        "sys.stderr.write('Traceback...\\nValueError: the REAL error\\n'); sys.exit(3)"
    )
    be = _FakeBackend("boom", snippet=snippet)
    r = _request("boom", {"url": "http://h/v1"}, tmp_path)
    res = _run(_registry(be), r)
    run = res.runs[0]
    assert run.status == "failed"
    assert "exited 3" in run.error
    assert "ValueError: the REAL error" in run.error  # tail, not truncated preamble
    # full logs persisted; ref points at stderr log
    log = Path(run.raw_backend_output_ref)
    assert log.name == "phase-1.stderr.log" and "ValueError" in log.read_text()
    assert (log.parent / "phase-1.stdout.log").read_text().strip() == "noise on stdout"
    assert run.provenance["phase_logs"] == str(log.parent)


def test_a_successful_phase_keeps_its_output_too(tmp_path):
    snippet = "import sys; print('progress on stdout'); sys.stderr.write('INFO provider in use: cuda\\n')"
    be = _FakeBackend("chatty", needs_url=True, snippet=snippet)
    r = _request("chatty", {"url": "http://h/v1"}, tmp_path)
    run = _run(_registry(be), r).runs[0]
    assert run.status == "completed"
    logs = Path(run.provenance["phase_logs"])
    assert (logs / "phase-1.stdout.log").read_text().strip() == "progress on stdout"
    assert "INFO provider in use: cuda" in (logs / "phase-1.stderr.log").read_text()


def test_an_earlier_runs_phase_logs_do_not_linger(tmp_path):
    be = _FakeBackend("rerun", needs_url=True, snippet="print('now')")
    r = _request("rerun", {"url": "http://h/v1"}, tmp_path)
    stale = Path(r.output_dir) / "workloads" / "rerun" / "_logs" / "phase-9.stdout.log"
    stale.parent.mkdir(parents=True)
    stale.write_text("from an earlier run")
    with pytest.warns(OutputDirInUseWarning):
        _run(_registry(be), r)
    assert not stale.exists() and (stale.parent / "phase-1.stdout.log").read_text().strip() == "now"


def test_backend_failure_falls_back_to_stdout_when_stderr_empty(tmp_path):
    snippet = "import sys; print('fatal on stdout only'); sys.exit(2)"
    be = _FakeBackend("boom2", snippet=snippet)
    r = _request("boom2", {"url": "http://h/v1"}, tmp_path)
    run = _run(_registry(be), r).runs[0]
    assert run.status == "failed"
    assert "fatal on stdout only" in run.error


@pytest.mark.parametrize("inherited", [None, "cp1252"])
def test_backend_output_is_read_as_utf8_and_bytes_that_are_not_do_not_fail_the_run(tmp_path, monkeypatch, inherited):
    # An inherited PYTHONIOENCODING outranks UTF-8 mode: the backend must print UTF-8 regardless.
    if inherited:
        monkeypatch.setenv("PYTHONIOENCODING", inherited)
    snippet = (
        "import sys; sys.stderr.write('caf\\u00e9 '); sys.stderr.flush(); "
        "sys.stderr.buffer.write('\\u2192 '.encode() + b'\\xff\\n'); "
        "sys.stderr.flush(); print('\\u2500\\u2500 done'); sys.exit(4)"
    )
    be = _FakeBackend("bytes", snippet=snippet)
    run = _run(_registry(be), _request("bytes", {"url": "http://h/v1"}, tmp_path)).runs[0]
    assert run.status == "failed"
    assert "caf\u00e9 \u2192 \ufffd" in run.error
    log = Path(run.raw_backend_output_ref)
    assert (log.parent / "phase-1.stdout.log").read_text(encoding="utf-8").strip() == "\u2500\u2500 done"


def test_registry_unknown_backend_raises_with_available_list():
    reg = BackendRegistry()
    with pytest.raises(KeyError, match="Unknown backend"):
        reg.resolve("does-not-exist")


def test_dry_run_builds_without_executing(tmp_path):
    be = _FakeBackend("dry", snippet="raise SystemExit('must not execute')")
    r = _request("dry", {"url": "http://h/v1"}, tmp_path)
    plan = _plan(_registry(be), r)  # no subprocess: the snippet would fail
    assert plan.workload("dry").phases[0].argv[-1] == "raise SystemExit('must not execute')"
    assert not (tmp_path / "out").exists()  # no result file, no workdir


class _NoEnvBackend(_FakeBackend):
    """A backend whose interpreter cannot run it: ``python`` exists, but is not Python 3, which
    only running it shows (a missing one fails the plan; see the interpreter override tests)."""

    def __init__(self, name, python, **kw):
        super().__init__(name, **kw)
        self._python = python

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=self._python, backend=self.name)


def test_a_backend_whose_env_cannot_be_built_fails_alone(tmp_path, make_venv):
    python = make_venv(tmp_path / "venv", startup="os._exit(0)")  # runs, but prints no Python version
    broken = _NoEnvBackend("broken", python, snippet="raise SystemExit('must not execute')")
    fine = _FakeBackend("fine")
    reg = BackendRegistry()
    reg._extra = {"broken": lambda: broken, "fine": lambda: fine}
    r = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": "http://h/v1"}}},
            "output_dir": str(tmp_path / "out"),
            "workloads": [
                {"runtime": {"kind": "subprocess"}, "backend": "broken", "service": "m", "tasks": ["t"]},
                {"runtime": {"kind": "subprocess"}, "backend": "fine", "service": "m", "tasks": ["t"]},
            ],
        }
    )
    runs = _run(reg, r).runs
    assert [run.status for run in runs] == ["failed", "completed"]
    assert f"QUARK_EVAL_BROKEN_PYTHON={python} is not a working Python 3 interpreter" in runs[0].error


class _UnwritableEnv(EnvSpec):
    def ensure(self) -> Path:
        raise PermissionError(13, "Permission denied", "/cache/envs")


class _UnwritableEnvBackend(_FakeBackend):
    def native_env(self, wl=None, svc=None):
        return _UnwritableEnv(python=Path(sys.executable), backend=self.name)


def test_an_os_error_while_preparing_a_backend_fails_it_alone(tmp_path):
    reg = BackendRegistry()
    reg._extra = {"broken": lambda: _UnwritableEnvBackend("broken"), "fine": lambda: _FakeBackend("fine")}
    r = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": "http://h/v1"}}},
            "output_dir": str(tmp_path / "out"),
            "workloads": [
                {"runtime": {"kind": "subprocess"}, "backend": "broken", "service": "m", "tasks": ["t"]},
                {"runtime": {"kind": "subprocess"}, "backend": "fine", "service": "m", "tasks": ["t"]},
            ],
        }
    )
    runs = _run(reg, r).runs
    assert [run.status for run in runs] == ["failed", "completed"]
    assert "Permission denied" in runs[0].error


class _ElsewhereBackend(_FakeBackend):
    """A backend whose evaluator does not run on this host."""

    unsupported_hosts = {Host.current().name: "its evaluator needs another OS."}


def test_a_backend_declares_its_hosts_like_every_pluggable_part():
    assert issubclass(BackendAdapter, HostSupport) and BackendAdapter.host_support_kind == "backend"


@pytest.mark.parametrize("how", [_plan, _run], ids=["dry run", "run"])
def test_a_backend_that_does_not_run_on_this_host_is_rejected_before_any_work(tmp_path, how):
    be = _ElsewhereBackend("elsewhere", snippet="raise SystemExit('must not execute')")
    r = _request("elsewhere", {"url": "http://h/v1"}, tmp_path)
    with pytest.raises(ValueError, match=f"backend 'elsewhere' does not run on {Host.current().name}: its evaluator"):
        how(_registry(be), r)
    assert not (tmp_path / "out").exists()


def test_dry_run_does_not_build_the_env(tmp_path, monkeypatch):
    monkeypatch.setattr(EnvSpec, "ensure", lambda self: pytest.fail("a dry run built the env"))
    r = _request("fine", {"url": "http://h/v1"}, tmp_path)
    assert _plan(_registry(_FakeBackend("fine")), r).workload("fine").interpreter.python == Path(sys.executable)


def test_sglang_on_a_subprocess_is_rejected_before_any_work_and_points_at_docker(tmp_path):
    be = _FakeBackend("needy", needs_url=True, snippet="raise SystemExit('should not run')")
    r = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "sglang", "model": "/m"}, "runtime": {"kind": "subprocess"}}},
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "needy", "service": "m", "tasks": ["t"]}],
            "output_dir": str(tmp_path),
        }
    )
    with pytest.raises(NotImplementedError, match="does not run on runtime.kind 'subprocess'.*runtime.kind: docker"):
        _plan(_registry(be), r)  # a run plans first, so it is rejected the same
    assert not (tmp_path / "needy").exists()


@pytest.mark.skipif(
    Host.current().name in DockerRuntime.unsupported_hosts,
    reason=f"the docker runtime does not run on {Host.current().name}: planning refuses it there",
)
def test_sglang_on_docker_is_planned_without_starting_anything(tmp_path):
    be = _FakeBackend("needy", needs_url=True, snippet="raise SystemExit('should not run')")
    r = EvalRequest.model_validate(
        {
            "services": {
                "m": {
                    "engine": {"type": "sglang", "model": "/m"},
                    "runtime": {"kind": "docker", "image": "lmsysorg/sglang"},
                }
            },
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "needy", "service": "m", "tasks": ["t"]}],
            "output_dir": str(tmp_path),
        }
    )
    _plan(_registry(be), r)
    assert not (tmp_path / "needy").exists()


@pytest.mark.skipif(
    Host.current().name in DockerRuntime.unsupported_hosts,
    reason=f"the docker runtime does not run on {Host.current().name}: planning refuses it there",
)
def test_sglang_with_an_api_key_is_rejected_when_planning_not_when_starting(tmp_path):
    be = _FakeBackend("needy", needs_url=True, snippet="raise SystemExit('should not run')")
    r = EvalRequest.model_validate(
        {
            "services": {
                "m": {
                    "engine": {"type": "sglang", "model": "/m", "api_key": "sk-secret"},
                    "runtime": {"kind": "docker", "image": "lmsysorg/sglang"},
                }
            },
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "needy", "service": "m", "tasks": ["t"]}],
            "output_dir": str(tmp_path),
        }
    )
    with pytest.raises(ValueError, match="engine.api_key is not supported for engine.type sglang") as raised:
        _plan(_registry(be), r)  # a dry run plans too, so it is rejected the same, before any container
    assert "sk-secret" not in str(raised.value)
    assert not (tmp_path / "needy").exists()


def _with_env(request, env):
    request.workloads[0].runtime.env = env
    return request


def test_workload_env_reaches_the_backend_and_wins_over_the_adapter(tmp_path):
    check = (
        "import os, sys; "
        "sys.exit(0 if (os.environ['HF_ALLOW_CODE_EVAL'], os.environ['WHO']) == ('1', 'user') else 'bad env')"
    )
    be = _FakeBackend("envy", snippet=check, env={"WHO": "adapter"})
    r = _with_env(_request("envy", {"url": "http://h/v1"}, tmp_path), {"HF_ALLOW_CODE_EVAL": "1", "WHO": "user"})
    result = _run(_registry(be), r)
    assert result.runs[0].status == "completed"


def test_another_pythons_path_does_not_reach_the_backend_unless_the_workload_sets_it(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/opt/python/lib/python3.14/site-packages")
    absent = "import os, sys; sys.exit(0 if 'PYTHONPATH' not in os.environ else 'leaked')"
    be = _FakeBackend("clean", snippet=absent)
    assert _run(_registry(be), _request("clean", {"url": "http://h/v1"}, tmp_path)).runs[0].status == ("completed")
    chosen = "import os, sys; sys.exit(0 if os.environ['PYTHONPATH'] == '/mine' else 'lost')"
    be = _FakeBackend("chosen", snippet=chosen)
    r = _with_env(_request("chosen", {"url": "http://h/v1"}, tmp_path), {"PYTHONPATH": "/mine"})
    assert _run(_registry(be), r).runs[0].status == "completed"  # next to the first, replacing nothing


def test_dry_run_shows_workload_env_with_secrets_masked(tmp_path):
    be = _FakeBackend("dry")
    r = _with_env(_request("dry", {"url": "http://h/v1"}, tmp_path), {"HF_ALLOW_CODE_EVAL": "1", "HF_TOKEN": "s3cret"})
    plan = _plan(_registry(be), r)
    out = plan.commands()
    assert plan.workload("dry").workload.runtime.env["HF_TOKEN"] == "s3cret"  # the plan holds the exact values
    assert "env: HF_ALLOW_CODE_EVAL=1 HF_TOKEN=***" in out and "s3cret" not in out


def _echo_request(tmp_path):
    return EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": "http://h/v1"}}},
            "output_dir": str(tmp_path / "out"),
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "service": "m", "tasks": ["t"]}],
        }
    )


@pytest.fixture
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)


def test_an_overridden_interpreter_is_warned_about_and_recorded(tmp_path, monkeypatch, _cache):
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", sys.executable)
    message = f"backend 'echo' runs in QUARK_EVAL_ECHO_PYTHON={sys.executable}, not its pinned quark-eval venv"
    with pytest.warns(UnmanagedInterpreterWarning, match=re.escape(message) + ".*may not be reproducible"):
        [run] = _run(None, _echo_request(tmp_path)).runs
    assert run.status == "completed"
    assert run.provenance["unmanaged_interpreter"] == sys.executable


def test_an_overridden_interpreter_with_another_evaluator_is_warned_about(tmp_path, monkeypatch, _cache):
    seen = []

    def unchecked(adapter, python):
        seen.append((adapter.name, python))
        return "backend 'echo': its args were checked against another one"

    monkeypatch.setattr("quark_eval.orchestrator.unchecked", unchecked)
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", sys.executable)
    with pytest.warns(EvaluatorMismatchWarning, match="backend 'echo': its args were checked against another one"):
        plan = _plan(None, _echo_request(tmp_path))
    assert seen == [("echo", Path(sys.executable))]
    assert [type(w) for w in plan.warnings] == [UnmanagedInterpreterWarning, EvaluatorMismatchWarning]


def test_the_managed_venv_is_not_compared_with_the_checked_evaluator(tmp_path, monkeypatch, _cache):
    monkeypatch.setattr("quark_eval.orchestrator.unchecked", lambda adapter, python: pytest.fail("compared"))
    assert _plan(None, _echo_request(tmp_path)).warnings == ()


def test_a_dry_run_warns_about_an_override_too(tmp_path, monkeypatch, _cache):
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", sys.executable)
    with pytest.warns(UnmanagedInterpreterWarning, match="not its pinned quark-eval venv"):
        plan = _plan(None, _echo_request(tmp_path))
    assert [type(w) for w in plan.warnings] == [UnmanagedInterpreterWarning]


def test_the_managed_venv_gets_no_warning(tmp_path, _cache):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _plan(None, _echo_request(tmp_path)).warnings == ()


def _fake_python(tmp_path, venv_version=None, executable=True):
    """An interpreter file where a virtualenv has it, for the checks that only read the file
    system (it would not run): in a virtualenv whose pyvenv.cfg records ``venv_version``, if
    given. Not ``executable``: a file this OS would not start (no executable bit, and no
    extension Windows starts)."""
    root = tmp_path / "venv"
    python = root / (Host.current().venv_python if executable else "python")
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_text("not a program\n")
    python.chmod(0o755 if executable else 0o644)
    if venv_version is not None:
        (root / "pyvenv.cfg").write_text(f"home = /usr/bin\nversion = {venv_version}\n")
    return python


@pytest.mark.parametrize(
    ("make", "problem"),
    [
        pytest.param(lambda tmp: tmp / "nope" / "bin" / "python", "does not exist.", id="missing"),
        pytest.param(lambda tmp: tmp, "is not an executable file", id="directory"),
        pytest.param(lambda tmp: _fake_python(tmp, executable=False), "is not an executable file", id="not-executable"),
        pytest.param(
            lambda tmp: _fake_python(tmp, venv_version="2.7.18"),
            "is not a working Python 3 interpreter: its pyvenv.cfg says Python 2.7.18",
            id="python-2-venv",
        ),
    ],
)
def test_a_plan_rejects_an_override_a_run_would_reject(tmp_path, monkeypatch, _cache, make, problem):
    python = make(tmp_path)
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", str(python))
    with pytest.raises(InterpreterOverrideError) as raised:
        _plan(None, _echo_request(tmp_path))
    assert str(raised.value).startswith(f"QUARK_EVAL_ECHO_PYTHON={python} {problem}")
    assert not (tmp_path / "out").exists()  # rejected before anything


def test_a_plan_checks_an_override_without_running_anything(tmp_path, monkeypatch, _cache):
    python = _fake_python(tmp_path, venv_version="3.12.11")  # would fail a run: it prints no version
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", str(python))

    def no_process(*args, **kwargs):
        raise AssertionError(f"planning started a process: {args[0] if args else kwargs}")

    monkeypatch.setattr("subprocess.run", no_process)
    monkeypatch.setattr("subprocess.Popen", no_process)
    with pytest.warns(UnmanagedInterpreterWarning, match="not its pinned quark-eval venv"):
        _plan(None, _echo_request(tmp_path))


class _MainCommand(_FakeBackend):
    """A fake whose one phase is its main command, so it takes extra_args."""

    def build_invocation(self, request, wl, workdir):
        inv = super().build_invocation(request, wl, workdir)
        inv.phases[0].takes_extra_args = True
        return inv


@pytest.mark.parametrize(("snippet", "status"), [("pass", "completed"), ("raise SystemExit(3)", "failed")])
def test_extra_args_are_recorded_on_the_run(tmp_path, snippet, status):
    r = _request("main", {"url": "http://h/v1"}, tmp_path)
    r.workloads[0].extra_args = ["--seed", "7"]
    [run] = _run(_registry(_MainCommand("main", snippet=snippet)), r).runs
    assert run.status == status and run.provenance["extra_args"] == ["--seed", "7"]


def test_a_run_without_extra_args_records_none(tmp_path):
    [run] = _run(_registry(_MainCommand("main")), _request("main", {"url": "http://h/v1"}, tmp_path)).runs
    assert "extra_args" not in run.provenance


class _Configured(_MainCommand):
    """A main command that also gets a generated config file, as nemo's config mode does."""

    def __init__(self, name, config, **kw):
        super().__init__(name, **kw)
        self._config = config

    def build_invocation(self, request, wl, workdir):
        inv = super().build_invocation(request, wl, workdir)
        inv.phases[0].generated_files = {workdir / "native.yaml": self._config}
        return inv


def _hash(tmp_path, backend, extra_args=()):
    r = _request(backend.name, {"url": "http://h/v1"}, tmp_path)
    r.workloads[0].extra_args = list(extra_args)
    shutil.rmtree(Path(r.output_dir) / EvalRequest.WORKLOADS_DIR, ignore_errors=True)  # run it, don't reuse it
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OutputDirInUseWarning)  # each call reuses the same output_dir
        [run] = _run(_registry(backend), r).runs
    return run


@pytest.mark.parametrize("snippet", ["pass", "raise SystemExit(3)"])
def test_the_run_records_the_hash_of_the_command_that_ran(tmp_path, snippet):
    run = _hash(tmp_path, _Configured("main", "a: 1\n", snippet=snippet), ["--seed", "7"])
    workdir = tmp_path / "out" / "workloads" / "main"
    command = [[sys.executable, "-c", snippet, "--seed", "7"], [[str(workdir / "native.yaml"), "a: 1\n"]]]
    assert run.backend["argv_sha256"] == hashlib.sha256(json.dumps(command).encode()).hexdigest()


def test_the_hash_tells_apart_what_the_task_names_do_not(tmp_path):
    base = _hash(tmp_path, _Configured("main", "a: 1\n")).backend["argv_sha256"]
    assert _hash(tmp_path, _Configured("main", "a: 2\n")).backend["argv_sha256"] != base  # another config file
    assert _hash(tmp_path, _Configured("main", "a: 1\n"), ["--seed", "7"]).backend["argv_sha256"] != base


class _ReportingBackend(_FakeBackend):
    """A fake that writes its workload's tasks to a report in its workdir and points its run at it."""

    def build_invocation(self, request, wl, workdir):
        self._snippet = f"open('report.txt', 'w').write({','.join(wl.tasks)!r})"
        return super().build_invocation(request, wl, workdir)

    def parse_output(self, request, wl, run_dir):
        from quark_eval.result import BackendRun

        return BackendRun(
            backend={"name": self.name}, status="completed", raw_backend_output_ref=str(run_dir / "report.txt")
        )


def _workloads(tmp_path, *workloads):
    """A request of fake workloads, each a backend name or a ``(backend, id)`` pair; tasks number them."""
    wls = [
        {"runtime": {"kind": "subprocess"}, "backend": w}
        if isinstance(w, str)
        else {"runtime": {"kind": "subprocess"}, "backend": w[0], "id": w[1]}
        for w in workloads
    ]
    for n, wl in enumerate(wls):
        wl["tasks"] = [f"t{n}"]
    return EvalRequest.model_validate({"output_dir": str(tmp_path / "out"), "workloads": wls})


def _run_all(tmp_path, *workloads):
    reg = BackendRegistry()
    reg._extra = {name: (lambda n=name: _ReportingBackend(n)) for name in ("fake", "other")}
    return _run(reg, _workloads(tmp_path, *workloads)).runs


def test_a_repeated_backend_gets_a_numbered_workdir_each(tmp_path):
    runs = _run_all(tmp_path, "fake", "fake")
    out = tmp_path / "out" / "workloads"
    assert (out / "fake-1" / "report.txt").exists() and (out / "fake-2" / "report.txt").exists()
    assert not (out / "fake").exists()
    assert [run.id for run in runs] == ["fake-1", "fake-2"]


def test_a_backend_used_once_keeps_its_plain_workdir(tmp_path):
    runs = _run_all(tmp_path, "fake", "other", "fake")
    out = tmp_path / "out" / "workloads"
    assert (out / "other" / "report.txt").exists() and not (out / "other-1").exists()
    assert [run.id for run in runs] == ["fake-1", "other", "fake-2"]


def test_a_workload_with_an_id_runs_in_a_workdir_of_that_name(tmp_path):
    runs = _run_all(tmp_path, ("fake", "llama"), ("fake", "qwen"))
    out = tmp_path / "out" / "workloads"
    assert sorted(p.name for p in out.iterdir() if p.is_dir()) == ["llama", "qwen"]
    assert [run.id for run in runs] == ["llama", "qwen"]


def test_an_id_named_like_quark_evals_own_files_cannot_take_their_place(tmp_path):
    # Workdirs live under output_dir/workloads/, so these ids are ordinary directories there.
    ids = ["quark_eval_result.yaml", "logs"]
    runs = _run_all(tmp_path, *(("fake", i) for i in ids))
    assert [run.id for run in runs] == ids and all(run.status == "completed" for run in runs)
    assert (tmp_path / "out" / "quark_eval_result.yaml").is_file()
    assert sorted(p.name for p in (tmp_path / "out" / "workloads").iterdir()) == sorted(ids)


def test_each_run_points_at_its_own_workloads_output(tmp_path):
    runs = _run_all(tmp_path, "fake", ("fake", "named"), "fake")
    assert [Path(run.raw_backend_output_ref).parent.name for run in runs] == ["fake-1", "named", "fake-3"]
    assert [Path(run.raw_backend_output_ref).read_text() for run in runs] == ["t0", "t1", "t2"]


def test_a_failed_run_keeps_its_logs_in_its_own_workdir_and_its_id(tmp_path):
    reg = _registry(_FakeBackend("fake", snippet="import sys; sys.exit('boom')"))
    runs = _run(reg, _workloads(tmp_path, "fake", "fake")).runs
    assert [run.id for run in runs] == ["fake-1", "fake-2"]
    logs = [Path(run.raw_backend_output_ref).parent for run in runs]  # <workdir>/_logs
    assert [d.name for d in logs] == ["_logs", "_logs"]
    assert [d.parent.name for d in logs] == ["fake-1", "fake-2"]


def test_the_plan_and_dry_run_name_a_workload_by_its_id(tmp_path):
    reg = _registry(_FakeBackend("fake"))
    plan = _plan(reg, _workloads(tmp_path, "fake", ("fake", "qwen")))
    assert "• fake (fake-1)" in plan.overview() and "• fake (qwen)" in plan.overview()
    assert "backend 'fake', workload 'qwen'" in plan.commands()
    assert plan.workload("qwen").workdir == tmp_path / "out" / "workloads" / "qwen"
    assert not (tmp_path / "out").exists()  # a dry run creates nothing


def test_a_lone_workload_is_shown_as_just_its_backend(tmp_path):
    plan = _plan(_registry(_FakeBackend("fake")), _workloads(tmp_path, "fake"))
    assert "• fake     →" in plan.overview() and "backend 'fake' ──" in plan.commands()


def test_the_plan_is_logged_and_the_run_runs_what_was_planned(tmp_path, caplog):
    be = _FakeBackend("fake", snippet="open('argv.txt', 'w').write(__import__('sys').argv[0])")
    plan = _plan(_registry(be), _workloads(tmp_path, "fake"))
    with caplog.at_level("INFO", logger="quark_eval"):
        result = RunOrchestrator(_registry(be)).run(plan)
    assert result.runs[0].status == "completed"
    assert plan.workload("fake").phases[0].argv[:2] == [sys.executable, "-c"]
    assert f"wrote {result.path}" in caplog.text and f"effective config in {result.snapshot_path}" in caplog.text


# ---- interpreter overrides of engines ---------------------------------------------------


@pytest.mark.parametrize("engine", ["api", "pytorch", "onnxruntime", "onnxruntime-genai"])
def test_an_override_for_an_engine_with_no_process_of_its_own_is_refused(tmp_path, monkeypatch, engine):
    # Set for the whole environment, so it is refused whether or not this request uses the engine.
    monkeypatch.setenv(override_var(engine), "/x/bin/python")
    r = _request("fake", {"url": "http://h/v1"}, tmp_path)
    with pytest.raises(
        ConfigError, match=f"{override_var(engine)} is set, but the {engine!r} engine has no interpreter"
    ):
        _plan(_registry(_FakeBackend("fake")), r)  # a run plans first, so it is refused the same
    assert not (tmp_path / "out").exists()  # refused before any work


def test_the_refusal_says_what_to_set_instead(tmp_path, monkeypatch):
    monkeypatch.setenv(override_var("pytorch"), "/x/bin/python")
    r = _request("fake", {"url": "http://h/v1"}, tmp_path)
    with pytest.raises(ValueError, match=r"set the backend's variable instead \(QUARK_EVAL_<BACKEND>_PYTHON"):
        _plan(_registry(_FakeBackend("fake")), r)
    monkeypatch.delenv(override_var("pytorch"))
    monkeypatch.setenv(override_var("api"), "/x/bin/python")
    with pytest.raises(ValueError, match="a server you run yourself, so quark-eval starts no process"):
        _plan(_registry(_FakeBackend("fake")), r)


def test_every_refused_variable_is_reported_at_once(tmp_path, monkeypatch):
    for engine in ("api", "onnxruntime"):
        monkeypatch.setenv(override_var(engine), "/x/bin/python")
    r = _request("fake", {"url": "http://h/v1"}, tmp_path)
    with pytest.raises(ValueError) as caught:
        _plan(_registry(_FakeBackend("fake")), r)
    assert "QUARK_EVAL_API_PYTHON" in str(caught.value) and "QUARK_EVAL_ONNXRUNTIME_PYTHON" in str(caught.value)


def test_a_served_engine_that_builds_an_environment_may_have_an_interpreter_override(tmp_path, monkeypatch):
    monkeypatch.setenv(override_var("vllm"), "/x/bin/python")
    r = _request("fake", {"url": "http://h/v1"}, tmp_path)
    _plan(_registry(_FakeBackend("fake")), r)


def test_an_empty_override_for_a_refused_engine_is_unset(tmp_path, monkeypatch):
    monkeypatch.setenv(override_var("api"), "")
    r = _request("fake", {"url": "http://h/v1"}, tmp_path)
    _plan(_registry(_FakeBackend("fake")), r)


def test_no_backend_shares_a_name_with_an_engine():
    # Both read QUARK_EVAL_<NAME>_PYTHON, so a shared name would make one variable mean two things.
    assert not set(BackendRegistry().available()) & set(engines.types())


def test_a_relative_override_runs_from_the_workloads_own_directory(tmp_path, monkeypatch, _cache, make_venv):
    # Planning and the checks resolve it where quark-eval started; the phase runs in the
    # workload's directory, where the relative path would name nothing.
    make_venv(tmp_path / "v3")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", str(Path("v3") / Host.current().venv_python))
    with pytest.warns(UnmanagedInterpreterWarning):
        result = _run(None, _echo_request(tmp_path))
    assert [run.status for run in result.runs] == ["completed"]
    assert (tmp_path / "out" / "quark_eval_result.yaml").is_file()


def test_each_interpreter_is_made_usable_once_per_run(tmp_path, monkeypatch, _cache):
    started = []
    real_run = subprocess.run

    def run(argv, *args, **kwargs):
        if "import sys; print(sys.version_info[0])" in argv:
            started.append(argv[0])
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr("subprocess.run", run)
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", sys.executable)
    request = _echo_request(tmp_path)
    request.workloads.append(request.workloads[0].model_copy(update={"id": "echo-2"}))
    with pytest.warns(UnmanagedInterpreterWarning):
        result = _run(None, request)
    assert [run.status for run in result.runs] == ["completed", "completed"]
    assert started == [sys.executable]  # checked for the first workload only


class _Unparsable(_FakeBackend):
    """Runs fine, then cannot read what its evaluator wrote."""

    def parse_output(self, request, wl, run_dir):
        raise KeyError("results")


class _Unstartable(_FakeBackend):
    """A phase whose program does not exist, so it cannot start at all."""

    def build_invocation(self, request, wl, workdir):
        return Invocation(phases=[Phase(argv=[str(workdir / "no-such-program")])], cwd=workdir)


@pytest.mark.parametrize(
    ("broken", "error"),
    [
        pytest.param(_Unparsable("broken"), "backend 'broken' failed: KeyError: 'results'", id="unparsable"),
        pytest.param(_Unstartable("broken"), "backend 'broken' failed: FileNotFoundError", id="unstartable"),
    ],
)
def test_a_workload_that_fails_in_the_backend_fails_alone_and_the_result_is_written(tmp_path, broken, error):
    reg = BackendRegistry()
    reg._extra = {"broken": lambda: broken, "fine": lambda: _FakeBackend("fine")}
    r = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": "http://h/v1"}}},
            "output_dir": str(tmp_path / "out"),
            "workloads": [
                {"runtime": {"kind": "subprocess"}, "backend": "broken", "service": "m", "tasks": ["t"]},
                {"runtime": {"kind": "subprocess"}, "backend": "fine", "service": "m", "tasks": ["t"]},
            ],
        }
    )
    result = _run(reg, r)
    assert [run.status for run in result.runs] == ["failed", "completed"]
    assert result.runs[0].error.startswith(error)
    assert (tmp_path / "out" / "quark_eval_result.yaml").is_file()


def _runtime_request(tmp_path, runtime):
    return EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": "http://h/v1"}}},
            "output_dir": str(tmp_path / "out"),
            "workloads": [{"backend": "fake", "id": "w", "service": "m", "tasks": ["t"], "runtime": runtime}],
        }
    )


def test_a_subprocess_runtime_runs_the_backend_in_its_managed_venv_and_the_plan_says_so(tmp_path):
    request = _runtime_request(tmp_path, {"kind": "subprocess"})
    registry = _registry(_FakeBackend("fake"))
    assert "  runtime: subprocess" in _plan(registry, request).commands()
    assert [run.status for run in _run(registry, request).runs] == ["completed"]


def test_a_runtime_env_reaches_the_backend_and_is_shown_and_recorded(tmp_path):
    snippet = "import os, sys; sys.exit(0 if (os.environ['A'], os.environ['B']) == ('runtime', 'runtime') else 3)"
    request = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": "http://h/v1"}}},
            "output_dir": str(tmp_path / "out"),
            "workloads": [
                {
                    "backend": "fake",
                    "service": "m",
                    "tasks": ["t"],
                    "runtime": {"kind": "subprocess", "env": {"A": "runtime", "B": "runtime", "SOME_TOKEN": "s3cret"}},
                }
            ],
        }
    )
    registry = _registry(_FakeBackend("fake", snippet=snippet))
    shown = _plan(registry, request).commands()
    assert "A=runtime B=runtime SOME_TOKEN=***" in shown and "s3cret" not in shown
    result = _run(registry, request)
    assert [run.status for run in result.runs] == ["completed"]
    environ = Path(result.runs[0].provenance["environment"]["environ"]).read_text()
    assert "A=runtime" in environ.splitlines() and "B=runtime" in environ.splitlines()
