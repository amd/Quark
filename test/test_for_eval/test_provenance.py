# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What each component of a run ran from, recorded by the core for every backend and launched
server (QUARK-1725): the interpreter and its lock digest, the versions that define the results,
everything installed, and the environment quark-eval chose. And which run it was and when it ran
(QUARK-1343): its ``run_id`` and ``timing``."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import threading
import time
import types
import warnings
from datetime import UTC, datetime, timedelta
from importlib.metadata import version
from pathlib import Path

import pytest

from quark_eval import envs, orchestrator, provenance
from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.config import EvalRequest, ServiceConfig
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.envs import InstalledPackages, ProcessEnvironment, Venv, VenvCache
from quark_eval.errors import OutputDirInUseWarning, UnvalidatedArgsWarning
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.overrides import REDACTED
from quark_eval.provenance import RanFrom, Timing, machine, new_run_id
from quark_eval.registry import BackendRegistry
from quark_eval.result import BackendRun, QuarkResult

pytestmark = pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")

PYTEST = version("pytest")


# ---- the environment quark-eval chooses --------------------------------------------------


def test_the_changes_are_what_differs_from_the_base():
    base = {"PYTHONPATH": "/elsewhere", "PYTHONUTF8": "1", "HOME": "/h"}
    changes = ProcessEnvironment(base).changes()
    assert changes == {"set": {"PYTHONIOENCODING": "utf-8"}, "removed": {"PYTHONPATH": "/elsewhere"}}
    assert ProcessEnvironment(base).environ() == {"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "HOME": "/h"}


def test_what_the_user_sets_back_is_not_quark_evals_choice():
    base = {"PYTHONPATH": "/elsewhere"}
    kept = {"PYTHONPATH": "/mine", "PYTHONIOENCODING": "latin-1"}
    assert ProcessEnvironment(base).changes(kept) == {"set": {"PYTHONUTF8": "1"}}


def test_nothing_changed_is_nothing_recorded():
    assert ProcessEnvironment({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}).changes() == {}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="LD_LIBRARY_PATH is the Linux loader's")
def test_a_managed_venvs_rocm_runtime_comes_first_for_a_backend_too(tmp_path, monkeypatch):
    """A venv built from AMD's rocm-sdk wheels gets its own ROCm libraries first, whoever runs it,
    and the change is recorded like any other; quark-eval asks the venv once."""
    venv = Venv(tmp_path / "lm-eval-0123456789ab-rocm")
    venv.python.parent.mkdir(parents=True)
    venv.python.symlink_to(sys.executable)
    lib = tmp_path / "rocm" / "lib"
    lib.mkdir(parents=True)
    asked = []

    def run(argv, **kwargs):
        asked.append(argv)
        return subprocess.CompletedProcess(argv, 0, f"{lib}\n", "")

    monkeypatch.setattr(envs, "_ROCM_LIBRARIES", {})
    monkeypatch.setattr(envs.subprocess, "run", run)
    base = {"LD_LIBRARY_PATH": "/opt/rocm/lib", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    environment = ProcessEnvironment(base, venv)
    assert environment.environ()["LD_LIBRARY_PATH"] == os.pathsep.join([str(lib), "/opt/rocm/lib"])
    assert environment.changes() == {"set": {"LD_LIBRARY_PATH": os.pathsep.join([str(lib), "/opt/rocm/lib"])}}
    assert environment.changes({"LD_LIBRARY_PATH": "/mine"}) == {}
    assert "LD_LIBRARY_PATH" not in ProcessEnvironment({}, None).environ()  # the user's own interpreter
    monkeypatch.setattr(os, "environ", {**base})
    assert orchestrator._merge_env({"X": "1"}, venv)["LD_LIBRARY_PATH"].startswith(str(lib))
    assert len(asked) == 1


# ---- what is installed ---------------------------------------------------------------------


def test_installed_versions_by_canonical_name():
    listed = InstalledPackages(
        "Lm_Eval @ git+https://github.com/x/lm-evaluation-harness@d6de8164\n"
        "torch==2.14.1+cpu\n"
        "-e /src/plugin\n"
        "# a comment\n"
        "transformers == 5.10.1\n"
    )
    assert listed.versions() == {
        "lm-eval": "git+https://github.com/x/lm-evaluation-harness@d6de8164",
        "torch": "2.14.1+cpu",
        "transformers": "5.10.1",
    }
    assert listed.version("lm.eval") == listed.version("LM-EVAL") and listed.version("vllm") is None


def test_this_interpreter_lists_what_it_has():
    assert InstalledPackages.of(Path(sys.executable)).version("pytest") == PYTEST


def test_a_venv_names_the_digest_of_its_lock(tmp_path):
    assert Venv(tmp_path / "lm-eval-0123456789ab-rocm").lock_digest == "0123456789ab"
    assert Venv(tmp_path / "echo-0123456789ab").lock_digest == "0123456789ab"
    assert Venv(tmp_path / "not-a-venv").lock_digest is None


# ---- a backend's run -------------------------------------------------------------------------


class _Backend(BackendAdapter):
    """Runs one phase in ``python`` and reports no version and no provenance of its own."""

    layers = frozenset()

    def pins(self, request, wl):
        return {}

    name = "fake"

    def __init__(self, env: EnvSpec, phase_env=None) -> None:
        self._env = env
        self._phase_env = phase_env or {}

    def native_env(self, wl=None, svc=None):
        return self._env

    def capabilities(self):
        return Capabilities(creates_containers=False)

    def build_invocation(self, request, wl, workdir):
        phase = Phase(argv=[sys.executable, "-c", "pass"], env=self._phase_env)
        return Invocation(phases=[phase], cwd=workdir, env={"FROM_INVOCATION": "1"})

    def parse_output(self, request, wl, run_dir):
        return BackendRun(backend={"name": self.name}, status="completed")


def _result(tmp_path, backend: _Backend, workload_env=None):
    registry = BackendRegistry()
    registry._extra[backend.name] = lambda: backend
    request = EvalRequest.model_validate(
        {
            "output_dir": str(tmp_path / "out"),
            "workloads": [
                {"backend": "fake", "tasks": ["t"], "runtime": {"kind": "subprocess", "env": workload_env or {}}}
            ],
        }
    )
    orchestrator = RunOrchestrator(registry)
    return orchestrator.run(orchestrator.plan(request))


def _run(tmp_path, backend: _Backend, workload_env=None):
    return _result(tmp_path, backend, workload_env).runs[0]


def test_the_core_records_what_a_backend_ran_from(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    monkeypatch.delenv("PYTHONIOENCODING", raising=False)
    env = EnvSpec(python=Path(sys.executable), backend="fake", packages=("pytest",))
    run = _run(tmp_path, _Backend(env, {"API_TOKEN": "s3cret", "MODE": "x"}), workload_env={"MODE": "mine"})
    assert run.status == "completed"
    assert run.provenance["env_spec"] == sys.executable
    environment = run.provenance["environment"]
    assert environment["python"] == sys.executable and environment["managed"] is False
    assert environment["versions"]["pytest"] == PYTEST
    installed = Path(environment["installed"])
    assert installed.parent.name == "_logs" and installed.name == "installed.txt"  # next to the phase logs
    assert installed.parent == Path(run.provenance["phase_logs"])
    assert f"pytest=={PYTEST}" in installed.read_text()
    assert environment["removed"] == {"PYTHONPATH": "/somewhere/else"}
    assert environment["set"]["PYTHONIOENCODING"] == "utf-8"
    # What the backend set for its phase, secrets masked; what the workload's env set wins.
    assert environment["phase_env"] == [{"FROM_INVOCATION": "1", "API_TOKEN": REDACTED}]
    assert run.backend["version"] == PYTEST  # the backend reported none: its main package's


def test_the_whole_environment_the_backend_received_is_kept_next_to_its_logs(tmp_path, monkeypatch):
    # Inherited variables can change what a backend does, and which it reads cannot be known.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3")
    monkeypatch.setenv("SOME_API_TOKEN", "s3cret")
    monkeypatch.setenv("PYTHONPATH", "/somewhere/else")
    env = EnvSpec(python=Path(sys.executable), backend="fake")
    run = _run(tmp_path, _Backend(env), workload_env={"MODE": "mine"})
    environ = Path(run.provenance["environment"]["environ"])
    assert environ == Path(run.provenance["phase_logs"]) / "environment.txt"
    lines = environ.read_text().splitlines()
    names = [line.split("=", 1)[0] for line in lines]
    assert names == sorted(names)  # by name: Windows has COMMONPROGRAMFILES and COMMONPROGRAMFILES(X86)
    assert "CUDA_VISIBLE_DEVICES=3" in lines and "MODE=mine" in lines and "PYTHONUTF8=1" in lines
    assert f"SOME_API_TOKEN={REDACTED}" in lines and "s3cret" not in environ.read_text()
    assert not any(line.startswith("PYTHONPATH=") for line in lines)  # removed: what the process got


def test_the_runs_quark_eval_env_is_in_its_config(tmp_path, monkeypatch):
    for key in [k for k in os.environ if k.startswith("QUARK_EVAL_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "cpu")
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("QUARK_EVAL_E2E_RUN_ID", "ci-42")  # a test harness's, not quark-eval's
    monkeypatch.setenv("QUARK_EVAL_NEMO_API_KEY", "s3cret")  # one quark-eval sets for NeMo, never reads
    env = EnvSpec(python=Path(sys.executable), backend="fake")
    result = _result(tmp_path, _Backend(env))
    assert result.config["quark_eval_env"] == {
        "QUARK_EVAL_ACCELERATOR": "cpu",
        "QUARK_EVAL_CACHE": str(tmp_path / "cache"),
    }


def test_the_result_records_the_machine_the_run_ran_on(tmp_path, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "rocm")
    env = EnvSpec(python=Path(sys.executable), backend="fake")
    result = _result(tmp_path, _Backend(env))
    found = result.provenance["machine"]
    assert found["accelerator"] == "rocm"  # read for each run; the rest once per process
    assert {"os", "cpu", "gpus", "drivers"} <= set(found) and found["os"]["arch"]
    assert QuarkResult.load(result.path).provenance == result.provenance
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "cpu")
    assert machine()["accelerator"] == "cpu"


@pytest.fixture
def fresh_machine_read():
    provenance._read_machine.cache_clear()
    yield
    provenance._read_machine.cache_clear()


def test_a_machine_read_that_hangs_is_unread_and_does_not_hold_the_run(monkeypatch, fresh_machine_read):
    release = threading.Event()

    class Hung:
        def read(self):
            release.wait(30)
            return {}

    class Stub:
        @staticmethod
        def current():
            return types.SimpleNamespace(machine=Hung)

    monkeypatch.setattr(provenance, "Host", Stub)
    monkeypatch.setattr(provenance, "MACHINE_TIMEOUT", 0.2)
    try:
        started = time.monotonic()
        found = machine()
        assert time.monotonic() - started < 10
        assert "not read within" in found["unread"]["machine"]
        started = time.monotonic()
        machine()  # the failure is kept: the next run does not wait again
        assert time.monotonic() - started < 0.15
    finally:
        release.set()


def test_a_detected_accelerator_with_no_gpu_found_is_said(monkeypatch):
    monkeypatch.setattr(provenance, "_read_machine", lambda: {"os": {}, "gpus": []})
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "cuda")
    assert "cuda" in machine()["unread"]["gpus"]
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "cpu")
    assert "unread" not in machine()
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "rocm")
    monkeypatch.setattr(provenance, "_read_machine", lambda: {"gpus": [], "unread": {"gpus": "no PCI bus"}})
    assert machine()["unread"]["gpus"] == "no PCI bus"  # already said


_API = {"engine": {"type": "api", "url": "http://elsewhere:8000/v1"}}
_SERVED = {"engine": {"type": "vllm", "model": "/m"}, "runtime": {"kind": "docker", "image": "vllm/vllm-openai:latest"}}


def _ran_here(services, monkeypatch, docker_host=None):
    if docker_host is None:
        monkeypatch.delenv("DOCKER_HOST", raising=False)
    else:
        monkeypatch.setenv("DOCKER_HOST", docker_host)
    request = EvalRequest.model_validate(
        {
            "output_dir": "out",
            "services": services,
            "workloads": [
                {"runtime": {"kind": "subprocess"}, "backend": "lm-eval", "tasks": ["t"], "service": name}
                for name in services
            ],
        }
    )
    return RunOrchestrator._ran_here(request)


def test_the_machine_is_not_recorded_when_every_model_runs_elsewhere(monkeypatch):
    assert _ran_here({"remote": _API}, monkeypatch) is False
    assert _ran_here({"remote": _API, "other": _API}, monkeypatch) is False
    assert _ran_here({"remote": _API, "mine": _SERVED}, monkeypatch) is True
    assert _ran_here({"mine": _SERVED}, monkeypatch) is True


@pytest.mark.parametrize(
    ("docker_host", "here"),
    [
        (None, True),
        ("unix:///var/run/docker.sock", True),
        ("npipe:////./pipe/docker_engine", True),
        ("tcp://localhost:2375", True),
        ("ssh://me@127.0.0.1", True),
        ("tcp://gpu-farm:2376", False),
        ("ssh://me@gpu-farm.amd.com", False),
    ],
)
def test_a_container_on_a_remote_docker_daemon_did_not_run_here(monkeypatch, docker_host, here):
    assert _ran_here({"mine": _SERVED}, monkeypatch, docker_host) is here


def test_the_result_of_a_run_that_ran_elsewhere_has_no_machine(tmp_path, monkeypatch):
    monkeypatch.setattr(RunOrchestrator, "_ran_here", staticmethod(lambda request: False))
    env = EnvSpec(python=Path(sys.executable), backend="fake")
    assert "machine" not in _result(tmp_path, _Backend(env)).provenance


def test_a_version_the_backend_reports_is_kept(tmp_path):
    env = EnvSpec(python=Path(sys.executable), backend="fake", packages=("pytest",))
    backend = _Backend(env)
    backend.parse_output = lambda request, wl, run_dir: BackendRun(  # type: ignore[method-assign]
        backend={"name": "fake", "version": "from-its-output"}, status="completed"
    )
    assert _run(tmp_path, backend).backend["version"] == "from-its-output"


@pytest.mark.skipif(sys.platform == "win32", reason="the fake venv's interpreter is a symlink")
def test_a_managed_venv_is_recorded_with_its_lock_digest(tmp_path):
    lock = tmp_path / "lock"
    lock.mkdir()
    (lock / "pyproject.toml").write_text('[project]\nname = "x"\nversion = "0"\n')
    (lock / "uv.lock").write_text("version = 1\n")
    cache = VenvCache(tmp_path / "envs")
    venv = cache.venv("fake", lock)
    venv.python.parent.mkdir(parents=True)
    venv.python.symlink_to(sys.executable)
    (venv.path / Venv.READY).touch()
    env = EnvSpec(python=venv.python, lock=lock, backend="fake", cache=cache, packages=("pytest",))
    environment = _run(tmp_path, _Backend(env)).provenance["environment"]
    assert environment["managed"] is True
    assert environment["venv"] == venv.path.name
    assert environment["lock_digest"] == venv.lock_digest and venv.path.name.endswith(venv.lock_digest)


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in interpreter is a shell script")
def test_a_backend_whose_interpreter_never_ran_records_none(tmp_path):
    # It passes the checks a plan makes (it exists and is executable) and fails the one a run
    # makes (it is not Python), so the workload fails before anything runs in it.
    python = tmp_path / "not-python"
    python.write_text("#!/bin/sh\nexit 1\n")
    python.chmod(0o755)
    env = EnvSpec(python=python, backend="fake")
    run = _run(tmp_path, _Backend(env))
    assert run.status == "failed"
    assert "environment" not in run.provenance and "env_spec" not in run.provenance


def test_packages_uv_cannot_list_are_said_so(tmp_path, monkeypatch):
    def fails(cls, python):
        raise RuntimeError("uv pip freeze --python x: boom")

    monkeypatch.setattr(InstalledPackages, "of", classmethod(fails))
    env = EnvSpec(python=Path(sys.executable), backend="fake", packages=("pytest",))
    run = _run(tmp_path, _Backend(env))
    assert run.status == "completed"
    environment = run.provenance["environment"]
    assert environment["installed_error"] == "uv pip freeze --python x: boom"
    assert "versions" not in environment and "installed" not in environment


# ---- a launched server ---------------------------------------------------------------------


def _docker(tmp_path) -> DockerRuntime:
    svc = ServiceConfig.model_validate(
        {"engine": {"type": "vllm", "model": "/m"}, "runtime": {"kind": "docker", "image": "example/engine:1.0"}}
    )
    return DockerRuntime("m", svc, tmp_path / "logs")


def test_a_server_from_an_image_records_the_image_not_an_environment(tmp_path):
    found = _docker(tmp_path).provenance()
    assert found["image"] == "example/engine:1.0" and "environment" not in found


def test_a_server_run_from_an_interpreter_is_recorded_as_a_backend_is(tmp_path, monkeypatch):
    server = _docker(tmp_path)
    ran_from = RanFrom(python=Path(sys.executable), packages=("pytest",), user_env={"HIP_VISIBLE_DEVICES": "0"})
    monkeypatch.setattr(server, "ran_from", lambda: ran_from)
    environment = server.provenance()["environment"]
    assert environment["versions"]["pytest"] == PYTEST
    assert Path(environment["installed"]) == tmp_path / "logs" / "server-m.installed.txt"
    assert Path(environment["environ"]) == tmp_path / "logs" / "server-m.environment.txt"
    assert "HIP_VISIBLE_DEVICES=0" in Path(environment["environ"]).read_text().splitlines()  # runtime.env
    assert "phase_env" not in environment


# ---- which run it was, and when it ran ------------------------------------------------------


class _Command(_Backend):
    """A fake whose command names what it was asked to run, as a real backend's does: the model,
    the tasks, and (it is its main command) the workload's ``extra_args``. ``snippet`` is the
    Python it runs."""

    def __init__(self, snippet: str = "pass") -> None:
        super().__init__(EnvSpec(python=Path(sys.executable), backend="fake"))
        self._snippet = snippet

    def build_invocation(self, request, wl, workdir):
        svc = request.service_for(wl)
        argv = [sys.executable, "-c", self._snippet, f"--model={svc.id if svc else None}", *wl.tasks]
        return Invocation(phases=[Phase(argv=argv, takes_extra_args=True)], cwd=workdir)


def _evaluated(
    backend: _Backend, output_dir: Path, model: str = "model-a", fresh: bool = False, **workload
) -> QuarkResult:
    """The result of a run, into ``output_dir``, of one ``fake`` workload (tasks ``["t"]`` unless
    ``workload`` sets them) on ``model``, served by someone else; ``fresh`` as ``--fresh``."""
    registry = BackendRegistry()
    registry._extra[backend.name] = lambda: backend
    request = EvalRequest.model_validate(
        {
            "output_dir": str(output_dir),
            "services": {"main": {"engine": {"type": "api", "id": model, "url": "http://h/v1"}}},
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "fake", "tasks": ["t"], **workload}],
        }
    )
    orchestrator = RunOrchestrator(registry)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OutputDirInUseWarning)  # a re-run into the same output_dir
        warnings.simplefilter("ignore", UnvalidatedArgsWarning)
        return orchestrator.run(orchestrator.plan(request, fresh))


def _identity(result: QuarkResult) -> tuple[str, str]:
    """What says which evaluation a result is of: its ``config_hash`` and its run's ``argv_sha256``."""
    [run] = result.runs
    return result.config["config_hash"], run.backend["argv_sha256"]


def test_a_run_id_is_new_every_time():
    ids = {new_run_id() for _ in range(100)}
    assert len(ids) == 100 and all(re.fullmatch(r"[0-9a-f]{32}", run_id) for run_id in ids)


def test_a_run_has_one_id_in_its_result_and_in_each_of_its_runs(tmp_path):
    registry = BackendRegistry()
    registry._extra["fake"] = lambda: _Command()
    workloads = [
        {"runtime": {"kind": "subprocess"}, "backend": "fake", "tasks": ["a"]},
        {"runtime": {"kind": "subprocess"}, "backend": "fake", "tasks": ["b"]},
    ]
    request = EvalRequest.model_validate({"output_dir": str(tmp_path / "out"), "workloads": workloads})
    orchestrator = RunOrchestrator(registry)
    result = orchestrator.run(orchestrator.plan(request))
    run_id = result.provenance["run_id"]
    assert re.fullmatch(r"[0-9a-f]{32}", run_id)
    assert [run.provenance["run_id"] for run in result.runs] == [run_id, run_id]
    assert [run.id for run in result.runs] == ["fake-1", "fake-2"]  # a workload's id names it; run_id the run
    written = QuarkResult.load(result.path)
    assert written.provenance["run_id"] == run_id
    assert [run.provenance["run_id"] for run in written.runs] == [run_id, run_id]


def test_a_rerun_of_the_same_config_shares_its_hashes_and_not_its_run_id(tmp_path):
    first = _evaluated(_Command(), tmp_path / "out")
    again = _evaluated(_Command(), tmp_path / "out")
    # Another output_dir is the same evaluation (config_hash); this fake's command does not name
    # its output folder, so its argv_sha256 is the same too.
    elsewhere = _evaluated(_Command(), tmp_path / "elsewhere")
    assert _identity(again) == _identity(first) == _identity(elsewhere)
    run_ids = [result.provenance["run_id"] for result in (first, again, elsewhere)]
    assert len(set(run_ids)) == 3
    # In the same output_dir the rerun resumes (QUARK-1765): its workload finished in the first run, so
    # that run is reused as it was, with the first run's id and timing; the result's own are the rerun's.
    assert again.runs[0].reused_from is not None
    assert again.runs[0].provenance["run_id"] == run_ids[0]
    assert again.runs[0].provenance["timing"] == first.runs[0].provenance["timing"]
    assert elsewhere.runs[0].provenance["run_id"] == run_ids[2]  # a run in another output_dir is its own


def test_a_workload_run_again_gets_the_new_run_id(tmp_path):
    first = _evaluated(_Command(), tmp_path / "out")
    again = _evaluated(_Command(), tmp_path / "out", fresh=True)
    assert again.runs[0].reused_from is None
    assert again.runs[0].provenance["run_id"] == again.provenance["run_id"] != first.provenance["run_id"]


@pytest.mark.parametrize(
    "changed",
    [{"model": "model-b"}, {"tasks": ["u"]}, {"extra_args": ["--seed", "7"]}],
    ids=["the model", "a task", "an argument"],
)
def test_two_runs_that_differ_in_what_they_evaluate_differ_in_both_hashes(tmp_path, changed):
    # The task list alone does not say what ran: the same tasks on another model, or with another
    # argument, is another evaluation and another command.
    config_hash, argv_sha256 = _identity(_evaluated(_Command(), tmp_path / "out"))
    other_config_hash, other_argv_sha256 = _identity(_evaluated(_Command(), tmp_path / "other", **changed))
    assert other_config_hash != config_hash and other_argv_sha256 != argv_sha256


def test_a_workloads_env_changes_the_config_hash_and_not_the_command(tmp_path):
    config_hash, argv_sha256 = _identity(_evaluated(_Command(), tmp_path / "out"))
    other_config_hash, other_argv_sha256 = _identity(
        _evaluated(_Command(), tmp_path / "other", runtime={"kind": "subprocess", "env": {"MODE": "x"}})
    )
    assert other_config_hash != config_hash and other_argv_sha256 == argv_sha256


def test_neither_the_run_id_nor_the_timing_is_in_the_effective_config(tmp_path):
    result = _evaluated(_Command(), tmp_path / "out")
    snapshot = result.snapshot_path.read_text(encoding="utf-8")
    assert result.provenance["run_id"] not in snapshot and "timing" not in snapshot


def _interval(timing: dict) -> tuple[datetime, datetime]:
    assert set(timing) == {"started", "finished", "duration_seconds"}
    started, finished = datetime.fromisoformat(timing["started"]), datetime.fromisoformat(timing["finished"])
    assert started.utcoffset() == finished.utcoffset() == timedelta(0)  # UTC, and said so
    assert started.microsecond == finished.microsecond == 0  # to the second
    assert timing["duration_seconds"] >= 0
    return started, finished


def test_the_result_says_when_the_run_and_each_workload_ran(tmp_path):
    before = datetime.now(UTC).replace(microsecond=0)
    result = _evaluated(_Command(), tmp_path / "out")
    after = datetime.now(UTC)
    whole, one = result.provenance["timing"], result.runs[0].provenance["timing"]
    run_started, run_finished = _interval(whole)
    started, finished = _interval(one)
    assert before <= run_started <= started <= finished <= run_finished <= after  # the workload ran within the run
    assert one["duration_seconds"] <= whole["duration_seconds"]
    written = QuarkResult.load(result.path)  # kept as written: text, not a YAML timestamp
    assert written.provenance["timing"] == whole and written.runs[0].provenance["timing"] == one


def test_a_timing_is_utc_to_the_second_and_its_duration_is_the_monotonic_clocks(monkeypatch):
    # The wall clock is set back while it runs (NTP): the times are what the clock said, and the
    # duration is still what passed.
    wall = iter(
        [
            datetime(2026, 11, 20, 10, 2, 11, 900000, tzinfo=UTC),
            datetime(2026, 11, 20, 10, 2, 10, tzinfo=UTC),
        ]
    )
    monotonic = iter([100.0, 102.34567])
    monkeypatch.setattr(provenance, "datetime", types.SimpleNamespace(now=lambda tz: next(wall)))
    monkeypatch.setattr(provenance, "time", types.SimpleNamespace(monotonic=lambda: next(monotonic)))
    assert Timing.start().finished() == {
        "started": "2026-11-20T10:02:11+00:00",
        "finished": "2026-11-20T10:02:10+00:00",
        "duration_seconds": 2.346,
    }


def test_a_workload_that_never_started_has_the_runs_id_and_no_timing(tmp_path, monkeypatch):
    def no_venv(self, env):
        raise RuntimeError("the venv cannot be built")

    monkeypatch.setattr(orchestrator._Interpreters, "ensure", no_venv)
    result = _evaluated(_Command(), tmp_path / "out")
    [run] = result.runs
    assert run.status == "failed" and run.error == "the venv cannot be built"
    assert run.provenance["run_id"] == result.provenance["run_id"]
    assert "timing" not in run.provenance  # it did not run; the run it was part of did
    _interval(result.provenance["timing"])


def test_a_workload_that_failed_while_running_still_says_when_it_ran(tmp_path):
    exited = _evaluated(_Command("raise SystemExit(3)"), tmp_path / "exited")
    unparsed = _Command()

    def cannot_parse(request, wl, run_dir):
        raise ValueError("no results file")

    unparsed.parse_output = cannot_parse  # type: ignore[method-assign]
    raised = _evaluated(unparsed, tmp_path / "raised")
    for result in (exited, raised):
        [run] = result.runs
        assert run.status == "failed"
        _interval(run.provenance["timing"])
        assert run.provenance["run_id"] == result.provenance["run_id"]
