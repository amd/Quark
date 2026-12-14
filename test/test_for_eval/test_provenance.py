# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What each component of a run ran from, recorded by the core for every backend and launched
server (QUARK-1725): the interpreter and its lock digest, the versions that define the results,
everything installed, and the environment quark-eval chose."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import types
from importlib.metadata import version
from pathlib import Path

import pytest

from quark_eval import envs, orchestrator, provenance
from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.config import EvalRequest, ServiceConfig
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.envs import InstalledPackages, ProcessEnvironment, Venv, VenvCache
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.overrides import REDACTED
from quark_eval.provenance import RanFrom, machine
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
        return Capabilities()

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
            "workloads": [{"backend": "fake", "tasks": ["t"], "env": workload_env or {}}],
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


def test_the_runs_quark_eval_variables_are_in_its_config(tmp_path, monkeypatch):
    for key in [k for k in os.environ if k.startswith("QUARK_EVAL_")]:
        monkeypatch.delenv(key)
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "cpu")
    monkeypatch.setenv("QUARK_EVAL_SOME_TOKEN", "s3cret")
    env = EnvSpec(python=Path(sys.executable), backend="fake")
    result = _result(tmp_path, _Backend(env))
    assert result.config["quark_eval_variables"] == {"QUARK_EVAL_ACCELERATOR": "cpu", "QUARK_EVAL_SOME_TOKEN": REDACTED}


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
            "workloads": [{"backend": "lm-eval", "tasks": ["t"], "service": name} for name in services],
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
    assert _result(tmp_path, _Backend(env)).provenance == {}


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
