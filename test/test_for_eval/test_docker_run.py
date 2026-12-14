# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A run with a ``runtime.kind: docker`` service: the server starts before the workloads, they
reach it at its live endpoint, the result records how it ran (the image digest included), and it
is stopped however the run ends. The stand-in docker CLI (conftest) runs a stdlib HTTP server in
place of the container."""

from __future__ import annotations

import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import types
import warnings
from pathlib import Path

import pytest
import yaml

from quark_eval import Evaluator, ServerStartError, envs, orchestrator
from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.config import EvalRequest
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.endpoint import ServedEndpoint
from quark_eval.engines.sglang import SglangServer
from quark_eval.engines.vllm import VllmServer
from quark_eval.envs import VenvCache
from quark_eval.errors import ConfigError, OutputDirInUseWarning, OverrideReplacedWarning, ServerWarning
from quark_eval.host import Host, ProcessStatus
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.pins import Layer, Pin
from quark_eval.registry import BackendRegistry
from quark_eval.result import BackendRun, Metric, TaskResult
from quark_eval.resume import WorkloadRecord
from quark_eval.servers import LaunchedServers

# The workload's phase: reach the server at the URL it was given, as an evaluator would, and
# write that URL down.
_REACH = """
import sys, urllib.request
url, out = sys.argv[1], sys.argv[2]
urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url.removesuffix("/v1") + "/health", timeout=5)
open(out, "w").write(url)
"""


# The docker runtime does not run on Windows (it is POSIX-only for now; see its unsupported_hosts): quark-eval
# refuses it there before any work (tests/test_runtime.py checks that on such a host), and the
# stand-in docker CLI these tests use is a POSIX script.
pytestmark = [
    pytest.mark.skipif(
        Host.current().name in DockerRuntime.unsupported_hosts,
        reason=f"the docker runtime does not run on {Host.current().name}",
    ),
    # The fake backend runs in this interpreter, not a managed venv.
    pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning"),
]


class _ServedBackend(BackendAdapter):
    """A backend that needs a served model and reaches it at its endpoint."""

    layers = frozenset()

    def pins(self, request, wl):
        return {}

    def __init__(self, name="served", *, snippet=_REACH) -> None:
        self.name = name
        self._snippet = snippet

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities(creates_containers=False, needs_url=True)

    def build_invocation(self, request, wl, workdir):
        endpoint = request.endpoint_for(wl)
        assert isinstance(endpoint, ServedEndpoint)
        argv = [sys.executable, "-c", self._snippet, endpoint.url, str(workdir / f"reached-{wl.tasks[0]}")]
        return Invocation(phases=[Phase(argv=argv)], cwd=workdir)

    def parse_output(self, request, wl, run_dir):
        url = (run_dir / f"reached-{wl.tasks[0]}").read_text()
        return BackendRun(backend={"name": self.name}, status="completed", provenance={"reached": url})


@pytest.fixture(autouse=True)
def _machine(monkeypatch, tmp_path):
    """A CPU machine (no device-group probe) with no Hugging Face cache to share, and a server
    that is polled often."""
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    monkeypatch.setattr(VllmServer, "poll_interval", 0.05)


def _registry(backend):
    reg = BackendRegistry()
    reg._extra[backend.name] = lambda b=backend: b
    return reg


def _plan(backend, request):
    """``--dry-run``: checked and built, nothing started."""
    return RunOrchestrator(_registry(backend)).plan(request)


def _run(backend, request):
    orchestrator = RunOrchestrator(_registry(backend))
    return orchestrator.run(orchestrator.plan(request))


def _request(tmp_path, services=("m",), workloads=(("m", "a"), ("m", "b")), engine=None):
    return EvalRequest.model_validate(
        {
            "services": {
                name: {
                    "engine": {"type": "vllm", "model": f"/models/{name}", "startup_timeout": 20, **(engine or {})},
                    "runtime": {"kind": "docker", "image": "example/engine:1.0"},
                }
                for name in services
            },
            "workloads": [
                {"runtime": {"kind": "subprocess"}, "backend": "served", "service": svc, "tasks": [task]}
                for svc, task in workloads
            ],
            "output_dir": str(tmp_path / "out"),
        }
    )


def _gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if Host.current().process_status(pid) is ProcessStatus.GONE:
            return True
        time.sleep(0.05)
    return False


def _container_pids(docker) -> list[int]:
    """The pid of every container the stand-in CLI started (its state file per container)."""
    return [int(f.read_text()) for f in docker.state.glob("quark-eval-*") if not f.name.endswith(".labels")]


def test_a_run_starts_the_server_runs_the_workloads_against_it_and_stops_it(tmp_path, docker, monkeypatch):
    pids_seen: list[int] = []
    real_run_phases = orchestrator._run_phases

    def run_phases(*args, **kwargs):
        pids_seen.extend(_container_pids(docker))  # the container is up while the workload runs
        return real_run_phases(*args, **kwargs)

    monkeypatch.setattr(orchestrator, "_run_phases", run_phases)
    result = _run(_ServedBackend(), _request(tmp_path))

    assert len(docker.runs()) == 1  # two workloads, one server
    assert [run.status for run in result.runs] == ["completed", "completed"]
    urls = {run.provenance["reached"] for run in result.runs}
    assert len(urls) == 1 and urls.pop().startswith("http://127.0.0.1:")
    assert pids_seen and all(_gone(pid) for pid in pids_seen)  # stopped after the run
    [container] = [call[-1] for call in docker.calls() if call[:2] == ["rm", "--force"]]
    server = result.model["server"]
    assert server == {
        "service": "m",
        "runtime": "docker",
        "image": "example/engine:1.0",
        "image_id": "sha256:feed",
        "image_digest": "example/engine@sha256:beef",
        "log": str(tmp_path / "out" / "logs" / "server-m.log"),
        "container": container,
    }
    assert container.startswith("quark-eval-m-")
    assert result.model["id"] == "/models/m" and result.model["url"].endswith("/v1")
    written = (tmp_path / "out" / "quark_eval_result.yaml").read_text()
    assert "image_digest: example/engine@sha256:beef" in written


class _LockedBackend(_ServedBackend):
    """A served backend whose interpreter comes from the venv cache, as a real backend's does: its
    override variable (``QUARK_EVAL_SERVED_PYTHON``) is read each time the environment is asked for."""

    def __init__(self, lock: Path) -> None:
        super().__init__()
        self._lock = lock

    def native_env(self, wl=None, svc=None):
        cache = VenvCache.default()
        python = cache.interpreter(self.name, self._lock)
        return EnvSpec(python=python, lock=self._lock, backend=self.name, cache=cache)

    def build_invocation(self, request, wl, workdir):
        inv = super().build_invocation(request, wl, workdir)
        snippet = "import sys; open(sys.argv[1], 'w').write(sys.executable)"
        inv.phases = [Phase(argv=[str(self.native_env().python), "-c", snippet, str(workdir / "python")])]
        return inv

    def parse_output(self, request, wl, run_dir):
        return BackendRun(
            backend={"name": self.name}, status="completed", provenance={"python": (run_dir / "python").read_text()}
        )


def test_a_served_run_uses_the_interpreter_it_was_planned_with(tmp_path, docker, monkeypatch, make_venv):
    # The run builds its workloads again once the server is up; if QUARK_EVAL_<BACKEND>_PYTHON changed
    # since plan(), that must not swap the interpreter the snapshot and the result record.
    lock = tmp_path / "lock"
    lock.mkdir()
    for name in VenvCache.LOCK_FILES:
        (lock / name).write_text("")
    planned_with, changed_to = make_venv(tmp_path / "a"), make_venv(tmp_path / "b")
    backend = _LockedBackend(lock)
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.setenv("QUARK_EVAL_SERVED_PYTHON", str(planned_with))
    orchestrator = RunOrchestrator(_registry(backend))
    plan = orchestrator.plan(_request(tmp_path, workloads=(("m", "a"),)))

    monkeypatch.setenv("QUARK_EVAL_SERVED_PYTHON", str(changed_to))
    result = orchestrator.run(plan)

    [run] = result.runs
    assert run.status == "completed", run.error
    assert Path(run.provenance["python"]) == planned_with
    assert run.provenance["unmanaged_interpreter"] == str(planned_with)


def test_a_failing_workload_still_stops_the_server(tmp_path, docker):
    be = _ServedBackend(snippet="raise SystemExit('evaluator failed')")
    result = _run(be, _request(tmp_path))
    assert [run.status for run in result.runs] == ["failed", "failed"]
    assert all(_gone(pid) for pid in _container_pids(docker))
    assert any(call[:2] == ["rm", "--force"] for call in docker.calls())


def test_ctrl_c_during_a_workload_stops_the_server(tmp_path, docker, monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(orchestrator, "_run_phases", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _run(_ServedBackend(), _request(tmp_path))
    assert any(call[:2] == ["rm", "--force"] for call in docker.calls())
    assert all(_gone(pid) for pid in _container_pids(docker))


def test_a_server_that_fails_to_start_fails_its_workloads_and_the_others_run(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_FAIL_SERVICE", "second")
    request = _request(
        tmp_path, services=("first", "second"), workloads=(("first", "a"), ("second", "b"), ("first", "c"))
    )
    ran = _ran_tasks(monkeypatch)
    result = _run(_ServedBackend(), request)

    assert [run.status for run in result.runs] == ["completed", "failed", "completed"]
    assert ran == ["a", "c"]  # the failed server's workload never ran
    failed = result.run("served-2")
    log_path = tmp_path / "out" / "logs" / "server-second.log"
    assert failed.error == (
        f"server 'second' did not start: server 'second' exited with code 125 before it was ready (log: {log_path})"
    )
    server = failed.provenance["server"]
    assert server["service"] == "second" and server["log"] == str(log_path)
    assert server["start_error"] == "server 'second' exited with code 125 before it was ready"
    assert server["image"] == "example/engine:1.0" and "image_digest" not in server  # never started: no digest
    assert result.failed == [failed] and result.interrupted == []
    # The result is written, and every server that started is stopped.
    written = yaml.safe_load((tmp_path / "out" / "quark_eval_result.yaml").read_text())
    assert [run["status"] for run in written["runs"]] == ["completed", "failed", "completed"]
    removed = [call[-1] for call in docker.calls() if call[:2] == ["rm", "--force"]]
    assert any(name.startswith("quark-eval-first-") for name in removed)
    assert all(_gone(pid) for pid in _container_pids(docker))


def _ran_tasks(monkeypatch) -> list[str]:
    """The tasks whose phases run, in order."""
    ran: list[str] = []
    real_run_phases = orchestrator._run_phases

    def run_phases(adapter, request, wl, *args, **kwargs):
        ran.append(wl.tasks[0])
        return real_run_phases(adapter, request, wl, *args, **kwargs)

    monkeypatch.setattr(orchestrator, "_run_phases", run_phases)
    return ran


def test_a_server_not_ready_in_time_fails_its_workloads(tmp_path, docker, monkeypatch):
    monkeypatch.setattr(VllmServer, "is_ready", lambda self, base, engine, timeout=5.0: False)
    request = _request(tmp_path, workloads=(("m", "a"),))
    request.services["m"].engine.startup_timeout = 0.3
    result = _run(_ServedBackend(), request)
    [run] = result.runs
    assert run.status == "failed"
    assert run.error.startswith("server 'm' did not start: server 'm' was not ready 0.3s after its launch (log: ")
    assert result.model["server"]["start_error"].startswith("server 'm' was not ready")
    assert all(_gone(pid) for pid in _container_pids(docker))


def test_a_failed_check_before_the_launch_fails_its_workloads(tmp_path, docker, monkeypatch, caplog):
    monkeypatch.setenv("FAKE_DOCKER_IMAGE_MISSING", "1")
    monkeypatch.setenv("FAKE_DOCKER_PULL_FAILS", "1")
    result = _run(_ServedBackend(), _request(tmp_path))
    assert [run.status for run in result.runs] == ["failed", "failed"]
    log_path = tmp_path / "out" / "logs" / "server-m.log"
    assert result.runs[0].error == (
        f"server 'm' did not start: server 'm': pulling example/engine:1.0 failed (log: {log_path})"
    )
    assert not docker.runs()
    # What the CLI prints: the server and its log.
    assert f"server 'm' did not start: server 'm': pulling example/engine:1.0 failed (log: {log_path})" in caplog.text


def test_a_ctrl_c_during_a_start_stops_everything_and_writes_no_result(tmp_path, docker, monkeypatch):
    real_start = DockerRuntime.start

    def start(self):
        if self.name == "second":
            raise KeyboardInterrupt
        return real_start(self)

    monkeypatch.setattr(DockerRuntime, "start", start)
    request = _request(tmp_path, services=("first", "second"), workloads=(("first", "a"), ("second", "b")))
    with pytest.raises(KeyboardInterrupt):
        _run(_ServedBackend(), request)
    assert not (tmp_path / "out" / "quark_eval_result.yaml").exists()
    assert all(_gone(pid) for pid in _container_pids(docker))


def test_started_on_their_own_a_failed_start_still_raises(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_FAIL_SERVICE", "second")
    request = _request(tmp_path, services=("first", "second"), workloads=(("first", "a"), ("second", "b")))
    servers = LaunchedServers.for_request(request, tmp_path / "logs")
    with pytest.raises(ServerStartError, match="server 'second' exited with code 125 before it was ready"), servers:
        pass
    assert all(_gone(pid) for pid in _container_pids(docker))
    with pytest.raises(RuntimeError, match="server 'second' exited with code 125"):
        servers.get("second").start()  # ServerRuntime.start() raises, as it did


def test_a_failed_start_is_recorded_even_when_its_record_cannot_be_taken(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_FAIL_SERVICE", "m")

    def broken(self):
        raise OSError("disk full")

    monkeypatch.setattr(DockerRuntime, "provenance", broken)
    [run] = _run(_ServedBackend(), _request(tmp_path, workloads=(("m", "a"),))).runs
    assert run.status == "failed" and run.error.startswith("server 'm' did not start: ")
    assert run.provenance["server"]["record_error"] == "disk full"


def test_a_service_no_workload_uses_is_not_launched(tmp_path, docker):
    request = _request(tmp_path, services=("used", "unused"), workloads=(("used", "a"),))
    _run(_ServedBackend(), request)
    assert [call[call.index("--label") + 1] for call in docker.runs()] == ["quark-eval.service=used"]


def test_the_configured_service_stays_as_written(tmp_path, docker):
    request = _request(tmp_path)
    _run(_ServedBackend(), request)
    assert request.services["m"].runtime.kind == "docker" and request.services["m"].managed


def test_a_plan_with_a_launched_service_keeps_what_building_the_request_warned_about(tmp_path):
    with pytest.warns(OverrideReplacedWarning):
        request = _request(tmp_path).with_overrides(
            [("output_dir", str(tmp_path / "a")), ("output_dir", str(tmp_path / "b"))]
        )
    plan = _plan(_ServedBackend(), request)  # issued when the request was built; the plan keeps it
    assert [type(w) for w in plan.warnings if isinstance(w, OverrideReplacedWarning)] == [OverrideReplacedWarning]


def test_a_dry_run_shows_the_container_it_would_run_and_starts_nothing(tmp_path, monkeypatch):
    def no_process(*a, **kw):
        raise AssertionError(f"dry run started a process: {a}")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    request = _request(tmp_path)
    request.services["m"].runtime.env = {"HIP_VISIBLE_DEVICES": "0", "HF_TOKEN": "secret"}
    out = _plan(_ServedBackend(), request).commands()
    assert out.count("dry-run: server 'm' (engine.type=vllm, runtime.kind=docker)") == 1
    assert "image: example/engine:1.0" in out and "container: quark-eval-m-" in out
    assert "start: docker run --rm --name quark-eval-m-" in out and "--publish 127.0.0.1:<auto>:<auto>" in out
    assert "--env-file /dev/stdin" in out  # the values stay out of the command
    [names] = re.findall(r"container env: (.*) \(on the CLI's stdin\)", out)
    assert {"HIP_VISIBLE_DEVICES", "HF_TOKEN"} <= set(names.split()) and "HF_HOME" not in names  # nothing of the host's
    assert "--entrypoint vllm example/engine:1.0 serve /models/m --host 0.0.0.0 --port <auto>" in out
    assert "env: HIP_VISIBLE_DEVICES=0 HF_TOKEN=***" in out and "secret" not in out
    assert "ready: GET http://127.0.0.1:<auto>/health (timeout 20s after the launch)" in out
    # The workloads are built against the server's placeholder endpoint.
    assert len(re.findall(r"http://127\.0\.0\.1:<auto>/v1(?!/models)", out)) == 2
    assert "then: GET http://127.0.0.1:<auto>/v1/models must list '/models/m'" in out
    assert not (tmp_path / "out" / "logs").exists()


def test_the_plan_says_where_the_server_will_be(tmp_path):
    request = _request(tmp_path)
    request.services["m"].runtime.port = 18300
    assert "via=http://127.0.0.1:18300/v1" in _plan(_ServedBackend(), request).overview()


def test_the_python_api_runs_it_the_same_way(tmp_path, docker):
    evaluator = Evaluator()
    evaluator.registry._extra["served"] = _ServedBackend
    plan = evaluator.plan(_request(tmp_path))
    assert list(plan.servers) == ["m"]
    result = evaluator.run(plan)
    assert [run.status for run in result.runs] == ["completed", "completed"]
    assert result.model["server"]["image_digest"] == "example/engine@sha256:beef"
    assert all(_gone(pid) for pid in _container_pids(docker))


@pytest.mark.parametrize("signum", Host.current().stop_signals, ids=lambda s: s.name)
def test_a_stop_signal_during_a_workload_stops_the_server_and_restores_its_handler(
    tmp_path, docker, monkeypatch, signum
):
    # Copilot on #73: Python dies on SIGTERM without unwinding, and the docker CLI (its own
    # session) and the container (the daemon's) outlived the run with its GPUs. QUARK-1764: so
    # did a closed terminal or a dropped SSH session (SIGHUP).
    before = signal.getsignal(signum)

    def terminated(*args, **kwargs):
        os.kill(os.getpid(), signum)
        time.sleep(5)
        raise AssertionError(f"{signum.name} did not unwind the run")

    monkeypatch.setattr(orchestrator, "_run_phases", terminated)
    with pytest.raises(SystemExit) as exc:
        _run(_ServedBackend(), _request(tmp_path))
    assert exc.value.code == 128 + signum
    assert any(call[:2] == ["rm", "--force"] for call in docker.calls())
    assert all(_gone(pid) for pid in _container_pids(docker))
    assert signal.getsignal(signum) is before


@pytest.mark.parametrize("signum", Host.current().stop_signals, ids=lambda s: s.name)
def test_an_ignored_stop_signal_stays_ignored(signum):
    # nohup ignores SIGHUP: a run started under it goes on when the terminal closes.
    before = signal.signal(signum, signal.SIG_IGN)
    try:
        servers = LaunchedServers({})
        with servers:
            assert signal.getsignal(signum) is signal.SIG_IGN
        assert signal.getsignal(signum) is signal.SIG_IGN
    finally:
        signal.signal(signum, before)


class _Server:
    """A started server whose stop() may fail."""

    def __init__(self, name, error=None):
        self.name, self.error, self.stopped = name, error, False

    def stop(self):
        self.stopped = True
        if self.error is not None:
            raise self.error


def test_a_server_that_fails_to_stop_never_keeps_the_others_up_even_under_w_error():
    # Copilot on #73: with ServerWarning promoted to an error, the warning raised inside the loop
    # and the servers started earlier were never stopped.
    first, last = _Server("first"), _Server("last", RuntimeError("the daemon is gone"))
    servers = LaunchedServers({})
    servers._started = [first, last]
    with warnings.catch_warnings():
        warnings.simplefilter("error", ServerWarning)
        with pytest.raises(ServerWarning, match="stopping server 'last' failed: the daemon is gone"):
            servers.stop()
    assert last.stopped and first.stopped


def test_every_run_records_the_server_it_ran_against(tmp_path, docker):
    # Two launched services on different images: the header names the first workload's server,
    # and each run names its own, so the second service's image digest is recorded too.
    request = _request(tmp_path, services=("first", "second"), workloads=(("first", "a"), ("second", "b")))
    request.services["second"].runtime.image = "other/engine:2.0"
    result = _run(_ServedBackend(), request)

    first, second = (run.provenance["server"] for run in result.runs)
    assert (first["service"], first["image_digest"]) == ("first", "example/engine@sha256:beef")
    assert (second["service"], second["image_digest"]) == ("second", "other/engine@sha256:0ther")
    assert second["image"] == "other/engine:2.0" and second["container"].startswith("quark-eval-second-")
    assert first["container"] != second["container"]
    assert result.model["server"] == first
    written = (tmp_path / "out" / "quark_eval_result.yaml").read_text()
    assert "image_digest: other/engine@sha256:0ther" in written


def test_a_run_on_an_api_service_records_no_server(tmp_path):
    request = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": "http://127.0.0.1:9/v1"}}},
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "served", "service": "m", "tasks": ["a"]}],
            "output_dir": str(tmp_path / "out"),
        }
    )
    write_down = "import sys; open(sys.argv[2], 'w').write(sys.argv[1])"  # no server to reach
    result = _run(_ServedBackend(snippet=write_down), request)
    assert "server" not in result.runs[0].provenance and "server" not in result.model


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_runtime_that_does_not_run_on_this_host_is_refused_before_any_work(tmp_path, monkeypatch, dry_run):
    # As a backend's are, before anything is built or started, dry runs included.
    monkeypatch.setattr(DockerRuntime, "unsupported_hosts", {Host.current().name: "it needs another OS."})

    def no_process(*a, **kw):
        raise AssertionError(f"started a process: {a}")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    orchestrator = RunOrchestrator(_registry(_ServedBackend()))
    with pytest.raises(ConfigError, match=f"runtime 'docker' does not run on {Host.current().name}: it needs another"):
        plan = orchestrator.plan(_request(tmp_path))
        if not dry_run:
            orchestrator.run(plan)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("dry_run", [False, True])
def test_the_engines_interpreter_variable_is_refused_for_a_server_in_a_container(tmp_path, monkeypatch, dry_run):
    # QUARK_EVAL_VLLM_PYTHON points a server run as a process at a venv of the user's own; in a
    # container it would change nothing, so the plan refuses it, dry runs included, before any work.
    def no_process(*a, **kw):
        raise AssertionError(f"started a process: {a}")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    monkeypatch.setenv("QUARK_EVAL_VLLM_PYTHON", sys.executable)
    orchestrator = RunOrchestrator(_registry(_ServedBackend()))
    refused = (
        "server 'm': QUARK_EVAL_VLLM_PYTHON is set, but the server runs from its image (example/engine:1.0), not "
        "from an interpreter of this machine: QUARK_EVAL_VLLM_PYTHON applies to runtime.kind: subprocess only. "
        "Unset it."
    )
    with pytest.raises(ConfigError, match=re.escape(refused)):
        plan = orchestrator.plan(_request(tmp_path))
        if not dry_run:
            orchestrator.run(plan)
    assert not (tmp_path / "out").exists()


def test_another_interpreter_variable_does_not_stop_a_server_in_a_container(tmp_path, monkeypatch):
    # Only the server's own engine's variable is refused: a backend's (the workload runs as a process
    # here) is that backend's business.
    monkeypatch.setenv("QUARK_EVAL_LM_EVAL_PYTHON", sys.executable)
    monkeypatch.delenv("QUARK_EVAL_VLLM_PYTHON", raising=False)
    assert "server 'm'" in _plan(_ServedBackend(), _request(tmp_path)).commands()


@pytest.mark.parametrize("dry_run", [False, True])
def test_a_runtime_volume_that_is_not_on_this_machine_is_refused_before_any_work(tmp_path, monkeypatch, dry_run):
    # Docker would create the host path as an empty directory and mount that: said when the run
    # is planned, dry runs included, before anything is built or started.
    def no_process(*a, **kw):
        raise AssertionError(f"started a process: {a}")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    request = _request(tmp_path)
    request.services["m"].runtime.volumes = [f"{tmp_path / 'data'}:/data:ro"]
    orchestrator = RunOrchestrator(_registry(_ServedBackend()))
    refused = f"server 'm': runtime.volumes mounts {tmp_path / 'data'} .* which does not exist on this machine"
    with pytest.raises(ConfigError, match=refused):
        plan = orchestrator.plan(request)
        if not dry_run:
            orchestrator.run(plan)
    assert not (tmp_path / "out").exists() and not (tmp_path / "data").exists()


def test_a_dry_run_lists_the_mounts_of_the_container(tmp_path):
    (tmp_path / "data").mkdir()
    request = _request(tmp_path)
    request.services["m"].runtime.volumes = [f"{tmp_path / 'data'}:/data:ro"]
    request.services["m"].runtime.shm_size = "16g"
    out = str(_plan(_ServedBackend(), request))
    assert f"  mount /data: from {tmp_path / 'data'}, ro (runtime.volumes)\n" in out
    assert "  shm_size: 16g (its own /dev/shm, in place of --ipc host)\n" in out
    assert f"--publish 127.0.0.1:<auto>:<auto> --shm-size 16g --volume {tmp_path / 'data'}:/data:ro" in out


def test_a_dry_run_shows_the_health_path_the_server_is_polled_on(tmp_path):
    request = _request(tmp_path)
    request.services["m"].engine.health_path = "/v1/models"
    text = str(_plan(_ServedBackend(), request))
    assert "ready: GET http://127.0.0.1:<auto>/v1/models (timeout 20s after the launch)" in text


def test_a_plans_venv_cache_is_the_one_its_workloads_are_rebuilt_in(tmp_path, docker):
    # Copilot on #73: once the servers are up, the workloads are built again against their live
    # endpoints; that must pick the interpreters in the cache the plan was made in.
    seen = []

    class Recording(_ServedBackend):
        def native_env(self, wl=None, svc=None):
            seen.append(VenvCache.default().root)
            return EnvSpec(python=Path(sys.executable), cache=VenvCache.default())

    orchestrator = RunOrchestrator(_registry(Recording()))
    mine = VenvCache.under(tmp_path / "mine")
    with mine.activate():
        plan = orchestrator.plan(_request(tmp_path, workloads=(("m", "a"),)))
    seen.clear()
    orchestrator.run(plan)  # outside the cache it was planned in
    assert seen and set(seen) == {mine.root}


def _depending(tmp_path, depends_on, workloads, sglang=()):
    """A request whose services are the keys of ``depends_on``, each depending on the services it
    maps to; the ones in ``sglang`` are SGLang servers, the others vLLM."""
    request = _request(tmp_path, services=tuple(depends_on), workloads=workloads).model_dump(mode="json")
    for name, needed in depends_on.items():
        request["services"][name]["depends_on"] = list(needed)
        if name in sglang:
            engine = {"type": "sglang", "model": f"/models/{name}", "startup_timeout": 20}
            request["services"][name]["engine"] = engine
            request["services"][name]["runtime"]["image"] = "lmsysorg/sglang:test"
    return EvalRequest.model_validate(request)


def _started(docker) -> list[str]:
    """The services whose server ``docker run`` started, in order."""
    return [call[call.index("--label") + 1].removeprefix("quark-eval.service=") for call in docker.runs()]


def _stopped(docker) -> list[str]:
    """The services whose container was removed, in order (``quark-eval-<service>-<hash>``)."""
    removed = [call[-1] for call in docker.calls() if call[:2] == ["rm", "--force"]]
    return [name.removeprefix("quark-eval-").rsplit("-", 1)[0] for name in removed]


def test_servers_start_after_the_ones_they_depend_on_are_up_together_and_stop_in_the_reverse_order(
    tmp_path, docker, monkeypatch
):
    up: list[int] = []
    real_run_phases = orchestrator._run_phases

    def run_phases(*args, **kwargs):
        up.append(len(_container_pids(docker)))  # the containers up while a workload runs
        return real_run_phases(*args, **kwargs)

    monkeypatch.setattr(orchestrator, "_run_phases", run_phases)
    # The workloads name the dependents first: depends_on, not the order of first use, decides.
    graph = {"front": ["middle"], "middle": ["back"], "back": [], "spare": []}
    request = _depending(tmp_path, graph, workloads=(("front", "a"), ("back", "b")))
    result = _run(_ServedBackend(), request)

    assert _started(docker) == ["back", "middle", "front"]  # "middle": no workload uses it; "spare": nothing does
    assert up == [3, 3]
    assert _stopped(docker) == ["front", "middle", "back"]
    assert [run.status for run in result.runs] == ["completed", "completed"]
    assert [run.provenance["server"]["service"] for run in result.runs] == ["front", "back"]
    assert (tmp_path / "out" / "logs" / "server-middle.log").exists()
    assert all(_gone(pid) for pid in _container_pids(docker))


def test_without_depends_on_servers_start_in_the_order_of_first_use(tmp_path, docker):
    request = _depending(tmp_path, {"n": [], "m": []}, workloads=(("m", "a"), ("n", "b"), ("m", "c")))
    _run(_ServedBackend(), request)
    assert _started(docker) == ["m", "n"] and _stopped(docker) == ["n", "m"]


def test_a_vllm_and_an_sglang_server_used_by_different_workloads_run_together(tmp_path, docker, monkeypatch):
    monkeypatch.setattr(SglangServer, "poll_interval", 0.05)
    graph = {"candidate": ["reference"], "reference": []}
    request = _depending(tmp_path, graph, workloads=(("candidate", "a"), ("reference", "b")), sglang=("candidate",))
    result = _run(_ServedBackend(), request)

    assert _started(docker) == ["reference", "candidate"] and _stopped(docker) == ["candidate", "reference"]
    reference, candidate = docker.runs()
    assert reference[reference.index("--entrypoint") + 1] == "vllm" and "example/engine:1.0" in reference
    assert "sglang.launch_server" in candidate and "lmsysorg/sglang:test" in candidate
    on_candidate, on_reference = result.runs
    assert on_candidate.status == on_reference.status == "completed"
    assert on_candidate.provenance["server"]["service"] == "candidate"
    assert on_reference.provenance["server"]["service"] == "reference"
    assert on_candidate.provenance["reached"] != on_reference.provenance["reached"]  # each its own server


def test_a_dependency_that_does_not_start_fails_its_dependents_workloads_and_they_never_start(
    tmp_path, docker, monkeypatch
):
    monkeypatch.setenv("FAKE_DOCKER_FAIL_SERVICE", "middle")
    graph = {"front": ["middle"], "middle": ["back"], "back": []}
    request = _depending(tmp_path, graph, workloads=(("front", "a"), ("back", "b")))
    ran = _ran_tasks(monkeypatch)
    result = _run(_ServedBackend(), request)

    assert [run.status for run in result.runs] == ["failed", "completed"]
    assert ran == ["b"]
    assert _started(docker) == ["back", "middle"]  # "front" was never started
    front_log = tmp_path / "out" / "logs" / "server-front.log"
    assert result.runs[0].error == (
        "server 'front' did not start: server 'front': its dependency, service 'middle', is not ready: "
        f"server 'middle' exited with code 125 before it was ready (log: {front_log})"
    )
    assert result.runs[0].provenance["server"]["service"] == "front"
    # What the run depended on, transitively, as it was: the one that did not start says why.
    depends_on = result.runs[0].provenance["depends_on"]
    assert list(depends_on) == ["back", "middle"]
    assert depends_on["middle"]["start_error"].startswith("server 'middle' exited with code 125")
    assert depends_on["back"]["image_id"] and "start_error" not in depends_on["back"]
    assert "depends_on" not in result.runs[1].provenance  # "back" depends on nothing
    assert "back" in _stopped(docker) and "front" not in _stopped(docker)
    assert all(_gone(pid) for pid in _container_pids(docker))
    assert (tmp_path / "out" / "quark_eval_result.yaml").exists()


def test_a_dependency_that_cannot_be_prepared_leaves_its_dependents_unprepared(tmp_path, docker, monkeypatch):
    real_prepare = DockerRuntime.prepare
    prepared: list[str] = []

    def prepare(self):
        prepared.append(self.name)
        if self.name == "back":
            raise RuntimeError("pulling example/engine:1.0 failed")
        real_prepare(self)

    monkeypatch.setattr(DockerRuntime, "prepare", prepare)
    graph = {"front": ["back"], "back": [], "other": []}
    result = _run(_ServedBackend(), _depending(tmp_path, graph, workloads=(("front", "a"), ("other", "b"))))
    assert [run.status for run in result.runs] == ["failed", "completed"]
    assert "front" not in prepared  # not prepared: its dependency is not there
    assert "its dependency, service 'back', is not ready: " in result.runs[0].error
    assert _started(docker) == ["other"]


def test_a_rerun_starts_a_dependency_whose_own_workloads_all_finished(tmp_path, docker):
    # §6.1 (resume) starts only the servers the remaining workloads use; depends_on adds what those need.
    graph = {"front": ["back"], "back": []}
    request = _depending(tmp_path, graph, workloads=(("back", "a"), ("front", "b")))
    _run(_ServedBackend(), request)
    assert _started(docker) == ["back", "front"]

    orchestrator = RunOrchestrator(_registry(_ServedBackend()))
    plan = orchestrator.plan(request, ["served-2"])  # only front's workload runs again
    assert list(plan.servers) == ["back", "front"]  # back: no workload of its own left, but front needs it
    again = orchestrator.run(plan)
    assert again.runs[0].reused_from is not None and again.runs[1].reused_from is None
    assert _started(docker) == ["back", "front", "back", "front"]
    assert all(_gone(pid) for pid in _container_pids(docker))


class _Api:
    """An endpoint someone else runs, for a service of engine.type api: a stdlib HTTP server on
    this machine that answers every path with 200, except the models route, which answers
    ``models_status``."""

    def __init__(self, models_status: int = 200) -> None:
        import http.server
        import threading

        api = self
        self.paths: list[str] = []
        self.models_status = models_status

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - the stdlib's name
                api.paths.append(self.path)
                status = api.models_status if self.path == "/v1/models" else 200
                self.send_response(status)
                self.end_headers()
                self.wfile.write(b'{"data": []}')

            def log_message(self, *args: object) -> None:
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def api():
    found = _Api()
    yield found
    found.close()


def _with_api(tmp_path, api, graph, workloads, **engine):
    """A request whose services are the keys of ``graph``, each depending on the services it maps
    to: ``ext`` is of engine.type api at ``api``'s URL (``engine`` adds to it), the others vLLM
    servers quark-eval launches."""
    services: dict[str, dict] = {
        name: {
            "engine": {"type": "vllm", "model": f"/models/{name}", "startup_timeout": 20},
            "runtime": {"kind": "docker", "image": "example/engine:1.0"},
            "depends_on": list(needed),
        }
        for name, needed in graph.items()
        if name != "ext"
    }
    services["ext"] = {
        "engine": {"type": "api", "url": api.url, "id": "remote", **engine},
        "depends_on": list(graph.get("ext", [])),
    }
    return EvalRequest.model_validate(
        {
            "services": services,
            "workloads": [
                {"runtime": {"kind": "subprocess"}, "backend": "served", "service": svc, "tasks": [task]}
                for svc, task in workloads
            ],
            "output_dir": str(tmp_path / "out"),
        }
    )


def test_a_server_that_depends_on_an_api_service_starts_once_the_api_answers(tmp_path, docker, api):
    result = _run(_ServedBackend(), _with_api(tmp_path, api, {"front": ["ext"]}, workloads=(("front", "a"),)))
    [run] = result.runs
    assert run.status == "completed", run.error
    assert api.paths[0] == "/v1/models"  # checked once, before "front" started
    assert _started(docker) == ["front"]
    record = run.provenance["depends_on"]["ext"]
    assert record["url"] == api.url and record["id"] == "remote" and record["health"].endswith("/v1/models")
    assert record["ready_at"]


def test_a_server_whose_api_dependency_is_not_ready_is_not_started_and_its_workloads_fail(tmp_path, docker, api):
    api.models_status = 404
    request = _with_api(tmp_path, api, {"front": ["ext"], "other": []}, workloads=(("front", "a"), ("other", "b")))
    result = _run(_ServedBackend(), request)
    assert [run.status for run in result.runs] == ["failed", "completed"]
    assert _started(docker) == ["other"]  # "front" never started
    assert api.paths == ["/v1/models"]  # one check, no waiting
    error = result.runs[0].error
    assert "its dependency, service 'ext', is not ready: " in error
    assert f"GET {api.url}/models answered 404; set engine.health_path to a path that answers 200" in error
    assert result.runs[0].provenance["depends_on"]["ext"]["start_error"].startswith(f"GET {api.url}/models")


def test_an_api_dependency_that_does_not_answer_keeps_what_depends_on_it_off(tmp_path, docker):
    with socket.socket() as sock:  # a port nothing listens on once closed
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    gone = types.SimpleNamespace(url=f"http://127.0.0.1:{port}/v1")
    request = _with_api(tmp_path, gone, {"front": ["ext"]}, workloads=(("front", "a"),))
    [run] = _run(_ServedBackend(), request).runs
    assert run.status == "failed"
    assert _started(docker) == []
    assert f"its dependency, service 'ext', is not ready: GET {gone.url}/models did not answer: " in run.error


def test_an_api_dependency_is_checked_at_its_health_path_when_set(tmp_path, docker, api):
    api.models_status = 404  # not OpenAI-style: no models route
    request = _with_api(tmp_path, api, {"front": ["ext"]}, workloads=(("front", "a"),), health_path="/ping")
    [run] = _run(_ServedBackend(), request).runs
    assert run.status == "completed", run.error
    assert api.paths[0] == "/ping"


def test_a_server_only_an_api_service_needs_is_launched_and_recorded(tmp_path, docker, api, caplog):
    # "ext" is someone else's endpoint that needs "back", a server quark-eval launches; no workload uses "back".
    request = _with_api(tmp_path, api, {"ext": ["back"], "back": []}, workloads=(("ext", "a"),))
    plan = _plan(_ServedBackend(), request)
    assert list(plan.servers) == ["back"] and plan.servers["back"].dependency_only
    assert "server 'back' (engine.type=vllm, runtime.kind=docker) (dependency only: no workload uses it)" in (
        plan.commands()
    )
    caplog.set_level("INFO", logger="quark_eval")
    [run] = _run(_ServedBackend(), request).runs
    assert run.status == "completed", run.error
    assert _started(docker) == ["back"]
    assert "server" not in run.provenance  # an api service: no server of quark-eval's
    assert run.provenance["depends_on"]["back"]["service"] == "back"
    assert "starting server 'back' (dependency only: no workload uses it)" in caplog.text
    assert not [w for w in caplog.records if w.levelname == "WARNING" and "dependency only" in w.getMessage()]


def test_a_rerun_stops_when_a_dependency_was_configured_otherwise(tmp_path, docker):
    request = _depending(tmp_path, {"front": ["back"], "back": []}, workloads=(("front", "a"),))
    _run(_ServedBackend(), request)
    changed = request.with_overrides({"services.back.engine.args": ["--seed", "1"]})
    with pytest.raises(ConfigError, match=r"depends_on\.back\.engine\.args"):
        RunOrchestrator(_registry(_ServedBackend())).plan(changed)
    again = RunOrchestrator(_registry(_ServedBackend())).plan(request)  # unchanged: everything reused
    assert again.resume is not None and again.resume.remaining == []


def test_a_startup_that_fails_part_way_stops_the_started_servers_in_the_reverse_order(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_FAIL_SERVICE", "front")
    graph = {"front": ["middle"], "middle": ["back"], "back": []}
    result = _run(_ServedBackend(), _depending(tmp_path, graph, workloads=(("front", "a"),)))
    assert [run.status for run in result.runs] == ["failed"]
    assert result.runs[0].error.startswith("server 'front' did not start: server 'front' exited with code 125")
    assert _started(docker) == ["back", "middle", "front"]
    assert [name for name in _stopped(docker) if name != "front"] == ["middle", "back"]
    assert all(_gone(pid) for pid in _container_pids(docker))


def test_ctrl_c_during_a_workload_stops_the_servers_in_the_reverse_order(tmp_path, docker, monkeypatch):
    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(orchestrator, "_run_phases", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _run(_ServedBackend(), _depending(tmp_path, {"front": ["back"], "back": []}, workloads=(("front", "a"),)))
    assert _started(docker) == ["back", "front"] and _stopped(docker) == ["front", "back"]
    assert all(_gone(pid) for pid in _container_pids(docker))


def test_a_dry_run_shows_the_order_the_servers_start_in_and_starts_nothing(tmp_path, monkeypatch):
    def no_process(*a, **kw):
        raise AssertionError(f"dry run started a process: {a}")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    graph = {"candidate": ["reference"], "reference": [], "spare": []}
    request = _depending(tmp_path, graph, workloads=(("candidate", "a"),), sglang=("candidate",))
    plan = _plan(_ServedBackend(), request)
    assert list(plan.servers) == ["reference", "candidate"]
    out = plan.commands()
    assert "── dry-run: 2 servers, started in this order and stopped in the reverse: reference, candidate ──" in out
    reference = out.index("dry-run: server 'reference' (engine.type=vllm, runtime.kind=docker)")
    candidate = out.index("dry-run: server 'candidate' (engine.type=sglang, runtime.kind=docker)")
    assert reference < candidate < out.index("dry-run: backend 'served'")
    assert out.count("  depends_on: reference (ready before this server starts)") == 1
    assert out.index("  depends_on: reference") > candidate  # in the dependent's part
    assert "server 'spare'" not in out
    assert not (tmp_path / "out" / "logs").exists()


def test_a_dry_run_with_one_server_states_no_order(tmp_path):
    out = _plan(_ServedBackend(), _request(tmp_path)).commands()
    assert "started in this order" not in out and "depends_on" not in out


class _Scoring(_ServedBackend):
    """A served backend that reports a score, so a test can see it dropped."""

    def parse_output(self, request, wl, run_dir):
        run = super().parse_output(request, wl, run_dir)
        run.results = [TaskResult(task=wl.tasks[0], metrics=[Metric(name="acc", value=0.5)])]
        return run


def _kill_container(docker, service: str) -> None:
    """End service's container as an out-of-memory kill or a ``docker rm`` would: the daemon's
    process, outside quark-eval's hands."""
    [state] = [f for f in docker.state.glob(f"quark-eval-{service}-*") if not f.name.endswith(".labels")]
    os.killpg(int(state.read_text()), signal.SIGKILL)
    _gone(int(state.read_text()))


def _losing(monkeypatch, docker, service: str, after_task: str) -> list[str]:
    """Kill ``service``'s container once the workload of ``after_task`` ran; returns the tasks whose
    phases ran."""
    ran: list[str] = []
    real_run_phases = orchestrator._run_phases

    def run_phases(adapter, request, wl, *args, **kwargs):
        ran.append(wl.tasks[0])
        try:
            return real_run_phases(adapter, request, wl, *args, **kwargs)
        finally:
            if wl.tasks[0] == after_task:
                _kill_container(docker, service)

    monkeypatch.setattr(orchestrator, "_run_phases", run_phases)
    return ran


def test_a_workload_whose_server_was_lost_is_interrupted_with_no_score(tmp_path, docker, monkeypatch):
    ran = _losing(monkeypatch, docker, "m", after_task="a")
    result = _run(_Scoring(), _request(tmp_path))

    first, second = result.runs
    assert first.status == "interrupted" and first.results == []
    assert first.error.startswith("its server was lost while it ran: server 'm': its container exited with code ")
    assert f"(log: {tmp_path / 'out' / 'logs' / 'server-m.log'})" in first.error
    assert first.provenance["backend_status"] == "completed"  # the backend said so; it is no score
    assert first.provenance["server"]["service"] == "m"
    assert first.backend["argv_sha256"]
    # The next workload on that server never starts.
    assert ran == ["a"]
    assert second.status == "interrupted" and second.id == "served-2"
    assert second.error.startswith("not started: its server was lost: server 'm': its container exited")
    assert second.provenance["server"]["service"] == "m"
    # Recorded as any run is, but for the command: none ran.
    assert set(second.provenance["pins"]) == set(first.provenance["pins"]) and "env_spec" in second.provenance
    assert "argv_sha256" not in second.backend
    assert result.interrupted == [first, second] and result.failed == []
    written = yaml.safe_load((tmp_path / "out" / "quark_eval_result.yaml").read_text())
    assert [run["status"] for run in written["runs"]] == ["interrupted", "interrupted"]


def test_the_workloads_a_lost_server_interrupted_are_recorded_and_run_again(tmp_path, docker, monkeypatch):
    out, run_phases = tmp_path / "out", orchestrator._run_phases
    _losing(monkeypatch, docker, "m", after_task="a")
    first, second = _run(_Scoring(), _request(tmp_path)).runs
    cut, waiting = (WorkloadRecord.load(out / "workloads" / run.id) for run in (first, second))
    assert (cut.status, waiting.status) == ("interrupted", "interrupted")
    assert cut.run == first and waiting.run == second
    assert cut.started and waiting.started is None  # the second one never started
    assert cut.ran_from.keys() == {"backend"}  # the server's image is in its service's config
    # What the waiting one's run points to is there: its directory was not cleared after it was written.
    environment = second.provenance["environment"]
    assert Path(environment["installed"]).is_file() and Path(environment["environ"]).is_file()
    assert cut.config["service"]["runtime"]["image"] == "example/engine:1.0"

    monkeypatch.setattr(orchestrator, "_run_phases", run_phases)  # this time the server stays
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OutputDirInUseWarning)
        again = _run(_Scoring(), _request(tmp_path))
    assert [run.status for run in again.runs] == ["completed", "completed"]
    assert [run.reused_from for run in again.runs] == [None, None]
    assert [WorkloadRecord.load(out / "workloads" / run.id).rerun_of for run in again.runs] == ["interrupted"] * 2

    # Both finished now: a third run runs neither.
    ran = _losing(monkeypatch, docker, "m", after_task="none")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OutputDirInUseWarning)
        third = _run(_Scoring(), _request(tmp_path))
    assert ran == [] and all(run.reused_from is not None for run in third.runs)
    assert [run.results[0].metrics[0].value for run in third.runs] == [0.5, 0.5]


def test_a_lost_server_interrupts_only_its_own_workloads(tmp_path, docker, monkeypatch):
    ran = _losing(monkeypatch, docker, "first", after_task="a")
    request = _request(
        tmp_path, services=("first", "second"), workloads=(("first", "a"), ("second", "b"), ("first", "c"))
    )
    result = _run(_Scoring(), request)

    assert [run.status for run in result.runs] == ["interrupted", "completed", "interrupted"]
    assert ran == ["a", "b"]
    assert result.run("served-2").results[0].metrics[0].value == 0.5  # the healthy server's score stands
    assert all(_gone(pid) for pid in _container_pids(docker))


def test_a_failed_workload_on_a_healthy_server_stays_failed(tmp_path, docker):
    result = _run(_ServedBackend(snippet="raise SystemExit('evaluator failed')"), _request(tmp_path))
    assert [run.status for run in result.runs] == ["failed", "failed"]
    assert result.interrupted == []


def test_a_workload_that_lost_its_server_and_failed_is_interrupted(tmp_path, docker, monkeypatch):
    # The workload reaches the server only after it is gone, so the backend fails: the loss is why.
    real_run_phases = orchestrator._run_phases

    def run_phases(*args, **kwargs):
        _kill_container(docker, "m")
        return real_run_phases(*args, **kwargs)

    monkeypatch.setattr(orchestrator, "_run_phases", run_phases)
    result = _run(_ServedBackend(), _request(tmp_path, workloads=(("m", "a"),)))
    [run] = result.runs
    assert run.status == "interrupted"
    assert run.provenance["backend_status"] == "failed" and "backend_error" in run.provenance


def test_lost_says_why_a_started_server_no_longer_serves(tmp_path, docker, monkeypatch):
    request = _request(tmp_path, workloads=(("m", "a"),))
    servers = LaunchedServers.for_request(request, tmp_path / "logs")
    server = servers.get("m")
    assert server is not None and servers.get("other") is None and servers.get(None) is None
    assert server.lost() == "it is not running (never started, or stopped)"
    with servers:
        assert server.lost() is None
        with monkeypatch.context() as patch:
            patch.setattr(VllmServer, "is_ready", lambda self, base, engine, timeout=5.0: False)
            assert re.fullmatch(r"GET http://127\.0\.0\.1:\d+/health did not answer within 10s", server.lost() or "")
        with monkeypatch.context() as patch:  # the daemon says it stopped, while its CLI still runs
            patch.setenv("FAKE_DOCKER_RUNNING", "false")
            assert server.lost() == "its container no longer runs"
        _kill_container(docker, "m")
        assert server.lost() in (
            # The CLI in the foreground exits with its container; until it does, the daemon says so.
            *(f"its container exited with code {code}" for code in (-9, 137, 247)),
            "its container no longer runs",
        )
    assert server.lost() == "it is not running (never started, or stopped)"


def test_a_server_whose_workloads_all_finished_is_not_started_again(tmp_path, docker):
    request = _request(tmp_path, services=("m", "n"), workloads=(("m", "a"), ("n", "b")))
    first = _run(_ServedBackend(), request)
    assert len(docker.runs()) == 2

    orchestrator = RunOrchestrator(_registry(_ServedBackend()))
    again = orchestrator.run(orchestrator.plan(request, ["served-2"]))  # only n's workload runs
    assert len(docker.runs()) == 3 and "quark-eval-n-" in " ".join(docker.runs()[-1])
    assert again.runs[0].reused_from is not None and again.runs[1].reused_from is None
    assert again.model["server"] == first.model["server"]  # m's, from its reused run: m did not start

    plan = orchestrator.plan(request)
    assert not plan.servers  # everything finished: nothing to start (an empty PlannedServers, #120)
    assert [run.status for run in orchestrator.run(plan).runs] == ["completed", "completed"]
    assert len(docker.runs()) == 3


def test_a_server_that_did_not_start_leaves_failed_records_and_a_rerun_runs_its_workloads(
    tmp_path, docker, monkeypatch
):
    # QUARK-1735 and §6.1 together: the failed start is recorded per workload, and a rerun with the
    # server fixed runs those workloads again and reuses the ones that completed.
    monkeypatch.setenv("FAKE_DOCKER_FAIL_SERVICE", "second")
    request = _request(tmp_path, services=("first", "second"), workloads=(("first", "a"), ("second", "b")))
    first = _run(_ServedBackend(), request)
    assert [run.status for run in first.runs] == ["completed", "failed"]
    record = WorkloadRecord.load(tmp_path / "out" / "workloads" / "served-2")
    assert record is not None and record.status == "failed" and record.started is None
    monkeypatch.delenv("FAKE_DOCKER_FAIL_SERVICE")
    again = _run(_ServedBackend(), request)
    assert [run.status for run in again.runs] == ["completed", "completed"]
    assert again.runs[0].reused_from is not None and again.runs[1].reused_from is None
    record = WorkloadRecord.load(tmp_path / "out" / "workloads" / "served-2")
    assert record is not None and record.rerun_of == "failed"


def test_a_finished_workload_whose_server_image_tag_moved_stops_the_rerun(tmp_path, docker, monkeypatch):
    # §6.1: a re-pointed tag is caught where the image is on this machine, compared with the image
    # the finished run's container ran; read with `docker image inspect`, never pulled.
    request = _request(tmp_path, workloads=(("m", "a"),))
    first = _run(_ServedBackend(), request)
    assert first.runs[0].provenance["server"]["image_id"] == "sha256:feed"
    orchestrator = RunOrchestrator(_registry(_ServedBackend()))
    assert orchestrator.plan(request).resume.remaining == []  # the same image: reused
    monkeypatch.setenv("FAKE_DOCKER_IMAGE_ID", "sha256:beef")  # the tag now names another image
    with pytest.raises(
        ConfigError, match=r"its server's image example/engine:1\.0 is sha256:beef on this machine now, not sha256:feed"
    ):
        orchestrator.plan(request)
    assert not any(call[0] == "pull" for call in docker.calls())
    pulls_before = len(docker.runs())
    monkeypatch.setenv("FAKE_DOCKER_IMAGE_MISSING", "1")  # not on this machine: nothing to compare
    assert orchestrator.plan(request).resume.remaining == [] and len(docker.runs()) == pulls_before


@pytest.mark.parametrize("daemon", ["unreachable", "hangs"])
def test_a_daemon_that_cannot_say_does_not_make_a_healthy_server_lost(tmp_path, docker, monkeypatch, daemon):
    # Only what is known counts against a server: with no answer about the container, its health path decides.
    servers = LaunchedServers.for_request(_request(tmp_path, workloads=(("m", "a"),)), tmp_path / "logs")
    server = servers.get("m")
    assert server is not None
    with servers:
        monkeypatch.setenv("FAKE_DOCKER_RUNNING", daemon)
        monkeypatch.setattr(DockerRuntime, "lost_probe_timeout", 1.0)  # how long the daemon is waited for, too
        assert server.lost() is None
        with monkeypatch.context() as patch:
            patch.setattr(VllmServer, "is_ready", lambda self, base, engine, timeout=5.0: False)
            assert re.fullmatch(r"GET http://127\.0\.0\.1:\d+/health did not answer within 1s", server.lost() or "")


def test_a_run_keeps_its_scores_when_the_daemon_stops_answering(tmp_path, docker, monkeypatch):
    real_run_phases = orchestrator._run_phases

    def run_phases(*args, **kwargs):
        monkeypatch.setenv("FAKE_DOCKER_RUNNING", "unreachable")  # from the first workload on
        return real_run_phases(*args, **kwargs)

    monkeypatch.setattr(orchestrator, "_run_phases", run_phases)
    result = _run(_Scoring(), _request(tmp_path))
    assert [run.status for run in result.runs] == ["completed", "completed"]
    assert all(run.results[0].metrics[0].value == 0.5 for run in result.runs)
    assert all(_gone(pid) for pid in _container_pids(docker))


def test_an_interrupted_workload_with_a_pin_problem_stays_interrupted(tmp_path, docker, monkeypatch):
    # A pin problem fails a completed run; it must not turn a lost server into the model's failure (exit 3).
    class Observing(_Scoring):
        def parse_output(self, request, wl, run_dir):
            run = super().parse_output(request, wl, run_dir)
            run.observed_pins = {Layer.BENCHMARK: Pin.ref("ds@1")}  # a layer it does not declare
            return run

    _losing(monkeypatch, docker, "m", after_task="a")
    result = _run(Observing(), _request(tmp_path))
    first, second = result.runs
    assert first.status == "interrupted" and first.results == []
    assert first.error.startswith("its server was lost while it ran: server 'm': ") and "; pins: " in first.error
    assert result.interrupted == [first, second] and result.failed == []


# ---- the server's monitor (QUARK-1498) --------------------------------------------------------

# A phase that ends its server's container, as an out-of-memory kill would, says which process it
# is, and lasts: only being stopped ends it.
_LOSES_AND_LASTS = """
import os, signal, sys, time
from pathlib import Path
for state in Path(os.environ["FAKE_DOCKER_STATE"]).glob("quark-eval-*"):
    if not state.name.endswith(".labels"):
        os.killpg(int(state.read_text()), signal.SIGKILL)
Path(os.environ["FAKE_PHASE_STARTED"]).write_text(str(os.getpid()))
time.sleep(120)
"""

# A phase that reaches the server, says it started, and ends once the test lets it.
_WAITS = """
import os, sys, time, urllib.request
from pathlib import Path
url, out = sys.argv[1], sys.argv[2]
urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url.removesuffix("/v1") + "/health", timeout=5)
if out.endswith("-a"):
    Path(os.environ["FAKE_PHASE_STARTED"]).write_text(str(os.getpid()))
    deadline = time.monotonic() + 60
    while not Path(os.environ["FAKE_PHASE_GO"]).exists() and time.monotonic() < deadline:
        time.sleep(0.01)
open(out, "w").write(url)
"""


def _monitors() -> list[str]:
    return [thread.name for thread in threading.enumerate() if thread.name.startswith("quark-eval-monitor")]


def test_a_server_lost_while_a_workload_runs_stops_the_workload(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_PHASE_STARTED", str(tmp_path / "phase-started"))
    request = _request(tmp_path, engine={"monitor_interval": 0.1, "monitor_failures": 2})
    started = time.monotonic()
    result = _run(_Scoring(snippet=_LOSES_AND_LASTS), request)
    assert time.monotonic() - started < 60  # the phase alone lasts two minutes

    first, second = result.runs
    assert first.status == "interrupted" and first.results == []
    assert re.fullmatch(
        r"its server was lost while it ran: server 'm': its container (exited with code -?\d+|no longer runs) "
        r"\(log: .*server-m\.log\)",  # an exited container is the loss at the first check that sees it
        first.error,
    ), first.error
    assert "backend_status" not in first.provenance  # the backend never ended on its own
    assert first.backend["argv_sha256"] and Path(first.provenance["phase_logs"]).is_dir()
    # The evaluator went with its workload, and nothing is left of the server or its monitor.
    assert _gone(int((tmp_path / "phase-started").read_text()))
    assert all(_gone(pid) for pid in _container_pids(docker)) and _monitors() == []
    # When the server stopped answering is with the run that was running; the server's own record has none.
    [outage] = first.provenance["server"]["outages"]
    assert outage["finished"] is None and outage["reason"].startswith("its container ")
    assert "outages" not in result.model["server"]
    # The workload that waited for the server is not started: no outage is its.
    assert second.status == "interrupted" and "outages" not in second.provenance["server"]
    assert second.error.startswith("not started: its server was lost: server 'm': its container ")
    assert result.interrupted == [first, second] and result.failed == []
    written = yaml.safe_load((tmp_path / "out" / "quark_eval_result.yaml").read_text())
    assert written["runs"][0]["provenance"]["server"]["outages"] == [outage]


def test_an_outage_the_server_came_back_from_is_recorded_and_warned_about(tmp_path, docker, monkeypatch):
    started, go = tmp_path / "phase-started", tmp_path / "phase-go"
    monkeypatch.setenv("FAKE_PHASE_STARTED", str(started))
    monkeypatch.setenv("FAKE_PHASE_GO", str(go))
    real_ready = VllmServer.is_ready
    failed, answered = [], []

    def is_ready(self, base, engine, timeout=5.0):
        # The server stops answering for two checks while workload a's phase runs.
        if started.exists() and len(failed) < 2:
            failed.append(base)
            return False
        if failed:
            answered.append(base)
            if len(answered) == 2:  # the monitor has seen it answer again
                go.touch()
        return real_ready(self, base, engine, timeout)

    monkeypatch.setattr(VllmServer, "is_ready", is_ready)
    request = _request(tmp_path, engine={"monitor_interval": 0.05, "monitor_failures": 5})
    with pytest.warns(ServerWarning) as caught:
        result = _run(_Scoring(snippet=_WAITS), request)

    first, second = result.runs
    assert [run.status for run in result.runs] == ["completed", "completed"], [run.error for run in result.runs]
    assert first.results[0].metrics[0].value == 0.5  # its score stands: the backend got through
    [outage] = first.provenance["server"]["outages"]
    assert set(outage) == {"started", "finished", "duration_seconds", "reason"}  # as provenance.timing has them
    assert re.fullmatch(r"GET http://127\.0\.0\.1:\d+/health did not answer within 10s", outage["reason"])
    assert outage["finished"] is not None and 0 < outage["duration_seconds"] < 30
    assert "outages" not in second.provenance["server"]  # it was over before this one began
    assert "outages" not in result.model["server"]  # per run only
    said = [str(warning.message) for warning in caught if "was unreachable" in str(warning.message)]
    assert len(said) == 1 and re.fullmatch(
        rf"server 'm' was unreachable for [\d.]+ s during workload '{first.id}'; "
        r"requests may have failed and been retried by the backend",
        said[0],
    ), said
    assert _monitors() == []


def test_a_run_whose_server_answers_throughout_records_no_outage(tmp_path, docker):
    result = _run(_ServedBackend(), _request(tmp_path, engine={"monitor_interval": 0.05, "monitor_failures": 1}))
    assert [run.status for run in result.runs] == ["completed", "completed"]
    assert "outages" not in result.model["server"]
    assert all("outages" not in run.provenance["server"] for run in result.runs)
    assert _monitors() == []


def test_an_outage_not_over_as_the_workload_ends_is_ended_by_the_check_at_its_end(tmp_path, docker, monkeypatch):
    # One failed check, and the workload ends before the monitor's next: the run's own check passes.
    started, go = tmp_path / "phase-started", tmp_path / "phase-go"
    monkeypatch.setenv("FAKE_PHASE_STARTED", str(started))
    monkeypatch.setenv("FAKE_PHASE_GO", str(go))
    real_ready = VllmServer.is_ready
    failed = []

    def is_ready(self, base, engine, timeout=5.0):
        if started.exists() and not failed:
            failed.append(base)
            go.touch()
            return False
        return real_ready(self, base, engine, timeout)

    monkeypatch.setattr(VllmServer, "is_ready", is_ready)
    # The checks are far enough apart that the workload ends between the failed one and the next.
    request = _request(tmp_path, workloads=(("m", "a"),), engine={"monitor_interval": 2, "monitor_failures": 5})
    with pytest.warns(ServerWarning, match="server 'm' was unreachable for "):
        result = _run(_Scoring(snippet=_WAITS), request)
    [run] = result.runs
    assert run.status == "completed" and len(failed) == 1
    [outage] = run.provenance["server"]["outages"]
    assert outage["finished"] is not None


def test_a_workload_is_watched_only_while_it_runs_and_however_it_ends(tmp_path, docker, monkeypatch):
    watched: list[list[str]] = []
    real_run_phases = orchestrator._run_phases

    def run_phases(adapter, request, wl, *args, **kwargs):
        watched.append(_monitors())
        if wl.tasks[0] == "b":
            raise KeyboardInterrupt  # a Ctrl-C while the second workload runs
        return real_run_phases(adapter, request, wl, *args, **kwargs)

    monkeypatch.setattr(orchestrator, "_run_phases", run_phases)
    request = _request(tmp_path, services=("first", "second"), workloads=(("first", "a"), ("second", "b")))
    with pytest.raises(KeyboardInterrupt):
        _run(_ServedBackend(), request)
    # Each workload's phases ran with the monitor of its own server, and of no other.
    assert watched == [["quark-eval-monitor-first"], ["quark-eval-monitor-second"]]
    assert _monitors() == [] and all(_gone(pid) for pid in _container_pids(docker))


# ---- argv_sha256 on a launched server (QUARK-1647) ------------------------------------


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_an_auto_port_workloads_argv_hash_is_the_same_in_the_plan_and_the_run(tmp_path, docker):
    orch = RunOrchestrator(_registry(_ServedBackend()))
    plan = orch.plan(_request(tmp_path))
    planned = {p.id: p.argv_sha256 for p in plan.workloads}
    assert "<auto>" in plan.workloads[0].phases[0].argv[3]  # planned against the placeholder
    result = orch.run(plan)
    assert [run.status for run in result.runs] == ["completed", "completed"]
    assert {run.id: run.backend["argv_sha256"] for run in result.runs} == planned
    assert len(set(planned.values())) == 2  # the task still counts


def test_runs_on_servers_at_other_ports_record_the_same_argv_hash(tmp_path, docker):
    def run(**runtime):
        request = _request(tmp_path, workloads=(("m", "a"),))
        request.services["m"].runtime = request.services["m"].runtime.model_copy(update=runtime)
        # The second run, in the same output_dir, runs fresh: resuming would stop on its other
        # runtime.port (QUARK-1765), while the hash must not see the port.
        orchestrator = RunOrchestrator(_registry(_ServedBackend()))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the second run replaces the first's finished workload
            [run] = orchestrator.run(orchestrator.plan(request, bool(runtime))).runs
        assert run.status == "completed"
        return run.provenance["reached"], run.backend["argv_sha256"]

    auto_url, auto_hash = run()
    port = _free_port()
    fixed_url, fixed_hash = run(port=port)
    assert auto_url != fixed_url and fixed_url == f"http://127.0.0.1:{port}/v1"
    assert auto_hash == fixed_hash
