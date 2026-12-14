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
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest

from quark_eval import Evaluator, ServerStartError, envs, orchestrator
from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.config import EvalRequest
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.endpoint import ServedEndpoint
from quark_eval.engines.vllm import VllmServer
from quark_eval.envs import VenvCache
from quark_eval.errors import ConfigError, OverrideReplacedWarning, ServerWarning
from quark_eval.host import Host, ProcessStatus
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.registry import BackendRegistry
from quark_eval.result import BackendRun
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
        return Capabilities(needs_url=True)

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


def _request(tmp_path, services=("m",), workloads=(("m", "a"), ("m", "b"))):
    return EvalRequest.model_validate(
        {
            "services": {
                name: {
                    "engine": {"type": "vllm", "model": f"/models/{name}", "startup_timeout": 20},
                    "runtime": {"kind": "docker", "image": "example/engine:1.0"},
                }
                for name in services
            },
            "workloads": [{"backend": "served", "service": svc, "tasks": [task]} for svc, task in workloads],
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


def test_a_server_that_fails_to_start_fails_the_run_and_stops_the_ones_started(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_FAIL_SERVICE", "second")
    request = _request(tmp_path, services=("first", "second"), workloads=(("first", "a"), ("second", "b")))
    with pytest.raises(ServerStartError, match="server 'second' exited with code 125 before it was ready"):
        _run(_ServedBackend(), request)
    removed = [call[-1] for call in docker.calls() if call[:2] == ["rm", "--force"]]
    assert any(name.startswith("quark-eval-first-") for name in removed)
    assert all(_gone(pid) for pid in _container_pids(docker))
    assert not (tmp_path / "out" / "quark_eval_result.yaml").exists()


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
    assert {"HF_HOME", "HIP_VISIBLE_DEVICES", "HF_TOKEN"} <= set(names.split())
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
    assert plan.servers is not None and list(plan.servers.servers) == ["m"]
    result = evaluator.run(plan)
    assert [run.status for run in result.runs] == ["completed", "completed"]
    assert result.model["server"]["image_digest"] == "example/engine@sha256:beef"
    assert all(_gone(pid) for pid in _container_pids(docker))


def test_a_sigterm_during_a_workload_stops_the_server_and_restores_the_handler(tmp_path, docker, monkeypatch):
    # Copilot on #73: Python dies on SIGTERM without unwinding, and the docker CLI (its own
    # session) and the container (the daemon's) outlived the run with its GPUs.
    before = signal.getsignal(signal.SIGTERM)

    def terminated(*args, **kwargs):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)
        raise AssertionError("SIGTERM did not unwind the run")

    monkeypatch.setattr(orchestrator, "_run_phases", terminated)
    with pytest.raises(SystemExit) as exc:
        _run(_ServedBackend(), _request(tmp_path))
    assert exc.value.code == 128 + signal.SIGTERM
    assert any(call[:2] == ["rm", "--force"] for call in docker.calls())
    assert all(_gone(pid) for pid in _container_pids(docker))
    assert signal.getsignal(signal.SIGTERM) is before


def test_an_ignored_sigterm_stays_ignored():
    before = signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        servers = LaunchedServers({})
        with servers:
            assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGTERM, before)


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
            "workloads": [{"backend": "served", "service": "m", "tasks": ["a"]}],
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
