# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A workload whose backend runs in a container of an image, with the image's own Python and packages
(``workloads[].runtime: {kind: docker, environment: image}``, QUARK-1663 step 3, design section 4.2).
The stand-in docker CLI (conftest) runs each phase's command in place of the container."""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

import pytest

from quark_eval import envs
from quark_eval.backend import EnvSpec, Invocation
from quark_eval.backends.echo import EchoBackend
from quark_eval.config import EvalRequest, Mount, Workload
from quark_eval.docker_runtime import OWNER_LABEL, DockerContainer, DockerImage, DockerPhaseRunner
from quark_eval.endpoint import DockerBridgeNetwork
from quark_eval.errors import (
    ConfigError,
    ImageEnvironmentWarning,
    OverrideReplacedWarning,
    ServerWarning,
    UnsupportedError,
)
from quark_eval.gpus import RocmGpus
from quark_eval.host import Host
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.overrides import REDACTED
from quark_eval.phase_runner import PhaseCancelled
from quark_eval.planning import PlannedWorkload
from quark_eval.process_owner import ProcessOwner
from quark_eval.registry import BackendRegistry
from quark_eval.result import BackendRun

IMAGE = "example/engine:1.0"

pytestmark = [
    pytest.mark.skipif(
        Host.current().name in DockerPhaseRunner.unsupported_hosts,
        reason=f"a backend's docker runtime does not run on {Host.current().name}",
    ),
    pytest.mark.filterwarnings("ignore::quark_eval.errors.ImageEnvironmentWarning"),
]


@pytest.fixture(autouse=True)
def _cpu_machine(monkeypatch, tmp_path):
    """A CPU machine (no device-group probe) with no Hugging Face cache of its own and no override."""
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.setenv("DOCKER_CONFIG", str(tmp_path / "no-docker-config"))  # not this user's own context


def _request(tmp_path, runtime=None, **workload) -> EvalRequest:
    entry = {
        "id": "w",
        "backend": "echo",
        "tasks": ["hellaswag"],
        "runtime": {"kind": "docker", "image": IMAGE, **(runtime or {})},
        **workload,
    }
    return EvalRequest.model_validate({"workloads": [entry], "output_dir": str(tmp_path / "out")})


def _plan(request, registry=None):
    return RunOrchestrator(registry).plan(request)


def _run(request, registry=None):
    orchestrator = RunOrchestrator(registry)
    return orchestrator.run(orchestrator.plan(request))


def _backend_runs(docker) -> list[list[str]]:
    """The ``docker run`` calls that ran a phase (not the package list's, nor the GPU device-group probe)."""
    return [
        call
        for call in docker.calls()
        if call[0] == "run"
        and any("quark-eval.workload=" in a for a in call)
        and call[call.index("--entrypoint") + 1] != "stat"
    ]


# ---- the plan --------------------------------------------------------------------------------


def test_a_backend_in_an_image_runs_the_images_python_and_says_it_is_outside_the_pinned_venv(tmp_path):
    with pytest.warns(ImageEnvironmentWarning, match=rf"backend 'echo' runs in a container of {IMAGE}"):
        plan = _plan(_request(tmp_path))
    [planned] = plan.workloads
    assert planned.interpreter.image == IMAGE
    assert planned.interpreter.python == Path("python")  # the image's, on its PATH
    assert planned.invocation.phases[0].argv[0] == "python"
    harness = planned.pins.record()["harness"]
    assert harness["kind"] == "digest" and "value" not in harness  # the run supplies it once it pulled the image


def test_a_managed_environment_is_refused_until_it_is_built(tmp_path):
    refused = (
        "workload 'w': runtime.environment 'managed' is not available yet: use 'image' (the image's own Python and "
        "packages), or runtime: {kind: subprocess} for the managed venv."
    )
    with pytest.raises(UnsupportedError, match=re.escape(refused)):
        _plan(_request(tmp_path, {"environment": "managed"}))


def test_the_interpreter_variable_with_a_docker_runtime_is_a_plan_time_error(tmp_path, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", sys.executable)
    refused = (
        f"QUARK_EVAL_ECHO_PYTHON is set, but workload 'w' runs backend 'echo' in a container of {IMAGE}, with the "
        "image's own python: the variable names an interpreter of this machine, which changes nothing there. Unset "
        "it, or use runtime: {kind: subprocess} to run the backend in that interpreter."
    )
    with pytest.raises(ConfigError, match=re.escape(refused)):
        _plan(_request(tmp_path))


def test_a_backend_that_starts_containers_of_its_own_refuses_to_run_in_one(tmp_path):
    class Harness(EchoBackend):
        name = "harness"
        unsupported_runtimes = {"docker": "it starts its trial containers on the host's docker daemon"}

    registry = BackendRegistry()
    registry._extra["harness"] = Harness
    with pytest.raises(UnsupportedError, match=r"backend 'harness' cannot run in runtime.kind 'docker': it starts"):
        _plan(_request(tmp_path, backend="harness"), registry)
    assert Harness().describe()["unsupported_runtimes"] == {"docker": Harness.unsupported_runtimes["docker"]}


def test_a_daemon_on_another_machine_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "tcp://gpu-box.example:2376")
    with pytest.raises(UnsupportedError, match=r"a daemon on another machine \(tcp://gpu-box.example:2376, from"):
        _plan(_request(tmp_path))


def test_a_docker_context_on_another_machine_is_refused(tmp_path, monkeypatch):
    # A remote context (DOCKER_CONTEXT, docker context use) is a remote daemon too; it is read from the
    # CLI's own files, as it stores them, so planning starts no process.
    import hashlib

    config = tmp_path / "docker-config"
    meta = config / "contexts" / "meta" / hashlib.sha256(b"gpu-box").hexdigest()
    meta.mkdir(parents=True)
    (meta / "meta.json").write_text(json.dumps({"Endpoints": {"docker": {"Host": "ssh://me@gpu-box.example"}}}))
    (config / "config.json").write_text(json.dumps({"currentContext": "gpu-box"}))
    monkeypatch.setenv("DOCKER_CONFIG", str(config))
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    with pytest.raises(UnsupportedError, match=r"a daemon on another machine \(ssh://me@gpu-box.example, from"):
        _plan(_request(tmp_path))
    monkeypatch.setenv("DOCKER_CONTEXT", "default")  # the selected context wins over config.json's
    _plan(_request(tmp_path))


def test_a_host_the_runner_does_not_run_on_is_refused_before_any_work(tmp_path, monkeypatch):
    monkeypatch.setattr(DockerPhaseRunner, "unsupported_hosts", {Host.current().name: "not here, for the test."})
    with pytest.raises(
        UnsupportedError, match=rf"workload 'w': runtime 'docker' does not run on {Host.current().name}: not here"
    ):
        _plan(_request(tmp_path))


def _bundle(tmp_path, kind: str) -> Path:
    root = tmp_path / "ext"
    root.mkdir()
    (root / "manifest.yaml").write_text(
        json.dumps({"extensions": [{"name": "mine", "kind": kind, "backends": ["lm-eval"], "module": "m"}]})
    )
    return root


def _with_bundle(tmp_path, kind: str) -> EvalRequest:
    """An lm-eval workload in the image, with an ``ext`` bundle of one extension of ``kind``."""
    workload = {"id": "w", "backend": "lm-eval", "tasks": ["hellaswag"], "runtime": {"kind": "docker", "image": IMAGE}}
    return EvalRequest.model_validate(
        {"workloads": [workload], "ext": str(_bundle(tmp_path, kind)), "output_dir": str(tmp_path / "out")}
    )


def test_an_extension_found_through_entry_points_cannot_load_in_an_images_packages(tmp_path):
    with pytest.raises(ConfigError, match=r"extensions mine \(model\) register through entry points"):
        _plan(_with_bundle(tmp_path, "model"))


def test_a_server_on_this_machine_is_reached_at_the_name_the_container_gives_it(tmp_path):
    request = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": "http://127.0.0.1:8000/v1", "id": "M"}}},
            "workloads": [
                {
                    "id": "w",
                    "backend": "lm-eval",
                    "service": "m",
                    "tasks": ["hellaswag"],
                    "runtime": {"kind": "docker", "image": IMAGE},
                }
            ],
            "output_dir": str(tmp_path / "out"),
        }
    )
    with pytest.warns(
        Warning, match=r"run in a container \(DockerBridgeNetwork\)"
    ):  # the user's server must listen beyond loopback
        plan = _plan(request)
    argv = " ".join(plan.workloads[0].invocation.phases[0].argv)
    assert f"http://{DockerBridgeNetwork.host_name()}:8000/v1" in argv
    assert "127.0.0.1" not in argv


# ---- the run ---------------------------------------------------------------------------------


def test_a_backend_runs_in_its_image_and_the_result_records_the_image(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("HOST_ONLY", "this machine's own")
    result = _run(_request(tmp_path, runtime={"env": {"HF_TOKEN": "hf_secret", "MODE": "fast"}}))
    [run] = result.runs
    assert run.status == "completed", run.error
    assert [r.task for r in run.results] == ["hellaswag"]

    [call] = _backend_runs(docker)
    # The image the run pulled, by its id: a tag that moves meanwhile does not change what runs.
    assert call[call.index("--entrypoint") + 1 : call.index("--entrypoint") + 4] == [
        "python",
        "sha256:feed",
        "_echo_runner.py",
    ]
    assert (
        "quark-eval.workload=w" in call and "--env-file" in call and call[call.index("--env-file") + 1] == "/dev/stdin"
    )
    workdir = str(Path(run.provenance["phase_logs"]).parent)
    assert call[call.index("--workdir") + 1] == workdir
    out = str((tmp_path / "out").resolve())
    assert f"{out}:{out}:rw" in call  # the output directory, the working directory with it
    assert not any("hf_secret" in arg for arg in call), "a secret on the command line"

    env = docker.container_env()
    assert env["HF_TOKEN"] == "hf_secret" and env["MODE"] == "fast" and env["PYTHONUTF8"] == "1"
    assert "HOST_ONLY" not in env and "PATH" not in env  # the image's own, not this machine's

    environment = run.provenance["environment"]
    assert (environment["image"], environment["image_id"]) == (IMAGE, "sha256:feed")
    assert environment["image_digest"] == "example/engine@sha256:beef"
    assert environment["managed"] is False
    assert Path(environment["installed"]).read_text().strip()  # listed in a throwaway container of the image
    received = Path(environment["environ"]).read_text().splitlines()
    assert (
        f"HF_TOKEN={REDACTED}" in received and "MODE=fast" in received and not any("HOST_ONLY" in r for r in received)
    )
    assert "unmanaged_interpreter" not in run.provenance
    harness = run.provenance["pins"]["harness"]
    assert (harness["kind"], harness["value"]) == ("digest", "example/engine@sha256:beef")


def test_the_runs_container_labels_reach_the_backends_containers_and_the_package_list(tmp_path, docker):
    # #131: every container a run creates carries containers.labels, a backend's container too.
    request = _request(tmp_path).model_dump(mode="json", by_alias=True, exclude_none=True)
    request["containers"] = {"labels": {"spur_job_id": "42", "team": "quark"}}
    [run] = _run(EvalRequest.model_validate(request)).runs
    assert run.status == "completed", run.error
    listing = [call for call in docker.calls() if call[0] == "run" and call not in _backend_runs(docker)]
    for call in (*_backend_runs(docker), *listing):
        labels = [call[i + 1] for i, arg in enumerate(call) if arg == "--label"]
        assert {"spur_job_id=42", "team=quark"} <= set(labels), call
        assert any(label.startswith("quark-eval.owner=") for label in labels)
    assert listing, "the package list's container was not started"


def test_a_missing_image_is_pulled_before_the_backend_runs(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_IMAGE_MISSING", "1")
    [run] = _run(_request(tmp_path)).runs
    assert run.status == "completed", run.error
    calls = [call[0] for call in docker.calls()]
    assert calls.index("pull") < calls.index("run")


def test_an_image_that_cannot_be_pulled_fails_its_workload_with_the_reason(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_IMAGE_MISSING", "1")
    monkeypatch.setenv("FAKE_DOCKER_PULL_FAILS", "1")
    [run] = _run(_request(tmp_path)).runs
    assert run.status == "failed"
    assert f"pulling {IMAGE} failed" in run.error and "manifest unknown" in run.error
    assert not _backend_runs(docker)


def test_a_value_with_a_line_break_fails_the_workload_instead_of_reaching_the_container_cut(tmp_path, docker):
    [run] = _run(_request(tmp_path, runtime={"env": {"MOTD": "two\nlines"}})).runs
    assert run.status == "failed" and "MOTD has a line break, which --env-file cannot pass" in run.error


def test_without_the_docker_cli_the_workload_fails_with_how_to_fix_it(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    [run] = _run(_request(tmp_path)).runs
    assert run.status == "failed" and "needs the docker CLI on PATH" in run.error


# ---- the runner ------------------------------------------------------------------------------


def test_cancelling_stops_the_phase_and_removes_its_container(tmp_path, docker):
    runner = DockerPhaseRunner(
        "w", IMAGE, [Mount(str(tmp_path), str(tmp_path), "rw", "test")], term_timeout=5, kill_timeout=5
    )
    from quark_eval.backend import Phase

    phase = Phase(
        argv=[
            "python",
            "-c",
            "import os, pathlib, time; pathlib.Path('pid').write_text(str(os.getpid())); time.sleep(120)",
        ]
    )
    errors: list[BaseException] = []

    def run() -> None:
        try:
            runner.run(phase, cwd=tmp_path, env={}, stdout_log=tmp_path / "out.log", stderr_log=tmp_path / "err.log")
        except BaseException as exc:  # noqa: BLE001 - handed to the test thread
            errors.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not (tmp_path / "pid").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    pid = int((tmp_path / "pid").read_text())
    runner.cancel("the server is gone")
    thread.join(30)
    assert errors and isinstance(errors[0], PhaseCancelled)
    deadline = time.monotonic() + 15
    while Host.current().process_status(pid).name != "GONE" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert Host.current().process_status(pid).name == "GONE", "the phase's process was left running"
    [container] = [call[call.index("--name") + 1] for call in _backend_runs(docker)]
    assert ["rm", "--force", container] in docker.calls()


class _EndedServer:
    """The part of a ``ServerRuntime`` the monitor uses (QUARK-1498): its container ended once the
    workload's phase started (``pid`` was written), and its health path is never asked."""

    name = "m"

    def __init__(self, tmp_path: Path) -> None:
        self.started = tmp_path / "pid"
        self.log_path = tmp_path / "server-m.log"
        self.engine = types.SimpleNamespace(monitor_interval=0.1, monitor_failures=3)

    def exited(self) -> str | None:
        return "its container exited with code 137" if self.started.exists() else None

    def lost(self) -> str | None:
        return None

    def loss(self, why: str) -> str:
        return f"server '{self.name}': {why} (log: {self.log_path})"


def test_a_monitored_workload_in_a_container_is_stopped_and_its_container_removed_when_its_server_is_lost(
    tmp_path, docker
):
    """The monitor cancels the workload's own runner: for a backend in a container, its
    ``DockerPhaseRunner``, from the monitor's thread, which stops the phase and removes the container."""
    from quark_eval.backend import Phase

    workload = Workload.model_validate(
        {"backend": "b", "tasks": ["t"], "id": "w", "runtime": {"kind": "docker", "image": IMAGE}}
    )
    adapter = types.SimpleNamespace(
        parse_output=lambda request, wl, workdir: BackendRun(backend={"name": "b"}, status="completed")
    )
    code = "import os, pathlib, time; pathlib.Path('pid').write_text(str(os.getpid())); time.sleep(120)"
    invocation = Invocation(phases=[Phase(argv=["python", "-c", code])], cwd=tmp_path)
    planned = PlannedWorkload(workload, adapter, invocation, tmp_path, EnvSpec(python=Path("python")))
    runner = DockerPhaseRunner(
        "w", IMAGE, [Mount(str(tmp_path), str(tmp_path), "rw", "test")], term_timeout=5, kill_timeout=5
    )
    server = _EndedServer(tmp_path)
    began = time.monotonic()
    run, outages, gone = RunOrchestrator()._run_watched(None, planned, server, runner)
    assert time.monotonic() - began < 60  # the phase alone lasts two minutes
    assert gone == f"server 'm': its container exited with code 137 (log: {server.log_path})"
    assert run.status == "interrupted" and run.error == f"its server was lost while it ran: {gone}"
    [outage] = outages  # the loss is a one-check outage that is not over
    assert outage["finished"] is None and outage["reason"] == "its container exited with code 137"
    pid = int(server.started.read_text())
    deadline = time.monotonic() + 15
    while Host.current().process_status(pid).name != "GONE" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert Host.current().process_status(pid).name == "GONE", "the phase's process was left running"
    [container] = [call[call.index("--name") + 1] for call in _backend_runs(docker)]
    assert ["rm", "--force", container] in docker.calls()
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("quark-eval-monitor")]


def test_the_command_mounts_each_path_where_it_is_and_runs_the_phases_program(tmp_path):
    from quark_eval.backend import Phase

    out, model = str(tmp_path / "out"), str(tmp_path / "model")
    runner = DockerPhaseRunner("w", IMAGE, [Mount(out, out, "rw", "test"), Mount(model, model, "ro", "test")])
    container = DockerContainer("c1", {"quark-eval.workload": "w"})
    argv = runner.command(Phase(argv=["python", "-m", "lm_eval", "--tasks", "x"]), tmp_path / "out", container)
    assert argv[:4] == ["docker", "run", "--rm", "--name"]
    assert (
        f"{tmp_path / 'out'}:{tmp_path / 'out'}:rw" in argv and f"{tmp_path / 'model'}:{tmp_path / 'model'}:ro" in argv
    )
    assert argv[argv.index("--add-host") + 1] == DockerBridgeNetwork.HOSTS_ENTRY
    assert argv[argv.index("--entrypoint") :] == ["--entrypoint", "python", IMAGE, "-m", "lm_eval", "--tasks", "x"]


def test_the_images_installed_packages_are_read_with_its_own_python(docker):
    image = DockerImage(IMAGE)
    listed = image.installed()
    assert "pytest" in listed.versions()  # the stand-in's python is this one
    [call] = [c for c in docker.calls() if c[0] == "run"]
    assert call[call.index("--entrypoint") + 1 : call.index("--entrypoint") + 3] == ["python", IMAGE]


def test_an_image_with_no_digest_for_its_repository_is_pinned_by_its_id(docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_DIGESTS", "other/engine@sha256:0ther")
    image = DockerImage(IMAGE)
    image.ensure()
    pin = image.pin().record()
    assert pin["kind"] == "recorded" and pin["detail"]["image_id"] == "sha256:feed"


# ---- what changed in review: orphans, GPUs, Ctrl-C ---------------------------------------------


def _dead_pid() -> int:
    """The pid of a process that has exited (and been reaped)."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_a_container_a_killed_run_left_is_removed_before_the_workloads_prepare(tmp_path, docker, recwarn):
    # A backend's container of a quark-eval killed by SIGKILL: still running, its owner gone.
    leftover = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
    try:
        name = "quark-eval-w-orphan"
        (docker.state / name).write_text(str(leftover.pid))
        owner = ProcessOwner(socket.gethostname(), _dead_pid(), "1")
        (docker.state / f"{name}.labels").write_text(json.dumps({OWNER_LABEL: str(owner)}))
        [run] = _run(_request(tmp_path)).runs
        assert run.status == "completed", run.error
        calls = docker.calls()
        assert calls.index(["rm", "--force", name]) < next(i for i, c in enumerate(calls) if c[0] == "image")
        leftover.wait(timeout=15)  # removed: its process was killed
        [warning] = [w for w in recwarn if issubclass(w.category, ServerWarning)]
        assert f"removed container {name}" in str(warning.message) and "is gone" in str(warning.message)
    finally:
        leftover.kill()


def test_a_backend_that_reaches_a_served_model_runs_in_a_container_on_a_gpu_machine(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    request = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": "http://gpu-box.example:8000/v1", "id": "M"}}},
            "workloads": [
                {
                    "id": "w",
                    "backend": "lm-eval",
                    "service": "m",
                    "tasks": ["hellaswag"],
                    "runtime": {"kind": "docker", "image": IMAGE},
                }
            ],
            "output_dir": str(tmp_path / "out"),
        }
    )
    _plan(request)  # the model is the server's: the backend needs no GPU


def test_ctrl_c_stops_the_phase_and_removes_its_container(tmp_path, docker):
    from quark_eval.backend import Phase

    runner = DockerPhaseRunner(
        "w", IMAGE, [Mount(str(tmp_path), str(tmp_path), "rw", "test")], term_timeout=5, kill_timeout=5
    )
    code = "import os, pathlib, time; pathlib.Path('pid').write_text(str(os.getpid())); time.sleep(120)"

    def interrupt_once_it_runs() -> None:
        deadline = time.monotonic() + 30
        while not (tmp_path / "pid").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=interrupt_once_it_runs, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        runner.run(
            Phase(argv=["python", "-c", code]),
            cwd=tmp_path,
            env={},
            stdout_log=tmp_path / "o",
            stderr_log=tmp_path / "e",
        )
    [container] = [call[call.index("--name") + 1] for call in _backend_runs(docker)]
    assert ["rm", "--force", container] in docker.calls()
    pid = int((tmp_path / "pid").read_text())
    deadline = time.monotonic() + 15
    while Host.current().process_status(pid).name != "GONE" and time.monotonic() < deadline:
        time.sleep(0.05)
    assert Host.current().process_status(pid).name == "GONE", "the phase's process was left running"


def test_a_backends_container_does_not_share_the_hosts_ipc(tmp_path, monkeypatch):
    from quark_eval.backend import Phase

    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    argv = DockerPhaseRunner("w", IMAGE, []).command(
        Phase(argv=["python", "x.py"]), tmp_path, DockerContainer("c1", {})
    )
    assert "--ipc" not in argv  # a server's tensor-parallel workers need it; a backend gets Docker's default


@pytest.fixture
def rocm_gpus(monkeypatch, tmp_path):
    """A ROCm machine with two GPUs in a fake ``/dev`` and no GPU selection of its own."""
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    for key in [k for k in os.environ if k.endswith("_VISIBLE_DEVICES")]:
        monkeypatch.delenv(key)
    dev = tmp_path / "dev"
    (dev / "dri").mkdir(parents=True)
    nodes = [
        dev / "kfd",
        dev / "dri" / "card8",
        dev / "dri" / "card9",
        dev / "dri" / "renderD136",
        dev / "dri" / "renderD137",
    ]
    for node in nodes:
        node.touch()
    monkeypatch.setattr(RocmGpus, "dev", dev)
    return nodes


def test_a_backends_container_gets_its_gpus_as_a_launched_server_does(tmp_path, docker, rocm_gpus):
    [run] = _run(_request(tmp_path, runtime={"gpus": [1]})).runs
    assert run.status == "completed", run.error
    [call] = _backend_runs(docker)
    assert [call[i + 1] for i, arg in enumerate(call) if arg == "--device"] == list(map(str, rocm_gpus))
    assert [call[i + 1] for i, arg in enumerate(call) if arg == "--group-add"] == ["1", "2"]  # as the image sees them
    env = docker.container_env()
    assert env["HIP_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == "1"
    environment = run.provenance["environment"]
    assert environment["gpus"] == [1] and environment["gpu_env"]["HIP_VISIBLE_DEVICES"] == "1"


def test_a_backends_container_gets_every_gpu_the_process_sees_by_default(tmp_path, docker, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cuda")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    [run] = _run(_request(tmp_path)).runs
    assert run.status == "completed", run.error
    [call] = _backend_runs(docker)
    assert call[call.index("--gpus") + 1] == "all"
    assert "gpus" not in run.provenance["environment"]


def test_gpus_on_a_machine_without_one_are_refused_before_any_work(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    with pytest.raises(ConfigError, match=r"workload 'w': runtime.gpus is \[0\], but this machine is detected as cpu"):
        _plan(_request(tmp_path, runtime={"gpus": [0]}))


def test_gpus_selected_twice_are_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cuda")
    with pytest.raises(ConfigError, match=r"its env sets CUDA_VISIBLE_DEVICES while runtime.gpus is set"):
        _plan(_request(tmp_path, runtime={"gpus": [0], "env": {"CUDA_VISIBLE_DEVICES": "0"}}))


def test_a_gpu_past_the_ones_the_process_sees_is_refused_before_any_work(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cuda")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")
    with pytest.raises(ConfigError, match=r"workload 'w': runtime.gpus \[1\] asks for GPU 1"):
        _plan(_request(tmp_path, runtime={"gpus": [1]}))


# ---- review fixes (Copilot on #156) ------------------------------------------------------


def test_a_relative_output_dir_gives_docker_an_absolute_workdir(tmp_path, docker, monkeypatch):
    monkeypatch.chdir(tmp_path)
    request = EvalRequest.model_validate(
        {
            "workloads": [
                {"id": "w", "backend": "echo", "tasks": ["hellaswag"], "runtime": {"kind": "docker", "image": IMAGE}}
            ],
            "output_dir": "out",
        }
    )
    [run] = _run(request).runs
    assert run.status == "completed", run.error
    [call] = _backend_runs(docker)
    workdir = call[call.index("--workdir") + 1]
    assert Path(workdir).is_absolute() and Path(workdir) == (tmp_path / "out" / "workloads" / "w").resolve()


def test_an_interruption_while_the_environment_is_written_stops_the_phase_and_removes_its_container(
    tmp_path, docker, monkeypatch
):
    from quark_eval.backend import Phase

    def interrupted(self, proc):
        raise KeyboardInterrupt

    monkeypatch.setattr(DockerPhaseRunner, "_started", interrupted)
    runner = DockerPhaseRunner(
        "w", IMAGE, [Mount(str(tmp_path), str(tmp_path), "rw", "test")], term_timeout=5, kill_timeout=5
    )
    with pytest.raises(KeyboardInterrupt):
        runner.run(
            Phase(argv=["python", "-c", "import time; time.sleep(60)"]),
            cwd=tmp_path,
            env={"A": "1"},
            stdout_log=tmp_path / "o",
            stderr_log=tmp_path / "e",
        )
    # The CLI was stopped before it read its environment; its container is removed all the same.
    removed = [call[2] for call in docker.calls() if call[:2] == ["rm", "--force"]]
    assert len(removed) == 1 and removed[0].startswith("quark-eval-w-"), docker.calls()


def test_the_environment_is_written_outside_the_runners_lock(tmp_path, docker, monkeypatch):
    from quark_eval.backend import Phase

    held: list[bool] = []
    write = DockerPhaseRunner._started

    def observed(self, proc):
        held.append(self._lock.locked())
        write(self, proc)

    monkeypatch.setattr(DockerPhaseRunner, "_started", observed)
    runner = DockerPhaseRunner("w", IMAGE, [Mount(str(tmp_path), str(tmp_path), "rw", "test")])
    result = runner.run(
        Phase(argv=["python", "-c", "print('ok')"]),
        cwd=tmp_path,
        env={},
        stdout_log=tmp_path / "o",
        stderr_log=tmp_path / "e",
    )
    assert result.returncode == 0 and held == [False]


def test_two_images_of_one_backend_are_each_pulled_and_recorded(tmp_path, docker):
    request = EvalRequest.model_validate(
        {
            "workloads": [
                {
                    "id": f"w{i}",
                    "backend": "echo",
                    "tasks": ["hellaswag"],
                    "runtime": {"kind": "docker", "image": image},
                }
                for i, image in enumerate(("one/image:1", "two/image:2"))
            ],
            "output_dir": str(tmp_path / "out"),
        }
    )
    runs = _run(request).runs
    assert [r.status for r in runs] == ["completed", "completed"], [r.error for r in runs]
    assert [r.provenance["environment"]["image"] for r in runs] == ["one/image:1", "two/image:2"]


def test_the_package_list_container_is_removed_when_listing_is_interrupted(monkeypatch):
    from quark_eval import docker_runtime

    removed: list[str] = []
    monkeypatch.setattr(docker_runtime.DockerCli, "remove", staticmethod(removed.append))

    def interrupted(argv, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(docker_runtime.subprocess, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        DockerImage(IMAGE).installed()
    assert len(removed) == 1 and removed[0].startswith("quark-eval-installed-")


def test_a_backends_pins_are_declared_in_the_images_interpreter(tmp_path, docker):
    from quark_eval.pins import Layer, Pin

    class Pins(EchoBackend):
        name = "pins"
        layers = frozenset({Layer.BENCHMARK})

        def pins(self, request, wl):
            return {Layer.BENCHMARK: Pin.recorded("which python", python=str(self.native_env(wl).python))}

    registry = BackendRegistry()
    registry._extra["pins"] = Pins
    plan = _plan(_request(tmp_path, backend="pins"), registry)
    assert plan.workloads[0].pins[Layer.BENCHMARK].detail["python"] == "python"  # the image's, not a host venv's


# ---- explicit mounts, shm_size and labels (architect's review of 2026-11-23) ---------------------


def test_only_the_output_directory_and_the_package_are_mounted_by_themselves(tmp_path, docker, monkeypatch):
    model = tmp_path / "model"
    model.mkdir()
    monkeypatch.delenv("HF_HOME")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    (tmp_path / "xdg" / "huggingface").mkdir(parents=True)  # a host cache nothing asks for: not mounted
    [run] = _run(_request(tmp_path)).runs
    assert run.status == "completed", run.error
    [call] = _backend_runs(docker)
    volumes = [call[i + 1] for i, arg in enumerate(call) if arg == "--volume"]
    out = str((tmp_path / "out").resolve())
    assert volumes[0] == f"{out}:{out}:rw" and len(volumes) == 2 and volumes[1].endswith(":ro")  # the package
    assert "HF_HOME" not in docker.container_env()  # the image's own cache: none was mounted
    assert [m["source"] for m in run.provenance["environment"]["mounts"]] == [
        "the output directory",
        "quark-eval's package",
    ]


def test_a_volume_is_mounted_where_it_says_and_recorded(tmp_path, docker):
    data = tmp_path / "data"
    data.mkdir()
    [run] = _run(_request(tmp_path, runtime={"volumes": [f"{data}:/data:ro"]})).runs
    assert run.status == "completed", run.error
    [call] = _backend_runs(docker)
    assert f"{data}:/data:ro" in call
    assert {"host": str(data), "container": "/data", "mode": "ro", "source": "runtime.volumes"} in run.provenance[
        "environment"
    ]["mounts"]


def test_a_volume_that_does_not_exist_is_refused_before_any_work(tmp_path):
    with pytest.raises(
        ConfigError, match=r"runtime.volumes mounts /nowhere/data .*which does not exist on this machine"
    ):
        _plan(_request(tmp_path, runtime={"volumes": ["/nowhere/data:/data:ro"]}))


def test_a_volume_at_a_path_quark_eval_mounts_itself_is_refused(tmp_path):
    out = (tmp_path / "out").resolve()
    out.mkdir(parents=True)
    data = tmp_path / "data"
    data.mkdir()
    with pytest.raises(ConfigError, match=r"where quark-eval mounts the output directory itself"):
        _plan(_request(tmp_path, runtime={"volumes": [f"{data}:{out}:ro"]}))


def test_a_hugging_face_cache_runtime_env_names_must_be_mounted_naming_the_volume(tmp_path, monkeypatch):
    cache = tmp_path / "hf"
    cache.mkdir()
    monkeypatch.setenv("HF_HOME", str(cache))
    _plan(_request(tmp_path))  # this machine's cache is not the container's: nothing reaches it
    env = {"HF_HOME": str(cache)}
    with pytest.raises(
        ConfigError,
        match=rf"the Hugging Face cache HF_HOME names, {cache}, is not in the backend's container; "
        rf"add '{cache}:{cache}:rw' to runtime.volumes",
    ):
        _plan(_request(tmp_path, runtime={"env": env}))
    _plan(_request(tmp_path, runtime={"env": env, "volumes": [f"{cache}:{cache}:rw"]}))  # mounted: fine
    with pytest.raises(ConfigError, match=r"add .* to runtime.volumes"):  # read-only does not do for a cache
        _plan(_request(tmp_path, runtime={"env": env, "volumes": [f"{cache}:{cache}:ro"]}))
    with pytest.raises(ConfigError, match=r"the Hugging Face cache HF_HUB_CACHE names"):
        _plan(_request(tmp_path, runtime={"env": {"HF_HUB_CACHE": str(cache)}}))


def test_the_container_gets_nothing_of_the_hosts_environment(tmp_path, monkeypatch, docker):
    monkeypatch.setenv("HF_TOKEN", "hf_host")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("UNRELATED_SETTING", "1")
    [run] = _run(_request(tmp_path, runtime={"env": {"HF_TOKEN": "hf_mine"}})).runs
    assert run.status == "completed", run.error
    env = docker.container_env()
    assert env["HF_TOKEN"] == "hf_mine"  # what runtime.env says, never this machine's
    assert "HF_HUB_OFFLINE" not in env and "UNRELATED_SETTING" not in env and "HF_HOME" not in env


def test_files_only_extensions_need_a_volume_in_an_image(tmp_path):
    request = _with_bundle(tmp_path, "task")
    bundle = (tmp_path / "ext").resolve()
    with pytest.raises(ConfigError, match=rf"the ext bundle, {bundle}, is not in the backend's container; add"):
        _plan(request)
    data = request.model_dump(mode="json", by_alias=True, exclude_none=True)
    data["workloads"][0]["runtime"]["volumes"] = [f"{bundle}:{bundle}:ro"]
    _plan(EvalRequest.model_validate(data))


def test_nemo_refuses_a_sandbox_or_a_config_file_its_container_would_not_see(tmp_path):
    from quark_eval.backends.nemo import NemoBackend
    from quark_eval.config import Workload

    conf = tmp_path / "conf"
    conf.mkdir()
    config = conf / "nemo.yaml"
    config.write_text("sandboxes:\n  box: {type: docker}\n", encoding="utf-8")

    def workload(args, volumes=()):
        runtime = {"kind": "docker", "image": IMAGE, "volumes": list(volumes)}
        return Workload.model_validate(
            {"id": "n", "backend": "nemo", "tasks": ["gsm8k"], "args": args, "runtime": runtime}
        )

    nemo = NemoBackend()
    refused = (
        "nemo: args.sandboxes selects a sandbox, whose containers NeMo starts on the host's Docker daemon, which a "
        "backend's own container does not reach. Use runtime: {kind: subprocess} to run NeMo with its managed venv."
    )
    with pytest.raises(ValueError, match=re.escape(refused)):
        nemo.check(workload({"sandboxes": {"box": {"type": "docker"}}}), None)
    with pytest.raises(
        ValueError, match=rf'args.config_file {config} is not in the backend\'s container .*add "{conf}:{conf}:ro"'
    ):
        nemo.check(workload({"config_file": str(config)}), None)
    with pytest.raises(
        ValueError, match=r"config_file .* selects a sandbox"
    ):  # mounted: now its sandbox is what stops it
        nemo.check(workload({"config_file": str(config)}, [f"{conf}:{conf}:ro"]), None)


def test_evalscope_refuses_a_local_dataset_its_container_would_not_see(tmp_path):
    from quark_eval.backends.evalscope import EvalScopeBackend
    from quark_eval.config import Workload

    data = tmp_path / "data"
    data.mkdir()

    def workload(volumes=()):
        return Workload.model_validate(
            {
                "id": "e",
                "backend": "evalscope",
                "tasks": ["general_qa"],
                "args": {
                    "dataset-args": {"general_qa": {"local_path": str(data)}, "other": {"local_path": "relative"}}
                },
                "runtime": {"kind": "docker", "image": IMAGE, "volumes": list(volumes)},
            }
        )

    with pytest.raises(
        ValueError, match=rf"local_path {data} is not in the backend's container; add '{data}:{data}:ro'"
    ):
        EvalScopeBackend()._check_in_container(workload())
    EvalScopeBackend()._check_in_container(workload([f"{data}:{data}:ro"]))


def test_a_backends_containers_get_their_own_shared_memory(tmp_path, docker):
    [run] = _run(_request(tmp_path, runtime={"shm_size": "8g"})).runs
    assert run.status == "completed", run.error
    [call] = _backend_runs(docker)
    assert call[call.index("--shm-size") + 1] == "8g" and "--ipc" not in call
    assert run.provenance["environment"]["shm_size"] == "8g"


def test_a_workloads_labels_go_on_top_of_the_runs_and_a_replaced_one_is_warned_and_recorded(tmp_path, docker):
    request = _request(tmp_path, runtime={"labels": {"job": "7", "team": "q"}})
    data = request.model_dump(mode="json", by_alias=True, exclude_none=True)
    request = EvalRequest.model_validate({**data, "containers": {"labels": {"job": "42", "site": "x"}}})
    with pytest.warns(OverrideReplacedWarning, match=r"runtime.labels.job='7' replaces containers.labels.job='42'"):
        plan = _plan(request)
    [run] = RunOrchestrator().run(plan).runs
    assert run.status == "completed", run.error
    started = [call for call in docker.calls() if call[0] == "run"]
    assert started and all({"job=7", "site=x", "team=q"} <= set(call) for call in started), (
        started
    )  # the package list's too
    environment = run.provenance["environment"]
    assert environment["labels"] == {"job": "7", "site": "x", "team": "q"}
    assert environment["labels_replaced"] == [{"key": "job", "containers": "42", "runtime": "7"}]


def test_the_dry_run_shows_what_the_backends_containers_get(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    text = _plan(_request(tmp_path, runtime={"volumes": [f"{data}:/data:ro"], "shm_size": "8g"})).commands()
    assert f"container mount /data: from {data}, ro (runtime.volumes)" in text
    assert "container mount " + str((tmp_path / "out").resolve()) in text
    assert "container shm_size: 8g" in text and "container gpus: every GPU this process sees" in text


def test_a_finished_workload_whose_backend_image_tag_moved_stops_the_rerun(tmp_path, docker, monkeypatch):
    # Resume (§6.1, #130) for a backend's image as for a server's: a re-pointed tag is caught where
    # the image is on this machine, compared with the image the finished run recorded; never pulled.
    request = _request(tmp_path)
    [run] = _run(request).runs
    assert run.provenance["environment"]["image_id"] == "sha256:feed"
    assert _plan(request).resume.remaining == []  # the same image: reused
    monkeypatch.setenv("FAKE_DOCKER_IMAGE_ID", "sha256:beef")  # the tag now names another image
    pulls = sum(call[0] == "pull" for call in docker.calls())
    with pytest.raises(
        ConfigError,
        match=r"its backend's image example/engine:1\.0 is sha256:beef on this machine now, not sha256:feed",
    ):
        _plan(request)
    assert sum(call[0] == "pull" for call in docker.calls()) == pulls
