# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``runtime.kind: docker``: the ``docker run`` command, the container's environment, files and
GPUs, and the lifecycle (readiness, teardown, the image digest).

A stand-in docker CLI (``_FAKE_DOCKER``) runs a stdlib HTTP server in place of the container,
so nothing here needs Docker or a GPU; tests/e2e/test_e2e_docker_runtime.py runs the real thing.
"""

from __future__ import annotations

import contextlib
import http.client
import http.server
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from quark_eval import envs
from quark_eval.config import ServiceConfig
from quark_eval.docker_runtime import OWNER_LABEL, DockerRuntime
from quark_eval.endpoint import Endpoint, ServedEndpoint
from quark_eval.engines.vllm import VllmServer
from quark_eval.errors import ServerWarning
from quark_eval.host import Host, HostSupport, ProcessStatus
from quark_eval.process_owner import Process, ProcessOwner
from quark_eval.runtime import ServiceRuntime
from quark_eval.servers import EngineServer, ModelsRejected, ModelsUnavailable, ServerRuntime

# The docker runtime does not run on Windows (it is POSIX-only for now; see its unsupported_hosts): quark-eval
# refuses it there before any work (tests/test_runtime.py checks that on such a host), and the
# stand-in docker CLI these tests use is a POSIX script.
pytestmark = pytest.mark.skipif(
    Host.current().name in DockerRuntime.unsupported_hosts,
    reason=f"the docker runtime does not run on {Host.current().name}",
)


@pytest.fixture(autouse=True)
def _rocm_machine(monkeypatch):
    """A ROCm machine with no Hugging Face settings of its own, whatever runs the tests."""
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    for key in [k for k in os.environ if k.startswith(("HF_", "HUGGING_FACE_"))]:
        monkeypatch.delenv(key)


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


class _FastVllm(VllmServer):
    poll_interval = 0.05


def _docker_cfg(engine=None, **runtime) -> ServiceConfig:
    return ServiceConfig.model_validate(
        {
            "engine": {"type": "vllm", "model": "/m", **(engine or {})},
            "runtime": {"kind": "docker", "image": "example/engine:1.0", **runtime},
        }
    )


def _container(tmp_path, engine=None, **runtime) -> DockerRuntime:
    return DockerRuntime(
        "m",
        _docker_cfg({"startup_timeout": 20, **(engine or {})}, **runtime),
        tmp_path / "logs",
        server=_FastVllm(),
        term_timeout=3,
        kill_timeout=3,
    )


def _option(argv: list[str], flag: str) -> list[str]:
    """Every value ``flag`` takes in ``argv``."""
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == flag]


def test_runtime_kind_docker_runs_on_the_docker_runtime(tmp_path):
    runtime = ServiceRuntime.for_service("m", _docker_cfg(), tmp_path)
    assert type(runtime) is DockerRuntime and isinstance(runtime.server, VllmServer)
    assert runtime.log_path == tmp_path / "server-m.log"


def test_an_engine_with_no_server_adapter_is_refused_before_any_work():
    with pytest.raises(NotImplementedError, match="launching engine.type='nim' is not implemented yet"):
        EngineServer.for_type("nim")


@pytest.mark.parametrize(
    ("args", "field"),
    [
        (["--model", "/other"], "engine.model"),
        (["--served", "x"], "engine.served_model_name"),  # vLLM's parser takes a prefix
        (["--host=0.0.0.0"], "execution.where"),
        (["--po", "9000"], "runtime.port"),
        (["--api_key", "k"], "engine.api_key"),  # and _ for -
    ],
)
def test_engine_args_may_not_set_the_flags_quark_eval_generates(tmp_path, args, field):
    with pytest.raises(ValueError, match=f"set {field} instead"):
        _container(tmp_path, {"args": args})


@pytest.mark.parametrize(
    ("args", "why"),
    [
        (["--uds", "/tmp/vllm.sock"], "vLLM then ignores --host and --port"),
        (["--uds=/x"], "vLLM then ignores --host and --port"),
        (["--ud", "/x"], "vLLM then ignores --host and --port"),  # vLLM takes an unambiguous prefix
        (["--config", "x.yaml"], "its file can set the model"),
        (["--config=x.yaml"], "its file can set the model"),
        (["--conf", "x.yaml"], "its file can set the model"),
    ],
)
def test_engine_args_may_not_set_the_flags_that_take_the_server_out_of_quark_evals_hands(tmp_path, args, why):
    name = args[0].split("=", 1)[0]
    with pytest.raises(ValueError, match=f"engine.args must not set {name}: {why}"):
        _container(tmp_path, {"args": args})


def test_engine_args_keep_a_flag_that_only_starts_with_a_refused_one(tmp_path):
    args = ["--config-format", "hf"]  # vLLM's own flag: the model's config format, not a file of flags
    assert _container(tmp_path, {"args": args}).command(1)[-2:] == args


def test_engine_args_keep_flags_that_only_start_with_a_reserved_name(tmp_path):
    args = ["--model-impl", "transformers", "--tensor-parallel-size", "2"]
    assert _container(tmp_path, {"args": args}).command(1)[-4:] == args


def test_the_endpoint_is_the_served_name_at_the_published_port(tmp_path):
    server = _container(tmp_path, {"served_model_name": "qwen", "source": "local-chat-completions"})
    assert server.endpoint(8123) == ServedEndpoint(
        url="http://127.0.0.1:8123/v1", model="qwen", source="local-chat-completions"
    )
    assert server.placeholder().url == "http://127.0.0.1:<auto>/v1"
    assert _container(tmp_path, port=18300).placeholder().url == "http://127.0.0.1:18300/v1"


def test_an_api_key_reaches_the_server_on_the_clis_stdin_and_the_workloads_in_the_endpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    server = _container(tmp_path, {"api_key": "sk-secret"})
    argv = server.command(1)
    assert _option(argv, "--env-file") == ["/dev/stdin"] and not any("sk-secret" in arg for arg in argv)
    assert b"VLLM_API_KEY=sk-secret\n" in server._stdin() and server.endpoint(1).api_key == "sk-secret"


def test_the_engines_key_may_not_be_set_again_in_runtime_env(tmp_path):
    with pytest.raises(ValueError, match="runtime.env must not set VLLM_API_KEY: .*engine.api_key"):
        _container(tmp_path, {"api_key": "sk-1"}, env={"VLLM_API_KEY": "other"})


def test_runtime_env_may_set_the_key_variable_when_the_engine_sets_no_key(tmp_path):
    assert _container(tmp_path, env={"VLLM_API_KEY": "mine"}).container_env["VLLM_API_KEY"] == "mine"


def test_docker_runs_the_engine_from_the_image_on_a_port_published_on_loopback(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    server = _container(tmp_path, {"args": ["--tensor-parallel-size", "2"]}, args=["--shm-size", "16g"])
    argv = server.command(8123)
    assert argv[:5] == ["docker", "run", "--rm", "--name", server.container]
    assert _option(argv, "--publish") == ["127.0.0.1:8123:8123"]  # reachable from this machine only
    assert _option(argv, "--ipc") == ["host"]
    # The user's docker options, then the image with the engine's command as its entrypoint,
    # listening on every interface of the container.
    assert argv[argv.index("--shm-size") :] == [
        "--shm-size", "16g",
        "--entrypoint", "vllm", "example/engine:1.0",
        "serve", "/m", "--host", "0.0.0.0", "--port", "8123", "--tensor-parallel-size", "2",
    ]  # fmt: skip
    assert server.base(8123) == "http://127.0.0.1:8123"
    assert server.describe() == {
        "image": "example/engine:1.0",
        "container": server.container,
        "container env": "HF_HOME (on the CLI's stdin)",
    }


def test_no_python_venv_is_involved_for_a_container(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")  # a subprocess vLLM would refuse a CPU machine
    server = _container(tmp_path)
    assert not hasattr(server, "python") and not (tmp_path / "cache").exists()


def test_a_container_name_is_unique_and_safe_for_docker(tmp_path):
    a = DockerRuntime("my model/1", _docker_cfg(), tmp_path)
    b = DockerRuntime("my model/1", _docker_cfg(), tmp_path)
    assert a.container.startswith("quark-eval-my-model-1-") and a.container != b.container


def test_the_container_gets_runtime_env_on_the_clis_stdin_never_on_the_command_line(tmp_path, monkeypatch, docker):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    server = _container(tmp_path, env={"HIP_VISIBLE_DEVICES": "1", "API_TOKEN": "s3cret"})
    assert not any("s3cret" in arg for arg in server.command(1))
    assert server.describe()["container env"] == "HF_HOME HIP_VISIBLE_DEVICES API_TOKEN (on the CLI's stdin)"
    with server:
        [run] = docker.runs()
        assert not any("s3cret" in arg for arg in run) and _option(run, "--env-file") == ["/dev/stdin"]
        assert docker.container_env()["API_TOKEN"] == "s3cret"
    assert "API_TOKEN" not in server.env  # the docker CLI's environment does not carry it


def test_runtime_env_does_not_change_the_docker_cli_itself(tmp_path, monkeypatch, docker):
    # PATH and DOCKER_HOST in runtime.env are the container's: the CLI still finds itself and
    # its daemon as on the host, so the probe, inspection and cleanup reach the same daemon.
    monkeypatch.setenv("DOCKER_HOST", "unix:///run/user/1000/docker.sock")
    host_path = os.environ["PATH"]
    server = _container(tmp_path, env={"PATH": "/opt/image/bin", "DOCKER_HOST": "tcp://elsewhere:2375"})
    with server:
        assert docker.cli_env() == {"PATH": host_path, "DOCKER_HOST": "unix:///run/user/1000/docker.sock"}
        assert docker.container_env()["PATH"] == "/opt/image/bin"


def test_a_value_with_a_line_break_cannot_reach_the_container(tmp_path, docker):
    server = _container(tmp_path, env={"PROMPT": "a\nb"})
    with pytest.raises(RuntimeError, match="PROMPT has a line break, which --env-file cannot pass"):
        server.start()
    assert not docker.runs()


def test_the_container_shares_the_hosts_hugging_face_cache_and_settings(tmp_path, monkeypatch):
    hf = tmp_path / "hf"
    hf.mkdir()
    monkeypatch.setenv("HF_HOME", str(hf))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    monkeypatch.setenv("UNRELATED_SETTING", "1")
    server = _container(tmp_path, env={"HF_HUB_OFFLINE": "0"})
    argv = server.command(1)
    assert f"{hf}:{hf}:rw" in _option(argv, "--volume")  # at the same path, so paths hold inside
    assert server.container_env == {"HF_HOME": str(hf), "HF_HUB_OFFLINE": "0", "HF_TOKEN": "hf_x"}  # runtime.env wins
    assert "UNRELATED_SETTING" not in _option(argv, "--env")


def test_the_default_hugging_face_home_is_shared_when_it_exists(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert DockerRuntime.hf_home() == tmp_path / "xdg" / "huggingface"
    assert _container(tmp_path).volumes() == []  # not created behind the user's back
    (tmp_path / "xdg" / "huggingface").mkdir(parents=True)
    hf = tmp_path / "xdg" / "huggingface"
    assert _container(tmp_path).volumes() == [f"{hf}:{hf}:rw"]


def test_the_caches_runtime_env_points_the_container_at_are_shared(tmp_path, monkeypatch):
    for name in ("host-hf", "shared-hf", "shared-hub"):
        (tmp_path / name).mkdir()
    monkeypatch.setenv("HF_HOME", str(tmp_path / "host-hf"))
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    env = {"HF_HOME": str(tmp_path / "shared-hf"), "HF_HUB_CACHE": str(tmp_path / "shared-hub")}
    assert _container(tmp_path, env=env).volumes() == [
        f"{tmp_path / 'shared-hf'}:{tmp_path / 'shared-hf'}:rw",
        f"{tmp_path / 'shared-hub'}:{tmp_path / 'shared-hub'}:rw",
    ]
    # A path only the image has, one this user cannot read, or a relative one, is not the host's
    # to mount; and asking must not fail (pathlib raises on EACCES before Python 3.14).
    assert _container(tmp_path, env={"HF_HOME": "/root/.cache/hf-in-image"}).volumes() == []
    assert _container(tmp_path, env={"HF_HOME": "relative/hf"}).volumes() == []
    if os.geteuid() != 0:  # root reads it anyway
        locked = tmp_path / "locked"
        (locked / "hf").mkdir(parents=True)
        locked.chmod(0)
        try:
            assert _container(tmp_path, env={"HF_HOME": str(locked / "hf")}).volumes() == []
        finally:
            locked.chmod(0o755)


def test_a_separate_hub_cache_is_shared_too(tmp_path, monkeypatch):
    (tmp_path / "hf").mkdir()
    (tmp_path / "hub").mkdir()
    (tmp_path / "hf" / "hub").mkdir()
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    assert _container(tmp_path).volumes() == [
        f"{tmp_path / 'hf'}:{tmp_path / 'hf'}:rw",
        f"{tmp_path / 'hub'}:{tmp_path / 'hub'}:rw",
    ]
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf" / "hub"))  # inside HF_HOME: mounted already
    assert _container(tmp_path).volumes() == [f"{tmp_path / 'hf'}:{tmp_path / 'hf'}:rw"]


def test_a_local_model_is_mounted_read_only_at_its_path(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    model = tmp_path / "weights"
    model.mkdir()
    argv = _container(tmp_path, {"model": str(model)}).command(1)
    assert _option(argv, "--volume") == [f"{model}:{model}:ro"] and "--workdir" not in argv


def test_a_relative_model_path_resolves_as_on_the_host(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "weights").mkdir()
    argv = _container(tmp_path, {"model": "weights"}).command(1)
    assert _option(argv, "--volume") == [f"{tmp_path / 'weights'}:{tmp_path / 'weights'}:ro"]
    assert _option(argv, "--workdir") == [str(tmp_path)] and "weights" in argv  # served under its name as written


def test_a_hub_model_id_is_not_mounted(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    argv = _container(tmp_path, {"model": "Qwen/Qwen3-8B"}).command(1)
    assert _option(argv, "--volume") == [] and "--workdir" not in argv


def test_rocm_gets_its_device_nodes_and_no_seccomp_profile(tmp_path):
    argv = _container(tmp_path).command(1)
    assert _option(argv, "--device") == ["/dev/kfd", "/dev/dri"]
    assert _option(argv, "--security-opt") == ["seccomp=unconfined"] and "--gpus" not in argv


def test_cuda_gets_every_gpu_through_the_nvidia_toolkit(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cuda")
    argv = _container(tmp_path).command(1)
    assert _option(argv, "--gpus") == ["all"] and "--device" not in argv


def test_a_cpu_machine_passes_no_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    argv = _container(tmp_path).command(1)
    assert not {"--gpus", "--device", "--security-opt"} & set(argv)


def test_a_missing_docker_cli_fails_before_anything_is_launched(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    server = _container(tmp_path)
    with pytest.raises(RuntimeError, match="needs the docker CLI on PATH"):
        server.start()
    assert not server.log_path.exists()


def test_start_waits_for_the_container_and_stop_removes_it(tmp_path, docker):
    server = _container(tmp_path, env={"HIP_VISIBLE_DEVICES": "3"})
    endpoint = server.start()
    container_pid = int((docker.state / server.container).read_text())
    try:
        assert endpoint.url.startswith("http://127.0.0.1:") and endpoint.url.endswith("/v1")
        assert docker.container_env()["HIP_VISIBLE_DEVICES"] == "3"
        assert server.image_digest == "example/engine@sha256:beef"  # the image's own repository
        assert _alive(container_pid)
    finally:
        server.stop()
    assert _gone(container_pid)
    assert ["rm", "--force", server.container] in docker.calls()


def test_a_container_left_by_a_killed_docker_cli_is_removed(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_IGNORE_TERM", "1")  # the CLI dies by SIGKILL, the container lives on
    server = _container(tmp_path)
    server.start()
    container_pid = int((docker.state / server.container).read_text())
    child_pid = int((docker.state / "child.pid").read_text())
    server.stop()
    assert _gone(container_pid) and _gone(child_pid)


def test_a_container_that_exits_early_is_reported_and_removed(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_RUN_EXIT", "125")
    server = _container(tmp_path)
    with pytest.raises(RuntimeError, match=f"exited with code 125 before it was ready; see {server.log_path}"):
        server.start()
    assert ["rm", "--force", server.container] in docker.calls()


def test_a_container_that_cannot_be_removed_is_reported(tmp_path, docker, monkeypatch):
    server = _container(tmp_path)
    server.start()
    monkeypatch.setenv("FAKE_DOCKER_RM_FAILS", "1")
    with pytest.warns(ServerWarning, match=f"removing container {server.container} failed.*docker rm -f"):
        server.stop()
    monkeypatch.delenv("FAKE_DOCKER_RM_FAILS")
    server._cleanup()  # the fake container is still up; take it down


def test_a_removal_that_fails_without_a_message_is_reported(tmp_path, docker, monkeypatch):
    # A docker CLI killed by a signal exits nonzero and says nothing: that is not a removal.
    server = _container(tmp_path)
    server.start()
    monkeypatch.setenv("FAKE_DOCKER_RM_FAILS", "silent")
    with pytest.warns(
        ServerWarning, match=f"removing container {server.container} failed: docker rm exited with code 1"
    ):
        assert DockerRuntime._remove(server.container) is False
    monkeypatch.delenv("FAKE_DOCKER_RM_FAILS")
    server.stop()


def test_the_api_key_is_sent_only_once_the_container_runs(tmp_path, docker, monkeypatch):
    # The daemon marks a container running once it has published the port, so until then whatever
    # answers on the port is another process: it must not get the key the probe carries.
    asked = []
    real_serving, real_ready = DockerRuntime._serving, VllmServer.is_ready
    polls = []

    def serving(self):
        polls.append(1)
        return len(polls) > 3 and real_serving(self)

    def ready(self, base, engine, timeout=5.0):
        asked.append(len(polls))
        return real_ready(self, base, engine, timeout)

    monkeypatch.setattr(DockerRuntime, "_serving", serving)
    monkeypatch.setattr(VllmServer, "is_ready", ready)
    server = _container(tmp_path, engine={"api_key": "sk-secret"})
    try:
        server.start()
    finally:
        server.stop()
    assert asked and min(asked) > 3, (
        f"probed after {min(asked, default=None)} ownership check(s), before the container ran"
    )


def test_a_probe_that_finds_the_server_after_the_deadline_is_a_timeout(tmp_path, docker, monkeypatch):
    # With a 1 s budget and a 5 s poll interval, the second probe used to run (and succeed) at 5 s.
    class SlowPoll(VllmServer):
        poll_interval = 5

        def is_ready(self, base, engine, timeout=5.0):
            asked.append(time.monotonic())
            return len(asked) > 1

    asked: list[float] = []
    monkeypatch.setattr(DockerRuntime, "_serving", lambda self: True)  # the probe is what is timed
    server = DockerRuntime(
        "m", _docker_cfg({"startup_timeout": 1}), tmp_path / "logs", server=SlowPoll(), term_timeout=3, kill_timeout=3
    )
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="was not ready 1s after its launch"):
        server.start()
    assert time.monotonic() - started < 4 and len(asked) == 1


@pytest.mark.parametrize("failure", [KeyboardInterrupt(), RuntimeError("inspect failed")])
def test_a_failure_while_reading_the_image_digest_stops_the_server(tmp_path, docker, monkeypatch, failure):
    def interrupted(self):
        raise failure

    monkeypatch.setattr(DockerRuntime, "_resolve_image", interrupted)
    server = _container(tmp_path)
    with pytest.raises(type(failure)):
        server.start()
    assert len(docker.runs()) == 1 and ["rm", "--force", server.container] in docker.calls()
    assert all(_gone(int(f.read_text())) for f in docker.state.glob("quark-eval-*") if not f.name.endswith(".labels"))


class _Healthy(http.server.BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802 (the handler's API)
        self.send_response(200)
        self.end_headers()

    def log_message(self, *args):
        pass


class _Exclusive(http.server.HTTPServer):
    allow_reuse_port = False  # its port is its own, as vLLM's and docker-proxy's are


def test_a_ctrl_c_while_the_launch_writes_the_env_stops_the_server(tmp_path, docker, monkeypatch):
    # Copilot on #73: the launch ran outside start()'s cleanup guard, so a Ctrl-C after the
    # process started (while its stdin is written) left it, and its container, running.
    launched = []
    real_launch = ServerRuntime._launch

    def interrupted(self, port):
        real_launch(self, port)
        launched.append(self._proc.pid)
        raise KeyboardInterrupt

    monkeypatch.setattr(ServerRuntime, "_launch", interrupted)
    server = _container(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        server.start()
    assert launched and _gone(launched[0])
    assert ["rm", "--force", server.container] in docker.calls()


def test_a_ctrl_c_while_stop_waits_still_kills_the_group_and_removes_the_container(tmp_path, docker, monkeypatch):
    # Copilot on #73: an interrupted wait skipped the last SIGKILL to the group, and stop() had
    # already forgotten the process, so nothing could kill a CLI that ignores SIGTERM.
    # With `docker rm` failing too, only that SIGKILL takes the CLI down.
    monkeypatch.setenv("FAKE_DOCKER_IGNORE_TERM", "1")
    server = _container(tmp_path)
    server.start()
    cli = server._proc

    def interrupted(timeout=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "wait", interrupted)
    monkeypatch.setenv("FAKE_DOCKER_RM_FAILS", "1")
    try:
        with pytest.raises(KeyboardInterrupt), pytest.warns(ServerWarning, match="removing container"):
            server.stop()
        assert _gone(cli.pid)
        assert ["rm", "--force", server.container] in docker.calls()
    finally:
        monkeypatch.delenv("FAKE_DOCKER_RM_FAILS")
        server._cleanup()  # the fake container is still up; take it down


class _ClosingFails:
    """A stdin whose close, flushing what was written, finds the reader gone."""

    def write(self, data):
        return len(data)

    def close(self):
        raise BrokenPipeError(32, "Broken pipe")


def test_a_server_that_exits_before_reading_its_env_is_reported_by_its_exit_code(tmp_path, docker, monkeypatch):
    # Copilot on #73: the pipe is buffered, so the close raised the BrokenPipeError the write did
    # not, and it hid the exit code and the log the error names.
    monkeypatch.setenv("FAKE_DOCKER_RUN_EXIT", "125")
    real_popen = subprocess.Popen

    def popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        if proc.stdin is not None:
            proc.stdin.close()
            proc.stdin = _ClosingFails()
        return proc

    monkeypatch.setattr(subprocess, "Popen", popen)
    server = _container(tmp_path)
    with pytest.raises(RuntimeError, match=f"exited with code 125 before it was ready; see {server.log_path}"):
        server.start()


def _held_port():
    """A port another process holds (bound, refusing connections)."""
    held = socket.socket()
    held.bind(("127.0.0.1", 0))
    return held, held.getsockname()[1]


def test_an_auto_port_taken_while_the_server_starts_is_replaced(tmp_path, docker, monkeypatch):
    # Another run on this machine took the free port picked for this server before it bound it:
    # the container cannot publish it and exits, and the server is launched again on another.
    held, port = _held_port()
    picks = iter([port])
    real_port = ServerRuntime._port
    monkeypatch.setattr(ServerRuntime, "_port", lambda self: next(picks, None) or real_port(self))
    server = _container(tmp_path)
    try:
        endpoint = server.start()
        assert f":{port}/" not in endpoint.url
        assert [_option(run, "--publish")[0] for run in docker.runs()][0] == f"127.0.0.1:{port}:{port}"
        assert len(docker.runs()) == 2
    finally:
        server.stop()
        held.close()


def test_another_server_answering_on_the_port_is_not_taken_for_this_one(tmp_path, docker, monkeypatch):
    # Another run's server took the port and answers /health: this run must not evaluate
    # against it, but launch its own on another port.
    other = _Exclusive(("127.0.0.1", 0), _Healthy)
    threading.Thread(target=other.serve_forever, daemon=True).start()
    port = other.server_address[1]
    picks = iter([port])
    real_port = ServerRuntime._port
    monkeypatch.setattr(ServerRuntime, "_port", lambda self: next(picks, None) or real_port(self))
    server = _container(tmp_path)
    try:
        endpoint = server.start()
        assert f":{port}/" not in endpoint.url and len(docker.runs()) == 2
    finally:
        server.stop()
        other.shutdown()
        other.server_close()


def test_a_port_taken_at_every_launch_fails_after_the_last_attempt(tmp_path, docker, monkeypatch):
    held, port = _held_port()
    monkeypatch.setattr(ServerRuntime, "_port", lambda self: port)
    server = _container(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="exited with code 125 before it was ready"):
            server.start()
        assert len(docker.runs()) == ServerRuntime.port_attempts
    finally:
        held.close()


def test_a_server_that_exits_with_its_port_free_is_not_launched_again(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_RUN_EXIT", "125")
    with pytest.raises(RuntimeError, match="exited with code 125"):
        _container(tmp_path).start()
    assert len(docker.runs()) == 1


def test_an_image_without_a_registry_digest_is_recorded_by_its_id_only(tmp_path, docker, monkeypatch):
    # A local build: no registry digest, and its id is not passed off as one.
    monkeypatch.setenv("FAKE_DOCKER_DIGESTS", "")
    server = _container(tmp_path)
    with server:
        assert server.image_id == "sha256:feed" and server.image_digest is None
    assert server.versions() == {"image": "example/engine:1.0", "image_id": "sha256:feed"}


@pytest.mark.parametrize(
    ("image", "digests", "digest"),
    [
        # Docker Hub's names, written with or without the registry and library/, all match.
        ("docker.io/example/engine:1.0", "example/engine@sha256:beef", "example/engine@sha256:beef"),
        ("python:3.12", "python@sha256:abc", "python@sha256:abc"),
        ("docker.io/library/python:3.12", "python@sha256:abc", "python@sha256:abc"),
        ("python:3.12", "docker.io/library/python@sha256:abc", "docker.io/library/python@sha256:abc"),
        # Another repository's digest for the same image (a retag) is not this image's digest.
        ("example/engine:1.0", "zzz/fork@sha256:0ther", None),
        ("example/engine:1.0", "zzz/fork@sha256:0ther example/engine@sha256:beef", "example/engine@sha256:beef"),
        (
            "registry.local:5000/team/engine:1",
            "registry.local:5000/team/engine@sha256:1",
            "registry.local:5000/team/engine@sha256:1",
        ),
    ],
)
def test_the_digest_is_the_one_for_the_repository_the_run_named(tmp_path, docker, monkeypatch, image, digests, digest):
    monkeypatch.setenv("FAKE_DOCKER_DIGESTS", digests)
    server = _container(tmp_path, image=image)
    with server:
        assert server.image_digest == digest and server.image_id == "sha256:feed"


@pytest.mark.parametrize(
    ("image", "repository"),
    [
        ("rocm/vllm:rocm7_vllm_0.10", "rocm/vllm"),
        ("python", "python"),
        ("registry.local:5000/team/vllm:1.0", "registry.local:5000/team/vllm"),
        ("rocm/vllm@sha256:abc", "rocm/vllm"),
    ],
)
def test_the_repository_of_an_image(image, repository):
    assert DockerRuntime._repository(image) == repository


@pytest.fixture
def rocm_nodes(monkeypatch, tmp_path):
    """Two device nodes owned by this user's group, standing in for /dev/kfd and a render node."""
    nodes = [tmp_path / "kfd", tmp_path / "renderD128"]
    for node in nodes:
        node.touch()
    monkeypatch.setattr(DockerRuntime, "rocm_device_nodes", staticmethod(lambda: nodes))
    return nodes


def test_rocm_device_groups_are_the_ones_the_container_sees(tmp_path, docker, rocm_nodes):
    # Rootless Docker maps the host's video/render groups to other ids in its user namespace.
    server = _container(tmp_path)
    host_gid = str(os.getgid())
    assert _option(server.command(1), "--group-add") == [host_gid]  # a dry run shows the host's
    with server:
        assert _option(server.command(1), "--group-add") == ["1", "2"]
    [probe] = [call for call in docker.calls() if "stat" in call]
    assert probe[probe.index("--entrypoint") + 1 :] == ["stat", "example/engine:1.0", "-c", "%g", *map(str, rocm_nodes)]
    run = next(call for call in docker.calls() if call[0] == "run" and "serve" in call)
    assert run[run.index("--group-add") : run.index("--group-add") + 4] == ["--group-add", "1", "--group-add", "2"]


def test_the_host_device_groups_are_used_with_a_warning_when_the_image_cannot_say(
    tmp_path, docker, rocm_nodes, monkeypatch
):
    monkeypatch.setenv("FAKE_DOCKER_STAT_FAILS", "1")
    server = _container(tmp_path)
    with pytest.warns(ServerWarning, match="could not read the GPU device groups in example/engine:1.0.*No such file"):
        server.start()
    try:
        assert _option(server.command(1), "--group-add") == [str(os.getgid())]
    finally:
        server.stop()


def test_no_device_group_probe_off_rocm(tmp_path, docker, rocm_nodes, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    with _container(tmp_path):
        pass
    assert not [call for call in docker.calls() if "stat" in call]


def test_the_docker_runtime_keeps_the_runtime_contract(tmp_path, docker):
    _container(tmp_path).stop()  # before any start
    server = _container(tmp_path)
    assert isinstance(server.start(), Endpoint)
    server.stop()
    server.stop()  # twice
    assert server.versions() == {
        "image": "example/engine:1.0",
        "image_id": "sha256:feed",
        "image_digest": "example/engine@sha256:beef",
    }
    assert server.provenance() == {
        "service": "m",
        "runtime": "docker",
        "image": "example/engine:1.0",
        "image_id": "sha256:feed",
        "image_digest": "example/engine@sha256:beef",
        "log": str(tmp_path / "logs" / "server-m.log"),
        "container": server.container,
    }


def test_before_start_the_versions_name_only_the_image(tmp_path):
    assert _container(tmp_path).versions() == {"image": "example/engine:1.0"}


def test_vllm_is_the_engine_quark_eval_serves():
    assert isinstance(EngineServer.for_type("vllm"), VllmServer)
    engine = _docker_cfg().engine
    assert VllmServer().probe("http://127.0.0.1:1", engine) == "GET http://127.0.0.1:1/health"


# ---- containers a killed quark-eval left ---------------------------------------------------


def _dead_pid() -> int:
    """The pid of a process that has exited (and been reaped)."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    return proc.pid


def test_the_container_records_the_quark_eval_process_that_started_it(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    [owner] = [v for k, v in _labels(_container(tmp_path).command(1)).items() if k == OWNER_LABEL]
    assert ProcessOwner.parse(owner) == ProcessOwner.current()
    assert ProcessOwner.current().host == socket.gethostname() and ProcessOwner.current().pid == os.getpid()
    assert not ProcessOwner.current().gone()


def _labels(argv: list[str]) -> dict[str, str]:
    return dict(value.split("=", 1) for value in _option(argv, "--label"))


def test_an_owner_is_gone_once_its_process_is():
    here = socket.gethostname()
    assert ProcessOwner(here, _dead_pid(), "1").gone()
    started = ProcessOwner.current().started
    assert not ProcessOwner(here, os.getpid(), started).gone()
    if started:  # a later process that got the pid is not the owner
        assert ProcessOwner(here, os.getpid(), str(int(started) - 1)).gone()
    # Another machine's owner (a shared daemon) is never taken for gone from here.
    assert not ProcessOwner("another-host", _dead_pid(), "1").gone()


@pytest.mark.parametrize(
    "label",
    [
        "", "x", "host:pid:1:2", "a:b", "host:12:1",  # the form before the namespace
        "host:1:1:2", "host:0:1:2", "host:-5:1:2", f"host:{2**22}:1:2", f"host:{2**70}:1:2",  # no pid of ours
        "host:\u00b2:1:2", "host:\u0662:1:2",  # digits that are not ASCII
        "host:12:1:ns", "host:12:1:\u00b2",  # a namespace that is no inode
    ],
)  # fmt: skip
def test_a_label_this_version_did_not_write_names_no_owner(label):
    assert ProcessOwner.parse(label) is None


def test_an_owner_in_another_pid_namespace_is_never_gone():
    """Two containers on one node, both with the node's host name, number their processes alone: a
    pid that is not there in this namespace says nothing about the owner."""
    here = socket.gethostname()
    other = Host.current().pid_namespace() + "0"  # never this one's
    assert ProcessOwner(here, _dead_pid(), "1").gone()
    assert not ProcessOwner(here, _dead_pid(), "1", other).gone()
    if Host.current().pid_namespace():  # an owner whose namespace could not be read cannot be placed here either
        assert not ProcessOwner(here, _dead_pid(), "1", "").gone()
    assert ProcessOwner.parse(str(ProcessOwner(here, 4242, "1", other))) == ProcessOwner(here, 4242, "1", other)
    assert ProcessOwner.parse(f"{here}:4242:1:") == ProcessOwner(here, 4242, "1", "")  # the OS had none to say


def _orphan(docker, tmp_path, name: str, owner: ProcessOwner | None = None) -> int:
    """A container of a quark-eval that was killed: started, then its owner label rewritten to a
    process that is gone (or to ``owner``). Returns its server's pid."""
    server = _container(tmp_path)
    server.start()
    server._proc = None  # forget it, as a killed quark-eval would: no teardown runs
    labels = docker.state / f"{server.container}.labels"
    labels.write_text(json.dumps({OWNER_LABEL: str(owner or ProcessOwner(socket.gethostname(), _dead_pid(), "1"))}))
    (docker.state / server.container).rename(docker.state / name)
    labels.rename(docker.state / f"{name}.labels")
    return int((docker.state / name).read_text())


def test_a_container_a_killed_quark_eval_left_is_removed_before_the_next_launch(tmp_path, docker, recwarn):
    orphan_pid = _orphan(docker, tmp_path, "quark-eval-m-orphan")
    server = _container(tmp_path)
    with server:
        assert _gone(orphan_pid)
    assert ["rm", "--force", "quark-eval-m-orphan"] in docker.calls()
    [warning] = [w for w in recwarn if issubclass(w.category, ServerWarning)]
    assert "removed container quark-eval-m-orphan" in str(warning.message) and "is gone" in str(warning.message)


def test_prepare_removes_a_container_a_killed_quark_eval_left_before_it_pulls_the_image(
    tmp_path, docker, monkeypatch, recwarn
):
    # Thiago on #57: the orphan still holds the GPUs, so it goes before the checks, the pull and the
    # device-group probe, not when the server launches.
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    _orphan(docker, tmp_path, "quark-eval-m-orphan")
    monkeypatch.setenv("FAKE_DOCKER_IMAGE_MISSING", "1")
    server = _container(tmp_path)
    server.prepare()
    calls = docker.calls()
    removed = calls.index(["rm", "--force", "quark-eval-m-orphan"])
    pulled = calls.index(["pull", "example/engine:1.0"])
    assert removed < pulled
    assert not [call for call in calls if call[0] == "run" and server.container in call]  # prepare() launched nothing
    [warning] = [w for w in recwarn if issubclass(w.category, ServerWarning)]
    assert "removed container quark-eval-m-orphan" in str(warning.message)


def test_a_container_of_a_quark_eval_in_another_pid_namespace_is_left_alone(tmp_path, docker):
    """A live run in another container on this node, with this node's host name: its pid is not in
    this namespace, which is not to say it is gone."""
    elsewhere = ProcessOwner(socket.gethostname(), _dead_pid(), "1", Host.current().pid_namespace() + "0")
    orphan_pid = _orphan(docker, tmp_path, "quark-eval-m-elsewhere", owner=elsewhere)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ServerWarning)
            with _container(tmp_path):
                pass
        assert ["rm", "--force", "quark-eval-m-elsewhere"] not in docker.calls()
        assert not _gone(orphan_pid, timeout=0.5)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.kill(orphan_pid, signal.SIGKILL)


def test_a_container_of_a_quark_eval_still_running_is_left_alone(tmp_path, docker):
    first = _container(tmp_path)  # this process owns it, and runs
    first.start()
    try:
        first_pid = int((docker.state / first.container).read_text())
        assert not [o for o in _container(tmp_path).orphans() if o.abandoned()]
        second = _container(tmp_path)
        with second:
            assert not _gone(first_pid, timeout=0.5)
        assert ["rm", "--force", first.container] not in docker.calls()
    finally:
        first.stop()


class _Windows:
    """A Windows host, to check against from any machine."""

    name = "Windows"


def test_the_docker_runtime_declares_it_does_not_run_on_windows(tmp_path):
    # Declared by the docker runtime, not by every launched server: the shared teardown goes
    # through Host, which stops a process group on Windows too.
    server = _container(tmp_path)
    assert DockerRuntime.unsupported_hosts.keys() == {"Windows"} and server.host_support_name == "docker"
    assert ServerRuntime.unsupported_hosts == {}
    with pytest.raises(ValueError, match="runtime 'docker' does not run on Windows: the docker runtime is POSIX-only"):
        HostSupport.check_all([server], _Windows())  # type: ignore[arg-type]
    if Host.current().name != "Windows":
        HostSupport.check_all([server])  # this machine: fine


@pytest.mark.parametrize("gpus", [["--gpus", "device=1"], ["--gpus=device=1,2"], ['--gpus="device=0"']])
def test_cuda_pinning_with_gpus_in_runtime_args_replaces_every_gpu(tmp_path, monkeypatch, gpus):
    # The docker CLI adds repeated --gpus up, so "all" next to the user's would expose every GPU.
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cuda")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    argv = _container(tmp_path, args=gpus).command(1)
    assert [arg for arg in argv if arg.startswith("--gpus")] == [gpus[0]] and "all" not in argv


@pytest.mark.parametrize("args", [["--label", "--gpus"], ["-l", "--gpus"], ["--label=a", "--shm-size", "--gpus"]])
def test_a_gpus_that_is_another_options_value_does_not_replace_every_gpu(tmp_path, monkeypatch, args):
    # `--label --gpus` labels the container "--gpus": it pins no device, so quark-eval still gives all.
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cuda")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    assert "all" in _option(_container(tmp_path, args=args).command(1), "--gpus")


def test_the_device_group_probe_is_named_labelled_and_within_the_startup_budget(tmp_path, docker, rocm_nodes):
    server = _container(tmp_path)
    with server:
        pass
    [probe] = [call for call in docker.calls() if "stat" in call]
    assert _option(probe, "--name") == [f"{server.container}-probe"]  # found and removed if left behind
    labels = dict(value.split("=", 1) for value in _option(probe, "--label"))
    assert labels == {"quark-eval.service": "m", OWNER_LABEL: str(ProcessOwner.current())}


def test_preparing_the_launch_does_not_count_against_startup_timeout(tmp_path, docker, monkeypatch):
    # A missing image is pulled first, before the launch: a pull longer than startup_timeout
    # leaves the server all of it to load the model and answer.
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    monkeypatch.setenv("FAKE_DOCKER_IMAGE_MISSING", "1")
    monkeypatch.setenv("FAKE_DOCKER_PULL_SECONDS", "1.5")
    server = _container(tmp_path, {"startup_timeout": 1.0})
    seen = []
    real_prepare = DockerRuntime._prepare

    def prepare(self):
        real_prepare(self)
        seen.append(self.remaining())  # before the launch: all of it

    monkeypatch.setattr(DockerRuntime, "_prepare", prepare)
    with server:
        assert server.remaining() < 1.0  # counting since the launch
    assert seen == [1.0]
    assert ["pull", "example/engine:1.0"] in docker.calls()
    assert server.log_path.read_text().startswith("pulling example/engine:1.0")  # the launch appended


def test_prepare_pulls_a_missing_image_once_and_start_does_not_pull_it_again(tmp_path, docker, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    monkeypatch.setenv("FAKE_DOCKER_IMAGE_MISSING", "1")
    server = _container(tmp_path)
    server.prepare()
    server.prepare()  # idempotent
    assert [call for call in docker.calls() if call[0] == "pull"] == [["pull", "example/engine:1.0"]]
    with server:  # start() after prepare()
        pass
    assert [call for call in docker.calls() if call[0] == "pull"] == [["pull", "example/engine:1.0"]]
    assert server.log_path.read_text().startswith("pulling example/engine:1.0")  # the pull output is still in the log


def test_an_image_the_daemon_has_is_not_pulled(tmp_path, docker):
    with _container(tmp_path):
        pass
    assert not [call for call in docker.calls() if call[0] == "pull"]


def test_a_failed_pull_fails_before_the_launch(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_IMAGE_MISSING", "1")
    monkeypatch.setenv("FAKE_DOCKER_PULL_FAILS", "1")
    server = _container(tmp_path)
    with pytest.raises(RuntimeError, match=f"pulling example/engine:1.0 failed; see {re.escape(str(server.log_path))}"):
        server.start()
    assert "manifest unknown" in server.log_path.read_text()
    assert not [call for call in docker.calls() if call[0] == "run" and "serve" in call]


def test_the_device_group_probe_gets_a_whole_startup_timeout(tmp_path, docker, rocm_nodes, monkeypatch):
    # Bounded, so a hung daemon cannot hang the run; by startup_timeout in full, apart from the
    # launch's, since it is preparation.
    timeouts = []
    real_run = subprocess.run

    def recorded(argv, *args, **kwargs):
        if "stat" in argv:
            timeouts.append(kwargs["timeout"])
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr("quark_eval.docker_runtime.subprocess.run", recorded)
    with _container(tmp_path, {"startup_timeout": 20}):
        pass
    assert timeouts == [20]


class _OnlyOnePath(http.server.BaseHTTPRequestHandler):
    """Answers 200 on /ready/now only: a server whose readiness is not at /health."""

    def do_GET(self):
        self.send_response(200 if self.path == "/ready/now" else 404)
        self.end_headers()

    def log_message(self, *args):
        pass


def test_a_custom_health_path_is_the_one_polled():
    httpd = http.server.HTTPServer(("127.0.0.1", 0), _OnlyOnePath)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        default, custom = _docker_cfg().engine, _docker_cfg({"health_path": "/ready/now"}).engine
        assert not VllmServer().is_ready(base, default)  # /health: 404
        assert VllmServer().is_ready(base, custom)
        assert VllmServer().probe(base, custom) == f"GET {base}/ready/now"
    finally:
        httpd.shutdown()


class _Models(http.server.BaseHTTPRequestHandler):
    """Answers ``GET /v1/models`` as the test says (``status``, ``body``) and keeps the key it got."""

    status = 200
    body = b'{"object": "list", "data": [{"id": "/m"}, {"id": "alias"}]}'
    seen: list[str | None] = []

    def do_GET(self):
        type(self).seen.append(self.headers.get("Authorization"))
        self.send_response(self.status)
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args):
        pass


def _models_server(**attrs):
    handler = type("Handler", (_Models,), {"seen": [], **attrs})
    httpd = http.server.HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, handler, f"http://127.0.0.1:{httpd.server_address[1]}"


def test_the_models_a_server_lists_are_read_with_the_engines_key():
    httpd, handler, base = _models_server()
    try:
        engine = _docker_cfg({"api_key": "sk-1"}).engine
        assert VllmServer().models(base, engine) == ["/m", "alias"]
        assert handler.seen == ["Bearer sk-1"]
    finally:
        httpd.shutdown()


@pytest.mark.parametrize(
    "attrs",
    [
        {"status": 404, "body": b"{}"},  # no such route
        {"status": 503, "body": b"{}"},  # starting, or broken
        {"body": b"not json"},
        {"body": b'{"data": "nope"}'},
        {"body": b'{"data": ""}'},  # not a list, though it iterates as an empty one
        {"body": b'{"data": {}}'},
        {"body": b'{"data": [{"id": 7}]}'},  # an id that is not a name
        {"body": b'{"data": ["/m"]}'},
        {"body": b'{"data": [{"name": "no id"}]}'},
        {"body": b'{"error": "starting"}'},
    ],
)
def test_a_server_that_cannot_say_what_it_serves_is_not_a_list_without_the_name(attrs):
    httpd, _, base = _models_server(**attrs)
    try:
        with pytest.raises(ModelsUnavailable) as excinfo:
            VllmServer().models(base, _docker_cfg().engine)
        assert not isinstance(excinfo.value, ModelsRejected)
        assert str(excinfo.value).startswith("/v1/models ")  # says what went wrong
    finally:
        httpd.shutdown()


def test_a_server_that_does_not_answer_lists_nothing_either():
    with pytest.raises(ModelsUnavailable, match="did not answer"):
        VllmServer().models("http://127.0.0.1:1", _docker_cfg().engine)


@pytest.mark.parametrize("status", [401, 403])
def test_a_server_that_refuses_the_request_is_rejecting_it_not_starting(status):
    httpd, _, base = _models_server(status=status, body=b"{}")
    try:
        with pytest.raises(ModelsRejected, match=f"/v1/models answered HTTP {status}"):
            VllmServer().models(base, _docker_cfg().engine)
    finally:
        httpd.shutdown()


class _Truncated(http.server.BaseHTTPRequestHandler):
    """Promises a body and drops the connection after a few bytes (``IncompleteRead``)."""

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "100")
        self.end_headers()
        self.wfile.write(b'{"data"')

    def log_message(self, *args):
        pass


def test_a_server_that_drops_the_connection_mid_answer_is_retried_not_a_crash():
    httpd = http.server.HTTPServer(("127.0.0.1", 0), _Truncated)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        with pytest.raises(ModelsUnavailable) as excinfo:
            VllmServer().models(f"http://127.0.0.1:{httpd.server_address[1]}", _docker_cfg().engine)
        assert isinstance(excinfo.value.__cause__, http.client.HTTPException)
    finally:
        httpd.shutdown()


def test_the_request_for_the_models_is_bounded_by_the_timeout_it_gets():
    with socket.socket() as silent:  # accepts the connection (the backlog), never answers
        silent.bind(("127.0.0.1", 0))
        silent.listen(1)
        start = time.monotonic()
        with pytest.raises(ModelsUnavailable):
            VllmServer().models(f"http://127.0.0.1:{silent.getsockname()[1]}", _docker_cfg().engine, timeout=0.3)
        assert time.monotonic() - start < 3


def test_the_health_request_is_bounded_by_the_timeout_it_gets():
    with socket.socket() as silent:  # accepts the connection (the backlog), never answers
        silent.bind(("127.0.0.1", 0))
        silent.listen(1)
        start = time.monotonic()
        assert not VllmServer().is_ready(
            f"http://127.0.0.1:{silent.getsockname()[1]}", _docker_cfg().engine, timeout=0.3
        )
        assert time.monotonic() - start < 3


def test_a_port_that_answers_with_something_that_is_not_http_is_not_ready_not_a_crash():
    with socket.socket() as garbage:  # another process on the port: a first line that is no status line
        garbage.bind(("127.0.0.1", 0))
        garbage.listen(1)

        def answer():
            conn, _ = garbage.accept()
            with conn:
                conn.recv(1024)
                conn.sendall(b"not http at all\r\n\r\n")

        threading.Thread(target=answer, daemon=True).start()
        assert not VllmServer().is_ready(f"http://127.0.0.1:{garbage.getsockname()[1]}", _docker_cfg().engine)


def test_the_name_the_workloads_send_is_the_served_name_else_the_model():
    assert VllmServer().served_name(_docker_cfg().engine) == "/m"
    assert VllmServer().served_name(_docker_cfg({"served_model_name": "alias"}).engine) == "alias"


def test_the_wait_goes_on_until_the_server_lists_the_name_and_ends_when_it_lists_others(tmp_path, monkeypatch):
    server = _container(tmp_path)
    answers = iter([ModelsUnavailable("/v1/models answered HTTP 503"), ["other"]])

    def models(base, engine, timeout=5.0):
        answer = next(answers)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(server.server, "models", models)
    far = time.monotonic() + 100
    assert server._lists_its_model("http://x", far) is False  # cannot say yet: wait
    with pytest.raises(
        RuntimeError, match=r"does not serve '/m': its /v1/models lists 'other'; .*engine.served_model_name"
    ):
        server._lists_its_model("http://x", far)
    monkeypatch.setattr(server.server, "models", lambda base, engine, timeout=5.0: ["x", "/m"])
    assert server._lists_its_model("http://x", far) is True
    monkeypatch.setattr(server.server, "models", lambda base, engine, timeout=5.0: [])
    with pytest.raises(RuntimeError, match="lists nothing"):
        server._lists_its_model("http://x", far)


def test_the_request_for_the_models_never_runs_past_the_startup_deadline(tmp_path, monkeypatch):
    server = _container(tmp_path)
    timeouts = []

    def models(base, engine, timeout=5.0):
        timeouts.append(timeout)
        return ["/m"]

    monkeypatch.setattr(server.server, "models", models)
    server._lists_its_model("http://x", time.monotonic() + 100)
    server._lists_its_model("http://x", time.monotonic() + 0.5)
    server._lists_its_model("http://x", time.monotonic() - 1)  # past it: still a positive timeout
    assert timeouts[0] == 5.0 and 0 < timeouts[1] <= 0.5 and 0 < timeouts[2] < 0.1


def test_the_health_request_never_runs_past_the_startup_deadline(tmp_path, monkeypatch):
    timeouts = []

    def ready(self, base, engine, timeout=5.0):
        timeouts.append(timeout)
        return False

    monkeypatch.setattr(DockerRuntime, "_serving", lambda self: True)
    monkeypatch.setattr(VllmServer, "is_ready", ready)
    server = DockerRuntime(
        "m", _docker_cfg({"startup_timeout": 2}), tmp_path / "logs", server=VllmServer(), term_timeout=3, kill_timeout=3
    )
    server._proc = SimpleNamespace(poll=lambda: None)  # type: ignore[assignment]
    with pytest.raises(TimeoutError):
        server._wait_ready("http://x")
    assert timeouts and all(0 < t <= 2 for t in timeouts)


@pytest.mark.parametrize("status", [401, 403])
def test_a_server_that_refuses_the_models_request_fails_the_start_at_once_and_is_stopped(
    tmp_path, docker, monkeypatch, status
):
    server = _container(tmp_path, {"api_key": "wrong"})

    def models(base, engine, timeout=5.0):
        raise ModelsRejected(f"/v1/models answered HTTP {status}")

    monkeypatch.setattr(server.server, "models", models)
    start = time.monotonic()
    with pytest.raises(
        RuntimeError,
        match=rf"refused the request for its models: /v1/models answered HTTP {status}; check engine\.api_key",
    ):
        server.start()
    assert time.monotonic() - start < 10  # not startup_timeout (20 s)
    assert server._proc is None


def test_the_timeout_says_why_the_models_could_not_be_read(tmp_path, docker, monkeypatch):
    server = _container(tmp_path, {"startup_timeout": 1})

    def models(base, engine, timeout=5.0):
        raise ModelsUnavailable("/v1/models answered HTTP 503")

    monkeypatch.setattr(server.server, "models", models)
    with pytest.raises(TimeoutError, match=r"its /v1/models could not be read: /v1/models answered HTTP 503; see "):
        server.start()
    assert server._proc is None


def test_a_server_that_lists_other_models_fails_the_start_and_is_stopped(tmp_path, docker, monkeypatch):
    monkeypatch.setenv("FAKE_SERVER_MODELS", "something-else")
    server = _container(tmp_path, {"served_model_name": "alias"})
    with pytest.raises(RuntimeError, match=r"does not serve 'alias': its /v1/models lists 'something-else'"):
        server.start()
    assert server._proc is None  # the start stopped it: no workload would have reached the wrong model


@pytest.mark.parametrize("path", ["health", "http://x/health", ""])
def test_a_health_path_must_be_a_path(path):
    with pytest.raises(ValueError, match="must be a path on the server"):
        _docker_cfg({"health_path": path})


# ---- review fixes (Copilot on #73) ------------------------------------------------------------


def test_another_users_live_process_is_never_taken_for_gone(monkeypatch):
    # With /proc mounted hidepid, its start time is unreadable: no evidence it is gone.
    monkeypatch.setattr(type(Host.current()), "process_status", lambda self, pid: ProcessStatus.DENIED)
    monkeypatch.setattr(Process, "start_time", lambda self: None)
    assert not ProcessOwner(socket.gethostname(), 4242, "123").gone()


def test_cuda12_gets_the_gpus_too(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cuda12")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    assert _option(_container(tmp_path).command(1), "--gpus") == ["all"]


def test_a_failed_probe_leaves_no_probe_container(tmp_path, docker, rocm_nodes, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_STAT_FAILS", "1")
    server = _container(tmp_path)
    with pytest.warns(ServerWarning, match="could not read the GPU device groups"), server:
        pass
    assert ["rm", "--force", f"{server.container}-probe"] in docker.calls()


def test_an_interrupted_probe_leaves_no_probe_container(tmp_path, docker, rocm_nodes, monkeypatch):
    real_run = subprocess.run

    def interrupted(argv, *args, **kwargs):
        if "stat" in argv:
            raise KeyboardInterrupt
        return real_run(argv, *args, **kwargs)

    monkeypatch.setattr("quark_eval.docker_runtime.subprocess.run", interrupted)
    server = _container(tmp_path)
    with pytest.raises(KeyboardInterrupt):
        server.start()
    assert ["rm", "--force", f"{server.container}-probe"] in docker.calls()


def test_an_image_the_daemon_cannot_describe_fails_the_start_and_stops_the_server(tmp_path, docker, monkeypatch):
    # The provenance is what the run records: a failed inspection is an error, not "no digest".
    real_resolve = DockerRuntime._resolve_image

    def failing(self):
        monkeypatch.setenv("FAKE_DOCKER_INSPECT_FAILS", "1")
        return real_resolve(self)

    monkeypatch.setattr(DockerRuntime, "_resolve_image", failing)
    server = _container(tmp_path)
    with pytest.raises(RuntimeError, match="docker container inspect .* failed: Error response from daemon"):
        server.start()
    assert ["rm", "--force", server.container] in docker.calls()


def test_an_inspection_during_a_start_gets_what_is_left_of_its_budget(tmp_path):
    server = _container(tmp_path, {"startup_timeout": 1000})
    assert server._inspect_timeout() == 60.0  # outside a start: at most a minute
    server._deadline = time.monotonic() + 20
    assert 15 < server._inspect_timeout() <= 20
    server._deadline = time.monotonic() + 1
    assert server._inspect_timeout() == 5.0  # at the end: still a few seconds


class _KeyedHealth(http.server.BaseHTTPRequestHandler):
    """Answers /v1/models only with the right bearer token, as vLLM does with --api-key."""

    def do_GET(self):
        ok = self.path == "/v1/models" and self.headers.get("Authorization") == "Bearer sk-k"
        self.send_response(200 if ok else 401)
        self.end_headers()

    def log_message(self, *args):
        pass


def test_a_health_path_behind_the_key_is_polled_with_it():
    httpd = http.server.HTTPServer(("127.0.0.1", 0), _KeyedHealth)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        keyed = _docker_cfg({"health_path": "/v1/models", "api_key": "sk-k"}).engine
        keyless = _docker_cfg({"health_path": "/v1/models"}).engine
        assert VllmServer().is_ready(base, keyed) and not VllmServer().is_ready(base, keyless)
    finally:
        httpd.shutdown()
