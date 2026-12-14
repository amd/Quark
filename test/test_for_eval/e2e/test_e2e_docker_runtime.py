# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""End to end: ``runtime.kind: docker`` against a real Docker daemon, with a stand-in engine.

The image's ``python3`` serves a stdlib HTTP server where vLLM would listen, so this needs no GPU
and no model: it checks what quark-eval does with Docker itself (the published port, readiness,
a graceful stop forwarded into the container, the container removed, the image digest, a server a
container client needs reached from a second container), that a run whose server image cannot
be pulled stops before any server starts, and that a run whose server's container is killed while
a workload runs marks that workload and the ones waiting for the server ``interrupted`` and exits
4, whether the workload ends by itself or goes on and is stopped by the server's monitor. The
``lmeval_docker`` case of test_e2e_backends.py runs a real vLLM image through ``quark-eval run``.

Runs on the Docker host itself, not inside a container. Skipped unless
QUARK_EVAL_E2E_DOCKER_IMAGE names an image with ``python3`` (any vLLM image has it); locally,
``QUARK_EVAL_E2E_DOCKER_IMAGE=python:3.12-alpine pytest tests/e2e/test_e2e_docker_runtime.py``.
QUARK_EVAL_E2E_DOCKER_ARGS (shell words) adds ``docker run`` options; its ``--label`` options,
e.g. CI's, and QUARK_EVAL_E2E_LABELS (``key=value`` words) label every container through
``containers.labels``, so CI's cleanup finds them. Server logs go to QUARK_EVAL_E2E_OUT if set.
"""

from __future__ import annotations

import http.server
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import pytest
import yaml
from click.testing import CliRunner

from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.cli import ExitCode, cli
from quark_eval.config import ContainersConfig, ServedEngine, ServiceConfig
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.endpoint import DockerBridgeNetwork
from quark_eval.engines.vllm import VllmServer
from quark_eval.result import BackendRun, Metric, TaskResult

LOG = logging.getLogger(__name__)
IMAGE = os.environ.get("QUARK_EVAL_E2E_DOCKER_IMAGE")
MODEL = os.environ.get("QUARK_EVAL_E2E_MODEL")
AMD_GPU = Path("/dev/kfd").exists()
GPU = AMD_GPU or Path("/proc/driver/nvidia/version").exists()


def _docker_options() -> tuple[list[str], dict[str, str]]:
    """QUARK_EVAL_E2E_DOCKER_ARGS as the options for ``runtime.args`` and the labels its
    ``--label`` options set, which go in ``containers.labels`` instead (``runtime.args`` may not
    set ``--label``), with QUARK_EVAL_E2E_LABELS (``key=value`` words) on top."""
    args: list[str] = []
    labels: dict[str, str] = {}
    words = iter(shlex.split(os.environ.get("QUARK_EVAL_E2E_DOCKER_ARGS", "")))
    for word in words:
        if word in ("--label", "-l"):
            word = f"--label={next(words, '')}"
        if word.startswith("--label="):
            key, _, value = word.removeprefix("--label=").partition("=")
            labels[key] = value
        else:
            args.append(word)
    for word in shlex.split(os.environ.get("QUARK_EVAL_E2E_LABELS", "")):
        key, _, value = word.partition("=")
        labels[key] = value
    return args, labels


DOCKER_ARGS, LABELS = _docker_options()
CONTAINERS = ContainersConfig(labels=LABELS)


def _hugging_face() -> dict[str, Any]:
    """What a container of the model's server needs of this runner's Hugging Face setup, which
    quark-eval forwards to no container: ``runtime.env``'s cache and offline mode (no token: the
    model is a local snapshot), and ``runtime.volumes`` mounting the cache, and the model when it
    is outside it, at the same path."""
    env = {name: os.environ[name] for name in ("HF_HOME", "HF_HUB_OFFLINE") if name in os.environ}
    paths = [(Path(env["HF_HOME"]), "rw")] if os.path.isdir(env.get("HF_HOME", "")) else []
    if MODEL and os.path.exists(MODEL) and not any(Path(MODEL).resolve().is_relative_to(p.resolve()) for p, _ in paths):
        paths.append((Path(MODEL).resolve(), "ro"))
    return {"env": env, "volumes": [f"{p.as_posix()}:{p.as_posix()}:{mode}" for p, mode in paths]}


pytestmark = [
    pytest.mark.e2e,
    pytest.mark.skipif(not IMAGE, reason="set QUARK_EVAL_E2E_DOCKER_IMAGE to run the Docker runtime end to end"),
    pytest.mark.skipif(shutil.which("docker") is None, reason="needs the docker CLI"),
]

# Answers every GET (so /health), lists the model "stand-in" on /v1/models, and stops on SIGTERM,
# which only reaches it if the docker CLI forwards it into the container.
_STAND_IN = """
import http.server, json, signal, sys
signal.signal(signal.SIGTERM, lambda *_: (print("stopped by SIGTERM", flush=True), sys.exit(0)))
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"data": [{"id": "stand-in"}]}).encode() if self.path == "/v1/models" else b"ok"
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)
    def log_message(self, *a): pass
print("listening on", sys.argv[1], sys.argv[2], flush=True)
http.server.HTTPServer((sys.argv[1], int(sys.argv[2])), H).serve_forever()
"""


class _StandIn(VllmServer):
    """The image's ``python3`` serving ``_STAND_IN`` where vLLM would listen."""

    command_name = "python3"
    poll_interval = 0.5

    def server_args(self, engine: ServedEngine, host: str, port: int | str) -> list[str]:
        return ["-c", _STAND_IN, host, str(port)]


def _exists(container: str) -> bool:
    # check=True: a failed query has an empty answer too, and would show every container gone.
    out = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name=^{container}$"], capture_output=True, text=True, check=True
    )
    return bool(out.stdout.strip())


def _labels(container: str) -> dict[str, str]:
    out = subprocess.run(
        ["docker", "inspect", "--format", "{{json .Config.Labels}}", container],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout) or {}


def test_the_container_lifecycle_with_a_stand_in_engine(tmp_path: Path) -> None:
    """Also checks the labels: quark-eval's own, ``containers.labels`` and ``runtime.labels`` all
    reach the container, ``runtime.labels`` winning a key both set."""
    svc = ServiceConfig.model_validate(
        {
            "engine": {"type": "vllm", "model": "stand-in", "startup_timeout": 900},
            "runtime": {
                "kind": "docker",
                "image": IMAGE,
                "args": list(DOCKER_ARGS),
                "labels": {"quark-eval-e2e-check": "runtime"},
            },
        }
    )
    out = os.environ.get("QUARK_EVAL_E2E_OUT")
    log_dir = Path(out) / "docker_runtime" if out else tmp_path
    job = os.environ.get("SLURM_JOB_ID") or os.environ.get("GITHUB_RUN_ID") or "local"
    containers = ContainersConfig(labels={**LABELS, "slurm_job_id": job, "quark-eval-e2e-check": "containers"})
    server = DockerRuntime("stand-in", svc, log_dir, server=_StandIn(), containers=containers)
    endpoint = server.start()
    try:
        assert endpoint.url.startswith("http://127.0.0.1:") and endpoint.url.endswith("/v1")
        with urllib.request.urlopen(endpoint.url.removesuffix("/v1") + "/health", timeout=10) as resp:
            assert resp.read() == b"ok"
        assert _exists(server.container)
        labels = _labels(server.container)
        assert labels["slurm_job_id"] == job and labels["quark-eval-e2e-check"] == "runtime", labels
        assert labels["quark-eval.service"] == "stand-in" and "quark-eval.owner" in labels, labels
        assert LABELS.items() <= labels.items(), labels
        assert "sha256:" in server.versions()["image_digest"]
    finally:
        server.stop()
    assert not _exists(server.container)
    log = server.log_path.read_text()
    assert "listening on 0.0.0.0" in log and "stopped by SIGTERM" in log  # a graceful stop


_MOUNTS_PROBE = """
import os, sys
shm = os.statvfs("/dev/shm")
print("shm", shm.f_blocks * shm.f_frsize)
print("data", open(sys.argv[1] + "/hello.txt").read().strip())
try:
    open(sys.argv[1] + "/written.txt", "w").close()
    print("writable yes")
except OSError:
    print("writable no")
"""


def test_the_container_gets_its_volumes_and_shm_size(tmp_path: Path) -> None:
    """``runtime.volumes`` and ``runtime.shm_size`` reach the container, and what it started with
    is recorded: a read-only mount the container reads and cannot write, and a ``/dev/shm`` of
    its own of the size asked (Docker ignores ``--shm-size`` in the host's IPC namespace, so this
    also proves quark-eval dropped ``--ipc host`` for it)."""
    data = tmp_path / "data"
    data.mkdir()
    (data / "hello.txt").write_text("from the host\n")
    inside = "/quark-eval-e2e-data"
    svc = ServiceConfig.model_validate(
        {
            "engine": {"type": "vllm", "model": "stand-in", "startup_timeout": 900},
            "runtime": {
                "kind": "docker",
                "image": IMAGE,
                "args": list(DOCKER_ARGS),
                "volumes": [f"{data}:{inside}:ro"],
                "shm_size": "256m",
            },
        }
    )
    out = os.environ.get("QUARK_EVAL_E2E_OUT")
    log_dir = Path(out) / "docker_runtime_mounts" if out else tmp_path
    server = DockerRuntime("stand-in", svc, log_dir, server=_StandIn(), containers=CONTAINERS)
    server.start()
    try:
        probe = subprocess.run(
            ["docker", "exec", server.container, "python3", "-c", _MOUNTS_PROBE, inside],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert probe.returncode == 0, probe.stderr[-2000:]
        seen = dict(line.split(" ", 1) for line in probe.stdout.splitlines())
        assert int(seen["shm"]) == 256 * 1024 * 1024, probe.stdout
        assert seen["data"] == "from the host" and seen["writable"] == "no", probe.stdout
        recorded = server.provenance()
        assert recorded["shm_size"] == "256m", recorded
        assert any(m.get("container") == inside and m.get("mode") == "ro" for m in recorded["mounts"]), recorded
    finally:
        server.stop()
    assert not _exists(server.container)
    assert not (data / "written.txt").exists()


def _daemon_is_rootless() -> bool:
    """Asked of Docker here, not of ``DockerBridgeNetwork``, so the test checks the detection too."""
    info = subprocess.run(
        ["docker", "info", "--format", "{{json .SecurityOptions}}"], capture_output=True, text=True, check=True
    )
    return "name=rootless" in info.stdout


def test_a_server_a_container_client_needs_is_reached_from_a_container(tmp_path: Path) -> None:
    """A client in a container of its own (an agent a harness starts in a trial container) finds the
    container itself at ``127.0.0.1``. With ``DockerBridgeNetwork`` among the server's client
    networks the port is published on every interface, quark-eval still reaches it on loopback,
    and a second container, told to resolve ``host.docker.internal`` as the network says, reaches
    the server at the URL ``resolve`` gives it: ``host.docker.internal`` on a rootful daemon, this
    machine's own address on a rootless one (the ROCm runners), where ``host-gateway`` is the
    daemon's own bridge and a published port does not answer there."""
    svc = ServiceConfig.model_validate(
        {
            "engine": {"type": "vllm", "model": "stand-in", "startup_timeout": 900},
            "runtime": {
                "kind": "docker",
                "image": IMAGE,
                "args": list(DOCKER_ARGS),
            },
        }
    )
    out = os.environ.get("QUARK_EVAL_E2E_OUT")
    log_dir = Path(out) / "docker_runtime_client_network" if out else tmp_path
    network = DockerBridgeNetwork()
    server = DockerRuntime(
        "stand-in", svc, log_dir, server=_StandIn(), containers=CONTAINERS, client_networks=(network,)
    )
    assert [str(w) for w in server.exposure_warnings()] == [
        "server 'stand-in' listens on all interfaces because a client of it runs in a container, so anyone who can "
        "reach this machine can send it requests, other users of a shared host included. Set "
        "services.stand-in.engine.api_key to require a key."
    ]
    endpoint = server.start()
    try:
        port = urlsplit(endpoint.url).port
        assert endpoint.url == f"http://127.0.0.1:{port}/v1", "quark-eval reaches the server on loopback"
        published = subprocess.run(
            ["docker", "port", server.container], capture_output=True, text=True, check=True
        ).stdout.splitlines()
        assert any(line.endswith(f"-> 0.0.0.0:{port}") for line in published), published
        assert server.provenance()["listens_on"] == "0.0.0.0"
        client_url = network.resolve(endpoint).url
        client_host = urlsplit(client_url).hostname
        if _daemon_is_rootless():
            assert client_host not in {network.HOST_ALIAS, "127.0.0.1", "localhost"}, client_url
        else:
            assert client_host == network.HOST_ALIAS, client_url
        health = client_url.removesuffix("/v1") + "/health"
        assert urlsplit(health).port == port
        probe = "import sys, urllib.request; print(urllib.request.urlopen(sys.argv[1], timeout=20).read().decode())"
        client = subprocess.run(
            [
                *("docker", "run", "--rm", "--add-host", network.HOSTS_ENTRY),
                *shlex.split(os.environ.get("QUARK_EVAL_E2E_DOCKER_ARGS", "")),
                *("--entrypoint", "python3", IMAGE, "-c", probe, health),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert client.returncode == 0, client.stderr[-2000:]
        assert client.stdout.strip() == "ok"
    finally:
        server.stop()
    assert not _exists(server.container)


def _get(url: str, key: str | None = None) -> int:
    """The status ``GET url`` answers, sending ``key`` as a bearer token if given."""
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as resp:
            body = json.load(resp)
            assert MODEL in [m["id"] for m in body["data"]], body
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return exc.code


@pytest.mark.skipif(not (MODEL and GPU), reason="needs a GPU and QUARK_EVAL_E2E_MODEL (a vLLM image)")
def test_a_launched_vllm_requires_the_key_it_was_given(tmp_path: Path) -> None:
    """``engine.api_key`` reaches the image's vLLM (as ``VLLM_API_KEY``, never on its command line),
    which then refuses a request without it: the key is enforced, not just accepted."""
    key = "quark-eval-e2e-enforced-key"
    gpus = os.environ.get("QUARK_EVAL_E2E_GPUS") or "0"  # among the GPUs this process sees
    svc = ServiceConfig.model_validate(
        {
            "engine": {
                "type": "vllm",
                "model": MODEL,
                "api_key": key,
                "startup_timeout": 900,
                "args": ["--max-model-len", "8192", "--gpu-memory-utilization", "0.05", "--enforce-eager"],
            },
            "runtime": {
                "kind": "docker",
                "image": IMAGE,
                "gpus": [int(gpu) for gpu in gpus.split(",")],
                "args": list(DOCKER_ARGS),
                **_hugging_face(),
            },
        }
    )
    out = os.environ.get("QUARK_EVAL_E2E_OUT")
    server = DockerRuntime("keyed", svc, Path(out) / "docker_runtime" if out else tmp_path, containers=CONTAINERS)
    assert not any(key in arg for arg in server.command(1))
    endpoint = server.start()
    try:
        models = f"{endpoint.url}/models"
        assert _get(models) == 401, "the server answered without its key"
        assert _get(models, "a-wrong-key") == 401, "the server answered a wrong key"
        assert _get(models, key) == 200
    finally:
        server.stop()
    assert not _exists(server.container)


def _visible_gpus(server: DockerRuntime) -> int:
    """How many GPUs torch sees inside the running container: what the pinning reached."""
    probe = "import torch; print(torch.cuda.device_count())"
    out = subprocess.run(
        ["docker", "exec", server.container, "python3", "-c", probe], capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return int(out.stdout.split()[-1])


@pytest.mark.skipif(not GPU, reason="needs a GPU and a vLLM image (torch inside)")
def test_the_container_sees_only_the_gpu_it_was_pinned_to(tmp_path: Path) -> None:
    """``runtime.gpus`` reaches the container: as ``--gpus '"device=<id>"'`` on NVIDIA, as
    ``HIP_VISIBLE_DEVICES`` and ``CUDA_VISIBLE_DEVICES`` in the container on ROCm. Checked by what
    torch sees inside, not by the command line; on a machine with several GPUs, a container without
    it sees more."""
    gpu = (os.environ.get("QUARK_EVAL_E2E_GPUS") or "0").split(",")[0]  # among the GPUs this process sees
    extra = list(DOCKER_ARGS)

    def counted(name: str, pinned: bool) -> int:
        runtime: dict[str, object] = {"kind": "docker", "image": IMAGE, "args": list(extra)}
        if pinned:
            runtime["gpus"] = [int(gpu)]
        svc = ServiceConfig.model_validate(
            {"engine": {"type": "vllm", "model": "stand-in", "startup_timeout": 900}, "runtime": runtime}
        )
        out = os.environ.get("QUARK_EVAL_E2E_OUT")
        log_dir = Path(out) / "docker_runtime" if out else tmp_path
        server = DockerRuntime(name, svc, log_dir, server=_StandIn(), containers=CONTAINERS)
        server.start()
        try:
            return _visible_gpus(server)
        finally:
            server.stop()

    pinned, everything = counted("pinned", True), counted("unpinned", False)
    LOG.info("GPUs the container sees: %d pinned to %s, %d unpinned", pinned, gpu, everything)
    assert pinned == 1, f"pinned to GPU {gpu}, the container sees {pinned}"
    assert everything >= pinned
    if everything > 1:  # a multi-GPU runner: the pinning is what kept the others out
        assert pinned < everything


@pytest.mark.skipif(not MODEL, reason="set QUARK_EVAL_E2E_MODEL (the tiny CI model) to run quark-eval on it")
def test_a_server_whose_image_cannot_be_pulled_fails_its_workload_and_starts_no_server(tmp_path: Path) -> None:
    """The failure path of a run's phases, through ``quark-eval run``: the backend's venv is built,
    then the server is prepared and its image cannot be pulled. The server is never started; its
    workload is a failed run naming the pull and the server's log, the result is written and the run
    exits 3 (QUARK-1735), and no container is left. Needs no GPU: nothing is launched."""
    name = f"unpullable-{os.getpid()}"
    image = "quark-eval.invalid/nope/vllm:0"  # .invalid never resolves (RFC 2606)
    out = (
        Path(os.environ["QUARK_EVAL_E2E_OUT"]) / "docker_runtime_unpullable"
        if os.environ.get("QUARK_EVAL_E2E_OUT")
        else tmp_path
    )
    config = {
        "api_version": "quark-eval/v1",
        "services": {
            name: {
                "engine": {"type": "vllm", "model": MODEL},
                "runtime": {
                    "kind": "docker",
                    "image": image,
                    "args": list(DOCKER_ARGS),
                    **_hugging_face(),  # the model must be mounted for the plan to reach the pull
                },
            }
        },
        "containers": {"labels": LABELS},
        "output_dir": str(out),
        "workloads": [
            {
                "runtime": {"kind": "subprocess"},
                "backend": "lm-eval",
                "service": name,
                "tasks": ["gsm8k"],
                "args": {"limit": 1},
            }
        ],
    }
    path = tmp_path / "unpullable.yaml"
    path.write_text(json.dumps(config))  # JSON is YAML
    proc = subprocess.run(
        [sys.executable, "-m", "quark_eval.cli", "run", "--config", str(path), "--accept-backend-install"],
        capture_output=True,
        encoding="utf-8",
        stdin=subprocess.DEVNULL,
    )
    LOG.info("quark-eval run (unpullable image):\n%s", proc.stderr[-3000:])
    log = out / "logs" / f"server-{name}.log"
    assert proc.returncode == 3, proc.stderr[-3000:]  # a result with a failed workload
    assert "backend 'lm-eval': environment ready" in proc.stderr  # the backend was prepared first
    assert f"starting server '{name}'" not in proc.stderr  # no server started
    assert log.is_file() and log.read_text().strip(), "the server log holds the daemon's error"
    assert (out / "_eval_request.snapshot.yaml").is_file()
    [run] = yaml.safe_load((out / "quark_eval_result.yaml").read_text())["runs"]
    assert run["status"] == "failed" and not run.get("results")
    assert re.fullmatch(
        rf"server '{name}' did not start: server '{name}': pulling {re.escape(image)} failed "
        rf"\(log: {re.escape(str(log))}\)",
        run["error"],
    ), run["error"]
    assert run["provenance"]["server"]["start_error"] == f"server '{name}': pulling {image} failed"
    left = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name=^quark-eval-{name}-"], capture_output=True, text=True, check=True
    )
    assert not left.stdout.strip(), f"containers left: {left.stdout}"


# A workload's phase: reach the server, then, for a task ``lose-server…``, kill its container the
# way the kernel's out-of-memory killer does (SIGKILL, outside quark-eval's hands), and exit 0;
# ``lose-server-and-go-on`` first goes on for two minutes, as an evaluator that retries would.
_WORKLOAD = """
import subprocess, sys, urllib.request
url, service, task = sys.argv[1:4]
urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url.removesuffix("/v1") + "/health", timeout=10)
if task.startswith("lose-server"):
    listed = subprocess.run(
        ["docker", "ps", "--filter", f"name=^quark-eval-{service}-", "--format", "{{.Names}}"],
        capture_output=True, text=True, check=True,
    )
    [container] = listed.stdout.split()
    subprocess.run(["docker", "kill", container], check=True)
if task == "lose-server-and-go-on":
    import time
    print("going on without the server", flush=True)
    time.sleep(120)
print("ran", task, flush=True)
"""


class _Served(BackendAdapter):
    """A plugin backend whose one phase runs ``_WORKLOAD`` against its server, and which reports a
    score whatever happened, as an evaluator that scores unanswered requests as wrong does."""

    layers = frozenset()
    name = "served"

    def pins(self, request, wl):  # type: ignore[no-untyped-def]
        return {}

    def native_env(self, wl=None, svc=None):  # type: ignore[no-untyped-def]
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self) -> Capabilities:
        return Capabilities(creates_containers=False, needs_url=True)

    def build_invocation(self, request, wl, workdir):  # type: ignore[no-untyped-def]
        argv = [sys.executable, "-c", _WORKLOAD, request.endpoint_for(wl).url, wl.service, wl.tasks[0]]
        return Invocation(phases=[Phase(argv=argv)], cwd=workdir)

    def parse_output(self, request, wl, run_dir):  # type: ignore[no-untyped-def]
        score = TaskResult(task=wl.tasks[0], metrics=[Metric(name="acc", value=0.5)])
        return BackendRun(backend={"name": self.name}, status="completed", results=[score])


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_server_whose_container_is_killed_interrupts_its_workloads_and_the_run_exits_4(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loss of a launched server, through ``quark-eval run`` and a real daemon: three workloads
    use one server in turn. The first completes, so a healthy container is not taken for lost. The
    second kills the container and still reports a score: it is ``interrupted`` with no score and
    the daemon's reason. The third is never started. The run writes the result, exits 4, names the
    interrupted workloads, and leaves no container. Needs no GPU and no model: the server is the
    stand-in."""
    for name in ("command_name", "poll_interval", "server_args"):  # the vllm engine launches the stand-in
        monkeypatch.setattr(VllmServer, name, getattr(_StandIn, name))
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))
    name = f"lost-{os.getpid()}"
    out = (
        Path(os.environ["QUARK_EVAL_E2E_OUT"]) / "docker_runtime_lost_server"
        if os.environ.get("QUARK_EVAL_E2E_OUT")
        else tmp_path / "out"
    )
    config = {
        "api_version": "quark-eval/v1",
        "services": {
            name: {
                "engine": {"type": "vllm", "model": "stand-in", "startup_timeout": 900},
                "runtime": {
                    "kind": "docker",
                    "image": IMAGE,
                    "args": DOCKER_ARGS,
                },
            }
        },
        "containers": {"labels": LABELS},
        "output_dir": str(out),
        "workloads": [
            {"runtime": {"kind": "subprocess"}, "backend": "served", "service": name, "tasks": [task]}
            for task in ("healthy", "lose-server", "waiting")
        ],
    }
    path = tmp_path / "lost.yaml"
    path.write_text(json.dumps(config))  # JSON is YAML
    plugin = f"{__name__}:{_Served.__name__}"
    outcome = CliRunner().invoke(cli, ["run", "--config", str(path), "--backend-plugin", plugin])
    LOG.info("quark-eval run (its server's container killed):\n%s", outcome.output[-3000:])

    assert outcome.exit_code == ExitCode.INTERRUPTED == 4, outcome.output[-3000:]
    result = out / "quark_eval_result.yaml"
    healthy, lost, waiting = yaml.safe_load(result.read_text())["runs"]
    assert healthy["status"] == "completed" and healthy["results"][0]["metrics"][0]["value"] == 0.5
    log = out / "logs" / f"server-{name}.log"
    assert lost["status"] == "interrupted" and not lost.get("results")  # the score it reported is dropped
    assert re.fullmatch(
        rf"its server was lost while it ran: server '{name}': its container "
        rf"(exited with code \d+|no longer runs) \(log: {re.escape(str(log))}\)",
        lost["error"],
    ), lost["error"]
    assert lost["provenance"]["backend_status"] == "completed"
    assert waiting["status"] == "interrupted" and not waiting.get("results")
    assert waiting["error"].startswith(f"not started: its server was lost: server '{name}': its container ")
    phase_logs = [p.read_text() for p in out.glob("workloads/*/**/*") if p.is_file() and p.suffix in (".log", ".txt")]
    assert any("ran lose-server" in text for text in phase_logs), "the second workload's phase ran"
    assert not any("ran waiting" in text for text in phase_logs), "the third workload was started"
    assert f"2 of 3 workload(s) were interrupted (their server was lost): {lost['id']}, {waiting['id']}; " in (
        outcome.output
    )
    assert log.is_file() and "listening on 0.0.0.0" in log.read_text()
    left = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name=^quark-eval-{name}-"], capture_output=True, text=True, check=True
    )
    assert not left.stdout.strip(), f"containers left: {left.stdout}"


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_workload_that_goes_on_after_its_server_was_killed_is_stopped_by_the_monitor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The server's monitor, through ``quark-eval run`` and a real daemon: the first workload
    kills its server's container and goes on for two minutes. With a check every second, the first
    check that finds the container gone is the loss, whatever ``monitor_failures`` says: the
    workload is ``interrupted`` with why in its error and a one-check outage that is not over in its
    provenance, the workload behind it is never started, the run exits 4 and leaves no container."""
    for name in ("command_name", "poll_interval", "server_args"):  # the vllm engine launches the stand-in
        monkeypatch.setattr(VllmServer, name, getattr(_StandIn, name))
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))
    name = f"watched-{os.getpid()}"
    out = (
        Path(os.environ["QUARK_EVAL_E2E_OUT"]) / "docker_runtime_monitor"
        if os.environ.get("QUARK_EVAL_E2E_OUT")
        else tmp_path / "out"
    )
    config = {
        "api_version": "quark-eval/v1",
        "services": {
            name: {
                "engine": {
                    "type": "vllm",
                    "model": "stand-in",
                    "startup_timeout": 900,
                    "monitor_interval": 1,
                    "monitor_failures": 2,
                },
                "runtime": {
                    "kind": "docker",
                    "image": IMAGE,
                    "args": DOCKER_ARGS,
                },
            }
        },
        "containers": {"labels": LABELS},  # CI's cleanup labels: runtime.args may not set --label (#131)
        "output_dir": str(out),
        "workloads": [
            {"runtime": {"kind": "subprocess"}, "backend": "served", "service": name, "tasks": [task]}
            for task in ("lose-server-and-go-on", "waiting")
        ],
    }
    path = tmp_path / "watched.yaml"
    path.write_text(json.dumps(config))  # JSON is YAML
    plugin = f"{__name__}:{_Served.__name__}"
    began = time.monotonic()
    outcome = CliRunner().invoke(cli, ["run", "--config", str(path), "--backend-plugin", plugin])
    took = time.monotonic() - began
    LOG.info("quark-eval run (its server killed, the workload going on) took %.1fs:\n%s", took, outcome.output[-3000:])

    assert outcome.exit_code == ExitCode.INTERRUPTED == 4, outcome.output[-3000:]
    assert took < 90, f"the workload alone lasts two minutes; the run took {took:.0f}s"
    lost, waiting = yaml.safe_load((out / "quark_eval_result.yaml").read_text())["runs"]
    log = out / "logs" / f"server-{name}.log"
    assert lost["status"] == "interrupted" and not lost.get("results")
    assert re.fullmatch(
        rf"its server was lost while it ran: server '{name}': its container "
        rf"(exited with code \d+|no longer runs) \(log: {re.escape(str(log))}\)",
        lost["error"],
    ), lost["error"]
    [outage] = lost["provenance"]["server"]["outages"]
    assert outage["finished"] is None and outage["reason"].startswith("its container ")
    assert waiting["status"] == "interrupted" and not waiting.get("results")
    assert waiting["error"].startswith(f"not started: its server was lost: server '{name}': its container ")
    assert "outages" not in waiting["provenance"]["server"]
    phase_logs = [p.read_text() for p in out.glob("workloads/*/**/*") if p.is_file() and p.suffix in (".log", ".txt")]
    assert any("going on without the server" in text for text in phase_logs), "the workload's phase ran"
    assert not any("ran " in text for text in phase_logs), "a phase ran to its end"
    assert f"2 of 2 workload(s) were interrupted (their server was lost): {lost['id']}, {waiting['id']}; " in (
        outcome.output
    )


# A workload's phase for the resume case: reach the server, then for the task ``cut-once``, the
# first time only (``marker`` not there yet), send SIGTERM to quark-eval itself, as a job scheduler
# ending the job does, and wait to be stopped with it.
_RESUMABLE = """
import os, pathlib, signal, sys, time, urllib.request
url, task, marker = sys.argv[1:4]
urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url.removesuffix("/v1") + "/health", timeout=10)
if task == "cut-once" and not pathlib.Path(marker).exists():
    pathlib.Path(marker).write_text("cut")
    os.kill(os.getppid(), signal.SIGTERM)
    time.sleep(120)
print("ran", task, flush=True)
"""


class _Resumable(_Served):
    """``_Served`` with ``_RESUMABLE`` as its phase, and the marker of the one cut in its runtime.env."""

    def build_invocation(self, request, wl, workdir):  # type: ignore[no-untyped-def]
        argv = [
            sys.executable,
            "-c",
            _RESUMABLE,
            request.endpoint_for(wl).url,
            wl.tasks[0],
            wl.backend_env["CUT_MARKER"],
        ]
        return Invocation(phases=[Phase(argv=argv)], cwd=workdir)


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
@pytest.mark.filterwarnings("ignore::quark_eval.errors.OutputDirInUseWarning")
def test_a_rerun_resumes_a_cut_run_reuses_what_finished_and_stops_on_a_changed_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume (§6.1) through ``quark-eval run`` and a real daemon, with the stand-in engine:

    1. A SIGTERM while the second of three workloads runs ends the run (exit 143): the first is
       recorded ``completed``, the second still ``running``, the third has no record.
    2. The same command again reuses the first (not run, ``reused_from``), runs the second again as
       ``interrupted`` earlier and the third, and exits 0.
    3. Again: nothing is left to run, and no server is started.
    4. The first workload configured otherwise stops the run before any work (exit 1), naming the
       difference and ``--fresh``.
    5. With ``--fresh healthy`` it runs again (``rerun_of: completed``); the others are reused.
    """
    for name in ("command_name", "poll_interval", "server_args"):  # the vllm engine launches the stand-in
        monkeypatch.setattr(VllmServer, name, getattr(_StandIn, name))
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))
    name = f"resume-{os.getpid()}"
    out = (
        Path(os.environ["QUARK_EVAL_E2E_OUT"]) / "docker_runtime_resume"
        if os.environ.get("QUARK_EVAL_E2E_OUT")
        else tmp_path / "out"
    )
    marker = tmp_path / "cut-once.marker"

    def config(healthy_env: dict[str, str]) -> Path:
        body = {
            "api_version": "quark-eval/v1",
            "services": {
                name: {
                    "engine": {"type": "vllm", "model": "stand-in", "startup_timeout": 900},
                    "runtime": {"kind": "docker", "image": IMAGE, "args": DOCKER_ARGS},
                }
            },
            "containers": {"labels": LABELS},
            "output_dir": str(out),
            "workloads": [
                {
                    "id": task,
                    "backend": "served",
                    "service": name,
                    "tasks": [task],
                    "runtime": {
                        "kind": "subprocess",
                        "env": {"CUT_MARKER": str(marker), **(healthy_env if task == "healthy" else {})},
                    },
                }
                for task in ("healthy", "cut-once", "after")
            ],
        }
        path = tmp_path / "resume.yaml"
        path.write_text(json.dumps(body))  # JSON is YAML
        return path

    def run(path: Path, *flags: str) -> tuple[int, str]:
        plugin = f"{__name__}:{_Resumable.__name__}"
        outcome = CliRunner().invoke(cli, ["run", "--config", str(path), "--backend-plugin", plugin, *flags])
        LOG.info("quark-eval run %s:\n%s", " ".join(flags), outcome.output[-3000:])
        return outcome.exit_code, outcome.output

    def record(id: str) -> dict:
        path = out / "workloads" / id / "quark_eval_workload.yaml"
        return yaml.safe_load(path.read_text()) if path.is_file() else {}

    def phases_ran(id: str) -> int:
        return sum(text.count(f"ran {id}") for text in (p.read_text() for p in (out / "workloads" / id).rglob("*.log")))

    # 1. Cut by a SIGTERM while cut-once runs.
    code, output = run(config({}))
    assert code == 128 + 15, output[-3000:]
    assert (record("healthy")["status"], record("cut-once")["status"], record("after")) == ("completed", "running", {})

    # 2. The same command resumes.
    code, output = run(config({}))
    assert code == ExitCode.OK, output[-3000:]
    assert f"resuming: 1 of 3 workloads finished in {out}, running cut-once, after" in output
    runs = {run["id"]: run for run in yaml.safe_load((out / "quark_eval_result.yaml").read_text())["runs"]}
    assert runs["healthy"]["reused_from"] is not None and runs["cut-once"]["reused_from"] is None
    assert record("cut-once")["rerun_of"] == "interrupted" and record("after")["status"] == "completed"
    assert (out / "workloads" / "cut-once" / "_logs.1").is_dir()  # the cut attempt's logs are kept

    # 3. Nothing left to run: no server is started.
    code, output = run(config({}))
    assert code == ExitCode.OK and "nothing left to run" in output, output[-3000:]
    assert f"starting server '{name}'" not in output

    # 4. A finished workload configured otherwise stops the run before any work.
    code, output = run(config({"EXTRA": "1"}))
    assert code == ExitCode.ERROR, output[-3000:]
    assert "'healthy' finished in" in output and "runtime.env.EXTRA" in output and "add --fresh healthy" in output
    assert f"starting server '{name}'" not in output

    # 5. --fresh runs it again, configured as it is now.
    code, output = run(config({"EXTRA": "1"}), "--fresh", "healthy")
    assert code == ExitCode.OK, output[-3000:]
    rerun = record("healthy")
    assert rerun["rerun_of"] == "completed" and rerun["config"]["workload"]["runtime"]["env"]["EXTRA"] == "1"
    assert record("after")["status"] == "completed" and phases_ran("after") >= 1
    left = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name=^quark-eval-{name}-"], capture_output=True, text=True, check=True
    )
    assert not left.stdout.strip(), f"containers left: {left.stdout}"


def _depending(
    tmp_path: Path, out: Path, services: dict[str, dict[str, Any]], workloads: list[tuple[str, str]]
) -> Path:
    """A config of stand-in servers (each ``services`` value adds to or replaces its service:
    ``depends_on``, an ``image``, or a whole ``api`` service) and ``_Served`` workloads."""
    config_services: dict[str, Any] = {}
    for name, extra in services.items():
        if "engine" in extra:  # a service quark-eval does not launch
            config_services[name] = extra
            continue
        runtime = {"kind": "docker", "image": extra.get("image", IMAGE), "args": DOCKER_ARGS}
        config_services[name] = {
            "engine": {"type": "vllm", "model": "stand-in", "startup_timeout": 900},
            "runtime": runtime,
            "depends_on": extra.get("depends_on", []),
        }
    config = {
        "api_version": "quark-eval/v1",
        "services": config_services,
        "containers": {"labels": LABELS},
        "output_dir": str(out),
        "workloads": [
            {"runtime": {"kind": "subprocess"}, "backend": "served", "service": name, "tasks": [task]}
            for name, task in workloads
        ],
    }
    path = tmp_path / "depending.yaml"
    path.write_text(json.dumps(config))  # JSON is YAML
    return path


def _destroyed(since: str, names: list[str]) -> list[str]:
    """The services among ``names`` whose own container the daemon removed since ``since``, in
    order. Its name is ``quark-eval-<name>-<8 hex>``; the image probe run while preparing
    (``…-probe``) is not counted."""
    events = subprocess.run(
        ["docker", "events", "--since", since, "--until", datetime.now(UTC).isoformat(),
         "--filter", "type=container", "--filter", "event=destroy", "--format", "{{.Actor.Attributes.name}}"],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    return [
        name
        for container in events
        for name in names
        if re.fullmatch(rf"quark-eval-{re.escape(name)}-[0-9a-f]{{8}}", container)
    ]


def _left(name: str) -> str:
    return subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name=^quark-eval-{name}-"], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def _stand_in(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("command_name", "poll_interval", "server_args"):  # the vllm engine launches the stand-in
        monkeypatch.setattr(VllmServer, name, getattr(_StandIn, name))
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))


def _out(tmp_path: Path, case: str) -> Path:
    return Path(os.environ["QUARK_EVAL_E2E_OUT"]) / case if os.environ.get("QUARK_EVAL_E2E_OUT") else tmp_path / "out"


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_servers_start_after_what_they_depend_on_and_stop_in_the_reverse_order(tmp_path: Path, _stand_in: None) -> None:
    """``depends_on`` through ``quark-eval run`` and a real daemon: ``top`` depends on ``base``,
    which no workload uses. ``base`` starts first (marked as a dependency only), ``top`` once
    ``base`` is ready; the workload on ``top`` records ``base`` in ``provenance.depends_on``; the
    containers are removed in the reverse order and none is left. Needs no GPU: stand-ins."""
    base, top = f"base-{os.getpid()}", f"top-{os.getpid()}"
    out = _out(tmp_path, "docker_runtime_depends_on")
    path = _depending(tmp_path, out, {base: {}, top: {"depends_on": [base]}}, [(top, "healthy")])
    since = datetime.now(UTC).isoformat()
    plugin = f"{__name__}:{_Served.__name__}"
    outcome = CliRunner().invoke(cli, ["run", "--config", str(path), "--backend-plugin", plugin])
    LOG.info("quark-eval run (depends_on):\n%s", outcome.output[-3000:])

    assert outcome.exit_code == ExitCode.OK, outcome.output[-3000:]
    assert outcome.output.index(f"starting server '{base}' (dependency only") < outcome.output.index(
        f"starting server '{top}'"
    )
    [run] = yaml.safe_load((out / "quark_eval_result.yaml").read_text())["runs"]
    assert run["status"] == "completed"
    record = run["provenance"]["depends_on"][base]
    assert record["service"] == base and record["image_id"].startswith("sha256:")
    assert _destroyed(since, [base, top]) == [top, base]
    assert not _left(base) and not _left(top)


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_dependency_that_cannot_be_pulled_keeps_its_dependent_off_and_the_run_exits_3(
    tmp_path: Path, _stand_in: None
) -> None:
    """The failure path of ``depends_on``: ``base``'s image cannot be pulled, so ``top``, which
    depends on it, is never started and its workload fails naming ``base``; ``other`` starts and
    its workload runs. The result is written, the summary names the dependency, the run exits 3,
    and no container is left."""
    base, top, other = (f"{n}-{os.getpid()}" for n in ("base", "top", "other"))
    out = _out(tmp_path, "docker_runtime_depends_on_unpullable")
    services = {base: {"image": "quark-eval.invalid/nope/vllm:0"}, top: {"depends_on": [base]}, other: {}}
    path = _depending(tmp_path, out, services, [(top, "a"), (other, "b")])
    plugin = f"{__name__}:{_Served.__name__}"
    outcome = CliRunner().invoke(cli, ["run", "--config", str(path), "--backend-plugin", plugin])
    LOG.info("quark-eval run (unpullable dependency):\n%s", outcome.output[-3000:])

    assert outcome.exit_code == ExitCode.FAILED == 3, outcome.output[-3000:]
    assert f"starting server '{top}'" not in outcome.output and f"starting server '{base}'" not in outcome.output
    failed, ran = yaml.safe_load((out / "quark_eval_result.yaml").read_text())["runs"]
    assert failed["status"] == "failed" and ran["status"] == "completed"
    assert f"its dependency, service '{base}', is not ready: server '{base}': pulling " in failed["error"]
    assert failed["provenance"]["depends_on"][base]["start_error"].startswith(f"server '{base}': pulling ")
    assert f"workload(s) failed: {failed['id']} (its dependency, service '{base}', was not ready)" in " ".join(
        outcome.output.split()
    )
    assert not _left(base) and not _left(top) and not _left(other)


class _Endpoint:
    """An endpoint someone else runs, for an ``api`` service: a stdlib HTTP server on this machine
    whose models route answers 200."""

    def __init__(self) -> None:
        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802 - the stdlib's name
                self.send_response(200 if self.path == "/v1/models" else 404)
                self.end_headers()

            def log_message(self, *args: object) -> None:
                pass

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_server_that_depends_on_an_api_service_starts_only_when_it_answers(tmp_path: Path, _stand_in: None) -> None:
    """A launched server that ``depends_on`` an ``api`` service (an endpoint quark-eval does not
    start): the endpoint's models route is checked once before the server starts. While it answers
    the run completes and records it; once it is gone the server is not started, its workload fails
    naming it, and the run exits 3."""
    top, ext = f"top-{os.getpid()}", "ext"
    endpoint = _Endpoint()
    try:
        api = {"engine": {"type": "api", "url": endpoint.url, "id": "remote"}}
        plugin = f"{__name__}:{_Served.__name__}"
        out = _out(tmp_path, "docker_runtime_depends_on_api")
        path = _depending(tmp_path, out, {ext: api, top: {"depends_on": [ext]}}, [(top, "healthy")])
        outcome = CliRunner().invoke(cli, ["run", "--config", str(path), "--backend-plugin", plugin])
        LOG.info("quark-eval run (api dependency answering):\n%s", outcome.output[-3000:])
        assert outcome.exit_code == ExitCode.OK, outcome.output[-3000:]
        [run] = yaml.safe_load((out / "quark_eval_result.yaml").read_text())["runs"]
        record = run["provenance"]["depends_on"][ext]
        assert record["health"] == f"{endpoint.url}/models" and record["ready_at"]
    finally:
        endpoint.close()

    outcome = CliRunner().invoke(cli, ["run", "--config", str(path), "--backend-plugin", plugin, "--fresh"])
    LOG.info("quark-eval run (api dependency gone):\n%s", outcome.output[-3000:])
    assert outcome.exit_code == ExitCode.FAILED == 3, outcome.output[-3000:]
    assert f"starting server '{top}'" not in outcome.output
    [run] = yaml.safe_load((out / "quark_eval_result.yaml").read_text())["runs"]
    assert run["status"] == "failed"
    assert f"its dependency, service '{ext}', is not ready: GET {endpoint.url}/models did not answer" in run["error"]
    assert not _left(top)
