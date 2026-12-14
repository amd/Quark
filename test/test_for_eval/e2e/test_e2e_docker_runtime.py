# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""End to end: ``runtime.kind: docker`` against a real Docker daemon, with a stand-in engine.

The image's ``python3`` serves a stdlib HTTP server where vLLM would listen, so this needs no GPU
and no model: it checks what quark-eval does with Docker itself (the published port, readiness,
a graceful stop forwarded into the container, the container removed, the image digest, a server a
container client needs reached from a second container), and that a run whose server image cannot
be pulled stops before any server starts. The ``lmeval_docker`` case of
test_e2e_backends.py runs a real vLLM image through ``quark-eval run``.

Runs on the Docker host itself, not inside a container. Skipped unless
QUARK_EVAL_E2E_DOCKER_IMAGE names an image with ``python3`` (any vLLM image has it); locally,
``QUARK_EVAL_E2E_DOCKER_IMAGE=python:3.12-alpine pytest tests/e2e/test_e2e_docker_runtime.py``.
QUARK_EVAL_E2E_DOCKER_ARGS (shell words) adds ``docker run`` options, e.g. CI's labels. Server
logs go to QUARK_EVAL_E2E_OUT if set.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from quark_eval.config import ServedEngine, ServiceConfig
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.endpoint import DockerBridgeNetwork
from quark_eval.engines.vllm import VllmServer

LOG = logging.getLogger(__name__)
IMAGE = os.environ.get("QUARK_EVAL_E2E_DOCKER_IMAGE")
MODEL = os.environ.get("QUARK_EVAL_E2E_MODEL")
AMD_GPU = Path("/dev/kfd").exists()
GPU = AMD_GPU or Path("/proc/driver/nvidia/version").exists()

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


def test_the_container_lifecycle_with_a_stand_in_engine(tmp_path: Path) -> None:
    svc = ServiceConfig.model_validate(
        {
            "engine": {"type": "vllm", "model": "stand-in", "startup_timeout": 900},
            "runtime": {
                "kind": "docker",
                "image": IMAGE,
                "args": shlex.split(os.environ.get("QUARK_EVAL_E2E_DOCKER_ARGS", "")),
            },
        }
    )
    out = os.environ.get("QUARK_EVAL_E2E_OUT")
    log_dir = Path(out) / "docker_runtime" if out else tmp_path
    server = DockerRuntime("stand-in", svc, log_dir, server=_StandIn())
    endpoint = server.start()
    try:
        assert endpoint.url.startswith("http://127.0.0.1:") and endpoint.url.endswith("/v1")
        with urllib.request.urlopen(endpoint.url.removesuffix("/v1") + "/health", timeout=10) as resp:
            assert resp.read() == b"ok"
        assert _exists(server.container)
        assert "sha256:" in server.versions()["image_digest"]
    finally:
        server.stop()
    assert not _exists(server.container)
    log = server.log_path.read_text()
    assert "listening on 0.0.0.0" in log and "stopped by SIGTERM" in log  # a graceful stop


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
                "args": shlex.split(os.environ.get("QUARK_EVAL_E2E_DOCKER_ARGS", "")),
            },
        }
    )
    out = os.environ.get("QUARK_EVAL_E2E_OUT")
    log_dir = Path(out) / "docker_runtime_client_network" if out else tmp_path
    network = DockerBridgeNetwork()
    server = DockerRuntime("stand-in", svc, log_dir, server=_StandIn(), client_networks=(network,))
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
    gpus = os.environ.get("QUARK_EVAL_E2E_GPUS") or os.environ.get("HIP_VISIBLE_DEVICES") or "0"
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
                "env": {"HIP_VISIBLE_DEVICES" if AMD_GPU else "CUDA_VISIBLE_DEVICES": gpus},
                "args": shlex.split(os.environ.get("QUARK_EVAL_E2E_DOCKER_ARGS", "")),
            },
        }
    )
    out = os.environ.get("QUARK_EVAL_E2E_OUT")
    server = DockerRuntime("keyed", svc, Path(out) / "docker_runtime" if out else tmp_path)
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
    """Pinning reaches the container: on NVIDIA with ``--gpus device=<id>`` in ``runtime.args``
    (which must replace quark-eval's ``--gpus all``, not add to it), on ROCm with
    ``HIP_VISIBLE_DEVICES`` in ``runtime.env``. Checked by what torch sees inside, not by the
    command line; on a machine with several GPUs, an unpinned container sees more."""
    gpu = (os.environ.get("QUARK_EVAL_E2E_GPUS") or os.environ.get("HIP_VISIBLE_DEVICES") or "0").split(",")[0]
    extra = shlex.split(os.environ.get("QUARK_EVAL_E2E_DOCKER_ARGS", ""))

    def counted(name: str, pinned: bool) -> int:
        runtime: dict[str, object] = {"kind": "docker", "image": IMAGE, "args": list(extra)}
        if pinned and AMD_GPU:
            runtime["env"] = {"HIP_VISIBLE_DEVICES": gpu}
        elif pinned:
            runtime["args"] = [*extra, "--gpus", f"device={gpu}"]
        svc = ServiceConfig.model_validate(
            {"engine": {"type": "vllm", "model": "stand-in", "startup_timeout": 900}, "runtime": runtime}
        )
        out = os.environ.get("QUARK_EVAL_E2E_OUT")
        server = DockerRuntime(name, svc, Path(out) / "docker_runtime" if out else tmp_path, server=_StandIn())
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
def test_a_server_whose_image_cannot_be_pulled_stops_the_run_before_any_server_starts(tmp_path: Path) -> None:
    """The failure path of a run's phases, through ``quark-eval run``: the backend's venv is built,
    then the server is prepared and its image cannot be pulled. The run exits non-zero naming the
    pull and its log, writes no result (the snapshot and the server log stay), starts no server,
    and leaves no container. Needs no GPU: nothing is launched."""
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
                    "args": shlex.split(os.environ.get("QUARK_EVAL_E2E_DOCKER_ARGS", "")),
                },
            }
        },
        "output_dir": str(out),
        "workloads": [{"backend": "lm-eval", "service": name, "tasks": ["gsm8k"], "args": {"limit": 1}}],
    }
    path = tmp_path / "unpullable.yaml"
    path.write_text(json.dumps(config))  # JSON is YAML
    proc = subprocess.run(
        [sys.executable, "-m", "quark_eval.cli", "run", "--config", str(path)], capture_output=True, encoding="utf-8"
    )
    LOG.info("quark-eval run (unpullable image):\n%s", proc.stderr[-3000:])
    log = out / "logs" / f"server-{name}.log"
    assert proc.returncode == 1, proc.stderr[-3000:]  # nothing ran
    assert re.search(
        rf"server '{name}': pulling {re.escape(image)} failed; see .*{re.escape(log.name)}", proc.stderr
    ), proc.stderr[-3000:]
    assert "backend 'lm-eval': environment ready" in proc.stderr  # the backend was prepared first
    assert f"starting server '{name}'" not in proc.stderr  # no server started
    assert log.is_file() and log.read_text().strip(), "the server log holds the daemon's error"
    assert not (out / "quark_eval_result.yaml").exists()  # no workload ran: no result
    assert (out / "_eval_request.snapshot.yaml").is_file()
    left = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"name=^quark-eval-{name}-"], capture_output=True, text=True, check=True
    )
    assert not left.stdout.strip(), f"containers left: {left.stdout}"
