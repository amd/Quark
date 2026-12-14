#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""DFlash-family runtime tests: Docker guards, vLLM serving contract, setup and phase orchestration.
Run on CPU with in-memory fakes for Docker, KFD sysfs and GPU load.
Real-image tests skip unless ``QSD_TEST_DERIVED_IMAGE`` is set."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import random
import shutil
import socket
import struct
import subprocess
import sys
import threading
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import yaml

from quark.experimental.speculative_decoding.config import DFLASH_EVAL_SUITES, DFLASH_STAGE_NAME
from quark.experimental.speculative_decoding.dflash_family import (
    docker_ops,
    orchestrator,
    pins,
    serving,
    settings,
    setup_env,
)
from quark.experimental.speculative_decoding.dflash_family.docker_ops import CommandResult, RunIdentity
from quark.experimental.speculative_decoding.run import load_config

USER = "tester"
RUN_ID = "dflash2-20261014T120000-ab12"
IDENTITY = RunIdentity(USER, "dflash2", RUN_ID)
OTHER_RUN = RunIdentity(USER, "dflash2", "dflash2-20261014T120000-ffff")
LINEAGE_ID = "dflash2-20261014T120000Z-a1b2c3"


# --------------------------------------------------------------------------- fake docker


class FakeDocker:
    """In-memory Docker CLI: containers with labels, images, ``ps``/``inspect``/``rm``/``run``/``top``/``wait``."""

    def __init__(self) -> None:
        self.containers: dict[str, dict[str, Any]] = {}
        self.images: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, ...]] = []
        self.ps_extra: list[str] = []  # ids a misbehaving `docker ps` also returns
        self.top: dict[str, list[int]] = {}
        self.logs: dict[str, str] = {}
        self.listening = ""
        self.pull_ok = False
        self.on_build: Any = None
        self.rm_failures = 0  # how many `docker rm -f` calls fail first (daemon timeouts)
        self._next = 0

    def add(self, name: str, labels: Mapping[str, str], *, running: bool = True, exit_code: int = 0) -> str:
        self._next += 1
        cid = f"{self._next:064x}"
        self.containers[cid] = {
            "Id": cid,
            "Name": f"/{name}",
            "Config": {"Labels": dict(labels), "Image": "img"},
            "State": {"Running": running, "Status": "running" if running else "exited", "ExitCode": exit_code},
        }
        return cid

    def _find(self, ref: str) -> str | None:
        for cid, item in self.containers.items():
            if ref == cid or item["Name"] == f"/{ref}" or (len(ref) >= 12 and cid.startswith(ref)):
                return cid
        return None

    def __call__(self, argv: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        args = tuple(argv)
        self.calls.append(args)
        ok = CommandResult(args, 0)
        if args[:2] == ("docker", "inspect"):
            cid = self._find(args[-1])
            if cid is None:
                return CommandResult(args, 1, "", f"Error: No such object: {args[-1]}")
            return CommandResult(args, 0, json.dumps([self.containers[cid]]))
        if args[:2] == ("docker", "ps"):
            wanted = dict(a.split("=", 1)[1].split("=", 1) for a in args if a.startswith("label="))
            ids = [
                cid
                for cid, item in self.containers.items()
                if all(item["Config"]["Labels"].get(k) == v for k, v in wanted.items())
            ]
            return CommandResult(args, 0, "\n".join(ids + self.ps_extra) + "\n")
        if args[:3] == ("docker", "rm", "-f"):
            cid = self._find(args[3])
            if cid is None:
                return CommandResult(args, 1, "", "No such container")
            if self.rm_failures > 0:
                self.rm_failures -= 1
                return CommandResult(args, 1, "", "did not receive an exit event")
            del self.containers[cid]
            return ok
        if args[:2] == ("docker", "stop"):
            cid = self._find(args[-1])
            if cid is None:
                return CommandResult(args, 1, "", "No such container")
            self.containers[cid]["State"].update({"Running": False, "Status": "exited"})
            return ok
        if args[:2] == ("docker", "top"):
            cid = self._find(args[2])
            pids = self.top.get(cid or "", [])
            return CommandResult(args, 0, "PID\n" + "".join(f"{p}\n" for p in pids))
        if args[:2] == ("docker", "logs"):
            return CommandResult(args, 0, "", self.logs.get(self._find(args[-1]) or "", ""))
        if args[:2] == ("docker", "run"):
            name = args[args.index("--name") + 1]
            labels = dict(args[i + 1].split("=", 1) for i, a in enumerate(args) if a == "--label")
            cid = self.add(name, labels, running="-d" in args)
            return CommandResult(args, 0, cid + "\n")
        if args[:2] == ("docker", "wait"):
            return CommandResult(args, 0, "0\n")
        if args[:3] == ("docker", "image", "inspect"):
            image = self.images.get(args[-1])
            if image is None:
                return CommandResult(args, 1, "", f"Error: No such image: {args[-1]}")
            return CommandResult(args, 0, json.dumps([image]))
        if args[:2] == ("docker", "pull"):
            return CommandResult(args, 0 if self.pull_ok else 1, "", "" if self.pull_ok else "manifest unknown")
        if args[:2] == ("docker", "build"):
            if self.on_build is not None:
                self.on_build(args)
            return ok
        if args[:2] == ("docker", "version"):
            return CommandResult(args, 0, "24.0.7\n")
        if args[:1] == ("ss",):
            return CommandResult(args, 0, self.listening)
        if args[:1] == ("rocm-smi",):
            return CommandResult(args, 127, "", "not installed")
        return CommandResult(args, 127, "", f"unexpected command {args}")

    def removed(self) -> list[str]:
        return [c[3] for c in self.calls if c[:3] == ("docker", "rm", "-f")]


def _labels(identity: RunIdentity, role: str) -> dict[str, str]:
    return identity.labels(role)


# --------------------------------------------------------------------------- docker_ops: names, labels, argv


def test_run_id_and_container_names_follow_the_label_contract() -> None:
    run_id = docker_ops.new_run_id("dflash2", now=datetime(2026, 10, 14, 13, 5, 1, tzinfo=UTC), suffix="a3f9")
    assert run_id == "dflash2-20261014T130501-a3f9"
    identity = RunIdentity("alice", "dflash2", run_id)
    assert identity.container_name("gen3") == f"qsd-alice-dflash2-gen3-{run_id}"
    assert identity.served_name("spec") == f"qsd-{run_id}-spec"
    assert identity.labels("base") == {
        "qsd.owner": "alice",
        "qsd.run_id": run_id,
        "qsd.method": "dflash2",
        "qsd.role": "base",
    }
    assert identity.owns({"qsd.owner": "alice", "qsd.run_id": run_id})
    assert not identity.owns({"qsd.owner": "alice", "qsd.run_id": "other"})
    assert not identity.owns({"qsd.owner": "bob", "qsd.run_id": run_id})
    assert not identity.owns(None)
    for bad in ("gen", "trainer", "spec_1", "../x"):
        with pytest.raises(ValueError, match="role"):
            identity.container_name(bad)
    assert docker_ops.sanitize_name_part("dom\\user name") == "dom-user-name"
    with pytest.raises(ValueError):
        RunIdentity("alice", "dflash2", "bad/run")


def test_gpu_container_argv_uses_numeric_render_gid_and_cuda_visible_devices_only() -> None:
    argv = docker_ops.docker_run_argv(
        IDENTITY,
        "train",
        "img:tag",
        command=["-m", "torchspec.train_entry"],
        entrypoint="python3",
        gpus=[4, 5],
        render_gid=993,
        mounts=[docker_ops.Mount("/data/run", "/data/run", read_only=False), docker_ops.Mount("/m/Q", "/models/Q")],
        env={"MC_STORE_MEMCPY": "0"},
    )
    assert argv[:3] == ["docker", "run", "-d"]
    assert argv[argv.index("--name") + 1] == IDENTITY.container_name("train")
    joined = " ".join(argv)
    for flag in (
        "--device=/dev/kfd",
        "--device=/dev/dri",
        "--group-add video",
        "--group-add 993",
        "--ipc=host",
        "--network=host",
        "--shm-size 64G",
        "--security-opt seccomp=unconfined",
        "--ulimit core=0",  # a GPU core dump (21.6 GB in bring-up) must never land in the run tree
        "-e CUDA_VISIBLE_DEVICES=4,5",
        "-v /data/run:/data/run",
        "-v /m/Q:/models/Q:ro",
        f"--label qsd.run_id={RUN_ID}",
        "--label qsd.role=train",
    ):
        assert flag in joined, flag
    assert "render" not in argv  # the image has no render group: numeric GID only
    assert "HIP_VISIBLE_DEVICES" not in joined
    assert argv[-3:] == ["img:tag", "-m", "torchspec.train_entry"]
    for forbidden in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        with pytest.raises(ValueError):
            docker_ops.docker_run_argv(IDENTITY, "train", "img", gpus=[0], render_gid=1, env={forbidden: "0"})
    with pytest.raises(ValueError, match="render GID"):
        docker_ops.docker_run_argv(IDENTITY, "train", "img", gpus=[0])

    with pytest.raises(ValueError, match="duplicate container mount points"):
        docker_ops.docker_run_argv(
            IDENTITY,
            "tool",
            "img",
            mounts=[docker_ops.Mount("/a", "/g"), docker_ops.Mount("/b", "/g", read_only=False)],
        )

    cpu = docker_ops.docker_run_argv(IDENTITY, "tool", "img", detach=False, extra_args=["--rm"])
    assert "--network=none" in cpu and not any(a.startswith("--device") for a in cpu)
    assert docker_ops.prepend_pythonpath("/sdk/amd_smi", "/runner/python") == "/runner/python:/sdk/amd_smi"


# --------------------------------------------------------------------------- docker_ops: label-guarded cleanup


def test_cleanup_removes_only_containers_with_matching_owner_and_run_id() -> None:
    docker = FakeDocker()
    ours = [docker.add(IDENTITY.container_name(r), _labels(IDENTITY, r)) for r in ("gen0", "spec")]
    other_run = docker.add(OTHER_RUN.container_name("gen0"), _labels(OTHER_RUN, "gen0"))
    other_user = docker.add("someone-vllm", {"qsd.owner": "bob", "qsd.run_id": RUN_ID})
    unlabelled = docker.add("qwen38-flash-next", {"maintainer": "x"})
    # A misbehaving `docker ps` that also reports foreign containers must not matter.
    docker.ps_extra = [other_user, unlabelled]

    removed = docker_ops.cleanup_run_containers(IDENTITY, runner=docker)

    assert sorted(removed) == sorted(IDENTITY.container_name(r) for r in ("gen0", "spec"))
    assert sorted(docker.removed()) == sorted(ours)
    assert set(docker.containers) == {other_run, other_user, unlabelled}


def test_cleanup_can_be_limited_to_roles() -> None:
    docker = FakeDocker()
    docker.add(IDENTITY.container_name("gen0"), _labels(IDENTITY, "gen0"))
    spec = docker.add(IDENTITY.container_name("spec"), _labels(IDENTITY, "spec"))
    docker_ops.cleanup_run_containers(IDENTITY, runner=docker, roles={"gen0"})
    assert list(docker.containers) == [spec]


def test_run_cleanup_leaves_a_still_running_training_container_for_reattach() -> None:
    """A run that stops mid-training keeps its training container (the next run re-attaches to it)."""
    docker = FakeDocker()
    gen = docker.add(IDENTITY.container_name("gen0"), _labels(IDENTITY, "gen0"))
    train = docker.add(IDENTITY.container_name("train"), _labels(IDENTITY, "train"))
    removed = orchestrator.DockerRuntime(runner=docker, render_gid=993).cleanup(IDENTITY)
    assert removed == [IDENTITY.container_name("gen0")] and docker.removed() == [gen]
    assert list(docker.containers) == [train]

    # A training container that has exited (a finished or crashed attempt) is removed as before.
    docker.containers[train]["State"].update({"Running": False, "Status": "exited"})
    assert orchestrator.DockerRuntime(runner=docker, render_gid=993).cleanup(IDENTITY) == [
        IDENTITY.container_name("train")
    ]
    assert docker.containers == {}


def test_same_named_foreign_container_is_never_removed() -> None:
    docker = FakeDocker()
    name = IDENTITY.container_name("base")
    docker.add(name, {"qsd.owner": "bob", "qsd.run_id": RUN_ID, "qsd.role": "base"})
    with pytest.raises(docker_ops.ForeignContainerError, match="refusing to remove"):
        docker_ops.ensure_name_available(name, IDENTITY, runner=docker)
    assert docker.removed() == []
    assert docker_ops.remove_container("does-not-exist", IDENTITY, runner=docker) is False


def test_stale_container_of_this_run_is_replaced_by_id() -> None:
    docker = FakeDocker()
    name = IDENTITY.container_name("base")
    cid = docker.add(name, _labels(IDENTITY, "base"), running=False)
    docker_ops.ensure_name_available(name, IDENTITY, runner=docker)
    assert docker.removed() == [cid]


# --------------------------------------------------------------------------- docker_ops: ports


SS_OUTPUT = """LISTEN 0      4096       127.0.0.1:18001      0.0.0.0:*
LISTEN 0      4096         0.0.0.0:18003      0.0.0.0:*
LISTEN 0      4096            [::]:18004         [::]:*
LISTEN 0      4096   127.0.0.1%lo:53         0.0.0.0:*
"""

PROC_NET_TCP = """  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:4651 00000000:0000 0A 00000000:00000000 00:00000000 00000000  1000        0 1 1
   1: 0100007F:4652 0100007F:4651 01 00000000:00000000 00:00000000 00000000  1000        0 2 1
"""


def test_listening_port_parsers() -> None:
    assert docker_ops.parse_ss_listening(SS_OUTPUT) == {18001, 18003, 18004, 53}
    header = "State Recv-Q Send-Q Local Address:Port Peer Address:Port\n" + SS_OUTPUT
    assert docker_ops.parse_ss_listening(header) == {18001, 18003, 18004, 53}
    assert docker_ops.parse_proc_net_tcp(PROC_NET_TCP) == {0x4651}


def test_allocate_ports_skips_listening_excluded_and_unbindable_ports() -> None:
    docker = FakeDocker()
    docker.listening = SS_OUTPUT
    rng = random.Random(0)
    ports = docker_ops.allocate_ports(
        2,
        runner=docker,
        exclude=[18000],
        bindable=lambda port: port != 18002,
        rng=rng,
        port_range=(18000, 18006),
    )
    # 18001/18003/18004 listen, 18000 is excluded, 18002 fails the bind test.
    assert sorted(ports) == [18005, 18006]
    with pytest.raises(RuntimeError, match="free ports"):
        docker_ops.allocate_ports(3, listening=set(), bindable=lambda p: False, port_range=(18000, 18010))
    with pytest.raises(ValueError):
        docker_ops.allocate_ports(1, listening=set(), port_range=(80, 90))


def test_bind_test_sees_a_real_listening_socket() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert not docker_ops.port_is_bindable(port)
    free = docker_ops.allocate_ports(1, listening=set(), port_range=(18000, 18999))[0]
    assert 18000 <= free <= 18999


# --------------------------------------------------------------------------- docker_ops: readiness


class _VllmHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - http.server API
        server: Any = self.server
        if self.path == "/v1/models":
            status, body = 200, json.dumps({"object": "list", "data": server.models})
        elif self.path == "/metrics":
            status, body = server.metrics_status, server.metrics
        else:
            status, body = 404, "not found"
        payload = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: Any) -> None:
        pass


@pytest.fixture
def fake_vllm() -> Any:
    server: Any = ThreadingHTTPServer(("127.0.0.1", 0), _VllmHandler)
    server.models = []
    server.metrics = ""
    server.metrics_status = 200
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()


def _ready_check(port: int, role: str = "spec") -> docker_ops.ReadinessCheck:
    return docker_ops.ReadinessCheck(
        identity=IDENTITY,
        role=role,
        container=IDENTITY.container_name(role),
        port=port,
        served_name=IDENTITY.served_name(role),
        root="/models/Qwen3-4B",
        max_model_len=16384,
    )


def _serve_ours(server: Any, role: str = "spec") -> None:
    name = IDENTITY.served_name(role)
    server.models = [{"id": name, "root": "/models/Qwen3-4B", "max_model_len": 16384}]
    server.metrics = f'vllm:num_requests_running{{engine="0",model_name="{name}"}} 0.0\n'


def test_readiness_accepts_only_our_server(fake_vllm: Any) -> None:
    docker = FakeDocker()
    docker.add(IDENTITY.container_name("spec"), _labels(IDENTITY, "spec"))
    port = fake_vllm.server_address[1]
    check = _ready_check(port)

    _serve_ours(fake_vllm)
    assert docker_ops.probe_ready(check, runner=docker) is True

    fake_vllm.models = [{"id": "someone-elses-model", "root": "/models/Qwen3-4B"}]
    with pytest.raises(docker_ops.ForeignServerError, match="another server owns this port"):
        docker_ops.probe_ready(check, runner=docker)

    _serve_ours(fake_vllm)
    fake_vllm.models[0]["root"] = "/models/Other"
    with pytest.raises(docker_ops.ForeignServerError, match="root"):
        docker_ops.probe_ready(check, runner=docker)

    _serve_ours(fake_vllm)
    fake_vllm.metrics = 'vllm:num_requests_running{engine="0",model_name="foreign"} 0.0\n'
    with pytest.raises(docker_ops.ForeignServerError, match="model_name"):
        docker_ops.probe_ready(check, runner=docker)

    _serve_ours(fake_vllm)
    fake_vllm.models[0]["max_model_len"] = 4096
    with pytest.raises(docker_ops.ServerStartupError, match="max_model_len"):
        docker_ops.probe_ready(check, runner=docker)


def test_readiness_checks_container_labels_and_state(fake_vllm: Any) -> None:
    port = fake_vllm.server_address[1]
    _serve_ours(fake_vllm)
    docker = FakeDocker()
    docker.add(IDENTITY.container_name("spec"), {"qsd.owner": "bob", "qsd.run_id": RUN_ID, "qsd.role": "spec"})
    with pytest.raises(docker_ops.ForeignServerError, match="labels"):
        docker_ops.probe_ready(_ready_check(port), runner=docker)

    docker = FakeDocker()
    cid = docker.add(IDENTITY.container_name("spec"), _labels(IDENTITY, "spec"), running=False, exit_code=1)
    docker.logs[cid] = "RuntimeError: HIP out of memory"
    with pytest.raises(docker_ops.ServerStartupError, match="HIP out of memory"):
        docker_ops.probe_ready(_ready_check(port), runner=docker)

    with pytest.raises(docker_ops.ServerStartupError, match="disappeared"):
        docker_ops.probe_ready(_ready_check(port), runner=FakeDocker())


def test_readiness_waits_while_nothing_listens_then_times_out() -> None:
    docker = FakeDocker()
    docker.add(IDENTITY.container_name("spec"), _labels(IDENTITY, "spec"))
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
    check = _ready_check(closed_port)
    assert docker_ops.probe_ready(check, runner=docker) is False
    now = [0.0]
    with pytest.raises(docker_ops.ServerStartupError, match="not ready"):
        docker_ops.wait_ready(
            check,
            runner=docker,
            timeout_s=10,
            poll_s=4,
            clock=lambda: now[0],
            sleep=lambda s: now.__setitem__(0, now[0] + s),
        )
    assert now[0] >= 10


# --------------------------------------------------------------------------- docker_ops: external GPU load


def make_sysfs(
    root: Path,
    *,
    gpus: Sequence[tuple[int, int]],
    procs: Mapping[int, tuple[str, Mapping[int, int]]],
    busy: Mapping[int, str] | None = None,
    unreadable: Sequence[int] = (),
) -> dict[str, Path]:
    """KFD topology (2 CPU nodes, then GPUs), per-process VRAM, /proc comm and DRM busy files."""
    kfd, proc, drm = root / "kfd", root / "proc", root / "drm"
    nodes = kfd / "topology" / "nodes"
    for index in range(2):
        (nodes / str(index)).mkdir(parents=True)
        (nodes / str(index) / "gpu_id").write_text("0\n")
        (nodes / str(index) / "properties").write_text("simd_count 0\ndrm_render_minor 0\n")
    for offset, (gpu_id, minor) in enumerate(gpus):
        node = nodes / str(offset + 2)
        node.mkdir(parents=True)
        (node / "gpu_id").write_text(f"{gpu_id}\n")
        (node / "properties").write_text(f"simd_count 1024\ndrm_render_minor {minor}\n")
        busy_file = drm / f"renderD{minor}" / "device" / "gpu_busy_percent"
        busy_file.parent.mkdir(parents=True)
        busy_file.write_text((busy or {}).get(minor, "0") + "\n")
    for pid, (comm, vram) in procs.items():
        pdir = kfd / "proc" / str(pid)
        pdir.mkdir(parents=True)
        for gpu_id, _ in gpus:
            target = pdir / f"vram_{gpu_id}"
            if pid in unreadable:
                target.mkdir()  # reading a directory fails like an unreadable file
            else:
                target.write_text(f"{vram.get(gpu_id, 0)}\n")
        (proc / str(pid)).mkdir(parents=True)
        (proc / str(pid) / "comm").write_text(comm + "\n")
    return {"kfd_root": kfd, "proc_root": proc, "drm_root": drm}


def _docker_with_our_server(pids: Sequence[int]) -> FakeDocker:
    docker = FakeDocker()
    cid = docker.add(IDENTITY.container_name("spec"), _labels(IDENTITY, "spec"))
    docker.top[cid] = list(pids)
    docker.add(OTHER_RUN.container_name("spec"), _labels(OTHER_RUN, "spec"))
    return docker


def test_external_gpu_load_detection(tmp_path: Path) -> None:
    gpus = [(27295, 128), (42642, 136)]
    roots = make_sysfs(
        tmp_path,
        gpus=gpus,
        procs={
            100: ("VLLM::EngineCor", {27295: 50 * 2**30}),  # ours, GPU0
            200: ("gpuagent", {}),  # system agent, zero VRAM
            300: ("python3", {42642: 8 * 2**30}),  # foreign, GPU1
            400: ("amd-smi", {}),  # foreign monitor, zero VRAM
        },
    )
    nodes = docker_ops.read_kfd_topology(roots["kfd_root"])
    assert [(n.index, n.gpu_id, n.render_minor) for n in nodes] == [(0, 27295, 128), (1, 42642, 136)]
    docker = _docker_with_our_server([100, 101])

    report = docker_ops.check_external_gpu_load(IDENTITY, gpus=[0], runner=docker, **roots)
    assert report.ok, report.summary()
    assert [p.pid for p in report.ours] == [100]
    assert sorted(p.pid for p in report.ignored) == [200, 300, 400]  # 300 holds VRAM only on GPU1

    report = docker_ops.check_external_gpu_load(IDENTITY, gpus=[0, 1], runner=docker, **roots)
    assert not report.ok
    assert [p.pid for p in report.foreign] == [300]
    assert "pid 300" in report.summary()
    with pytest.raises(docker_ops.ExternalGpuLoadError, match="nothing was killed"):
        docker_ops.require_no_external_gpu_load(IDENTITY, gpus=None, runner=docker, **roots)
    # Our own process on another run id is foreign to this run.
    other = docker_ops.check_external_gpu_load(OTHER_RUN, gpus=[0], runner=docker, **roots)
    assert [p.pid for p in other.foreign] == [100]


def test_busy_gpu_without_our_processes_and_unreadable_vram_fail_closed(tmp_path: Path) -> None:
    gpus = [(11, 128), (22, 136)]
    roots = make_sysfs(
        tmp_path,
        gpus=gpus,
        procs={100: ("VLLM::EngineCor", {11: 2**30}), 500: ("mystery", {})},
        busy={128: "97", 136: "55"},
        unreadable=[500],
    )
    docker = _docker_with_our_server([100])
    report = docker_ops.check_external_gpu_load(IDENTITY, gpus=[0, 1], runner=docker, **roots)
    assert report.busy_unattributed == (1,)  # GPU0 is busy with our server
    assert [p.pid for p in report.foreign] == [500] and report.foreign[0].vram_unknown
    assert report.to_dict()["ok"] is False
    assert docker_ops.parse_rocm_smi_use('{"card0": {"GPU use (%)": "3"}, "card1": {"GPU use (%)": "x"}}') == {0: 3.0}


# --------------------------------------------------------------------------- docker_ops: disk gate, render gid


def test_disk_gate_fails_closed_below_the_200gb_reserve(tmp_path: Path) -> None:
    usage = lambda free: lambda _path: SimpleNamespace(free=free)  # noqa: E731
    report = tmp_path / "gate.json"
    ok = docker_ops.disk_gate(
        tmp_path / "not" / "yet",
        70 * docker_ops.GB,
        phase="train",
        usage=usage(380 * docker_ops.GB),
        report_path=report,
    )
    assert ok.ok and ok.margin_bytes == 310 * docker_ops.GB and ok.path == str(tmp_path)
    assert json.loads(report.read_text())["ok"] is True
    with pytest.raises(docker_ops.DiskGateError, match="below the 200 GB reserve") as error:
        docker_ops.disk_gate(
            tmp_path, 181 * docker_ops.GB, phase="data", usage=usage(380 * docker_ops.GB), report_path=report
        )
    assert error.value.result.margin_bytes == 199 * docker_ops.GB
    assert json.loads(report.read_text())["ok"] is False
    assert docker_ops.disk_gate(tmp_path, 180 * docker_ops.GB, usage=usage(380 * docker_ops.GB)).ok


def test_host_render_gid(tmp_path: Path) -> None:
    def lookup(name: str) -> Any:
        assert name == "render"
        return SimpleNamespace(gr_gid=993)

    assert docker_ops.host_render_gid(group_lookup=lookup) == 993

    def missing(name: str) -> Any:
        raise KeyError(name)

    (tmp_path / "renderD128").write_text("")
    assert docker_ops.host_render_gid(group_lookup=missing, dri_root=tmp_path) == os.getgid()
    with pytest.raises(RuntimeError, match="render GID"):
        docker_ops.host_render_gid(group_lookup=missing, dri_root=tmp_path / "none")


# --------------------------------------------------------------------------- serving


def _spec_config(**overrides: Any) -> serving.ServerConfig:
    values: dict[str, Any] = {
        "role": "spec",
        "port": 18042,
        "gpu": 3,
        "served_name": IDENTITY.served_name("spec"),
        "model": "/models/Qwen3-4B",
        "mode": "diagnostic",
        "speculative": serving.DraftSpec.for_method("dflash2", "/drafts/abc123"),
    }
    values.update(overrides)
    return serving.ServerConfig(**values)


def test_spec_server_argv_is_exactly_the_contract() -> None:
    config = _spec_config(attention_backend="ROCM_AITER_UNIFIED_ATTN")
    argv = serving.server_docker_argv(
        config, IDENTITY, image="sha256:base", render_gid=993, model_dir="/snap/Qwen3-4B", draft_dir="/run/exp/abc123"
    )
    head = argv[: argv.index("--entrypoint")]
    for mount in ("/snap/Qwen3-4B:/models/Qwen3-4B:ro", "/run/exp/abc123:/drafts/abc123:ro"):
        assert head[head.index(mount) - 1] == "-v"
    env = {head[i + 1].split("=", 1)[0]: head[i + 1].split("=", 1)[1] for i, a in enumerate(head) if a == "-e"}
    assert env == {
        "CUDA_VISIBLE_DEVICES": "3",
        "HF_HUB_OFFLINE": "1",
        "VLLM_ROCM_USE_AITER": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
    }
    assert argv[argv.index("--entrypoint") :] == [
        "--entrypoint",
        "vllm",
        "sha256:base",
        "serve",
        "/models/Qwen3-4B",
        "--served-model-name",
        f"qsd-{RUN_ID}-spec",
        "--tensor-parallel-size",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        "18042",
        "--max-model-len",
        "16384",
        "--generation-config",
        "vllm",
        "--default-chat-template-kwargs",
        '{"enable_thinking": false}',
        "--no-enable-prefix-caching",
        "--attention-backend",
        "ROCM_AITER_UNIFIED_ATTN",
        "--speculative-config",
        '{"method": "dflash", "model": "/drafts/abc123", "num_speculative_tokens": 7, '
        '"attention_backend": "TRITON_ATTN", "draft_sample_method": "greedy"}',
        "--per-request-spec-decode-metrics",
        "detailed",
    ]
    for forbidden in ("--reasoning-parser", "--disable-log-stats", "--trust-remote-code", "--enable-prefix-caching"):
        assert forbidden not in argv


def test_per_request_metrics_only_on_diagnostic_spec_and_backend_aiter_env() -> None:
    timing = serving.server_command(_spec_config(mode="timing", eager=True, max_num_seqs=64))
    assert "--per-request-spec-decode-metrics" not in timing
    assert timing[-2:] == ["--speculative-config", timing[-1]] and "--enforce-eager" in timing
    assert timing[timing.index("--max-num-seqs") + 1] == "64"
    base = serving.ServerConfig(
        role="base", port=18001, gpu=0, served_name="b", model="/models/Qwen3-4B", mode="diagnostic"
    )
    base_args = serving.server_command(base)
    assert "--per-request-spec-decode-metrics" not in base_args and "--speculative-config" not in base_args
    assert "--attention-backend" not in base_args
    assert serving.server_env(base)["VLLM_ROCM_USE_AITER"] == "0"
    rocm = dataclass_replace(base, attention_backend="ROCM_ATTN")
    assert serving.server_env(rocm)["VLLM_ROCM_USE_AITER"] == "0"
    fa = dataclass_replace(base, attention_backend="ROCM_AITER_FA")
    assert serving.server_env(fa)["VLLM_ROCM_USE_AITER"] == "1"
    assert (
        serving.server_env(dataclass_replace(base, attention_backend="ROCM_AITER_UNIFIED_ATTN", aiter=False))[
            "VLLM_ROCM_USE_AITER"
        ]
        == "0"
    )
    with pytest.raises(ValueError, match="requires VLLM_ROCM_USE_AITER=1"):
        dataclass_replace(base, attention_backend="ROCM_AITER_FA", aiter=False)
    ctrl = serving.ServerConfig(
        role="ctrl",
        port=18002,
        gpu=0,
        served_name="c",
        model="/models/Qwen3-4B",
        speculative=serving.DraftSpec.for_method("dspark", "/drafts/official", num_speculative_tokens=7),
    )
    assert json.loads(serving.server_command(ctrl)[-1])["method"] == "dspark"
    community = dataclass_replace(
        ctrl, speculative=serving.DraftSpec.for_method("dflash2", "/drafts/redhat", num_speculative_tokens=8)
    )
    assert json.loads(serving.server_command(community)[-1])["method"] == "dflash"


def dataclass_replace(config: serving.ServerConfig, **changes: Any) -> serving.ServerConfig:
    import dataclasses

    return dataclasses.replace(config, **changes)


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"speculative": None}, "needs a DraftSpec"),
        ({"role": "base"}, "must not carry a speculative config"),
        ({"role": "gen2"}, "must not carry a speculative config"),
        ({"speculative": serving.DraftSpec("dflash", "/drafts/x", num_speculative_tokens=8)}, "K=7"),
        ({"model": "Qwen3-4B"}, "absolute container path"),
        ({"port": 8000}, "outside the allocated range"),
        ({"attention_backend": "FLASH_ATTN"}, "unknown target attention backend"),
        ({"mode": "fast"}, "server mode"),
        ({"role": "train"}, "not a vLLM server role"),
    ],
)
def test_server_config_rejects_contract_violations(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _spec_config(**overrides)


def test_draft_spec_is_fixed_to_triton_draft_backend() -> None:
    with pytest.raises(ValueError, match="TRITON_ATTN"):
        serving.DraftSpec("dflash", "/drafts/x", attention_backend="ROCM_ATTN")
    with pytest.raises(ValueError, match="speculative method must be one of"):
        serving.DraftSpec("dflash2", "/drafts/x")  # vLLM names its methods dspark and dflash
    with pytest.raises(ValueError, match="absolute container path"):
        serving.DraftSpec.for_method("dflash2", "run/export")
    with pytest.raises(ValueError, match="unknown DFlash-family method"):
        serving.DraftSpec.for_method("medusa", "/drafts/x")


def test_launch_and_stop_are_label_guarded_and_keep_logs(tmp_path: Path) -> None:
    docker = FakeDocker()
    config = _spec_config()
    stale = docker.add(IDENTITY.container_name("spec"), _labels(IDENTITY, "spec"), running=False)
    handle = serving.launch_server(
        config,
        IDENTITY,
        image="sha256:base",
        render_gid=993,
        model_dir=tmp_path,
        draft_dir=str(tmp_path),
        runner=docker,
    )
    assert stale in docker.removed()
    assert handle.container == IDENTITY.container_name("spec") and handle.endpoint == "127.0.0.1:18042"
    assert docker.containers[handle.container_id]["Config"]["Labels"]["qsd.role"] == "spec"
    docker.logs[handle.container_id] = "INFO Using V2 Model Runner\n"
    assert serving.check_server_log(handle, serving.server_logs(handle, runner=docker)) == []
    assert serving.check_server_log(handle, "INFO running the draft eagerly.\n") == [
        f"{handle.container}: log lacks 'Using V2 Model Runner' (the DFlash family needs Model Runner V2)",
        f"{handle.container}: draft fell back to eager execution ('running the draft eagerly')",
    ]
    assert serving.stop_server(handle, IDENTITY, runner=docker, log_path=tmp_path / "logs" / "spec.log") is True
    assert (tmp_path / "logs" / "spec.log").read_text() == "INFO Using V2 Model Runner\n"
    described = json.loads((tmp_path / "logs" / "spec.cmd.json").read_text())
    assert described["per_request_spec_decode_metrics"] is True and described["argv"][0] == "docker"
    assert handle.container_id not in docker.containers

    docker.add(IDENTITY.container_name("spec"), {"qsd.owner": "bob", "qsd.run_id": "x"})
    with pytest.raises(docker_ops.ForeignContainerError):
        serving.launch_server(
            config, IDENTITY, image="i", render_gid=1, model_dir=tmp_path, draft_dir=str(tmp_path), runner=docker
        )


# --------------------------------------------------------------------------- setup_env


def test_cache_root_precedence_and_eagle3_separation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(pins.CACHE_DIR_ENV, raising=False)
    monkeypatch.delenv("QUARK_EAGLE3_CACHE", raising=False)
    assert setup_env.resolve_cache_root(tmp_path / "cli") == (tmp_path / "cli").resolve()
    assert setup_env.resolve_cache_root().name == "dflash-family"
    monkeypatch.setenv(pins.CACHE_DIR_ENV, str(tmp_path / "env"))
    assert setup_env.resolve_cache_root(tmp_path / "cli") == (tmp_path / "env").resolve()
    monkeypatch.setenv("QUARK_EAGLE3_CACHE", str(tmp_path / "env"))
    with pytest.raises(setup_env.SetupError, match="EAGLE-3 cache"):
        setup_env.resolve_cache_root()
    assert setup_env.setup_manifest_path(tmp_path, "dspark", "Qwen3-4B").name == "setup-dspark-qwen3-4b.json"
    assert setup_env.setup_manifest_path(tmp_path, "dflash2", "Qwen3-4B").name == "setup-dflash2-qwen3-4b.json"
    assert setup_env.torchspec_checkout_path(tmp_path) == tmp_path / "torchspec" / pins.TORCHSPEC_COMMIT


def _git(*args: str, cwd: Path) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@x", "GIT_COMMITTER_NAME": "t"}
    env["GIT_COMMITTER_EMAIL"] = "t@x"
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def tiny_torchspec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, str]:
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    src = tmp_path / "TorchSpec-src"
    (src / "torchspec").mkdir(parents=True)
    (src / "torchspec" / "__init__.py").write_text("")
    _git("init", "-q", cwd=src)
    _git("add", ".", cwd=src)
    _git("commit", "-q", "-m", "pin", cwd=src)
    sha = _git("rev-parse", "HEAD", cwd=src)
    _git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=src)
    monkeypatch.setattr(pins, "TORCHSPEC_COMMIT", sha)
    return src, sha


def test_torchspec_checkout_is_pinned_clean_and_never_rechecked_out(
    tmp_path: Path, tiny_torchspec: tuple[Path, str]
) -> None:
    src, sha = tiny_torchspec
    cache = tmp_path / "cache"
    info = setup_env.ensure_torchspec_checkout(cache, repo=str(src))
    checkout = cache / "torchspec" / sha
    assert info == {"repo": pins.TORCHSPEC_REPO, "commit": sha, "path": str(checkout), "clean": True}
    assert _git("rev-parse", "HEAD", cwd=checkout) == sha
    assert not list((cache / "torchspec").glob(".tmp-*"))
    assert setup_env.ensure_torchspec_checkout(cache, repo=str(src))["commit"] == sha  # reused as is

    (checkout / "torchspec" / "__init__.py").write_text("patched = True\n")
    with pytest.raises(setup_env.SetupError, match="local modifications"):
        setup_env.ensure_torchspec_checkout(cache, repo=str(src))
    _git("checkout", "--", ".", cwd=checkout)
    (checkout / "stray.txt").write_text("x")
    with pytest.raises(setup_env.SetupError, match="local modifications"):
        setup_env.inspect_torchspec_checkout(checkout)
    (checkout / "stray.txt").unlink()

    (src / "torchspec" / "new.py").write_text("")
    _git("add", ".", cwd=src)
    _git("commit", "-q", "-m", "next", cwd=src)
    _git("fetch", "-q", str(src), cwd=checkout)
    _git("checkout", "-q", "FETCH_HEAD", cwd=checkout)
    with pytest.raises(setup_env.SetupError, match="never re-checks-out"):
        setup_env.ensure_torchspec_checkout(cache, repo=str(src))
    assert _git("rev-parse", "HEAD", cwd=checkout) != sha  # left exactly as found


def test_packaged_deps_lock_matches_the_reviewed_lock(monkeypatch: pytest.MonkeyPatch) -> None:
    lock_path = setup_env.docker_asset_dir() / "torchspec-deps-lock.json"
    packages, sha = setup_env.read_deps_lock(lock_path)
    assert packages == {
        "ray": "2.59.0",
        "omegaconf": "2.4.0",
        "wandb": "0.28.1",
        "openai-harmony": "0.0.8",
        "qwen-vl-utils": "0.0.14",
        "av": "19.0.1",
        "platformdirs": "4.13.0",
    }
    raw = lock_path.read_text(encoding="utf-8")
    assert raw == json.dumps(json.loads(raw), indent=2) + "\n"  # pre-commit pretty-format-json form
    monkeypatch.setattr(pins, "TORCHSPEC_DEPS_LOCK_SHA256", sha)
    setup_env.check_deps_lock_pin(sha)
    monkeypatch.setattr(pins, "TORCHSPEC_DEPS_LOCK_SHA256", "0" * 64)
    with pytest.raises(setup_env.SetupError, match="explicit upgrade"):
        setup_env.check_deps_lock_pin(sha)


def test_deps_lock_requires_exact_versions(tmp_path: Path) -> None:
    lock = tmp_path / "lock.json"
    lock.write_text(json.dumps({"packages": {"ray": ">=2.0"}}))
    with pytest.raises(setup_env.SetupError, match="exact versions"):
        setup_env.read_deps_lock(lock)


BASE_LAYERS = ["sha256:l1", "sha256:l2"]
LOCK_SHA = "f" * 64


def _base_image(*, digests: bool = True, image_id: str = pins.VLLM_BASE_IMAGE_ID) -> dict[str, Any]:
    repo = pins.VLLM_BASE_TAG.rsplit(":", 1)[0]
    return {
        "Id": image_id,
        "RepoTags": [pins.VLLM_BASE_TAG],
        "RepoDigests": [f"{repo}@{pins.VLLM_BASE_DIGEST}"] if digests else [],
        "Config": {"Labels": {}, "Env": ["PYTHONPATH=/sdk/amd_smi"]},
        "RootFS": {"Layers": list(BASE_LAYERS)},
    }


def _derived_image(labels: Mapping[str, str], layers: Sequence[str] = (*BASE_LAYERS, "sha256:l3")) -> dict[str, Any]:
    return {
        "Id": "sha256:derived",
        "RepoTags": [pins.derived_image_ref(LOCK_SHA)],
        "RepoDigests": [],
        "Config": {"Labels": dict(labels), "Env": ["PYTHONPATH=/sdk/amd_smi"]},
        "RootFS": {"Layers": list(layers)},
    }


def test_base_image_is_verified_by_digest_or_archive_image_id() -> None:
    docker = FakeDocker()
    docker.images[pins.VLLM_BASE_REF] = _base_image()
    info = setup_env.ensure_base_image(runner=docker)
    assert info.image_id == pins.VLLM_BASE_IMAGE_ID and setup_env.base_build_ref(info) == pins.VLLM_BASE_REF

    restored = FakeDocker()  # `docker load` keeps the tag and id but drops RepoDigests
    restored.images[pins.VLLM_BASE_TAG] = _base_image(digests=False)
    info = setup_env.ensure_base_image(runner=restored)
    assert setup_env.base_build_ref(info) == pins.VLLM_BASE_TAG

    moved = FakeDocker()  # the tag now points at a different image: never trusted
    moved.images[pins.VLLM_BASE_TAG] = _base_image(digests=False, image_id="sha256:other")
    with pytest.raises(setup_env.SetupError, match=setup_env.VLLM_BASE_ARCHIVE):
        setup_env.ensure_base_image(runner=moved)
    assert ("docker", "pull", pins.VLLM_BASE_REF) in moved.calls


def test_derived_image_is_reused_only_when_labels_and_base_layers_match() -> None:
    labels = pins.derived_image_labels(LOCK_SHA)
    tag = pins.derived_image_ref(LOCK_SHA)
    base = setup_env.ImageInfo(
        ref=pins.VLLM_BASE_REF,
        image_id=pins.VLLM_BASE_IMAGE_ID,
        repo_digests=(f"{pins.VLLM_BASE_TAG.rsplit(':', 1)[0]}@{pins.VLLM_BASE_DIGEST}",),
        layers=tuple(BASE_LAYERS),
        env={"PYTHONPATH": "/sdk/amd_smi"},
    )
    docker = FakeDocker()
    docker.images[tag] = _derived_image(labels)
    info, built = setup_env.ensure_derived_image(base, docker_dir=Path("/assets"), lock_sha256=LOCK_SHA, runner=docker)
    assert not built and info.image_id == "sha256:derived"
    assert not [c for c in docker.calls if c[:2] == ("docker", "build")]

    stale = FakeDocker()
    stale.images[tag] = _derived_image({**labels, "qsd.torchspec_commit": "0" * 40})
    stale.on_build = lambda argv: stale.images.__setitem__(tag, _derived_image(labels))
    info, built = setup_env.ensure_derived_image(base, docker_dir=Path("/assets"), lock_sha256=LOCK_SHA, runner=stale)
    assert built
    build = next(c for c in stale.calls if c[:2] == ("docker", "build"))
    assert f"QSD_TORCHSPEC_COMMIT={pins.TORCHSPEC_COMMIT}" in build
    assert f"QSD_DEPS_LOCK_SHA256={LOCK_SHA}" in build and f"QSD_BASE_DIGEST={pins.VLLM_BASE_DIGEST}" in build
    assert build[-3:] == ("-t", tag, "/assets")
    assert f"VLLM_ROCM_IMAGE={pins.VLLM_BASE_REF}" in build

    wrong_base = FakeDocker()
    wrong_base.on_build = lambda argv: wrong_base.images.__setitem__(tag, _derived_image(labels, ["sha256:zz"]))
    with pytest.raises(setup_env.SetupError, match="failed verification.*not built on base"):
        setup_env.ensure_derived_image(base, docker_dir=Path("/assets"), lock_sha256=LOCK_SHA, runner=wrong_base)

    forced = FakeDocker()
    forced.images[tag] = _derived_image(labels)
    _, built = setup_env.ensure_derived_image(
        base, docker_dir=Path("/assets"), lock_sha256=LOCK_SHA, runner=forced, force_build=True
    )
    assert built


def test_derived_runtime_probe_rules(tmp_path: Path) -> None:
    lock = {"ray": "2.59.0"}
    good = {
        "packages": {
            "ray": "2.59.0",
            "mooncake-transfer-engine-rocm": "0.3.13.post1",
            "mooncake-transfer-engine": None,
        },
        "torchspec_origin": str(tmp_path.resolve() / "torchspec" / "__init__.py"),
    }
    assert setup_env.derived_runtime_problems(good, lock, tmp_path) == []
    elsewhere = {**good, "torchspec_origin": str(tmp_path.resolve() / "other" / "torchspec" / "__init__.py")}
    assert any("torchspec resolves" in p for p in setup_env.derived_runtime_problems(elsewhere, lock, tmp_path))
    bad = {
        "packages": {"ray": "2.58.0", "mooncake-transfer-engine": "0.3.10", "nvidia-cuda-runtime-cu12": "12.8"},
        "torchspec_origin": None,
    }
    problems = setup_env.derived_runtime_problems(bad, lock, tmp_path)
    assert len(problems) == 5, problems


def _tiny_model(root: Path) -> tuple[Path, dict[str, str]]:
    model = root / "Qwen3-4B"
    model.mkdir(parents=True)
    files = {"config.json": b"{}", "model.safetensors.index.json": b"{}", "model-00001-of-00001.safetensors": b"w"}
    for name, data in files.items():
        (model / name).write_bytes(data)
    return model, {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}


def test_model_snapshot_hashes_are_verified_and_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model, expected = _tiny_model(tmp_path)
    cache = tmp_path / "hashes.json"
    calls: list[str] = []
    real = setup_env.file_sha256
    monkeypatch.setattr(setup_env, "file_sha256", lambda p: calls.append(p.name) or real(p))
    info = setup_env.verify_model_snapshot(model, expected=expected, hash_cache_path=cache)
    assert info["files"] == expected and info["verified"] and len(calls) == 3
    setup_env.verify_model_snapshot(model, expected=expected, hash_cache_path=cache)
    assert len(calls) == 3  # size + mtime unchanged: cached

    shard = model / "model-00001-of-00001.safetensors"
    shard.write_bytes(b"XX")  # new size and mtime: re-hashed
    with pytest.raises(setup_env.SetupError, match="sha256"):
        setup_env.verify_model_snapshot(model, expected=expected, hash_cache_path=cache)
    shard.write_bytes(b"w")
    (model / "model-00002-of-00001.safetensors").write_bytes(b"stale")
    with pytest.raises(setup_env.SetupError, match="unexpected weight file"):
        setup_env.verify_model_snapshot(model, expected=expected, hash_cache_path=cache)
    with pytest.raises(setup_env.SetupError, match="does not match Qwen/Qwen3-4B"):
        setup_env.verify_model_snapshot(model, hash_cache_path=cache)  # the pinned table


def test_model_dir_resolution(tmp_path: Path) -> None:
    model, _ = _tiny_model(tmp_path / "models")
    assert setup_env.resolve_model_dir(str(model), None, cache_root=tmp_path) == model.resolve()
    assert setup_env.resolve_model_dir(str(model), tmp_path / "models", cache_root=tmp_path) == model.resolve()
    with pytest.raises(setup_env.SetupError, match="not inside models_dir"):
        setup_env.resolve_model_dir(str(model), tmp_path / "elsewhere", cache_root=tmp_path)
    with pytest.raises(setup_env.SetupError, match="only Qwen/Qwen3-4B"):
        setup_env.resolve_model_dir("Qwen/Qwen3-8B", None, cache_root=tmp_path)
    with pytest.raises(setup_env.SetupError, match="no verified base image"):
        setup_env.resolve_model_dir(pins.QWEN3_4B_HF_ID, tmp_path / "dl", cache_root=tmp_path)


def test_prepare_writes_the_setup_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny_torchspec: tuple[Path, str]
) -> None:
    src, sha = tiny_torchspec
    model, expected = _tiny_model(tmp_path / "models")
    monkeypatch.setattr(pins, "QWEN3_4B_FILE_SHA256", expected)
    monkeypatch.delenv(pins.CACHE_DIR_ENV, raising=False)
    _, lock_sha = setup_env.read_deps_lock(setup_env.docker_asset_dir() / "torchspec-deps-lock.json")
    monkeypatch.setattr(pins, "TORCHSPEC_DEPS_LOCK_SHA256", lock_sha)
    tag = pins.derived_image_ref(lock_sha)
    docker = FakeDocker()
    docker.images[pins.VLLM_BASE_REF] = _base_image()
    docker.on_build = lambda argv: docker.images.__setitem__(tag, _derived_image(pins.derived_image_labels(lock_sha)))
    docker.images["sha256:derived"] = _derived_image(pins.derived_image_labels(lock_sha))
    docker.images[pins.VLLM_BASE_IMAGE_ID] = _base_image()
    lock = setup_env.read_deps_lock(setup_env.docker_asset_dir() / "torchspec-deps-lock.json")[0]
    probes = iter(
        [
            {
                "python": "3.12.15",
                "packages": {**lock, "mooncake-transfer-engine-rocm": "0.3.13.post1"},
                "torchspec_origin": "<torchspec>/torchspec/__init__.py",
            },
            {"python": "3.12.15", "packages": {"vllm": "0.32.0rc1"}, "torchspec_origin": None},
        ]
    )

    selftests: list[list[str]] = []

    def runner(argv: Sequence[str], *, timeout: float | None = None) -> CommandResult:
        if argv[0] == "env":  # git goes to the real binary (the checkout is a real repository)
            return docker_ops.run_command(argv, timeout=timeout)
        if tuple(argv[:2]) == ("docker", "run"):
            assert "--network=none" in argv and "--rm" in argv and not any(a.startswith("--device") for a in argv)
            if "pytest" in argv:
                selftests.append(list(argv))
                return CommandResult(tuple(argv), 0, "...\n138 passed, 3 skipped, 14 warnings in 30.59s\n")
            probe = json.dumps(next(probes))
            # The probe resolves torchspec from the checkout it was told about (QSD_TORCHSPEC_DIR), at its host path.
            mounted = [a.split("=", 1)[1] for a in argv if a.startswith("QSD_TORCHSPEC_DIR=")]
            return CommandResult(tuple(argv), 0, probe.replace("<torchspec>", mounted[0] if mounted else "") + "\n")
        return docker(argv, timeout=timeout)

    path = setup_env.prepare(
        "dflash2", str(model), cache_dir=tmp_path / "cache", runner=runner, torchspec_repo=str(src)
    )
    assert path == tmp_path / "cache" / "manifests" / "setup-dflash2-qwen3-4b.json"
    manifest = json.loads(path.read_text())
    assert manifest["schema"] == setup_env.SETUP_SCHEMA and manifest["method"] == "dflash2"
    assert manifest["torchspec"]["commit"] == sha and manifest["torchspec"]["clean"]
    assert manifest["base_image"]["image_id"] == pins.VLLM_BASE_IMAGE_ID
    assert manifest["derived_image"]["tag"] == tag and manifest["derived_image"]["built"] is True
    assert manifest["derived_image"]["labels"] == pins.derived_image_labels(lock_sha)
    assert manifest["deps_lock"]["sha256"] == lock_sha
    assert manifest["runtime_versions"]["derived"]["packages"]["ray"] == "2.59.0"
    assert manifest["model"]["files"] == expected and manifest["model"]["revision"] == pins.QWEN3_4B_REVISION
    # TorchSpec's own DSpark/DFlash2/DFlash CPU tests ran in the derived image, against the pinned checkout.
    (selftest,) = selftests
    assert selftest[selftest.index("--entrypoint") + 1] == "python3" and "sha256:derived" in selftest
    assert selftest[-len(setup_env.TORCHSPEC_SELFTESTS) :] == list(setup_env.TORCHSPEC_SELFTESTS)
    assert manifest["torchspec_selftests"]["status"] == "pass"
    assert manifest["torchspec_selftests"]["summary"].startswith("138 passed")
    loaded = setup_env.load_setup_manifest(tmp_path / "cache", "dflash2", "Qwen3-4B")
    assert setup_env.required_images(loaded) == (pins.VLLM_BASE_IMAGE_ID, "sha256:derived")
    setup_env.verify_setup(loaded, runner=runner)
    # A manifest without passed self-tests for this derived image (an older setup) is refused.
    with pytest.raises(setup_env.SetupError, match="no passed TorchSpec self-tests"):
        setup_env.verify_setup({**loaded, "torchspec_selftests": None}, runner=runner)
    with pytest.raises(setup_env.SetupError, match="self-tests failed"):
        setup_env.run_torchspec_selftests(
            "sha256:derived",
            RunIdentity(USER, "dflash2", "setup-x"),
            torchspec_dir=src,
            log_path=tmp_path / "selftest.log",
            runner=lambda argv, timeout=None: CommandResult(tuple(argv), 1, "2 failed, 136 passed in 30s\n"),
        )
    assert "2 failed" in (tmp_path / "selftest.log").read_text()
    with pytest.raises(setup_env.SetupError, match="not prepared"):
        setup_env.load_setup_manifest(tmp_path / "cache", "dflash2", "Qwen3-8B")


@pytest.mark.skipif(not os.environ.get("QSD_TEST_DERIVED_IMAGE"), reason="set QSD_TEST_DERIVED_IMAGE to a built image")
def test_real_derived_image_probe() -> None:
    """CPU-only, ``--network none`` probe of a real derived image (no GPU devices)."""
    image = os.environ["QSD_TEST_DERIVED_IMAGE"]
    identity = RunIdentity(docker_ops.current_user(), "dflash2", f"test-{os.urandom(2).hex()}")
    torchspec = os.environ.get("QSD_TEST_TORCHSPEC_DIR")
    probe = setup_env.probe_runtime_versions(image, identity, torchspec_dir=Path(torchspec) if torchspec else None)
    lock, lock_sha = setup_env.read_deps_lock(setup_env.docker_asset_dir() / "torchspec-deps-lock.json")
    problems = setup_env.derived_runtime_problems(probe, lock, Path(torchspec) if torchspec else None)
    if not torchspec:
        problems = [p for p in problems if "torchspec resolves" not in p]
    assert problems == []
    derived = setup_env.inspect_image(image)
    base = setup_env.ensure_base_image(pull=False)
    assert derived is not None and setup_env.derived_image_problems(derived, base, lock_sha) == []


@pytest.mark.skipif(
    not (os.environ.get("QSD_TEST_DERIVED_IMAGE") and os.environ.get("QSD_TEST_TORCHSPEC_DIR")),
    reason="set QSD_TEST_DERIVED_IMAGE and QSD_TEST_TORCHSPEC_DIR",
)
def test_real_torchspec_selftests_pass_in_the_derived_image(tmp_path: Path) -> None:
    """The setup-time TorchSpec self-tests, CPU-only and ``--network none``, in a real derived image."""
    identity = RunIdentity(docker_ops.current_user(), "dflash2", f"test-{os.urandom(2).hex()}")
    result = setup_env.run_torchspec_selftests(
        os.environ["QSD_TEST_DERIVED_IMAGE"],
        identity,
        torchspec_dir=Path(os.environ["QSD_TEST_TORCHSPEC_DIR"]),
        log_path=tmp_path / "selftests.log",
    )
    assert result["status"] == "pass" and "passed" in result["summary"]


# --------------------------------------------------------------------------- orchestrator fixtures


def _resolve(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *overrides: str,
    method: str = "dflash2",
    snapshot: bool = True,
    draft_mixture: bool = False,
    big: bool = False,
) -> Any:
    """Resolve a packaged recipe (DFlash2: the frozen mixture; ``draft_mixture`` names the draft one;
    ``big`` the Qwen3.8-27B recipe)."""
    model = tmp_path / "models" / ("Qwen3.8-27B" if big else "Qwen3-4B")
    model.mkdir(parents=True, exist_ok=True)
    if big:
        _write_qwen3_8_27b_metadata(model)
    elif snapshot:
        _write_qwen3_4b_metadata(model)
    else:
        (model / "config.json").write_text("{}")
    monkeypatch.setenv(pins.CACHE_DIR_ENV, str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EAGLE3_CACHE", raising=False)
    if draft_mixture:
        overrides = (*overrides, "data.source_manifest=dflash2_mixture.yaml")
    cfg = load_config(
        f"recipes/{method}_qwen3_8_27b.yaml" if big else f"recipes/{method}_qwen3_4b.yaml",
        [f"model.target_model_path={model}", f"training.output_dir={tmp_path / 'run'}", *overrides],
    )
    return settings.resolve(cfg)


def _setup_manifest(resolved: Any, tmp_path: Path) -> dict[str, Any]:
    return {
        "schema": setup_env.SETUP_SCHEMA,
        "base_image": {"image_id": "sha256:base"},
        "derived_image": {"image_id": "sha256:derived", "tag": "quark-specdec-dflash-rocm:0123456789abcdef"},
        "torchspec": {"path": str(tmp_path / "ts"), "commit": pins.TORCHSPEC_COMMIT, "clean": True},
        "deps_lock": {"sha256": "f" * 64, "packages": {}},
        "runtime_versions": {"derived": {"packages": {"vllm": "0.32"}}},
        "model": {"name": "Qwen3-4B", "path": str(resolved.paths.base_model_dir), "files": {"config.json": "x"}},
    }


#: The default evaluation suite: suite-dependent controls and the Gate Spec live under its name.
SUITE = "spec-bench"


def _arg(args: Sequence[str], flag: str) -> str:
    return args[list(args).index(flag) + 1]


def _args(args: Sequence[str], flag: str) -> list[str]:
    """Every value of a repeatable flag."""
    return [args[index + 1] for index, item in enumerate(args) if item == flag]


def _write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(payload if isinstance(payload, str) else json.dumps(payload))


#: Fake measured throughput (tok/s at C1) per (arm, backend); AITER on costs 1%, C8/C32 scale it.
FAKE_THROUGHPUT = {
    ("baseline", "ROCM_ATTN"): 365.0,
    ("baseline", "TRITON_ATTN"): 375.0,
    ("baseline", "ROCM_AITER_UNIFIED_ATTN"): 377.0,
    ("spec", "TRITON_ATTN"): 947.0,
    ("spec", "ROCM_AITER_UNIFIED_ATTN"): 935.0,
    ("spec", "ROCM_ATTN"): 780.0,
}
FAKE_SCALE = {1: 1.0, 8: 5.0, 32: 15.0}
#: Content of every prompt file the fake gate-suite build writes (control subset included).
SUITE_FILE_TEXT = '{"id": 1}\n'
#: Report-only Qwen3 sampling exactly as bench_spec.build_gate_spec freezes it.
QWEN3_REPORT_ONLY = {
    "name": "qwen3_non_thinking_recommended",
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
}


class FakeRuntime:
    """Simulates every container/server effect and the outputs of the WP-C/WP-D scripts."""

    def __init__(
        self,
        *,
        free_gb: int = 380,
        foreign_on_call: Sequence[int] = (),
        foreign_after_windows: int = 0,
        foreign_gpus: Sequence[int] = (),
        fail_start: Sequence[tuple[str, str | None, bool]] = (),
    ):
        self.events: list[tuple[Any, ...]] = []
        self.commands: list[tuple[str, list[str]]] = []
        self.free = free_gb * docker_ops.GB
        self.foreign_on_call = set(foreign_on_call)
        self.foreign_after_windows = foreign_after_windows
        self.foreign_gpus = set(foreign_gpus)
        self.gpu_calls = 0
        self.port = 18100
        self.last_job: tuple[str, str] = ("", "")
        self.quality = {"gate_suite": 5.0, "control_subset": 5.1}
        self.verdicts = {"q": "reported", "c": "pass", "s": "pass"}
        # Live servers by port: (config, draft_dir); lets script fakes answer per backend/draft.
        self.live: dict[int, tuple[serving.ServerConfig, Path | None]] = {}
        # (role, attention_backend, aiter) combinations whose server exits during start-up.
        self.fail_start = set(fail_start)
        # Served control-subset AL of the round-tripped official draft (None: same as direct).
        self.roundtrip_al: float | None = None
        # Per-subcommand overrides merged into controls.py results.
        self.controls: dict[str, dict[str, Any]] = {}
        self.spec_al = 4.9
        self.forward_sim_acc_len = 4.0
        # Served AL of the untrained cold-start export (the controls' negative control).
        self.untrained_al = 1.01
        # Rows finalize keeps (the whole pool; prefixes up to this size are written).
        self.kept_rows = 600_000
        # Speculative-arm throughput multiplier per concurrency (e.g. C32 out of reach).
        self.spec_scale: dict[int, float] = {}
        # Failed requests the next N speculative timing windows report (HTTP 500 under load).
        self.spec_window_errors = 0
        # Decisions the next speed-compare calls return (then "pass").
        self.compare_decisions: list[str] = []
        self.jobs_by_role: list[orchestrator.ContainerJob] = []

    def gpu_check(self, identity: RunIdentity, gpus: Sequence[int]) -> docker_ops.GpuLoadReport:
        self.gpu_calls += 1
        foreign = self.gpu_calls in self.foreign_on_call or bool(self.foreign_gpus.intersection(gpus))
        if self.last_job[1] == "speed-window" and self.foreign_after_windows > 0:
            self.foreign_after_windows -= 1
            foreign = True
        self.last_job = ("", "")
        self.events.append(("gpu", tuple(gpus), not foreign))
        procs = [docker_ops.KfdProcess(999, "python3", {gpus[0]: docker_ops.GB})] if foreign else []
        return docker_ops.classify_gpu_load(procs, set(), {}, gpus=gpus)

    def disk_gate(self, path: Path, peak_bytes: int, *, phase: str, report_path: Path) -> docker_ops.DiskGateResult:
        self.events.append(("disk", phase, peak_bytes))
        return docker_ops.disk_gate(
            path, peak_bytes, phase=phase, report_path=report_path, usage=lambda _p: SimpleNamespace(free=self.free)
        )

    def allocate_ports(self, count: int) -> list[int]:
        ports = list(range(self.port, self.port + count))
        self.port += count
        return ports

    def launch_server(
        self,
        identity: RunIdentity,
        config: serving.ServerConfig,
        *,
        image: str,
        model_dir: Path,
        draft_dir: Path | None,
    ) -> serving.ServerHandle:
        self.events.append(("launch", config.role, config.gpu, config.served_name, config.mode, image, draft_dir))
        argv = serving.server_docker_argv(
            config,
            identity,
            image=image,
            render_gid=993,
            model_dir=model_dir,
            draft_dir=None if draft_dir is None else str(draft_dir),
        )
        assert config.port not in self.live, "two live servers on one port"
        self.live[config.port] = (config, draft_dir)
        return serving.ServerHandle(
            config=config,
            container=identity.container_name(config.role),
            container_id=f"cid-{config.role}",
            image=image,
            argv=tuple(argv),
            env=serving.server_env(config),
            draft_dir=None if draft_dir is None else str(draft_dir),
        )

    def wait_ready(self, identity: RunIdentity, handle: serving.ServerHandle) -> None:
        self.events.append(("ready", handle.config.role))
        cfg = handle.config
        if (cfg.role, cfg.attention_backend, cfg.use_aiter) in self.fail_start:
            raise docker_ops.ServerStartupError(f"{handle.container} exited (status=exited, exit=1)")

    def server_log(self, handle: serving.ServerHandle) -> str:
        return "INFO Using V2 Model Runner\n"

    def stop_server(self, identity: RunIdentity, handle: serving.ServerHandle, log_path: Path | None) -> None:
        self.events.append(("stop", handle.config.role))
        self.live.pop(handle.config.port, None)

    def cleanup(self, identity: RunIdentity) -> list[str]:
        self.events.append(("cleanup", identity.run_id))
        return []

    def jobs(self) -> list[tuple[str, str]]:
        return [(e[1], e[2]) for e in self.events if e[0] == "job"]

    def launches(self, role: str | None = None) -> list[tuple[Any, ...]]:
        return [e for e in self.events if e[0] == "launch" and (role is None or e[1] == role)]

    def run_job(self, identity: RunIdentity, job: orchestrator.ContainerJob) -> orchestrator.JobResult:
        script = Path(job.command[0]).name if job.command[0].endswith(".py") else "inline"
        args = list(job.command[1:])
        sub = args[0] if args and not args[0].startswith("-") else ""
        self.events.append(("job", script, sub, job.image, job.network))
        if job.gpus:
            self.events.append(("gpujob", job.role, tuple(job.gpus)))
        self.commands.append((script, args))
        self.jobs_by_role.append(job)
        self.last_job = (script, sub)
        # Tool containers run as the invoking user; only the forward-only control (GPU, TorchSpec) runs as root.
        assert job.run_as_user or job.gpus
        targets = [mount.container for mount in job.mounts]
        assert len(targets) == len(set(targets)), f"duplicate mount points in {job.role}: {targets}"
        assert all(os.path.isabs(mount.host) for mount in job.mounts)
        getattr(self, "_" + script.replace(".py", "").replace("-", "_"), lambda a, s: None)(args, sub)
        if script == "inline":  # snapshot_download of a public control
            target = Path(job.mounts[0].host)
            if target.name.startswith("community-"):
                config = {
                    "architectures": ["DFlash2DraftModel"],
                    "speculators_config": {"proposal_methods": [{"speculative_tokens": 8}]},
                }
            else:
                config = {"architectures": ["Qwen3DSparkModel"]}
            _write(target / "config.json", config)
        return orchestrator.JobResult(job.role, 0, (), None)

    def _server(self, args: list[str]) -> tuple[serving.ServerConfig, Path | None]:
        port = int(_arg(args, "--base-url").rsplit(":", 1)[1])
        return self.live[port]

    # -- script simulations ---------------------------------------------------
    def _gate_suite(self, args: list[str], sub: str) -> None:
        suite = _arg(args, "--suite") if "--suite" in args else "spec-bench"
        if sub == "fetch":
            name = "question.jsonl" if suite == "spec-bench" else "gsm8k.jsonl"
            _write(Path(_arg(args, "--out-dir")) / name, f'{{"turns": ["q"], "suite": "{suite}"}}\n')
        elif sub == "build":
            out = Path(_arg(args, "--out-dir"))
            for name in ("gate_suite.jsonl", "control_subset.jsonl", "speed_prompts.jsonl"):
                _write(out / name, SUITE_FILE_TEXT)
            _write(out / "gate_suite_manifest.json", {"suite": suite, "multi_turn": suite == "spec-bench"})

    def _gsm8k_eval(self, args: list[str], sub: str) -> None:
        if sub == "fetch":
            _write(Path(_arg(args, "--out-dir")) / "gsm8k_test.jsonl", '{"q": 1}\n')
        elif sub == "run":
            _write(Path(_arg(args, "--out")), '{"id": 1, "class": "correct"}\n')
        elif sub == "compare":
            _write(Path(_arg(args, "--out")), {"verdict": "pass"})

    def _prepare_pool(self, args: list[str], sub: str) -> None:
        out = Path(_arg(args, "--out-dir"))
        for name in ("pool.jsonl", "dev.jsonl"):
            _write(out / name, '{"id": "a"}\n')
        name = Path(_arg(args, "--source-manifest")).name
        manifest = yaml.safe_load(settings.source_manifest_path(name).read_text())
        sha, status = settings.source_manifest_facts(name)
        _write(
            out / "pool_manifest.json",
            {
                "schema": "qsd_dflash_pool_manifest_v1",
                "source_manifest": {
                    "name": manifest["name"],
                    "algorithm": manifest["algorithm"],
                    "status": status,
                    "sha256": sha,
                },
                "settings": {
                    "seed": int(_arg(args, "--seed")),
                    "pool_size_requested": int(_arg(args, "--pool-size")),
                    "dev_size_requested": int(_arg(args, "--dev-size")),
                },
                "decontamination": {"mode": manifest["decontamination"]["mode"]},
                "gate_index": {
                    "sha256": "0" * 64,
                    "files": {
                        f"{Path(index).name}/{path.name}": _sha(path)
                        for index in _args(args, "--gate-suite-index")
                        for path in sorted(Path(index).glob("*.jsonl"))
                    },
                },
                "rows": int(_arg(args, "--pool-size")),
            },
        )

    def _finalize_parquet(self, args: list[str], sub: str) -> None:
        out = Path(_arg(args, "--out-dir"))
        prefixes = {}
        for size in _arg(args, "--prefix-sizes").split(",") if "--prefix-sizes" in args else ():
            if int(size) <= self.kept_rows:
                name = f"train_p{size}_abcdef012345.parquet"
                _write(out / name, f"parquet {size}")
                prefixes[size] = {"status": "written", "file": name, "rows": int(size), "sha256": _sha(out / name)}
            else:
                prefixes[size] = {"status": "unavailable", "kept_rows": self.kept_rows, "needed": int(size)}
        whole = None
        if "--whole-pool" in args:
            name = f"train_p{self.kept_rows}_fedcba543210.parquet"
            _write(out / name, f"parquet {self.kept_rows}")
            prefixes[str(self.kept_rows)] = {
                "status": "written",
                "file": name,
                "rows": self.kept_rows,
                "sha256": _sha(out / name),
            }
            whole = {"status": "written", "rows": self.kept_rows, "prefix": str(self.kept_rows)}
        _write(out / "dev_0123456789ab.parquet", "dev parquet")
        dev = {"file": "dev_0123456789ab.parquet", "rows": 512, "sha256": _sha(out / "dev_0123456789ab.parquet")}
        _write(out / "data_manifest.json", {"status": "ok", "prefixes": prefixes, "whole_pool": whole, "dev_file": dev})

    def _bench_spec(self, args: list[str], sub: str) -> None:
        out = Path(_arg(args, "--out"))
        if sub == "quality":
            prompts = Path(_arg(args, "--prompts"))
            stem = prompts.stem
            al = self.quality.get(stem, 4.0)
            _, draft = self._server(args)
            if self.roundtrip_al is not None and draft is not None and "roundtrip" in str(draft):
                al = self.roundtrip_al
            if draft is not None and "untrained_export" in str(draft):
                al = self.untrained_al
            sampling = {
                "temperature": float(_arg(args, "--temperature")),
                "top_p": float(_arg(args, "--top-p")) if "--top-p" in args else 1.0,
                "top_k": int(_arg(args, "--top-k")) if "--top-k" in args else -1,
                "min_p": float(_arg(args, "--min-p")) if "--min-p" in args else 0.0,
            }
            acc0 = min(1.0, (al - 1.0) / 3.0)
            _write(
                out,
                {
                    "schema": "dflash_family_quality_v1",
                    "macro": {"al": al, "tasks": ["gsm8k"], "bootstrap": {"macro_ci": [al - 0.005, al + 0.005]}},
                    "tasks": {"gsm8k": {"pooled_al": al, "per_position": [acc0, acc0 / 2], "rows": 1}},
                    "prompts": {"path": str(prompts), "sha256": _sha(prompts), "rows": 1},
                    "sampling": sampling,
                    "errors": 0,
                    "valid": True,
                    "violations": [],
                },
            )
            if "--responses-out" in args:
                _write(Path(_arg(args, "--responses-out")), '{"row_id": "a", "text": "x"}\n{"row_id": "b"}\n')
        elif sub == "speed-window":
            config, _ = self._server(args)
            arm, level = _arg(args, "--arm"), int(_arg(args, "--concurrency"))
            base = FAKE_THROUGHPUT.get((arm, config.attention_backend or "ROCM_ATTN"), 300.0)
            tput = base * FAKE_SCALE.get(level, 1.0) * (0.99 if config.use_aiter else 1.0)
            if arm == "spec":
                tput *= self.spec_scale.get(level, 1.0)
            errors = 0
            if arm == "spec" and self.spec_window_errors > 0 and "cal-" not in _arg(args, "--label"):
                self.spec_window_errors -= 1
                errors = 1
            _write(
                out,
                {
                    "schema": "dflash_family_speed_window_v1",
                    "valid": not errors,
                    "violations": ["1 request(s) failed (HTTP error, timeout, abort, empty response)"]
                    if errors
                    else [],
                    "throughput_tokens_per_second": tput,
                    "al": self.spec_al if arm == "spec" else None,
                    "median_tpot": 1.0 / tput,
                    "requests": [{"row_id": "a", "error": "HTTP 500: draft kernel assertion"}] if errors else [],
                },
            )
        elif sub == "freeze-spec":
            assert not out.exists()
            _write(
                out,
                {
                    "schema": "dflash_family_gate_spec_v1",
                    "method": _arg(args, "--method"),
                    "control_al_reference": (
                        float(_arg(args, "--control-al-reference")) if "--control-al-reference" in args else None
                    ),
                    "serving": json.loads(Path(_arg(args, "--serving-json")).read_text()),
                    "suite": {
                        "name": json.loads(Path(_arg(args, "--suite-manifest")).read_text())["suite"],
                        "multi_turn": json.loads(Path(_arg(args, "--suite-manifest")).read_text())["multi_turn"],
                        "manifest_sha256": _sha(Path(_arg(args, "--suite-manifest"))),
                    },
                    "sampling": {
                        "gate": {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0},
                        "report_only": [dict(QWEN3_REPORT_ONLY)],
                    },
                },
            )
        elif sub == "aggregate":
            c_items = {"transport_errors": {"status": "pass"}, "divergence": {"status": "pass"}}
            _write(
                out,
                {
                    "overall": dict(self.verdicts),
                    "q": {"status": self.verdicts["q"]},
                    "c": {"status": self.verdicts["c"], "items": c_items},
                    "s": {},
                },
            )
        else:
            decision = self.compare_decisions.pop(0) if sub == "speed-compare" and self.compare_decisions else "pass"
            _write(out, {"valid": True, "status": "pass", "decision": decision})

    def _controls(self, args: list[str], sub: str) -> None:
        out = Path(_arg(args, "--out"))
        result: dict[str, Any] = {"status": "pass", "problems": []}
        if sub == "init-checkpoint":
            iteration = Path(_arg(args, "--output")) / "iter_0000001"
            _write(iteration / "meta.json", {"global_step": 0})
            result.update({"tensors": 63, "parameters": 1_004_177_409, "seed": int(_arg(args, "--seed"))})
        elif sub == "torchspec-import":
            _write(Path(_arg(args, "--output")) / "iter_0000001" / "meta.json", {"global_step": 0})
            result.update({"matched": 63, "model_keys": 63, "fresh_init": [], "ignored": ["lm_head.weight"]})
        elif sub == "compare-weights":
            result.update({"compared": 63, "equal": 63, "dropped": ["lm_head.weight"], "different": []})
        elif sub == "probe-request":
            config, _ = self._server(args)
            assert int(_arg(args, "--num-spec-tokens")) == config.speculative.num_speculative_tokens  # type: ignore[union-attr]
            result.update({"al": 1.1, "completion_tokens": 64})
        elif sub == "forward-eval":
            config = yaml.safe_load(Path(_arg(args, "--config")).read_text())
            assert config["model"]["initial_draft_model_path"].endswith("model.safetensors")
            result["eval"] = {"simulated_acc_len": self.forward_sim_acc_len, "avg_loss": 1.0, "acc": [0.9] * 7}
        result.update(self.controls.get(sub, {}))
        _write(out, result)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FakeTrainBackend:
    """A lineage stage on disk, without TorchSpec: a draft JSON, a rendered YAML, one checkpoint and its records."""

    def __init__(
        self, *, yaml_overrides: Mapping[str, Mapping[str, Any]] | None = None, train_verdict: str = "pass"
    ) -> None:
        self.yaml_overrides = yaml_overrides or {}
        self.train_verdict = train_verdict
        self.calls: list[str] = []

    def _stage(self, ctx: orchestrator.RunContext) -> orchestrator.TrainOutcome:
        resolved = ctx.resolved
        root = resolved.paths.lineage_root(LINEAGE_ID)
        stage = root / "stages" / DFLASH_STAGE_NAME
        (stage / "train" / "checkpoints" / "iter_0000125" / "model").mkdir(parents=True, exist_ok=True)
        _write(root / "lineage.json", {"schema": "qsd_dflash_lineage_v1", "lineage_id": LINEAGE_ID})
        _write(stage / "draft_config.json", {"block_size": 7})
        data = orchestrator.locate_data(ctx)
        rendered: dict[str, Any] = {
            "model": {"initial_draft_model_path": None, "draft_model_config": str(stage / "draft_config.json")},
            "dataset": {
                "train_data_path": str(data.train_parquet) if data else None,
                "eval_data_path": str(data.dev_parquet) if data else None,
            },
            "training": {"load_path": None},
            "inference": {"aux_hidden_states_layers": [1, 9, 17, 25, 33]},
        }
        for section, values in self.yaml_overrides.items():
            rendered[section].update(values)
        _write(stage / "torchspec.yaml", yaml.safe_dump(rendered))
        verdict = {"verdict": self.train_verdict, "failures": [], "file": "train_verdict.json"}
        _write(
            stage / "stage.json",
            {
                "schema": "qsd_dflash_stage_v1",
                "lineage_id": LINEAGE_ID,
                "method": resolved.method,
                "status": "completed",
                "train_verdict": verdict,
            },
        )
        _write(stage / "train_verdict.json", {"schema": "qsd_dflash_train_verdict_v1", "verdict": self.train_verdict})
        return orchestrator.TrainOutcome(
            lineage_id=LINEAGE_ID,
            stage_dir=stage,
            final_checkpoint=stage / "train" / "checkpoints" / "iter_0000125",
            checkpoint_sha256="c" * 64,
            draft_config=stage / "draft_config.json",
            draft_config_sha256="d" * 64,
            train_config=stage / "torchspec.yaml",
            train_config_sha256="e" * 64,
            aux_layers=(1, 9, 17, 25, 33),
            details={"train_verdict": verdict},
        )

    def run_stage(self, ctx: orchestrator.RunContext) -> orchestrator.TrainOutcome:
        self.calls.append("run")
        return self._stage(ctx)

    def locate_stage(self, ctx: orchestrator.RunContext) -> orchestrator.TrainOutcome:
        self.calls.append("locate")
        return self._stage(ctx)


def _simulate_export(runtime: FakeRuntime) -> None:
    def export(args: list[str], sub: str) -> None:
        root = Path(_arg(args, "--exports-root"))
        target = root / "0123456789abcdef"
        checkpoint = Path(_arg(args, "--checkpoint"))
        source = {"iter_dir": str(checkpoint), "model_tree_sha256": orchestrator.export_model_tree_sha256(checkpoint)}
        _write(target / "export_manifest.json", {"content_sha256": "a" * 64, "source_checkpoint": source})
        _write(target / "config.json", {"model_type": "qwen3"})
        _write(Path(_arg(args, "--result-json")), {"export_dir": str(target), "content_sha256": "a" * 64})

    runtime._export_draft = export  # type: ignore[attr-defined]


def _run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *overrides: str,
    runtime: FakeRuntime | None = None,
    backend: Any = None,
    method: str = "dflash2",
    big: bool = False,
) -> tuple[dict[str, Any], FakeRuntime, Any, Any]:
    resolved = _resolve(tmp_path, monkeypatch, *overrides, method=method, big=big)
    runtime = runtime or FakeRuntime()
    _simulate_export(runtime)
    backend = backend or FakeTrainBackend()
    report = orchestrator.run(
        resolved,
        runtime=runtime,
        train_backend=backend,
        setup_manifest=_setup_manifest(resolved, tmp_path),
        run_id=RUN_ID,
        user=USER,
    )
    return report, runtime, backend, resolved


#: The packaged frozen mixture each method's recipe names, and the C32 speedup its calibration shows at 0.3x speed.
FROZEN_MANIFEST_FILE = {"dspark": "dspark_open_perfectblend.yaml", "dflash2": "dflash2_mixture_v1.yaml"}
C32_UNREACHABLE_SPEEDUP = {"dspark": 0.75, "dflash2": 0.6921}
#: A draft-shaping recipe override per method (it changes the draft identity, not the data).
RECIPE_TUNABLE = {"dspark": "dspark.markov_rank=128", "dflash2": "dflash2.selector_rank=128"}

#: Every phase in pipeline order; DFlash2 freezes its Gate Spec only after the controls passed.
ALL_PHASES = "execution.phases=" + ",".join(orchestrator.PHASES)


def _seed_backends(resolved: Any, **arms: tuple[str, bool]) -> Path:
    """A hand-written ``gate/serving_backends.json`` (recorded as ``manual``): no calibration windows."""
    choice = {"baseline": ("ROCM_AITER_UNIFIED_ATTN", False), "spec": ("TRITON_ATTN", False), **arms}
    path = resolved.paths.gate_dir / "serving_backends.json"
    _write(path, {arm: {"attention_backend": backend, "aiter": aiter} for arm, (backend, aiter) in choice.items()})
    return path


# --------------------------------------------------------------------------- orchestrator: sequencing


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_full_run_sequences_every_phase_with_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    report, runtime, backend, resolved = _run(tmp_path, monkeypatch, ALL_PHASES, method=method)
    events = runtime.events

    # Q is reported (no pass/fail on AL): the run is evaluated.
    assert report["status"] == "evaluated" and report["phases_completed"] == list(orchestrator.PHASES)
    assert backend.calls == ["run"]
    # Disk gate and external GPU check precede every GPU phase; all 8 GPUs for data and train.
    disk_phases = [e[1] for e in events if e[0] == "disk"]
    assert disk_phases == ["data", "controls", "gate", "train", "export", "eval"]
    first_launch = next(i for i, e in enumerate(events) if e[0] == "launch")
    assert ("gpu", tuple(range(8)), True) in events[:first_launch]
    gen = [e for e in events if e[0] == "launch" and e[1].startswith("gen")]
    assert [(e[1], e[2]) for e in gen] == [(f"gen{i}", i) for i in range(8)]
    assert {e[3] for e in gen} == {f"qsd-{RUN_ID}-gen"} and {e[5] for e in gen} == {"sha256:base"}
    # Every launched server was stopped, and this run's containers were cleaned up at the end.
    assert sorted(e[1] for e in events if e[0] == "launch") == sorted(e[1] for e in events if e[0] == "stop")
    assert events[-1] == ("cleanup", RUN_ID)

    jobs = runtime.jobs()
    assert jobs.index(("prepare_pool.py", "")) < jobs.index(("generate_onpolicy.py", ""))
    assert jobs.index(("finalize_parquet.py", "")) < jobs.index(("controls.py", "init-checkpoint"))
    gate_control = "forward-eval" if method == "dspark" else "gpu-gate"
    assert jobs.index(("controls.py", gate_control)) < jobs.index(("bench_spec.py", "freeze-spec"))
    assert jobs.index(("export_draft.py", "")) < jobs.index(("validate_export.py", ""))
    assert jobs[-1] == ("bench_spec.py", "aggregate")
    images = {(e[1], e[3]) for e in events if e[0] == "job"}
    assert ("export_draft.py", "sha256:derived") in images and ("generate_onpolicy.py", "sha256:base") in images

    # DSpark freezes the official control's control-subset AL (re-measured every session), DFlash2 nothing;
    # their controls are served from controls/.
    ctrl = [e for e in events if e[0] == "launch" and e[1] == "ctrl"]
    assert ctrl and all(str(e[6]).startswith(str(resolved.paths.controls_dir)) for e in ctrl)
    gate_spec = json.loads((resolved.paths.gate_dir / "gate_spec.json").read_text())
    assert gate_spec["control_al_reference"] == (5.1 if method == "dspark" else None)
    assert "thresholds" not in gate_spec and gate_spec["suite"]["name"] == "spec-bench"
    assert (resolved.paths.gate_dir / "gate_spec.sha256").read_text().split()[0] == _sha(
        resolved.paths.gate_dir / "gate_spec.json"
    )

    # Full speed pass: A/A pairs then ABBA rounds at C1, C8 and C32, then the report-only Qwen3
    # recommended-sampling C1 windows (same protocol, never a gate).
    windows = [w["label"] for w in report["windows"]]
    ro = "ro-qwen3_non_thinking_recommended"
    assert windows[:6] == [
        "speed-aa-first-c1-r0-baseline",
        "speed-aa-second-c1-r0-baseline",
        "speed-aa-first-c1-r1-baseline",
        "speed-aa-second-c1-r1-baseline",
        "speed-abba-c1-r0-baseline",
        "speed-abba-c1-r0-spec",
    ]
    assert {f"speed-abba-c{level}-r0-spec" for level in (1, 8, 32)} <= set(windows)
    assert windows[-2:] == [f"{ro}-abba-c1-r2-baseline", f"{ro}-abba-c1-r2-spec"]
    labels = [c["label"] for c in report["gpu_checks"]]
    assert labels[-4:] == [
        f"{ro}-abba-c1-r2-baseline:before",
        f"{ro}-abba-c1-r2-baseline:after",
        f"{ro}-abba-c1-r2-spec:before",
        f"{ro}-abba-c1-r2-spec:after",
    ]
    diagnostic = [e for e in events if e[0] == "launch" and e[4] == "diagnostic"]
    assert {e[1] for e in diagnostic} == {"spec", "ctrl"}  # never a baseline
    # The export is first loaded eager (probe), then in graph mode for every measured pass
    # (DSpark's calibration candidates serve the official control, DFlash2's the untrained export).
    stage_export = Path(report["export"]["dir"]).name
    spec_servers = [s for s in report["servers"] if s["role"] == "spec"]
    if method == "dspark":
        spec_servers = [
            s for s in spec_servers if not Path(s["speculative_config"]["model"]).name.startswith("official")
        ]
    # Each draft is served from its own host path (the untrained control export and the stage export share a name).
    assert {Path(s["speculative_config"]["model"]).name for s in spec_servers} == {stage_export}
    assert all(Path(s["speculative_config"]["model"]).is_absolute() for s in spec_servers)
    if method == "dspark":
        assert spec_servers[0]["eager"] is True and not any(s["eager"] for s in spec_servers[1:])
    else:
        # The calibration candidates (timing) share the untrained export's path; the eager probe is the one
        # diagnostic server that is not graph-captured.
        assert [s["eager"] for s in spec_servers if s["mode"] == "diagnostic"][0] is True
        assert sum(s["eager"] for s in spec_servers) == 1
    assert report["eager_probe"] == {"valid": True, "al": 5.1}
    # The eval measures its AL on the gate suite, archives the per-request records, and feeds the
    # report-only AL and C1 speedup to aggregate.
    quality = next(
        a for s, a in runtime.commands if s == "bench_spec.py" and a[0] == "quality" and "quality" in _arg(a, "--label")
    )
    assert Path(_arg(quality, "--prompts")).name == "gate_suite.jsonl" and "--limit" not in quality
    # Spec-Bench is multi-turn: the full-suite AL passes run every turn; no other pass does.
    multi = [_arg(a, "--label") for s, a in runtime.commands if s == "bench_spec.py" and "--multi-turn" in a]
    assert sorted(multi) == sorted(["quality", f"report_only_{QWEN3_REPORT_ONLY['name']}_al"])
    assert [a for s, a in runtime.commands if s == "gsm8k_eval.py" and "--samples" in a]  # report-only T=1 GSM8K
    assert _arg(quality, "--responses-out").endswith("quality.responses.jsonl")
    archived = {Path(a["path"]).name for a in report["archives"]}
    assert {"quality.responses.jsonl", f"report_only_{QWEN3_REPORT_ONLY['name']}_al.responses.jsonl"} <= archived
    report_only_al = next(
        a
        for s, a in runtime.commands
        if s == "bench_spec.py" and a[0] == "quality" and "report_only" in _arg(a, "--label")
    )
    assert [_arg(report_only_al, flag) for flag in ("--temperature", "--top-p", "--top-k", "--min-p")] == [
        "0.7",
        "0.8",
        "20",
        "0.0",
    ]
    aggregate = next(a for s, a in runtime.commands if s == "bench_spec.py" and a[0] == "aggregate")
    extra = aggregate[aggregate.index("--report-only") + 1 : aggregate.index("--out")]
    assert [item.split("=", 1)[0] for item in extra] == [
        "qwen3_non_thinking_recommended_al",
        "gsm8k_t1",
        "qwen3_non_thinking_recommended_c1_speedup",
    ]
    assert report["controls"]["status"] == "pass"
    assert "al_official" not in report["controls"]
    assert report["controls"].get("al_reference") == (5.1 if method == "dspark" else None)

    # Report: schema, pins, hashes, verdicts; also written into the stage directory.
    stage_report = resolved.paths.lineage_root(LINEAGE_ID) / "stages" / DFLASH_STAGE_NAME / "report.json"
    on_disk = json.loads(stage_report.read_text())
    assert on_disk["schema"] == "dflash_family_report_v1" and "profile" not in on_disk
    assert on_disk["pins"]["torchspec_commit"] == pins.TORCHSPEC_COMMIT
    assert on_disk["pins"]["vllm_base_digest"] == pins.VLLM_BASE_DIGEST
    assert on_disk["data"]["train_rows"] == 600_000 and len(on_disk["data"]["train_sha256"]) == 64
    assert on_disk["training"]["checkpoint_sha256"] == "c" * 64 and on_disk["export"]["content_sha256"] == "a" * 64
    assert on_disk["gate_spec"]["sha256"] == _sha(resolved.paths.gate_dir / "gate_spec.json")
    assert on_disk["gates"]["quality"]["verdict"] == "reported" and on_disk["gates"]["correctness"]["verdict"] == "pass"
    assert on_disk["gate_spec"]["suite"] == "spec-bench" and "q_threshold" not in on_disk["gate_spec"]
    assert on_disk["pins"]["eval_suites"] == {"spec-bench": pins.SPEC_BENCH_COMMIT, "deepspec": pins.DEEPSPEC_COMMIT}
    assert "eval_sessions" not in on_disk
    run_report = resolved.paths.method_root / "runs" / RUN_ID / "report.json"
    assert json.loads(run_report.read_text())["run_id"] == RUN_ID
    assert str(tmp_path) not in json.dumps(on_disk["resolved"])


def test_phases_are_selectable_and_frozen_artifacts_reused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    phases = "execution.phases=data,controls,gate"
    report, runtime, backend, resolved = _run(tmp_path, monkeypatch, phases)
    assert report["status"] == "completed" and report["phases_completed"] == ["data", "controls", "gate"]
    assert backend.calls == []
    assert not (resolved.paths.method_root / "lineages").exists()

    # A second run reuses the frozen pool, controls and Gate Spec: no servers, no regeneration, no refreeze.
    report, runtime, _, _ = _run(tmp_path, monkeypatch, phases)
    assert [e for e in runtime.events if e[0] == "launch"] == []
    assert ("generate_onpolicy.py", "") not in runtime.jobs() and ("bench_spec.py", "freeze-spec") not in runtime.jobs()
    assert not [job for job in runtime.jobs() if job[0] == "controls.py"]
    assert report["data"]["train_rows"] == 600_000 and report["controls"]["status"] == "pass"


def test_eval_only_run_on_an_existing_lineage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate,train,export")
    report, runtime, backend, _ = _run(
        tmp_path,
        monkeypatch,
        "execution.phases=eval,report",
        f"execution.run_dir={_lineage_dir(tmp_path)}",
    )
    assert backend.calls == ["locate"] and report["gates"]["speed"]["verdict"] == "pass"
    assert ("export_draft.py", "") not in runtime.jobs()


def test_busy_preferred_gpu_moves_the_whole_eval_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate,train,export")
    runtime = FakeRuntime(foreign_gpus=[0])
    report, runtime, _, _ = _run(
        tmp_path,
        monkeypatch,
        "execution.phases=eval,report",
        f"execution.run_dir={_lineage_dir(tmp_path)}",
        runtime=runtime,
    )
    launches = [e for e in runtime.events if e[0] == "launch"]
    assert report["eval_gpu"] == 1 and launches and {e[2] for e in launches} == {1}
    # Every window is checked on the session GPU only.
    assert all(c["checked_gpus"] == [1] for c in report["gpu_checks"] if c["label"].startswith("speed-"))


def test_external_gpu_load_stops_before_any_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = FakeRuntime(foreign_on_call=[1])
    with pytest.raises(orchestrator.OrchestratorError, match="external GPU load.*nothing was killed"):
        _run(tmp_path, monkeypatch, runtime=runtime)
    assert [e for e in runtime.events if e[0] == "launch"] == []
    resolved = _resolve(
        tmp_path,
        monkeypatch,
    )
    report = json.loads((resolved.paths.method_root / "runs" / RUN_ID / "report.json").read_text())
    assert report["status"] == "failed" and "OrchestratorError" in report["error"]
    assert runtime.events[-1] == ("cleanup", RUN_ID)


def test_disk_gate_failure_is_fail_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = FakeRuntime(free_gb=210)
    with pytest.raises(docker_ops.DiskGateError, match="disk gate failed before phase 'data'"):
        _run(tmp_path, monkeypatch, runtime=runtime)
    assert [e for e in runtime.events if e[0] in ("launch", "gpu")] == []


def test_foreign_load_during_a_timing_window_discards_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _seed_backends(
        _resolve(
            tmp_path,
            monkeypatch,
        )
    )  # no calibration windows
    runtime = FakeRuntime(foreign_after_windows=1)
    report, runtime, _, resolved = _run(tmp_path, monkeypatch, ALL_PHASES, runtime=runtime)
    windows = [(w["label"], w["attempt"], w["valid"]) for w in report["windows"]]
    assert windows[:3] == [
        ("speed-aa-first-c1-r0-baseline", 1, False),
        ("speed-aa-first-c1-r0-baseline", 2, True),
        ("speed-aa-second-c1-r0-baseline", 1, True),
    ]
    assert "external GPU load during the window" in report["windows"][0]["reasons"][0]
    eval_dir = resolved.paths.method_root / "runs" / RUN_ID / "eval"
    assert (eval_dir / "speed-aa-first-c1-r0-baseline.discarded-1.json").is_file()


def test_calibrated_backends_are_frozen_and_used_by_control_and_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = _resolve(
        tmp_path,
        monkeypatch,
    )
    _write(
        resolved.paths.gate_dir / "serving_backends.json",
        {
            "baseline": {"attention_backend": "ROCM_ATTN", "aiter": False},
            "spec": {"attention_backend": "ROCM_AITER_UNIFIED_ATTN", "aiter": True},
        },
    )
    report, runtime, _, _ = _run(tmp_path, monkeypatch, ALL_PHASES)
    spec = json.loads((resolved.paths.gate_dir / "gate_spec.json").read_text())
    assert spec["serving"]["target_backends"]["calibrated"] is True
    assert spec["serving"]["target_backends"]["source"] == "manual"  # hand-written: no calibration ran
    assert not [a for s, a in runtime.commands if s == "bench_spec.py" and "cal-" in " ".join(a)]
    by_role: dict[str, set[tuple[Any, Any]]] = {}
    for server in report["servers"]:
        by_role.setdefault(server["role"], set()).add((server["attention_backend"], server["vllm_rocm_use_aiter"]))
    assert by_role["ctrl"] == {("ROCM_AITER_UNIFIED_ATTN", True)}  # AL_official measured as frozen
    assert by_role["spec"] == {("ROCM_AITER_UNIFIED_ATTN", True)}
    assert by_role["base"] == {("ROCM_ATTN", False)}
    gens = [backends for role, backends in by_role.items() if role.startswith("gen")]
    assert len(gens) == 8 and all(backends == {(None, False)} for backends in gens)  # generation: vLLM default
    with pytest.raises(orchestrator.OrchestratorError, match="unknown baseline attention backend"):
        (resolved.paths.gate_dir / "serving_backends.json").write_text(
            json.dumps({"baseline": {"attention_backend": "FLASH"}, "spec": {"attention_backend": None}})
        )
        orchestrator.serving_backends(resolved.paths.gate_dir)


def test_tampered_gate_spec_or_suite_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, _, resolved = _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate")
    spec = resolved.paths.gate_dir / "gate_spec.json"
    original = spec.read_text()
    spec.write_text(json.dumps({**json.loads(original), "control_al_reference": 3.0}))
    with pytest.raises(orchestrator.OrchestratorError, match="changed after it was frozen"):
        _run(tmp_path, monkeypatch, "execution.phases=gate")
    spec.write_text(original)
    (resolved.paths.gate_dir / "gate_suite_manifest.json").write_text('{"suite": "rebuilt"}')
    with pytest.raises(orchestrator.OrchestratorError, match="not the gate suite the Gate Spec froze"):
        _run(tmp_path, monkeypatch, "execution.phases=gate")


def test_report_only_run_never_clobbers_the_stage_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, _, resolved = _run(tmp_path, monkeypatch, ALL_PHASES)
    stage_report = resolved.paths.lineage_root(LINEAGE_ID) / "stages" / DFLASH_STAGE_NAME / "report.json"
    before = stage_report.read_text()
    report, _, _, _ = _run(
        tmp_path, monkeypatch, "execution.phases=report", f"execution.run_dir={_lineage_dir(tmp_path)}"
    )
    assert report["status"] == "completed" and report["gates"] == {}
    assert stage_report.read_text() == before


class _Parsed(BaseException):
    """Raised by the patched ``parse_args`` once a script accepted its argv."""


def _parse_script_argv(script: str, argv: list[str], monkeypatch: pytest.MonkeyPatch) -> argparse.Namespace:
    """Run ``argv`` through the real parser of a packaged script (``main`` stops right after parsing)."""
    path = setup_env.find_assets() / "dflash_family" / "common" / "scripts" / script
    name = f"qsd_contract_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # keep __pycache__ out of the packaged assets tree
    spec.loader.exec_module(module)
    original = argparse.ArgumentParser.parse_args

    def capture(self: argparse.ArgumentParser, args: Any = None, namespace: Any = None) -> Any:
        raise _Parsed(original(self, args, namespace))

    with monkeypatch.context() as patch:
        patch.setattr(argparse.ArgumentParser, "parse_args", capture)
        try:
            module.main(argv)
        except _Parsed as parsed:
            return parsed.args[0]  # type: ignore[no-any-return]
    raise AssertionError(f"{script}.main never parsed its arguments")


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_every_generated_script_argv_parses_with_the_real_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """The orchestrator only ever emits argv the WP-C/WP-D scripts accept (no stale or invented flags)."""
    report, runtime, _, resolved = _run(tmp_path, monkeypatch, ALL_PHASES, method=method)
    assert report["phases_completed"] == list(orchestrator.PHASES)
    seen = set()
    for script, args in runtime.commands:
        if script == "inline":
            continue
        namespace = _parse_script_argv(script, args, monkeypatch)
        seen.add((script, getattr(namespace, "command", None) or getattr(namespace, "cmd", None) or ""))
    assert {s for s, _ in seen} == {
        "gate_suite.py",
        "prepare_pool.py",
        "generate_onpolicy.py",
        "finalize_parquet.py",
        "gsm8k_eval.py",
        "bench_spec.py",
        "export_draft.py",
        "validate_export.py",
        "controls.py",
    }
    expected_controls = {"init-checkpoint", "probe-request", "gpu-gate"}
    if method == "dspark":
        expected_controls |= {"torchspec-import", "compare-weights", "forward-eval"}
    assert {sub for script, sub in seen if script == "controls.py"} == expected_controls
    launches = [e for e in runtime.events if e[0] == "launch"]
    official = [e for e in launches if e[1] == "ctrl" and "official" in str(e[6])]
    if method == "dflash2":
        # No official control, no session re-measure.
        assert not official
        spec = json.loads((resolved.paths.gate_dir / "gate_spec.json").read_text())
        assert spec["control_al_reference"] is None
        speculative = _spec_config_of(resolved)
        assert speculative["method"] == "dflash" and speculative["num_speculative_tokens"] == 7
    else:
        assert official


def _spec_config_of(resolved: Any) -> dict[str, Any]:
    """The ``--speculative-config`` of the first ``spec`` server recorded in the run report."""
    run_report = json.loads((resolved.paths.method_root / "runs" / RUN_ID / "report.json").read_text())
    spec = next(server for server in run_report["servers"] if server["role"] == "spec")
    return dict(spec["speculative_config"])


# --------------------------------------------------------------------------- orchestrator: default stage backend

_QWEN3_4B_CONFIG = {
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2560,
    "initializer_range": 0.02,
    "intermediate_size": 9728,
    "max_position_embeddings": 40960,
    "max_window_layers": 36,
    "model_type": "qwen3",
    "num_attention_heads": 32,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "sliding_window": None,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 151936,
}
_LAYER_TENSORS = (
    "input_layernorm.weight",
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "post_attention_layernorm.weight",
    "self_attn.k_norm.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
)


def _write_qwen3_4b_metadata(root: Path) -> None:
    """A metadata-only BF16 Qwen3-4B snapshot: config, safetensors index (tied, no lm_head) and token ids."""
    weights = {
        f"model.layers.{i}.{name}": "model-00001-of-00003.safetensors" for i in range(36) for name in _LAYER_TENSORS
    }
    weights["model.embed_tokens.weight"] = "model-00001-of-00003.safetensors"
    weights["model.norm.weight"] = "model-00003-of-00003.safetensors"
    (root / "config.json").write_text(json.dumps(_QWEN3_4B_CONFIG))
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weights}))
    added = {str(i): {"content": f"<special_{i}>", "special": True} for i in range(151643, 151669)}
    (root / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": added}))
    (root / "vocab.json").write_text(json.dumps({"!": 0, "a": 151642}))


def _write_qwen3_8_27b_metadata(root: Path) -> None:
    """A metadata-only Qwen3.8-27B snapshot: nested text_config, language_model-prefixed index, token ids."""
    root.mkdir(parents=True, exist_ok=True)
    text = {
        "head_dim": 256,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "max_position_embeddings": 262144,
        "num_attention_heads": 24,
        "num_hidden_layers": 64,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "vocab_size": 248320,
    }
    config = {"architectures": ["Qwen3_5ForConditionalGeneration"], "model_type": "qwen3_5", "text_config": text}
    weights = {f"model.language_model.layers.{i}.mlp.up_proj.weight": "shard-1" for i in range(64)}
    weights |= {
        "model.language_model.embed_tokens.weight": "shard-1",
        "model.language_model.norm.weight": "shard-2",
        "lm_head.weight": "shard-2",
    }
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weights}))
    added = {str(i): {"content": f"<special_{i}>", "special": True} for i in range(248044, 248077)}
    (root / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": added}))
    (root / "vocab.json").write_text(json.dumps({"!": 0, "a": 248000}))


def _resolve_qwen3_8_27b(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *overrides: str, recipe: str = "dspark_qwen3_8_27b_tulu3"
) -> Any:
    model = tmp_path / "models" / "Qwen3.8-27B"
    _write_qwen3_8_27b_metadata(model)
    monkeypatch.setenv(pins.CACHE_DIR_ENV, str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EAGLE3_CACHE", raising=False)
    cfg = load_config(
        f"recipes/{recipe}.yaml",
        [f"model.target_model_path={model}", f"training.output_dir={tmp_path / 'run'}", *overrides],
    )
    return settings.resolve(cfg)


def test_qwen3_8_27b_whole_pool_data_controls_and_fixed_gate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve_qwen3_8_27b(tmp_path, monkeypatch, "execution.phases=data,controls,gate")
    assert resolved.exact_pool and resolved.stage.train_rows == resolved.data.pool_size == 852_398
    runtime = FakeRuntime()
    runtime.kept_rows = 840_000
    _simulate_export(runtime)
    report = orchestrator.run(
        resolved,
        runtime=runtime,
        train_backend=FakeTrainBackend(),
        setup_manifest=_setup_manifest(resolved, tmp_path),
        run_id=RUN_ID,
        user=USER,
    )
    assert report["status"] == "completed"

    # Data: the whole pool is ranked, every rank regenerated with Qwen3.8's sampling, finalized whole.
    commands = dict(runtime.commands)
    pool_args, gen_args, final_args = (
        commands[name] for name in ("prepare_pool.py", "generate_onpolicy.py", "finalize_parquet.py")
    )
    assert "--whole-pool" in pool_args and _arg(pool_args, "--pool-size") == "852398"
    assert _arg(gen_args, "--end") == "852398" and _arg(gen_args, "--presence-penalty") == "1.5"
    assert "--whole-pool" in final_args and "--prefix-sizes" not in final_args
    # Every vLLM server (generation, calibration, probes) loads the language model only, no vision tower.
    roles = {server["role"] for server in report["servers"]}
    assert {"gen0", "base", "spec", "ctrl"} <= roles
    assert all("--language-model-only" in server["argv"] for server in report["servers"])
    (gate_job,) = [job for job in runtime.jobs_by_role if job.role == "ctrl-gpugate"]
    gate_args = list(gate_job.command)
    assert _arg(gate_args, "--embedding-key") == "model.language_model.embed_tokens.weight"
    assert (_arg(gate_args, "--lm-head-key"), _arg(gate_args, "--regular-vocab")) == ("lm_head.weight", "248044")

    # Controls: no public DSpark draft of this target, so no official-control steps or fetches.
    on_disk = _controls_report(resolved)
    assert on_disk["status"] == "pass"
    assert on_disk["step_order"] == ["untrained_export", "gpu_gate", "calibration", "untrained_probe"]
    assert on_disk["pins"]["official_dspark_control"] is None
    assert ("inline", "") not in runtime.jobs()
    backends = json.loads((resolved.paths.gate_dir / "serving_backends.json").read_text())
    assert backends["provenance"]["spec_draft"].startswith("untrained_export/exports/")

    # Gate Spec: no official control to re-measure; AL is reported, never thresholded.
    gate_spec = json.loads((resolved.paths.gate_dir / "gate_spec.json").read_text())
    assert gate_spec["control_al_reference"] is None and "thresholds" not in gate_spec
    assert gate_spec["serving"]["target_model"]["hf_id"] == "Qwen/Qwen3.8-27B"
    assert gate_spec["serving"]["official_control"] is None
    # The data phase pinned the epochs to the kept rows: n_epoch x floor(kept / GBS) steps.
    assert report["data"]["train_rows"] == 840_000


def test_default_train_backend_is_the_stage_backend() -> None:
    from quark.experimental.speculative_decoding.dflash_family import stage_backend

    assert isinstance(orchestrator.default_train_backend(), stage_backend.TorchSpecStageBackend)


class _AttachingBackend(FakeTrainBackend):
    """A backend whose stage container (started by an earlier orchestrator run) still runs."""

    def __init__(self, identity: RunIdentity) -> None:
        super().__init__()
        self.identity = identity

    def find_attachable(self, ctx: orchestrator.RunContext) -> Any:
        return SimpleNamespace(identity=self.identity, stage_dir=ctx.resolved.paths.lineages_dir / "x")


def test_train_preflight_counts_an_attachable_stage_container_as_ours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate")
    earlier = RunIdentity(USER, "dflash2", "dflash2-20261014T110000-0f0f")
    checked: list[RunIdentity] = []
    runtime = FakeRuntime()
    original = runtime.gpu_check

    def gpu_check(identity: RunIdentity, gpus: Sequence[int]) -> docker_ops.GpuLoadReport:
        checked.append(identity)
        return original(identity, gpus)

    runtime.gpu_check = gpu_check  # type: ignore[method-assign]
    report, runtime, backend, _ = _run(
        tmp_path,
        monkeypatch,
        "execution.phases=train",
        runtime=runtime,
        backend=_AttachingBackend(earlier),
    )
    # The GPU pre-flight runs with the running container's identity, so its processes are not foreign load.
    assert checked == [earlier] and backend.calls == ["run"]
    assert report["train_attach"]["run_id"] == earlier.run_id
    assert [c["label"] for c in report["gpu_checks"]] == ["train:attach"]


# --------------------------------------------------------------------------- orchestrator: controls isolation


@pytest.mark.parametrize(
    "override,message",
    [
        ({"dataset": {"train_data_path": "CONTROLS/official/train.parquet"}}, "controls only"),
        ({"training": {"load_path": "CONTROLS/official"}}, "controls only"),
        ({"model": {"initial_draft_model_path": "/somewhere/draft"}}, "cold start only"),
    ],
)
def test_controls_are_never_a_training_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, override: dict[str, dict[str, str]], message: str
) -> None:
    resolved = _resolve(
        tmp_path,
        monkeypatch,
    )
    controls = str(resolved.paths.controls_dir)
    patched = {s: {k: v.replace("CONTROLS", controls) for k, v in vals.items()} for s, vals in override.items()}
    with pytest.raises(orchestrator.ControlsIsolationError, match=message):
        _run(
            tmp_path,
            monkeypatch,
            ALL_PHASES,
            backend=FakeTrainBackend(yaml_overrides=patched),
        )


def test_symlinks_into_controls_are_caught(tmp_path: Path) -> None:
    controls = tmp_path / "dflash2" / "controls"
    (controls / "official").mkdir(parents=True)
    (tmp_path / "data").mkdir()
    link = tmp_path / "data" / "train.parquet"
    link.symlink_to(controls / "official")
    with pytest.raises(orchestrator.ControlsIsolationError):
        orchestrator.assert_outside_controls([tmp_path / "data", link], controls, "data")
    orchestrator.assert_outside_controls([tmp_path / "data", None, ""], controls, "data")


# --------------------------------------------------------------------------- orchestrator: pure helpers


def test_speed_schedule_runs_aa_then_abba_blocks() -> None:
    schedule = orchestrator.speed_schedule((1, 8), {1: 3, 8: 2}, aa_rounds=1)
    assert schedule == [
        ("aa-first", 1, 0, "baseline"),
        ("aa-second", 1, 0, "baseline"),
        ("abba", 1, 0, "baseline"),
        ("abba", 1, 0, "spec"),
        ("abba", 1, 1, "spec"),
        ("abba", 1, 1, "baseline"),
        ("abba", 1, 2, "baseline"),
        ("abba", 1, 2, "spec"),
        ("aa-first", 8, 0, "baseline"),
        ("aa-second", 8, 0, "baseline"),
        ("abba", 8, 0, "baseline"),
        ("abba", 8, 0, "spec"),
        ("abba", 8, 1, "spec"),
        ("abba", 8, 1, "baseline"),
    ]


def test_gate_verdicts_follow_the_aggregate_overall() -> None:
    summary = {"overall": {"q": "fail", "c": "warn", "s": "inconclusive"}, "q": {"status": "fail", "al_macro": 4.0}}
    verdicts = orchestrator.gate_verdicts(summary)
    assert {k: v["verdict"] for k, v in verdicts.items()} == {
        "quality": "fail",
        "correctness": "warn",
        "speed": "inconclusive",
    }
    assert verdicts["quality"]["detail"]["al_macro"] == 4.0
    assert orchestrator.gate_verdicts(None) == {}
    invalid = orchestrator.gate_verdicts({"overall": dict.fromkeys("qcs", "invalid_session")})
    assert {v["verdict"] for v in invalid.values()} == {"invalid_session"}


def test_predicted_peaks_fit_the_freeze_time_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    gb = docker_ops.GB
    resolved = _resolve(tmp_path, monkeypatch)
    # An epoch is one pass over the whole pool, so the data phase generates every rank.
    assert resolved.stage.train_rows == resolved.data.pool_size == 618_000
    assert orchestrator.predicted_peak_bytes("data", resolved) == 10 * gb + 618_000 * 24_000
    assert orchestrator.generation_end(2000, 618_000) == 2144
    assert orchestrator.generation_end(618_000, 618_000) == 618_000
    for phase in ("data", "gate", "train", "export", "eval"):
        assert orchestrator.predicted_peak_bytes(phase, resolved) > 0
    # The freeze-time disk (380 GB free) keeps the 200 GB reserve through training.
    assert 380 * gb - orchestrator.predicted_peak_bytes("train", resolved) >= 200 * gb


# --------------------------------------------------------------------------- orchestrator: controls phase


def _controls_report(resolved: Any) -> dict[str, Any]:
    return json.loads((resolved.paths.controls_dir / SUITE / "controls_report.json").read_text())


def _ctrl_servers(report: Mapping[str, Any]) -> list[tuple[bool, str, str, int]]:
    """(eager, mode, draft model, K) of every control server, in launch order."""
    return [
        (
            s["eager"],
            s["mode"],
            s["speculative_config"]["model"],
            s["speculative_config"]["num_speculative_tokens"],
        )
        for s in report["servers"]
        if s["role"] == "ctrl"
    ]


def test_controls_run_every_dspark_control_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report, runtime, backend, resolved = _run(tmp_path, monkeypatch, "execution.phases=data,controls", method="dspark")
    controls = resolved.paths.controls_dir
    assert report["status"] == "completed" and backend.calls == []
    on_disk = _controls_report(resolved)
    assert on_disk["status"] == "pass" and on_disk["method"] == "dspark"
    assert on_disk["step_order"] == [
        "untrained_export",
        "gpu_gate",
        "calibration",
        "untrained_probe",
        "official_direct",
        "roundtrip",
        "forward_eval",
    ]
    sidecar = (controls / SUITE / "controls_report.sha256").read_text().split()[0]
    assert sidecar == _sha(controls / SUITE / "controls_report.json") == report["controls"]["sha256"]
    assert on_disk["pins"]["official_dspark_control"] == list(pins.OFFICIAL_DSPARK_CONTROL)

    # Runtime calibration: every candidate (3 backends x aiter 0/1 per arm) in short C1/C8/C32
    # windows; the fastest legal one per arm is written with its provenance.
    windows = [a for s, a in runtime.commands if s == "bench_spec.py" and a[0] == "speed-window"]
    assert len(windows) == 2 * 3 * 2 * 3
    assert {(_arg(a, "--concurrency"), _arg(a, "--limit"), _arg(a, "--warmup")) for a in windows} == {
        ("1", "16", "2"),
        ("8", "64", "16"),
        ("32", "128", "64"),
    }
    assert {_arg(a, "--max-tokens") for a in windows} == {"512"}
    backends = json.loads((resolved.paths.gate_dir / "serving_backends.json").read_text())
    assert backends["source"] == "measured"
    assert backends["baseline"] == {"attention_backend": "ROCM_AITER_UNIFIED_ATTN", "aiter": False}
    assert backends["spec"] == {
        "attention_backend": "TRITON_ATTN",
        "aiter": False,
        "draft_attention_backend": "TRITON_ATTN",
    }
    provenance = backends["provenance"]
    assert provenance["candidates_sha256"] == _sha(controls / SUITE / "calibration" / "result.json")
    assert set(provenance["runtime_curve"]["rho"]) == {"1", "8", "32"}
    candidates = json.loads((controls / SUITE / "calibration" / "result.json").read_text())["candidates"]
    assert len(candidates) == 12 and all(c["legal"] for c in candidates)

    # Probes: untrained export eager -> graph (+ its negative-control AL); official eager -> graph (+AL);
    # round trip eager -> graph (+AL); every control server runs the calibrated speculative backend.
    official = orchestrator.official_control_dir(_ctx_like(resolved)).name
    servers = _ctrl_servers(report)
    assert [(eager, mode) for eager, mode, _, _ in servers] == [
        (True, "timing"),
        (False, "diagnostic"),
        (True, "timing"),
        (False, "diagnostic"),
        (True, "timing"),
        (False, "diagnostic"),
    ]
    assert [Path(model).name == official for _, _, model, _ in servers] == [False, False, True, True, False, False]
    assert {k for *_, k in servers} == {7}
    ctrl = [s for s in report["servers"] if s["role"] == "ctrl"]
    assert {(s["attention_backend"], s["vllm_rocm_use_aiter"]) for s in ctrl} == {("TRITON_ATTN", False)}

    steps = on_disk["steps"]
    # The untrained export's served AL and position-0 acceptance: the controls' negative control.
    negative = steps["untrained_probe"]["negative_control"]
    assert negative["al"] == pytest.approx(1.01) and negative["acc0"] == pytest.approx(0.01 / 3)
    assert negative["prompts_sha256"] == _sha(resolved.paths.gate_dir / "control_subset.jsonl")
    # The single-GPU hard gate of this recipe's draft: derived image, one GPU, root, both lengths.
    gate = next(j for j in runtime.jobs_by_role if j.role == "ctrl-gpugate")
    assert gate.gpus == (0,) and gate.run_as_user is False and gate.image == "sha256:derived"
    assert Path(gate.command[0]).name == "controls.py" and gate.command[1] == "gpu-gate"
    assert Path(gate.command[0]).is_absolute() and Path(_arg(list(gate.command), "--sitecustomize-dir")).is_absolute()
    # Every host path is mounted at itself, and TorchSpec reaches the container through PYTHONPATH.
    assert all(m.host == m.container for m in gate.mounts)
    assert _arg(list(gate.command), "--seq-lens") == "1024,4096" and "--chown" in gate.command
    assert steps["gpu_gate"]["status"] == "pass" and steps["gpu_gate"]["seq_lens"] == [1024, 4096]
    assert "al_official" not in steps["official_direct"] and steps["official_direct"]["al_reference"] == 5.1
    assert steps["roundtrip"]["al_relative_difference"] == 0.0 and steps["roundtrip"]["weights"]["equal"] == 63
    assert steps["roundtrip"]["import"]["ignored"] == ["lm_head.weight"]
    assert steps["forward_eval"]["status"] == "pass"
    assert steps["forward_eval"]["ratio"] == pytest.approx((1.0 + 4.0) / 5.1)

    # The forward-only control: the derived image on the topology's GPUs, as root, with the
    # published (round-tripped) weights as initial draft -- only ever inside controls/.
    job = next(j for j in runtime.jobs_by_role if j.role == "ctrl-fwdeval")
    assert job.gpus == tuple(range(8)) and job.run_as_user is False and job.image == "sha256:derived"
    assert job.extra_args == ("--cap-add=SYS_PTRACE",)
    assert all(m.host == m.container for m in job.mounts) and len(job.pythonpath) >= 1
    assert Path(job.command[0]).name == "controls.py" and job.command[1] == "forward-eval"
    config = yaml.safe_load((controls / SUITE / "forward_eval" / "torchspec_forward_eval.yaml").read_text())
    initial = Path(config["model"]["initial_draft_model_path"])
    assert initial.name == "model.safetensors" and initial.is_relative_to(controls / SUITE / "roundtrip" / "exports")
    assert config["training"]["learning_rate"] == orchestrator.FORWARD_EVAL_LR
    assert config["training"]["num_train_steps"] == 1 and config["training"]["lr_total_steps"] == 1
    assert config["training"]["load_path"] is None and config["training"]["continual_training"] is False
    assert config["dataset"]["eval_interval"] == 1
    dev = resolved.paths.data_dir / "final" / "dev_0123456789ab.parquet"
    assert config["dataset"]["train_data_path"] == config["dataset"]["eval_data_path"] == str(dev)
    assert Path(config["output_dir"]).is_relative_to(controls) and Path(config["cache_dir"]).is_relative_to(controls)
    assert not (resolved.paths.method_root / "lineages").exists()

    # Frozen once passed: a rerun launches nothing and runs no control script.
    report, runtime, _, _ = _run(tmp_path, monkeypatch, "execution.phases=controls", method="dspark")
    assert runtime.launches() == [] and not [j for j in runtime.jobs() if j[0] == "controls.py"]
    assert report["controls"]["status"] == "pass"


def test_controls_run_every_dflash2_control_in_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report, runtime, backend, resolved = _run(tmp_path, monkeypatch, "execution.phases=data,controls")
    controls = resolved.paths.controls_dir
    assert report["status"] == "completed" and backend.calls == []
    on_disk = _controls_report(resolved)
    assert on_disk["status"] == "pass" and on_disk["method"] == "dflash2"
    assert on_disk["step_order"] == [
        "untrained_export",
        "gpu_gate",
        "calibration",
        "untrained_probe",
        "community_dflash2",
    ]
    sidecar = (controls / SUITE / "controls_report.sha256").read_text().split()[0]
    assert sidecar == _sha(controls / SUITE / "controls_report.json") == report["controls"]["sha256"]

    # Runtime calibration: every candidate (3 backends x aiter 0/1 per arm) in short C1/C8/C32
    # windows; the fastest legal one per arm is written with its provenance.
    windows = [a for s, a in runtime.commands if s == "bench_spec.py" and a[0] == "speed-window"]
    assert len(windows) == 2 * 3 * 2 * 3
    assert {(_arg(a, "--concurrency"), _arg(a, "--limit"), _arg(a, "--warmup")) for a in windows} == {
        ("1", "16", "2"),
        ("8", "64", "16"),
        ("32", "128", "64"),
    }
    assert {_arg(a, "--max-tokens") for a in windows} == {"512"}
    backends = json.loads((resolved.paths.gate_dir / "serving_backends.json").read_text())
    assert backends["source"] == "measured"
    assert backends["baseline"] == {"attention_backend": "ROCM_AITER_UNIFIED_ATTN", "aiter": False}
    assert backends["spec"] == {
        "attention_backend": "TRITON_ATTN",
        "aiter": False,
        "draft_attention_backend": "TRITON_ATTN",
    }
    provenance = backends["provenance"]
    assert provenance["candidates_sha256"] == _sha(controls / SUITE / "calibration" / "result.json")
    assert set(provenance["runtime_curve"]["rho"]) == {"1", "8", "32"}
    candidates = json.loads((controls / SUITE / "calibration" / "result.json").read_text())["candidates"]
    assert len(candidates) == 12 and all(c["legal"] for c in candidates)

    servers = _ctrl_servers(report)
    # Probes: the untrained export eager -> graph (+ its negative-control AL), then the community DFlash2
    # draft at its native K=8, eager -> graph; every control server runs the calibrated speculative backend.
    assert [(eager, mode) for eager, mode, _, _ in servers] == [
        (True, "timing"),
        (False, "diagnostic"),
        (True, "timing"),
        (False, "timing"),
    ]
    assert [Path(model).name.startswith("community-") for _, _, model, _ in servers] == [False, False, True, True]
    assert [k for *_, k in servers] == [7, 7, 8, 8]
    ctrl = [s for s in report["servers"] if s["role"] == "ctrl"]
    assert {(s["attention_backend"], s["vllm_rocm_use_aiter"]) for s in ctrl} == {("TRITON_ATTN", False)}

    steps = on_disk["steps"]
    # The untrained export's served AL and position-0 acceptance: the controls' negative control.
    negative = steps["untrained_probe"]["negative_control"]
    assert negative["al"] == pytest.approx(1.01) and negative["acc0"] == pytest.approx(0.01 / 3)
    assert negative["prompts_sha256"] == _sha(resolved.paths.gate_dir / "control_subset.jsonl")
    # The single-GPU hard gate of this recipe's draft: derived image, one GPU, root, both lengths.
    gate = next(j for j in runtime.jobs_by_role if j.role == "ctrl-gpugate")
    assert gate.gpus == (0,) and gate.run_as_user is False and gate.image == "sha256:derived"
    assert Path(gate.command[0]).name == "controls.py" and gate.command[1] == "gpu-gate"
    assert Path(gate.command[0]).is_absolute() and Path(_arg(list(gate.command), "--sitecustomize-dir")).is_absolute()
    # Every host path is mounted at itself, and TorchSpec reaches the container through PYTHONPATH.
    assert all(m.host == m.container for m in gate.mounts)
    assert len(gate.pythonpath) == 1 and gate.pythonpath[0] in {m.container for m in gate.mounts}
    assert _arg(list(gate.command), "--seq-lens") == "1024,8192" and "--chown" in gate.command
    assert steps["gpu_gate"]["status"] == "pass" and steps["gpu_gate"]["seq_lens"] == [1024, 8192]
    assert steps["community_dflash2"]["native_num_speculative_tokens"] == 8
    assert not (resolved.paths.method_root / "lineages").exists()

    # Frozen once passed: a rerun launches nothing and runs no control script.
    report, runtime, _, _ = _run(tmp_path, monkeypatch, "execution.phases=controls")
    assert runtime.launches() == [] and not [j for j in runtime.jobs() if j[0] == "controls.py"]
    assert report["controls"]["status"] == "pass"


def _ctx_like(resolved: Any) -> Any:
    return SimpleNamespace(resolved=resolved, method=resolved.method)


def test_dspark_gate_freeze_requires_passed_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # DSpark controls evaluate on the frozen dev set: without the data phase nothing starts.
    runtime = FakeRuntime()
    with pytest.raises(orchestrator.OrchestratorError, match="run the data phase before the controls"):
        _run(
            tmp_path,
            monkeypatch,
            "execution.phases=controls",
            runtime=runtime,
            method="dspark",
        )
    assert runtime.launches() == [] and runtime.jobs() == []
    with pytest.raises(orchestrator.OrchestratorError, match="run execution.phases=controls"):
        _run(tmp_path, monkeypatch, "execution.phases=data,gate", method="dspark")

    # A round trip whose served AL drifts from the direct control fails the controls (no sidecar) ...
    runtime = FakeRuntime()
    runtime.roundtrip_al = 4.9
    with pytest.raises(orchestrator.OrchestratorError, match="control roundtrip failed.*differs"):
        _run(
            tmp_path,
            monkeypatch,
            "execution.phases=controls",
            runtime=runtime,
            method="dspark",
        )
    resolved = _resolve(tmp_path, monkeypatch, method="dspark")
    assert _controls_report(resolved)["status"] == "fail"
    assert not (resolved.paths.controls_dir / SUITE / "controls_report.sha256").exists()
    # ... and the Gate Spec refuses to freeze on it.
    with pytest.raises(orchestrator.OrchestratorError, match="status 'fail'"):
        _run(tmp_path, monkeypatch, "execution.phases=gate", method="dspark")

    # A rerun resumes at the failed step: passed steps are reused, the failed attempt is kept aside.
    report, runtime, _, _ = _run(tmp_path, monkeypatch, "execution.phases=controls,gate", method="dspark")
    assert report["controls"]["status"] == "pass"
    assert {model.split("/")[-1] for _, _, model, _ in _ctrl_servers(report)} == {"0123456789abcdef"}
    assert not [a for s, a in runtime.commands if s == "bench_spec.py" and a[0] == "speed-window"]
    assert [j for j in runtime.jobs() if j[0] == "controls.py"][0] == ("controls.py", "torchspec-import")
    assert len(list((resolved.paths.controls_dir / SUITE).glob("roundtrip.stale-*"))) == 1
    spec = json.loads((resolved.paths.gate_dir / "gate_spec.json").read_text())
    assert spec["control_al_reference"] == 5.1
    official = spec["serving"]["official_control"]
    assert official["controls_report_sha256"] == _sha(resolved.paths.controls_dir / SUITE / "controls_report.json")
    assert spec["serving"]["target_backends"]["source"] == "measured"


def test_dflash2_gate_freeze_requires_passed_controls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(orchestrator.OrchestratorError, match="run execution.phases=controls"):
        _run(tmp_path, monkeypatch, "execution.phases=data,gate")

    report, runtime, _, resolved = _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate")
    assert report["controls"]["status"] == "pass"
    spec = json.loads((resolved.paths.gate_dir / "gate_spec.json").read_text())
    assert spec["control_al_reference"] is None and "official_control" not in spec["serving"]
    assert spec["serving"]["target_backends"]["source"] == "measured"

    # A rerun reuses the passed steps: no new calibration windows.
    report, runtime, _, _ = _run(tmp_path, monkeypatch, "execution.phases=controls,gate")
    assert not [a for s, a in runtime.commands if s == "bench_spec.py" and a[0] == "speed-window"]


def test_gate_refuses_backends_the_controls_did_not_measure_with(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, _, resolved = _run(tmp_path, monkeypatch, "execution.phases=data,controls")
    _seed_backends(resolved, spec=("ROCM_AITER_UNIFIED_ATTN", True))
    with pytest.raises(orchestrator.OrchestratorError, match="not the calibration the controls measured"):
        _run(tmp_path, monkeypatch, "execution.phases=gate")
    # Rerunning the controls redoes exactly the steps that served with the old backends.
    report, runtime, _, _ = _run(tmp_path, monkeypatch, "execution.phases=controls,gate")
    assert not [a for s, a in runtime.commands if s == "bench_spec.py" and a[0] == "speed-window"]
    assert ("controls.py", "init-checkpoint") not in runtime.jobs()  # the untrained export is backend-free
    assert {(s["attention_backend"], s["vllm_rocm_use_aiter"]) for s in report["servers"]} == {
        ("ROCM_AITER_UNIFIED_ATTN", True)
    }
    assert report["controls"]["serving_backends_source"] == "manual"
    spec = json.loads((resolved.paths.gate_dir / "gate_spec.json").read_text())
    assert spec["serving"]["target_backends"]["spec"] == {"attention_backend": "ROCM_AITER_UNIFIED_ATTN", "aiter": True}
    # A tampered passed controls report is refused outright.
    path = resolved.paths.controls_dir / SUITE / "controls_report.json"
    path.write_text(path.read_text().replace('"pass"', '"warn"', 1))
    with pytest.raises(orchestrator.OrchestratorError, match="changed after the controls passed"):
        _run(tmp_path, monkeypatch, "execution.phases=controls")


def _evidence(tmp_path: Path, **changes: Any) -> Path:
    evidence = {
        "schema_version": 1,
        "source": "serving bring-up, pinned vLLM image, MI350X",
        "evidence": ["results/timing_summary.txt"],
        "baseline": {"attention_backend": "ROCM_AITER_UNIFIED_ATTN", "aiter": 0, "note": "fastest target-only"},
        "spec": {"attention_backend": "TRITON_ATTN", "aiter": 0, "draft_attention_backend": "TRITON_ATTN"},
        **changes,
    }
    path = tmp_path / "evidence" / "serving_backends_recommendation.json"
    _write(path, evidence)
    return path


def test_serving_backends_evidence_is_imported_with_provenance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    evidence = _evidence(tmp_path)
    key = f"execution.serving_backends_evidence={evidence}"
    report, runtime, _, resolved = _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate", key)
    # No candidate was measured: the recorded calibration was imported instead.
    assert not [a for s, a in runtime.commands if s == "bench_spec.py" and a[0] == "speed-window"]
    assert not (resolved.paths.controls_dir / SUITE / "calibration").exists()
    backends = json.loads((resolved.paths.gate_dir / "serving_backends.json").read_text())
    assert backends["source"] == "imported"
    assert backends["baseline"] == {"attention_backend": "ROCM_AITER_UNIFIED_ATTN", "aiter": False}
    assert backends["provenance"]["evidence_sha256"] == _sha(evidence)
    assert backends["provenance"]["evidence"]["source"].startswith("serving bring-up")
    spec = json.loads((resolved.paths.gate_dir / "gate_spec.json").read_text())
    target = spec["serving"]["target_backends"]
    assert target["source"] == "imported" and target["provenance"]["evidence_sha256"] == _sha(evidence)
    assert "evidence" not in target["provenance"]  # the Gate Spec keeps the hash and source, not the copy
    assert _controls_report(resolved)["steps"]["calibration"]["source"] == "imported"
    assert str(tmp_path) not in json.dumps(report["resolved"])  # the evidence path is machine-local

    with pytest.raises(ValueError, match="must be an absolute path"):
        _resolve(tmp_path, monkeypatch, "execution.serving_backends_evidence=evidence.json")
    for bad, message in (
        ({"source": ""}, "non-empty 'source'"),
        ({"spec": {"attention_backend": "FLASH_ATTN"}}, "unknown spec attention backend"),
        ({"spec": {"attention_backend": "TRITON_ATTN", "draft_attention_backend": "ROCM_ATTN"}}, "fixed to TRITON"),
        ({"baseline": {"attention_backend": None}}, "must name the baseline"),
    ):
        with pytest.raises(orchestrator.OrchestratorError, match=message):
            orchestrator.import_backends_evidence(_evidence(tmp_path, **bad), "dflash2")


def test_calibration_tolerates_a_backend_that_does_not_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = FakeRuntime(fail_start=[("spec", "TRITON_ATTN", False)])
    _, runtime, _, resolved = _run(tmp_path, monkeypatch, "execution.phases=data,controls", runtime=runtime)
    candidates = json.loads((resolved.paths.controls_dir / SUITE / "calibration" / "result.json").read_text())[
        "candidates"
    ]
    failed = [c for c in candidates if not c["legal"]]
    assert [(c["arm"], c["attention_backend"], c["aiter"]) for c in failed] == [("spec", "TRITON_ATTN", False)]
    assert "did not start" in failed[0]["reasons"][0]
    # TRITON_ATTN with AITER (937 tok/s) and ROCM_AITER_UNIFIED_ATTN without it (935) tie within 1%:
    # the tie goes to AITER off.
    backends = json.loads((resolved.paths.gate_dir / "serving_backends.json").read_text())
    assert backends["spec"] == {
        "attention_backend": "ROCM_AITER_UNIFIED_ATTN",
        "aiter": False,
        "draft_attention_backend": "TRITON_ATTN",
    }


def _candidate(arm: str, backend: str, aiter: bool, tput: Sequence[float], al: float | None = None) -> dict[str, Any]:
    return {
        "arm": arm,
        "attention_backend": backend,
        "aiter": aiter,
        "legal": True,
        "reasons": [],
        "windows": {str(c): {"throughput": t, "al": al, "valid": True} for c, t in zip((1, 8, 32), tput, strict=True)},
    }


def test_calibration_picks_the_fastest_legal_backend_per_arm() -> None:
    selection = orchestrator.select_backends(
        [
            _candidate("baseline", "ROCM_ATTN", False, (365, 1851, 5882)),
            _candidate("baseline", "TRITON_ATTN", False, (375, 1899, 5659)),
            # Within 1% of the best: a tie, resolved toward aiter off.
            _candidate("baseline", "ROCM_AITER_UNIFIED_ATTN", True, (378, 2000, 6490)),
            _candidate("baseline", "ROCM_AITER_UNIFIED_ATTN", False, (377, 1997, 6483)),
            _candidate("spec", "TRITON_ATTN", False, (947, 5559, 12084), al=4.9),
            # Faster, but the draft degrades on this backend (AL below 0.9x the best): not legal.
            _candidate("spec", "ROCM_ATTN", False, (990, 5800, 12500), al=3.9),
            {**_candidate("spec", "ROCM_AITER_UNIFIED_ATTN", False, (1, 1, 1), al=4.9), "legal": False},
        ]
    )
    assert selection["baseline"]["attention_backend"] == "ROCM_AITER_UNIFIED_ATTN"
    assert selection["baseline"]["aiter"] is False
    assert selection["spec"] == {
        "attention_backend": "TRITON_ATTN",
        "aiter": False,
        "score": 1.0,
        "throughput": {"1": 947, "8": 5559, "32": 12084},
    }
    collapsed = next(c for c in selection["candidates"] if c["attention_backend"] == "ROCM_ATTN" and c["arm"] == "spec")
    assert not collapsed["legal"] and "best speculative AL" in collapsed["reasons"][0]
    invalid = _candidate("baseline", "TRITON_ATTN", False, (375, 1899, 5659))
    invalid["windows"]["8"]["valid"] = False
    with pytest.raises(orchestrator.OrchestratorError, match="no legal baseline target backend"):
        orchestrator.select_backends([invalid, _candidate("spec", "TRITON_ATTN", False, (1, 1, 1), al=4.0)])


def test_runtime_curve_and_native_speculative_tokens() -> None:
    baseline = _candidate("baseline", "ROCM_AITER_UNIFIED_ATTN", False, (377, 1997, 6483))
    spec = _candidate("spec", "TRITON_ATTN", False, (947, 5559, 12084), al=4.9)
    curve = orchestrator.runtime_curve(baseline, spec)
    assert curve["rho"]["1"] == pytest.approx(4.9 * 377 / 947, abs=1e-4)
    # At the measured AL the model reproduces the measured speedup; it scales linearly with AL.
    for level in ("1", "8", "32"):
        assert 4.9 / curve["rho"][level] == pytest.approx(curve["measured"][level]["speedup"], rel=1e-3)
    assert curve["curve"]["1"]["5.0"] == pytest.approx(5.0 / curve["rho"]["1"], abs=1e-3)
    assert list(curve["curve"]["1"])[0] == "1.0" and list(curve["curve"]["1"])[-1] == "8.0"
    assert curve["measured"]["8"]["speedup"] == pytest.approx(5559 / 1997, abs=1e-4)
    broken = dict(spec, windows={**spec["windows"], "32": {"throughput": None, "al": 4.9}})
    assert orchestrator.runtime_curve(baseline, broken)["rho"]["32"] is None

    config = {"speculators_config": {"proposal_methods": [{"proposal_type": "greedy", "speculative_tokens": 8}]}}
    assert orchestrator.native_speculative_tokens(config) == 8
    with pytest.raises(orchestrator.OrchestratorError, match="single native K"):
        orchestrator.native_speculative_tokens({"speculators_config": {"proposal_methods": []}})


def test_forward_eval_config_and_verdict() -> None:
    rendered = {
        "model": {"initial_draft_model_path": None},
        "dataset": {"eval_interval": 31},
        "training": {"learning_rate": 6e-4, "num_train_steps": 125, "lr_total_steps": 125, "save_interval": 15},
    }
    config = orchestrator.forward_eval_config(rendered, initial_draft=Path("/run/controls/rt/model.safetensors"))
    assert rendered["model"]["initial_draft_model_path"] is None  # the stage config is not touched
    assert config["model"]["initial_draft_model_path"] == "/run/controls/rt/model.safetensors"
    assert config["dataset"]["eval_interval"] == 1
    assert {
        k: config["training"][k] for k in ("learning_rate", "num_train_steps", "lr_total_steps", "save_interval")
    } == {
        "learning_rate": 1e-12,
        "num_train_steps": 1,
        "lr_total_steps": 1,
        "save_interval": 1,
    }

    def verdict(sim: float, status: str = "pass") -> dict[str, Any]:
        return orchestrator.forward_eval_verdict({"status": status, "eval": {"simulated_acc_len": sim}}, 5.0)

    assert verdict(4.0)["status"] == "pass" and verdict(4.0)["ratio"] == pytest.approx(1.0)
    assert verdict(3.0)["status"] == "warn"  # 0.8
    assert verdict(2.0)["status"] == "fail" and "outside" in verdict(2.0)["problems"][0]  # 0.6: taps disagree
    assert verdict(6.0)["status"] == "fail"  # 1.4: inflated (e.g. a leaking block mask)
    assert verdict(4.0, status="fail")["status"] == "fail"
    assert orchestrator.forward_eval_verdict({"status": "pass", "eval": {}}, 5.0)["status"] == "fail"


def test_dflash2_controls_check_the_community_draft_at_its_native_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, runtime, _, resolved = _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate", method="dflash2")
    on_disk = _controls_report(resolved)
    assert on_disk["step_order"] == [
        "untrained_export",
        "gpu_gate",
        "calibration",
        "untrained_probe",
        "community_dflash2",
    ]
    assert on_disk["pins"] == {
        "community_dflash2_control": list(pins.REDHAT_DFLASH2_CONTROL),
        "torchspec_commit": pins.TORCHSPEC_COMMIT,
        "vllm_base_digest": pins.VLLM_BASE_DIGEST,
    }
    community = on_disk["steps"]["community_dflash2"]
    assert community["native_num_speculative_tokens"] == 8 and community["status"] == "pass"
    servers = [s for s in report["servers"] if s["role"] == "ctrl"]
    native = [s for s in servers if "community-" in s["speculative_config"]["model"]]
    assert [s["eager"] for s in native] == [True, False]
    assert {(s["speculative_config"]["method"], s["speculative_config"]["num_speculative_tokens"]) for s in native} == {
        ("dflash", 8)
    }
    # The speculative calibration arm serves DFlash2's own untrained K=7 export, never a DFlash2 draft,
    # and its step cost gives DFlash2's synthetic S(AL, C) curve.
    spec_candidates = [s for s in report["servers"] if s["role"] == "spec"]
    assert spec_candidates and {Path(s["speculative_config"]["model"]).name for s in spec_candidates} == {
        "0123456789abcdef"
    }
    backends = json.loads((resolved.paths.gate_dir / "serving_backends.json").read_text())
    assert backends["provenance"]["spec_draft"].startswith("untrained_export/exports/")
    assert set(backends["provenance"]["runtime_curve"]["curve"]["32"]) >= {"4.5"}
    # The single-GPU hard gate is DFlash2's only GPU job here (no forward-only control).
    assert [(j.role, _arg(list(j.command), "--seq-lens")) for j in runtime.jobs_by_role if j.gpus] == [
        ("ctrl-gpugate", "1024,8192")
    ]
    assert not (resolved.paths.controls_dir / "official-dflash2_qwen3_4b_block7").exists()
    spec = json.loads((resolved.paths.gate_dir / "gate_spec.json").read_text())
    assert spec["control_al_reference"] is None and "official_control" not in spec["serving"]
    assert spec["serving"]["target_backends"]["source"] == "measured"


def test_controls_phase_selectable_only_in_pipeline_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert _resolve(tmp_path, monkeypatch, "execution.phases=data,controls,gate").phases == ("data", "controls", "gate")
    assert orchestrator.PHASES.index("data") < orchestrator.PHASES.index("controls") < orchestrator.PHASES.index("gate")
    with pytest.raises(ValueError, match="pipeline order"):
        _resolve(tmp_path, monkeypatch, "execution.phases=controls,data")
    with pytest.raises(ValueError, match="pipeline order"):
        _resolve(tmp_path, monkeypatch, "execution.phases=gate,controls")


# --------------------------------------------------------------------------- serving: stop and VRAM release


def _running_server(docker: FakeDocker, identity: RunIdentity = IDENTITY) -> serving.ServerHandle:
    config = _spec_config()
    cid = docker.add(identity.container_name("spec"), _labels(identity, "spec"))
    return serving.ServerHandle(
        config=config, container=identity.container_name("spec"), container_id=cid, image="i", argv=()
    )


def test_stop_server_stops_gracefully_then_retries_the_removal(tmp_path: Path) -> None:
    docker = FakeDocker()
    handle = _running_server(docker)
    docker.rm_failures = 1  # the daemon times out once on the GPU container
    slept: list[float] = []
    assert serving.stop_server(handle, IDENTITY, runner=docker, sleep=slept.append) is True
    stop = next(i for i, c in enumerate(docker.calls) if c[:2] == ("docker", "stop"))
    removes = [i for i, c in enumerate(docker.calls) if c[:3] == ("docker", "rm", "-f")]
    assert docker.calls[stop][2:4] == ("-t", "30") and stop < removes[0] and len(removes) == 2
    assert slept == [serving.REMOVE_RETRY_DELAY_S] and handle.container_id not in docker.containers

    stuck = FakeDocker()
    handle = _running_server(stuck)
    stuck.rm_failures = 9
    with pytest.raises(docker_ops.CommandError, match="did not receive an exit event"):
        serving.stop_server(handle, IDENTITY, runner=stuck, sleep=lambda _s: None)
    assert len([c for c in stuck.calls if c[:3] == ("docker", "rm", "-f")]) == serving.REMOVE_ATTEMPTS

    foreign = FakeDocker()
    handle = _running_server(foreign, OTHER_RUN)
    with pytest.raises(docker_ops.ForeignContainerError):
        serving.stop_server(handle, IDENTITY, runner=foreign)
    assert not [c for c in foreign.calls if c[:2] == ("docker", "stop") or c[:2] == ("docker", "rm")]


def test_wait_vram_released_polls_until_the_gpu_is_free(tmp_path: Path) -> None:
    roots = make_sysfs(tmp_path, gpus=[(1001, 128), (1002, 129)], procs={77: ("python3", {1001: 240 * docker_ops.GB})})
    vram = roots["kfd_root"] / "proc" / "77" / "vram_1001"
    ticks = iter(range(100))

    def sleep(_s: float) -> None:
        vram.write_text(f"{docker_ops.GB}\n")  # the dying engine lets go of the device

    used = serving.wait_vram_released(
        [0], kfd_root=roots["kfd_root"], proc_root=roots["proc_root"], clock=lambda: float(next(ticks)), sleep=sleep
    )
    assert used == {0: docker_ops.GB}
    vram.write_text(f"{100 * docker_ops.GB}\n")
    with pytest.raises(serving.VramNotReleasedError, match="GPU 0: 100.0 GB.*Nothing was killed"):
        serving.wait_vram_released(
            [0, 1],
            timeout_s=3,
            kfd_root=roots["kfd_root"],
            proc_root=roots["proc_root"],
            clock=lambda: float(next(ticks)),
            sleep=lambda _s: None,
        )
    assert serving.wait_vram_released([0], kfd_root=tmp_path / "no-kfd") == {}


def test_docker_runtime_waits_for_vram_after_servers_and_gpu_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    released: list[list[int]] = []
    monkeypatch.setattr(serving, "wait_vram_released", lambda gpus, **kw: released.append(list(gpus)) or {})
    docker = FakeDocker()
    runtime = orchestrator.DockerRuntime(runner=docker, render_gid=993)
    handle = _running_server(docker)
    runtime.stop_server(IDENTITY, handle, tmp_path / "logs" / "spec.log")
    assert released == [[3]] and any(c[:2] == ("docker", "stop") for c in docker.calls)

    job = orchestrator.ContainerJob(
        role="ctrl-fwdeval",
        image="sha256:derived",
        command=("/runner/scripts/controls.py", "forward-eval"),
        gpus=(0, 1),
        run_as_user=False,
        extra_args=("--cap-add=SYS_PTRACE",),
    )
    result = runtime.run_job(IDENTITY, job)
    argv = list(result.argv)
    assert "--device=/dev/kfd" in argv and "CUDA_VISIBLE_DEVICES=0,1" in argv and "--user" not in argv
    assert argv.index("--cap-add=SYS_PTRACE") < argv.index("sha256:derived")
    assert "--network=host" in argv and released == [[3], [0, 1]]


# --------------------------------------------------------------------------- controls.py (container side)

_SCRIPTS = setup_env.find_assets() / "dflash_family" / "common" / "scripts"


def _script(name: str) -> ModuleType:
    """A packaged script under the module name its siblings import it by (one shared instance)."""
    module_name = f"qsd_dflash_family_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # keep __pycache__ out of the packaged assets tree
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = previous
    return module


def _safetensors(path: Path, tensors: Mapping[str, bytes]) -> None:
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    for name, data in tensors.items():
        header[name] = {"dtype": "BF16", "shape": [len(data) // 2], "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    raw = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"".join(tensors.values()))


def test_controls_compare_weights_is_bitwise(tmp_path: Path) -> None:
    controls = _script("controls")
    published = {"fc.weight": b"\x01\x02" * 4, "norm.weight": b"\x03\x04" * 2, "lm_head.weight": b"\x05\x06" * 4}
    _safetensors(tmp_path / "official" / "model.safetensors", published)
    exported = {k: v for k, v in published.items() if k != "lm_head.weight"}
    _safetensors(tmp_path / "export" / "model.safetensors", exported)
    result = controls.compare_weights(
        controls.tensor_digests(tmp_path / "official"), controls.tensor_digests(tmp_path / "export")
    )
    assert result["status"] == "pass" and result["equal"] == 2 and result["dropped"] == ["lm_head.weight"]

    _safetensors(
        tmp_path / "bad" / "model.safetensors", {**exported, "norm.weight": b"\x03\x05" * 2, "x.bias": b"\0\0"}
    )
    bad = controls.compare_weights(
        controls.tensor_digests(tmp_path / "official"), controls.tensor_digests(tmp_path / "bad")
    )
    assert bad["status"] == "fail" and bad["different"] == ["norm.weight"] and bad["only_in_candidate"] == ["x.bias"]
    # Sharded checkpoints are read through their index.
    _safetensors(tmp_path / "sharded" / "a.safetensors", {"fc.weight": published["fc.weight"]})
    _safetensors(tmp_path / "sharded" / "b.safetensors", {"norm.weight": published["norm.weight"]})
    _write(
        tmp_path / "sharded" / "model.safetensors.index.json",
        {"weight_map": {"fc.weight": "a.safetensors", "norm.weight": "b.safetensors"}},
    )
    assert controls.tensor_digests(tmp_path / "sharded") == controls.tensor_digests(tmp_path / "export")
    out = tmp_path / "compare.json"
    code = controls.main(
        [
            "compare-weights",
            "--reference",
            str(tmp_path / "official"),
            "--candidate",
            str(tmp_path / "bad"),
            "--out",
            str(out),
        ]
    )
    assert code == 1 and json.loads(out.read_text())["status"] == "fail"


def test_controls_import_log_rules() -> None:
    controls = _script("controls")
    log = (
        "source: safetensors:/c/official/model.safetensors\n"
        "matched 63/63 target keys\n"
        "left at fresh init (0): []\n"
        "ignored source keys (1): ['lm_head.weight']\n"
    )
    parsed = controls.parse_import_log(log)
    assert parsed == {"matched": 63, "model_keys": 63, "fresh_init": [], "ignored": ["lm_head.weight"]}
    assert controls.import_problems(parsed, allowed_ignored=["lm_head.weight"]) == []
    partial = controls.parse_import_log(log.replace("63/63", "61/63").replace("(0): []", "(2): ['a', 'b']"))
    problems = controls.import_problems(partial, allowed_ignored=[])
    assert len(problems) == 3 and "only 61/63" in problems[0] and "fresh init" in problems[1]
    assert controls.import_problems(controls.parse_import_log(""), allowed_ignored=[])[0].startswith("the converter")


def test_controls_forward_eval_parsing_and_environment(tmp_path: Path) -> None:
    controls = _script("controls")
    metrics = tmp_path / "metrics.jsonl"
    payload = {"eval/avg_loss": 1.2, "eval/avg_acc": 0.7, "eval/simulated_acc_len": 3.9, "_step": 1}
    payload.update({f"eval/acc_{i}": 0.9 - 0.05 * i for i in range(7)})
    metrics.write_text(json.dumps({"train/avg_loss": 2.0}) + "\n" + json.dumps(payload) + "\nnot json\n")
    summary = controls.summarize_eval(controls.read_eval_metrics(metrics), "")
    assert summary["source"] == "metrics_tee" and summary["simulated_acc_len"] == 3.9 and len(summary["acc"]) == 7
    good_log = (
        "[qsd] adamw-patch armed (torchspec 076a738 sources verified) sitecustomize_sha256=d46cecaf\n"
        "[qsd] metrics-tee armed -> /c/metrics.jsonl\n"
        "(pid=4881) [qsd] adam-step observable armed\n"
        "Loaded 63 initial draft tensors from /c/rt/model.safetensors; retained initialization for []\n"
        "eval: loss=1.2000, acc=0.7000, sim_acc_len=3.90\nTraining completed: 1 steps\n"
    )
    assert controls.forward_eval_problems(summary, good_log, 0, timed_out=False) == (
        [],
        {
            "initial_draft_loads": 1,
            "initial_draft_tensors": 63,
            "initial_draft_path": "/c/rt/model.safetensors",
            "retained": "[]",
        },
    )
    bad_log = good_log.replace("for []", "for ['markov_head.markov_w1.weight']") + "Synced ... (lossy)\n"
    problems, _ = controls.forward_eval_problems(summary, bad_log, 0, timed_out=False)
    assert any("fresh initialization" in p for p in problems) and any("(lossy)" in p for p in problems)
    # Without the tee only the log scalars exist: acc_i is missing, which fails the control.
    from_log = controls.summarize_eval(None, good_log)
    assert from_log["source"] == "log" and from_log["simulated_acc_len"] == 3.9
    assert any("metrics tee" in p for p in controls.forward_eval_problems(from_log, good_log, 0, timed_out=False)[0])

    args = SimpleNamespace(
        kernel_cache=tmp_path / "kc",
        ray_cpus=64,
        sitecustomize_dir=Path("/runner/python"),
        metrics_jsonl=metrics,
        events_jsonl=tmp_path / "events.jsonl",
        output_dir=tmp_path / "train",
    )
    env = controls.forward_eval_env(args, {"PYTHONPATH": "/opt/amdsmi"})
    assert env["PYTHONPATH"] == "/runner/python:/opt/amdsmi" and env["QSD_SITECUSTOMIZE"] == "1"
    assert env["MC_STORE_MEMCPY"] == "0" and json.loads(env["RAY_OVERRIDE_RESOURCES"]) == {"CPU": 64}
    with pytest.raises(controls.ControlsError, match="CUDA_VISIBLE_DEVICES only"):
        controls.forward_eval_env(args, {"HIP_VISIBLE_DEVICES": "0"})

    iteration = tmp_path / "train" / "checkpoints" / "iter_0000002"
    for name in ("model", "optimizer"):
        (iteration / name).mkdir(parents=True)
        (iteration / name / "__0_0.distcp").write_bytes(b"x")
    (iteration / "meta.json").write_text("{}")
    assert len(controls.prune_checkpoints(tmp_path / "train" / "checkpoints")) == 2
    assert [p.name for p in iteration.iterdir()] == ["meta.json"]


def _forward_eval_args(tmp_path: Path) -> SimpleNamespace:
    return SimpleNamespace(
        kernel_cache=tmp_path / "kc",
        ray_cpus=64,
        sitecustomize_dir=tmp_path / "runner" / "python",
        metrics_jsonl=tmp_path / "metrics.jsonl",
        events_jsonl=tmp_path / "events.jsonl",
        output_dir=tmp_path / "train",
    )


def test_forward_eval_requires_the_patch_markers_training_requires(tmp_path: Path) -> None:
    """A forward-only control must have run the patched TorchSpec that training runs.
    Its log must carry the same markers as ``training.required_markers``; the two marker tables must not drift."""
    from quark.experimental.speculative_decoding.dflash_family import training

    controls = _script("controls")
    assert controls.ALWAYS_REQUIRED_MARKERS == training.ALWAYS_REQUIRED_MARKERS
    assert controls.PATCH_MARKERS == training.PATCH_MARKERS
    env = controls.forward_eval_env(_forward_eval_args(tmp_path), {})
    required = controls.required_markers(env)
    assert required == training.required_markers(env)
    assert required[-2:] == ("[qsd] flex-dynamic armed", "[qsd] ray-amd-visible-devices armed")

    summary = {"source": "metrics_tee", "avg_loss": 1.2, "avg_acc": 0.7, "simulated_acc_len": 3.9, "acc": [0.9]}
    body = (
        "Loaded 63 initial draft tensors from /c/rt/model.safetensors; retained initialization for []\n"
        "Training completed: 1 steps\n"
    )
    armed = "".join(f"(pid=4881) {marker} (detail)\n" for marker in required)
    assert controls.forward_eval_problems(summary, armed + body, 0, timed_out=False, required=required)[0] == []
    unpatched = armed.replace("[qsd] flex-dynamic armed", "flex_attention compiled")
    problems, _ = controls.forward_eval_problems(summary, unpatched + body, 0, timed_out=False, required=required)
    assert problems == [
        "missing ['[qsd] flex-dynamic armed']: the Quark sitecustomize did not run or did not arm its patches "
        "(check PYTHONPATH, QSD_SITECUSTOMIZE=1 and the QSD_* switches)"
    ]
    # Without the sitecustomize nothing prints a marker; the default still demands the always-on ones.
    problems, _ = controls.forward_eval_problems(summary, body, 0, timed_out=False)
    assert len(problems) == 1 and all(marker in problems[0] for marker in controls.ALWAYS_REQUIRED_MARKERS)


@pytest.mark.parametrize("dropped", [None, "[qsd] ray-amd-visible-devices armed"])
def test_forward_eval_run_checks_the_markers_its_own_env_arms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dropped: str | None
) -> None:
    """``controls.py forward-eval`` end to end with a stand-in ``torchspec.train_entry``."""
    controls = _script("controls")
    fake = tmp_path / "site"
    (fake / "torchspec").mkdir(parents=True)
    (fake / "torchspec" / "__init__.py").write_text("")
    (fake / "torchspec" / "train_entry.py").write_text(
        "import json, os\n"
        "for marker in os.environ['QSD_TEST_MARKERS'].split('|'):\n"
        "    print(f'(pid=4881) {marker} (stand-in)')\n"
        "print('Loaded 63 initial draft tensors from /c/rt/model.safetensors; retained initialization for []')\n"
        "payload = {'eval/avg_loss': 1.2, 'eval/avg_acc': 0.7, 'eval/simulated_acc_len': 3.9, 'eval/acc_0': 0.9}\n"
        "with open(os.environ['QSD_METRICS_JSONL'], 'a') as handle:\n"
        "    handle.write(json.dumps(payload) + '\\n')\n"
        "print('Training completed: 1 steps')\n"
    )
    for name in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        monkeypatch.delenv(name, raising=False)
    required = controls.required_markers(controls.forward_eval_env(_forward_eval_args(tmp_path), {}))
    monkeypatch.setenv("QSD_TEST_MARKERS", "|".join(marker for marker in required if marker != dropped))
    config = tmp_path / "torchspec_forward_eval.yaml"
    config.write_text("{}\n")
    out = tmp_path / "forward_eval.json"
    code = controls.main(
        [
            "forward-eval",
            "--config",
            str(config),
            "--output-dir",
            str(tmp_path / "train"),
            "--checkpoints-dir",
            str(tmp_path / "train" / "checkpoints"),
            "--metrics-jsonl",
            str(tmp_path / "metrics.jsonl"),
            "--events-jsonl",
            str(tmp_path / "events.jsonl"),
            "--log",
            str(tmp_path / "logs" / "forward_eval.log"),
            "--kernel-cache",
            str(tmp_path / "kc"),
            "--sitecustomize-dir",
            str(fake),
            "--timeout",
            "300",
            "--out",
            str(out),
        ]
    )
    result = json.loads(out.read_text())
    assert result["eval"]["simulated_acc_len"] == 3.9 and result["facts"]["initial_draft_tensors"] == 63
    if dropped is None:
        assert code == 0 and result["status"] == "pass" and result["problems"] == []
    else:
        assert code == 1 and result["status"] == "fail"
        assert result["problems"] == [
            f"missing [{dropped!r}]: the Quark sitecustomize did not run or did not arm its patches (check "
            "PYTHONPATH, QSD_SITECUSTOMIZE=1 and the QSD_* switches)"
        ]


@pytest.mark.parametrize(
    ("switch", "mode", "passed"),
    [("1", "dynamic=True (patched)", True), ("1", "default", False), (None, "default", True)],
)
def test_gpu_gate_flex_probe_fails_when_the_flex_patch_did_not_arm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch: str | None, mode: str, passed: bool
) -> None:
    """With ``QSD_FLEX_DYNAMIC=1`` the gate's FlexAttention probe must report the patched compile.
    An unpatched ("default") compile fails the check; a manual run without the switch only records the mode."""
    gate = _script("gpu_gate")
    lengths = (1536, 1000)
    result = {"finite": True, "rel_err": {"out": 1e-3, "dq": 1e-3, "dk": 1e-3, "dv": 1e-3}}
    stdout = f"QSD_FLEX_MODE {mode}\n" + "".join(
        f"QSD_FLEX_START {n}\nQSD_FLEX_RESULT {json.dumps({**result, 'ctx_len': n})}\n" for n in lengths
    )
    monkeypatch.setattr(subprocess, "run", lambda cmd, **_kw: subprocess.CompletedProcess(cmd, 0, stdout, ""))
    if switch is None:
        monkeypatch.delenv(gate.FLEX_DYNAMIC_ENV, raising=False)
    else:
        monkeypatch.setenv(gate.FLEX_DYNAMIC_ENV, switch)
    args = gate.parse_args(
        ["--method", "dflash2", "--draft-config", "d.json", "--target", "/t", "--out", str(tmp_path / "g.json")]
        + ["--flex-probe-lengths", ",".join(str(n) for n in lengths)]
    )
    report = gate.GateReport(tmp_path / "g.json")
    assert gate.flex_reference_check(args, report) is passed
    check = report.checks[-1]
    assert check["name"] == "flex_attention_vs_dense_reference_multi_length" and check["passed"] is passed
    assert check["torchspec_flex_compile"] == mode
    assert check["expected_flex_compile"] == (gate.FLEX_PATCHED_MODE if switch else None)
    assert json.loads((tmp_path / "g.json").read_text())["failed_checks"] == ([] if passed else [check["name"]])


class _ProbeServer(BaseHTTPRequestHandler):
    """Minimal vLLM: /metrics with spec-decode counters, one chat completion per POST."""

    def log_message(self, *args: Any) -> None:
        return

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        server: Any = self.server
        labels = f'model_name="{server.model}"'
        lines = [f"vllm:num_requests_running{{{labels}}} 0.0", f"vllm:num_requests_waiting{{{labels}}} 0.0"]
        if server.spec:
            lines += [
                f"vllm:spec_decode_num_drafts_total{{{labels}}} {server.drafts}",
                f"vllm:spec_decode_num_draft_tokens_total{{{labels}}} {server.drafts * 7}",
                f"vllm:spec_decode_num_accepted_tokens_total{{{labels}}} {server.drafts}",
            ]
            lines += [
                f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{{labels},position="{i}"}} '
                f"{server.drafts if i == 0 else 0.0}"
                for i in range(7)
            ]
        body = ("\n".join(lines) + "\n").encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        server: Any = self.server
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert payload["temperature"] == 0.0 and payload["chat_template_kwargs"] == {"enable_thinking": False}
        server.drafts += 4.0
        body = json.dumps(
            {
                "choices": [
                    {"index": 0, "message": {"content": "Speculative decoding drafts."}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 8},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


@pytest.mark.parametrize("spec", [True, False])
def test_controls_probe_request_against_a_live_server(tmp_path: Path, spec: bool) -> None:
    controls = _script("controls")
    server: Any = ThreadingHTTPServer(("127.0.0.1", 0), _ProbeServer)
    server.model, server.spec, server.drafts = "qsd-run-ctrl", spec, 0.0
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        out = tmp_path / "probe.json"
        code = controls.main(
            [
                "probe-request",
                "--base-url",
                f"http://127.0.0.1:{server.server_address[1]}",
                "--model",
                "qsd-run-ctrl",
                "--idle-timeout",
                "5",
                "--out",
                str(out),
            ]
        )
    finally:
        server.shutdown()
        server.server_close()
    result = json.loads(out.read_text())
    if spec:
        assert code == 0 and result["status"] == "pass" and result["al"] == pytest.approx(2.0)
        assert result["delta"]["drafts"] == 4.0 and result["completion_tokens"] == 8
    else:  # a speculative probe against a server that never drafts is a failed load
        assert code == 1 and any("no speculative step" in p for p in result["problems"])


# --------------------------------------------------------------------------- controls: real TorchSpec (env-gated)

_PROBE_IMAGE = os.environ.get("QSD_TORCHSPEC_TEST_IMAGE", "qsd-specdec-dflash-rocm:probe")


def _torchspec_container(tmp_path: Path, mounts: Mapping[str, str], script: str, *args: str) -> str:
    """Run ``script`` in the CPU-only probe image (no devices, no network, labelled, removed on exit)."""
    torchspec = os.environ.get("QSD_TORCHSPEC_DIR")
    if not torchspec or not (Path(torchspec) / "tools" / "convert_to_torchspec.py").is_file():
        pytest.skip("set QSD_TORCHSPEC_DIR to a TorchSpec 076a738 checkout")
    if shutil.which("docker") is None:
        pytest.skip("docker is not available")
    if subprocess.run(["docker", "image", "inspect", _PROBE_IMAGE], capture_output=True, check=False).returncode:
        pytest.skip(f"image {_PROBE_IMAGE} is not present")
    user = docker_ops.current_user()
    command = [
        "docker", "run", "--rm", "--network", "none",
        "--name", f"qsd-{user}-integ-ctrl-{os.urandom(3).hex()}",
        "--label", f"qsd.owner={user}", "--label", "qsd.run_id=integ",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-e", "HOME=/tmp", "-e", f"USER={user}", "-e", f"LOGNAME={user}", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{torchspec}:/workspace/TorchSpec:ro",
        "-v", f"{_SCRIPTS}:/runner/scripts:ro",
        "-v", f"{tmp_path}:{tmp_path}",
        *[item for host, container in mounts.items() for item in ("-v", f"{host}:{container}:ro")],
        "-w", "/tmp", "--entrypoint", "python3", _PROBE_IMAGE, script, *args,
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=1800)
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-3000:]
    return result.stdout


def test_forward_eval_config_loads_in_torchspec(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """TorchSpec's own loader accepts the forward-only control config (no unknown key, valid DSpark setup)."""
    from quark.experimental.speculative_decoding.dflash_family import geometry, train_config

    resolved = _resolve(tmp_path, monkeypatch, method="dspark")
    draft = geometry.build_draft_config(resolved.algorithm)
    geometry.write_draft_config(tmp_path / "draft_config.json", draft)
    paths = train_config.LaunchPaths(
        target_model_path="/models/Qwen3-4B",
        draft_model_config=str(tmp_path / "draft_config.json"),
        train_data_path=str(tmp_path / "dev.parquet"),
        eval_data_path=str(tmp_path / "dev.parquet"),
        output_dir=str(tmp_path / "train"),
        wandb_dir=str(tmp_path / "wandb"),
        cache_dir=str(tmp_path / "cache"),
        load_path=None,
    )
    rendered = train_config.render(
        resolved,
        paths=paths,
        seed=0,
        draft_config=draft,
        weight_map=json.loads((resolved.paths.base_model_dir / "model.safetensors.index.json").read_text())[
            "weight_map"
        ],
        save_interval=1,
    )
    config = orchestrator.forward_eval_config(rendered, initial_draft=tmp_path / "export" / "model.safetensors")
    train_config.write_yaml(config, tmp_path / "forward_eval.yaml")
    (tmp_path / "check.py").write_text(
        "import json, sys\n"
        "from torchspec.config.train_config import config_to_flat_args, load_config\n"
        "from torchspec.models.draft.auto import AutoDraftModelConfig\n"
        "from torchspec.train_entry import _resolve_batch_size, _validate_and_configure_dflash\n"
        "args = config_to_flat_args(load_config(config_path=sys.argv[1] + '/forward_eval.yaml'))\n"
        "_resolve_batch_size(args)\n"
        "_validate_and_configure_dflash(args, AutoDraftModelConfig.from_file(sys.argv[1] + '/draft_config.json'))\n"
        "keys = ('initial_draft_model_path', 'learning_rate', 'num_train_steps', 'eval_interval', 'load_path')\n"
        "print('QSD ' + json.dumps({k: getattr(args, k, None) for k in keys}))\n"
    )
    out = _torchspec_container(tmp_path, {}, str(tmp_path / "check.py"), str(tmp_path))
    args = json.loads(next(line for line in out.splitlines() if line.startswith("QSD "))[4:])
    assert args == {
        "initial_draft_model_path": str(tmp_path / "export" / "model.safetensors"),
        "learning_rate": orchestrator.FORWARD_EVAL_LR,
        "num_train_steps": 1,
        "eval_interval": 1,
        "load_path": None,
    }


def test_official_dspark_round_trip_is_bitwise_with_real_torchspec(tmp_path: Path) -> None:
    """HF -> TorchSpec (convert_to_torchspec.py) -> HF (export_draft.py) reproduces every published tensor."""
    official, target = os.environ.get("QSD_OFFICIAL_DSPARK_DIR"), os.environ.get("QSD_QWEN3_4B_DIR")
    if os.environ.get("QSD_FULL_SCALE") != "1" or not official or not target:
        pytest.skip("needs QSD_FULL_SCALE=1, QSD_OFFICIAL_DSPARK_DIR and QSD_QWEN3_4B_DIR (about 1 min, 10 GB RAM)")
    from quark.experimental.speculative_decoding.config import DSPARK_QWEN3_4B_PLAN
    from quark.experimental.speculative_decoding.dflash_family import geometry

    geometry.write_draft_config(tmp_path / "draft.json", geometry.build_draft_config(DSPARK_QWEN3_4B_PLAN))
    mounts = {official: "/c/official", target: "/models/Qwen3-4B"}
    controls = "/runner/scripts/controls.py"
    _torchspec_container(
        tmp_path, mounts, controls, "torchspec-import", "--input", "/c/official", "--config", str(tmp_path / "draft.json"),
        "--output", str(tmp_path / "ts"), "--out", str(tmp_path / "import.json"),
        "--torchspec-dir", "/workspace/TorchSpec",
    )  # fmt: skip
    imported = json.loads((tmp_path / "import.json").read_text())
    assert (imported["matched"], imported["fresh_init"], imported["ignored"]) == (63, [], ["lm_head.weight"])
    _torchspec_container(
        tmp_path, mounts, "/runner/scripts/export_draft.py", "--method", "dspark",
        "--checkpoint", str(tmp_path / "ts" / "iter_0000001"), "--config", str(tmp_path / "draft.json"),
        "--target-model-path", "/models/Qwen3-4B", "--exports-root", str(tmp_path / "exports"),
        "--aux-layers", "1,9,17,25,33", "--result-json", str(tmp_path / "export.json"),
        "--torchspec-dir", "/workspace/TorchSpec",
    )  # fmt: skip
    export_dir = json.loads((tmp_path / "export.json").read_text())["export_dir"]
    _torchspec_container(
        tmp_path, mounts, controls, "compare-weights", "--reference", "/c/official", "--candidate", export_dir,
        "--out", str(tmp_path / "compare.json"),
    )  # fmt: skip
    compared = json.loads((tmp_path / "compare.json").read_text())
    assert compared["status"] == "pass" and compared["equal"] == 63 and compared["dropped"] == ["lm_head.weight"]


# --------------------------------------------------------------------------- adversarial-review regressions


def _no_gpu_work(runtime: FakeRuntime) -> bool:
    return not [e for e in runtime.events if e[0] in ("disk", "gpu", "launch", "gpujob")]


def _context(resolved: Any, tmp_path: Path) -> orchestrator.RunContext:
    return orchestrator.RunContext(
        resolved=resolved,
        identity=IDENTITY,
        runtime=FakeRuntime(),
        train_backend=FakeTrainBackend(),
        setup=_setup_manifest(resolved, tmp_path),
        assets=setup_env.find_assets(),
        report={"jobs": [], "gpu_checks": [], "disk_gates": [], "windows": []},
    )


def test_pinned_snapshot_is_downloaded_whole_and_reused_only_for_its_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = _resolve(
        tmp_path,
        monkeypatch,
    )
    ctx = _context(resolved, tmp_path)
    target = resolved.paths.controls_dir / "community-draft"
    pin = ("org/draft", "a" * 40)
    fetches = lambda: [j for j in ctx.runtime.jobs_by_role if j.role == "tool-ctrlfetch"]  # noqa: E731

    # An interrupted download (config.json landed, the weights did not) never takes the final name ...
    real_run_job = ctx.runtime.run_job

    def interrupted(identity: Any, job: Any) -> Any:
        real_run_job(identity, job)
        return orchestrator.JobResult(job.role, 1, (), None)

    monkeypatch.setattr(ctx.runtime, "run_job", interrupted)
    with pytest.raises(orchestrator.OrchestratorError, match="could not fetch org/draft"):
        orchestrator._fetch_snapshot(ctx, pin, target, "community_control")
    assert not target.exists() and len(fetches()) == 1
    monkeypatch.setattr(ctx.runtime, "run_job", real_run_job)

    # ... so the rerun downloads again, and records which revision it holds.
    assert orchestrator._fetch_snapshot(ctx, pin, target, "community_control") == target
    assert len(fetches()) == 2 and (target / "config.json").is_file()
    assert orchestrator._fetch_snapshot(ctx, pin, target, "community_control") == target
    assert len(fetches()) == 2

    # Another pinned revision, or a directory no marker vouches for, is moved aside and fetched again.
    orchestrator._fetch_snapshot(ctx, ("org/draft", "b" * 40), target, "community_control")
    assert len(fetches()) == 3 and len(list(target.parent.glob("community-draft.stale-*"))) == 1
    (target / orchestrator.SNAPSHOT_MARKER).unlink()
    orchestrator._fetch_snapshot(ctx, ("org/draft", "b" * 40), target, "community_control")
    assert len(fetches()) == 4 and len(list(target.parent.glob("community-draft.stale-*"))) == 2


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_data_reuse_is_bound_to_the_mixture_seed_and_sizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    def run(*args: Any, **kwargs: Any) -> Any:
        return _run(*args, method=method, **kwargs)

    _, _, _, resolved = run(tmp_path, monkeypatch, "execution.phases=data")
    report, runtime, _, _ = run(tmp_path, monkeypatch, "execution.phases=data")
    assert ("prepare_pool.py", "") not in runtime.jobs() and report["data"]["train_rows"] == 600_000
    # Another pool seed would rank another pool: the frozen one is never reused for it ...
    runtime = FakeRuntime()
    with pytest.raises(orchestrator.OrchestratorError, match="data.pool_seed: built with 0, this recipe needs 7"):
        run(
            tmp_path,
            monkeypatch,
            "execution.phases=data",
            "data.pool_seed=7",
            runtime=runtime,
        )
    assert _no_gpu_work(runtime)
    # ... not by a train-only run either.
    with pytest.raises(orchestrator.OrchestratorError, match="built for another recipe"):
        run(tmp_path, monkeypatch, "execution.phases=train", "data.pool_seed=7")
    # A pool built from other manifest content (an in-place edit under the same file name) is refused too.
    pool_manifest = resolved.paths.data_dir / "pool" / "pool_manifest.json"
    document = json.loads(pool_manifest.read_text())
    document["source_manifest"]["sha256"] = "0" * 64
    pool_manifest.write_text(json.dumps(document))
    with pytest.raises(
        orchestrator.OrchestratorError, match=rf"data-source manifest \({FROZEN_MANIFEST_FILE[method]}\)"
    ):
        run(tmp_path, monkeypatch, "execution.phases=data")


def test_a_draft_mixture_builds_only_its_pilot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch, "execution.phases=data", method="dflash2", draft_mixture=True)
    assert resolved.source_manifest_status == "draft" and resolved.data.pilot_size == 20_000
    runtime = FakeRuntime()
    runtime.kept_rows = 20_000
    report = orchestrator.run(
        resolved,
        runtime=runtime,
        train_backend=FakeTrainBackend(),
        setup_manifest=_setup_manifest(resolved, tmp_path),
        run_id=RUN_ID,
        user=USER,
    )
    pilot = resolved.paths.data_dir / "pilot" / resolved.source_manifest_sha256[:12]
    assert report["pilot"]["rows"] == 20_000 and (pilot / "final" / "data_manifest.json").is_file()
    assert report["pilot"]["source_manifest_sha256"] == resolved.source_manifest_sha256
    assert [_arg(a, "--prefix-sizes") for s, a in runtime.commands if s == "finalize_parquet.py"] == ["20000"]
    assert all(Path(_arg(a, "--out-dir")).is_relative_to(pilot) for s, a in runtime.commands if s == "prepare_pool.py")
    # The training pool is never built from a draft mixture, and nothing trains on one.
    assert not (resolved.paths.data_dir / "pool").exists() and not (resolved.paths.data_dir / "final").exists()
    train = _resolve(tmp_path, monkeypatch, method="dflash2", draft_mixture=True)
    runtime = FakeRuntime()
    with pytest.raises(orchestrator.ApprovalRequired, match="builds only its 20000-row pilot"):
        orchestrator.run(
            train,
            runtime=runtime,
            train_backend=FakeTrainBackend(),
            setup_manifest=_setup_manifest(train, tmp_path),
            run_id=RUN_ID,
            user=USER,
        )
    assert runtime.events == []


def _lineage_dir(tmp_path: Path, lineage_id: str = LINEAGE_ID) -> Path:
    """``execution.run_dir`` is the path of the run's lineage directory under ``<RUN_ROOT>/<method>/lineages/``."""
    return tmp_path / "run" / "dflash2" / "lineages" / lineage_id


def _stage_json(resolved: Any, lineage_id: str, status: str) -> None:
    _write(
        resolved.paths.lineage_root(lineage_id) / "stages" / DFLASH_STAGE_NAME / "stage.json",
        {"schema": "qsd_dflash_stage_v1", "method": "dflash2", "status": status},
    )


def test_rerunning_a_train_command_opens_a_new_lineage_and_warns_about_an_unfinished_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    resolved = _resolve(tmp_path, monkeypatch)
    failed = "dflash2-20261014T100000Z-0a0b0c"
    _stage_json(resolved, failed, "failed")
    with caplog.at_level("WARNING"):
        report, _, backend, _ = _run(tmp_path, monkeypatch, ALL_PHASES)
    assert backend.calls == ["run"] and "new_lineage_reason" not in report
    assert "an earlier one did not complete" in caplog.text and str(_lineage_dir(tmp_path, failed)) in caplog.text
    # A completed run, a running one (re-attached by the train phase) and a run that does not train never warn.
    other = _resolve(tmp_path / "other", monkeypatch, "training.n_epoch=5")
    for status in ("completed", "running"):
        _stage_json(other, LINEAGE_ID, status)
        caplog.clear()
        orchestrator.warn_new_lineage(other)
        assert caplog.text == ""
    _stage_json(other, LINEAGE_ID, "failed")
    exporting = _resolve(tmp_path / "other", monkeypatch, "execution.phases=export")
    caplog.clear()
    orchestrator.warn_new_lineage(exporting)
    assert caplog.text == ""
    resuming = _resolve(
        tmp_path / "other",
        monkeypatch,
        f"execution.run_dir={_lineage_dir(tmp_path / 'other')}",
        "execution.phases=train",
    )
    orchestrator.warn_new_lineage(resuming)
    assert caplog.text == ""
    with caplog.at_level("WARNING"):
        orchestrator.warn_new_lineage(other)
    assert "did not complete" in caplog.text


def test_a_completed_run_never_blocks_another_lineage_through_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _stage_json(_resolve(tmp_path, monkeypatch), "dflash2-20261014T100000Z-0a0b0c", "completed")
    with caplog.at_level("WARNING"):
        _, _, backend, _ = _run(tmp_path, monkeypatch, ALL_PHASES)
    assert backend.calls == ["run"] and "did not complete" not in caplog.text


def test_the_lineage_is_a_path_of_this_run_and_the_reason_argument_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(
        ValueError, match="is not a run of this training.output_dir"
    ):  # a bare id is not a path of this run
        _resolve(tmp_path, monkeypatch, f"execution.run_dir={LINEAGE_ID}", "execution.phases=export")
    with pytest.raises(ValueError, match="path of a run directory"):
        _resolve(tmp_path, monkeypatch, "execution.run_dir=/")
    with pytest.raises(ValueError, match="is not a run of this training.output_dir"):
        _resolve(tmp_path, monkeypatch, f"execution.run_dir={tmp_path / 'elsewhere' / LINEAGE_ID}")
    with pytest.raises(ValueError, match="execution.new_lineage_reason is removed"):
        _resolve(tmp_path, monkeypatch, "execution.new_lineage_reason=fixed")
    assert (
        _resolve(tmp_path, monkeypatch, f"execution.run_dir={_lineage_dir(tmp_path)}/").lineage.lineage_id == LINEAGE_ID
    )


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_the_data_phase_builds_the_whole_pool_of_every_recipe_without_the_exact_pool_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    """DFlash2's mixture is weighted (``quota_mode: weights``) and DSpark-4B's pool is a ranked sample: neither
    covers every surviving row, so ``prepare_pool.py`` must not insist on it; the epochs still span the whole pool."""
    report, runtime, _, resolved = _run(tmp_path, monkeypatch, "execution.phases=data", method=method)
    assert not resolved.exact_pool
    commands = dict(runtime.commands)
    pool_args, gen_args, final_args = (
        commands[name] for name in ("prepare_pool.py", "generate_onpolicy.py", "finalize_parquet.py")
    )
    assert "--whole-pool" not in pool_args and _arg(pool_args, "--pool-size") == "618000"
    assert _arg(gen_args, "--end") == "618000"
    assert "--whole-pool" in final_args and "--prefix-sizes" not in final_args
    assert report["data"]["train_rows"] == 600_000


def test_the_dflash2_27b_recipe_also_trains_on_the_whole_weighted_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, runtime, _, resolved = _run(tmp_path, monkeypatch, "execution.phases=data", method="dflash2", big=True)
    commands = dict(runtime.commands)
    assert not resolved.exact_pool and "--whole-pool" not in commands["prepare_pool.py"]
    assert "--whole-pool" in commands["finalize_parquet.py"] and "--prefix-sizes" not in commands["finalize_parquet.py"]


def test_the_pilot_of_a_draft_mixture_still_finalizes_a_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch, "execution.phases=data", method="dflash2", draft_mixture=True)
    runtime = FakeRuntime()
    runtime.kept_rows = 20_000
    orchestrator.run(
        resolved,
        runtime=runtime,
        train_backend=FakeTrainBackend(),
        setup_manifest=_setup_manifest(resolved, tmp_path),
        run_id=RUN_ID,
        user=USER,
    )
    final_args = dict(runtime.commands)["finalize_parquet.py"]
    assert _arg(final_args, "--prefix-sizes") == "20000" and "--whole-pool" not in final_args
    assert _arg(dict(runtime.commands)["generate_onpolicy.py"], "--end") == str(
        orchestrator.generation_end(20_000, 618_000)
    )


@pytest.mark.parametrize(("n_epoch", "kept"), [(1, 600_000), (3, 600_000), (7, 130_000)])
def test_the_finalized_pool_pins_the_steps_to_n_epoch_times_the_steps_of_one_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_epoch: int, kept: int
) -> None:
    _, runtime, _, resolved = _run(
        tmp_path, monkeypatch, "execution.phases=data", f"training.n_epoch={n_epoch}", runtime=_runtime_keeping(kept)
    )
    # Before the data phase an epoch spans the whole requested pool ...
    assert resolved.stage.train_rows == resolved.data.pool_size == 618_000
    ctx = _context(resolved, tmp_path)
    data = orchestrator.locate_data(ctx)
    # ... afterwards exactly the kept rows: n_epoch x floor(kept / GBS) steps of one cosine schedule.
    assert data is not None and data.train_rows == ctx.resolved.stage.train_rows == kept
    per_epoch = kept // ctx.resolved.stage.global_batch_size
    assert ctx.resolved.stage.steps_per_epoch == per_epoch
    assert ctx.resolved.stage.num_train_steps == n_epoch * per_epoch


def _runtime_keeping(kept: int) -> FakeRuntime:
    runtime = FakeRuntime()
    runtime.kept_rows = kept
    return runtime


def test_a_pool_too_small_for_the_step_floor_is_refused_after_the_data_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 5,000 kept rows at GBS 128 are 39 steps per epoch: one epoch is below the 100-step floor ...
    with pytest.raises(ValueError, match="needs >= 100"):
        _run(
            tmp_path / "one",
            monkeypatch,
            "execution.phases=data",
            "training.n_epoch=1",
            runtime=_runtime_keeping(5_000),
        )
    # ... three epochs over the same pool clear it (3 x 39 = 117 steps).
    _, _, _, resolved = _run(
        tmp_path / "three", monkeypatch, "execution.phases=data", "training.n_epoch=3", runtime=_runtime_keeping(5_000)
    )
    ctx = _context(resolved, tmp_path / "three")
    data = orchestrator.locate_data(ctx)
    assert data is not None and ctx.resolved.stage.num_train_steps == 3 * (5_000 // 128)


# --------------------------------------------------------------------------- train, then export and eval separately


def test_every_recipe_trains_by_default_and_never_exports_or_evaluates_on_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = [
        _resolve(tmp_path / "d4", monkeypatch, method="dspark"),
        _resolve(tmp_path / "f4", monkeypatch, method="dflash2"),
        _resolve(tmp_path / "f27", monkeypatch, method="dflash2", big=True),
        _resolve_qwen3_8_27b(tmp_path / "d27", monkeypatch),
    ]
    assert {item.phases for item in resolved} == {("data", "controls", "gate", "train")}
    report, runtime, backend, _ = _run(tmp_path / "run", monkeypatch)
    assert report["phases_completed"] == ["data", "controls", "gate", "train"] and report["status"] == "completed"
    assert backend.calls == ["run"]
    assert ("bench_spec.py", "aggregate") not in runtime.jobs()
    stage = resolved_stage_dir(tmp_path / "run", monkeypatch)
    assert not (stage / "exports").exists() and not (stage / "report.json").exists()
    assert "export" not in report and "eval" not in report and report["training"]["checkpoint_sha256"] == "c" * 64


def resolved_stage_dir(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    resolved = _resolve(root, monkeypatch)
    return resolved.paths.lineage_root(LINEAGE_ID) / "stages" / DFLASH_STAGE_NAME


def test_export_then_eval_are_separate_commands_on_the_lineage_of_the_train_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, _, backend, resolved = _run(tmp_path, monkeypatch)
    lineage_arg = f"execution.run_dir={_lineage_dir(tmp_path)}"
    stage = resolved.paths.lineage_root(LINEAGE_ID) / "stages" / DFLASH_STAGE_NAME
    assert not (stage / "report.json").exists()

    report, runtime, backend, _ = _run(tmp_path, monkeypatch, "execution.phases=export", lineage_arg)
    assert report["status"] == "completed" and backend.calls == ["locate"]
    assert ("export_draft.py", "") in runtime.jobs() and ("bench_spec.py", "aggregate") not in runtime.jobs()
    assert (stage / "exports" / "0123456789abcdef" / "export_manifest.json").is_file()

    report, runtime, backend, _ = _run(tmp_path, monkeypatch, "execution.phases=eval,report", lineage_arg)
    assert backend.calls == ["locate"] and ("export_draft.py", "") not in runtime.jobs()
    assert report["status"] == "evaluated" and report["gates"]["quality"]["verdict"] == "reported"
    assert (stage / "report.json").is_file() and "eval_sessions" not in report


class _FailingTrainBackend(FakeTrainBackend):
    """A train run that fails its training criteria (the real backend raises with the verdict)."""

    def run_stage(self, ctx: orchestrator.RunContext) -> orchestrator.TrainOutcome:
        self.calls.append("run")
        raise orchestrator.OrchestratorError(
            "the run of lineage x trained to the end but failed its training criteria: losses_finite"
        )


def test_a_train_run_that_fails_stops_before_export_and_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = FakeRuntime()
    backend = _FailingTrainBackend()
    with pytest.raises(orchestrator.OrchestratorError, match="failed its training criteria"):
        _run(tmp_path, monkeypatch, ALL_PHASES, runtime=runtime, backend=backend)
    assert backend.calls == ["run"]  # no retry: a failed run is another lineage, never an automatic second attempt
    assert ("bench_spec.py", "aggregate") not in runtime.jobs()
    assert not (tmp_path / "run" / "dflash2" / "lineages").exists()
    resolved = _resolve(tmp_path, monkeypatch)
    report = json.loads((resolved.paths.method_root / "runs" / RUN_ID / "report.json").read_text())
    assert report["status"] == "failed" and report["phases_completed"] == ["data", "controls", "gate"]


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_training_needs_the_frozen_gate_spec_and_this_recipes_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    def run(*args: Any, **kwargs: Any) -> Any:
        return _run(*args, method=method, **kwargs)

    tune = RECIPE_TUNABLE[method]
    run(tmp_path, monkeypatch, "execution.phases=data")
    runtime = FakeRuntime()
    with pytest.raises(orchestrator.OrchestratorError, match="no frozen Gate Spec"):
        run(tmp_path, monkeypatch, "execution.phases=train", runtime=runtime)
    assert _no_gpu_work(runtime)
    _, _, _, resolved = run(tmp_path, monkeypatch, "execution.phases=controls,gate")
    # A draft-shaping tunable changed after the controls: its export and GPU gate were never probed.
    runtime = FakeRuntime()
    with pytest.raises(orchestrator.OrchestratorError, match="untrained_export, gpu_gate ran for another draft"):
        run(
            tmp_path,
            monkeypatch,
            "execution.phases=train",
            tune,
            runtime=runtime,
        )
    assert _no_gpu_work(runtime)
    report, runtime, backend, _ = run(tmp_path, monkeypatch, "execution.phases=train")
    assert backend.calls == ["run"] and [g["label"] for g in report["gpu_checks"]] == ["train"]
    # The train disk gate counts the eval hidden-state cache TorchSpec writes before step 1.
    (train_gate,) = [d for d in report["disk_gates"] if d.get("phase") == "train"]
    assert train_gate["predicted_peak_bytes"] == orchestrator.predicted_peak_bytes("train", resolved)
    # A Gate Spec whose sidecar survives is never frozen again.
    (resolved.paths.gate_dir / "gate_spec.json").unlink()
    with pytest.raises(
        orchestrator.OrchestratorError, match="records a frozen Gate Spec but gate_spec.json is missing"
    ):
        run(tmp_path, monkeypatch, "execution.phases=gate")


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_controls_rerun_the_steps_a_recipe_change_affects_after_the_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    def run(*args: Any, **kwargs: Any) -> Any:
        return _run(*args, method=method, **kwargs)

    tune = RECIPE_TUNABLE[method]
    _, _, _, resolved = run(tmp_path, monkeypatch, "execution.phases=data,controls,gate")
    controls = resolved.paths.controls_dir
    _, runtime, _, changed = run(tmp_path, monkeypatch, "execution.phases=controls", tune)
    jobs = runtime.jobs()
    assert {("controls.py", "init-checkpoint"), ("controls.py", "gpu-gate")} <= set(jobs)
    assert (("controls.py", "forward-eval") in jobs) == (method == "dspark")
    assert ("controls.py", "torchspec-import") not in jobs  # the round trip of the official draft is recipe-free
    assert not [a for s, a in runtime.commands if s == "bench_spec.py" and a[0] == "speed-window"]  # frozen backends
    inputs = json.loads((controls / "untrained_export" / "result.json").read_text())["inputs"]
    assert inputs["draft_identity_sha256"] == changed.draft_identity_sha256 != resolved.draft_identity_sha256
    assert orchestrator.stale_control_steps(_context(changed, tmp_path)) == []
    assert orchestrator.stale_control_steps(_context(resolved, tmp_path)) == ["untrained_export", "gpu_gate"]
    # An unchanged rerun reuses every step and keeps the report byte for byte.
    before = _sha(controls / SUITE / "controls_report.json")
    _, runtime, _, _ = run(tmp_path, monkeypatch, "execution.phases=controls", tune)
    assert not [job for job in runtime.jobs() if job[0] == "controls.py"]
    assert _sha(controls / SUITE / "controls_report.json") == before


def test_a_mixture_that_is_not_frozen_never_trains(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch, method="dspark")
    assert resolved.source_manifest_status == "frozen" and "train" in resolved.phases
    with pytest.raises(orchestrator.ApprovalRequired, match="only a frozen mixture builds data or trains"):
        orchestrator.check_mixture_frozen(dataclasses.replace(resolved, source_manifest_status="draft"))
    controls = _resolve(tmp_path, monkeypatch, "execution.phases=controls,gate", method="dspark")
    orchestrator.check_mixture_frozen(dataclasses.replace(controls, source_manifest_status="draft"))


@pytest.mark.parametrize("interrupt", [False, True], ids=["step-fails", "interrupted"])
def test_failed_controls_rerun_keeps_the_passed_report_and_blocks_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: bool
) -> None:
    _, _, _, resolved = _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate")
    controls = resolved.paths.controls_dir
    report_path, sidecar, failure = (
        controls / SUITE / "controls_report.json",
        controls / SUITE / "controls_report.sha256",
        controls / SUITE / "controls_report.failed.json",
    )
    before = (_sha(report_path), sidecar.read_text())
    assert before[0] == before[1].split()[0] and not failure.exists()

    # A rerun on a changed draft either fails in a step or is interrupted (Ctrl-C, a transient Docker error).
    runtime = FakeRuntime()
    runtime.controls["gpu-gate"] = {"status": "fail", "problems": ["gate fell over"]}
    if interrupt:

        def interrupted(ctx: Any, step_dir: Path) -> dict[str, Any]:
            raise KeyboardInterrupt

        monkeypatch.setattr(orchestrator, "_step_gpu_gate", interrupted)
    expected = KeyboardInterrupt if interrupt else orchestrator.OrchestratorError
    with pytest.raises(expected):
        _run(
            tmp_path,
            monkeypatch,
            "execution.phases=controls",
            "dflash2.selector_rank=128",
            runtime=runtime,
        )
    monkeypatch.undo()

    # The passed report, its sidecar (and so the sha256 a frozen Gate Spec recorded) are untouched; the failure
    # is a file of its own.
    assert (_sha(report_path), sidecar.read_text()) == before
    failed = json.loads(failure.read_text())
    assert failed["status"] == "fail"
    assert ("KeyboardInterrupt" if interrupt else "gate fell over") in failed["error"]

    # Until a rerun passes, nothing that needs passed controls runs, whichever recipe it names.
    for override in ((), ("dflash2.selector_rank=128",)):
        runtime = FakeRuntime()
        with pytest.raises(orchestrator.OrchestratorError, match="latest controls run failed"):
            _run(tmp_path, monkeypatch, "execution.phases=train", *override, runtime=runtime)
        assert _no_gpu_work(runtime)

    # The controls phase itself still reruns (steps that passed are reused) and a pass replaces the failure.
    _run(
        tmp_path,
        monkeypatch,
        "execution.phases=controls",
        "dflash2.selector_rank=128",
    )
    assert not failure.exists()
    assert json.loads(report_path.read_text())["status"] == "pass"
    assert sidecar.read_text().split()[0] == _sha(report_path)


def test_failed_first_controls_run_still_writes_a_failed_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = FakeRuntime()
    runtime.controls["gpu-gate"] = {"status": "fail", "problems": ["gate fell over"]}
    with pytest.raises(orchestrator.OrchestratorError, match="control gpu_gate failed"):
        _run(
            tmp_path,
            monkeypatch,
            "execution.phases=data,controls",
            runtime=runtime,
        )
    resolved = _resolve(
        tmp_path,
        monkeypatch,
    )
    controls = resolved.paths.controls_dir
    assert json.loads((controls / SUITE / "controls_report.json").read_text())["status"] == "fail"
    assert not (controls / SUITE / "controls_report.sha256").exists()
    assert not (controls / SUITE / "controls_report.failed.json").exists()


def test_dflash2_gate_needs_its_controls_and_a_named_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    runtime = FakeRuntime()
    with pytest.raises(orchestrator.OrchestratorError, match="run execution.phases=controls first"):
        _run(tmp_path, monkeypatch, "execution.phases=gate", method="dflash2", runtime=runtime)
    resolved = _resolve(tmp_path, monkeypatch, method="dflash2")
    assert not (resolved.paths.gate_dir / "gate_spec.json").exists()
    _write(
        resolved.paths.gate_dir / "serving_backends.json",
        {"baseline": {"attention_backend": None, "aiter": None}, "spec": {"attention_backend": "ROCM_ATTN"}},
    )
    with pytest.raises(orchestrator.OrchestratorError, match="the baseline arm names no attention_backend"):
        orchestrator.serving_backends(resolved.paths.gate_dir)


def test_serving_backends_need_a_named_baseline_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = _resolve(tmp_path, monkeypatch, method="dspark")
    _write(
        resolved.paths.gate_dir / "serving_backends.json",
        {"baseline": {"attention_backend": None, "aiter": None}, "spec": {"attention_backend": "ROCM_ATTN"}},
    )
    with pytest.raises(orchestrator.OrchestratorError, match="the baseline arm names no attention_backend"):
        orchestrator.serving_backends(resolved.paths.gate_dir)


class _StoppableAttachingBackend(_AttachingBackend):
    def __init__(self, identity: RunIdentity) -> None:
        super().__init__(identity)
        self.stopped: list[str] = []

    def stop_attachable(self, ctx: orchestrator.RunContext, target: Any, *, reason: str) -> str:
        self.stopped.append(reason)
        return "stopped qsd-tester-dflash2-train-x (docker stop -t 120); ALERT.json written"


def test_a_refused_reattach_stops_the_training_container_instead_of_leaving_it_unwatched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate")
    earlier = RunIdentity(USER, "dflash2", "dflash2-20261014T110000-0f0f")
    backend = _StoppableAttachingBackend(earlier)
    with pytest.raises(orchestrator.OrchestratorError, match="external GPU load.*stopped qsd-tester-dflash2-train-x"):
        _run(
            tmp_path,
            monkeypatch,
            "execution.phases=train",
            runtime=FakeRuntime(foreign_gpus=[3]),
            backend=backend,
        )
    assert backend.calls == [] and "external GPU load" in backend.stopped[0]
    # Re-attaching applies no fresh-stage disk peak (the attached watchdog's live floor decides) ...
    report, _, backend, _ = _run(tmp_path, monkeypatch, "execution.phases=train", backend=_AttachingBackend(earlier))
    assert backend.calls == ["run"] and report["disk_gates"][0]["skipped"].startswith("re-attach")
    # ... and a refusal for any other reason also stops the container first.
    (tmp_path / "run" / "dflash2" / "gate" / SUITE / "gate_spec.json").write_text("{}")
    backend = _StoppableAttachingBackend(earlier)
    with pytest.raises(orchestrator.OrchestratorError, match="changed after it was frozen.*stopped"):
        _run(
            tmp_path,
            monkeypatch,
            "execution.phases=train",
            f"execution.run_dir={_lineage_dir(tmp_path)}",
            backend=backend,
        )
    assert backend.stopped


def test_a_transient_error_in_the_reattach_preflight_leaves_the_training_container_running(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate")
    earlier = RunIdentity(USER, "dflash2", "dflash2-20261014T110000-0f0f")
    runtime = FakeRuntime()

    def gpu_check(identity: RunIdentity, gpus: Sequence[int]) -> docker_ops.GpuLoadReport:
        raise RuntimeError("docker daemon hiccup")

    runtime.gpu_check = gpu_check  # type: ignore[method-assign]
    backend = _StoppableAttachingBackend(earlier)
    with caplog.at_level("WARNING"), pytest.raises(RuntimeError, match="docker daemon hiccup"):
        _run(tmp_path, monkeypatch, "execution.phases=train", runtime=runtime, backend=backend)
    # Only a deterministic refusal stops a run that may have trained for hours; the next run re-attaches.
    assert backend.stopped == [] and backend.calls == []
    assert "rerun the same command to re-attach" in caplog.text


def test_eval_serves_only_a_revalidated_export_of_the_stage_final(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate,train,export")
    report, runtime, _, resolved = _run(
        tmp_path,
        monkeypatch,
        "execution.phases=eval,report",
        f"execution.run_dir={_lineage_dir(tmp_path)}",
    )
    validate = [a for s, a in runtime.commands if s == "validate_export.py"]
    assert len(validate) == 1 and "--require-manifest" in validate[0]
    assert report["export"]["validation_report"].endswith("export/revalidation_report.json")
    manifest = (
        resolved.paths.lineage_root(LINEAGE_ID)
        / "stages"
        / DFLASH_STAGE_NAME
        / "exports/0123456789abcdef/export_manifest.json"
    )
    document = json.loads(manifest.read_text())
    # An export whose model tree no longer matches the checkpoint (or of another checkpoint) is never served.
    for field, value in (("model_tree_sha256", "0" * 64), ("iter_dir", "/elsewhere/iter_0000001")):
        manifest.write_text(
            json.dumps({**document, "source_checkpoint": {**document["source_checkpoint"], field: value}})
        )
        with pytest.raises(
            orchestrator.OrchestratorError, match="no export of the stage-final checkpoint iter_0000125"
        ):
            _run(
                tmp_path,
                monkeypatch,
                "execution.phases=eval,report",
                f"execution.run_dir={_lineage_dir(tmp_path)}",
            )


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_c32_report_only_needs_the_calibration_to_show_c32_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, method: str
) -> None:
    def run(*args: Any, **kwargs: Any) -> Any:
        return _run(*args, method=method, **kwargs)

    approval = ("gate.speed.c32_report_only=true", "gate.speed.c32_report_only_approval=approved by the user")
    run(tmp_path, monkeypatch, "execution.phases=data,controls")
    if method == "dflash2":
        # No public control to measure an upper bound with: the recorded approval is the evidence.
        _, _, _, resolved = run(tmp_path, monkeypatch, "execution.phases=gate", *approval)
        spec = json.loads((resolved.paths.gate_dir / "gate_spec.json").read_text())
        evidence = spec["serving"]["c32_report_only_evidence"]
        assert evidence["basis"].startswith("approval only") and evidence["approval"] == "approved by the user"
        assert "speedup" not in evidence
        return
    # The official control reaches C32 on the calibrated backends (~2.5x): C32 stays a hard gate.
    with pytest.raises(orchestrator.OrchestratorError, match="C32 is reachable"):
        run(tmp_path, monkeypatch, "execution.phases=gate", *approval)
    # Calibrated below 1.00x at C32 (a fresh run root), the approved demotion is frozen with its evidence.
    other = tmp_path / "other"
    runtime = FakeRuntime()
    runtime.spec_scale = {32: 0.3}
    _, _, _, resolved = run(other, monkeypatch, "execution.phases=data,controls,gate", *approval, runtime=runtime)
    spec = json.loads((resolved.paths.gate_dir / "gate_spec.json").read_text())
    evidence = spec["serving"]["c32_report_only_evidence"]
    assert evidence["speedup"] == pytest.approx(C32_UNREACHABLE_SPEEDUP[method], rel=0.02) and evidence["floor"] == 1.0
    assert spec["serving"]["target_model"]["revision"] == pins.QWEN3_4B_REVISION


def test_gate_spec_records_and_checks_the_target_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, _, _, resolved = _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate")
    spec = json.loads((resolved.paths.gate_dir / "gate_spec.json").read_text())
    assert spec["serving"]["target_model"] == {
        "hf_id": pins.QWEN3_4B_HF_ID,
        "revision": pins.QWEN3_4B_REVISION,
        "files_sha256": {"config.json": "x"},
    }
    ctx = _context(resolved, tmp_path)
    assert orchestrator._frozen_gate(ctx) is not None
    ctx.setup = {**ctx.setup, "model": {**ctx.setup["model"], "files": {"config.json": "y"}}}
    with pytest.raises(orchestrator.OrchestratorError, match="other file hashes than the snapshot"):
        orchestrator._frozen_gate(ctx)


def test_data_servers_check_their_gpu_and_take_their_port_right_before_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, runtime, _, _ = _run(tmp_path, monkeypatch, "execution.phases=data")
    events = [e for e in runtime.events if e[0] in ("gpu", "launch")]
    assert events[0] == ("gpu", tuple(range(8)), True)
    for index in range(8):
        launch = next(i for i, e in enumerate(events) if e[0] == "launch" and e[1] == f"gen{index}")
        assert events[launch - 1] == ("gpu", (index,), True)
    assert [c["label"] for c in report["gpu_checks"]][1:] == [f"data:gen{index}" for index in range(8)]


def test_projected_cost_is_shown_and_an_approved_quota_is_enforced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report, *_ = _run(tmp_path, monkeypatch, "execution.phases=data")
    data = report["projection"]["phases"]["data"]
    assert data["gpus"] == 8 and data["gpu_hours"] > 0 and report["projection"]["approved_gpu_hours"] is None
    runtime = FakeRuntime()
    with pytest.raises(orchestrator.ApprovalRequired, match="above the approved execution.approved_gpu_hours=0.5"):
        _run(
            tmp_path,
            monkeypatch,
            ALL_PHASES,
            "execution.approved_gpu_hours=0.5",
            runtime=runtime,
        )
    assert runtime.events == [("cleanup", RUN_ID)]
    report, *_ = _run(tmp_path, monkeypatch, ALL_PHASES, "execution.approved_gpu_hours=500")
    assert report["projection"]["phases"]["data"]["basis"] == "frozen pool reused"
    assert report["projection"]["gpu_hours"] <= 500 and report["status"] == "evaluated"


def test_inconclusive_speed_gets_more_abba_rounds_up_to_the_frozen_cap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate")
    runtime = FakeRuntime()
    # C1 inconclusive once (then pass); C8 inconclusive every time until the cap of 2 x 5 rounds.
    runtime.compare_decisions = ["inconclusive", "pass", *["inconclusive"] * 3, "pass"]
    report, runtime, _, _ = _run(
        tmp_path,
        monkeypatch,
        "execution.phases=export,eval,report",
        f"execution.run_dir={_lineage_dir(tmp_path)}",
        runtime=runtime,
    )
    assert report["speed_extensions"] == [
        {"pass": "speed", "concurrency": 1, "rounds": 5, "minimum": 3, "decision": "pass"},
        {"pass": "speed", "concurrency": 8, "rounds": 9, "minimum": 5, "decision": "inconclusive"},
    ]
    labels = {w["label"] for w in report["windows"]}
    assert {"speed-abba-c1-r3-spec", "speed-abba-c1-r4-baseline", "speed-abba-c8-r8-spec"} <= labels
    assert "speed-abba-c8-r9-spec" not in labels and "speed-abba-c32-r5-spec" not in labels
    # The load-invariance windows' own validity is carried to the report next to their AL.
    assert [entry["valid"] for entry in report["load_invariance"]] == [True, True, True]
    # Report-only T=1 GSM8K accuracy on both arms, compared and handed to aggregate.
    t1 = [a for s, a in runtime.commands if s == "gsm8k_eval.py" and a[0] == "run" and "--samples" in a]
    assert sorted(_arg(a, "--arm") for a in t1) == ["baseline", "spec"]
    assert all((_arg(a, "--temperature"), _arg(a, "--samples"), _arg(a, "--top-k")) == ("1.0", "2", "-1") for a in t1)
    aggregate = next(a for s, a in runtime.commands if s == "bench_spec.py" and a[0] == "aggregate")
    assert any(item.startswith("gsm8k_t1=") for item in aggregate[aggregate.index("--report-only") + 1 :])


def test_failed_requests_on_speculative_timing_windows_are_correctness_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runtime = FakeRuntime()
    runtime.spec_window_errors = 1
    report, runtime, _, resolved = _run(tmp_path, monkeypatch, ALL_PHASES, runtime=runtime)
    # The window was discarded and retried, but its failed request was kept for the C gate.
    (error,) = report["speed_request_errors"]
    assert error["label"] == "speed-abba-c1-r0-spec" and error["errors"] == 1 and error["attempt"] == 1
    assert [w["valid"] for w in report["windows"] if w["label"] == "speed-abba-c1-r0-spec"] == [False, True]
    aggregate = next(a for s, a in runtime.commands if s == "bench_spec.py" and a[0] == "aggregate")
    evidence = json.loads(Path(_arg(aggregate, "--speed-errors")).read_text())
    assert evidence["windows"] == report["speed_request_errors"]


def test_vram_wait_counts_only_the_stopped_containers_processes(tmp_path: Path) -> None:
    ours, foreign = "a" * 64, "f" * 64
    roots = make_sysfs(
        tmp_path,
        gpus=[(1001, 128)],
        procs={77: ("python3", {1001: 240 * docker_ops.GB}), 88: ("sglang", {1001: 205 * docker_ops.GB})},
    )
    (roots["proc_root"] / "77" / "cgroup").write_text(f"0::/system.slice/docker-{ours}.scope\n")
    (roots["proc_root"] / "88" / "cgroup").write_text(f"0::/system.slice/docker-{foreign}.scope\n")
    vram = roots["kfd_root"] / "proc" / "77" / "vram_1001"
    ticks = iter(range(100))

    def sleep(_s: float) -> None:
        vram.write_text("0\n")  # our dying engine lets go; the foreign job keeps its 205 GB

    kwargs = {"kfd_root": roots["kfd_root"], "proc_root": roots["proc_root"], "clock": lambda: float(next(ticks))}
    assert serving.container_kfd_pids(ours, kfd_root=roots["kfd_root"], proc_root=roots["proc_root"]) == {77}
    assert serving.wait_vram_released([0], container_id=ours, sleep=sleep, **kwargs) == {0: 0}  # type: ignore[arg-type]
    # Without a container id every process counts (the conservative legacy wait), and a stuck GPU raises.
    with pytest.raises(serving.VramNotReleasedError, match="GPU 0: 205.0 GB"):
        serving.wait_vram_released([0], timeout_s=2, sleep=lambda _s: None, **kwargs)  # type: ignore[arg-type]


def test_a_finished_gpu_job_is_kept_when_vram_stays_held(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str | None] = []

    def stuck(gpus: Sequence[int], *, container_id: str | None = None, **kwargs: Any) -> dict[int, int]:
        calls.append(container_id)
        raise serving.VramNotReleasedError("GPU 0: 3.0 GB still in use")

    monkeypatch.setattr(serving, "wait_vram_released", stuck)
    docker = FakeDocker()
    runtime = orchestrator.DockerRuntime(runner=docker, render_gid=993)
    job = orchestrator.ContainerJob(
        role="ctrl-gpugate", image="sha256:derived", command=("/runner/scripts/controls.py", "gpu-gate"), gpus=(0,)
    )
    result = runtime.run_job(IDENTITY, job)
    assert result.exit_code == 0 and calls and calls[0] not in (None, "")


def test_controls_gpu_gate_runs_every_length_under_the_training_patches(tmp_path: Path) -> None:
    controls = _script("controls")
    stub = tmp_path / "gate_stub.py"
    stub.write_text(
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "out, length = args[args.index('--out') + 1], int(args[args.index('--seq-len') + 1])\n"
        "keys = ('QSD_SITECUSTOMIZE', 'QSD_FLEX_DYNAMIC')\n"
        "passed = length != 8192\n"
        "report = {'passed': passed, 'failed_checks': [] if passed else ['forward_backward_compiled'],\n"
        "          'env': {k: os.environ.get(k) for k in keys}, 'pythonpath': os.environ['PYTHONPATH']}\n"
        "open(out, 'w').write(json.dumps(report))\n"
        "sys.exit(0 if passed else 1)\n"
    )
    draft = tmp_path / "draft_config.json"
    draft.write_text("{}")
    step = tmp_path / "gpu_gate"
    sitecustomize = tmp_path / "runner" / "python"
    argv = [
        "gpu-gate",
        "--method",
        "dspark",
        "--draft-config",
        str(draft),
        "--target",
        "/models/Qwen3-4B",
        "--seq-lens",
        "1024,8192",
        "--out-dir",
        str(step),
        "--kernel-cache",
        str(tmp_path / "kernel-cache"),
        "--gate-script",
        str(stub),
        "--chown",
        f"{os.getuid()}:{os.getgid()}",
        "--sitecustomize-dir",
        str(sitecustomize),
        "--out",
        str(step / "gpu_gate.json"),
    ]
    assert controls.main(argv) == 1
    result = json.loads((step / "gpu_gate.json").read_text())
    assert result["status"] == "fail" and [run["passed"] for run in result["runs"]] == [True, False]
    assert result["problems"] == ["L8192: exit 1, failed checks ['forward_backward_compiled'] (see gpu_gate_L8192.log)"]
    report = json.loads((step / "gpu_gate_L1024.json").read_text())
    assert report["env"] == {"QSD_SITECUSTOMIZE": "1", "QSD_FLEX_DYNAMIC": "1"}
    assert report["pythonpath"].split(os.pathsep)[0] == str(sitecustomize)
    # DSpark has no DFlash2 observable to arm; a DFlash2 gate arms it.
    parser = controls.build_parser()
    env = controls.gpu_gate_env(parser.parse_args(argv), {})
    assert "QSD_DFLASH2_COMPONENTS" not in env and env["QSD_FLEX_DYNAMIC"] == "1"
    env = controls.gpu_gate_env(parser.parse_args([*argv[:2], "dflash2", *argv[3:]]), {})
    assert env["QSD_DFLASH2_COMPONENTS"] == "1" and env["QSD_FLEX_DYNAMIC"] == "1"


def test_forward_eval_control_never_leaves_its_eval_cache_behind(tmp_path: Path) -> None:
    controls = _script("controls")
    cache = tmp_path / "forward_eval" / "torchspec_cache" / "eval_cache" / "0123456789ab"
    cache.mkdir(parents=True)
    (cache / "eval_rank_0.pt").write_bytes(b"x" * 64)
    (tmp_path / "forward_eval" / "metrics.jsonl").write_text("{}\n")
    removed = controls.remove_eval_caches(tmp_path / "forward_eval")
    assert removed == [str(cache.parent)] and not cache.parent.exists()
    assert (tmp_path / "forward_eval" / "metrics.jsonl").is_file()
    parsed = controls.build_parser().parse_args(
        [
            "forward-eval",
            "--config",
            "c.yaml",
            "--output-dir",
            "o",
            "--checkpoints-dir",
            "o/checkpoints",
            "--metrics-jsonl",
            "m.jsonl",
            "--events-jsonl",
            "e.jsonl",
            "--log",
            "l.log",
            "--kernel-cache",
            "k",
            "--chown-root",
            str(tmp_path / "forward_eval"),
        ]
    )
    assert parsed.chown_root == tmp_path / "forward_eval"


def test_an_export_can_be_evaluated_again_and_the_rerun_reason_is_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate")
    lineage_arg = f"execution.run_dir={_lineage_dir(tmp_path)}"
    report, *_ = _run(tmp_path, monkeypatch, "execution.phases=export,eval,report", lineage_arg)
    assert report["status"] == "evaluated" and "eval_sessions" not in report
    runtime = FakeRuntime()
    report, *_ = _run(tmp_path, monkeypatch, "execution.phases=eval,report", lineage_arg, runtime=runtime)
    assert report["status"] == "evaluated" and [e for e in runtime.events if e[0] == "launch"]
    assert not (Path(report["training"]["stage_dir"]) / "eval_sessions.jsonl").exists()
    with pytest.raises(ValueError, match="execution.eval_rerun_reason is removed"):
        _resolve(tmp_path, monkeypatch, "execution.eval_rerun_reason=why")


def test_one_run_is_evaluated_on_every_suite_without_rebuilding_its_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run and its checkpoint are not bound to a suite: the same export is evaluated on Spec-Bench and DeepSpec."""
    _run(tmp_path, monkeypatch, "execution.phases=data,controls,gate")
    lineage_arg = f"execution.run_dir={_lineage_dir(tmp_path)}"
    report, *_ = _run(tmp_path, monkeypatch, "execution.phases=export,eval,report", lineage_arg)
    assert report["status"] == "evaluated" and report["gate_spec"]["suite"] == "spec-bench"
    # Switching the suite reuses the data (decontaminated against every suite) and the shared controls.
    runtime = FakeRuntime()
    report, _, _, resolved = _run(
        tmp_path, monkeypatch, "execution.phases=data,controls,gate", "gate.suite=deepspec", runtime=runtime
    )
    assert report["status"] == "completed"
    assert ("prepare_pool.py", "") not in runtime.jobs() and ("generate_onpolicy.py", "") not in runtime.jobs()
    assert ("controls.py", "init-checkpoint") not in runtime.jobs()  # the untrained export is suite-independent
    assert resolved.paths.gate_dir == resolved.paths.gate_root / "deepspec"
    runtime = FakeRuntime()
    report, *_ = _run(
        tmp_path, monkeypatch, "execution.phases=eval,report", lineage_arg, "gate.suite=deepspec", runtime=runtime
    )
    assert report["status"] == "evaluated" and report["gate_spec"]["suite"] == "deepspec"
    # DeepSpec is single-turn: no pass runs every turn.
    assert not [a for s, a in runtime.commands if s == "bench_spec.py" and "--multi-turn" in a]
    for suite in ("spec-bench", "deepspec"):
        assert (resolved.paths.gate_root / suite / "gate_spec.json").is_file()


def test_a_pool_not_decontaminated_against_every_suite_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, runtime, _, resolved = _run(tmp_path, monkeypatch, "execution.phases=data")
    (prepare,) = [a for name, a in runtime.commands if name == "prepare_pool.py"]
    assert _args(prepare, "--gate-suite-index") == [
        str(resolved.paths.suite_sources_dir(s)) for s in DFLASH_EVAL_SUITES
    ]
    pool_manifest = tmp_path / "run" / "dflash2" / "data" / "pool" / "pool_manifest.json"
    manifest = json.loads(pool_manifest.read_text())
    pool_manifest.write_text(json.dumps({key: value for key, value in manifest.items() if key != "gate_index"}))
    with pytest.raises(orchestrator.OrchestratorError, match="not decontaminated against every evaluation suite"):
        _run(tmp_path, monkeypatch, "execution.phases=data")
    manifest["gate_index"]["files"] = {"spec-bench/question.jsonl": "0" * 64}
    pool_manifest.write_text(json.dumps(manifest))
    with pytest.raises(orchestrator.OrchestratorError, match="evaluation-suite sources"):
        _run(tmp_path, monkeypatch, "execution.phases=data")


def test_server_memory_figures_are_parsed_from_the_vllm_log() -> None:
    log = "\n".join(
        [
            "(EngineCore pid=630) INFO 10-14 14:45:50 [model_runner.py:424] Model loading took 7.56 GiB memory and "
            "3.794239 seconds",
            "(EngineCore pid=630) INFO 10-14 14:46:20 [gpu_worker.py:765] Available KV cache memory: 217.21 GiB",
            "(EngineCore pid=630) INFO 10-14 14:46:20 [kv_cache_utils.py:1067] GPU KV cache size: 1,581,648 tokens, "
            "Maximum concurrency for 16,384 tokens per request: 96.54x",
            "(EngineCore pid=630) INFO 10-14 14:47:02 [gpu_worker.py:984] CUDA graph pool memory: 4.22 GiB (actual), "
            "4.46 GiB (estimated), difference: 0.24 GiB (5.7%).",
        ]
    )
    assert serving.server_memory(log) == {
        "weights_gib": 7.56,
        "kv_cache_gib": 217.21,
        "kv_cache_tokens": 1_581_648.0,
        "max_concurrency": 96.54,
        "graph_pool_gib": 4.22,
    }
    assert serving.server_memory("INFO Using V2 Model Runner") == {}


def test_humaneval_al_is_split_by_contamination_of_the_training_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = _resolve(tmp_path, monkeypatch, method="dspark")
    ctx = _context(resolved, tmp_path)
    hits = [
        {"task": "humaneval", "item": "12", "split": "pool", "rank": 10},  # inside the training pool
        {"task": "humaneval", "item": "40", "split": "pool", "rank": 700_000},  # beyond it (pool_size 618k)
        {"task": "humaneval", "item": "41", "split": "dev", "rank": 3},  # dev rows never train
        {"task": "mbpp", "item": "12", "split": "pool", "rank": 1},
    ]
    _write(resolved.paths.data_dir / "pool" / "gate_hits.jsonl", "\n".join(json.dumps(hit) for hit in hits) + "\n")
    quality = tmp_path / "eval" / "quality.json"
    records = [
        {
            "task": "humaneval",
            "row_id": "humaneval/00012",
            "spec": {"num_spec_steps": 10, "num_accepted_draft_tokens": 50},
        },
        {
            "task": "humaneval",
            "row_id": "humaneval/00040",
            "spec": {"num_spec_steps": 10, "num_accepted_draft_tokens": 30},
        },
        {
            "task": "humaneval",
            "row_id": "humaneval/00041",
            "spec": {"num_spec_steps": 10, "num_accepted_draft_tokens": 20},
        },
        {"task": "mbpp", "row_id": "mbpp/00012", "spec": {"num_spec_steps": 10, "num_accepted_draft_tokens": 70}},
    ]
    _write(orchestrator.responses_path(quality), "\n".join(json.dumps(r) for r in records) + "\n")
    split = orchestrator.humaneval_sensitivity(ctx, quality)
    assert split is not None and split["contaminated_items"] == 1
    assert split["rows"] == {"hit": 1, "clean": 2} and split["al"] == {"hit": 6.0, "clean": 3.5}


def test_humaneval_al_is_not_split_when_contamination_is_removed_from_the_pool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolved = _resolve(
        tmp_path,
        monkeypatch,
    )
    ctx = _context(resolved, tmp_path)
    hits = [{"task": "humaneval", "item": "12", "split": "pool", "rank": 10}]
    _write(resolved.paths.data_dir / "pool" / "gate_hits.jsonl", "\n".join(json.dumps(hit) for hit in hits) + "\n")
    quality = tmp_path / "eval" / "quality.json"
    records = [
        {
            "task": "humaneval",
            "row_id": "humaneval/00012",
            "spec": {"num_spec_steps": 10, "num_accepted_draft_tokens": 50},
        }
    ]
    _write(orchestrator.responses_path(quality), "\n".join(json.dumps(r) for r in records) + "\n")
    assert orchestrator.humaneval_sensitivity(ctx, quality) is None  # removed, not recorded


def test_gpu_gate_runs_enough_steps_for_the_fixed_batch_overfit_check() -> None:
    """The gate's fixed-batch check compares the last loss with the first.
    The draft loss spikes on early Adam updates and needs about six steps to fall below its start, so 8 steps are used."""
    from quark.experimental.speculative_decoding.dflash_family import orchestrator

    assert orchestrator.GPU_GATE_STEPS >= 8


def test_vram_wait_also_waits_for_our_reaped_engine(tmp_path: Path) -> None:
    """A stopped vLLM engine is reaped before the KFD driver frees its VRAM.
    The container-scoped wait must also wait for such exited pids, yet still ignore a live foreign job."""
    import shutil

    ours, foreign = "a" * 64, "f" * 64
    roots = make_sysfs(
        tmp_path,
        gpus=[(1001, 128)],
        procs={77: ("python3", {1001: 248 * docker_ops.GB}), 88: ("sglang", {1001: 205 * docker_ops.GB})},
    )
    (roots["proc_root"] / "77" / "cgroup").write_text(f"0::/system.slice/docker-{ours}.scope\n")
    (roots["proc_root"] / "88" / "cgroup").write_text(f"0::/system.slice/docker-{foreign}.scope\n")
    shutil.rmtree(roots["proc_root"] / "77")  # reaped: no comm, no cgroup, VRAM still listed
    vram = roots["kfd_root"] / "proc" / "77" / "vram_1001"
    ticks = iter(range(100))
    sleeps: list[float] = []

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        if len(sleeps) == 3:
            shutil.rmtree(vram.parent)  # the driver finally drops the entry

    kwargs = {"kfd_root": roots["kfd_root"], "proc_root": roots["proc_root"], "clock": lambda: float(next(ticks))}
    assert serving.container_kfd_pids(ours, kfd_root=roots["kfd_root"], proc_root=roots["proc_root"]) == set()
    assert serving.exited_kfd_pids(kfd_root=roots["kfd_root"], proc_root=roots["proc_root"]) == {77}
    assert serving.wait_vram_released([0], container_id=ours, sleep=sleep, **kwargs) == {0: 0}  # type: ignore[arg-type]
    assert len(sleeps) == 3  # it waited for the reaped engine, not for the live foreign job


def test_node_gpus_restrict_the_run_to_part_of_the_node(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert orchestrator._node_gpus(None) == orchestrator._node_gpus("") == tuple(range(8))
    assert orchestrator._node_gpus("4,5,6,7") == (4, 5, 6, 7)
    for bad in ("4,4", "8", "a"):
        with pytest.raises(ValueError):
            orchestrator._node_gpus(bad)
    # Half a node: 2 extractors + 2 trainers keep the full run's global batch (and its step count).
    resolved = _resolve_qwen3_8_27b(
        tmp_path,
        monkeypatch,
        "topology.extractors=2",
        "topology.trainers=2",
    )
    assert (resolved.topology.world_size, resolved.stage.global_batch_size) == (4, 128)
    assert settings.pin_train_rows(resolved, 730_381).stage.num_train_steps == 17_118


def test_dflash2_27b_controls_skip_the_4b_community_draft(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report, runtime, _, resolved = _run(
        tmp_path,
        monkeypatch,
        "execution.phases=data,controls,gate",
        method="dflash2",
        big=True,
    )
    assert report["status"] == "completed"
    on_disk = _controls_report(resolved)
    # The only public DFlash2 draft is for Qwen3-4B, so it is not served against the 27B target.
    assert on_disk["step_order"] == ["untrained_export", "gpu_gate", "calibration", "untrained_probe"]
    assert on_disk["status"] == "pass" and "community_dflash2_control" not in on_disk["pins"]
    assert report["pins"]["target"] == {"hf_id": "Qwen/Qwen3.8-27B", "revision": pins.QWEN3_8_27B_REVISION}
    assert report["pins"]["community_dflash2_control"] is None
    assert not [s for s in report["servers"] if "community-" in str(s.get("speculative_config"))]


def test_exports_are_validated_with_the_targets_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for big, profile in ((False, "qwen3-4b"), (True, "generic")):
        root = tmp_path / profile
        root.mkdir()
        _, runtime, _, _ = _run(root, monkeypatch, "execution.phases=data,controls,gate", big=big)
        exports = [args for script, args in runtime.commands if script in ("export_draft.py", "validate_export.py")]
        assert exports and all(_arg(args, "--profile") == profile for args in exports)


def test_disk_budgets_grow_with_the_targets_hidden_width(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    small = _resolve(
        tmp_path / "s",
        monkeypatch,
    )
    big = _resolve(tmp_path / "b", monkeypatch, big=True)
    assert (orchestrator._hidden_bytes_scale(small), orchestrator._draft_bytes_scale(small)) == (1.0, 1.0)
    width, draft = orchestrator._hidden_bytes_scale(big), orchestrator._draft_bytes_scale(big)
    assert width == 2.0 and draft > width
    assert orchestrator.predicted_peak_bytes("train", big) > orchestrator.predicted_peak_bytes("train", small)
    # DFlash2's 27B controls skip the 4B community draft, so only the training budget is compared here.
    # Text-only budgets do not depend on the target.
    assert orchestrator.predicted_peak_bytes("export", big) > orchestrator.predicted_peak_bytes("export", small)
    for phase in ("data", "gate", "eval"):
        assert orchestrator.predicted_peak_bytes(phase, big) == orchestrator.predicted_peak_bytes(phase, small)
