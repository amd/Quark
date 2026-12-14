# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a plan says about the servers a run launches (``Plan.servers``, ``PlannedServer``) and
about each workload's command (``PlannedWorkload.argv_sha256``): all of it before anything starts."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

from quark_eval import EvalRequest, Evaluator, PlannedServer, envs
from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.config import SubprocessRuntimeSpec
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.endpoint import ClientNetwork, ServedEndpoint
from quark_eval.host import Host
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.planned_server import PlannedServers
from quark_eval.registry import BackendRegistry

needs_docker = pytest.mark.skipif(
    Host.current().name in DockerRuntime.unsupported_hosts,
    reason=f"the docker runtime does not run on {Host.current().name}",
)
# The fakes run in this interpreter, not a managed venv.
pytestmark = pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")


@pytest.fixture(autouse=True)
def _machine(monkeypatch, tmp_path):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))


class _Served(BackendAdapter):
    """A backend that needs a served model; it is only planned, never run."""

    name = "served"
    layers = frozenset()

    def pins(self, request, wl):
        return {}

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities(creates_containers=False, needs_url=True)

    def build_invocation(self, request, wl, workdir):
        url = request.endpoint_for(wl).url
        return Invocation(phases=[Phase(argv=["agent", "--api-base", url, *wl.tasks])], cwd=workdir)

    def parse_output(self, request, wl, run_dir):  # pragma: no cover - never run
        raise AssertionError


def _plan(tmp_path, **runtime):
    registry = BackendRegistry()
    registry._extra["served"] = lambda: _Served()
    request = EvalRequest.model_validate(
        {
            "services": {
                "m": {
                    "engine": {"type": "vllm", "model": "/models/m", "api_key": "sk-engine-key"},
                    "runtime": {"kind": "docker", "image": "example/engine:1.0", **runtime},
                }
            },
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "served", "service": "m", "tasks": ["t"]}],
            "output_dir": str(tmp_path / "out"),
        }
    )
    return RunOrchestrator(registry).plan(request)


def _echo(tmp_path, tasks=("hellaswag", "mmlu")):
    return EvalRequest.for_backend(
        "echo", list(tasks), output_dir=str(tmp_path / "out"), runtime=SubprocessRuntimeSpec()
    )


# ---- Plan.servers -------------------------------------------------------------------


def test_a_plan_that_launches_no_server_has_an_empty_servers(tmp_path):
    plan = Evaluator().plan(_echo(tmp_path))
    assert not plan.servers and len(plan.servers) == 0 and list(plan.servers) == []
    assert plan.servers.commands() == ""
    with pytest.raises(KeyError, match=r"no server 'main'; servers: \[\]"):
        plan.servers["main"]


def _server(name="m", **fields):
    values = {
        "name": name,
        "engine_type": "vllm",
        "runtime_kind": "subprocess",
        "argv": ("/venv/bin/vllm", "serve", "/models/m", "--port", "8123"),
        "env": {"HF_TOKEN": "hf-s3cret", "VLLM_LOGGING_LEVEL": "INFO"},
        "gpus": None,
        "gpu_env": {},
        "probe": "GET http://127.0.0.1:8123/health",
        "models_check": "GET http://127.0.0.1:8123/v1/models must list '/models/m'",
        "timeout": 1800.0,
        "log_path": Path("out") / "logs" / f"server-{name}.log",
        "runs_from": {"python": "/venv/bin/python"},
        "bind_host": "127.0.0.1",
    }
    return PlannedServer(**{**values, **fields})


def test_planned_servers_is_a_read_only_mapping_by_service_name():
    a, b = _server("a"), _server("b")
    servers = PlannedServers([a, b])
    assert list(servers) == ["a", "b"] and len(servers) == 2 and servers
    assert dict(servers) == {"a": a, "b": b} and list(servers.items()) == [("a", a), ("b", b)]
    assert "a" in servers and "c" not in servers and servers.get("c") is None
    assert servers == PlannedServers([a, b])  # a Mapping compares by content
    with pytest.raises(KeyError, match=r"no server 'c'; servers: \['a', 'b'\]"):
        servers["c"]
    with pytest.raises(TypeError):
        servers["c"] = a  # type: ignore[index]
    order = "\n── dry-run: 2 servers, started in this order and stopped in the reverse: a, b ──"
    assert servers.commands() == f"{order}\n{a.commands()}\n{b.commands()}"
    assert PlannedServers([a]).commands() == a.commands()  # one server: no order line


def test_a_planned_servers_dry_run_block_is_the_one_quark_eval_has_always_printed():
    log = Path("out") / "logs" / "server-m.log"
    assert _server().commands() == (
        "\n── dry-run: server 'm' (engine.type=vllm, runtime.kind=subprocess) ──\n"
        "  env: HF_TOKEN=*** VLLM_LOGGING_LEVEL=INFO\n"
        "  python: /venv/bin/python\n"
        "  start: /venv/bin/vllm serve /models/m --port 8123\n"
        "  ready: GET http://127.0.0.1:8123/health (timeout 1800s after the launch)\n"
        "  then: GET http://127.0.0.1:8123/v1/models must list '/models/m'\n"
        f"  log: {log}"
    )
    assert "env:" not in _server(env={}).commands()  # no line when the user set none
    assert "gpus:" not in _server().commands()  # nor for every GPU, chosen by nobody


def test_a_planned_servers_gpus_line_names_the_gpus_and_the_variables_that_select_them():
    server = _server(gpus=(1, 3), gpu_env={"HIP_VISIBLE_DEVICES": "1,3", "CUDA_VISIBLE_DEVICES": "1,3"})
    assert "\n  gpus: [1, 3] (HIP_VISIBLE_DEVICES=1,3 CUDA_VISIBLE_DEVICES=1,3)\n" in server.commands()
    assert "\n  gpus: [0]\n" in _server(gpus=(0,)).commands()  # a container is given its GPUs otherwise


def test_a_planned_server_keeps_its_environment_out_of_its_repr():
    server = _server()
    assert server.env["HF_TOKEN"] == "hf-s3cret" and "hf-s3cret" not in repr(server)
    assert "hf-s3cret" not in repr(PlannedServers([server]))


@needs_docker
def test_a_plan_describes_each_server_it_would_launch(tmp_path):
    plan = _plan(tmp_path, port=8123, env={"HIP_VISIBLE_DEVICES": "0"})
    assert list(plan.servers) == ["m"] and len(plan.servers) == 1 and plan.servers
    server = plan.servers["m"]
    assert isinstance(server, PlannedServer)
    assert (server.name, server.engine_type, server.runtime_kind) == ("m", "vllm", "docker")
    assert server.argv[:2] == ("docker", "run") and server.argv[server.argv.index("serve") + 1] == "/models/m"
    assert "8123" in server.argv and "127.0.0.1:8123:8123" in server.argv
    assert server.env == {"HIP_VISIBLE_DEVICES": "0"}
    assert server.gpus is None and server.gpu_env == {}  # runtime.env chooses the GPU, not runtime.gpus
    assert server.probe == "GET http://127.0.0.1:8123/health"
    assert server.timeout == 1800.0
    assert server.log_path == tmp_path / "out" / "logs" / "server-m.log"
    assert server.runs_from["image"] == "example/engine:1.0"
    assert server.bind_host == "127.0.0.1"
    with pytest.raises(KeyError, match=r"no server 'other'; servers: \['m'\]"):
        plan.servers["other"]


@needs_docker
def test_a_server_with_an_auto_port_is_planned_against_the_placeholder(tmp_path):
    server = _plan(tmp_path).servers["m"]
    assert "127.0.0.1:<auto>:<auto>" in server.argv
    assert server.probe == "GET http://127.0.0.1:<auto>/health"


@needs_docker
def test_the_dry_run_text_shows_the_planned_servers_block(tmp_path):
    plan = _plan(tmp_path)
    block = plan.servers["m"].commands()
    assert "── dry-run: server 'm' (engine.type=vllm, runtime.kind=docker) ──" in block
    assert f"  start: {' '.join(plan.servers['m'].argv)}" in block
    assert block in str(plan) and plan.servers.commands() == block


@needs_docker
def test_a_server_keeps_its_environment_exact_in_the_plan_and_masks_it_in_the_text(tmp_path):
    plan = _plan(tmp_path, env={"HF_TOKEN": "hf-s3cret"})
    server = plan.servers["m"]
    assert server.env == {"HF_TOKEN": "hf-s3cret"}  # the caller's own values, as written
    assert "hf-s3cret" not in repr(server) and "hf-s3cret" not in str(plan)
    assert "HF_TOKEN=***" in str(plan)
    assert "sk-engine-key" not in repr(server)  # the engine's key is engine.api_key, not in the plan


# ---- PlannedWorkload.argv_sha256 ----------------------------------------------------


def test_a_plans_argv_hash_is_the_one_its_run_records(tmp_path):
    ev = Evaluator()
    plan = ev.plan(_echo(tmp_path))
    [planned] = plan.workloads
    assert planned.argv_sha256 == planned.invocation.argv_sha256()
    assert len(planned.argv_sha256) == 64
    assert ev.run(plan).run("echo").backend["argv_sha256"] == planned.argv_sha256


def test_the_argv_hash_changes_with_the_command(tmp_path):
    ev = Evaluator()
    first = ev.plan(_echo(tmp_path)).workloads[0].argv_sha256
    assert ev.plan(_echo(tmp_path)).workloads[0].argv_sha256 == first
    assert ev.plan(_echo(tmp_path, tasks=("mmlu",))).workloads[0].argv_sha256 != first


def _hash(url, served_at=None, *, task="t", config=""):
    files = {Path("cfg.yaml"): f"base_url: {url}\n{config}"}
    phase = Phase(argv=["agent", "--api-base", url, task], generated_files=files)
    return Invocation(phases=[phase]).argv_sha256(served_at)


def test_the_argv_hash_takes_a_launched_servers_placeholder_for_its_address():
    # In the argv and in a generated file alike, on any host and port.
    a = _hash("http://127.0.0.1:41234/v1", {"http://127.0.0.1:41234": "<server:m>"})
    b = _hash("http://node7:8000/v1", {"http://node7:8000": "<server:m>"})
    assert a == b == _hash("http://127.0.0.1:<auto>/v1", {"http://127.0.0.1:<auto>": "<server:m>"})
    assert _hash("http://127.0.0.1:41234/v1") != _hash("http://node7:8000/v1")  # not mapped: counted
    # Only the whole address: a longer port is another address.
    on_8000 = {"http://h:8000": "<server:m>"}
    assert _hash("http://h:80001/v1", on_8000) != _hash("http://h:8000/v1", on_8000)


def test_the_argv_hash_still_changes_with_the_rest_of_the_command():
    served = {"http://127.0.0.1:41234": "<server:m>"}
    base = _hash("http://127.0.0.1:41234/v1", served)
    assert _hash("http://127.0.0.1:41234/v1", served, task="u") != base
    assert _hash("http://127.0.0.1:41234/v1", served, config="seed: 7\n") != base
    assert _hash("http://127.0.0.1:41234/v2", served) != base  # the path is the backend's, not the server's
    assert _hash("http://127.0.0.1:41234/v1", {"http://127.0.0.1:41234": "<server:other>"}) != base


def _api_plan(tmp_path, url):
    registry = BackendRegistry()
    registry._extra["served"] = lambda: _Served()
    request = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": url}}},
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "served", "service": "m", "tasks": ["t"]}],
            "output_dir": str(tmp_path / "out"),
        }
    )
    return RunOrchestrator(registry).plan(request)


def test_an_api_services_url_is_part_of_the_argv_hash(tmp_path):
    # The user chose it: another URL is another command.
    [a] = _api_plan(tmp_path, "http://127.0.0.1:9/v1").workloads
    [b] = _api_plan(tmp_path, "http://127.0.0.1:10/v1").workloads
    assert a.served_at == {} and a.argv_sha256 != b.argv_sha256


@needs_docker
def test_a_planned_workload_on_a_launched_server_maps_its_address_to_the_placeholder(tmp_path):
    [auto] = _plan(tmp_path).workloads
    assert auto.served_at == {"http://127.0.0.1:<auto>": "<server:m>"}
    [fixed] = _plan(tmp_path, port=8123).workloads
    assert fixed.served_at == {"http://127.0.0.1:8123": "<server:m>"}
    assert auto.argv_sha256 == fixed.argv_sha256


class _Bridge(ClientNetwork):
    """A container's network that reaches this machine at ``bridge.example``."""

    def resolve(self, endpoint: ServedEndpoint) -> ServedEndpoint:
        return replace(endpoint, url=endpoint.url.replace("127.0.0.1", "bridge.example"))


def test_the_address_a_container_client_reaches_a_launched_server_at_maps_to_the_placeholder_too(tmp_path):
    # A harness in a container is given the server at the address its network reaches it at
    # (Harbor: DockerBridgeNetwork.resolve), which carries the live port as well: the plan's and
    # the run's commands hash alike.
    request = EvalRequest.model_validate(
        {
            "services": {
                "m": {"engine": {"type": "vllm", "model": "/models/m"}, "runtime": {"kind": "docker", "image": "e"}}
            },
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "service": "m", "tasks": ["t"]}],
            "output_dir": str(tmp_path / "out"),
        }
    )
    [wl] = request.workloads
    hashes = []
    for port in ("<auto>", "41234"):
        bound = request.with_endpoints({"m": ServedEndpoint(url=f"http://127.0.0.1:{port}/v1", model="m")})
        served = bound.served_at(wl, [_Bridge()])
        assert served == {f"http://127.0.0.1:{port}": "<server:m>", f"http://bridge.example:{port}": "<server:m>"}
        hashes.append(_hash(f"http://bridge.example:{port}/v1", served))
    assert hashes[0] == hashes[1]
