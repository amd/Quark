# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A launched model server reachable from containers: how a client's network reaches the host
(``ClientNetwork``), the server listening beyond loopback when a client needs it, and what a
plan says about it. Nothing here needs Docker: the docker runtime is only asked for its command."""

from __future__ import annotations

import socket
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from quark_eval import config, envs
from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.config import EvalRequest, ServerAddress, ServiceConfig
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.endpoint import ClientNetwork, DockerBridgeNetwork, HostNetwork, Loopback, ServedEndpoint
from quark_eval.errors import ServerWarning
from quark_eval.host import Host
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.registry import BackendRegistry
from quark_eval.runtime import ServiceRuntime
from quark_eval.servers import ServerRuntime
from quark_eval.subprocess_runtime import SubprocessRuntime

needs_docker = pytest.mark.skipif(
    Host.current().name in DockerRuntime.unsupported_hosts,
    reason=f"the docker runtime does not run on {Host.current().name}",
)
needs_subprocess = pytest.mark.skipif(
    Host.current().name in SubprocessRuntime.unsupported_hosts,
    reason=f"the subprocess runtime does not run on {Host.current().name}",
)
# The fakes run in this interpreter, not a managed venv.
pytestmark = pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")

# The cached functions behind DockerBridgeNetwork, before any fixture replaces them.
REAL_DAEMON_IS_ROOTLESS = DockerBridgeNetwork.__dict__["daemon_is_rootless"].__func__
REAL_HOST_ADDRESS = DockerBridgeNetwork.__dict__["host_address"].__func__

LOOPBACK = ServerAddress(bind_host="127.0.0.1", reach_host="127.0.0.1")
EVERYWHERE = ServerAddress(bind_host="0.0.0.0", reach_host="127.0.0.1")


@pytest.fixture(autouse=True)
def _machine(monkeypatch, tmp_path):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    # Whatever this machine's own Docker is, a rootful one unless a test says otherwise.
    monkeypatch.setattr(DockerBridgeNetwork, "daemon_is_rootless", staticmethod(lambda: False))


# ---- the networks -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("host", "loopback"),
    [
        ("127.0.0.1", True),
        ("127.0.0.2", True),
        ("::1", True),
        ("localhost", True),
        ("LOCALHOST", True),
        ("localhost.", True),
        ("127.0.0.1.", True),
        ("0.0.0.0", False),
        ("::", False),
        ("10.1.2.3", False),
        ("gpu7", False),
        ("host.docker.internal", False),
        ("", False),
    ],
)
def test_loopback_is_this_machines_own_address(host, loopback):
    assert Loopback.is_host(host) is loopback


@pytest.mark.parametrize(
    ("host", "this_machine"),
    [
        ("127.0.0.1", True),
        ("localhost", True),
        ("localhost.", True),
        ("::1", True),
        ("0.0.0.0", True),
        ("::", True),
        ("10.1.2.3", False),
        ("gpu7", False),
        ("host.docker.internal", False),
        ("", False),
    ],
)
def test_a_url_host_that_is_this_machine_includes_the_unspecified_address(host, this_machine):
    assert Loopback.is_this_machine(host) is this_machine


@pytest.mark.parametrize(
    ("url", "resolved"),
    [
        ("http://127.0.0.1:8000/v1", "http://host.docker.internal:8000/v1"),
        ("http://localhost:8000/v1", "http://host.docker.internal:8000/v1"),
        ("http://[::1]:8000/v1", "http://host.docker.internal:8000/v1"),
        ("http://127.0.0.2:8000/v1", "http://host.docker.internal:8000/v1"),
        # A server that listens everywhere is commonly written 0.0.0.0, which inside a container is the container.
        ("http://0.0.0.0:8000/v1", "http://host.docker.internal:8000/v1"),
        ("http://[::]:8000/v1", "http://host.docker.internal:8000/v1"),
        ("http://localhost.:8000/v1", "http://host.docker.internal:8000/v1"),
        ("https://localhost/v1/chat/completions", "https://host.docker.internal/v1/chat/completions"),
        ("http://user:pw@localhost:9/v1", "http://user:pw@host.docker.internal:9/v1"),
        # A dry run's port is not a number yet; it is kept as written.
        ("http://127.0.0.1:<auto>/v1", "http://host.docker.internal:<auto>/v1"),
    ],
)
def test_a_docker_container_reaches_the_host_as_host_docker_internal(url, resolved):
    endpoint = ServedEndpoint(url=url, model="m", source="hosted_vllm", api_key="sk-secret")
    assert DockerBridgeNetwork().resolve(endpoint) == ServedEndpoint(
        url=resolved, model="m", source="hosted_vllm", api_key="sk-secret"
    )


@pytest.mark.parametrize(
    "url", ["http://gpu7:8000/v1", "http://10.1.2.3:8000/v1", "http://host.docker.internal:8000/v1"]
)
def test_an_address_that_is_not_loopback_is_left_alone(url):
    endpoint = ServedEndpoint(url=url, model="m")
    assert DockerBridgeNetwork().resolve(endpoint) == endpoint


def test_the_hosts_own_network_rewrites_nothing():
    endpoint = ServedEndpoint(url="http://127.0.0.1:8000/v1", model="m")
    assert HostNetwork().resolve(endpoint) == endpoint


def test_a_docker_container_is_told_how_to_resolve_the_host():
    assert DockerBridgeNetwork.HOSTS_ENTRY == "host.docker.internal:host-gateway"


# ---- a rootless daemon ---------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000/v1",
        "http://localhost:8000/v1",
        "http://0.0.0.0:8000/v1",
        "http://127.0.0.1:<auto>/v1",
        "http://user:pw@localhost:9/v1/chat/completions",
    ],
)
def test_a_container_of_a_rootless_daemon_reaches_the_host_at_its_own_address(monkeypatch, url):
    monkeypatch.setattr(DockerBridgeNetwork, "daemon_is_rootless", staticmethod(lambda: True))
    monkeypatch.setattr(DockerBridgeNetwork, "host_address", staticmethod(lambda: "172.22.191.222"))
    resolved = DockerBridgeNetwork().resolve(ServedEndpoint(url=url, model="m", api_key="sk-secret"))
    assert resolved.url == url.replace("127.0.0.1", "172.22.191.222").replace("localhost", "172.22.191.222").replace(
        "0.0.0.0", "172.22.191.222"
    )
    assert (resolved.model, resolved.api_key) == ("m", "sk-secret")


def test_a_rootless_daemon_leaves_another_machines_url_alone(monkeypatch):
    monkeypatch.setattr(DockerBridgeNetwork, "daemon_is_rootless", staticmethod(lambda: True))
    endpoint = ServedEndpoint(url="http://gpu7:8000/v1", model="m")
    assert DockerBridgeNetwork().resolve(endpoint) == endpoint


class _Docker:
    """Stands in for ``subprocess.run`` of the docker CLI: what ``docker info`` prints, or why it does not."""

    def __init__(self, *, stdout="", returncode=0, raises=None):
        self.stdout, self.returncode, self.raises, self.argv = stdout, returncode, raises, None

    def __call__(self, argv, **_kwargs):
        self.argv = argv
        if self.raises is not None:
            raise self.raises
        return subprocess.CompletedProcess(argv, self.returncode, self.stdout, "")


@pytest.mark.parametrize(
    ("docker", "rootless"),
    [
        (_Docker(stdout='["name=seccomp,profile=builtin","name=rootless","name=cgroupns"]\n'), True),
        (_Docker(stdout='["name=seccomp,profile=builtin","name=cgroupns"]\n'), False),
        (_Docker(stdout='["name=seccomp,profile=builtin","name=userns"]\n'), False),
        (_Docker(stdout='["name=rootless"]', returncode=1), False),
        (_Docker(raises=FileNotFoundError("docker")), False),
        (_Docker(raises=subprocess.TimeoutExpired("docker", 30)), False),
    ],
)
def test_the_daemon_is_rootless_when_docker_info_says_so(monkeypatch, docker, rootless):
    real = REAL_DAEMON_IS_ROOTLESS  # the answer is cached, so clear it around each call
    real.cache_clear()
    monkeypatch.setattr(subprocess, "run", docker)
    try:
        assert real() is rootless
    finally:
        real.cache_clear()
    assert docker.argv[:2] == ["docker", "info"]


def test_this_machines_own_address_is_the_one_a_route_out_leaves_from(monkeypatch):
    class Route:
        def __init__(self, *_args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def connect(self, address):
            assert address[0] == "192.0.2.1"  # TEST-NET-1: a route is asked for, no packet goes anywhere

        def getsockname(self):
            return ("172.22.191.222", 40000)

    real = REAL_HOST_ADDRESS
    real.cache_clear()
    monkeypatch.setattr(socket, "socket", Route)
    try:
        assert real() == "172.22.191.222"
    finally:
        real.cache_clear()


def test_this_machines_own_address_is_its_hostname_when_no_route_leaves(monkeypatch):
    class NoRoute:
        def __init__(self, *_args):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def connect(self, _address):
            raise OSError("Network is unreachable")

    real = REAL_HOST_ADDRESS
    real.cache_clear()
    monkeypatch.setattr(socket, "socket", NoRoute)
    monkeypatch.setattr(socket, "gethostname", lambda: "gpu-host-1")
    try:
        assert real() == "gpu-host-1"
    finally:
        real.cache_clear()


def test_an_endpoint_knows_whether_it_is_this_machine():
    assert ServedEndpoint(url="http://127.0.0.1:1/v1").on_this_machine
    assert ServedEndpoint(url="http://0.0.0.0:1/v1").on_this_machine
    assert not ServedEndpoint(url="http://gpu7:1/v1").on_this_machine


def test_every_network_says_how_it_resolves_an_endpoint():
    class Nowhere(ClientNetwork):
        pass

    with pytest.raises(TypeError, match="resolve"):
        Nowhere()  # type: ignore[abstract]


# ---- the server's address -----------------------------------------------------------


def test_a_loopback_address_widens_to_every_interface_and_is_still_reached_on_loopback():
    assert LOOPBACK.widened() == EVERYWHERE


@pytest.mark.parametrize("bind_host", ["0.0.0.0", "node042"])
def test_an_address_beyond_loopback_widens_to_itself(bind_host):
    address = ServerAddress(bind_host=bind_host, reach_host="node042")
    assert address.widened() is address


# ---- the runtimes -------------------------------------------------------------------


def _docker_cfg(**engine) -> ServiceConfig:
    return ServiceConfig.model_validate(
        {
            "engine": {"type": "vllm", "model": "/m", **engine},
            "runtime": {"kind": "docker", "image": "example/engine:1.0"},
        }
    )


def _subprocess_cfg(**engine) -> ServiceConfig:
    return ServiceConfig.model_validate(
        {"engine": {"type": "vllm", "model": "/m", **engine}, "runtime": {"kind": "subprocess"}}
    )


def _runtime(cfg, tmp_path, *networks) -> ServerRuntime:
    runtime = ServiceRuntime.for_service("m", cfg, tmp_path / "logs", client_networks=networks)
    assert isinstance(runtime, ServerRuntime)
    return runtime


def _published(argv: list[str]) -> str:
    return argv[argv.index("--publish") + 1]


@needs_docker
@pytest.mark.parametrize("networks", [(), (HostNetwork(),)])
def test_a_server_nobody_outside_the_host_reaches_publishes_on_loopback(tmp_path, networks):
    runtime = _runtime(_docker_cfg(), tmp_path, *networks)
    assert runtime.address == LOOPBACK and not runtime.widened
    assert _published(runtime.command(8123)) == "127.0.0.1:8123:8123"
    assert runtime.exposure_warnings() == []


@needs_docker
def test_the_result_records_where_a_server_listened_only_when_that_was_beyond_loopback(tmp_path):
    assert "listens_on" not in _runtime(_docker_cfg(), tmp_path).provenance()
    assert _runtime(_docker_cfg(), tmp_path, DockerBridgeNetwork()).provenance()["listens_on"] == "0.0.0.0"


@needs_docker
@pytest.mark.parametrize(
    "networks",
    [(DockerBridgeNetwork(),), (HostNetwork(), DockerBridgeNetwork()), (DockerBridgeNetwork(), HostNetwork())],
)
def test_a_server_a_container_client_reaches_publishes_on_every_interface(tmp_path, networks):
    runtime = _runtime(_docker_cfg(), tmp_path, *networks)
    assert runtime.address == EVERYWHERE and runtime.widened
    assert _published(runtime.command(8123)) == "0.0.0.0:8123:8123"
    # The broker still reaches it on loopback.
    assert runtime.base(8123) == "http://127.0.0.1:8123"
    assert runtime.endpoint(8123).url == "http://127.0.0.1:8123/v1"


@needs_subprocess
def test_a_subprocess_server_a_container_client_reaches_listens_on_every_interface(tmp_path):
    runtime = _runtime(_subprocess_cfg(), tmp_path, DockerBridgeNetwork())
    assert runtime.address == EVERYWHERE
    assert runtime.server.server_args(runtime.engine, runtime.address.bind_host, 8123)[2:4] == ["--host", "0.0.0.0"]
    assert runtime.base(8123) == "http://127.0.0.1:8123"
    # Without one it stays on loopback.
    alone = _runtime(_subprocess_cfg(), tmp_path)
    assert alone.server.server_args(alone.engine, alone.address.bind_host, 8123)[2:4] == ["--host", "127.0.0.1"]


@needs_subprocess
def test_a_server_beyond_loopback_without_a_key_is_warned_about_once_and_not_refused(tmp_path):
    runtime = _runtime(_subprocess_cfg(), tmp_path, DockerBridgeNetwork())
    [warning] = runtime.exposure_warnings()
    assert isinstance(warning, ServerWarning)
    text = str(warning)
    assert "server 'm' listens on all interfaces because a client of it runs in a container" in text
    assert "services.m.engine.api_key" in text and "shared host" in text


@needs_subprocess
def test_a_server_beyond_loopback_with_a_key_says_nothing(tmp_path):
    runtime = _runtime(_subprocess_cfg(api_key="sk-local"), tmp_path, DockerBridgeNetwork())
    assert runtime.address.exposed
    assert runtime.exposure_warnings() == []


@needs_subprocess
def test_an_execution_that_exposes_servers_is_still_refused(tmp_path, monkeypatch):
    # No remote execution places a server yet, so one that would is refused whatever the clients.
    monkeypatch.setattr(
        config.LocalExecutionSpec,
        "server_address",
        lambda self: ServerAddress(bind_host="node042", reach_host="node042"),
    )
    with pytest.raises(NotImplementedError, match="listens on loopback only for now"):
        _runtime(_subprocess_cfg(), tmp_path, HostNetwork())


# ---- the plan -----------------------------------------------------------------------


class _Client(BackendAdapter):
    """A backend that needs a served model and runs its clients in the given networks."""

    layers = frozenset()

    def __init__(self, name="client", networks: tuple[ClientNetwork, ...] | None = None) -> None:
        self.name = name
        self._networks = networks

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities(creates_containers=False, needs_url=True)

    def pins(self, request, wl):
        return {}

    def client_networks(self, wl):
        return super().client_networks(wl) if self._networks is None else self._networks

    def build_invocation(self, request, wl, workdir):
        return Invocation(phases=[Phase(argv=[sys.executable, "-c", "pass"])], cwd=workdir)

    def parse_output(self, request, wl, run_dir):  # pragma: no cover - never run
        raise AssertionError


def _plan(tmp_path, service, *backends: _Client):
    registry = BackendRegistry()
    for backend in backends:
        registry._extra[backend.name] = lambda b=backend: b
    request = EvalRequest.model_validate(
        {
            "services": {"m": service},
            "workloads": [
                {"runtime": {"kind": "subprocess"}, "backend": b.name, "service": "m", "tasks": ["t"]} for b in backends
            ],
            "output_dir": str(tmp_path / "out"),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return RunOrchestrator(registry).plan(request)


DOCKER_SERVICE = {
    "engine": {"type": "vllm", "model": "/models/m"},
    "runtime": {"kind": "docker", "image": "example/engine:1.0"},
}


def test_a_backend_runs_its_clients_on_the_hosts_network_unless_it_says_otherwise():
    wl = config.Workload(runtime={"kind": "subprocess"}, backend="x", tasks=["t"])
    assert [type(net) for net in _Client().client_networks(wl)] == [HostNetwork]
    assert [type(net) for net in _Client(networks=(DockerBridgeNetwork(),)).client_networks(wl)] == [
        DockerBridgeNetwork
    ]


@needs_docker
def test_a_plan_with_a_container_client_launches_the_server_beyond_loopback(tmp_path):
    plan = _plan(tmp_path, DOCKER_SERVICE, _Client(networks=(DockerBridgeNetwork(),)))
    assert plan.servers is not None
    assert plan._launched.servers["m"].address == EVERYWHERE
    assert any("0.0.0.0:" in line for line in plan.servers.commands().splitlines() if "start:" in line)
    [warning] = [w for w in plan.warnings if isinstance(w, ServerWarning)]
    assert "listens on all interfaces" in str(warning)


@needs_docker
def test_a_plan_without_a_container_client_keeps_the_server_on_loopback(tmp_path):
    plan = _plan(tmp_path, DOCKER_SERVICE, _Client())
    assert plan.servers is not None
    assert plan._launched.servers["m"].address == LOOPBACK
    assert "127.0.0.1:" in plan.servers.commands() and "0.0.0.0:" not in plan.servers.commands()
    assert not [w for w in plan.warnings if isinstance(w, ServerWarning)]


@needs_docker
def test_one_container_client_among_several_widens_the_server_once(tmp_path):
    plan = _plan(
        tmp_path,
        DOCKER_SERVICE,
        _Client("plain"),
        _Client("boxed", networks=(DockerBridgeNetwork(),)),
        _Client("boxed-too", networks=(DockerBridgeNetwork(),)),
    )
    assert plan.servers is not None
    assert plan._launched.servers["m"].address == EVERYWHERE
    assert len([w for w in plan.warnings if isinstance(w, ServerWarning)]) == 1


@needs_docker
def test_a_key_silences_the_plans_exposure_warning(tmp_path):
    service = {**DOCKER_SERVICE, "engine": {**DOCKER_SERVICE["engine"], "api_key": "sk-local"}}
    plan = _plan(tmp_path, service, _Client(networks=(DockerBridgeNetwork(),)))
    assert plan._launched.servers["m"].address == EVERYWHERE
    assert not [w for w in plan.warnings if isinstance(w, ServerWarning)]


@pytest.mark.parametrize("url", ["http://127.0.0.1:8000/v1", "http://0.0.0.0:8000/v1", "http://localhost.:8000/v1"])
def test_a_url_of_this_machine_for_a_server_the_user_runs_is_replaced_for_a_container_client_and_says_so(tmp_path, url):
    api = {"engine": {"type": "api", "url": url, "id": "M"}}
    plan = _plan(tmp_path, api, _Client(networks=(DockerBridgeNetwork(),)), _Client("again", (DockerBridgeNetwork(),)))
    texts = [str(w) for w in plan.warnings]
    assert [
        t
        for t in texts
        if "http://host.docker.internal:8000/v1" in t and url in t and "must listen beyond loopback" in t
    ]
    assert plan.servers is None or not plan.servers


def test_the_plan_names_the_hosts_address_for_a_container_client_of_a_rootless_daemon(tmp_path, monkeypatch):
    monkeypatch.setattr(DockerBridgeNetwork, "daemon_is_rootless", staticmethod(lambda: True))
    monkeypatch.setattr(DockerBridgeNetwork, "host_address", staticmethod(lambda: "172.22.191.222"))
    api = {"engine": {"type": "api", "url": "http://127.0.0.1:8000/v1", "id": "M"}}
    plan = _plan(tmp_path, api, _Client(networks=(DockerBridgeNetwork(),)))
    assert [w for w in plan.warnings if "http://172.22.191.222:8000/v1" in str(w) and "must listen beyond" in str(w)]


@pytest.mark.parametrize(
    ("service", "networks"),
    [
        ({"engine": {"type": "api", "url": "http://gpu7:8000/v1", "id": "M"}}, (DockerBridgeNetwork(),)),
        ({"engine": {"type": "api", "url": "http://127.0.0.1:8000/v1", "id": "M"}}, (HostNetwork(),)),
    ],
)
def test_a_url_a_container_client_reaches_as_it_is_says_nothing(tmp_path, service, networks):
    plan = _plan(tmp_path, service, _Client(networks=networks))
    assert not any("loopback" in str(w) for w in plan.warnings)
