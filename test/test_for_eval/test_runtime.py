# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The runtime contract (start returns an Endpoint, stop is safe twice and without a start, every
runtime spec has a runtime or says it is not implemented yet) and where an execution's servers
are reached."""

from __future__ import annotations

import re
from typing import Literal

import pytest

from quark_eval import config
from quark_eval.config import Execution, ServedRuntimeSpec, ServerAddress, ServiceConfig
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.endpoint import Endpoint, InProcessEndpoint
from quark_eval.host import Host, HostSupport
from quark_eval.runtime import InProcessRuntime, ServiceRuntime
from quark_eval.servers import ServerRuntime

LOCAL = {"engine": {"type": "pytorch", "model": "/models/qwen"}}
LAUNCHED = {"engine": {"type": "vllm", "model": "/models/qwen"}, "runtime": {"kind": "subprocess"}}
API = {"engine": {"type": "api", "url": "http://api:8000/v1"}}
DOCKER = {
    "engine": {"type": "vllm", "model": "/models/qwen"},
    "runtime": {"kind": "docker", "image": "vllm/vllm-openai"},
}

# One service per built-in runtime spec, to run the contract on. A plugin's specs are its own to
# test, so an installed plugin doesn't fail this suite.
EXAMPLES = {
    config.InProcessRuntimeSpec: LOCAL,
    config.SubprocessRuntimeSpec: LAUNCHED,
    config.DockerRuntimeSpec: DOCKER,
}
BUILT_IN_SPECS = [spec for spec in config.runtimes.specs() if spec.__module__.startswith(f"{config.__package__}.")]


def test_the_built_in_specs_are_found_whatever_the_package_is_called():
    # Else the tests parametrized over them are empty, and pytest skips them without saying so.
    assert BUILT_IN_SPECS


def _svc(data):
    return ServiceConfig.model_validate(data)


def test_an_in_process_service_runs_on_the_in_process_runtime():
    svc = _svc(LOCAL)
    runtime = ServiceRuntime.for_service("m", svc)
    assert isinstance(runtime, InProcessRuntime)
    with runtime as endpoint:
        assert endpoint == InProcessEndpoint(svc.engine)
    assert runtime.versions() == {}


def test_a_runtime_spec_with_no_runtime_yet_says_what_is_missing():
    class NotYet(ServedRuntimeSpec):  # a spec no runtime is registered for
        kind: Literal["not_yet"] = "not_yet"

    svc = _svc(LAUNCHED)
    svc.runtime = NotYet()
    with pytest.raises(NotImplementedError, match="runtime.kind 'not_yet' for engine.type 'vllm' is not implemented"):
        ServiceRuntime.for_service("m", svc)


def test_an_api_service_has_no_runtime():
    with pytest.raises(ValueError, match="'m' .* has no runtime"):
        ServiceRuntime.for_service("m", _svc(API))


@pytest.mark.parametrize("spec", BUILT_IN_SPECS, ids=lambda spec: spec.__name__)
def test_every_runtime_spec_has_a_runtime_or_says_it_is_not_implemented(spec, tmp_path):
    assert spec in EXAMPLES, f"add an example service for {spec.__name__} to this test"
    svc = _svc(EXAMPLES[spec])
    if spec in ServiceRuntime.registered():
        server = issubclass(ServiceRuntime.registered()[spec], ServerRuntime)
        assert isinstance(ServiceRuntime.for_service("m", svc, *([tmp_path] if server else [])), ServiceRuntime)
    else:
        with pytest.raises(NotImplementedError, match=f"engine.type {svc.engine.type!r} is not implemented yet"):
            ServiceRuntime.for_service("m", svc)


@pytest.mark.parametrize(
    "runtime",
    # A server runtime launches a real server: its contract runs against a stand-in (test_docker_runtime.py).
    [
        runtime
        for spec, runtime in ServiceRuntime.registered().items()
        if spec in BUILT_IN_SPECS and not issubclass(runtime, ServerRuntime)
    ],
    ids=lambda cls: cls.__name__,
)
def test_every_runtime_keeps_the_contract(runtime):
    svc = _svc(EXAMPLES[runtime.spec_type])
    runtime(svc=svc, name="m").stop()  # before any start
    started = runtime("m", svc)
    assert isinstance(started.start(), Endpoint)
    started.stop()
    started.stop()  # twice


def test_a_runtime_refuses_a_service_of_another_spec():
    with pytest.raises(TypeError, match="InProcessRuntime runs InProcessRuntimeSpec, not SubprocessRuntimeSpec"):
        InProcessRuntime("m", _svc(LAUNCHED))


def test_a_spec_runs_on_one_runtime_only():
    class Other(ServiceRuntime):
        spec_type = config.InProcessRuntimeSpec

        def start(self) -> Endpoint:
            raise AssertionError

        def stop(self) -> None:
            pass

    with pytest.raises(ValueError, match="InProcessRuntimeSpec already runs with InProcessRuntime"):
        ServiceRuntime.register(Other)


def test_a_local_execution_places_servers_on_loopback():
    assert config.LocalExecutionSpec().server_address() == ServerAddress(bind_host="127.0.0.1", reach_host="127.0.0.1")


@pytest.mark.parametrize(
    ("bind_host", "exposed"),
    [("127.0.0.1", False), ("localhost", False), ("::1", False), ("0.0.0.0", True), ("node042", True)],
)
def test_a_server_bound_beyond_loopback_is_exposed(bind_host, exposed):
    assert ServerAddress(bind_host=bind_host, reach_host="node042").exposed is exposed


def test_every_execution_says_where_its_servers_are_reached():
    class Nowhere(Execution):
        where: Literal["nowhere"] = "nowhere"

    with pytest.raises(TypeError, match="server_address"):
        Nowhere()


def test_a_runtime_declares_its_hosts_like_every_pluggable_part():
    assert issubclass(ServiceRuntime, HostSupport) and ServiceRuntime.host_support_kind == "runtime"
    assert InProcessRuntime.unsupported_hosts == {}  # it runs wherever the backend does


def test_a_runtime_that_does_not_run_on_this_host_refuses_it_named_by_its_kind():
    class Elsewhere(InProcessRuntime):  # not registered: only its hosts differ
        unsupported_hosts = {Host.current().name: "its teardown needs another OS."}

    runtime = Elsewhere("m", _svc(LOCAL))
    with pytest.raises(ValueError, match=f"runtime 'in_process' does not run on {Host.current().name}: its teardown"):
        HostSupport.check_all([runtime])


@pytest.mark.skipif(
    Host.current().name not in DockerRuntime.unsupported_hosts,
    reason="checks a host the docker runtime does not run on",
)
def test_a_docker_service_is_refused_on_a_host_its_runtime_does_not_run_on(tmp_path):
    svc = _svc(DOCKER)
    runtime = ServiceRuntime.for_service("m", svc, tmp_path)
    reason = DockerRuntime.unsupported_hosts[Host.current().name]
    with pytest.raises(
        ValueError, match=f"runtime 'docker' does not run on {Host.current().name}: {re.escape(reason)}"
    ):
        HostSupport.check_all([runtime])


def test_a_subprocess_service_is_refused_on_windows_before_any_work(tmp_path):
    from quark_eval.subprocess_runtime import SubprocessRuntime

    here = Host.current()
    windows = type("PretendWindows", (type(here),), {"name": "Windows"})()  # this machine, said to be Windows
    runtime = ServiceRuntime.for_service("m", _svc(LAUNCHED), tmp_path)
    assert isinstance(runtime, SubprocessRuntime)
    assert runtime.unsupported_hosts == {"Windows": "vLLM has no Windows build; its lock is Linux x86_64 only"}
    with pytest.raises(ValueError, match="runtime 'subprocess' does not run on Windows: vLLM has no Windows build"):
        HostSupport.check_all([runtime], windows)


def test_an_engine_declares_the_runtimes_it_does_not_run_on_like_a_runtime_declares_its_hosts():
    from quark_eval.engines.vllm import VllmServer
    from quark_eval.servers import EngineServer

    assert EngineServer.unsupported_runtimes == {} and VllmServer.unsupported_runtimes == {}  # vLLM runs on both


def test_an_engine_must_say_how_it_takes_a_key_so_none_is_dropped_in_silence():
    """``api_key_env`` has no default: None refuses ``engine.api_key``, a name is where the key goes."""
    from quark_eval.config import ServedEngine
    from quark_eval.engines.vllm import VllmServer
    from quark_eval.servers import EngineServer

    assert not hasattr(EngineServer, "api_key_env")
    with pytest.raises(TypeError, match="Keyless must declare api_key_env"):

        class Keyless(EngineServer):
            engine_type = "keyless"
            command_name = "x"
            health_path = "/health"
            unsupported_runtimes = {"subprocess": "no lock"}

    engine = ServedEngine.model_validate({"type": "vllm", "model": "/m", "api_key": "sk-1"})
    assert VllmServer.api_key_env == "VLLM_API_KEY" and VllmServer().env(engine) == {"VLLM_API_KEY": "sk-1"}
    engine = ServedEngine.model_validate({"type": "vllm", "model": "/m"})
    assert VllmServer().env(engine) == {}


def test_unsupported_runtimes_must_name_a_runtime_kind_quark_eval_knows():
    from quark_eval.engines.vllm import VllmServer

    with pytest.raises(TypeError, match=r"Misspelt.unsupported_runtimes names \['Docker'\], not a runtime.kind"):

        class Misspelt(VllmServer):  # not registered: only the declaration differs
            unsupported_runtimes = {"Docker": "it has no image"}


@pytest.mark.skipif(
    Host.current().name in DockerRuntime.unsupported_hosts,
    reason=f"the docker runtime does not run on {Host.current().name}",
)
def test_a_service_on_a_runtime_its_engine_does_not_run_on_is_refused_when_the_runtime_is_built(tmp_path):
    from quark_eval.engines.vllm import VllmServer

    class ImageLess(VllmServer):  # not registered: only the declaration differs
        unsupported_runtimes = {"docker": "no image of it is published; use runtime.kind: subprocess"}

    with pytest.raises(
        NotImplementedError,
        match="server 'm': engine.type 'vllm' does not run on runtime.kind 'docker': no image of it is published; "
        "use runtime.kind: subprocess.",
    ):
        DockerRuntime("m", _svc(DOCKER), tmp_path, server=ImageLess())  # a plan builds it, so a dry run refuses it too
