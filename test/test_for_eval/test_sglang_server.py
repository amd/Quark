# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``engine.type: sglang`` on ``runtime.kind: docker`` (QUARK-1787): the ``docker run`` command,
the flags quark-eval owns, no API key, and a whole run against the stand-in docker CLI (see
conftest.py), so nothing here needs Docker or a GPU."""

from __future__ import annotations

import os
import sys

import pytest

from quark_eval import envs
from quark_eval.config import ServiceConfig
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.endpoint import DockerBridgeNetwork, ServedEndpoint
from quark_eval.engines.sglang import SglangServer
from quark_eval.errors import ConfigError
from quark_eval.host import Host
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.runtime import ServiceRuntime
from quark_eval.servers import EngineServer

pytestmark = pytest.mark.skipif(
    Host.current().name in DockerRuntime.unsupported_hosts,
    reason=f"the docker runtime does not run on {Host.current().name}",
)


@pytest.fixture(autouse=True)
def _rocm_machine(monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "rocm")
    for key in [k for k in os.environ if k.startswith(("HF_", "HUGGING_FACE_"))]:
        monkeypatch.delenv(key)


class _FastSglang(SglangServer):
    poll_interval = 0.05


def _cfg(engine=None, **runtime) -> ServiceConfig:
    return ServiceConfig.model_validate(
        {
            "engine": {"type": "sglang", "model": "/m", "startup_timeout": 20, **(engine or {})},
            "runtime": {"kind": "docker", "image": "lmsysorg/sglang:test", **runtime},
        }
    )


def _container(tmp_path, engine=None, **runtime) -> DockerRuntime:
    return DockerRuntime(
        "m", _cfg(engine, **runtime), tmp_path / "logs", server=_FastSglang(), term_timeout=3, kill_timeout=3
    )


def _option(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == flag]


def test_sglang_is_registered_and_runs_on_the_docker_runtime(tmp_path):
    assert isinstance(EngineServer.for_type("sglang"), SglangServer)
    runtime = ServiceRuntime.for_service("m", _cfg(), tmp_path)
    assert type(runtime) is DockerRuntime and isinstance(runtime.server, SglangServer)


def test_sglang_declares_it_runs_from_an_image_only_and_a_subprocess_is_refused_with_the_reason(tmp_path):
    """No lock to build a venv from, so the adapter says so (``unsupported_runtimes``), and the subprocess
    runtime is refused when it is built: a plan or dry run rejects it, before any work."""
    assert set(SglangServer.unsupported_runtimes) == {"subprocess"} and SglangServer.lock is None
    svc = ServiceConfig.model_validate({"engine": {"type": "sglang", "model": "/m"}, "runtime": {"kind": "subprocess"}})
    with pytest.raises(NotImplementedError) as raised:
        ServiceRuntime.for_service("m", svc, tmp_path)
    message = str(raised.value)
    assert message.startswith("server 'm': engine.type 'sglang' does not run on runtime.kind 'subprocess': ")
    assert "ships no lock" in message and "runtime.kind: docker" in message


def test_docker_runs_sglangs_launcher_module_from_the_image(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    server = _container(tmp_path, {"served_model_name": "qwen", "args": ["--tp-size", "2"]}, args=["--memory", "64g"])
    argv = server.command(8123)
    assert _option(argv, "--publish") == ["127.0.0.1:8123:8123"]
    assert argv[argv.index("--memory") :] == [
        "--memory", "64g",
        "--entrypoint", "python3", "lmsysorg/sglang:test",
        "-m", "sglang.launch_server", "--model-path", "/m", "--host", "0.0.0.0", "--port", "8123",
        "--served-model-name", "qwen", "--tp-size", "2",
    ]  # fmt: skip


def test_the_endpoint_is_v1_at_the_published_port_and_readiness_is_health(tmp_path):
    server = _container(tmp_path, {"served_model_name": "qwen"})
    assert server.endpoint(8123) == ServedEndpoint(url="http://127.0.0.1:8123/v1", model="qwen", engine="sglang")
    assert SglangServer().probe("http://127.0.0.1:1", server.engine) == "GET http://127.0.0.1:1/health"


def test_engine_health_path_overrides_the_default_readiness_path(tmp_path):
    server = _container(tmp_path, {"health_path": "/health_generate"})
    assert SglangServer().probe("http://127.0.0.1:1", server.engine) == "GET http://127.0.0.1:1/health_generate"


@pytest.mark.parametrize(
    ("args", "field"),
    [
        (["--model-path", "/other"], "engine.model"),
        (["--model", "/other"], "engine.model"),  # a prefix
        (["--model_path=/other"], "engine.model"),  # and _ for -
        (["--served-model-name", "x"], "engine.served_model_name"),
        (["--host=0.0.0.0"], "execution.where"),
        (["--port", "9000"], "runtime.port"),
    ],
)
def test_engine_args_may_not_set_the_flags_quark_eval_generates(tmp_path, args, field):
    with pytest.raises(ValueError, match=f"set {field} instead"):
        _container(tmp_path, {"args": args})


@pytest.mark.parametrize("args", [["--config", "x.yaml"], ["--config=x.yaml"], ["--conf", "x.yaml"]])
def test_engine_args_may_not_name_a_config_file(tmp_path, args):
    with pytest.raises(ValueError, match="engine.args must not set --conf.*: its file can set the model"):
        _container(tmp_path, {"args": args})


@pytest.mark.parametrize(
    "args",
    [
        ["--api-key", "k"],
        ["--api_key=k"],
        ["--admin-api-key", "k"],
        ["--admin_api_key=k"],
        ["--ssl-keyfile-password", "p"],
        ["--ssl_keyfile_password=p"],
    ],
)
def test_engine_args_may_not_carry_a_secret_on_the_command_line(tmp_path, args):
    """``--api-key`` is refused, not reserved: the field it would point at, ``engine.api_key``, is refused too."""
    with pytest.raises(ValueError, match="engine.args must not set --.*: it carries a secret") as raised:
        _container(tmp_path, {"args": args})
    assert "instead" not in str(raised.value)


def test_engine_args_keep_flags_that_only_start_with_a_reserved_name(tmp_path):
    args = ["--model-loader-extra-config", "{}", "--tp-size", "2", "--mem-fraction-static", "0.05"]
    assert _container(tmp_path, {"args": args}).command(1)[-len(args) :] == args


def test_an_api_key_is_refused_because_sglang_has_no_channel_for_it_off_the_command_line(tmp_path):
    assert SglangServer.api_key_env is None
    with pytest.raises(
        ValueError, match="engine.api_key is not supported for engine.type sglang: it reads no key from its environment"
    ) as raised:
        _container(tmp_path, {"api_key": "sk-secret"})
    assert "sk-secret" not in str(raised.value)


def test_the_exposure_warning_says_sglang_takes_no_key_instead_of_asking_for_one(tmp_path):
    server = DockerRuntime(
        "m",
        _cfg(),
        tmp_path / "logs",
        server=_FastSglang(),
        client_networks=[DockerBridgeNetwork()],
    )
    [warning] = server.exposure_warnings()
    text = str(warning)
    assert "server 'm' listens on all interfaces" in text
    assert "sglang takes no API key" in text and "network must be trusted or restricted" in text
    assert "Set services.m.engine.api_key" not in text


def test_an_sglang_python_override_is_an_error_because_it_runs_from_an_image_only(monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_SGLANG_PYTHON", sys.executable)
    with pytest.raises(ConfigError, match="QUARK_EVAL_SGLANG_PYTHON is set.*runs from an image only"):
        RunOrchestrator._check_engine_overrides()  # what plan() and run() call first


def test_a_server_listing_only_its_model_path_serves_the_name_workloads_send(tmp_path, docker):
    """SGLang lists the model path when no served name is set (#116 checks /v1/models against it)."""
    with _container(tmp_path) as endpoint:
        assert endpoint.model == "/m"


def test_a_custom_served_model_name_is_what_the_server_lists_and_the_workloads_send(tmp_path, docker):
    with _container(tmp_path, {"served_model_name": "qwen"}) as endpoint:
        assert endpoint.model == "qwen"


def test_a_whole_run_starts_waits_for_health_and_removes_the_container(tmp_path, docker):
    server = _container(tmp_path, {"args": ["--mem-fraction-static", "0.05"]})
    with server as endpoint:
        assert endpoint.url.endswith("/v1")
        [run] = docker.runs()
        assert _option(run, "--entrypoint") == ["python3"] and "sglang.launch_server" in run
    assert not [p for p in docker.state.iterdir() if p.name == server.container]
