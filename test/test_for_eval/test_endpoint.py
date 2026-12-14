# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Where a backend reaches its model: the endpoint a request resolves for each workload, and
that a launched service's endpoint reaches every backend without changing the config."""

from __future__ import annotations

import pytest
import yaml

from quark_eval import envs
from quark_eval.backends.bfcl import BfclBackend
from quark_eval.backends.evalscope import EvalScopeBackend
from quark_eval.backends.lmeval import LmEvalBackend
from quark_eval.backends.nemo import NemoBackend
from quark_eval.config import EvalRequest
from quark_eval.endpoint import InProcessEndpoint, ServedEndpoint, ServerNotUp
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.planning import Plan

API = {"engine": {"type": "api", "url": "http://api:8000/v1", "id": "M", "api_key": "sk-secret"}}
LOCAL = {"engine": {"type": "pytorch", "model": "/models/qwen"}}
LAUNCHED = {
    "engine": {"type": "vllm", "model": "/models/qwen", "served_model_name": "qwen"},
    "runtime": {"kind": "subprocess"},
}
# What a launched server's runtime hands over once it is up.
LIVE = ServedEndpoint(url="http://127.0.0.1:41234/v1", model="qwen")


@pytest.fixture(autouse=True)
def _cache(monkeypatch, tmp_path):
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")


def _request(service, backend="echo", tasks=("t",), args=None):
    services = {} if service is None else {"m": service}
    workload = {"backend": backend, "tasks": list(tasks), "args": args or {}}
    return EvalRequest.model_validate({"services": services, "workloads": [workload]})


def test_an_api_service_is_reached_at_its_configured_url():
    request = _request(API)
    endpoint = request.endpoint_for(request.workloads[0])
    assert endpoint == ServedEndpoint(url="http://api:8000/v1", model="M", api_key="sk-secret")
    assert "sk-secret" not in repr(endpoint)


def test_an_in_process_service_is_its_engine():
    request = _request(LOCAL)
    endpoint = request.endpoint_for(request.workloads[0])
    assert isinstance(endpoint, InProcessEndpoint) and endpoint.engine is request.services["m"].engine
    assert endpoint.where() == "in-process"


def test_a_workload_without_a_service_has_no_endpoint():
    request = _request(None)
    assert request.endpoint_for(request.workloads[0]) is None


def test_a_launched_service_has_no_endpoint_until_its_server_is_up():
    request = _request(LAUNCHED)
    with pytest.raises(ServerNotUp, match="service 'm' .* is launched by quark-eval and has no endpoint") as not_up:
        request.endpoint_for(request.workloads[0])
    assert (not_up.value.service, not_up.value.engine_type) == ("m", "vllm")


def test_an_api_service_needs_a_url():
    with pytest.raises(ValueError, match="url"):
        _request({"engine": {"type": "api", "url": ""}})


@pytest.mark.parametrize(
    ("url", "route"),
    [
        ("http://h/v1", "http://h/v1/completions"),
        ("http://h/v1/", "http://h/v1/completions"),
        ("http://h/v1/completions", "http://h/v1/completions"),
        ("http://h/v1/chat/completions", "http://h/v1/chat/completions"),
        ("http://h/v1/responses/", "http://h/v1/responses/"),
    ],
)
def test_a_route_goes_under_a_base_url_and_a_full_url_is_kept(url, route):
    assert ServedEndpoint(url=url).route("/completions") == route


def test_the_runtimes_endpoint_reaches_the_workload_and_the_config_is_unchanged():
    request = _request(LAUNCHED)
    before = request.model_dump()
    live = request.with_endpoints({"m": LIVE})
    assert live.endpoint_for(live.workloads[0]) == LIVE
    assert live.model_dump() == before  # the config still says vllm, not the live URL
    assert "41234" not in yaml.safe_dump(live.model_dump())
    with pytest.raises(ServerNotUp):  # the original request is not changed either
        request.endpoint_for(request.workloads[0])


@pytest.mark.parametrize(
    ("service", "message"),
    [(API, "is not launched by quark-eval"), (LOCAL, "is not launched by quark-eval")],
)
def test_only_a_launched_service_takes_an_endpoint(service, message):
    with pytest.raises(ValueError, match=message):
        _request(service).with_endpoints({"m": LIVE})


def test_an_endpoint_for_an_unknown_service_is_refused():
    with pytest.raises(ValueError, match="no service 'x'"):
        _request(LAUNCHED).with_endpoints({"x": LIVE})


def _command(backend, request, tmp_path):
    """Every phase's argv and env, and the files it writes, as one string."""
    inv = backend.build_invocation(request, request.workloads[0], tmp_path)
    parts = [*inv.env.values()]
    for phase in inv.phases:
        parts += [*phase.argv, *phase.env.values(), *phase.generated_files.values()]
    return " ".join(parts)


@pytest.mark.parametrize(
    ("backend", "name", "tasks", "args", "url"),
    [
        # Each backend's own form of the address: lm-eval and NeMo post to the full route, BFCL takes
        # the /v1 root, EvalScope the base URL.
        (LmEvalBackend(), "lm-eval", ["hellaswag"], {}, "base_url=http://127.0.0.1:41234/v1/completions,"),
        (NemoBackend(), "nemo", ["gsm8k"], {}, "http://127.0.0.1:41234/v1/chat/completions"),
        (BfclBackend(), "bfcl", ["simple_python"], {}, "http://127.0.0.1:41234/v1"),
        (
            EvalScopeBackend(),
            "evalscope",
            ["gsm8k"],
            {"generation-config": {"max_tokens": 10}},
            "http://127.0.0.1:41234/v1",
        ),
    ],
)
def test_every_served_backend_reaches_a_launched_server_at_its_live_url(tmp_path, backend, name, tasks, args, url):
    request = _request(LAUNCHED, name, tasks, args).with_endpoints({"m": LIVE})
    command = _command(backend, request, tmp_path)
    assert url in command
    assert "/models/qwen" not in command  # the served name, not the weights path
    assert "qwen" in command


def test_the_plan_shows_where_each_model_is():
    assert "via=http://api:8000/v1" in RunOrchestrator().plan(_request(API)).overview()
    assert "via=in-process" in RunOrchestrator().plan(_request(LOCAL, "lm-eval", ["hellaswag"])).overview()
    # A launched service cannot be planned until launching is implemented, so ask the plan's own
    # description of a workload directly.
    launched = _request(LAUNCHED)
    assert Plan.where(launched, launched.workloads[0]) == "a vllm server quark-eval launches"
    live = launched.with_endpoints({"m": LIVE})
    assert Plan.where(live, live.workloads[0]) == "http://127.0.0.1:41234/v1"
