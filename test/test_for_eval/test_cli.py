# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Request-building: the ``<backend> run`` sugar (``EvalRequest.for_backend``) vs. a ``--config``
with workloads (``EvalRequest.load``), and the uniform flags as the overrides they are."""

from __future__ import annotations

import pytest

from quark_eval.cli import _request
from quark_eval.config import ApiEngine, EvalRequest, ServiceConfig, SubprocessRuntimeSpec
from quark_eval.errors import ConfigError, OverrideReplacedWarning

_NO_FLAGS = {
    "runtime": None,
    "runtime_image": None,
    "tasks": None,
    "model_url": None,
    "model_id": None,
    "model_source": None,
    "output_dir": None,
    "ext": None,
    "override": (),
}
_SUBPROCESS = {**_NO_FLAGS, "runtime": "subprocess"}  # what <backend> run requires


def _write(tmp_path, body):
    cfg = tmp_path / "run.yaml"
    cfg.write_text(body)
    return str(cfg)


_WITH_WORKLOADS = (
    "services: { main: { engine: { type: api, id: m, url: http://x } } }\n"
    "workloads: [ { backend: lm-eval, service: main, tasks: [hellaswag, mmlu], runtime: { kind: subprocess } } ]\n"
)


def test_config_only_preserves_workload_tasks(tmp_path):
    # ``run --config`` (no backend selector) must keep the config's own workloads/tasks.
    req = _request(None, config=_write(tmp_path, _WITH_WORKLOADS), **_NO_FLAGS)
    assert [wl.backend for wl in req.workloads] == ["lm-eval"]
    assert req.workloads[0].tasks == ["hellaswag", "mmlu"]


def test_backend_sugar_synthesizes_single_workload():
    req = _request("lm-eval", config=None, **{**_SUBPROCESS, "tasks": "hellaswag,mmlu"})
    assert [wl.backend for wl in req.workloads] == ["lm-eval"]
    assert req.workloads[0].tasks == ["hellaswag", "mmlu"]
    assert (
        req.model_dump()
        == EvalRequest.for_backend("lm-eval", ["hellaswag", "mmlu"], runtime=SubprocessRuntimeSpec()).model_dump()
    )


def test_backend_sugar_with_workload_config_errors_loudly(tmp_path):
    # Regression: ``<backend> run --config <multi-workload>`` used to SILENTLY clobber the
    # config's workloads (dropping their tasks). It must now raise instead, in both forms.
    cfg = _write(tmp_path, _WITH_WORKLOADS)
    with pytest.raises(ConfigError, match="conflicts with a config"):
        _request("lm-eval", config=cfg, **_SUBPROCESS)
    with pytest.raises(ValueError, match="conflicts with a config"):
        EvalRequest.for_backend("lm-eval", config=cfg, runtime=SubprocessRuntimeSpec())


def test_backend_sugar_with_workload_free_config_is_allowed(tmp_path):
    # A --config that only sets shared fields (no workloads) is fine alongside the sugar.
    cfg = _write(tmp_path, "services: { main: { engine: { type: api, id: m, url: http://x } } }\noutput_dir: ./out\n")
    req = _request("echo", config=cfg, **{**_SUBPROCESS, "tasks": "a,b"})
    assert req.workloads[0].backend == "echo"
    assert req.workloads[0].tasks == ["a", "b"]
    assert req.output_dir == "./out"


def test_model_flags_build_an_api_service_like_a_service_config():
    model = {**_SUBPROCESS, "tasks": "gsm8k", "model_url": "http://h/v1", "model_id": "M"}
    req = _request("lm-eval", config=None, **{**model, "model_source": "local-chat-completions"})
    svc = req.service_for(req.workloads[0])
    assert svc.engine.type == "api"
    assert (svc.url, svc.id, svc.source) == ("http://h/v1", "M", "local-chat-completions")
    engine = ApiEngine(url="http://h/v1", id="M", source="local-chat-completions")
    assert (
        req.model_dump()
        == EvalRequest.for_backend(
            "lm-eval", ["gsm8k"], service=ServiceConfig(engine=engine), runtime=SubprocessRuntimeSpec()
        ).model_dump()
    )


def test_model_id_flag_overrides_the_config_service(tmp_path):
    # --model-id alone merges into the YAML's service, which already has the url.
    cfg = _write(tmp_path, "services: { main: { engine: { type: api, id: m, url: http://x } } }\n")
    req = _request("echo", config=cfg, **{**_SUBPROCESS, "tasks": "t", "model_id": "M"})
    svc = req.service_for(req.workloads[0])
    assert (svc.url, svc.id) == ("http://x", "M")
    assert "services.main.engine.id: m → M" in [str(c) for c in req.changes]


def test_model_id_flag_without_any_url_is_rejected():
    with pytest.raises(ConfigError, match="url"):
        _request("lm-eval", config=None, **{**_SUBPROCESS, "tasks": "t", "model_id": "M"})


def test_output_dir_and_ext_flags_are_overrides_before_dash_o(tmp_path):
    cfg = _write(tmp_path, _WITH_WORKLOADS)
    flags = {**_NO_FLAGS, "output_dir": "flag", "ext": "./x"}
    assert _request(None, config=cfg, **flags).output_dir == "flag"
    with pytest.warns(OverrideReplacedWarning, match="-O 'output_dir=dash-O' replaces --output-dir"):
        assert _request(None, config=cfg, **{**flags, "override": ("output_dir=dash-O",)}).output_dir == "dash-O"
    api = EvalRequest.load(cfg, overrides={"output_dir": "flag", "ext": "./x"})
    assert _request(None, config=cfg, **flags).model_dump() == api.model_dump()
