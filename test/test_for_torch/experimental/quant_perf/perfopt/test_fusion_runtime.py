#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Core verifier configuration and tensor snapshot/comparison tests."""

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from test_for_torch.experimental.quant_perf.testing import mock_vllm_parser as _mock_vllm_parser  # noqa: F401

from quark.experimental.torch.mix_precision.vllm_args import VllmArgs
from quark.experimental.torch.quant_perf.runtime import fusion_verifier as runtime


@pytest.mark.parametrize("kind,tp,mode", [("production_graph", 1, 0), ("full_forward", 2, 3), ("eager", 1, 3)])
def test_runtime_preserves_production_options_and_parallel_context(monkeypatch, mock_vllm_parser, kind, tp, mode):
    compilation = {"mode": mode, "custom_ops": ["all"]}
    tokens = ["--dtype=float16", "--kv-cache-dtype=fp8", "--compilation-config=" + json.dumps(compilation)]
    mock_vllm_parser((tokens, {"dtype": "float16", "kv_cache_dtype": "fp8", "compilation_config": compilation}))
    config = SimpleNamespace(parallel_config=SimpleNamespace(disable_custom_all_reduce=False))
    factory = MagicMock()
    factory.return_value.create_engine_config.return_value = config
    distributed = MagicMock()
    active = []

    @contextmanager
    def current(value):
        active.append(value)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setitem(sys.modules, "vllm.config", SimpleNamespace(set_current_vllm_config=current))
    monkeypatch.setitem(sys.modules, "vllm.engine.arg_utils", SimpleNamespace(EngineArgs=factory))
    monkeypatch.setitem(sys.modules, "vllm.distributed", distributed)
    monkeypatch.setitem(
        sys.modules, "vllm.usage.usage_lib", SimpleNamespace(UsageContext=SimpleNamespace(LLM_CLASS="llm"))
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: tp)
    device = MagicMock()
    monkeypatch.setattr(torch.cuda, "set_device", device)
    request = {
        "model": "/model",
        "tp": tp,
        "rank": tp - 1,
        "rendezvous": "tcp://localhost:12345",
        "engine_request": VllmArgs(tokens, defaults={"trust_remote_code": False, "max_model_len": 2304}).to_dict(),
    }
    with runtime.vllm_runtime(request, {"kind": kind}) as context:
        assert active == [config] and context["rank"] == tp - 1
        options = factory.call_args.kwargs
        assert options["dtype"] == "float16" and options["kv_cache_dtype"] == "fp8"
        assert options["trust_remote_code"] is False and options["max_model_len"] == 2304
        assert options["tensor_parallel_size"] == tp
        assert options["compilation_config"] == ({"mode": 0} if kind == "eager" else compilation)
        assert options.get("enforce_eager", False) is (kind == "eager")
    assert not active
    device.assert_called_once_with(tp - 1)
    assert distributed.init_distributed_environment.call_args.kwargs["world_size"] == tp
    distributed.destroy_model_parallel.assert_called_once()
    distributed.destroy_distributed_environment.assert_called_once()
    factory.return_value.create_engine_config.assert_called_once_with(usage_context="llm")


def test_graph_replay_snapshots_survive_reused_output_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    shared = torch.zeros(2, 2)
    case = {
        "kind": "production_graph",
        "rows": 2,
        "layout": "contiguous",
        "steps": ["first", "second"],
        "outputs": ["input", "result"],
        "tensor_roles": {"input": "input", "result": "output"},
    }

    def operation(step):
        value = 1 if step == "first" else 2
        shared.fill_(value)
        return {"input": torch.full((2, 2), value), "result": shared}

    records = runtime.capture_outputs(operation, case, tmp_path, tmp_path)
    outputs = {row["name"]: row for row in records}
    assert torch.equal(torch.load(tmp_path / outputs["first/result"]["path"], weights_only=True), torch.ones(2, 2))
    assert torch.equal(
        torch.load(tmp_path / outputs["second/result"]["path"], weights_only=True), torch.full((2, 2), 2)
    )
    assert all(runtime.digest(tmp_path / row["path"]) == row["sha256"] for row in records)


@pytest.mark.parametrize("scale_delta,passed", [(0.0, True), (0.001, False), (float("nan"), False)])
def test_scale_comparison_stays_bitwise_when_outputs_allow_tolerance(tmp_path, scale_delta, passed):
    case = {
        "outputs": ["result", "scale"],
        "comparison": {"rtol": 0, "atol": 0.002},
        "output_comparisons": {"scale": {"mode": "bitwise"}},
    }
    receipts = []
    for index in range(2):
        outputs = []
        for name, value in {"result": 1 + index * 0.001, "scale": 1 + index * scale_delta}.items():
            # Keep the baseline finite even for the nonfinite candidate case.
            tensor = torch.tensor([1.0 if index == 0 else value])
            path = tmp_path / f"{index}-{name}.pt"
            torch.save(tensor, path)
            outputs.append({"name": name, "path": path.name, "sha256": runtime.digest(path)})
        receipts.append({"outputs": outputs})
    compared = runtime.compare_outputs(tmp_path, case, receipts)
    assert compared["result"]["passed"]
    assert compared["scale"]["passed"] is passed
    assert compared["scale"]["policy"] == {"mode": "bitwise"}
