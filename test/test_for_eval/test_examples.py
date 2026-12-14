# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Every shipped config (examples and e2e cases) loads and passes each backend's checks."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from quark_eval import envs
from quark_eval.config import EvalRequest
from quark_eval.registry import BackendRegistry

ROOT = Path(__file__).parent.parent
CONFIGS = sorted((ROOT / "examples").glob("*.yaml")) + sorted((ROOT / "tests" / "e2e" / "configs").glob("*.yaml"))
PLACEHOLDERS = {
    "URL": "http://h/v1",
    "ONNX_PROVIDER": "cpu",
    "GPUS": "[0]",
    "PIER_TASKS": "/data/deep-swe/tasks",
    "PROBE": "/data/probe",  # a runtime.volumes path: absolute
}


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: str(p.relative_to(ROOT)))
def test_config_passes_every_backend_check(path, monkeypatch, tmp_path):
    # The configs name their paths from the repository's root (./tests/e2e/harbor_dataset), as the e2e suite
    # runs them; a host project (Quark) runs this suite from its own root.
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    text = re.sub(r"\$\{(\w+)\}", lambda m: PLACEHOLDERS.get(m.group(1), "x"), path.read_text())
    config = yaml.safe_load(text)
    for wl in config["workloads"]:
        if wl["backend"] == "pier":  # Pier reads a dataset directory that must exist: an empty one stands in
            wl["tasks"] = [task if Path(task).exists() else str(tmp_path) for task in wl["tasks"]]
    request = EvalRequest.model_validate(config)
    registry = BackendRegistry()
    for wl in request.workloads:
        registry.resolve(wl.backend).check(wl, request.service_for(wl))


# --- the Stage 1 frontier preset ----------------------------------------------------------------

FRONTIER = ROOT / "examples" / "frontier_stage1.yaml"
FRONTIER_SMOKE = ROOT / "tests" / "e2e" / "configs" / "frontier_stage1.yaml"
# What the smoke run lowers: samples, budgets and sandboxes, so the tiny model runs the preset in minutes.
SMOKE_ARGS = {"limit", "repeats", "eval-batch-size", "generation-config"}


def _workloads(path: Path) -> list[dict]:
    return yaml.safe_load(re.sub(r"\$\{(\w+)\}", "x", path.read_text()))["workloads"]


def test_the_frontier_preset_runs_each_benchmark_as_its_example_does():
    # One workload per benchmark, named after it (its workdir), and otherwise the benchmark's own example.
    preset = _workloads(FRONTIER)
    assert [wl["id"] for wl in preset] == [
        "gpqa_diamond",
        "aime26",
        "mmlu_pro",
        "scicode_verified",
        "ifbench",
        "aa_lcr",
        "mmmu_pro_standard",
        "mmmu_pro_vision",
    ]
    for wl in preset:
        (example,) = _workloads(ROOT / "examples" / f"evalscope_{wl['id']}.yaml")
        assert {key: value for key, value in wl.items() if key != "id"} == example, wl["id"]


def _smoke_free(wl: dict) -> dict:
    """``wl`` without what the smoke run may change: the service's name, the smoke knobs, the pinned
    dataset revision, the sandbox pool and the workload's download environment (``runtime.env``)."""
    args = {key: value for key, value in wl.get("args", {}).items() if key not in SMOKE_ARGS}
    for options in args.get("dataset-args", {}).values():
        options.pop("hf_dataset_revision", None)
    if "sandbox" in args:
        args["sandbox"] = {key: value for key, value in args["sandbox"].items() if key != "pool_size"}
    runtime = {key: value for key, value in wl.get("runtime", {}).items() if key != "env"}
    return {**{key: value for key, value in wl.items() if key != "service"}, "args": args, "runtime": runtime}


def test_the_frontier_smoke_case_runs_the_preset_workloads():
    smoke, preset = _workloads(FRONTIER_SMOKE), _workloads(FRONTIER)
    assert [_smoke_free(wl) for wl in smoke] == [_smoke_free(wl) for wl in preset]


def test_the_aa_lcr_judge_reaches_the_local_forwarder_keylessly():
    # args.judge, typed: without api_url EvalScope sends the answers to ModelScope, a gpt-5.x judge refuses
    # max_tokens, and the forwarder adds the gateway's key, so the judge itself gets none (no api_key_env).
    (wl,) = _workloads(ROOT / "examples" / "evalscope_aa_lcr.yaml")
    judge = wl["args"]["judge"]
    (model,) = judge["models"]
    assert judge["strategy"] == "llm" and "extra_args" not in wl
    assert model["api_url"].startswith("http://127.0.0.1:") and "api_key_env" not in model
    assert "max_completion_tokens" in model["generation_config"]
    assert "max_tokens" not in model["generation_config"]
