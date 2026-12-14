#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""GPU-free tests for Quark public mixed-precision search integration."""

from __future__ import annotations

import fnmatch
import json
import shutil
import sys
from copy import deepcopy
from dataclasses import fields
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from test_for_torch.experimental.quant_perf.testing import mock_vllm_parser as _mock_vllm_parser  # noqa: F401

from quark.experimental.torch.quant_perf.quantize.search import (
    _candidate_queue_from_result,
    _effective_exclude_patterns,
    _hardware_target,
    _resolve_layer_precision_candidates,
    _search_runtime_args,
    accept_current_search_candidate,
    search_prepared_executor,
)
from quark.experimental.torch.quant_perf.session.spec import Checkpoint, RuntimeContext, Spec, StageError

from .quant_artifact_fixtures import (
    write_valid_quant_checkpoint,
)

pytestmark = pytest.mark.usefixtures("isolated_gpu_visibility")


@pytest.mark.parametrize(
    "status,retry,change",
    [
        ("completed", False, None),
        ("completed", True, None),
        ("partial_timeout", False, None),
        ("failed", False, None),
        ("running", False, None),
        ("incomplete_failure", True, None),
        ("completed", False, "legacy_refresh"),
        ("completed", False, "alias"),
        ("completed", False, "source"),
        ("completed", False, "request"),
        ("completed", False, "args"),
        ("completed", False, "version"),
        ("completed", False, "profile"),
        ("completed", False, "preparation"),
        ("completed", False, "binding"),
    ],
)
def test_search_resume_validates_runtime_only_before_new_search(tmp_path, monkeypatch, status, retry, change):
    from dataclasses import asdict, replace

    from test_for_torch.test_profile_roofline import baseline

    from quark.experimental.torch.mix_precision.checkpoint_metadata import checkpoint_source_stamp
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
    from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer
    from quark.experimental.torch.quant_perf.quantize import search
    from quark.experimental.torch.roofline.profile import model_fingerprint

    (tmp_path / "config.json").write_text("{}")
    runtime = {**baseline().runtime, "environment": {"VLLM_CACHE_ROOT": "old-cache"}}
    profile = replace(baseline(), model_fingerprint=model_fingerprint(str(tmp_path)), runtime=runtime)
    profile_path = tmp_path / "baseline_roofline" / "profile.json"
    profile_path.parent.mkdir()
    profile.save(profile_path)
    original_profile = profile_path.read_bytes()
    candidate = {"self_attn_mode": "ptpc_fp8"}
    config = {
        "hardware": "mi355",
        "max_configs": 4 if status == "failed" else 8,
        "roofline_method": "profile_roofline",
        "roofline_scenario": asdict(profile.scenario),
        "roofline_profile_dir": str(profile_path.parent),
        "roofline_runtime_env": runtime["environment"],
    }
    quantizer = MixPrecisionQuantizer(MixPrecisionConfig(**config))
    context = {"method": "profile_roofline", "profile_id": profile.artifact_id, "profile_path": str(profile_path)}
    preparation = {
        "model_path": str(tmp_path),
        "source_stamp": checkpoint_source_stamp(str(tmp_path)),
        "request": quantizer._search_request(),
        "input_runtime_args": [],
        "metadata_source": "transformers",
        "source_weight_bitwidth_by_layer": None,
        "resolved_hf_trust_remote_code": True,
        "export_route": {"file2file": False, "reason": None},
        "roofline_context": context,
    }
    if change == "legacy_refresh":
        preparation["request"].update(roofline_runtime_env={"VLLM_CACHE_ROOT": "refreshed-cache"})
    elif change == "binding":
        preparation["source_stamp"] = []
    spec = _runtime_spec(tmp_path, retry_accuracy_gate=retry, roofline_method="profile_roofline")
    ckpt = Checkpoint.fresh(spec)
    result = {
        "best_config": candidate,
        "all_results": [
            {"config": {"self_attn_mode": mode}, "metrics": {"gsm8k": 0.89}, "is_valid": mode == "ptpc_fp8"}
            for mode in ("native", "ptpc_fp8", "mxfp4", "mxfp4_fp8")
        ],
        "total_configs_evaluated": 4,
        "total_configs_available": 8,
        "roofline_context": context,
    }
    ckpt.state["mix_precision_search"].update(
        status="failed" if status == "incomplete_failure" else status,
        termination_reason="search_execution_failed",
        vllm_args_version=search.VLLM_ARGS_VERSION,
        config=deepcopy(config),
        runtime_args=[],
        result=deepcopy(result),
        candidate_queue=[{"config": candidate, "status": "pending"}],
    )
    search._persist_preparation(ckpt, preparation, str(tmp_path))
    if change == "source":
        (tmp_path / "config.json").write_text('{"changed": true}')
    elif change == "alias":
        alias = tmp_path / "alias"
        alias.symlink_to(tmp_path, target_is_directory=True)
        spec = replace(spec, base_model=str(alias))
    elif change == "request":
        config["eval_threshold"] = 1.04
    elif change == "args":
        ckpt.state["mix_precision_search"]["runtime_args"] = ["--changed"]
    elif change == "version":
        ckpt.state["mix_precision_search"]["vllm_args_version"] = -1
    elif change == "profile":
        replace(profile, total_time_s=profile.total_time_s * 2).save(profile_path)
    elif change == "preparation":
        reference = ckpt.state["mix_precision_search"]["preparation"]
        Path(reference["path"]).write_text("{}")
    config["roofline_runtime_env"] = {"VLLM_CACHE_ROOT": "current-cache"}
    monkeypatch.setattr(search, "_build_mix_precision_config_kwargs", lambda _spec: deepcopy(config))
    monkeypatch.setattr(search, "_search_runtime_args", lambda _spec: [])
    monkeypatch.setattr(search, "_search_context_args", lambda _spec, _config, args: args)

    def load_metadata(self, *args, **kwargs):
        profile.validate_compatibility(
            spec.base_model, profile.scenario, runtime={**runtime, "environment": self.config.roofline_runtime_env}
        )
        raise AssertionError("Finished search must not prepare or score candidates again")

    monkeypatch.setattr(MixPrecisionQuantizer, "_load_search_metadata", load_metadata)
    if status in {"running", "incomplete_failure"}:
        with pytest.raises((ValueError, StageError), match="runtime mismatch"):
            search.prepare_module_search(spec, ckpt)
    elif change not in {None, "legacy_refresh", "alias"}:
        with pytest.raises((ValueError, StageError)) as failure:
            search.prepare_module_search(spec, ckpt)
        if change == "binding":
            assert isinstance(failure.value, StageError) and failure.value.code == "stale_search_preparation"
    else:
        assert search.prepare_module_search(spec, ckpt) == preparation
        loaded = Checkpoint.load(tmp_path)
        assert loaded.state["mix_precision_search"]["result"] == result
        assert search.load_search_preparation(loaded.state) == preparation
    if change != "profile":
        assert profile_path.read_bytes() == original_profile


def _runtime_spec(tmp_path, **overrides):
    return Spec(
        model_dir=str(tmp_path),
        base_model=str(tmp_path),
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=128,
        osl=128,
        quant_strategy=None,
        roofline_method=overrides.pop("roofline_method", "op_roofline"),
        session_dir=str(tmp_path),
        **overrides,
    )


@pytest.mark.parametrize(
    "kind,new_field,old_field,value",
    [
        ("mixed_precision", "initial_config", "kv_cache_quant", True),
        ("session", "initial_search_config", "search_timeout_s", 1234.0),
    ],
)
def test_initial_config_preserves_existing_positional_arguments(tmp_path, kind, new_field, old_field, value):
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig

    config = MixPrecisionConfig() if kind == "mixed_precision" else _runtime_spec(tmp_path)
    args = []
    for item in fields(config):
        if not item.init or item.name == new_field:
            continue
        args.append(value if item.name == old_field else getattr(config, item.name))
        if item.name == old_field:
            break
    restored = type(config)(*args)
    assert getattr(restored, old_field) == value
    assert getattr(restored, new_field) is None


def test_initial_search_config_cli_roundtrip_and_public_api(tmp_path):
    from quark.experimental.torch.quant_perf import cli
    from quark.experimental.torch.quant_perf.quantize.search import _build_mix_precision_config_kwargs

    recipe = {
        "self_attn_mode": "fp8",
        "dense_mlp_mode": "mxfp4",
        "routed_moe_mode": "mxfp4",
        "shared_expert_mode": "native",
        "kv_cache_mode": "native",
        "attention_mode": "native",
    }
    parser = cli.build_parser()
    base_args = ["--model", str(tmp_path), "--session-dir", str(tmp_path)]
    args = parser.parse_args(
        [
            *base_args,
            "--gpu-type",
            "mi350x",
            "--max-search-candidates",
            "8",
            "--initial-search-config",
            json.dumps(recipe),
        ]
    )
    spec = cli.build_spec(args)
    assert Spec.from_dict(spec.to_dict()).initial_search_config == recipe
    kwargs = _build_mix_precision_config_kwargs(spec)
    assert kwargs["initial_config"] == recipe
    assert kwargs["max_configs"] == 8
    Checkpoint.fresh(spec).save()
    restored = cli._restore_compatibility_request(parser, base_args, cli.build_spec(parser.parse_args(base_args)))
    assert restored.initial_search_config == recipe


@pytest.mark.parametrize(
    "recipe",
    [
        [],
        {},
        {"unknown_mode": "fp8"},
        {"self_attn_mode": 4},
        {"self_attn_mode": "unknown"},
        {"kv_cache_mode": "mxfp4"},
        {"attention_mode": "mxfp4"},
    ],
)
def test_initial_search_config_rejects_invalid_recipe(tmp_path, recipe):
    with pytest.raises(ValueError, match="initial_search_config"):
        _runtime_spec(tmp_path, initial_search_config=recipe)


@pytest.mark.parametrize(
    "changed",
    [
        None,
        "interrupted",
        "advanced",
        "checkpoint",
        "source",
        "request",
        "config",
        "runtime",
        "records",
        "version",
        "legacy",
    ],
)
def test_accuracy_retry_restores_finished_search_without_rescreening(tmp_path, monkeypatch, changed):
    from quark.experimental.torch.quant_perf.quantize import search

    spec = _runtime_spec(tmp_path, retry_accuracy_gate=True, max_search_candidates=2)
    preparation = {
        "model_path": str(tmp_path),
        "source_stamp": search.checkpoint_source_stamp(str(tmp_path)),
        "request": {},
    }
    candidate = {"routed_moe_mode": "mxfp4"}
    checkpoint = tmp_path / "archived_export"
    write_valid_quant_checkpoint(checkpoint)
    completed = {
        "status": "completed",
        "vllm_args_version": search.VLLM_ARGS_VERSION,
        "config": search._plain(search._build_mix_precision_config_kwargs(spec)),
        "runtime_args": [],
        "preparation": preparation,
        "result": {"total_configs_evaluated": 2, "all_results": [{"config": candidate}] * 2},
        "candidate_queue": [{"config": candidate, "status": "accepted", "real_gate": {"passed": True}}],
        "candidate_cursor": 0,
    }
    archived = {"mix_precision_search": completed, "quant_ckpt_dir": str(checkpoint)}
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["day0"] = {"bindings": {"search": "new-runtime"}, "history": [archived]}
    current = deepcopy(preparation)
    if changed == "legacy":
        completed["preparation"].pop("source_stamp")
    if changed in {"source", "request"}:
        current["source_stamp" if changed == "source" else "request"] = "changed"
    elif changed in {"config", "runtime", "version"}:
        completed[{"config": "config", "runtime": "runtime_args", "version": "vllm_args_version"}[changed]] = "changed"
    elif changed == "records":
        completed["result"]["all_results"].pop()
    elif changed == "checkpoint":
        (checkpoint / "model.safetensors").unlink()
    elif changed == "interrupted":
        completed["candidate_queue"][0].update(status="exported", real_gate=None)
    elif changed == "advanced":
        search.advance_search_candidate(archived, attempt={"passed": False})
        completed["candidate_queue"].append({"config": {"routed_moe_mode": "fp8"}, "status": "pending"})

    def prepare(*args, **kwargs):
        ckpt.state["mix_precision_search"]["preparation"] = current
        return current

    monkeypatch.setattr(search, "prepare_module_search", prepare)
    monkeypatch.setattr(search, "_search_runtime_args", lambda _spec: [])
    if changed in {None, "interrupted", "legacy"}:
        monkeypatch.setattr(
            search, "_mix_precision_api", lambda: pytest.fail("a valid export must bypass search/export")
        )
        restored = search.run_module_search(spec, ckpt)
    else:
        restored = search._reuse_finished_search_checkpoint(spec, ckpt)
    state = ckpt.state["mix_precision_search"]
    if changed in {"source", "request", "config", "runtime", "records", "version"}:
        assert restored is None and not state.get("result")
    else:
        assert state["result"]["total_configs_evaluated"] == 2
        assert ckpt.state["accuracy_validation"] is None
        if changed in {"advanced", "checkpoint"}:
            assert restored is None and ckpt.state["quant_ckpt_dir"] is None
            if changed == "advanced":
                assert state["candidate_queue"][0]["status"] == "rejected"
                assert state["candidate_cursor"] == 1
        else:
            assert restored == str(checkpoint)
            assert ckpt.state["best_candidate"] == candidate
            assert state["candidate_queue"][0]["status"] == "exported"
            assert "real_gate" not in state["candidate_queue"][0]


@pytest.mark.parametrize(
    "archived_status", ["completed", "partial_timeout", "failed", "unbound", "changed_binding", "changed_preparation"]
)
def test_accuracy_retry_does_not_restore_invalidated_screening(tmp_path, monkeypatch, archived_status):
    from quark.experimental.torch.quant_perf.quantize import search

    spec = _runtime_spec(tmp_path, retry_accuracy_gate=True, max_search_candidates=2)
    preparation = {"model_path": str(tmp_path), "source_stamp": [["config.json", 2, 1]], "request": {}}
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["day0"] = {"bindings": {"search": "runtime-v1"}}
    ckpt.state["mix_precision_search"] = {
        "status": archived_status if archived_status in {"completed", "partial_timeout"} else "failed",
        "termination_reason": "search_execution_failed",
        "config": search._plain(search._build_mix_precision_config_kwargs(spec)),
        "runtime_args": [],
        "preparation": preparation,
        "result": {"total_configs_evaluated": 2, "total_configs_available": 12},
        "candidate_queue": [{"config": {"routed_moe_mode": "mxfp4"}}],
    }
    ckpt.invalidate_evidence("execution contract changed", search=True)
    archived = ckpt.state["day0"]["history"][-1]
    if archived_status not in {"failed", "unbound"}:
        archived["search_binding"] = "runtime-v1"
    if archived_status in {"failed", "changed_binding"}:
        ckpt.state["day0"]["bindings"]["search"] = "runtime-v2"
    if archived_status == "unbound":
        ckpt.state["day0"].pop("bindings")
    current = deepcopy(preparation)
    if archived_status == "changed_preparation":
        current["source_stamp"] = [["config.json", 3, 2]]

    def prepare(*_args, **_kwargs):
        ckpt.state["mix_precision_search"]["preparation"] = current
        return current

    monkeypatch.setattr(search, "prepare_module_search", prepare)
    monkeypatch.setattr(search, "_search_runtime_args", lambda _spec: [])
    assert search._reuse_finished_search_checkpoint(spec, ckpt) is None
    assert not ckpt.state["mix_precision_search"].get("result")


@pytest.mark.parametrize(
    "changed_field",
    [
        None,
        "implicit_context",
        "explicit_context",
        "tensor_parallel",
        "tensor_parallel_implicit_context",
        "tensor_parallel_other_option",
        "model_path",
        "source_stamp",
        "request",
        "input_runtime_args",
        "checkpoint",
        "candidate",
    ],
)
def test_accuracy_retry_reuses_user_closed_export_after_runtime_invalidation(
    tmp_path, monkeypatch, mock_vllm_parser, changed_field
):
    from quark.experimental.torch.quant_perf.quantize import search

    spec = _runtime_spec(
        tmp_path,
        retry_accuracy_gate=True,
        eval_profile=SimpleNamespace()
        if changed_field in {"implicit_context", "explicit_context", "tensor_parallel_implicit_context"}
        else None,
        vllm_extra_args=["--max-model-len=8192"] if changed_field == "explicit_context" else [],
    )
    if changed_field == "explicit_context":
        mock_vllm_parser(
            (spec.expanded_vllm_args, {"max_model_len": 8192}),
            (["--max-model-len", "8192"], {"max_model_len": 8192}),
        )
    exported = tmp_path / "artifacts" / "history" / "1"
    write_valid_quant_checkpoint(exported)
    recipe = {"dense_mlp_mode": "native", "routed_moe_mode": "mxfp4", "kv_cache_mode": "native"}
    preparation = {
        "model_path": str(tmp_path),
        "source_stamp": [["config.json", 2, 1]],
        "request": {"search_modes": ["native", "mxfp4"]},
        "input_runtime_args": [],
    }
    historical_search = {
        "status": "completed",
        "termination_reason": "user_requested_winner_export",
        "result": {"total_configs_evaluated": 3, "best_config": {"dense_mlp_mode": "ptpc_fp8"}},
        "candidate_queue": [{"config": recipe, "status": "rejected"}],
        "candidate_cursor": 1,
    }
    history = {
        "quant_ckpt_dir": str(exported),
        "preparation": preparation,
        "mix_precision_search": historical_search,
        "accuracy_attempts": [{"candidate": recipe, "passed": False}],
        "baseline_gsm8k": 0.95,
    }
    ckpt = Checkpoint(tmp_path, {"day0": {"history": [history]}, "mix_precision_search": {}})
    current_preparation = dict(preparation)
    if changed_field in {"tensor_parallel", "tensor_parallel_implicit_context", "tensor_parallel_other_option"}:
        previous_args = ["--tensor-parallel-size", "4", "--max-num-seqs", "64"]
        current_args = ["--tensor-parallel-size=8", "--max-num-seqs", "64"]
        previous_values = {"tensor_parallel_size": 4, "max_num_seqs": 64}
        current_values = {"tensor_parallel_size": 8, "max_num_seqs": 64}
        if changed_field == "tensor_parallel_implicit_context":
            current_args.extend(["--max-model-len", "8192"])
            current_values["max_model_len"] = 8192
        elif changed_field == "tensor_parallel_other_option":
            current_args[-1] = "32"
            current_values["max_num_seqs"] = 32
        preparation["input_runtime_args"] = previous_args
        current_preparation["input_runtime_args"] = current_args
        mock_vllm_parser((previous_args, previous_values), (current_args, current_values))
    elif changed_field in {"implicit_context", "explicit_context"}:
        current_preparation["input_runtime_args"] = ["--max-model-len", "8192"]
    elif changed_field == "checkpoint":
        (exported / "model.safetensors").unlink()
    elif changed_field == "candidate":
        history["accuracy_attempts"] = []
    elif changed_field:
        current_preparation[changed_field] = "changed"
    monkeypatch.setattr(search, "prepare_module_search", lambda *_args, **_kwargs: current_preparation)
    monkeypatch.setattr(search, "_search_runtime_args", lambda _spec: [])

    def reject_new_search():
        pytest.fail("An accuracy retry must not score another configuration after the user closed search")

    monkeypatch.setattr(search, "_mix_precision_api", reject_new_search)
    if changed_field not in {None, "implicit_context", "tensor_parallel", "tensor_parallel_implicit_context"}:
        with pytest.raises(StageError, match="user-closed search"):
            search.run_module_search(spec, ckpt)
        assert ckpt.state["mix_precision_search"] == {}
    else:
        assert search.run_module_search(spec, ckpt) == str(exported)
        assert ckpt.state["best_candidate"] == recipe
        assert ckpt.state["mix_precision_search"]["result"]["total_configs_evaluated"] == 3
        assert ckpt.state["mix_precision_search"]["candidate_cursor"] == 1
        if changed_field in {"tensor_parallel", "tensor_parallel_implicit_context"}:
            assert ckpt.state["mix_precision_search"]["checkpoint_reuse"]["runtime_arg_changes"] == {
                "tensor_parallel_size": [4, 8]
            }
        assert ckpt.state.get("baseline_gsm8k") is None
        assert ckpt.state.get("accuracy_validation") is None
        ckpt.state["mix_precision_search"]["candidate_queue"][0]["status"] = "new-runtime"
        assert historical_search["candidate_queue"][0]["status"] == "rejected"


@pytest.mark.parametrize("metrics", [{}, {"gsm8k": float("nan")}, {"gsm8k": float("inf")}, {"gsm8k": True}])
def test_candidate_queue_requires_finite_scoring_evidence(metrics):
    recipe = {"mlp_mode": "ptpc_fp8"}
    result = SimpleNamespace(
        best_config=recipe,
        all_results=[SimpleNamespace(config=recipe, metrics=metrics, relative_change={}, is_valid=True, rank=1)],
    )
    assert _candidate_queue_from_result(result) == []


@pytest.mark.parametrize("scored", [False, True])
def test_independent_export_does_not_select_or_replace_checkpoint(tmp_path, monkeypatch, scored):
    from quark.experimental.torch.quant_perf.quantize import search

    recipe = {"dense_mlp_mode": "ptpc_fp8", "kv_cache_mode": "native"}
    preparation = {
        "model_path": str(tmp_path),
        "request": {},
        "configs": [recipe],
        "start_index": 0,
        "temporary_start": {"index": 0},
        "input_runtime_args": [],
    }
    spec = _runtime_spec(tmp_path, day0_support=True)
    ckpt = Checkpoint(tmp_path, {})
    preparation.update(source_stamp=[], metadata={}, export_route={"file2file": False, "reason": None})
    ckpt.state.update(
        mix_precision_search={"preparation": preparation},
        quant_ckpt_dir="old-checkpoint",
        best_candidate={"old": "recipe"},
    )
    if scored:
        ckpt.state["mix_precision_search"] = {
            "status": "failed",
            "preparation": preparation,
            "export": {"file2file": False, "reason": None},
            "result": {"best_config": recipe},
            "candidate_queue": [{"config": recipe, "search_metrics": {"gsm8k": 0.5}}],
        }
    from quark.experimental.torch.mix_precision.export_plan import ExportPlan

    monkeypatch.setattr(
        "quark.experimental.torch.mix_precision.checkpoint_metadata.CheckpointMetadata.from_dict",
        lambda value: object(),
    )
    monkeypatch.setattr(
        ExportPlan,
        "independent",
        lambda source, config, *, prepared_search: ExportPlan(
            source,
            [],
            object(),
            prepared_search["configs"][0],
            {"file2file": True, "reason": "Day 0 independent checkpoint export"},
            "temporary_start",
        ),
    )
    monkeypatch.setattr(search, "prepare_module_search", lambda *_args, **_kwargs: preparation)

    class Quantizer:
        def __init__(self, _config):
            self.config = SimpleNamespace(file2file_quantization=False)
            self.export_file2file = False
            self.export_reason = None

        def export_config(self, config, path, *, file2file_quantization, export_route):
            assert config == recipe and file2file_quantization is False
            self.export_file2file = bool((export_route or {}).get("file2file"))
            self.export_reason = (export_route or {}).get("reason")
            assert self.export_file2file is (not scored)
            write_valid_quant_checkpoint(Path(path))

    monkeypatch.setattr(
        search,
        "_mix_precision_api",
        lambda: SimpleNamespace(MixPrecisionConfig=lambda **kwargs: kwargs, MixPrecisionQuantizer=Quantizer),
    )
    path = search.export_temporary_start(spec, ckpt)
    artifact = ckpt.state["quantization_artifacts"][0]
    assert artifact["path"] == path
    assert artifact["role"] == ("artifact_only" if scored else "temporary_start")
    assert artifact["simulation_score"] == (0.5 if scored else None)
    assert artifact["selection_status"] == "not_selected"
    assert artifact["export_route"] == {
        "file2file": not scored,
        "reason": None if scored else "Day 0 independent checkpoint export",
    }
    assert ckpt.state["quant_ckpt_dir"] == "old-checkpoint"
    assert ckpt.state["best_candidate"] == {"old": "recipe"}
    assert search.export_temporary_start(spec, ckpt) == path
    assert len(ckpt.state["quantization_artifacts"]) == 1
    if not scored:
        spec = _runtime_spec(tmp_path, day0_support=False)
        with pytest.raises(ValueError, match="policy_disabled"):
            search.export_temporary_start(spec, ckpt)


@pytest.mark.parametrize(
    "scenario,error_type",
    [
        ("new_failure", AttributeError),
        ("already_failed", RuntimeError),
        ("bindings_changed", RuntimeError),
        ("fallback_failed", RuntimeError),
        ("ordinary", AttributeError),
        ("ordinary", RuntimeError),
        ("storage_failure", OSError),
    ],
)
def test_failed_standard_artifact_uses_day0_file2file(tmp_path, monkeypatch, scenario, error_type):
    from quark.experimental.torch.mix_precision.export_plan import ExportPlan
    from quark.experimental.torch.quant_perf.quantize import search

    static = {"dense_mlp_mode": "fp8", "kv_cache_mode": "native"}
    fallback = {**static, "dense_mlp_mode": "ptpc_fp8"}
    spec = _runtime_spec(tmp_path, day0_support=scenario != "ordinary")
    preparation = {"model_path": str(tmp_path), "source_stamp": [], "metadata": {}, "request": {}}
    primary = {"stage": "quantize", "message": "original failure"}
    ckpt = Checkpoint(
        tmp_path,
        {
            "stage": "failed",
            "last_execution_failure": primary,
            "mix_precision_search": {
                "preparation": preparation,
                "export": {"file2file": False},
                "result": {"best_config": static},
                "candidate_queue": [{"config": static, "search_metrics": {"gsm8k": 0.8}}],
            },
        },
    )
    if scenario in {"already_failed", "bindings_changed"}:
        binding = {"model_path": str(tmp_path), "source_stamp": [], "recipe": static}
        ckpt.record_phase_event(
            "export",
            "failed",
            binding=binding,
            export_route={"file2file": False},
            reason="previous standard failure",
        )
    if scenario == "bindings_changed":
        ckpt.state["day0"] = {"bindings": {"runtime": "repaired-environment"}}
    monkeypatch.setattr(
        "quark.experimental.torch.mix_precision.checkpoint_metadata.CheckpointMetadata.from_dict", lambda _: object()
    )
    monkeypatch.setattr(
        ExportPlan,
        "independent",
        lambda source, config, **kwargs: ExportPlan(
            source, [], object(), fallback, {"file2file": True}, "temporary_start"
        ),
    )
    calls = []

    class Quantizer:
        def __init__(self, config):
            self.config = config

        def export_config(self, recipe, path, *, file2file_quantization, export_route):
            self.export_file2file = export_route["file2file"]
            self.export_reason = export_route.get("reason")
            calls.append((recipe, self.export_file2file))
            Path(path).mkdir(parents=True, exist_ok=True)
            (Path(path) / "incomplete").touch()
            if not self.export_file2file and scenario != "bindings_changed":
                raise error_type("standard save failed")
            if scenario == "fallback_failed":
                raise ValueError("file2file mapping unavailable")
            write_valid_quant_checkpoint(Path(path))

    monkeypatch.setattr(
        search,
        "_mix_precision_api",
        lambda: SimpleNamespace(MixPrecisionConfig=lambda **kwargs: kwargs, MixPrecisionQuantizer=Quantizer),
    )
    if scenario in {"ordinary", "storage_failure", "fallback_failed"}:
        with pytest.raises(ValueError if scenario == "fallback_failed" else error_type):
            search.export_temporary_start(spec, ckpt)
        assert not ckpt.state.get("quantization_artifacts")
        if scenario == "storage_failure":
            with pytest.raises(OSError):
                search.export_temporary_start(spec, ckpt)
        if scenario == "fallback_failed":
            with pytest.raises(StageError, match="file2file mapping unavailable"):
                search.export_temporary_start(spec, ckpt)
    else:
        path = search.export_temporary_start(spec, ckpt)
        artifact = ckpt.state["quantization_artifacts"][0]
        assert Path(path).is_dir() and artifact["validation"]["status"] == "success"
        changed = scenario == "bindings_changed"
        assert artifact["role"] == ("artifact_only" if changed else "temporary_start")
        assert artifact["simulation_score"] == (0.8 if changed else None)
        assert artifact["recipe"] == (static if changed else fallback)
        assert artifact["export_route"]["file2file"] is (not changed)
        assert search.export_temporary_start(spec, ckpt) == path
    expected = [] if scenario == "already_failed" else [(static, False)]
    if scenario == "storage_failure":
        expected.append((static, False))
    if scenario not in {"ordinary", "storage_failure", "bindings_changed"}:
        expected.append((fallback, True))
    assert calls == expected
    if scenario == "new_failure":
        failure = ckpt.state["phase_timeline"][0]
        assert "AttributeError: standard save failed" in failure["diagnostic"]
        assert failure["export_route"]["file2file"] is False
    assert ckpt.state["last_execution_failure"] == primary and ckpt.state["stage"] == "failed"
    assert not ckpt.state.get("quant_ckpt_dir") and not list(tmp_path.rglob("*.staging"))


@pytest.mark.parametrize("backend", [None, "triton", "aiter", "aiter_mxfp4_bf16"])
def test_search_worker_isolates_inference_moe_environment(tmp_path, monkeypatch, backend):
    from quark.experimental.torch.quant_perf.quantize import isolated_search

    spec = _runtime_spec(
        tmp_path,
        search_moe_backend=backend,
        runtime=RuntimeContext(runtime_env={"VLLM_ROCM_USE_AITER_MOE": "1"}),
    )
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["retained_runtime_env"] = {"VLLM_ROCM_USE_AITER_MOE": "1"}
    ckpt.save()
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_FLYDSL_MOE", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE", "1")
    monkeypatch.setenv("AITER_FLYDSL_FORCE", "1")
    monkeypatch.setattr(isolated_search, "activate_runtime", lambda spec: None)

    def check_search(spec, checkpoint):
        assert _search_runtime_args(spec) == ([f"--moe-backend={backend}"] if backend else []) + [
            "--gpu-memory-utilization=0.75"
        ]
        assert isolated_search.os.environ["VLLM_ROCM_USE_AITER"] == "1"
        assert isolated_search.os.environ["VLLM_ROCM_USE_AITER_MOE"] == (
            "1" if backend and backend.startswith("aiter") else "0"
        )
        for key in ("VLLM_ROCM_USE_AITER_FLYDSL_MOE", "VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE", "AITER_FLYDSL_FORCE"):
            assert key not in isolated_search.os.environ
        return "/quant"

    monkeypatch.setattr(isolated_search, "run_module_search", check_search)
    assert isolated_search._worker_payload(tmp_path)["quant_ckpt_dir"] == "/quant"


@pytest.mark.parametrize(
    "args,options,expected",
    [
        ([], {}, "PreparedUniProcExecutor"),
        (["--tensor-parallel-size", "8"], {"tensor_parallel_size": 8}, "PreparedMultiprocExecutor"),
        (["--distributed-executor-backend=mp"], {"distributed_executor_backend": "mp"}, "PreparedMultiprocExecutor"),
        (["--distributed_executor_backend", "uni"], {"distributed_executor_backend": "uni"}, "PreparedUniProcExecutor"),
        (["--distributed-executor-backend", "ray"], {"distributed_executor_backend": "ray"}, None),
        (["--distributed-executor-backend=custom.Executor"], {"distributed_executor_backend": "custom.Executor"}, None),
        (["--pipeline-parallel-size", "2"], {"pipeline_parallel_size": 2}, None),
        (["--data_parallel_size=2"], {"data_parallel_size": 2}, None),
        (["--nnodes", "2"], {"nnodes": 2}, None),
        (["--data-parallel-backend", "ray"], {"data_parallel_backend": "ray"}, None),
    ],
)
def test_search_prepared_executor_preserves_backend_choice(args, options, expected, mock_vllm_parser):
    mock_vllm_parser((args, options))
    from quark.experimental.torch.quant_perf.quantize.search import search_prepared_executor

    backend = search_prepared_executor(args)
    assert (backend.rsplit(".", 1)[-1] if backend else None) == expected


def test_search_executor_uses_native_configuration(tmp_path, mock_vllm_parser):
    from quark.experimental.torch.quant_perf.quantize.search import search_prepared_executor

    config = tmp_path / "engine.yaml"
    config.write_text("pipeline_parallel_size: 2\n")
    mock_vllm_parser(
        (["--config", str(config)], {"pipeline_parallel_size": 2}),
        (["-pp", "two"], ValueError("invalid --pipeline-parallel-size")),
    )
    assert search_prepared_executor(["--config", str(config), "--moe-backend=triton"]) is None
    with pytest.raises(ValueError, match="pipeline-parallel-size"):
        search_prepared_executor(["-pp", "two"])


def test_search_prepared_executor_rejects_uni_with_tensor_parallelism(mock_vllm_parser):
    args = ["--tensor-parallel-size=2", "--distributed-executor-backend=uni"]
    mock_vllm_parser((args, {"tensor_parallel_size": 2, "distributed_executor_backend": "uni"}))
    with pytest.raises(ValueError, match="model parallel size"):
        search_prepared_executor(args)


@pytest.mark.parametrize("raw", ["abc", "90m", "0", "-5", "inf", "nan", "invalid-pp"])
def test_invalid_search_settings_are_structured(tmp_path, monkeypatch, raw, mock_vllm_parser):
    mock_vllm_parser((["-pp", "two"], ValueError("invalid --pipeline-parallel-size")))
    from quark.experimental.torch.quant_perf.landing.vllm_adapter import VllmBackend
    from quark.experimental.torch.quant_perf.quantize import isolated_search

    if raw != "invalid-pp":
        monkeypatch.setenv("QUARK_QUANT_PERF_PREPARATION_TIMEOUT_S", raw)
    spec = _runtime_spec(tmp_path, vllm_extra_args=["-pp", "two"] if raw == "invalid-pp" else [])
    ckpt = Checkpoint.fresh(spec)
    ckpt.save()
    with pytest.raises(StageError):
        VllmBackend().prepare(spec)
    with pytest.raises(StageError):
        isolated_search.run_isolated_module_search(spec, ckpt)


@pytest.mark.parametrize("payload", ["failed", "success", "invalid json"])
def test_search_preserves_preparation_worker_failure(tmp_path, monkeypatch, payload):
    from quark.experimental.torch.quant_perf.quantize import isolated_search

    spec = _runtime_spec(tmp_path)
    ckpt = Checkpoint.fresh(spec)
    ckpt.save()
    script = (
        "import json, os, sys, time; from pathlib import Path; "
        "Path(os.environ['QUARK_QUANT_PERF_PREPARATION_STATUS']).write_text(json.dumps("
        "dict(status='failed', completed_at=time.monotonic(), failure_kind='rpc_error', reason='OOM'))); "
        "Path(sys.argv[1]).write_text(sys.argv[2]); sys.exit(1)"
    )
    content = json.dumps(dict(status=payload, code="search_out_of_memory", diagnostic="worker traceback"))
    if payload == "invalid json":
        content = payload
    monkeypatch.setattr(
        isolated_search,
        "_worker_command",
        lambda spec, mode="search": [sys.executable, "-c", script, str(isolated_search.result_path(tmp_path)), content],
    )
    with pytest.raises(StageError) as error:
        isolated_search.run_isolated_module_search(spec, ckpt)
    assert error.value.code == ("search_out_of_memory" if payload == "failed" else "search_execution_failed")
    if payload == "failed":
        assert error.value.diagnostic == "worker traceback"


def test_maps_gpu_type_to_quark_hardware_name():
    assert _hardware_target("mi300x") == "mi300"
    assert _hardware_target("mi325x") == "mi325"
    assert _hardware_target("mi350x") == "mi355"
    assert _hardware_target("mi355x") == "mi355"


@pytest.mark.parametrize(
    "route,export_error",
    [
        (route, ValueError)
        for route in ["standard", "standard_fallback", "explicit", "packed_source", "memory", "resume"]
    ]
    + [("standard_fallback", AttributeError), ("standard_fallback", TypeError)],
)
def test_completed_search_skips_incompatible_recipes_for_required_export_route(
    tmp_path, monkeypatch, route, export_error
):
    from quark.experimental.torch.mix_precision import MixPrecisionQuantizer
    from quark.experimental.torch.mix_precision import quantizer as implementation
    from quark.experimental.torch.quant_perf.quantize import search

    monkeypatch.setattr(search, "_search_preparation_config", lambda spec, state: {})
    monkeypatch.setattr(search, "_search_context_args", lambda _spec, _config, args: args)

    candidate = {"self_attn_mode": "native", "routed_moe_mode": "mxfp4", "kv_cache_mode": "native"}
    static = {**candidate, "routed_moe_mode": "mxfp4_fp8"}
    candidates = [candidate] if route == "standard_fallback" else [static, candidate]
    calls = []
    if route == "memory":
        monkeypatch.setattr(implementation, "_file_to_file_memory_reason", lambda _: "estimated memory exceeds budget")
    if route == "packed_source":
        (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "fp8"}}))
        (tmp_path / "model.safetensors").touch()
        monkeypatch.setattr(implementation, "has_packed_mxfp4_source", lambda _: True)

    def export(self, model_path, config, destination):
        assert self.resolved_hf_trust_remote_code is False
        assert self.config.hf_trust_remote_code is True
        calls.append((config, self.export_file2file))
        if route == "standard_fallback" and not self.export_file2file:
            raise export_error("unsupported standard export")
        write_valid_quant_checkpoint(destination)

    monkeypatch.setattr(MixPrecisionQuantizer, "search", lambda *_args, **_kwargs: pytest.fail("Search must be reused"))
    monkeypatch.setattr(
        MixPrecisionQuantizer,
        "prepare_search",
        lambda self,
        model_path,
        runtime_args,
        *,
        prepared_search=None,
        require_match=False,
        allow_checkpoint_metadata=False: {
            "model_path": model_path,
            "input_runtime_args": runtime_args,
        },
    )
    monkeypatch.setattr(MixPrecisionQuantizer, "_export_best_standard", export)
    monkeypatch.setattr(MixPrecisionQuantizer, "_export_best_file_to_file", export)

    monkeypatch.setattr(search, "_empty_all_cuda_caches", lambda: None)
    spec = SimpleNamespace(
        base_model=str(tmp_path),
        session_dir=str(tmp_path),
        file2file_export=route == "explicit",
        day0_support=route == "standard_fallback",
        hf_trust_remote_code=True,
    )
    monkeypatch.setattr(search, "_search_runtime_args", lambda _spec: [])
    state = {
        "mix_precision_search": {
            "status": "completed",
            "config": {},
            "preparation": {"model_path": str(tmp_path), "input_runtime_args": []},
            "runtime_args": [],
            "vllm_args_version": search.VLLM_ARGS_VERSION,
            "result": {"total_configs_evaluated": 5, "resolved_hf_trust_remote_code": False},
            "candidate_queue": [
                {"config": config, "status": "pending", "search_metrics": {"gsm8k": 0.8}} for config in candidates
            ],
            "candidate_cursor": 0,
        }
    }
    if route == "resume":
        state["mix_precision_search"]["export"] = {"file2file": True, "reason": "standard export failed: ValueError"}
    ckpt = SimpleNamespace(state=state, save=lambda: None, record_phase_event=lambda *args, **kwargs: None)
    assert search.run_module_search(spec, ckpt) == str(tmp_path / "quant_ckpt")
    assert calls == (
        [(static, False)]
        if route == "standard"
        else [(candidate, False), (candidate, True)]
        if route == "standard_fallback"
        else [(candidate, True)]
    )
    assert state["mix_precision_search"]["export"]["file2file"] is (route != "standard")
    if route == "standard_fallback":
        assert state["mix_precision_search"]["export"]["reason"] == f"standard export failed: {export_error.__name__}"
    elif route != "standard":
        row = state["mix_precision_search"]["candidate_queue"][0]
        assert row["status"] == "skipped" and "real_gate" not in row
    if route in {"memory", "packed_source", "resume"}:
        assert "explicit" not in state["mix_precision_search"]["export"]["reason"]
    if route == "resume":
        assert state["mix_precision_search"]["export"]["reason"] == "standard export failed: ValueError"
    assert [row["config"] for row in state["mix_precision_search"]["candidate_queue"]] == candidates
    assert all(row["search_metrics"] == {"gsm8k": 0.8} for row in state["mix_precision_search"]["candidate_queue"])
    assert state["mix_precision_search"]["result"]["total_configs_evaluated"] == 5


def test_unknown_gpu_type_raises_value_error():
    with pytest.raises(ValueError, match="Unknown gpu_type"):
        _hardware_target("mi9000x")


def test_default_layer_precision_candidates_are_arch_aware_and_exclude_mxfp6():
    assert _resolve_layer_precision_candidates(None, "mi300") == [
        "native",
        "fp8",
        "ptpc_fp8",
    ]
    assert _resolve_layer_precision_candidates(None, "mi355") == [
        "native",
        "ptpc_fp8",
        "mxfp4",
    ]
    assert _resolve_layer_precision_candidates(None, "mi350x") == ["native", "ptpc_fp8", "mxfp4"]


def test_explicit_layer_precision_candidates_win_verbatim():
    assert _resolve_layer_precision_candidates(
        ["native", "mxfp6_e2m3"],
        "mi355",
    ) == ["native", "mxfp6_e2m3"]


def test_explicit_layer_precision_candidates_add_native_when_omitted():
    assert _resolve_layer_precision_candidates(
        ["mxfp4", "mxfp4_fp8", "fp8"],
        "mi355",
    ) == ["native", "mxfp4", "mxfp4_fp8", "fp8"]


def test_search_runtime_args_are_independent_of_accuracy_context(tmp_path, mock_vllm_parser):
    mock_vllm_parser((["--tensor-parallel-size", "4"], {"tensor_parallel_size": 4}))
    spec = SimpleNamespace(
        base_model=str(tmp_path),
        effective_search_moe_backend="triton",
        search_vllm_args=["--tensor-parallel-size", "4", "--moe-backend=triton"],
        eval_profile=SimpleNamespace(max_model_len=73728),
        vllm_engine_options={},
    )

    assert _search_runtime_args(spec) == [
        "--tensor-parallel-size",
        "4",
        "--moe-backend=triton",
        "--gpu-memory-utilization=0.75",
    ]


def test_search_runtime_args_preserve_explicit_max_model_len(mock_vllm_parser):
    mock_vllm_parser(
        (
            ["--tensor-parallel-size", "4", "--max-model-len=4096"],
            {"tensor_parallel_size": 4, "max_model_len": 4096},
        )
    )
    spec = SimpleNamespace(
        effective_search_moe_backend="triton",
        search_vllm_args=[
            "--tensor-parallel-size",
            "4",
            "--max-model-len=4096",
            "--moe-backend=triton",
        ],
        eval_profile=SimpleNamespace(max_model_len=4096),
        vllm_engine_options={"max_model_len": 4096},
    )

    assert _search_runtime_args(spec) == spec.search_vllm_args + ["--gpu-memory-utilization=0.75"]


@pytest.mark.parametrize("explicit", [None, 1024])
def test_search_preparation_context_covers_real_requests(tmp_path, monkeypatch, mock_vllm_parser, explicit):
    from quark.experimental.torch.mix_precision import eval as search_eval
    from quark.experimental.torch.quant_perf.quantize import search

    tokens = [] if explicit is None else [f"--max-model-len={explicit}"]
    mock_vllm_parser((tokens, {} if explicit is None else {"max_model_len": explicit}))
    spec = _runtime_spec(tmp_path, vllm_extra_args=tokens, calib_seqlen=2048)
    tokenizer = SimpleNamespace(encode=lambda prompt: list(range(len(prompt))))
    monkeypatch.setitem(sys.modules, "vllm.tokenizers", SimpleNamespace(get_tokenizer=lambda *a, **kw: tokenizer))
    monkeypatch.setattr(search_eval, "_build_gsm8k_prompts", lambda *_: (["x" * 3000], [], []))
    quantizer = SimpleNamespace(
        config=SimpleNamespace(eval_num_samples=200, eval_max_new_tokens=256, calib_seq_len=2048),
        structure_failure=None,
        prepare_search=lambda _model, args, **kw: {"runtime_args": args},
    )
    if explicit == 1024:
        with pytest.raises(ValueError, match="required context"):
            search.prepare_module_search(spec, Checkpoint.fresh(spec), quantizer=quantizer)
    else:
        prepared = search.prepare_module_search(spec, Checkpoint.fresh(spec), quantizer=quantizer)
        actual = prepared["runtime_args"]
        assert actual[-2:] == ["--max-model-len", "3256"]


def test_gemma4_search_keeps_multimodal_towers_and_connectors_native():
    spec = SimpleNamespace(model_arch="gemma4", exclude_layers=None)

    excludes = _effective_exclude_patterns(spec)

    assert excludes is not None
    assert "lm_head" in excludes
    for module_name in (
        "model.vision_tower.encoder.layers.0.mlp.down_proj.linear",
        "vision_tower.encoder.layers.0.self_attn.q_proj",
        "model.embed_vision.embedding_projection",
        "embed_vision.embedding_projection",
        "model.audio_tower.encoder.layers.0",
        "audio_tower.encoder.layers.0",
        "model.embed_audio.embedding_projection",
        "embed_audio.embedding_projection",
        "model.language_model.layers.0.router.proj",
    ):
        assert any(fnmatch.fnmatch(module_name, pattern) for pattern in excludes), module_name


def test_default_quark_excludes_are_not_overridden_without_additions():
    spec = SimpleNamespace(model_arch="qwen3", exclude_layers=None)

    assert _effective_exclude_patterns(spec) is None


def test_effective_excludes_preserve_user_patterns_without_duplicates():
    spec = SimpleNamespace(
        model_arch="gemma4",
        exclude_layers=["lm_head", "vision_tower"],
    )

    excludes = _effective_exclude_patterns(spec)

    assert excludes[:2] == ["lm_head", "vision_tower"]
    assert excludes.count("vision_tower") == 1
    assert any("vision_tower" in pattern for pattern in excludes)
    assert any("embed_vision" in pattern for pattern in excludes)


def test_latest_quark_public_api_is_the_only_required_search_surface(
    monkeypatch,
):
    from quark.experimental.torch.quant_perf.quantize import search

    public = ModuleType("quark.experimental.torch.mix_precision")
    public.MixPrecisionConfig = type("MixPrecisionConfig", (), {})
    public.MixPrecisionQuantizer = type("MixPrecisionQuantizer", (), {})
    monkeypatch.setitem(sys.modules, public.__name__, public)

    api = search._mix_precision_api()

    assert api.MixPrecisionConfig is public.MixPrecisionConfig
    assert api.MixPrecisionQuantizer is public.MixPrecisionQuantizer


@pytest.mark.parametrize("day0", [False, True])
def test_mix_precision_config_mapping_preserves_quant_perf_contract(day0):
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
    from quark.experimental.torch.quant_perf.quantize import search

    spec = SimpleNamespace(
        gpu_type="mi355x",
        roofline_method="op_roofline",
        tp=2,
        bench_concurrency=64,
        isl=8192,
        osl=1024,
        accuracy_gap=0.05,
        search_gsm8k_num_samples=64,
        gsm8k_num_samples=200,
        num_calib_data=512,
        calib_seqlen=512,
        layer_precision_candidates=["ptpc_fp8", "fp8", "mxfp4", "mxfp4_fp8"],
        kv_cache_precision_candidates=["native"],
        max_search_candidates=0,
        model_arch="gemma4",
        exclude_layers=["lm_head"],
        day0_support=day0,
    )

    config = search._build_mix_precision_config_kwargs(spec)
    assert not MixPrecisionConfig(**config).skip_baseline_eval
    del config["roofline_method"], config["roofline_scenario"]

    assert config == {
        "checkpoint_adapter_path": "",
        "granularity": "module",
        "hardware": "mi355",
        "eval_metrics": ["gsm8k"],
        "eval_threshold": 1.05,
        "eval_num_samples": 64,
        "eval_max_new_tokens": 256,
        "num_calib_samples": 512,
        "calib_seq_len": 512,
        "exclude_patterns": [
            "lm_head",
            "*vision_tower*",
            "*embed_vision*",
            "*audio_tower*",
            "*embed_audio*",
            "*router*",
        ],
        "max_configs": None,
        "early_stop": False,
        "search_modes": [
            "native",
            "ptpc_fp8",
            "fp8",
            "mxfp4",
            "mxfp4_fp8",
        ],
        "kv_cache_quant": False,
        "file2file_quantization": False,
        "hf_trust_remote_code": True,
        "use_model_weight_name_mapper": day0,
    }


@pytest.mark.parametrize("method", ["profile_roofline", "op_roofline"])
def test_both_roofline_methods_use_performance_workload(tmp_path, method, mock_vllm_parser):
    from quark.experimental.torch.quant_perf.quantize import search

    vllm_args = ["--tensor-parallel-size=2"]
    mock_vllm_parser((vllm_args, {"tensor_parallel_size": 2}))
    spec = _runtime_spec(tmp_path, roofline_method=method, bench_concurrency=32, vllm_extra_args=vllm_args)
    kwargs = search._build_mix_precision_config_kwargs(spec)

    assert kwargs["roofline_method"] == method
    assert kwargs["roofline_scenario"] == {
        "gpu_type": "mi355x",
        "num_gpus": 2,
        "batch_size": 32,
        "isl": 128,
        "osl": 128,
        "include_prefill": False,
        "kv_cache_dtype": "auto",
    }


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("resumed", [False, True])
def test_profile_kv_analysis_uses_active_repositories_after_recovery(tmp_path, explicit, resumed):
    from quark.experimental.torch.quant_perf.quantize import search

    (tmp_path / "config.json").write_text("{}")
    framework = str(tmp_path / "vllm")
    kernel = str(tmp_path / "aiter")
    spec = _runtime_spec(
        tmp_path,
        roofline_method="profile_roofline",
        kv_cache_precision_candidates=["native", "fp8"],
        framework_repo=framework if explicit else "",
        kernel_repo=kernel if explicit else "",
        runtime=RuntimeContext(
            resolved_framework_repo=framework if not explicit else "",
            resolved_kernel_repo=kernel if not explicit else "",
        ),
    )
    options = search._build_mix_precision_config_kwargs(spec)["roofline_kv_analysis_options"]
    assert options["framework_repo"] == framework
    assert options["kernel_repo"] == kernel
    spec.runtime.framework_worktree = framework + "-repaired"
    spec.runtime.kernel_worktree = kernel + "-repaired"
    if resumed:
        spec = Spec.from_dict(spec.to_dict(), runtime_context=spec.runtime.to_dict())
    options = search._build_mix_precision_config_kwargs(spec)["roofline_kv_analysis_options"]
    assert options["framework_repo"] == framework + "-repaired"
    assert options["kernel_repo"] == kernel + "-repaired"


def test_native_and_fp8_kv_cache_maps_to_public_boolean():
    from quark.experimental.torch.quant_perf.quantize import search

    spec = SimpleNamespace(
        gpu_type="mi355x",
        tp=1,
        bench_concurrency=64,
        isl=1024,
        osl=1024,
        accuracy_gap=0.03,
        gsm8k_num_samples=20,
        num_calib_data=8,
        calib_seqlen=128,
        layer_precision_candidates=["native", "fp8"],
        kv_cache_precision_candidates=["native", "fp8"],
        max_search_candidates=2,
        model_arch="qwen3",
        exclude_layers=None,
    )

    config = search._build_mix_precision_config_kwargs(spec)

    assert config["kv_cache_quant"] is True
    assert config["max_configs"] == 2
    assert config["early_stop"] is False


def test_fp8_only_kv_cache_search_fails_instead_of_widening_space():
    from quark.experimental.torch.quant_perf.quantize import search

    spec = SimpleNamespace(
        gpu_type="mi355x",
        accuracy_gap=0.03,
        gsm8k_num_samples=20,
        num_calib_data=8,
        calib_seqlen=128,
        layer_precision_candidates=["native", "fp8"],
        kv_cache_precision_candidates=["fp8"],
        max_search_candidates=2,
        model_arch="qwen3",
        exclude_layers=None,
    )

    with pytest.raises(ValueError, match="fp8-only KV-cache"):
        search._build_mix_precision_config_kwargs(spec)


def test_missing_requested_flydsl_dense_mxfp4_fails_before_search(
    monkeypatch,
):
    from quark.experimental.torch.quant_perf.quantize import search

    monkeypatch.setattr(
        search,
        "_flydsl_dense_mxfp4_available",
        lambda: False,
    )
    spec = SimpleNamespace(mxfp4_gemm_backend="flydsl")

    with pytest.raises(
        StageError,
        match="does not expose its required A4W4 entry points",
    ):
        search._validate_runtime_capabilities(
            spec,
            {"search_modes": ["native", "mxfp4"]},
        )


def test_export_cache_cleanup_visits_every_visible_cuda_device(
    monkeypatch,
):
    from quark.experimental.torch.quant_perf.quantize import search

    cleared = []
    active = [None]
    torch = ModuleType("torch")

    class DeviceContext:
        def __init__(self, index):
            self.index = index

        def __enter__(self):
            active[0] = self.index

        def __exit__(self, exc_type, exc, tb):
            active[0] = None

    class Cuda:
        @staticmethod
        def device_count():
            return 2

        @staticmethod
        def device(index):
            return DeviceContext(index)

        @staticmethod
        def empty_cache():
            cleared.append(active[0])

    torch.cuda = Cuda
    monkeypatch.setitem(sys.modules, "torch", torch)

    search._empty_all_cuda_caches()

    assert cleared == [0, 1]


def test_isolated_search_reloads_worker_checkpoint_state(
    monkeypatch,
    tmp_path,
):
    from quark.experimental.torch.quant_perf.quantize import isolated_search

    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    spec = Spec(
        model_dir="model",
        base_model="model",
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=128,
        osl=128,
        quant_strategy=None,
        search_timeout_s=123,
        gpu_id=3,
        inference_moe_backend="aiter",
        session_dir=str(tmp_path),
        runtime=RuntimeContext(runtime_python=sys.executable),
    )
    ckpt = Checkpoint.fresh(spec)
    ckpt.save()

    def fake_run(command, **kwargs):
        assert kwargs["timeout"] == 123
        assert kwargs["env"]["ROCR_VISIBLE_DEVICES"] == "3"
        assert kwargs["capture_output"] is False
        assert kwargs["timeout_includes_preparation"] is True
        assert kwargs["preparation_timeout"] > 0
        assert not kwargs["preparation_status_path"].exists()
        assert _search_runtime_args(spec) == ["--gpu-memory-utilization=0.75"]
        assert kwargs["env"]["VLLM_ROCM_USE_AITER"] == "1"
        assert kwargs["env"]["VLLM_ROCM_USE_AITER_MOE"] == "0"
        worker_ckpt = Checkpoint.load(tmp_path)
        assert worker_ckpt is not None
        worker_ckpt.state["best_candidate"] = {"mlp_mode": "mxfp4"}
        worker_ckpt.state["quant_ckpt_dir"] = "/quant"
        worker_ckpt.save()
        isolated_search.result_path(tmp_path).write_text(
            json.dumps(
                {
                    "status": "success",
                    "quant_ckpt_dir": "/quant",
                }
            )
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(
        isolated_search,
        "run_isolated_subprocess",
        fake_run,
        raising=False,
    )
    # Keep the legacy-call guard local; optional imports may run hardware probes.
    monkeypatch.setattr(isolated_search, "subprocess", SimpleNamespace(**vars(isolated_search.subprocess)))
    monkeypatch.setattr(
        isolated_search.subprocess,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("legacy subprocess.run used")),
    )

    result = isolated_search.run_isolated_module_search(spec, ckpt)

    assert result == "/quant"
    assert ckpt.state["best_candidate"] == {"mlp_mode": "mxfp4"}
    assert ckpt.state["quant_ckpt_dir"] == "/quant"
    assert isolated_search.os.environ["VLLM_ROCM_USE_AITER_MOE"] == "1"


@pytest.mark.parametrize("preparation_failure", [False, True])
def test_isolated_search_propagates_worker_stage_error(
    monkeypatch,
    tmp_path,
    preparation_failure,
):
    from quark.experimental.torch.quant_perf.quantize import isolated_search

    spec = Spec(
        model_dir="model",
        base_model="model",
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=128,
        osl=128,
        quant_strategy=None,
        session_dir=str(tmp_path),
        runtime=RuntimeContext(runtime_python=sys.executable),
    )
    ckpt = Checkpoint.fresh(spec)
    ckpt.save()

    def fake_run(command, **kwargs):
        if preparation_failure:
            raise isolated_search.PreparationFailure("worker failed")
        isolated_search.result_path(tmp_path).write_text(
            json.dumps(
                {
                    "status": "failed",
                    "stage": "quantize",
                    "message": "worker failed",
                    "code": "worker_error",
                    "diagnostic": "trace",
                }
            )
        )
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(
        isolated_search,
        "run_isolated_subprocess",
        fake_run,
        raising=False,
    )

    with pytest.raises(StageError, match="worker failed") as captured:
        isolated_search.run_isolated_module_search(spec, ckpt)

    assert captured.value.code == ("search_execution_failed" if preparation_failure else "worker_error")
    if not preparation_failure:
        assert captured.value.diagnostic == "trace"


@pytest.mark.parametrize("preparation_timeout", [False, True])
@pytest.mark.parametrize("preparation_budget", [60, 123, 200])
def test_isolated_search_timeout_is_reported_as_stage_error(
    monkeypatch,
    tmp_path,
    preparation_timeout,
    preparation_budget,
):
    from quark.experimental.torch.quant_perf.quantize import isolated_search

    monkeypatch.setenv("QUARK_QUANT_PERF_PREPARATION_TIMEOUT_S", str(preparation_budget))

    spec = Spec(
        model_dir="model",
        base_model="model",
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=128,
        osl=128,
        quant_strategy=None,
        search_timeout_s=123,
        session_dir=str(tmp_path),
        runtime=RuntimeContext(runtime_python=sys.executable),
    )
    ckpt = Checkpoint.fresh(spec)
    ckpt.save()

    def timeout(*_args, **_kwargs):
        if preparation_timeout:
            raise isolated_search.EvaluationTimeout(["python"], min(123, preparation_budget), "preparation", 17)
        raise isolated_search.subprocess.TimeoutExpired(["python"], 123)

    monkeypatch.setattr(
        isolated_search,
        "run_isolated_subprocess",
        timeout,
        raising=False,
    )

    message = "preparation timed out" if preparation_timeout else "timed out after 123"
    with pytest.raises(StageError, match=message) as captured:
        isolated_search.run_isolated_module_search(spec, ckpt)

    assert captured.value.code == "search_worker_timeout"
    if preparation_timeout:
        settings = ["QUARK_QUANT_PERF_PREPARATION_TIMEOUT_S"] if preparation_budget <= 123 else []
        if preparation_budget >= 123:
            settings.append("--search-timeout")
        assert "increase " + " and ".join(settings) in captured.value.message


@pytest.mark.parametrize(
    ("initial_status", "expected_status", "expected_reason"),
    [
        ("running", "partial_timeout", "search_timeout"),
        ("completed", "completed", None),
    ],
)
def test_isolated_search_timeout_retries_export_from_persisted_candidate(
    monkeypatch,
    tmp_path,
    initial_status,
    expected_status,
    expected_reason,
):
    from quark.experimental.torch.quant_perf.quantize import isolated_search

    spec = Spec(
        model_dir="model",
        base_model="model",
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=128,
        osl=128,
        quant_strategy=None,
        search_timeout_s=123,
        session_dir=str(tmp_path),
        runtime=RuntimeContext(runtime_python=sys.executable),
    )
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["mix_precision_search"] = {
        "schema_version": 2,
        "status": initial_status,
        "config": {},
        "result": {
            "best_config": {"mlp_mode": "mxfp4"},
            "all_results": [
                {
                    "config": {"mlp_mode": "mxfp4"},
                    "metrics": {"gsm8k": 0.8},
                    "relative_change": {"gsm8k": -0.01},
                    "is_valid": True,
                    "rank": 2,
                }
            ],
            "baseline_metrics": {"gsm8k": 0.81},
            "total_configs_evaluated": 1,
            "total_configs_available": 4,
            "search_time_seconds": 30.0,
            "granularity": "module",
            "hardware": "mi355",
        },
        "candidate_queue": [
            {
                "config": {"mlp_mode": "mxfp4"},
                "search_metrics": {"gsm8k": 0.8},
                "relative_change": {"gsm8k": -0.01},
                "quark_rank": 2,
                "status": "pending",
            }
        ],
        "candidate_cursor": 0,
        "candidate_order_source": "quark_reverse_evaluation_order",
    }
    ckpt.state.setdefault("day0", {})["bindings"] = {"search": "runtime-v1"}
    ckpt.save()
    calls = 0
    worker_progress = dict(ckpt.state["mix_precision_search"])

    def fake_run(command, **kwargs):
        nonlocal calls
        calls += 1
        preparation_timeout = kwargs.get("preparation_timeout")
        assert (preparation_timeout is not None) == (calls == 1 and initial_status == "running")
        if calls == 1:
            if initial_status == "running":
                worker_ckpt = Checkpoint.load(tmp_path)
                assert worker_ckpt.state["day0"]["history"][-1]["search_binding"] == "runtime-v1"
                worker_ckpt.state["mix_precision_search"].update(worker_progress)
                worker_ckpt.save()
            raise isolated_search.subprocess.TimeoutExpired(command, 123)
        worker_ckpt = Checkpoint.load(tmp_path)
        assert worker_ckpt is not None
        assert worker_ckpt.state["mix_precision_search"]["status"] == expected_status
        isolated_search.result_path(tmp_path).write_text(
            json.dumps(
                {
                    "status": "success",
                    "quant_ckpt_dir": str(tmp_path / "quant_ckpt"),
                }
            )
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(isolated_search, "run_isolated_subprocess", fake_run)

    assert isolated_search.run_isolated_module_search(spec, ckpt) == str(tmp_path / "quant_ckpt")
    assert calls == 2
    assert ckpt.state["mix_precision_search"]["status"] == expected_status
    if expected_reason is None:
        assert "termination_reason" not in ckpt.state["mix_precision_search"]
    else:
        assert ckpt.state["mix_precision_search"]["termination_reason"] == expected_reason


def test_isolated_search_reloads_checkpoint_when_worker_returns_no_result(
    monkeypatch,
    tmp_path,
):
    from quark.experimental.torch.quant_perf.quantize import isolated_search

    spec = Spec(
        model_dir="model",
        base_model="model",
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=128,
        osl=128,
        quant_strategy=None,
        session_dir=str(tmp_path),
        runtime=RuntimeContext(runtime_python=sys.executable),
    )
    ckpt = Checkpoint.fresh(spec)
    ckpt.save()

    def fake_run(command, **kwargs):
        worker_ckpt = Checkpoint.load(tmp_path)
        assert worker_ckpt is not None
        worker_ckpt.state["best_candidate"] = {"mlp_mode": "mxfp4"}
        worker_ckpt.save()
        return SimpleNamespace(returncode=-9)

    monkeypatch.setattr(
        isolated_search,
        "run_isolated_subprocess",
        fake_run,
    )

    with pytest.raises(StageError, match="without a result"):
        isolated_search.run_isolated_module_search(spec, ckpt)

    assert ckpt.state["best_candidate"] == {"mlp_mode": "mxfp4"}


def test_candidate_queue_uses_best_then_reverse_quark_evaluation_order():
    conservative = {"mlp_mode": "ptpc_fp8"}
    invalid = {"mlp_mode": "mxfp4"}
    winner = {"mlp_mode": "mxfp4_fp8"}
    late_valid = {"mlp_mode": "fp8"}
    result = SimpleNamespace(
        best_config=winner,
        all_results=[
            SimpleNamespace(
                config=conservative,
                metrics={"gsm8k": 0.80},
                relative_change={"gsm8k": -0.01},
                is_valid=True,
                rank=1,
            ),
            SimpleNamespace(
                config=invalid,
                metrics={"gsm8k": 0.50},
                relative_change={"gsm8k": -0.30},
                is_valid=False,
                rank=4,
            ),
            SimpleNamespace(
                config=winner,
                metrics={"gsm8k": 0.79},
                relative_change={"gsm8k": -0.02},
                is_valid=True,
                rank=3,
            ),
            SimpleNamespace(
                config=late_valid,
                metrics={"gsm8k": 0.795},
                relative_change={"gsm8k": -0.015},
                is_valid=True,
                rank=2,
            ),
        ],
    )

    queue = _candidate_queue_from_result(result)

    assert [entry["config"] for entry in queue] == [
        winner,
        late_valid,
        conservative,
    ]
    assert all(entry["status"] == "pending" for entry in queue)


def test_advancing_search_candidate_persists_real_gate_rejection():
    from quark.experimental.torch.quant_perf.quantize import search

    state = {
        "mix_precision_search": {
            "status": "completed",
            "candidate_cursor": 0,
            "candidate_queue": [
                {"config": {"mlp_mode": "mxfp4"}, "status": "exported"},
                {"config": {"mlp_mode": "fp8"}, "status": "pending"},
            ],
        },
        "best_candidate": {"mlp_mode": "mxfp4"},
    }
    attempt = {
        "baseline": 0.8,
        "quantized": 0.6,
        "gap": 0.25,
        "passed": False,
    }

    assert search.advance_search_candidate(state, attempt=attempt)
    search_state = state["mix_precision_search"]
    assert search_state["candidate_cursor"] == 1
    assert search_state["candidate_queue"][0]["status"] == "rejected"
    assert search_state["candidate_queue"][0]["real_gate"] == attempt
    assert search_state["candidate_queue"][1]["status"] == "pending"
    assert state["best_candidate"] == {"mlp_mode": "mxfp4"}


def test_accepting_repaired_search_candidate_updates_its_exact_queue_entry():
    candidate = {"routed_moe_mode": "mxfp4"}
    rejected_gate = {"passed": False, "candidate": candidate}
    queue = [{"config": candidate, "status": "rejected", "real_gate": rejected_gate}]
    queue.append({"config": {"routed_moe_mode": "ptpc_fp8"}, "status": "pending"})
    state = {
        "best_candidate": candidate,
        "mix_precision_search": {"candidate_queue": queue, "candidate_cursor": 1},
        "accuracy_attempts": [rejected_gate],
    }
    verified_gate = {"passed": True, "candidate": candidate}

    accept_current_search_candidate(state, attempt=verified_gate)

    assert state["mix_precision_search"]["candidate_cursor"] == 0
    assert queue[0]["status"] == "accepted"
    assert queue[0]["real_gate"] == verified_gate
    assert state["accuracy_attempts"] == [rejected_gate]
    assert queue[1]["status"] == "pending"


def test_advancing_load_failure_prefers_minimal_config_change():
    from quark.experimental.torch.quant_perf.quantize import search

    winner = {
        "self_attn_mode": "fp8",
        "mlp_mode": "mxfp4",
        "shared_expert_mode": "mxfp4",
    }
    nearest = {
        "self_attn_mode": "native",
        "mlp_mode": "mxfp4",
        "shared_expert_mode": "mxfp4",
    }
    state = {
        "mix_precision_search": {
            "status": "completed",
            "candidate_cursor": 0,
            "candidate_queue": [
                {"config": winner, "status": "exported"},
                {
                    "config": {
                        "self_attn_mode": "fp8",
                        "mlp_mode": "fp8",
                        "shared_expert_mode": "fp8",
                    },
                    "status": "pending",
                },
                {"config": nearest, "status": "pending"},
            ],
        },
        "best_candidate": winner,
    }

    assert search.advance_search_candidate(
        state,
        attempt={"passed": False},
        prefer_minimal_change=True,
    )

    search_state = state["mix_precision_search"]
    assert search_state["candidate_cursor"] == 1
    assert search_state["candidate_queue"][1]["config"] == nearest
    assert state["best_candidate"] == winner


@pytest.mark.parametrize(
    "persisted_status",
    [
        "completed",
        "partial_timeout",
        "post_search_failure",
        "isolated_post_search_failure",
        "changed_request_post_search_failure",
        "changed_runtime_post_search_failure",
        "archived_post_search_failure",
        "runtime_changed_archived_post_search_failure",
        "changed_request_archived_post_search_failure",
        "changed_source_archived_post_search_failure",
        "no_candidate",
        "HIP out of memory",
        "No available memory for the cache blocks",
        "RPC timed out",
    ],
)
def test_persisted_search_reexports_preprocessed_model_without_repeating_search(
    monkeypatch,
    tmp_path,
    persisted_status,
    mock_vllm_parser,
):
    mock_vllm_parser(
        (["--tensor-parallel-size", "1"], {"tensor_parallel_size": 1}),
        (
            ["--tensor-parallel-size", "1", "--max-model-len=4096"],
            {"tensor_parallel_size": 1, "max_model_len": 4096},
        ),
        (
            ["--tensor-parallel-size", "1", "--gpu-memory-utilization=0.75"],
            {"tensor_parallel_size": 1, "gpu_memory_utilization": 0.75},
        ),
        (
            ["--tensor-parallel-size", "1", "--max-model-len=4096", "--gpu-memory-utilization=0.75"],
            {"tensor_parallel_size": 1, "max_model_len": 4096, "gpu_memory_utilization": 0.75},
        ),
        (
            ["--tensor-parallel-size", "1", "--max-num-seqs=128"],
            {"tensor_parallel_size": 1, "max_num_seqs": 128},
        ),
        (
            ["--tensor-parallel-size", "1", "--max-num-seqs=128", "--gpu-memory-utilization=0.75"],
            {"tensor_parallel_size": 1, "max_num_seqs": 128, "gpu_memory_utilization": 0.75},
        ),
        (
            [
                "--tensor-parallel-size",
                "1",
                "--max-num-seqs=128",
                "--max-model-len=4096",
                "--gpu-memory-utilization=0.75",
            ],
            {"tensor_parallel_size": 1, "max_num_seqs": 128, "max_model_len": 4096, "gpu_memory_utilization": 0.75},
        ),
    )
    from quark.experimental.torch.quant_perf.quantize import search

    monkeypatch.setattr(
        search, "_search_context_args", lambda _spec, _config, args: [*args[:-1], "--max-model-len=4096", args[-1]]
    )

    result = SimpleNamespace(
        best_config={"mlp_mode": "mxfp4_fp8", "kv_cache_mode": "native"},
        all_results=[
            SimpleNamespace(
                config={"mlp_mode": "fp8", "kv_cache_mode": "native"},
                metrics={"gsm8k": 0.81},
                relative_change={"gsm8k": -0.01},
                is_valid=True,
                rank=1,
            ),
            SimpleNamespace(
                config={
                    "mlp_mode": "mxfp4_fp8",
                    "kv_cache_mode": "native",
                },
                metrics={"gsm8k": 0.80},
                relative_change={"gsm8k": -0.02},
                is_valid=True,
                rank=2,
            ),
        ],
        baseline_metrics={"gsm8k": 0.82},
        total_configs_evaluated=2,
        total_configs_available=2,
        search_time_seconds=12.5,
        granularity=SimpleNamespace(value="module"),
        hardware=SimpleNamespace(value="mi355"),
        resolved_hf_trust_remote_code=False,
    )
    calls = {"search": 0, "exports": []}
    persisted_during_search = []

    class MixPrecisionConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.file2file_quantization = kwargs.get("file2file_quantization", False)

    class MixPrecisionQuantizer:
        def __init__(self, config):
            self.config = config
            self.export_file2file = bool(getattr(config, "file2file_quantization", False))
            self.result = None

        export_reason = None

        def prepare_export(self, *_args, **kwargs):
            if self.result is not None:
                assert kwargs.get("best_config") == self.result.best_config
            return False

        def prepare_search(
            self,
            model_path,
            runtime_args,
            *,
            prepared_search=None,
            require_match=False,
            allow_checkpoint_metadata=False,
        ):
            return {"model_path": model_path, "input_runtime_args": runtime_args}

        def search(self, model_path, runtime_args, *, progress_callback, prepared_search):
            assert prepared_search["model_path"] == model_path
            calls["search"] += 1
            assert runtime_args[:-2] == prepared_search["input_runtime_args"]
            assert runtime_args[-1].endswith("PreparedUniProcExecutor")
            self.search_moe_backend_resolution = {"requested": "auto", "selected": "triton"}
            self.search_runtime_args = ["--moe-backend=triton"]
            progress_callback(
                SimpleNamespace(
                    best_config=result.all_results[0].config,
                    all_results=result.all_results[:1],
                    baseline_metrics=result.baseline_metrics,
                    total_configs_evaluated=1,
                    total_configs_available=result.total_configs_available,
                    search_time_seconds=6.0,
                    granularity=result.granularity,
                    hardware=result.hardware,
                    resolved_hf_trust_remote_code=result.resolved_hf_trust_remote_code,
                )
            )
            persisted_during_search.append(dict(ckpt.state["mix_precision_search"]))
            if persisted_status == "no_candidate":
                result.best_config = None
                for row in result.all_results:
                    row.is_valid = False
            elif persisted_status.endswith("post_search_failure"):
                if calls["search"] == 1:
                    progress_callback(result)
                    raise RuntimeError("result display failed")
            elif persisted_status not in {"completed", "partial_timeout"}:
                raise RuntimeError(persisted_status)
            self.result = result
            return result

        def export_config(self, candidate, output_dir, *, file2file_quantization=False, export_route=None):
            assert self.resolved_hf_trust_remote_code is False
            assert self.config.kwargs["hf_trust_remote_code"] is True
            destination = Path(output_dir)
            write_valid_quant_checkpoint(destination)
            candidate = dict(candidate)
            (destination / "candidate.json").write_text(json.dumps(candidate, sort_keys=True))
            calls["exports"].append(candidate)
            return destination

    public = ModuleType("quark.experimental.torch.mix_precision")
    public.MixPrecisionConfig = MixPrecisionConfig
    public.MixPrecisionQuantizer = MixPrecisionQuantizer
    monkeypatch.setattr(search, "_mix_precision_api", lambda: public)

    spec = SimpleNamespace(
        gpu_type="mi355x",
        tp=1,
        bench_concurrency=64,
        isl=1024,
        osl=1024,
        accuracy_gap=0.05,
        gsm8k_num_samples=20,
        num_calib_data=8,
        calib_seqlen=128,
        layer_precision_candidates=["native", "fp8", "mxfp4_fp8"],
        kv_cache_precision_candidates=["native"],
        max_search_candidates=0,
        model_arch="qwen3",
        exclude_layers=None,
        base_model="/models/qwen3-8b",
        hf_trust_remote_code=True,
        effective_search_moe_backend="triton",
        search_vllm_args=["--tensor-parallel-size", "1", "--moe-backend=triton"],
        session_dir=str(tmp_path),
        mxfp4_gemm_backend="triton",
        w4a8_gemm_backend="triton",
        mxfp4_moe_backend="aiter",
    )

    class Checkpoint:
        def __init__(self):
            self.state = {
                "mix_precision_search": {
                    "schema_version": 1,
                    "status": "pending",
                    "candidate_queue": [],
                    "candidate_cursor": 0,
                }
            }

        def save(self):
            pass

        def record_phase_event(self, *args, **kwargs):
            pass

    ckpt = Checkpoint()
    if persisted_status.endswith("post_search_failure"):
        spec.max_search_candidates = 2
        result.total_configs_available = 12
    monkeypatch.setenv("QUARK_QUANT_PERF_PREPARATION_DEADLINE", "1000")

    if persisted_status == "no_candidate":
        with pytest.raises(StageError) as caught:
            search.run_module_search(spec, ckpt)
        state = ckpt.state["mix_precision_search"]
        assert state["status"] == "failed"
        assert state["termination_reason"] == caught.value.code == "mix_precision_search_no_candidate"
        assert state["result"]["total_configs_evaluated"] == 2
        assert state["result"]["baseline_metrics"] == result.baseline_metrics
        assert calls["exports"] == []
        return
    if persisted_status.endswith("post_search_failure"):
        with pytest.raises(StageError, match="result display failed"):
            search.run_module_search(spec, ckpt)
        if "archived_post_search_failure" in persisted_status:
            spec.retry_accuracy_gate = True
            ckpt.state["day0"] = {
                "bindings": {"search": "runtime-v1"},
                "history": [
                    {
                        "mix_precision_search": deepcopy(ckpt.state.pop("mix_precision_search")),
                        "search_binding": "runtime-v1",
                    }
                ],
            }
            if persisted_status == "runtime_changed_archived_post_search_failure":
                ckpt.state["day0"]["bindings"]["search"] = "runtime-v2"
        if persisted_status.startswith("changed_"):
            if persisted_status.startswith("changed_request"):
                spec.accuracy_gap = 0.02
            elif persisted_status.startswith("changed_runtime"):
                # Change a runtime option independently of the prepared search context.
                spec.search_vllm_args.append("--max-num-seqs=128")
            else:
                spec.base_model += "-changed"
            assert Path(search.run_module_search(spec, ckpt), "candidate.json").exists()
            assert calls["search"] == 2
            return
        if persisted_status == "isolated_post_search_failure":
            from quark.experimental.torch.quant_perf.quantize import isolated_search

            def worker(_spec, output, *, prepare_search):
                assert not prepare_search
                checkpoint = search.run_module_search(_spec, ckpt)
                output.write_text(json.dumps({"status": "success", "quant_ckpt_dir": checkpoint}))
                return SimpleNamespace(returncode=0)

            monkeypatch.setattr(isolated_search, "_run_worker", worker)
            monkeypatch.setattr(isolated_search, "_reload_checkpoint", lambda _ckpt: None)
            first = isolated_search.run_isolated_module_search(spec, ckpt)
        else:
            first = search.run_module_search(spec, ckpt)
    elif persisted_status not in {"completed", "partial_timeout"}:
        with pytest.raises(StageError, match=persisted_status) as caught:
            search.run_module_search(spec, ckpt)
        assert ("--search-gpu-memory-utilization" in caught.value.message) == (persisted_status == "HIP out of memory")
        assert persisted_status in caught.value.diagnostic
        assert calls["exports"] == []
        assert ckpt.state["mix_precision_search"]["status"] == "failed"
        from quark.experimental.torch.quant_perf.quantize.isolated_search import _prepare_timeout_salvage

        assert not _prepare_timeout_salvage(ckpt)
        return

    else:
        first = search.run_module_search(spec, ckpt)

    assert calls["search"] == 1
    assert not any("Prepared" in arg for arg in ckpt.state["mix_precision_search"]["runtime_args"])
    assert Path(first, "candidate.json").exists()
    assert persisted_during_search[0]["status"] == "running"
    assert persisted_during_search[0]["result"]["total_configs_evaluated"] == 1
    assert persisted_during_search[0]["result"]["resolved_hf_trust_remote_code"] is False
    assert persisted_during_search[0]["candidate_queue"][0]["config"] == result.all_results[0].config
    assert ckpt.state["mix_precision_search"]["status"] == "completed"
    assert ckpt.state["mix_precision_search"]["moe_backend_resolution"]["selected"] == "triton"
    assert ckpt.state["mix_precision_search"]["resolved_runtime_args"] == ["--moe-backend=triton"]
    assert ckpt.state["best_candidate"] == result.best_config

    shutil.rmtree(first)
    persisted_status = "completed" if persisted_status.endswith("post_search_failure") else persisted_status
    ckpt.state["mix_precision_search"]["status"] = persisted_status
    second = search.run_module_search(spec, ckpt)

    assert calls["search"] == 1
    assert Path(second, "candidate.json").exists()
    assert calls["exports"] == [result.best_config, result.best_config]
    assert ckpt.state["mix_precision_search"]["status"] == persisted_status

    with monkeypatch.context() as failure:
        failure.setattr(search, "load_search_preparation", lambda state: None)
        with pytest.raises(StageError, match="preparation is missing"):
            search.prepare_module_search(spec, ckpt, quantizer=MixPrecisionQuantizer(None), require_match=True)
    saved = ckpt.state["mix_precision_search"]
    saved_version = saved.pop("vllm_args_version")
    for version in (None, saved_version + 1):
        if version is not None:
            saved["vllm_args_version"] = version
        with pytest.raises(StageError, match=f"version {version!r}.*version {saved_version}.*new session") as caught:
            search.run_module_search(spec, ckpt)
        assert caught.value.code == "search_state_version_mismatch"
    saved["vllm_args_version"] = saved_version
    saved_runtime_args = saved.pop("runtime_args")
    with pytest.raises(StageError, match="runtime arguments changed"):
        search.run_module_search(spec, ckpt)
    saved["runtime_args"] = saved_runtime_args
    spec.search_vllm_args.append("--max-model-len=4096")
    with pytest.raises(StageError, match="runtime arguments changed"):
        search.run_module_search(spec, ckpt)


def test_search_persists_resolved_backend_when_engine_fails(tmp_path, monkeypatch):
    from quark.experimental.torch.quant_perf.quantize import search

    monkeypatch.setattr(search, "_search_context_args", lambda _spec, _config, args: args)

    class FailingQuantizer:
        def __init__(self, config):
            self.config = config
            self.search_moe_backend_resolution = None

        def prepare_search(
            self,
            model_path,
            runtime_args,
            *,
            prepared_search=None,
            require_match=False,
            allow_checkpoint_metadata=False,
        ):
            return {"model_path": model_path, "input_runtime_args": runtime_args}

        def search(self, *args, **kwargs):
            self.search_moe_backend_resolution = {"requested": "auto", "selected": "triton_unfused"}
            self.search_runtime_args = ["--moe-backend=triton_unfused"]
            raise RuntimeError("engine startup failed")

    monkeypatch.setattr(
        search,
        "_mix_precision_api",
        lambda: SimpleNamespace(MixPrecisionConfig=lambda **kwargs: kwargs, MixPrecisionQuantizer=FailingQuantizer),
    )
    spec = _runtime_spec(tmp_path, search_gpu_memory_utilization=0.68)
    ckpt = Checkpoint.fresh(spec)
    with pytest.raises(StageError, match="engine startup failed") as failure:
        search.run_module_search(spec, ckpt)
    assert failure.value.code == "search_execution_failed"
    saved = Checkpoint.load(tmp_path).state["mix_precision_search"]
    assert saved["runtime_args"] == ["--gpu-memory-utilization=0.68"]
    assert saved["resolved_runtime_args"] == ["--moe-backend=triton_unfused"]
    assert saved["moe_backend_resolution"]["selected"] == "triton_unfused"


def test_fallback_export_preserves_rejected_checkpoint_when_space_is_insufficient(
    monkeypatch,
    tmp_path,
):
    from quark.experimental.torch.quant_perf.quantize import search

    monkeypatch.setattr(search, "_search_context_args", lambda _spec, _config, args: args)

    destination = tmp_path / "quant_ckpt"
    destination.mkdir()
    (destination / "rejected.bin").write_bytes(b"old")
    rejected = {
        "self_attn_mode": "fp8",
        "mlp_mode": "mxfp4",
        "shared_expert_mode": "mxfp4",
    }
    unrelated = {
        "self_attn_mode": "fp8",
        "mlp_mode": "fp8",
        "shared_expert_mode": "fp8",
    }
    fallback = {
        "self_attn_mode": "native",
        "mlp_mode": "mxfp4",
        "shared_expert_mode": "mxfp4",
    }

    class MixPrecisionConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.file2file_quantization = kwargs.get("file2file_quantization", False)

    class MixPrecisionQuantizer:
        def __init__(self, config):
            self.config = config

        export_reason = None

        def prepare_export(self, *_args, **_kwargs):
            return False

        def prepare_search(
            self,
            model_path,
            runtime_args,
            *,
            prepared_search=None,
            require_match=False,
            allow_checkpoint_metadata=False,
        ):
            return {"model_path": model_path, "input_runtime_args": runtime_args}

        def export_config(self, candidate, output_dir, *, file2file_quantization, export_route):
            raise AssertionError("export must not start without enough free space")

    monkeypatch.setattr(
        search,
        "_mix_precision_api",
        lambda: SimpleNamespace(
            MixPrecisionConfig=MixPrecisionConfig,
            MixPrecisionQuantizer=MixPrecisionQuantizer,
        ),
    )
    monkeypatch.setattr(search, "_search_preparation_config", lambda spec, state: {})
    monkeypatch.setattr(search, "_empty_all_cuda_caches", lambda: None)
    monkeypatch.setattr(
        search.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=0),
    )
    spec = SimpleNamespace(
        base_model="/models/glm",
        hf_trust_remote_code=True,
        session_dir=str(tmp_path),
        effective_search_moe_backend="triton",
        search_vllm_args=["--moe-backend=triton"],
    )
    ckpt = SimpleNamespace(
        state={
            "best_candidate": rejected,
            "mix_precision_search": {
                "status": "completed",
                "config": {},
                "preparation": {
                    "model_path": spec.base_model,
                    "input_runtime_args": search._search_runtime_args(spec),
                },
                "runtime_args": search._search_runtime_args(spec),
                "vllm_args_version": search.VLLM_ARGS_VERSION,
                "candidate_cursor": 1,
                "candidate_queue": [
                    {
                        "config": rejected,
                        "status": "rejected",
                        "real_gate": {
                            "reason": "quantized_accuracy_load_failed",
                        },
                    },
                    {"config": unrelated, "status": "pending"},
                    {"config": fallback, "status": "pending"},
                ],
            },
        },
        save=lambda: None,
    )

    with pytest.raises(
        StageError,
        match="insufficient free space",
    ) as captured:
        search.run_module_search(spec, ckpt)

    assert captured.value.code == "insufficient_storage_for_candidate_fallback"
    assert destination.is_dir()
    assert (destination / "rejected.bin").read_bytes() == b"old"
    assert ckpt.state["best_candidate"] == rejected
