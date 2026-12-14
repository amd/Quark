# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Structural search loading must not require materialized checkpoint weights."""

import json
import logging
import os
import runpy
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch


def test_metadata_imports_do_not_initialize_transformers_or_aiter():
    script = """
import importlib.abc
import sys
class RejectModelImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        model_module = fullname.startswith('transformers.models.') and not fullname.startswith('transformers.models.auto.') and any(
            part.startswith('modeling_') for part in fullname.split('.')
        )
        if model_module:
            raise AssertionError('unexpected model/kernel import: ' + fullname)
sys.meta_path.insert(0, RejectModelImports())
original_import = importlib.import_module
def guarded_import(name, package=None):
    if name == 'aiter' or name.startswith('vllm'):
        raise AssertionError('unexpected framework/kernel import: ' + name)
    return original_import(name, package)
importlib.import_module = guarded_import
import quark.torch.quantization.api
from quark.experimental.torch.mix_precision.checkpoint_metadata import CheckpointMetadata
from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer
from quark.experimental.torch.mix_precision.run_helpers import load_transformers_model
from quark.experimental.torch.mix_precision.utils import create_qconfig_from_quant_config
from quark.experimental.torch.roofline import RooflineCalculator
import quark.torch as qt
import quark.torch.utils.llm as llm
from quark.torch.quantization.config.template import LLMTemplate
assert qt.LLMTemplate is LLMTemplate
assert set(qt.__all__).issubset(dir(qt))
assert set(llm.__all__).issubset(dir(llm))
assert not any(name == 'aiter' or name.startswith('vllm') for name in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "", "ROCR_VISIBLE_DEVICES": ""},
    )
    assert result.returncode == 0, result.stderr

    import quark.torch.utils.llm as llm

    assert set(llm.__all__).issubset(dir(llm))


@pytest.mark.parametrize(
    "distributions,expected",
    [
        ({"amd-aiter": "0.1.16.post2"}, "0.1.16.post2"),
        ({"aiter": "0.1.15"}, "0.1.15"),
        ({"amd-aiter": "0.1.16.post2", "aiter": "0.1.15"}, "0.1.16.post2"),
        ({}, "N/A"),
    ],
)
def test_aiter_metadata_uses_distribution_name_without_kernel_import(monkeypatch, distributions, expected):
    from quark.common.utils import import_utils

    monkeypatch.setattr(import_utils.importlib.util, "find_spec", lambda name: object())

    def distribution_version(name):
        if name not in distributions:
            raise import_utils.importlib.metadata.PackageNotFoundError(name)
        return distributions[name]

    version = MagicMock(side_effect=distribution_version)
    monkeypatch.setattr(import_utils.importlib.metadata, "version", version)
    monkeypatch.setattr(import_utils.importlib, "import_module", MagicMock(side_effect=AssertionError("kernel import")))
    assert import_utils._is_package_available("aiter") == (True, expected)
    assert [call.args[0] for call in version.call_args_list] == (
        ["amd-aiter"] if "amd-aiter" in distributions else ["amd-aiter", "aiter"]
    )


def _raw_decoder_checkpoint(tmp_path, *, fused_experts=False):
    from safetensors.torch import save_file

    config = dict(
        model_type="unregistered_decoder",
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        dtype="bfloat16",
        vocab_size=16,
    )
    tensors = {
        f"model.layers.0.self_attn.{name}.weight": torch.zeros(out, 8, dtype=torch.bfloat16)
        for name, out in (("q_proj", 8), ("k_proj", 4), ("v_proj", 4), ("o_proj", 8))
    }
    tensors.update(
        {
            f"model.layers.0.mlp.{name}.weight": torch.zeros(shape, dtype=torch.bfloat16)
            for name, shape in (("gate_proj", (16, 8)), ("up_proj", (16, 8)), ("down_proj", (8, 16)))
        }
    )
    tensors["model.embed_tokens.weight"] = torch.zeros(16, 8, dtype=torch.bfloat16)
    if not fused_experts:
        tensors["lm_head.weight"] = torch.zeros(16, 8, dtype=torch.bfloat16)
    else:
        config["tie_word_embeddings"] = True
    tensors["model.layers.0.linear_attn.conv1d.weight"] = torch.zeros(8, 1, 4, dtype=torch.bfloat16)
    if fused_experts:
        config.update(model_type="qwen3_5_moe", num_experts=2, num_experts_per_tok=1, moe_intermediate_size=16)
        tensors["model.layers.0.mlp.experts.gate_up_proj"] = torch.zeros(2, 32, 8, dtype=torch.bfloat16)
        tensors["model.layers.0.mlp.experts.down_proj"] = torch.zeros(2, 8, 16, dtype=torch.bfloat16)
        tensors["model.layers.0.mlp.experts.gate_up_proj_scale"] = torch.zeros(2, 32, 1)
        tensors["model.layers.0.mlp.experts.gate_up_proj_bias"] = torch.zeros(2, 32)
    (tmp_path / "config.json").write_text(json.dumps(config))
    save_file(tensors, tmp_path / "model.safetensors")
    return tensors


def test_declarative_adapter_binds_layout_without_changing_checkpoint(tmp_path):
    from quark.experimental.torch.mix_precision.checkpoint_metadata import CheckpointMetadata, checkpoint_source_stamp

    _raw_decoder_checkpoint(tmp_path, fused_experts=True)
    config_file = tmp_path / "config.json"
    config = json.loads(config_file.read_text())
    config["model_type"] = "new_decoder"
    config_file.write_text(json.dumps(config))
    original = config_file.read_bytes()
    adapter = tmp_path / "adapter.json"
    adapter.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_stamp": checkpoint_source_stamp(str(tmp_path)),
                "config": {},
                "converters": [
                    {
                        "source_patterns": ["gate_up_proj"],
                        "target_patterns": ["gate_proj.weight", "up_proj.weight"],
                        "operations": [{"type": "SplitFusedExperts", "split_axis": 0}],
                    },
                    {
                        "source_patterns": ["down_proj"],
                        "target_patterns": ["down_proj.weight"],
                        "operations": [{"type": "SplitFusedExperts", "split_axis": 0}],
                    },
                ],
            }
        )
    )
    metadata = CheckpointMetadata.from_checkpoint(str(tmp_path), adapter_path=str(adapter))
    assert "model.layers.0.mlp.experts.1.up_proj" in metadata.module_types
    assert config_file.read_bytes() == original
    adapter_data = json.loads(adapter.read_text())
    adapter_data["source_stamp"] = []
    adapter.write_text(json.dumps(adapter_data))
    with pytest.raises(ValueError, match="source changed"):
        CheckpointMetadata.from_checkpoint(str(tmp_path), adapter_path=str(adapter))


def test_file_export_does_not_require_full_attention_layer_count(tmp_path):
    from quark.experimental.torch.mix_precision.checkpoint_metadata import CheckpointMetadata

    _raw_decoder_checkpoint(tmp_path)
    config_file = tmp_path / "config.json"
    config = json.loads(config_file.read_text())
    config["num_hidden_layers"] = 120
    config_file.write_text(json.dumps(config))
    metadata = CheckpointMetadata.from_checkpoint(str(tmp_path))
    assert metadata.roofline_meta is None
    assert "geometry" in metadata.performance_unavailable_reason
    assert metadata.module_types["model.layers.0.mlp.up_proj"]


def test_managed_adapter_is_promoted_and_passed_to_workers(tmp_path, monkeypatch):
    from quark.experimental.torch.quant_perf.pipeline.model_support import ModelSupportStage
    from quark.experimental.torch.quant_perf.quantize.search import _build_mix_precision_config_kwargs
    from quark.experimental.torch.quant_perf.repair.service import RepairService
    from quark.experimental.torch.quant_perf.session.spec import Checkpoint, Spec
    from quark.experimental.torch.quant_perf.workspace.manager import RepoWorkspaceManager

    _raw_decoder_checkpoint(tmp_path)
    spec = Spec(
        str(tmp_path),
        str(tmp_path),
        "vllm",
        "mi350x",
        "MI350X",
        128,
        128,
        None,
        day0_support=True,
        fix_base_framework=True,
        session_dir=str(tmp_path / "run"),
    )
    ckpt = Checkpoint.fresh(spec)
    manager = RepoWorkspaceManager(
        session_dir=spec.session_dir, session_id="adapter-test", ckpt=ckpt, root_dir=tmp_path / "worktrees"
    )
    service = RepairService(workspace_manager=manager)

    def dispatch(request, candidate, role, **kwargs):
        path = Path(candidate) / "checkpoint_adapter.json"
        data = json.loads(path.read_text())
        data["evidence"] = ["checkpoint headers"]
        path.write_text(json.dumps(data))
        result = service._run_verification(candidate, request, timeout_s=10, diagnostic_dir=None)
        from quark.experimental.torch.quant_perf.workspace.git import commit_selected_changes

        if result.passed:
            assert commit_selected_changes(candidate, ["checkpoint_adapter.json"], "Validated checkpoint facts")
        return result.passed, result

    monkeypatch.setattr(service, "_dispatch", dispatch)
    assert ModelSupportStage(service).prepare_checkpoint_adapter(
        spec, ckpt, ValueError("mapping_unavailable: missing geometry")
    )
    restored = Spec.from_dict(ckpt.state["run_spec"], runtime_context=ckpt.state["runtime_context"])
    assert (
        _build_mix_precision_config_kwargs(restored)["checkpoint_adapter_path"] == spec.runtime.checkpoint_adapter_path
    )
    assert spec.runtime.checkpoint_adapter_hash


def test_quantization_facts_survive_unavailable_attention_geometry(tmp_path):
    from safetensors.torch import save_file

    from quark.experimental.torch.mix_precision.checkpoint_metadata import CheckpointMetadata
    from quark.experimental.torch.mix_precision.utils import create_qconfig_from_quant_config

    tensors = _raw_decoder_checkpoint(tmp_path)
    del tensors["model.layers.0.self_attn.k_proj.weight"]
    del tensors["model.layers.0.self_attn.v_proj.weight"]
    save_file(tensors, tmp_path / "model.safetensors")
    metadata = CheckpointMetadata.from_checkpoint(str(tmp_path))
    assert metadata.roofline_meta is None
    assert "K/V" in metadata.performance_unavailable_reason
    assert "model.layers.0.mlp.up_proj" in metadata.module_types
    recipe = {"self_attn_mode": "native", "dense_mlp_mode": "ptpc_fp8", "kv_cache_mode": "native"}
    assert create_qconfig_from_quant_config(metadata, recipe).layer_quant_config
    assert CheckpointMetadata.from_dict(metadata.to_dict()) == metadata


def test_export_plan_requires_no_inference_options(tmp_path):
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
    from quark.experimental.torch.mix_precision.export_plan import ExportPlan

    _raw_decoder_checkpoint(tmp_path)
    plan = ExportPlan.independent(str(tmp_path), MixPrecisionConfig(search_modes=["ptpc_fp8"], kv_cache_quant=False))
    assert plan.recipe["dense_mlp_mode"] == "ptpc_fp8"
    assert plan.role == "temporary_start"
    assert plan.source_stamp


@pytest.mark.parametrize(
    "hardware,fused_experts,modes,anchor,other_layer_mode,roofline_available",
    [
        ("mi355", True, ["mxfp4", "ptpc_fp8"], "mxfp4", "ptpc_fp8", True),
        ("mi300", True, ["ptpc_fp8"], "ptpc_fp8", "native", True),
        ("mi355", False, ["mxfp4", "ptpc_fp8"], "ptpc_fp8", "ptpc_fp8", True),
        ("mi355", True, ["ptpc_fp8"], "ptpc_fp8", "native", True),
        ("mi355", True, ["mxfp4", "ptpc_fp8"], "mxfp4", "ptpc_fp8", False),
        ("mi355", False, ["mxfp4", "ptpc_fp8"], "ptpc_fp8", "ptpc_fp8", False),
        ("mi355", True, ["ptpc_fp8"], "ptpc_fp8", "native", False),
    ],
)
def test_day0_export_preserves_prepared_start(
    tmp_path, monkeypatch, hardware, fused_experts, modes, anchor, other_layer_mode, roofline_available
):
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
    from quark.experimental.torch.mix_precision.export_plan import ExportPlan
    from quark.experimental.torch.mix_precision.moe_backend import SearchMoeBackendResolution
    from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer

    _raw_decoder_checkpoint(tmp_path, fused_experts=fused_experts)
    if not roofline_available:
        config_file = tmp_path / "config.json"
        checkpoint_config = json.loads(config_file.read_text())
        checkpoint_config["num_hidden_layers"] = 120
        config_file.write_text(json.dumps(checkpoint_config))
    config = MixPrecisionConfig(
        hardware=hardware, search_modes=["native", *modes], kv_cache_quant=False, use_model_weight_name_mapper=True
    )
    quantizer = MixPrecisionQuantizer(config)
    monkeypatch.setattr(quantizer, "_load_search_model", MagicMock(side_effect=ValueError("unsupported structure")))
    monkeypatch.setattr("quark.experimental.torch.mix_precision.quantizer.extract_tp_from_vllm_args", lambda _args: 1)
    monkeypatch.setattr(
        "quark.experimental.torch.mix_precision.quantizer.resolve_search_moe_backend",
        lambda *args, **kwargs: ([], SearchMoeBackendResolution("auto", "pending", "", "", None, False, ())),
    )
    preparation = quantizer.prepare_search(str(tmp_path), allow_checkpoint_metadata=True)
    assert (preparation["metadata"]["roofline_meta"] is not None) == roofline_available
    assert (preparation["scores"] is not None) == roofline_available
    start = preparation["configs"][preparation["temporary_start"]["index"]]
    partition = "routed_moe" if fused_experts else "dense_mlp"
    assert start == {
        "self_attn_mode": other_layer_mode,
        "dense_mlp_mode": other_layer_mode,
        "kv_cache_mode": "native",
        "attention_mode": "native",
        f"{partition}_mode": anchor,
    }
    standalone_start = ExportPlan.independent(str(tmp_path), config).recipe
    assert ExportPlan.independent(str(tmp_path), config, prepared_search=preparation).recipe == start
    assert standalone_start == start

    # An unusable initial recipe must fail rather than silently change precision.
    for changes in (
        {f"{partition}_mode": "fp8"},
        {"kv_cache_mode": "fp8"},
        {key: "native" for key in start if key.endswith("_mode")},
    ):
        preparation["configs"] = [{**start, **changes}, start]
        preparation["temporary_start"]["index"] = 0
        with pytest.raises(ValueError, match="initial recipe"):
            ExportPlan.independent(str(tmp_path), config, prepared_search=preparation)
    preparation["temporary_start"]["index"] = None
    with pytest.raises(ValueError, match="initial recipe"):
        ExportPlan.independent(str(tmp_path), config, prepared_search=preparation)
    preparation["request"] = {}
    with pytest.raises(ValueError, match="does not match"):
        ExportPlan.independent(str(tmp_path), config, prepared_search=preparation)


@pytest.mark.parametrize("validation_step", ["bind", "export"])
def test_export_plan_rejects_changed_adapter_content(tmp_path, validation_step):
    from quark.experimental.torch.mix_precision.checkpoint_metadata import checkpoint_source_stamp
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
    from quark.experimental.torch.mix_precision.export_plan import ExportPlan
    from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer

    _raw_decoder_checkpoint(tmp_path)
    adapter = tmp_path / "adapter.json"
    adapter.write_text(
        json.dumps({"schema_version": 1, "source_stamp": checkpoint_source_stamp(str(tmp_path)), "config": {}})
    )
    config = MixPrecisionConfig(search_modes=["ptpc_fp8"], kv_cache_quant=False, checkpoint_adapter_path=str(adapter))
    plan = ExportPlan.independent(str(tmp_path), config)
    quantizer = MixPrecisionQuantizer(config)
    if validation_step == "export":
        plan.bind(quantizer)
    adapter.write_text(adapter.read_text() + "\n")
    with pytest.raises(ValueError, match="adapter changed"):
        if validation_step == "bind":
            plan.bind(quantizer)
        else:
            quantizer._export_best_file_to_file(str(tmp_path), plan.recipe, tmp_path / "export")


@pytest.mark.parametrize("invalid_binding", [None, "source", "adapter"])
def test_day0_standard_failure_exports_real_file2file_checkpoint(tmp_path, monkeypatch, invalid_binding):
    from functools import partialmethod

    from safetensors.torch import load_file, save_file
    from transformers import LlamaForCausalLM

    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
    from quark.experimental.torch.mix_precision.moe_backend import SearchMoeBackendResolution
    from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer
    from quark.experimental.torch.quant_perf.quantize.search import (
        _build_mix_precision_config_kwargs,
        export_temporary_start,
    )
    from quark.experimental.torch.quant_perf.session.spec import Checkpoint, Spec
    from quark.torch.quantization.api import ModelQuantizer

    source = tmp_path / "source"
    model = LlamaForCausalLM(_small_llama_config()).to(torch.bfloat16)
    model.save_pretrained(source)
    tensors = {
        name: torch.linspace(-1, 1, value.numel()).reshape(value.shape).to(value.dtype)
        for name, value in model.state_dict().items()
    }
    save_file(tensors, source / "model.safetensors")
    original = {path.name: path.read_bytes() for path in source.iterdir()}
    spec = Spec(
        model_dir=str(source),
        base_model=str(source),
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=128,
        osl=128,
        quant_strategy=None,
        session_dir=str(tmp_path / "session"),
        roofline_method="op_roofline",
        day0_support=True,
        layer_precision_candidates=["fp8", "ptpc_fp8"],
        kv_cache_precision_candidates=["native"],
        gsm8k_num_samples=200,
        performance_mode="off",
    )
    # Exercise checkpoint export on CPU; backend negotiation is tested separately.
    monkeypatch.setattr(
        "quark.experimental.torch.mix_precision.quantizer.resolve_search_moe_backend",
        lambda *args, **kwargs: ([], SearchMoeBackendResolution("auto", "pending", "", "", None, False, ())),
    )
    monkeypatch.setattr(MixPrecisionQuantizer, "_estimate_export_memory", lambda *_args: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        ModelQuantizer,
        "direct_quantize_checkpoint",
        partialmethod(ModelQuantizer.direct_quantize_checkpoint, device="cpu"),
    )
    preparation = MixPrecisionQuantizer(MixPrecisionConfig(**_build_mix_precision_config_kwargs(spec))).prepare_search(
        str(source)
    )
    recipe = next(
        config
        for config in preparation["configs"]
        if config["self_attn_mode"] == "native" and config["dense_mlp_mode"] == "fp8"
    )
    initial_recipe = preparation["configs"][preparation["temporary_start"]["index"]]
    ckpt = Checkpoint(
        Path(spec.session_dir),
        {
            "mix_precision_search": {
                "preparation": preparation,
                "result": {"best_config": recipe},
                "candidate_queue": [{"config": recipe, "search_metrics": {"gsm8k": 0.8}}],
            }
        },
    )
    calls = []

    def fail_standard_export(self, model_path, config, destination):
        calls.append(config)
        raise AttributeError("'list' object has no attribute 'keys'")

    monkeypatch.setattr(MixPrecisionQuantizer, "_export_best_standard", fail_standard_export)
    if invalid_binding:
        if invalid_binding == "source":
            preparation["source_stamp"] = []
        else:
            adapter = tmp_path / "adapter.json"
            adapter.write_text("{}")
            spec.runtime.checkpoint_adapter_path = str(adapter)
            preparation["request"]["checkpoint_adapter_hash"] = "stale"
        with pytest.raises(ValueError, match=f"{invalid_binding} changed"):
            export_temporary_start(spec, ckpt)
        assert not calls and not ckpt.state.get("quantization_artifacts")
        return

    exported = load_file(str(Path(export_temporary_start(spec, ckpt)) / "model.safetensors"))
    artifact = ckpt.state["quantization_artifacts"][0]
    assert calls == [recipe]
    assert artifact["validation"]["status"] == "success" and artifact["export_route"]["file2file"] is True
    assert artifact["recipe"] == initial_recipe and artifact["simulation_score"] is None
    name = "model.layers.0.mlp.up_proj.weight"
    assert exported[name].dtype == torch.float8_e4m3fn
    restored = exported[name].float() * exported[name.removesuffix("weight") + "weight_scale"].unsqueeze(1)
    torch.testing.assert_close(restored, tensors[name].float(), rtol=0.04, atol=0.002)
    assert torch.equal(exported["lm_head.weight"], tensors["lm_head.weight"])
    assert {path.name: path.read_bytes() for path in source.iterdir()} == original
    assert not ckpt.state.get("quant_ckpt_dir")


@pytest.mark.parametrize(
    "converters", [[{}], [{"source_patterns": ["missing"], "target_patterns": ["up_proj.weight"], "operations": []}]]
)
def test_adapter_rejects_malformed_or_unused_conversion(tmp_path, converters):
    from quark.experimental.torch.mix_precision.checkpoint_metadata import CheckpointMetadata, checkpoint_source_stamp

    _raw_decoder_checkpoint(tmp_path)
    adapter = tmp_path / "adapter.json"
    adapter.write_text(
        json.dumps(
            {"schema_version": 1, "source_stamp": checkpoint_source_stamp(str(tmp_path)), "converters": converters}
        )
    )
    with pytest.raises(ValueError, match="conversion"):
        CheckpointMetadata.from_checkpoint(str(tmp_path), adapter_path=str(adapter))


@pytest.mark.parametrize("fused_experts,prefixed_head", [(False, False), (True, False), (False, True)])
def test_raw_metadata_keeps_nonprojections_and_binds_roofline(tmp_path, fused_experts, prefixed_head):
    from quark.experimental.torch.mix_precision.checkpoint_metadata import CheckpointMetadata
    from quark.experimental.torch.mix_precision.config import get_layer_config
    from quark.experimental.torch.mix_precision.utils import create_qconfig_from_quant_config

    tensors = _raw_decoder_checkpoint(tmp_path, fused_experts=fused_experts)
    if prefixed_head:
        from safetensors.torch import save_file

        tensors["language_model.lm_head.weight"] = tensors.pop("lm_head.weight")
        save_file(tensors, tmp_path / "model.safetensors")
        config = json.loads((tmp_path / "config.json").read_text())
        (tmp_path / "config.json").write_text(json.dumps({**config, "tie_word_embeddings": True}))
    metadata = CheckpointMetadata.from_checkpoint(str(tmp_path))
    assert set(metadata.partition_layers) == (
        {"self_attn", "dense_mlp", "routed_moe"} if fused_experts else {"self_attn", "dense_mlp"}
    )
    assert "model.layers.0.linear_attn.conv1d" in metadata.excluded_layers
    qconfig = create_qconfig_from_quant_config(
        metadata,
        {
            "self_attn_mode": "ptpc_fp8",
            "dense_mlp_mode": "ptpc_fp8",
            "routed_moe_mode": "mxfp4",
            "kv_cache_mode": "native",
        },
    )
    import fnmatch

    assert any(fnmatch.fnmatch("model.layers.0.linear_attn.conv1d", p) for p in qconfig.exclude)
    if fused_experts:
        assert qconfig.global_quant_config == get_layer_config("mxfp4")
    assert metadata.roofline_meta.full_attn_layers == 1
    assert len(metadata.roofline_meta.attention_ops) == 1
    assert metadata.roofline_meta.other_bytes_native >= tensors["model.embed_tokens.weight"].numel() * 2
    heads = [name for op in metadata.roofline_meta.linear_ops for name in op.module_names if name.endswith("lm_head")]
    assert heads == ["language_model.lm_head" if prefixed_head else "lm_head"]
    assert "lm_head" not in metadata.excluded_layers
    restored = CheckpointMetadata.from_dict(json.loads(json.dumps(metadata.to_dict())))
    assert restored == metadata


@pytest.mark.parametrize(
    "layer_types,checkpoint_layer",
    [
        (["full_attention", "full_attention"], 0),
        (["full_attention"], 1),
        (["sliding_attention", "full_attention"], 1),
    ],
    ids=["missing-layer", "out-of-range-layer", "hybrid"],
)
def test_raw_metadata_validates_attention_binding(tmp_path, layer_types, checkpoint_layer):
    from safetensors.torch import save_file

    from quark.experimental.torch.mix_precision.checkpoint_metadata import CheckpointMetadata

    tensors = _raw_decoder_checkpoint(tmp_path)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text())
    config.update(num_hidden_layers=len(layer_types), layer_types=layer_types)
    config_path.write_text(json.dumps(config))
    renamed = {name.replace(".layers.0.", f".layers.{checkpoint_layer}."): tensor for name, tensor in tensors.items()}
    if layer_types[0] == "sliding_attention":
        renamed.update({name: tensor.clone() for name, tensor in tensors.items()})
        save_file(renamed, tmp_path / "model.safetensors")
        metadata = CheckpointMetadata.from_checkpoint(str(tmp_path))
        assert [op.layer_index for op in metadata.roofline_meta.attention_ops] == [1]
        assert any(".layers.0." in name for name in metadata.partition_layers["self_attn"])
        return
    save_file(renamed, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="full-attention geometry"):
        CheckpointMetadata.from_checkpoint(str(tmp_path))


@pytest.mark.parametrize("initial_mode", ["fp8", "mxfp4"])
def test_requested_initial_config_precedes_calibration_free_hardware_start(tmp_path, monkeypatch, initial_mode):
    from transformers import LlamaForCausalLM

    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
    from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer

    config = _small_llama_config()
    config.save_pretrained(tmp_path)
    with torch.device("meta"):
        model = LlamaForCausalLM(config)
    recipe = {
        "self_attn_mode": initial_mode,
        "dense_mlp_mode": "mxfp4",
        "kv_cache_mode": "native",
        "attention_mode": "native",
    }
    quantizer = MixPrecisionQuantizer(
        MixPrecisionConfig(search_modes=["native", "fp8", "ptpc_fp8", "mxfp4"], initial_config=recipe, max_configs=8)
    )
    monkeypatch.setattr(quantizer, "_load_search_model", lambda _: model)
    monkeypatch.setattr(quantizer, "prepare_export", lambda *args, **kwargs: False)
    monkeypatch.setattr("quark.experimental.torch.mix_precision.quantizer.extract_tp_from_vllm_args", lambda _args: 1)
    preparation = quantizer.prepare_search(str(tmp_path))
    assert preparation["configs"][preparation["start_index"]] == recipe
    assert preparation["configs"].count(recipe) == 1
    assert preparation["request"]["initial_config"] == recipe
    changed = MixPrecisionQuantizer(MixPrecisionConfig(search_modes=["native", "fp8", "ptpc_fp8", "mxfp4"]))
    with pytest.raises(ValueError, match="Prepared search does not match"):
        changed.prepare_search(str(tmp_path), prepared_search=preparation, require_match=True)


@pytest.mark.parametrize("reason", ["unavailable_partition", "restricted_mode", "export_route"])
def test_initial_config_must_belong_to_compatible_search_space(tmp_path, reason):
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
    from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer

    _raw_decoder_checkpoint(tmp_path)
    recipe = {
        "self_attn_mode": "fp8" if reason == "export_route" else "mxfp4",
        "dense_mlp_mode": "mxfp4",
        "kv_cache_mode": "native",
        "attention_mode": "native",
    }
    if reason == "unavailable_partition":
        recipe["shared_expert_mode"] = "native"
    modes = ["native", "ptpc_fp8"] if reason == "restricted_mode" else ["native", "fp8", "ptpc_fp8", "mxfp4"]
    quantizer = MixPrecisionQuantizer(
        MixPrecisionConfig(search_modes=modes, file2file_quantization=True, initial_config=recipe)
    )
    with pytest.raises(ValueError, match="initial_config.*compatible search space"):
        quantizer.prepare_search(str(tmp_path))


@pytest.mark.parametrize("hf_structure", [False, True], ids=["raw-checkpoint", "transformers"])
@pytest.mark.parametrize("search_modes", [["fp8", "ptpc_fp8"], ["fp8"]])
def test_preparation_reuses_geometry_and_filters_export_route(tmp_path, monkeypatch, hf_structure, search_modes):
    from transformers import LlamaForCausalLM

    import quark.experimental.torch.mix_precision.quantizer as module
    from quark.experimental.torch.mix_precision import run_helpers
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
    from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer
    from quark.experimental.torch.mix_precision.switcher import needs_calibration
    from quark.experimental.torch.roofline import estimator
    from quark.experimental.torch.roofline import model as roofline_model

    if hf_structure:
        config = _small_llama_config()
        config.save_pretrained(tmp_path)
        with torch.device("meta"):
            model = LlamaForCausalLM(config)
            model.model.layers[0].conv1d = torch.nn.Conv1d(4, 4, 3)
            model.model.layers[0].mlp.gate = torch.nn.Module()
            model.model.layers[0].mlp.gate.weight = torch.nn.Parameter(torch.empty(4, 4))
            model.model.wte = torch.nn.Embedding(8, 4)
            model.model.visual = torch.nn.Module()
            model.model.visual.pos_embed = torch.nn.Embedding(8, 4)
    else:
        _raw_decoder_checkpoint(tmp_path)
        model = None
    excluded = "model.layers.0.self_attn.q_proj"
    scenario = {"batch_size": 64, "isl": 1024, "osl": 512} if hf_structure else None
    quantizer = MixPrecisionQuantizer(
        MixPrecisionConfig(
            search_modes=search_modes, kv_cache_quant=False, exclude_patterns=[excluded], roofline_scenario=scenario
        )
    )
    loads = MagicMock(
        return_value=model, side_effect=None if hf_structure else ValueError("architecture is not supported")
    )
    monkeypatch.setattr(quantizer, "_load_search_model", loads)
    if hf_structure:
        monkeypatch.setattr(quantizer, "prepare_export", lambda *args, **kwargs: False)
    monkeypatch.setattr(module, "extract_tp_from_vllm_args", lambda _args: 1)
    extraction = MagicMock(wraps=roofline_model.load_model_metadata)
    monkeypatch.setattr(roofline_model, "load_model_metadata", extraction)
    monkeypatch.setattr(estimator, "load_model_metadata", extraction)
    qconfig = MagicMock(wraps=run_helpers.create_qconfig_from_quant_config)
    monkeypatch.setattr(run_helpers, "create_qconfig_from_quant_config", qconfig)
    scoring = MagicMock(wraps=module.compute_and_display_roofline)
    monkeypatch.setattr(module, "compute_and_display_roofline", scoring)

    if not hf_structure and search_modes == ["fp8"]:
        with pytest.raises(RuntimeError, match="compatible"):
            quantizer.prepare_search(str(tmp_path), allow_checkpoint_metadata=True)
        return
    preparation = quantizer.prepare_search(str(tmp_path), allow_checkpoint_metadata=True)
    batch, isl, osl = (64, 1024, 512) if hf_structure else (128, 8192, 1024)
    context = dict(gpu_type="mi355x", num_gpus=1, score_batch=batch, isl=isl, osl=osl)
    assert preparation["roofline_context"] == context
    assert all(scoring.call_args.kwargs[key] == value for key, value in context.items())

    assert any(needs_calibration(c) for c in preparation["configs"]) == hf_structure
    calibrated_start = search_modes == ["fp8"]
    assert needs_calibration(preparation["configs"][preparation["start_index"]]) == calibrated_start
    assert (preparation["temporary_start"]["index"] is None) == calibrated_start
    assert preparation["export_route"]["file2file"] == (not hf_structure)
    assert preparation["metadata_source"] == ("transformers" if hf_structure else "checkpoint")
    assert preparation["roofline_results"]
    assert quantizer.result is None
    json.dumps(preparation)
    assert quantizer.prepare_search(str(tmp_path), allow_checkpoint_metadata=True) is preparation
    assert excluded in preparation["metadata"]["partition_layers"]["self_attn"]
    from quark.experimental.torch.mix_precision.checkpoint_metadata import CheckpointMetadata
    from quark.experimental.torch.mix_precision.utils import categorize_layers

    facts = CheckpointMetadata.from_dict(preparation["metadata"])
    assert excluded not in categorize_layers(facts, exclude_patterns=[excluded])["self_attn"]
    assert excluded in categorize_layers(facts, exclude_patterns=[])["self_attn"]
    restored = MixPrecisionQuantizer(
        MixPrecisionConfig(
            search_modes=search_modes, kv_cache_quant=False, exclude_patterns=[excluded], roofline_scenario=scenario
        )
    )
    monkeypatch.setattr(restored, "_load_search_model", MagicMock(side_effect=AssertionError("cache was not reused")))
    assert (
        restored.prepare_search(str(tmp_path), allow_checkpoint_metadata=True, prepared_search=preparation)
        is preparation
    )
    legacy = json.loads(json.dumps(preparation))
    legacy["metadata"]["partition_layers"]["self_attn"].remove(excluded)
    legacy["metadata"]["excluded_layers"].append(excluded)
    assert (
        restored.prepare_search(
            str(tmp_path), allow_checkpoint_metadata=True, prepared_search=legacy, require_match=True
        )
        is legacy
    )
    with pytest.raises(ValueError, match="Prepared search does not match"):
        restored.prepare_search(
            str(tmp_path),
            allow_checkpoint_metadata=True,
            prepared_search={**preparation, "request": {}},
            require_match=True,
        )
    assert restored._prepared_search is legacy
    loads.assert_called_once()
    assert extraction.call_count == int(hf_structure)
    if hf_structure:
        assert qconfig.call_args_list and all(call.args[0] is model for call in qconfig.call_args_list)
        assert {"model.layers.0.conv1d", "model.layers.0.mlp.gate"} <= set(preparation["metadata"]["excluded_layers"])
        assert excluded not in preparation["metadata"]["excluded_layers"]
        assert {"model.wte", "model.visual.pos_embed"} <= set(preparation["metadata"]["excluded_layers"])
    else:
        raw = json.loads((tmp_path / "config.json").read_text())
        (tmp_path / "config.json").write_text(json.dumps({**raw, "compatibility_note": "updated"}))
        assert (
            quantizer.prepare_search(str(tmp_path), allow_checkpoint_metadata=True)["metadata"]["config"][
                "compatibility_note"
            ]
            == "updated"
        )
        assert loads.call_count == 2


def _raw_export_setup(tmp_path):
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
    from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer

    tensors = _raw_decoder_checkpoint(tmp_path)
    quantizer = MixPrecisionQuantizer(MixPrecisionConfig())
    quantizer.model_path = str(tmp_path)
    recipe = {"self_attn_mode": "ptpc_fp8", "dense_mlp_mode": "ptpc_fp8", "kv_cache_mode": "native"}
    return quantizer, tensors, recipe


def test_bound_file2file_export_reuses_search_metadata(tmp_path, monkeypatch):
    from functools import partialmethod

    from quark.experimental.torch.mix_precision.checkpoint_metadata import CheckpointMetadata, checkpoint_source_stamp
    from quark.torch.quantization.api import ModelQuantizer

    monkeypatch.setattr(
        ModelQuantizer,
        "direct_quantize_checkpoint",
        partialmethod(ModelQuantizer.direct_quantize_checkpoint, device="cpu"),
    )

    quantizer, source_tensors, recipe = _raw_export_setup(tmp_path)
    quantizer._prepared_search = {
        "model_path": str(tmp_path),
        "request": quantizer._search_request(),
        "metadata_source": "checkpoint",
        "source_stamp": checkpoint_source_stamp(str(tmp_path)),
        "metadata": CheckpointMetadata.from_checkpoint(str(tmp_path)).to_dict(),
    }
    monkeypatch.setattr(quantizer, "_load_search_model", MagicMock(side_effect=AssertionError("HF load")))
    monkeypatch.setattr(CheckpointMetadata, "from_checkpoint", MagicMock(side_effect=AssertionError("raw reload")))
    monkeypatch.setattr(quantizer, "_load_preprocessed_export_model", MagicMock(side_effect=AssertionError("HF load")))
    destination = tmp_path / "export"
    quantizer.export_config(recipe, str(destination), file2file_quantization=True)
    assert (destination / "config.json").is_file()
    from safetensors.torch import load_file

    exported = load_file(destination / "model.safetensors")
    for name in ("model.embed_tokens.weight", "model.layers.0.linear_attn.conv1d.weight"):
        assert torch.equal(exported[name], source_tensors[name])
    assert exported["model.layers.0.self_attn.q_proj.weight"].dtype == torch.float8_e4m3fn


def _small_llama_config(**overrides):
    from transformers import LlamaConfig

    fields = dict(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        dtype="bfloat16",
    )
    return LlamaConfig(**(fields | overrides))


def test_stored_weight_estimate_counts_payload_dtype(tmp_path):
    from safetensors.torch import save_file

    from quark.torch.quantization.file2file_utils import estimate_model_weight_bytes

    weights = {
        f"layer_{index}.weight": torch.zeros(4, 8).to(dtype)
        for index, dtype in enumerate((torch.bfloat16, torch.float16, torch.float32, torch.float8_e4m3fn, torch.int8))
    }
    weights["layer.weight_scale"] = torch.ones(4, 1)
    save_file(weights, tmp_path / "model.safetensors")
    assert estimate_model_weight_bytes(str(tmp_path), storage_mode="stored") == sum(
        tensor.numel() * tensor.element_size() for tensor in weights.values()
    )


@pytest.mark.parametrize("format", ["int4", "mxfp4", "nvfp4", "quark_mxfp4", "quark_mxfp4_ordered"])
def test_checkpoint_inventory_resolves_cross_shard_shapes(tmp_path, format):
    from safetensors.torch import save_file

    from quark.torch.quantization import file2file_utils

    if format == "int4":
        weight = torch.zeros(3, 2, dtype=torch.int32)
        companions = {"layer.weight_shape": torch.tensor([3, 9]), "layer.weight_scale": torch.ones(3, 1)}
        logical_shape = (3, 9)  # int32 packing pads the last dimension to 16.
    else:
        weight = torch.zeros(3, 16, dtype=torch.uint8)
        companions = {
            "layer.weight_scale": torch.ones(3, 2 if format == "nvfp4" else 1).to(
                torch.float8_e4m3fn if format == "nvfp4" else torch.uint8
            )
        }
        logical_shape = (3, 32)
    if format != "int4":
        (tmp_path / "config.json").write_text(
            json.dumps(
                {
                    "quantization_config": {
                        "quant_method": "compressed-tensors" if format in {"mxfp4", "nvfp4"} else "quark",
                        "format": f"{format}-pack-quantized" if format in {"mxfp4", "nvfp4"} else "",
                        "global_quant_config": {"weight": {"dtype": "fp4"}},
                        "layer_quant_config": {
                            "*": {"weight": {"dtype": "fp4"}},
                            "layer": {"weight": {"dtype": "fp8_e4m3"}},
                        }
                        if format == "quark_mxfp4_ordered"
                        else {},
                    }
                }
            )
        )
    weight_name = "layer.weight" if format.startswith("quark_mxfp4") else "layer.weight_packed"
    save_file({weight_name: weight}, tmp_path / "weights.safetensors")
    save_file({weight_name: weight}, tmp_path / "consolidated.safetensors")
    (tmp_path / "metadata").mkdir()
    save_file(companions, tmp_path / "metadata/scales.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    weight_name: "weights.safetensors",
                    **dict.fromkeys(companions, "metadata/scales.safetensors"),
                }
            }
        )
    )
    inventory = file2file_utils.read_checkpoint_inventory(str(tmp_path))
    tensor = inventory[weight_name]
    assert tensor.logical_shape == logical_shape
    assert tensor.stored_bytes == weight.numel() * weight.element_size()
    assert tensor.restored_bytes(2) == 2 * logical_shape[0] * logical_shape[1]
    assert len(inventory) == len(companions) + 1
    (tmp_path / "model.safetensors.index.json").unlink()
    with pytest.raises(ValueError, match="Duplicate checkpoint tensor"):
        file2file_utils.read_checkpoint_inventory(str(tmp_path))


def test_export_activation_budget_scales_with_workload_and_actual_mla_cache():
    from quark.experimental.torch.mix_precision import export_memory

    config = dict(
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        vocab_size=128,
        use_cache=True,
    )
    small = export_memory.activation_memory(config, batch_size=1, seq_len=16, element_size=2)
    large = export_memory.activation_memory(config, batch_size=2, seq_len=32, element_size=2)
    assert large.working_bytes > 4 * small.working_bytes  # quadratic eager attention
    assert large.cache_per_layer == 4 * small.cache_per_layer
    config.update(kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=4, v_head_dim=8)
    mla = export_memory.activation_memory(config, batch_size=1, seq_len=16, element_size=2)
    # HF eager MLA stores expanded K/V, unlike compressed serving caches.
    assert mla.cache_per_layer == 16 * 4 * (12 + 8) * 2
    config["use_cache"] = False
    assert export_memory.activation_memory(config, batch_size=1, seq_len=16, element_size=2).cache_per_layer == 0


def test_export_estimate_is_independent_of_device_placement(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    from transformers import LlamaForCausalLM

    from quark.experimental.torch.mix_precision import export_memory
    from quark.torch.quantization.file2file_utils import read_checkpoint_inventory
    from quark.torch.utils import constants

    config = _small_llama_config(num_hidden_layers=2, tie_word_embeddings=True)
    with torch.device("meta"):
        model = LlamaForCausalLM(config)
    tensors = {name: torch.zeros(tuple(p.shape), dtype=torch.bfloat16) for name, p in model.named_parameters()}
    save_file(tensors, tmp_path / "model.safetensors")
    inventory = read_checkpoint_inventory(str(tmp_path))
    workload = export_memory.ExportWorkload(seq_len=16, num_samples=8, calibration=True)
    # Estimation must work without GPU access or invoking a placement algorithm.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda *_: pytest.fail("estimator queried GPU capacity"))
    monkeypatch.setattr("accelerate.infer_auto_device_map", lambda *_, **__: pytest.fail("estimator planned placement"))
    estimate = export_memory.estimate_export_memory(model, inventory, workload)
    assert estimate.fallback_reason is None
    assert estimate.resident_bytes == sum(t.numel() * t.element_size() for t in tensors.values())
    assert estimate.peak_bytes == max(estimate.stage_peaks.values())
    assert estimate.stage_peaks["calibration"] > estimate.stage_peaks["freeze"]
    assert not hasattr(estimate, "device_map")
    assert not hasattr(estimate, "max_memory")
    dynamic = export_memory.estimate_export_memory(model, inventory, export_memory.ExportWorkload(16, 800, False))
    assert dynamic.peak_bytes < estimate.peak_bytes
    assert dynamic.calibration_data_bytes == dynamic.cache_bytes == dynamic.activation_bytes == 0
    more_samples = export_memory.estimate_export_memory(model, inventory, export_memory.ExportWorkload(16, 16, True))
    assert more_samples.calibration_data_bytes == 2 * estimate.calibration_data_bytes
    assert more_samples.activation_bytes == estimate.activation_bytes
    assert more_samples.cache_bytes == estimate.cache_bytes
    multi = export_memory.estimate_export_memory(model, inventory, workload, num_devices=2)
    assert multi.resident_bytes == estimate.resident_bytes
    assert multi.peak_bytes > estimate.peak_bytes
    assert multi.cache_bytes == estimate.cache_bytes
    # Restore declared aliases for accounting without changing the caller's model.
    model.lm_head.weight = torch.nn.Parameter(torch.empty_like(model.lm_head.weight))
    estimate_again = export_memory.estimate_export_memory(model, inventory, workload)
    assert estimate_again.resident_bytes == estimate.resident_bytes
    assert model.lm_head.weight is not model.model.embed_tokens.weight
    partial = export_memory.estimate_export_memory(
        model, {"model.embed_tokens.weight": inventory["model.embed_tokens.weight"]}, workload
    )
    assert "logical parameter count" in partial.fallback_reason
    embedding = inventory["model.embed_tokens.weight"]
    alias = export_memory.CheckpointTensor(
        "lm_head.weight", "F32", embedding.shape, 2 * embedding.stored_bytes, embedding.logical_shape
    )
    aliased = export_memory.estimate_export_memory(model, {**inventory, alias.name: alias}, workload)
    assert aliased.resident_bytes == estimate.resident_bytes + embedding.stored_bytes
    # A shared FP32 parameter also needs FP32-sized temporary storage.
    assert aliased.quantization_workspace_bytes > estimate.quantization_workspace_bytes
    with monkeypatch.context() as patch:
        patch.setattr(constants, "QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", True)
        assert (
            "functional quantization"
            in export_memory.estimate_export_memory(model, inventory, workload).fallback_reason
        )
    # Execute in an isolated namespace to cover missing and incompatible imports
    # without changing the estimator used by other tests.
    for available in (False, True):
        with monkeypatch.context() as patch:
            patch.setattr("quark.common.utils.import_utils.is_accelerate_available", MagicMock(return_value=available))
            patch.setitem(sys.modules, "accelerate.utils", None)
            isolated = runpy.run_path(export_memory.__file__)
            unavailable = isolated["estimate_export_memory"](model, inventory, workload)
            assert unavailable.fallback_reason is not None and "requires accelerate" in unavailable.fallback_reason
            assert unavailable.stage_peaks == {}
    config.model_type = "custom_hybrid"
    unknown = export_memory.estimate_export_memory(model, inventory, workload)
    assert "architecture" in unknown.fallback_reason


def test_export_loading_workspace_covers_largest_non_block_weight():
    from transformers import LlamaForCausalLM

    from quark.experimental.torch.mix_precision.export_memory import ExportWorkload, estimate_export_memory
    from quark.torch.quantization.file2file_utils import CheckpointTensor

    estimates = []
    for vocab_size in (32, 4096):
        config = _small_llama_config(vocab_size=vocab_size)
        with torch.device("meta"):
            model = LlamaForCausalLM(config)
        inventory = {
            name: CheckpointTensor(name, "BF16", tuple(p.shape), p.numel() * 2, tuple(p.shape))
            for name, p in model.named_parameters()
        }
        estimate = estimate_export_memory(model, inventory, ExportWorkload(16, 2, False))
        assert estimate.fallback_reason is None
        estimates.append(estimate)
    # Decoder blocks did not grow, but loading the larger embedding/head can
    # require a larger temporary tensor than any decoder block.
    assert estimates[1].loading_workspace_bytes > estimates[0].loading_workspace_bytes


@pytest.mark.parametrize(
    "method,dequantize,supported,expected",
    [
        ("fp8", False, True, 64),
        ("fp8", True, True, 128),
        ("fp8", False, False, 128),
        ("compressed-tensors", False, True, 64),
    ],
)
def test_resident_inventory_follows_loader_policy(method, dequantize, supported, expected):
    from quark.experimental.torch.mix_precision import export_memory
    from quark.torch.quantization.file2file_utils import CheckpointTensor

    inventory = {"layer.weight": CheckpointTensor("layer.weight", "F8_E4M3", (8, 8), 64, (8, 8))}
    config = {
        "quantization_config": {
            "quant_method": method,
            "dequantize": dequantize,
            "format": "float-quantized",
            "quantization_status": "compressed",
        }
    }
    assert (
        export_memory.resident_tensor_bytes(inventory, config, 2, fp8_supported=supported)["layer.weight"] == expected
    )


def test_export_estimate_refreshes_capacity_without_changing_loader(tmp_path, monkeypatch):
    from transformers import LlamaForCausalLM

    from quark.experimental.torch.mix_precision import quantizer as implementation
    from quark.experimental.torch.mix_precision.export_memory import ExportMemoryEstimate

    config = _small_llama_config()
    model = LlamaForCausalLM(config).to(torch.bfloat16)
    model.save_pretrained(tmp_path)
    with torch.device("meta"):
        structural = LlamaForCausalLM(config)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_: (9, 5))
    free = [2**30]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (free[0], 2**30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    inventory_reader = MagicMock(wraps=implementation.read_checkpoint_inventory)
    monkeypatch.setattr(implementation, "read_checkpoint_inventory", inventory_reader)
    quantizer = implementation.MixPrecisionQuantizer(
        implementation.MixPrecisionConfig(calib_seq_len=16, num_calib_samples=8)
    )
    assert not quantizer.prepare_export(str(tmp_path), model=structural)
    first = quantizer.export_memory_estimate
    assert isinstance(first, ExportMemoryEstimate) and first.peak_bytes < free[0]
    free[0] = 100
    assert quantizer.prepare_export(str(tmp_path), model=structural)
    assert quantizer.export_memory_estimate.peak_bytes > free[0]
    free[0] = 2**30
    assert not quantizer.prepare_export(str(tmp_path), model=structural)
    quantizer.config.calib_seq_len = 8192
    assert quantizer.prepare_export(str(tmp_path), model=structural)
    assert not quantizer.prepare_export(str(tmp_path), model=structural, best_config={"mlp_mode": "mxfp4"})
    quantizer.config.search_modes = ["ptpc_fp8"]
    quantizer.config.kv_cache_quant = True
    assert quantizer.prepare_export(str(tmp_path), model=structural)
    quantizer.config.calib_seq_len = 16
    assert not quantizer.prepare_export(str(tmp_path), model=structural)
    assert inventory_reader.call_count == 1
    loader = MagicMock(return_value=model)
    monkeypatch.setattr(implementation, "load_transformers_model", loader)
    monkeypatch.setattr("quark.torch.utils.llm.preprocess_for_quantization", lambda *_: None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *_, **__: MagicMock())
    model.model.layers[0].conv1d = torch.nn.Conv1d(4, 4, 3)
    model.model.layers[0].mlp.gate = torch.nn.Module()
    model.model.layers[0].mlp.gate.weight = torch.nn.Parameter(torch.empty(4, 4))
    model.model.wte = torch.nn.Embedding(8, 4)
    apply = MagicMock(return_value=model)
    monkeypatch.setattr(implementation, "apply_quant_config", apply)
    monkeypatch.setattr("quark.torch.quantization.api.ModelQuantizer.freeze", lambda value: value)
    export = MagicMock()
    monkeypatch.setattr(implementation, "export_safetensors", export)
    from quark.experimental.torch.mix_precision.utils import DEFAULT_EXCLUDE_PATTERNS

    native = ["model.layers.0.mlp.gate", "model.layers.0.conv1d"]
    for patterns in (None, ["lm_head"]):
        quantizer.config.exclude_patterns = patterns
        quantizer._export_best_standard(str(tmp_path), {"mlp_mode": "fp8"}, tmp_path / "out")
        assert set(apply.call_args.kwargs["exclude_patterns"]) == {
            *(DEFAULT_EXCLUDE_PATTERNS if patterns is None else patterns),
            *native,
            *(f"{name}.weight" for name in native),
        }
        assert set(export.call_args.kwargs["native_layers"]) == set(native)
        assert "model.embed_tokens" not in apply.call_args.kwargs["exclude_patterns"]
    assert loader.call_args.kwargs["device_map"] == "auto"
    assert "max_memory" not in loader.call_args.kwargs


@pytest.mark.parametrize("read_error", [None, ValueError("duplicate tensors"), OSError("unreadable checkpoint")])
def test_unknown_packed_routing_keeps_explicit_legacy_fallback(tmp_path, monkeypatch, caplog, read_error):
    from safetensors.torch import save_file

    from quark.experimental.torch.mix_precision import quantizer as implementation
    from quark.torch.quantization import file2file_utils

    (tmp_path / "config.json").write_text(json.dumps({"dtype": "bfloat16"}))
    save_file({"layer.weight_packed": torch.zeros(3, 4, dtype=torch.int32)}, tmp_path / "model.safetensors")
    assert file2file_utils.estimate_model_weight_bytes(str(tmp_path), storage_mode="stored") == 48
    with pytest.raises(ValueError, match="Unknown packed layout"):
        file2file_utils.estimate_model_weight_bytes(str(tmp_path))
    reader = MagicMock(wraps=file2file_utils.read_checkpoint_inventory, side_effect=read_error)
    monkeypatch.setattr(file2file_utils, "read_checkpoint_inventory", reader)
    monkeypatch.setattr(implementation, "read_checkpoint_inventory", reader)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (80, 1024))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    reason = implementation._file_to_file_memory_reason(str(tmp_path))
    assert (reason is not None) is (read_error is None)
    assert ("legacy stored-shape" in caplog.text) is (read_error is None)
    if read_error is not None:
        assert "Unable to read checkpoint inventory" in caplog.text
    assert reader.call_count == 1


@pytest.mark.parametrize("dtype,expected", [("BF16", 128), ("F8_E4M3", 128), ("F32", 256)])
def test_export_memory_estimate_uses_restored_weights(tmp_path, dtype, expected):
    from safetensors.torch import save_file

    from quark.torch.quantization import file2file_utils

    torch_dtype = {"BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn, "F32": torch.float32}[dtype]
    save_file({"layer.weight": torch.zeros((8, 8)).to(torch_dtype)}, tmp_path / "model.safetensors")
    assert file2file_utils.estimate_model_weight_bytes(str(tmp_path), element_size=2) == expected


@pytest.mark.parametrize("current_device,dequantize", [(0, False), (1, False), (0, True)])
def test_native_fp8_export_budget_follows_loader_policy(tmp_path, monkeypatch, current_device, dequantize):
    from transformers import LlamaForCausalLM

    from quark.experimental.torch.mix_precision import quantizer as implementation
    from quark.torch.quantization.file2file_utils import CheckpointTensor

    config = _small_llama_config()
    with torch.device("meta"):
        model = LlamaForCausalLM(config)
    config.quantization_config = {"quant_method": "fp8", "weight_block_size": [16, 16], "dequantize": dequantize}
    config.to_json_file(tmp_path / "config.json")
    inventory = {}
    for name, parameter in model.named_parameters():
        fp8 = name.startswith("model.layers.") and parameter.ndim == 2
        shape = tuple(parameter.shape)
        inventory[name] = CheckpointTensor(
            name, "F8_E4M3" if fp8 else "BF16", shape, parameter.numel() * (1 if fp8 else 2), shape
        )
        if fp8:
            scale_name = name.removesuffix(".weight") + ".weight_scale_inv"
            scale_shape = tuple(size // 16 for size in shape)
            inventory[scale_name] = CheckpointTensor(
                scale_name, "F32", scale_shape, scale_shape[0] * scale_shape[1] * 4, scale_shape
            )
    stored_bytes = sum(t.stored_bytes for t in inventory.values())
    restored_bytes = sum(t.restored_bytes(2) for t in inventory.values())
    monkeypatch.setattr(implementation, "read_checkpoint_inventory", lambda _: inventory)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    capabilities = [(8, 9), (8, 0)]
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: capabilities[current_device if device is None else device],
    )
    # Aggregate free memory falls between two stored and two restored copies.
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: ((stored_bytes + restored_bytes) // 2, 2**30))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 0)
    quantizer = implementation.MixPrecisionQuantizer(implementation.MixPrecisionConfig())

    preserve_fp8 = current_device == 0 and not dequantize
    assert (implementation._file_to_file_memory_reason(str(tmp_path)) is None) == preserve_fp8
    estimate = quantizer._estimate_export_memory(str(tmp_path), model, {"mlp_mode": "mxfp4"})
    assert estimate.fallback_reason is None
    assert estimate.resident_bytes == (stored_bytes if preserve_fp8 else restored_bytes)


@pytest.mark.parametrize("hub_source", [False, True])
@pytest.mark.parametrize(
    "free_bytes,cached_bytes,dtype,has_weights,required",
    [
        ([255], 0, "bfloat16", True, True),
        ([256], 0, "bfloat16", True, False),
        ([128, 128], 0, "bfloat16", True, False),
        ([200], 56, "bfloat16", True, False),
        ([511], 0, "float32", True, True),
        ([], 0, "bfloat16", True, False),
        ([0], 0, "bfloat16", False, False),
    ],
)
def test_large_model_export_uses_available_memory_before_execution(
    tmp_path, monkeypatch, caplog, hub_source, free_bytes, cached_bytes, dtype, has_weights, required
):
    from safetensors.torch import save_file

    from quark.experimental.torch.mix_precision import quantizer as implementation

    (tmp_path / "config.json").write_text(json.dumps({"dtype": dtype}))
    if has_weights:
        save_file({"layer.weight": torch.zeros((8, 8), dtype=torch.bfloat16)}, tmp_path / "model.safetensors")
    download = MagicMock(return_value=str(tmp_path))
    monkeypatch.setattr(implementation, "snapshot_download", download)
    monkeypatch.setattr(implementation, "hf_hub_download", lambda **_: str(tmp_path / "config.json"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: bool(free_bytes))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: len(free_bytes))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free_bytes[device], 1024))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 100 + cached_bytes)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda device: 100)
    caplog.set_level(logging.INFO, logger=implementation.__name__)
    config = implementation.MixPrecisionConfig()
    quantizer = implementation.MixPrecisionQuantizer(config)
    source = "org/model" if hub_source else str(tmp_path)
    assert quantizer.prepare_export(source) is required
    assert config.file2file_quantization is False
    export_warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == implementation.__name__ and record.levelno == logging.WARNING
    ]
    assert any("enabling file-to-file export" in message for message in export_warnings) is required
    candidates = [{"mlp_mode": "fp8"}, {"mlp_mode": "ptpc_fp8"}]
    assert quantizer.filter_export_configs(candidates) == (candidates[1:] if required else candidates)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: pytest.fail("Reuse the pre-search budget decision"))
    assert quantizer.prepare_export(source) is required
    assert download.call_count == int(hub_source and bool(free_bytes))


@pytest.mark.parametrize(
    "weight_dtype,scale_dtype,scale_width,shard,required,weight_bytes",
    [
        ("I8", "F8_E8M0", 1, "model.safetensors", True, 2112),
        ("U8", "F8_E8M0", 1, None, True, 2112),
        ("I8", "F32", 1, None, False, 1152),
        ("F8_E4M3", "F8_E8M0", 1, None, False, 1088),
        ("I8", "F8_E8M0", 2, None, False, 1152),
        ("I8", "F8_E8M0", 1, "other.safetensors", False, 2112),
    ],
)
def test_export_requirement_uses_weight_format_without_loading_tensors(
    tmp_path, monkeypatch, caplog, weight_dtype, scale_dtype, scale_width, shard, required, weight_bytes
):
    from quark.experimental.torch.mix_precision import MixPrecisionConfig, MixPrecisionQuantizer
    from quark.torch.quantization import file2file_utils

    (tmp_path / "config.json").write_text(json.dumps({"quantization_config": {"quant_method": "fp8"}}))
    scale_bytes = 32 * scale_width * (4 if scale_dtype == "F32" else 1)
    header = json.dumps(
        {
            "layers.0.experts.0.w1.weight": {"dtype": weight_dtype, "shape": [32, 16], "data_offsets": [0, 512]},
            "layers.0.experts.0.w1.scale": {
                "dtype": scale_dtype,
                "shape": [32, scale_width],
                "data_offsets": [512, 512 + scale_bytes],
            },
        }
    ).encode()
    header += b" " * (-len(header) % 8)
    (tmp_path / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header + bytes(512 + scale_bytes))
    if shard:
        if shard != "model.safetensors":
            (tmp_path / shard).write_bytes((tmp_path / "model.safetensors").read_bytes())
        (tmp_path / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "layers.0.experts.0.w1.weight": "model.safetensors",
                        "layers.0.experts.0.w1.scale": shard,
                    }
                }
            )
        )
    real_open = file2file_utils.safe_open

    class HeaderOnly:
        def __enter__(self):
            self.context = real_open(tmp_path / "model.safetensors", framework="pt")
            self.handle = self.context.__enter__()
            return self

        def __exit__(self, *args):
            return self.context.__exit__(*args)

        def keys(self):
            return self.handle.keys()

        def get_slice(self, name):
            return self.handle.get_slice(name)

        def get_tensor(self, name):
            pytest.fail("Export routing must not load tensor payloads")

    monkeypatch.setattr(file2file_utils, "safe_open", lambda *args, **kwargs: HeaderOnly())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert file2file_utils.estimate_model_weight_bytes(str(tmp_path)) == weight_bytes
    config = MixPrecisionConfig()
    quantizer = MixPrecisionQuantizer(config)
    assert quantizer.prepare_export(str(tmp_path)) is required
    assert config.file2file_quantization is False
    assert quantizer.export_file2file is required
    assert ("packed MXFP4" in caplog.text) is required


@pytest.mark.parametrize(
    "method,required", [("fp8", True), ("quark", False), (None, False), ("compressed-tensors", False)]
)
def test_hub_export_preparation_gates_header_inspection_and_caches_result(
    tmp_path, monkeypatch, caplog, method, required
):
    from quark.experimental.torch.mix_precision import quantizer as implementation
    from quark.experimental.torch.mix_precision.export_memory import ExportMemoryEstimate

    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps({"quantization_config": {"quant_method": method}}))
    download = MagicMock(return_value=str(config_path))
    monkeypatch.setattr(implementation, "hf_hub_download", download)
    resolve = MagicMock(return_value=(str(tmp_path), {}))
    monkeypatch.setattr(implementation, "_resolve_file_to_file_source", resolve)
    detect = MagicMock(return_value=True)
    monkeypatch.setattr(implementation, "has_packed_mxfp4_source", detect)
    memory_reason = MagicMock(return_value=None)
    monkeypatch.setattr(implementation, "_file_to_file_memory_reason", memory_reason)
    quantizer = implementation.MixPrecisionQuantizer(implementation.MixPrecisionConfig())
    assert quantizer.prepare_export("org/model") is required
    assert quantizer.prepare_export("org/model") is required
    download.assert_called_once_with(repo_id="org/model", filename="config.json")
    assert detect.call_count == resolve.call_count == int(required)
    assert memory_reason.call_count == int(not required and method != "compressed-tensors")
    if method == "compressed-tensors":
        estimate = ExportMemoryEstimate(resident_bytes=1024)
        monkeypatch.setattr(quantizer, "_estimate_export_memory", lambda *_: estimate)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (0, 1024))
        monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
        monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
        assert not quantizer.prepare_export("org/model")
        assert quantizer.export_memory_estimate is estimate
        assert quantizer.export_reason is None
        assert not quantizer.export_file2file
        candidates = [{"mlp_mode": "fp8"}, {"mlp_mode": "mxfp4"}]
        assert quantizer.filter_export_configs(candidates) == candidates
        assert "continuing standard export" in caplog.text
        with pytest.raises(NotImplementedError, match="keep-original quantized state"):
            quantizer.prepare_export("org/model", file2file_quantization=True)


def test_large_compressed_mxfp4_source_preserves_native_experts(tmp_path, monkeypatch):
    from safetensors.torch import load_file, save_file

    from quark.experimental.torch.mix_precision import MixPrecisionConfig, MixPrecisionQuantizer
    from quark.experimental.torch.quant_perf.quantize.artifacts import validate_quant_checkpoint
    from quark.torch.quantization.config.config import QConfig, QLayerConfig
    from quark.torch.quantization.file2file_quantization import quantize_model_per_safetensor
    from quark.torch.quantization.file2file_utils import estimate_model_weight_bytes

    source = tmp_path / "source"
    source.mkdir()
    weights = {"num_bits": 4, "type": "float", "strategy": "group", "group_size": 32, "symmetric": True}
    source_config = {
        "quant_method": "compressed-tensors",
        "format": "mxfp4-pack-quantized",
        "config_groups": {"group_0": {"weights": weights}},
    }
    (source / "config.json").write_text(json.dumps({"text_config": {"quantization_config": source_config}}))
    packed = torch.full((4, 16), 0x22, dtype=torch.uint8)
    scale = torch.full((4, 1), 127, dtype=torch.uint8)
    dense = torch.ones((4, 32), dtype=torch.bfloat16)
    save_file(
        {"expert.weight_packed": packed, "expert.weight_scale": scale, "dense.weight": dense},
        source / "model.safetensors",
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (0, 1024))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _: 0)
    assert MixPrecisionQuantizer(MixPrecisionConfig()).prepare_export(str(source))
    assert estimate_model_weight_bytes(str(source)) == 520
    output = tmp_path / "export"
    quantize_model_per_safetensor(
        str(source),
        QConfig(global_quant_config=QLayerConfig(), exclude=["*"]),
        str(output),
        device="cpu",
        keep_excluded_layers_as_original_model_state=True,
    )
    tensors = load_file(output / "model.safetensors")
    assert torch.equal(tensors["expert.weight"], packed)
    assert torch.equal(tensors["expert.weight_scale"], scale)
    assert torch.equal(tensors["dense.weight"], dense)
    config = json.loads((output / "config.json").read_text())["quantization_config"]
    assert config["layer_quant_config"]["expert"]["weight"]["dtype"] == "fp4"
    assert config["exclude"] == ["dense"]
    assert validate_quant_checkpoint(output)["status"] == "success"


def test_meta_loading_preserves_fp4_expert_logical_shapes(tmp_path):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "DeepseekV4Config"):
        pytest.skip("transformers build without DeepSeek V4")

    from quark.experimental.torch.mix_precision.quantizer import _preprocess_qconfig_model
    from quark.experimental.torch.mix_precision.run_helpers import load_transformers_model
    from quark.experimental.torch.mix_precision.utils import categorize_layers

    config = transformers.DeepseekV4Config(
        architectures=["DeepseekV4ForCausalLM"],
        vocab_size=128,
        hidden_size=64,
        moe_intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        head_dim=32,
        q_lora_rank=16,
        o_groups=1,
        o_lora_rank=16,
        n_routed_experts=2,
        num_experts_per_tok=1,
        num_nextn_predict_layers=0,
        compress_ratios=[0],
        expert_dtype="fp4",
        quantization_config={
            "quant_method": "fp8",
            "weight_block_size": [128, 128],
            "activation_scheme": "dynamic",
            "scale_fmt": "ue8m0",
        },
    )
    config.save_pretrained(tmp_path)

    model = load_transformers_model(str(tmp_path), device_map="meta")
    _preprocess_qconfig_model(model)

    assert all(parameter.is_meta for parameter in model.parameters())
    assert model.config.expert_dtype == "fp4"
    assert model.config.quantization_config["quant_method"] == "fp8"
    experts = model.model.layers[0].mlp.experts
    assert experts.get_submodule("0.gate_proj").weight.shape == (32, 64)
    assert experts.get_submodule("0.up_proj").weight.shape == (32, 64)
    assert experts.get_submodule("0.down_proj").weight.shape == (64, 32)
    expected_projections = {
        f"model.layers.0.mlp.experts.{expert}.{projection}"
        for expert in range(2)
        for projection in ("gate_proj", "up_proj", "down_proj")
    }
    assert expected_projections <= categorize_layers(model)["routed_moe"]


def test_materialized_loading_keeps_existing_loader(monkeypatch):
    from quark.experimental.torch.mix_precision.run_helpers import load_transformers_model
    from quark.torch.utils import llm

    model = object()
    loader = MagicMock(return_value=(model, None))
    monkeypatch.setattr(llm, "get_model", loader)

    assert load_transformers_model("model", torch_dtype=torch.bfloat16, device_map="auto") is model
    loader.assert_called_once_with(
        "model",
        data_type="bfloat16",
        device="auto",
        multi_gpu=False,
        multi_device=False,
        attn_implementation="eager",
        trust_remote_code=True,
    )


def test_file2file_v4_export_applies_saved_modes_to_source_names(monkeypatch, tmp_path):
    if not hasattr(pytest.importorskip("transformers"), "DeepseekV4Config"):
        pytest.skip("transformers build without DeepSeek V4")

    from quark.experimental.torch.mix_precision import quantizer as implementation
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig, get_layer_config
    from quark.torch.quantization.config.config import QConfig

    source_names = [
        "layers.0.ffn.experts.0.w1.weight",
        "layers.0.ffn.experts.0.w2.weight",
        "layers.0.ffn.experts.0.w3.weight",
        "layers.0.ffn.shared_experts.w1.weight",
        "layers.0.attn.wq_a.weight",
        "layers.0.attn.compressor.wgate.weight",
        "layers.0.attn.indexer.compressor.wgate.weight",
        "layers.0.ffn.gate.weight",
        "head.weight",
        "mtp.0.ffn.experts.0.w1.weight",
    ]
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(source_names, "model.safetensors")})
    )
    fp8 = get_layer_config("ptpc_fp8")
    fp4 = get_layer_config("mxfp4")
    qconfig = QConfig(
        global_quant_config=fp8,
        layer_quant_config={
            "model.layers.*.mlp.experts.*.*_proj": fp4,
            "model.layers.*.mlp.shared_experts.gate_proj": fp4,
        },
        exclude=["model.layers.*.self_attn.q_a_proj", "lm_head"],
    )
    model = torch.nn.Module()
    model.config = SimpleNamespace(model_type="deepseek_v4")
    exporter = implementation.MixPrecisionQuantizer(MixPrecisionConfig())
    exporter.model_path = str(tmp_path)
    exporter.result = SimpleNamespace(best_config={"routed_moe_mode": "mxfp4", "kv_cache_mode": "native"})
    monkeypatch.setattr(
        implementation, "_resolve_file_to_file_source", lambda _path: (str(tmp_path), {"model_type": "deepseek_v4"})
    )
    monkeypatch.setattr(exporter, "_load_search_metadata", lambda *_args, **_kwargs: (model, model, "transformers"))
    monkeypatch.setattr(implementation, "create_qconfig_from_quant_config", lambda **_kwargs: qconfig)
    captured = []
    monkeypatch.setattr(
        implementation,
        "ModelQuantizer",
        lambda config: SimpleNamespace(direct_quantize_checkpoint=lambda **_kwargs: captured.append(config)),
    )
    exporter.export_best(str(tmp_path / "output"), file2file_quantization=True)
    from fnmatch import fnmatch

    result = captured[0]
    for name in source_names[:4]:
        matching = [
            value
            for pattern, value in result.layer_quant_config.items()
            if fnmatch(name.removesuffix(".weight"), pattern)
        ]
        assert matching and all(value == fp4 for value in matching), name
    for name in [source_names[4], *source_names[7:]]:
        assert any(fnmatch(name.removesuffix(".weight"), pattern) for pattern in result.exclude), name
    for name in source_names[5:7]:
        assert not any(fnmatch(name.removesuffix(".weight"), pattern) for pattern in result.exclude)
        matching = [
            value
            for pattern, value in result.layer_quant_config.items()
            if fnmatch(name.removesuffix(".weight"), pattern)
        ]
        assert (matching or [result.global_quant_config]) == [fp8]


@pytest.mark.parametrize("expert_dtype, expected_bits, expected_mode", [("fp4", 4, "mxfp4"), ("fp8", 8, None)])
def test_deepseek_v4_mixed_source_precision(expert_dtype, expected_bits, expected_mode):
    from quark.experimental.torch.mix_precision.moe_backend import resolve_search_moe_backend
    from quark.experimental.torch.mix_precision.quantizer import (
        _resolve_partition_source_weight_bitwidths,
        _resolve_source_weight_mode,
    )

    model = SimpleNamespace(
        config=SimpleNamespace(
            model_type="deepseek_v4",
            expert_dtype=expert_dtype,
            quantization_config={"quant_method": "fp8", "weight_block_size": [128, 128]},
        )
    )
    partitions = {
        "self_attn": {"model.layers.0.self_attn.q_proj"},
        "routed_moe": {"model.layers.0.mlp.experts.0.gate_proj"},
        "shared_expert": {"model.layers.0.mlp.shared_experts.gate_proj"},
    }
    bitwidths = _resolve_partition_source_weight_bitwidths(model, None, partitions)
    assert bitwidths == {"self_attn": 8, "routed_moe": expected_bits, "shared_expert": 8}
    mode = _resolve_source_weight_mode(model, None)
    assert mode == expected_mode
    args = ["--tensor-parallel-size", "2"]
    resolved, decision = resolve_search_moe_backend(
        args,
        [{"routed_moe_mode": "mxfp4"}],
        bitwidths,
        model_config=model.config,
        source_weight_mode=mode,
    )
    assert resolved == [*args, "--moe-backend=auto"]
    assert decision.requires_weight_requantization is (expert_dtype == "fp8")
