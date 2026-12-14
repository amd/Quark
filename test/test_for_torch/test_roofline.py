#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Layer-wise roofline semantics and standard Quark JSON integration."""

from __future__ import annotations

import copy
import fnmatch
import importlib.util
import json
import re
import sys
from dataclasses import replace

import pytest
import torch
import torch.nn as nn

from quark.common.utils.import_utils import is_transformers_version_higher_or_equal
from quark.experimental.torch.mix_precision.config import get_layer_config
from quark.experimental.torch.roofline import (
    RooflineCalculator,
    RooflineScenario,
    calculate_roofline,
    load_quant_config,
)
from quark.experimental.torch.roofline.quant_config import LayerConfigResolver
from quark.torch.quantization.config.config import QConfig, QLayerConfig
from quark.torch.quantization.model_transformation import setup_config_per_layer, setup_kv_cache_config


class ModelConfig:
    model_type = "default"

    def __init__(self, **overrides):
        self.data = {"hidden_size": 32, "num_hidden_layers": 2, "dtype": "bfloat16", **overrides}

    def to_dict(self):
        return self.data


def dense_model():
    model = nn.Module()
    model.config = ModelConfig()
    with torch.device("meta"):
        model.layers = nn.ModuleList([nn.Module(), nn.Module()])
        for layer in model.layers:
            layer.mlp = nn.Module()
            layer.mlp.up_proj = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
    return model


def moe_model(*, packed=False):
    model = nn.Module()
    model.config = ModelConfig(num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64)
    with torch.device("meta"):
        model.layers = nn.ModuleList([nn.Module(), nn.Module()])
        for layer in model.layers:
            layer.mlp = nn.Module()
            if packed:
                layer.mlp.experts = nn.Module()
                layer.mlp.experts.num_experts = 4
                layer.mlp.experts.gate_up_proj = nn.Parameter(torch.empty(4, 128, 32, dtype=torch.bfloat16))
                layer.mlp.experts.down_proj = nn.Parameter(torch.empty(4, 32, 64, dtype=torch.bfloat16))
            else:
                layer.mlp.experts = nn.ModuleList([nn.Module() for _ in range(4)])
                for expert in layer.mlp.experts:
                    expert.gate_proj = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
                    expert.up_proj = nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
                    expert.down_proj = nn.Linear(64, 32, bias=False, dtype=torch.bfloat16)
    return model


def test_override_one_identical_layer_changes_only_that_layers_time():
    calculator = RooflineCalculator.from_model(dense_model())
    scenario = RooflineScenario(batch_size=1, isl=32, osl=4)
    mxfp4 = get_layer_config("mxfp4")
    one_layer = QConfig(global_quant_config=QLayerConfig(), layer_quant_config={"layers.1.mlp.up_proj": mxfp4})
    original = calculator.calculate(None, scenario=scenario)
    partial = calculator.calculate(one_layer, scenario=scenario)
    all_quantized = calculator.calculate(QConfig(global_quant_config=mxfp4), scenario=scenario)
    assert len(calculator.metadata.linear_ops) == 1
    assert calculator.metadata.linear_ops[0].module_names == ("layers.0.mlp.up_proj", "layers.1.mlp.up_proj")
    resolved = calculator.resolve_config(one_layer)
    widths = {name: item.dtype.weight_bpe for item in resolved.linear_ops for name in item.op.module_names}
    assert widths == {"layers.0.mlp.up_proj": 2.0, "layers.1.mlp.up_proj": 0.5}
    # Identical layer shapes let us independently check additive operator time.
    assert 1 / partial.quantized.peak_tok_per_sec == pytest.approx(
        (1 / original.quantized.peak_tok_per_sec + 1 / all_quantized.quantized.peak_tok_per_sec) / 2
    )
    assert 1 < partial.theoretical_speedup < all_quantized.theoretical_speedup
    assert partial.baseline == original.baseline


def test_json_file_dict_and_qconfig_produce_identical_results(tmp_path):
    config = QConfig(
        global_quant_config=get_layer_config("ptpc_fp8"),
        layer_quant_config={"layers.0.*": QLayerConfig()},
        exclude=["layers.1.mlp.up_proj"],
    )
    path = tmp_path / "quant_config.json"
    path.write_text(json.dumps(config.to_dict()))
    calculator = RooflineCalculator.from_model(dense_model())
    scenario = RooflineScenario(batch_size=4, isl=128, osl=16)
    scores = [calculator.calculate(value, scenario=scenario).to_dict() for value in (config, config.to_dict(), path)]
    assert scores[0] == scores[1] == scores[2]
    assert scores[0]["theoretical_speedup"] == 1.0
    assert load_quant_config({"quantization_config": config.to_dict()}).to_dict() == config.to_dict()


@pytest.mark.parametrize("exported", [False, True])
def test_resolution_matches_actual_quark_and_does_not_mutate_config(exported):
    model = dense_model()
    # Exact-name wins even when a glob is inserted first; first matching glob
    # wins among globs; empty configs replace (not merge with) global config.
    config = QConfig(
        global_quant_config=get_layer_config("mxfp4"),
        layer_type_quant_config={nn.Linear: get_layer_config("ptpc_fp8")},
        layer_quant_config={"layers.*.mlp.*": QLayerConfig(), "layers.0.mlp.up_proj": get_layer_config("fp8")},
        exclude=["layers.1.mlp"],
    )
    before = copy.deepcopy(config.to_dict())
    actual = {}
    setup_config_per_layer(copy.deepcopy(config), dict(model.named_modules()), actual)
    resolver = LayerConfigResolver(config, exported=exported)
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            assert resolver.resolve(name, ("torch.nn.modules.linear.Linear",)) == actual[name]
    assert resolver.resolve("layers.1.mlp.up_proj", ("torch.nn.modules.linear.Linear",)).weight is None
    assert (
        resolver.resolve("unmatched", ("torch.nn.modules.linear.Linear",)) == config.layer_type_quant_config[nn.Linear]
    )
    assert resolver.resolve("unmatched", ("custom.Layer",)) == config.global_quant_config
    assert config.to_dict() == before


@pytest.mark.parametrize("excluded", [True, False])
def test_exported_exact_exclusions_do_not_scan_unrelated_layer_names(monkeypatch, excluded):
    excluded_names = [f"layers.0.mlp.experts.{index}.up_proj" for index in range(10000)]
    global_config = get_layer_config("ptpc_fp8")
    config = QConfig(global_quant_config=global_config, exclude=excluded_names)
    resolver = LayerConfigResolver(config, exported=True)
    match_count = 0
    original_match = fnmatch.fnmatch

    def counted_match(name, pattern):
        nonlocal match_count
        match_count += 1
        return original_match(name, pattern)

    monkeypatch.setattr(fnmatch, "fnmatch", counted_match)
    name = excluded_names[-1] if excluded else "layers.0.self_attn.q_proj"
    result = resolver.resolve(name, ("torch.nn.modules.linear.Linear",))
    assert result is (None if excluded else global_config)
    # A large expert exclusion list must not trigger a glob scan for each lookup.
    assert match_count < 32
    assert config.exclude == excluded_names


@pytest.mark.parametrize("exclude", [("target", "re:["), ("re:[", "target")])
def test_exported_exclusions_preserve_short_circuit_order(exclude):
    resolver = LayerConfigResolver(QConfig(global_quant_config=QLayerConfig(), exclude=list(exclude)), exported=True)
    if exclude[0] == "target":
        assert resolver.resolve("target", ("torch.nn.modules.linear.Linear",)) is None
    else:
        with pytest.raises(re.error):
            resolver.resolve("target", ("torch.nn.modules.linear.Linear",))


def test_exported_exact_exclusions_preserve_case_normalization_and_parent_scope(monkeypatch):
    monkeypatch.setattr("os.path.normcase", lambda name: name.lower())
    global_config = get_layer_config("ptpc_fp8")
    config = QConfig(global_quant_config=global_config, exclude=["Layers.0.MLP"])
    resolver = LayerConfigResolver(config, exported=True)
    assert resolver.resolve("layers.0.mlp", ("torch.nn.modules.linear.Linear",)) is None
    assert resolver.resolve("layers.0.mlp.up_proj", ("torch.nn.modules.linear.Linear",)) is global_config
    assert config.exclude == ["Layers.0.MLP"]


@pytest.mark.parametrize(
    "name,excluded",
    [
        ("layers.0.experts.0.up_proj", True),
        ("layers.1.self_attn.q_proj", True),
        ("layers.2.mlp.down_proj", True),
        ("layers.2.mlp.down_proj.extra", False),
        ("layers.3.mlp.down_proj", False),
    ],
)
def test_exported_mixed_exclusions_keep_regex_glob_and_literal_semantics(name, excluded):
    global_config = get_layer_config("ptpc_fp8")
    config = QConfig(
        global_quant_config=global_config,
        exclude=["layers.2.mlp.down_proj", "re:^layers[.]0[.]experts[.]", "layers.1.self_attn.*"],
    )
    resolver = LayerConfigResolver(config, exported=True)
    assert resolver.resolve(name, ("torch.nn.modules.linear.Linear",)) is (None if excluded else global_config)


@pytest.mark.parametrize("exported", [False, True])
def test_exclusion_and_kv_override_match_quark(exported):
    from quark.experimental.torch.mix_precision.utils import _get_fp8_output_spec

    model = dense_model()
    config = QConfig(
        global_quant_config=get_layer_config("mxfp4"),
        exclude=["layers.0.mlp.up_proj"],
        kv_cache_quant_config={
            "layers.0.mlp.up_proj": replace(get_layer_config("fp8"), output_tensors=_get_fp8_output_spec())
        },
    )
    original = copy.deepcopy(config.to_dict())
    expected = {}
    actual_config = copy.deepcopy(config)
    setup_config_per_layer(actual_config, dict(model.named_modules()), expected)
    setup_kv_cache_config(actual_config, dict(model.named_modules()), expected)
    resolver = LayerConfigResolver(config, exported=exported)
    for name in expected:
        assert resolver.resolve(name, ("torch.nn.modules.linear.Linear",)) == expected[name]
    assert config.to_dict() == original


@pytest.mark.parametrize("packed", [False, True])
def test_each_moe_block_retains_its_own_precision(packed):
    calculator = RooflineCalculator.from_model(moe_model(packed=packed))
    fp4 = get_layer_config("mxfp4")
    config = QConfig(global_quant_config=fp4, layer_quant_config={"layers.0.*": QLayerConfig()})
    scenario = RooflineScenario(batch_size=512, isl=128, osl=32)
    baseline = calculator.score(None, scenario)
    partial = calculator.score(config, scenario)
    quantized = calculator.score(QConfig(global_quant_config=fp4), scenario)
    assert len(calculator.metadata.moe_ops) == 2
    assert 1 / partial.peak_tok_per_sec == pytest.approx(
        (1 / baseline.peak_tok_per_sec + 1 / quantized.peak_tok_per_sec) / 2
    )
    assert {op.weight_bpe for op in partial.ops} == {0.5, 2.0}
    assert {op.input_compute_bpe for op in partial.ops} == {0.5, 2.0}


def test_mixed_projection_compute_uses_each_projection_dtype():
    calculator = RooflineCalculator.from_model(moe_model())
    fp4 = get_layer_config("mxfp4")
    config = QConfig(global_quant_config=fp4, layer_quant_config={"*.down_proj": QLayerConfig()})
    scenario = RooflineScenario(batch_size=8192, isl=16, osl=4)
    score = calculator.score(config, scenario)
    assert all(op.mode == "mixed" for op in score.ops)
    # Two thirds of projection work is FP4, one third is native BF16.
    projection_flops = 2 * scenario.batch_size * (4 * 32 * 64) * 2 / 4
    per_block_compute = 2 * projection_flops / (5663e12) + projection_flops / (1686e12)
    per_block_compute += scenario.batch_size * 32 * (2 * 2 - 1) / (1686e12)
    assert score.compute_tok_per_sec == pytest.approx(scenario.batch_size / (2 * per_block_compute))


def test_packed_moe_rejects_unrealizable_per_expert_config():
    calculator = RooflineCalculator.from_model(moe_model(packed=True))
    config = QConfig(
        global_quant_config=QLayerConfig(),
        layer_quant_config={"layers.0.mlp.experts.0.gate_proj": get_layer_config("fp8")},
    )
    with pytest.raises(NotImplementedError, match="single expert"):
        calculator.resolve_config(config)


def test_original_prequantized_fp8_is_preserved_even_when_target_excludes_it():
    model = dense_model()
    model.config.data["quantization_config"] = {"quant_method": "fp8", "modules_to_not_convert": ["layers.0.mlp"]}
    calculator = RooflineCalculator.from_model(model)
    config = QConfig(global_quant_config=get_layer_config("mxfp4"), exclude=["layers.*"])
    result = calculator.calculate(config)
    assert {op.weight_bpe for op in result.baseline.ops} == {1.0, 2.0}
    assert {op.input_compute_bpe for op in result.baseline.ops} == {1.0, 2.0}
    assert result.theoretical_speedup == 1.0


@pytest.mark.parametrize(
    "block_size",
    [
        pytest.param(
            None,
            marks=pytest.mark.skipif(
                not is_transformers_version_higher_or_equal("5.0.0"),
                reason="transformers 4.x FP8Linear requires a block_size tuple",
            ),
        ),
        (128, 128),
    ],
)
def test_loaded_hf_fp8_scales_do_not_change_compute_precision(block_size):
    from transformers.integrations.finegrained_fp8 import FP8Linear

    model = nn.Module()
    model.config = ModelConfig(hidden_size=2048, num_hidden_layers=1, quantization_config={"quant_method": "fp8"})
    model.layers = nn.ModuleList([nn.Module()])
    model.layers[0].mlp = nn.Module()
    with torch.device("meta"):
        projection = FP8Linear(2048, 2048, block_size=block_size)
    model.layers[0].mlp.up_proj = projection.to_empty(device="cpu")
    calculator = RooflineCalculator.from_model(model)
    dtype = calculator.resolve_config(None).linear_ops[0].dtype
    assert dtype.weight_bpe > 1.0
    assert dtype.weight_compute_bpe == dtype.input_compute_bpe == 1.0
    result = calculator.calculate(
        QConfig(global_quant_config=get_layer_config("fp8")),
        scenario=RooflineScenario(batch_size=1, isl=8192, osl=8),
    )
    expected_compute = 3567e12 / (2 * 2048 * 2048)
    assert result.baseline.compute_tok_per_sec == pytest.approx(expected_compute)
    assert result.baseline.prefill_compute_tok_per_sec == pytest.approx(expected_compute)
    assert result.prefill_theoretical_speedup == pytest.approx(1.0)
    assert result.baseline.ops[0].mode == "W8A8"
    assert result.baseline.effective_weight_bytes == projection.weight.numel() + (
        projection.weight_scale_inv.numel() * projection.weight_scale_inv.element_size()
    )


def test_weight_only_quantization_keeps_native_activation_compute_precision():
    calculator = RooflineCalculator.from_model(dense_model())
    config = QConfig(global_quant_config=replace(get_layer_config("mxfp4"), input_tensors=None))
    scenario = RooflineScenario(batch_size=1, isl=8192, osl=8)
    result = calculator.calculate(config, scenario=scenario)
    assert all(op.weight_bpe == 0.5 and op.input_compute_bpe == 2.0 for op in result.quantized.ops)
    assert result.quantized.prefill_compute_tok_per_sec == result.baseline.prefill_compute_tok_per_sec


def test_quark_source_resolves_weight_activation_and_regex_exclusions_independently():
    model = dense_model()
    source = QConfig(
        global_quant_config=get_layer_config("mxfp4"),
        layer_quant_config={"layers.0.mlp.up_proj": get_layer_config("mxfp4_fp8")},
        exclude=[r"re:layers\.1\..*"],
    )
    model.config.data["quantization_config"] = {"quant_method": "quark", **source.to_dict()}
    calculator = RooflineCalculator.from_model(model)
    native = calculator.resolve_config(None)
    precisions = {
        name: (item.dtype.weight_bpe, item.dtype.input_compute_bpe, item.dtype.output_bpe)
        for item in native.linear_ops
        for name in item.op.module_names
    }
    assert precisions == {"layers.0.mlp.up_proj": (0.5, 1.0, 2.0), "layers.1.mlp.up_proj": (2.0, 2.0, 2.0)}
    excluded = calculator.calculate(QConfig(global_quant_config=get_layer_config("fp8"), exclude=["layers.*"]))
    assert excluded.theoretical_speedup == 1.0
    # Wider target weights retain the source payload and its dtype label.
    wider = calculator.resolve_config(QConfig(global_quant_config=get_layer_config("fp8")))
    first = next(item for item in wider.linear_ops if "layers.0.mlp.up_proj" in item.op.module_names)
    assert first.dtype.weight_bpe == 0.5
    assert first.dtype.weight_dtype == "fp4"
    assert first.dtype.input_compute_bpe == 1.0


@pytest.mark.parametrize("packed", [False, True])
def test_quark_mxfp4_source_is_retained_for_each_moe_block(packed):
    model = moe_model(packed=packed)
    source = QConfig(global_quant_config=get_layer_config("mxfp4"), exclude=[r"re:layers\.1\..*"])
    model.config.data["quantization_config"] = {"quant_method": "quark", **source.to_dict()}
    calculator = RooflineCalculator.from_model(model)
    resolved = calculator.resolve_config(None)
    assert [
        {(dtype.weight_bpe, dtype.input_compute_bpe) for _, dtype in op.projections} for op in resolved.moe_ops
    ] == [
        {(0.5, 0.5)},
        {(2.0, 2.0)},
    ]
    result = calculator.calculate(QConfig(global_quant_config=QLayerConfig(), exclude=["layers.*"]))
    assert result.theoretical_speedup == 1.0


def test_quark_source_distinguishes_packed_u8_weights_from_materialized_bf16():
    model = dense_model().to_empty(device="cpu")
    source = QConfig(global_quant_config=get_layer_config("mxfp4"))
    model.config.data["quantization_config"] = {"quant_method": "quark", **source.to_dict()}
    # A genuine packed source keeps two logical weights in each U8 container.
    # The other layer is already dequantized; stale config cannot make it W4A4.
    model.layers[0].mlp.up_proj.weight = nn.Parameter(torch.empty(64, 16, dtype=torch.uint8), requires_grad=False)
    calculator = RooflineCalculator.from_model(model)
    resolved = calculator.resolve_config(None)
    precisions = {
        name: (item.dtype.weight_bpe, item.dtype.input_compute_bpe)
        for item in resolved.linear_ops
        for name in item.op.module_names
    }
    assert precisions == {"layers.0.mlp.up_proj": (0.5, 0.5), "layers.1.mlp.up_proj": (2.0, 2.0)}


def test_quark_source_output_specs_are_retained_without_quantizing_other_layers():
    from quark.experimental.torch.mix_precision.utils import _get_fp8_output_spec

    model = gemma_attention_model()
    source = QConfig(
        global_quant_config=get_layer_config("mxfp4"),
        layer_quant_config={
            "layers.5.self_attn.k_proj": replace(get_layer_config("mxfp4"), output_tensors=_get_fp8_output_spec())
        },
    )
    model.config.data["quantization_config"] = {"quant_method": "quark", **source.to_dict()}
    calculator = RooflineCalculator.from_model(model)
    assert calculator.resolve_config(None).kv_payloads == ((1.0, 1.0), (2.0, 2.0))
    assert calculator.score(None, RooflineScenario(isl=32)).kv_bytes_per_token == 16 * (2 + 4)


def test_kv_cache_precision_is_resolved_per_attention_layer():
    from quark.experimental.torch.mix_precision.utils import _get_fp8_output_spec

    model = dense_model()
    model.config.data.update(num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    with torch.device("meta"):
        for layer in model.layers:
            layer.self_attn = nn.Module()
            layer.self_attn.k_proj = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
            layer.self_attn.v_proj = nn.Linear(32, 16, bias=False, dtype=torch.bfloat16)
    config = QConfig(
        global_quant_config=QLayerConfig(),
        kv_cache_quant_config={"layers.1.self_attn.*": QLayerConfig(output_tensors=_get_fp8_output_spec())},
    )
    calculator = RooflineCalculator.from_model(model)
    result = calculator.calculate(config)
    assert result.baseline.kv_bytes_per_token == 2 * 2 * 2 * 8 * 2
    assert result.quantized.kv_bytes_per_token == (2 + 1) * 2 * 2 * 8
    assert result.theoretical_speedup > 1.0


@pytest.mark.parametrize("projection_name", ["qkv_proj", "query_key_value"])
@pytest.mark.parametrize("excluded", [False, True])
def test_fused_qkv_output_precision_controls_both_cache_tensors(projection_name, excluded):
    from quark.experimental.torch.mix_precision.utils import _get_fp8_output_spec

    model = dense_model()
    model.config.data.update(num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    with torch.device("meta"):
        for layer in model.layers:
            layer.self_attn = nn.Module()
            setattr(layer.self_attn, projection_name, nn.Linear(32, 64, bias=False, dtype=torch.bfloat16))
    target = f"layers.1.self_attn.{projection_name}"
    config = QConfig(
        global_quant_config=QLayerConfig(),
        kv_cache_quant_config={f"*{projection_name}": QLayerConfig(output_tensors=_get_fp8_output_spec())},
        exclude=[target] if excluded else [],
    )
    # Last KV override restores native output for the other layer.
    config.kv_cache_quant_config[f"layers.0.self_attn.{projection_name}"] = QLayerConfig()
    calculator = RooflineCalculator.from_model(model)
    assert calculator.metadata.attention_kv_names == tuple(
        (f"layers.{index}.self_attn.{projection_name}",) * 2 for index in range(2)
    )
    assert calculator.resolve_config(config).kv_payloads == ((2.0, 2.0), (1.0, 1.0))
    result = calculator.calculate(config, scenario=RooflineScenario(batch_size=2, isl=32, osl=8))
    assert result.baseline.kv_bytes_per_token == 128
    assert result.quantized.kv_bytes_per_token == 96
    for field, tokens in (("ops", 2 * 36), ("prefill_ops", 32)):
        original = {op.name: op for op in getattr(result.baseline, field) if op.op_type == "sdpa"}
        quantized = {op.name: op for op in getattr(result.quantized, field) if op.op_type == "sdpa"}
        assert original["layers.0.self_attn"].bytes_moved == quantized["layers.0.self_attn"].bytes_moved
        assert original["layers.1.self_attn"].bytes_moved - quantized["layers.1.self_attn"].bytes_moved == tokens * 32


def test_phi3_standard_fp8_kv_config_uses_fused_projection():
    from transformers import Phi3Config, Phi3ForCausalLM

    from quark.torch.quantization.config.template import LLMTemplate

    with torch.device("meta"):
        model = Phi3ForCausalLM(
            Phi3Config(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=64,
                pad_token_id=0,
                eos_token_id=1,
            )
        ).to(dtype=torch.bfloat16)
    calculator = RooflineCalculator.from_model(model)
    config = LLMTemplate.get("phi3").get_config(scheme="fp8", kv_cache_scheme="fp8")
    result = calculator.calculate(config, scenario=RooflineScenario(batch_size=2, isl=32, osl=8))
    assert calculator.resolve_config(config).kv_payloads == ((1.0, 1.0), (1.0, 1.0))
    assert result.baseline.kv_bytes_per_token == 128
    assert result.quantized.kv_bytes_per_token == 64


def gemma_attention_model(*, shared_kv_projection=True):
    """A meta-only hybrid decoder with full attention at layers 5 and 11."""
    model = nn.Module()
    model.config = ModelConfig(
        num_hidden_layers=12,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_global_key_value_heads=1,
        global_head_dim=16,
        attention_k_eq_v=shared_kv_projection,
        layer_types=(["sliding_attention"] * 5 + ["full_attention"]) * 2,
    )
    with torch.device("meta"):
        model.layers = nn.ModuleList([nn.Module() for _ in range(12)])
        for index, layer in enumerate(model.layers):
            attention = layer.self_attn = nn.Module()
            attention.layer_idx = index
            attention.layer_type = model.config.data["layer_types"][index]
            attention.head_dim = 16 if attention.layer_type == "full_attention" else 8
            attention.use_alternative_attention = shared_kv_projection and attention.layer_type == "full_attention"
            kv_heads = 1 if attention.use_alternative_attention else 2
            attention.k_proj = nn.Linear(32, kv_heads * attention.head_dim, bias=False, dtype=torch.bfloat16)
            attention.v_proj = (
                None
                if attention.use_alternative_attention
                else nn.Linear(32, kv_heads * attention.head_dim, bias=False, dtype=torch.bfloat16)
            )
    return model


@pytest.mark.parametrize("shared_kv_projection", [False, True])
def test_gemma_full_attention_uses_global_geometry(shared_kv_projection):
    calculator = RooflineCalculator.from_model(gemma_attention_model(shared_kv_projection=shared_kv_projection))
    scenario = RooflineScenario(batch_size=2, isl=32, osl=8)
    baseline = calculator.score(None, scenario)
    kv_heads = 1 if shared_kv_projection else 2
    assert calculator.metadata.num_kv_heads == kv_heads
    assert calculator.metadata.head_dim == 16
    assert baseline.kv_bytes_per_token == 2 * kv_heads * 16 * (2 + 2)
    cores = [op for op in baseline.ops if op.op_type == "sdpa"]
    # Q read + K/V read + output write. Only full layers 5 and 11 execute
    # in the current attention-core model; sliding cores remain unmodeled.
    per_core_bytes = 2 * 4 * 16 * (2 + 2) + 2 * 36 * kv_heads * 16 * (2 + 2)
    assert sum(op.bytes_moved for op in cores) == 2 * per_core_bytes
    assert sum(op.flops for op in cores) == 2 * (2 * 4 * 2 * 36 * (16 + 16))
    assert [op.layer_index for op in calculator.metadata.attention_ops] == [5, 11]
    assert {op.name for op in cores} == {"layers.5.self_attn", "layers.11.self_attn"}
    assert all(op.qk_head_dim == op.v_head_dim == 16 for op in calculator.metadata.attention_ops)


@pytest.mark.parametrize("shared_kv_projection", [False, True])
@pytest.mark.parametrize("config_field", ["layer_quant_config", "kv_cache_quant_config"])
@pytest.mark.parametrize("layer_index", [0, 5, 11])
def test_gemma_kv_override_affects_only_its_full_attention_layer(shared_kv_projection, config_field, layer_index):
    from quark.experimental.torch.mix_precision.utils import _get_fp8_output_spec

    calculator = RooflineCalculator.from_model(gemma_attention_model(shared_kv_projection=shared_kv_projection))
    target = f"layers.{layer_index}.self_attn.k_proj"
    config = QConfig(
        global_quant_config=QLayerConfig(),
        **{config_field: {target: QLayerConfig(output_tensors=_get_fp8_output_spec())}},
    )
    scenario = RooflineScenario(batch_size=2, isl=32, osl=8)
    result = calculator.calculate(config.to_dict(), scenario=scenario)
    # With a shared K/V projection, its output specification feeds both
    # separately cached tensors. Otherwise only K changes precision.
    kv_heads = 1 if shared_kv_projection else 2
    saved_bytes = kv_heads * 16 * (2 if shared_kv_projection else 1) if layer_index in (5, 11) else 0
    assert result.baseline.kv_bytes_per_token - result.quantized.kv_bytes_per_token == saved_bytes
    for field, tokens in (("ops", 2 * 36), ("prefill_ops", 32)):
        original_cores = {op.name: op for op in getattr(result.baseline, field) if op.op_type == "sdpa"}
        quantized_cores = {op.name: op for op in getattr(result.quantized, field) if op.op_type == "sdpa"}
        assert original_cores.keys() == quantized_cores.keys() == {"layers.5.self_attn", "layers.11.self_attn"}
        for name, original in original_cores.items():
            expected_saving = tokens * saved_bytes if name == f"layers.{layer_index}.self_attn" else 0
            assert original.bytes_moved - quantized_cores[name].bytes_moved == expected_saving


@pytest.mark.parametrize("source_mode", ["native", "fp8", "quark"])
def test_model_path_loads_config_only_on_meta(tmp_path, source_mode):
    from transformers import LlamaConfig

    config = LlamaConfig(
        architectures=["LlamaForCausalLM"],
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        vocab_size=64,
        torch_dtype="bfloat16",
    )
    if source_mode == "fp8":
        config.quantization_config = {"quant_method": "fp8"}
    elif source_mode == "quark":
        config.quantization_config = {
            "quant_method": "quark",
            **QConfig(global_quant_config=get_layer_config("mxfp4"), exclude=["lm_head"]).to_dict(),
        }
    config.save_pretrained(tmp_path)  # No weights exist: from_pretrained would fail.
    result = calculate_roofline(
        str(tmp_path),
        {"global_quant_config": {}, "layer_quant_config": {}},
        scenario=RooflineScenario(batch_size=4, isl=32, osl=8),
    )
    assert result.theoretical_speedup == 1.0
    assert result.baseline.uses_op_model
    assert result.baseline.peak_tok_per_sec > 0
    expected_width = {"native": 2.0, "fp8": 1.0, "quark": 0.5}[source_mode]
    assert any(
        op.weight_bpe == op.input_compute_bpe == expected_width for op in result.baseline.ops if op.op_type == "gemm"
    )


@pytest.mark.parametrize("dependency", ["accelerate", "transformers"])
def test_model_skeleton_reports_missing_optional_dependency(monkeypatch, dependency):
    from quark.common.utils import import_utils
    from quark.experimental.torch.roofline import model as roofline_model

    monkeypatch.setattr(import_utils, f"is_{dependency}_available", lambda: False)
    module_name = "quark.experimental.torch.roofline._optional_dependency_test"
    spec = importlib.util.spec_from_file_location(module_name, roofline_model.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    assert not hasattr(module, "init_empty_weights" if dependency == "accelerate" else "AutoConfig")
    with pytest.raises(ImportError, match="requires accelerate and transformers"):
        module.load_model_skeleton("unused-model-path")


@pytest.mark.parametrize(
    "kwargs", [{"gpu_type": "unknown"}, {"batch_size": 0}, {"num_gpus": -1}, {"isl": float("nan")}, {"osl": True}]
)
def test_invalid_scenario_rejected(kwargs):
    with pytest.raises(ValueError):
        RooflineScenario(**kwargs)


def test_mode_dictionary_is_not_silently_treated_as_standard_config():
    with pytest.raises(ValueError, match="global_quant_config"):
        load_quant_config({"self_attn_mode": "fp8"})


def test_tensor_parallel_and_prefill_batch_are_explicit():
    calculator = RooflineCalculator.from_model(dense_model())
    scenario = RooflineScenario(batch_size=8, isl=64, osl=16)
    first = calculator.calculate(None, scenario=scenario)
    second = calculator.calculate(None, scenario=replace(scenario, num_gpus=2, prefill_batch_size=4))
    assert second.baseline.peak_tok_per_sec == pytest.approx(2 * first.baseline.peak_tok_per_sec)
    assert sum(op.flops for op in second.baseline.prefill_ops) == 4 * sum(op.flops for op in first.baseline.prefill_ops)
