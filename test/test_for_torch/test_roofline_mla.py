#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Compressed MLA accounting, TP placement and mixed-precision regression tests."""

from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from quark.experimental.torch.mix_precision.config import get_layer_config
from quark.experimental.torch.mix_precision.perf_roofline import compute_kv_bytes_per_token, compute_perf_score
from quark.experimental.torch.mix_precision.utils import _get_fp8_output_spec
from quark.experimental.torch.roofline import RooflineCalculator, RooflineScenario
from quark.experimental.torch.roofline.model import AttentionOpMeta
from quark.torch.quantization.config.config import QConfig, QLayerConfig


def mla_model(**overrides):
    cfg = {
        "model_type": "deepseek_v3",
        "hidden_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "q_lora_rank": 12,
        "kv_lora_rank": 8,
        "qk_nope_head_dim": 4,
        "qk_rope_head_dim": 2,
        "v_head_dim": 4,
        "dtype": "bfloat16",
        **overrides,
    }
    model = nn.Module()
    model.config = SimpleNamespace(**cfg, to_dict=lambda: dict(cfg))
    hidden, heads, latent = cfg["hidden_size"], cfg["num_attention_heads"], cfg["kv_lora_rank"]
    nope, rope, value = cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"], cfg["v_head_dim"]
    with torch.device("meta"):
        model.layers = nn.ModuleList([nn.Module() for _ in range(cfg["num_hidden_layers"])])
        for layer in model.layers:
            attention = layer.self_attn = nn.Module()
            shapes = {
                "kv_a_proj_with_mqa": (hidden, latent + rope),
                "kv_b_proj": (latent, heads * (nope + value)),
                "o_proj": (heads * value, hidden),
            }
            if cfg["q_lora_rank"]:
                shapes.update(
                    q_a_proj=(hidden, cfg["q_lora_rank"]), q_b_proj=(cfg["q_lora_rank"], heads * (nope + rope))
                )
            else:
                shapes["q_proj"] = (hidden, heads * (nope + rope))
            for name, (k, n) in shapes.items():
                setattr(attention, name, nn.Linear(k, n, bias=False, dtype=torch.bfloat16))
    return model


@pytest.mark.parametrize("q_rank", [None, 12])
@pytest.mark.parametrize("tp", [1, 2, 4])
def test_mla_cache_is_replicated_while_heads_are_sharded(q_rank, tp):
    calculator = RooflineCalculator.from_model(mla_model(q_lora_rank=q_rank))
    scenario = RooflineScenario(batch_size=3, num_gpus=tp, isl=32, osl=8)
    score = calculator.score(None, scenario)
    cores = [op for op in score.ops if op.op_type == "mla_decode"]
    assert len(cores) == 2
    assert score.kv_bytes_per_token == 2 * (8 + 2) * 2
    local_heads = 4 // tp
    for core in cores:
        assert core.tp_layout == "replicated_cache"
        assert core.flops / tp == 2 * 3 * local_heads * 36 * (8 + 2 + 8)
        assert core.bytes_moved / tp == 3 * 36 * (8 + 2) * 2 + 3 * local_heads * (8 + 2 + 8) * 2
        assert core.time_s == pytest.approx((core.bytes_moved / tp) / 8e12)
    writes = [op for op in score.ops if op.op_type == "mla_cache_write"]
    assert sum(op.bytes_moved for op in writes) / tp == 2 * 3 * (8 + 2) * 2
    assert len([op for op in score.ops if op.op_type == "mla_bmm"]) == 4
    assert not any("kv_b_proj" in op.name or op.op_type == "sdpa" for op in score.ops)
    names = {op.name.rsplit(".", 1)[-1] for op in score.ops if op.op_type == "gemm"}
    assert names == (
        {"fused_qkv_a_proj", "q_b_proj", "o_proj"} if q_rank else {"kv_a_proj_with_mqa", "q_proj", "o_proj"}
    )
    # Aggregate diagnostic must use the replicated cache too.
    group_bytes = score.effective_weight_bytes / 3 + score.kv_bytes_per_token * tp * 36
    assert score.aggregate_memory_tok_per_sec == pytest.approx(8e12 * tp / group_bytes)


def test_projection_placement_includes_replicated_activation_traffic():
    calculator = RooflineCalculator.from_model(mla_model(num_hidden_layers=1))
    scores = [calculator.score(None, RooflineScenario(num_gpus=tp, batch_size=3, isl=32)) for tp in (1, 4)]
    one, four = ({op.name.rsplit(".", 1)[-1]: op for op in score.ops} for score in scores)
    fused = four["fused_qkv_a_proj"]
    assert fused.flops / 4 == one["fused_qkv_a_proj"].flops
    assert fused.bytes_moved / 4 == 3 * 32 * 2 + 32 * (12 + 8 + 2) * 2 + 3 * (12 + 8 + 2) * 2
    assert fused.time_s == one["fused_qkv_a_proj"].time_s
    assert four["q_b_proj"].bytes_moved / 4 == 3 * 12 * 2 + 12 * 6 * 2 + 3 * 6 * 2
    assert four["o_proj"].bytes_moved / 4 == 3 * 4 * 2 + 4 * 32 * 2 + 3 * 32 * 2
    assert four["q_b_proj"].flops == one["q_b_proj"].flops


@pytest.mark.parametrize("isl", [1, 32])
def test_prefill_keeps_expanded_core_and_kv_b_even_for_one_token(isl):
    calculator = RooflineCalculator.from_model(mla_model())
    score = calculator.score(None, RooflineScenario(num_gpus=2, batch_size=3, prefill_batch_size=2, isl=isl, osl=1))
    assert len([op for op in score.prefill_ops if op.name.endswith(".kv_b_proj")]) == 2
    assert len([op for op in score.prefill_ops if op.op_type == "sdpa"]) == 2
    assert not any(op.op_type in {"mla_bmm", "mla_decode"} for op in score.prefill_ops)
    writes = [op for op in score.prefill_ops if op.op_type == "mla_cache_write"]
    assert sum(op.bytes_moved for op in writes) / 2 == 2 * 2 * isl * (8 + 2) * 2
    assert len([op for op in score.ops if op.op_type == "mla_decode"]) == 2


def test_kv_b_quantization_changes_prefill_but_not_native_decode_bmms_or_cache():
    calculator = RooflineCalculator.from_model(mla_model())
    config = QConfig(
        global_quant_config=QLayerConfig(),
        layer_quant_config={"*.kv_b_proj": replace(get_layer_config("mxfp4"), output_tensors=_get_fp8_output_spec())},
    )
    result = calculator.calculate(config, scenario=RooflineScenario(batch_size=2, isl=32, osl=8))
    assert result.baseline.ops == result.quantized.ops
    assert result.baseline.kv_bytes_per_token == result.quantized.kv_bytes_per_token
    assert result.baseline.effective_weight_bytes == result.quantized.effective_weight_bytes
    assert result.prefill_theoretical_speedup > 1


def test_cache_precision_comes_from_latent_projection_per_layer():
    calculator = RooflineCalculator.from_model(mla_model())
    config = QConfig(
        global_quant_config=get_layer_config("mxfp4"),
        kv_cache_quant_config={
            "layers.1.self_attn.kv_a_proj_with_mqa": QLayerConfig(output_tensors=_get_fp8_output_spec())
        },
    )
    result = calculator.calculate(config, scenario=RooflineScenario(num_gpus=2, batch_size=3, isl=32, osl=8))
    assert result.baseline.kv_bytes_per_token == 40
    assert result.quantized.kv_bytes_per_token == 30
    before = {op.name: op for op in result.baseline.ops if op.op_type == "mla_decode"}
    after = {op.name: op for op in result.quantized.ops if op.op_type == "mla_decode"}
    assert before["layers.0.self_attn"].time_s == after["layers.0.self_attn"].time_s
    assert before["layers.0.self_attn"].bytes_moved == after["layers.0.self_attn"].bytes_moved
    assert before["layers.1.self_attn"].bytes_moved - after["layers.1.self_attn"].bytes_moved == 2 * 3 * 36 * 10
    # Compressed FP8 storage does not change the native expanded prefill core.
    assert [op.time_s for op in result.baseline.prefill_ops if op.op_type == "sdpa"] == [
        op.time_s for op in result.quantized.prefill_ops if op.op_type == "sdpa"
    ]


def test_layer_overrides_and_exclusions_prevent_incompatible_a_fusion():
    calculator = RooflineCalculator.from_model(mla_model())
    config = QConfig(
        global_quant_config=get_layer_config("mxfp4"),
        layer_quant_config={"layers.0.self_attn.q_a_proj": get_layer_config("fp8")},
        exclude=["layers.1.self_attn.kv_a_proj_with_mqa"],
    )
    score = calculator.score(config, RooflineScenario(num_gpus=2, batch_size=3, isl=32))
    ops = {op.name: op for op in score.ops}
    assert not any("fused_qkv_a_proj" in name for name in ops)
    assert ops["layers.0.self_attn.q_a_proj"].weight_bpe == 1
    assert ops["layers.0.self_attn.kv_a_proj_with_mqa"].weight_bpe == 0.5
    assert ops["layers.1.self_attn.q_a_proj"].weight_bpe == 0.5
    assert ops["layers.1.self_attn.kv_a_proj_with_mqa"].weight_bpe == 2
    assert all(op.weight_bpe == op.input_compute_bpe == 2 for op in ops.values() if op.op_type == "mla_bmm")


def test_equal_payload_widths_do_not_fuse_different_quantization_schemes():
    calculator = RooflineCalculator.from_model(mla_model())
    config = QConfig(
        global_quant_config=get_layer_config("ptpc_fp8"),
        layer_quant_config={"layers.0.self_attn.q_a_proj": get_layer_config("fp8")},
    )
    score = calculator.score(config, RooflineScenario(isl=32))
    names = {op.name for op in score.ops}
    assert "layers.0.self_attn.fused_qkv_a_proj" not in names
    assert "layers.0.self_attn.q_a_proj" in names
    assert "layers.1.self_attn.fused_qkv_a_proj" in names


@pytest.mark.parametrize("source_mode", ["native", "fp8", "quark"])
def test_native_exclusion_does_not_disable_a_projection_fusion(source_mode):
    source = {}
    if source_mode == "fp8":
        source = {"quant_method": "fp8"}
    elif source_mode == "quark":
        source = {"quant_method": "quark", **QConfig(global_quant_config=get_layer_config("mxfp4")).to_dict()}
    calculator = RooflineCalculator.from_model(mla_model(quantization_config=source))
    config = QConfig(global_quant_config=QLayerConfig(), exclude=["*.q_a_proj"])
    result = calculator.calculate(config, scenario=RooflineScenario(num_gpus=2, batch_size=3, isl=32))
    assert result.baseline.ops == result.quantized.ops
    assert result.theoretical_speedup == result.prefill_theoretical_speedup == 1.0
    assert len(calculator.resolve_config(config).mla_fused_a) == 2


def test_native_quark_configs_with_different_schemes_do_not_fuse_a_projections():
    source = QConfig(
        global_quant_config=get_layer_config("ptpc_fp8"),
        layer_quant_config={"layers.0.self_attn.q_a_proj": get_layer_config("fp8")},
    )
    calculator = RooflineCalculator.from_model(
        mla_model(quantization_config={"quant_method": "quark", **source.to_dict()})
    )
    assert calculator.resolve_config(None).mla_fused_a == ("layers.1.self_attn",)


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_runtime_fp8_cache_preserves_projection_fusion_and_compute(tp):
    calculator = RooflineCalculator.from_model(mla_model())
    config = QConfig(global_quant_config=get_layer_config("mxfp4"))
    scenario = RooflineScenario(num_gpus=tp, batch_size=3, isl=32, osl=8, kv_cache_dtype="auto")
    native = calculator.score(config, scenario)
    fp8 = calculator.score(config, replace(scenario, kv_cache_dtype="fp8"))
    assert native.kv_bytes_per_token == 2 * fp8.kv_bytes_per_token == 40
    assert native.effective_weight_bytes == fp8.effective_weight_bytes
    assert [replace(op, pct_time=0) for op in native.ops if op.op_type in ("gemm", "mla_bmm")] == [
        replace(op, pct_time=0) for op in fp8.ops if op.op_type in ("gemm", "mla_bmm")
    ]
    for before, after in zip(
        (op for op in native.ops if op.op_type == "mla_decode"),
        (op for op in fp8.ops if op.op_type == "mla_decode"),
        strict=True,
    ):
        assert before.bytes_moved - after.bytes_moved == tp * 3 * 36 * 10
        assert before.flops == after.flops
    assert fp8.peak_tok_per_sec > native.peak_tok_per_sec


def test_runtime_cache_override_rejects_unmodeled_cache_formats():
    with pytest.raises(ValueError, match="runtime KV cache dtype"):
        RooflineScenario(kv_cache_dtype="fp8_ds_mla")


def test_replacement_retains_unrelated_members_of_a_shape_group():
    model = mla_model()
    with torch.device("meta"):
        model.layers[0].self_attn.extra_proj = nn.Linear(8, 32, bias=False, dtype=torch.bfloat16)
    calculator = RooflineCalculator.from_model(model)
    # Force a mixed group even if extraction currently separates leaf names.
    meta = calculator.metadata
    group = [op for op in meta.linear_ops if op.in_features == 8 and op.out_features == 32]
    merged = replace(
        group[0], repeat=sum(op.repeat for op in group), module_names=tuple(n for op in group for n in op.module_names)
    )
    meta = replace(meta, linear_ops=tuple(op for op in meta.linear_ops if op not in group) + (merged,))
    score = RooflineCalculator(meta).score(None, RooflineScenario(batch_size=3, isl=32))
    ordinary = [op for op in score.ops if op.op_type == "gemm" and op.tp_layout == "ideal_sharded"]
    assert len(ordinary) == 1
    assert ordinary[0].flops == 2 * 3 * 8 * 32


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_type": "kimi_k2"},
        {"model_type": "deepseek_v4"},
        {"model_type": "glm_moe_dsa"},
        {"index_topk": 2},
        {"layer_types": ["deepseek_sparse_attention", "deepseek_sparse_attention"]},
    ],
)
def test_unrelated_or_sparse_attention_does_not_select_dense_mla(overrides):
    calculator = RooflineCalculator.from_model(mla_model(**overrides))
    score = calculator.score(None, RooflineScenario(isl=32))
    assert not any(op.kv_lora_rank for op in calculator.metadata.attention_ops)
    assert not any(op.op_type.startswith("mla_") for op in score.ops)


def test_mla_requires_matching_projection_geometry():
    model = mla_model()
    with torch.device("meta"):
        model.layers[1].self_attn.kv_b_proj = nn.Linear(8, 16, bias=False)
    meta = RooflineCalculator.from_model(model).metadata
    assert [op.kv_lora_rank for op in meta.attention_ops] == [8, 0]


@pytest.mark.parametrize("kv_mode", ["native", "fp8"])
def test_legacy_mix_precision_uses_same_mla_accounting(kv_mode):
    calculator = RooflineCalculator.from_model(mla_model())
    config = QConfig(global_quant_config=get_layer_config("mxfp4"))
    if kv_mode == "fp8":
        config.kv_cache_quant_config = {
            "*.kv_a_proj_with_mqa": replace(get_layer_config("mxfp4"), output_tensors=_get_fp8_output_spec())
        }
    scenario = RooflineScenario(num_gpus=2, batch_size=3, isl=32, osl=8)
    shared = calculator.score(config, scenario)
    legacy = compute_perf_score(
        calculator.metadata,
        {"self_attn_mode": "mxfp4", "kv_cache_mode": kv_mode},
        gpu_type="mi355x",
        num_gpus=2,
        batch=3,
        isl=32,
        osl=8,
        include_prefill=True,
    )
    assert legacy.uses_op_model
    for field in (
        "peak_tok_per_sec",
        "prefill_tok_per_sec",
        "effective_weight_bytes",
        "kv_bytes_per_token",
        "aggregate_memory_tok_per_sec",
    ):
        assert getattr(legacy, field) == pytest.approx(getattr(shared, field))
    assert compute_kv_bytes_per_token(calculator.metadata, kv_mode) == shared.kv_bytes_per_token
    assert all(op.mode == "native" for op in legacy.ops if op.op_type.startswith("mla_"))


def test_invalid_tp_or_incomplete_mla_metadata_does_not_fall_back():
    calculator = RooflineCalculator.from_model(mla_model())
    with pytest.raises(ValueError, match="divisible"):
        calculator.score(None, RooflineScenario(num_gpus=3))
    with pytest.raises(ValueError, match="divisible"):
        compute_perf_score(calculator.metadata, {}, gpu_type="mi355x", num_gpus=3)
    with pytest.raises(ValueError, match="missing projection"):
        RooflineCalculator(replace(calculator.metadata, linear_ops=())).score(None, RooflineScenario())


def test_mix_precision_batch_scoring_reaches_compressed_mla():
    from quark.experimental.torch.mix_precision.config import ConfigEvalResult
    from quark.experimental.torch.mix_precision.run_helpers import _compute_roofline_tps_by_batch

    candidate = ConfigEvalResult({"self_attn_mode": "mxfp4"}, {}, {}, True, 1)
    details, prefill = {}, {}
    result = _compute_roofline_tps_by_batch(
        [candidate],
        model_path=None,
        model=mla_model(),
        gpu_type="mi355x",
        num_gpus=2,
        batch_sizes=(1, 3),
        isl=32,
        osl=8,
        score_details=details,
        prefill_scores=prefill,
    )
    assert set(result) == {0, 1}
    for rank in (0, 1):
        assert set(result[rank]) == {1, 3}
        for batch in (1, 3):
            score = details[rank, batch]
            assert score.uses_op_model
            assert len([op for op in score.ops if op.op_type == "mla_decode"]) == 2
            assert not any("kv_b_proj" in op.name for op in score.ops)
        assert len([op for op in prefill[rank].prefill_ops if op.op_type == "sdpa"]) == 2
    assert result[1][3] > result[0][3]


def test_mix_precision_rejects_uncalibrated_mla_fp8_kv_instead_of_scoring_native():
    from quark.experimental.torch.mix_precision.config import ConfigEvalResult
    from quark.experimental.torch.mix_precision.run_helpers import _compute_roofline_tps_by_batch
    from quark.experimental.torch.mix_precision.utils import create_qconfig_from_quant_config

    model = mla_model()
    native = {"self_attn_mode": "mxfp4", "kv_cache_mode": "native"}
    fp8 = {**native, "kv_cache_mode": "fp8"}
    assert not create_qconfig_from_quant_config(model, native).kv_cache_quant_config
    with pytest.raises(NotImplementedError, match="MLA FP8 KV-cache calibration/export"):
        create_qconfig_from_quant_config(model, fp8)
    candidates = [ConfigEvalResult(config, {}, {}, True, rank) for rank, config in enumerate((native, fp8), 1)]
    with pytest.raises(NotImplementedError, match="MLA FP8 KV-cache calibration/export"):
        _compute_roofline_tps_by_batch(
            candidates, model_path=None, model=model, gpu_type="mi355x", num_gpus=2, batch_sizes=(3,), isl=32, osl=8
        )


@pytest.mark.parametrize("mla", [False, True])
def test_search_filters_unsupported_mla_cache_before_candidate_evaluation(monkeypatch, tmp_path, caplog, mla):
    from quark.experimental.torch.mix_precision import MixPrecisionConfig
    from quark.experimental.torch.mix_precision import quantizer as quantizer_module
    from quark.experimental.torch.mix_precision.searcher import ConfigSearcher

    model = mla_model()
    if not mla:
        for layer in model.layers:
            del layer.self_attn.kv_a_proj_with_mqa
    quantizer = quantizer_module.MixPrecisionQuantizer(
        MixPrecisionConfig(hardware="mi355", search_modes=["native", "mxfp4"], kv_cache_quant=True)
    )
    monkeypatch.setattr(quantizer, "_load_search_model", lambda _path: model)
    monkeypatch.setattr(quantizer, "prepare_export", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(quantizer_module, "_preprocess_qconfig_model", lambda _model: None)
    candidates = []

    class SearchSpaceInspected(Exception):
        pass

    def inspect_candidates(**kwargs):
        candidates.extend(ConfigSearcher(**kwargs).generate_sorted_configs())
        raise SearchSpaceInspected

    monkeypatch.setattr(quantizer_module, "ConfigSearcher", inspect_candidates)
    with pytest.raises(SearchSpaceInspected):
        quantizer.search(str(tmp_path))
    assert candidates
    assert {config["kv_cache_mode"] for config in candidates} == ({"native"} if mla else {"native", "fp8"})
    assert ("MLA FP8 KV-cache calibration/export" in caplog.text) == mla
    assert quantizer.config.kv_cache_quant is True


def test_attention_metadata_retains_old_constructor_and_json_defaults():
    old = AttentionOpMeta("self_attn", 0, 4, 4, 6, 4)
    assert old.kv_lora_rank == 0
    assert old.cache_bytes_per_token(2, 2) == 80
    original = RooflineCalculator.from_model(mla_model()).metadata.attention_ops[0]
    assert AttentionOpMeta(**asdict(original)) == original


def test_deepseek_r1_reference_cache_volume_and_core_time():
    calculator = RooflineCalculator.from_model(
        mla_model(
            hidden_size=7168,
            num_hidden_layers=61,
            num_attention_heads=128,
            q_lora_rank=1536,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
        )
    )
    score = calculator.score(None, RooflineScenario(num_gpus=8, batch_size=128, isl=8192, osl=1024))
    cores = [op for op in score.ops if op.op_type == "mla_decode"]
    assert score.kv_bytes_per_token * 128 * 8704 == 78_290_878_464
    assert sum(op.bytes_moved for op in cores) / 8 == 78_562_721_792
    assert sum(op.flops for op in cores) / 8 == 2_366_124_326_912
    assert sum(op.time_s for op in cores) * 1000 == pytest.approx(9.820340224)


def test_absorbed_attention_is_numerically_equivalent_with_original_scale():
    generator = torch.Generator().manual_seed(23)

    def tensor(*shape):
        return torch.randn(shape, generator=generator, dtype=torch.float64)

    # L=8, P=4, R=2, V=4; CPU tensors verify both absorption identities.
    cache, rope_keys = tensor(3, 7, 8), tensor(3, 7, 2)
    uk, uv = tensor(4, 8, 4), tensor(4, 8, 4)
    query, query_rope = tensor(3, 4, 4), tensor(3, 4, 2)
    keys, values = torch.einsum("bsl,hlp->bhsp", cache, uk), torch.einsum("bsl,hlv->bhsv", cache, uv)
    rope_scores = torch.einsum("bhr,bsr->bhs", query_rope, rope_keys)
    scale = 1.17 / (4 + 2) ** 0.5
    expanded_scores = (torch.einsum("bhp,bhsp->bhs", query, keys) + rope_scores) * scale
    latent_query = torch.einsum("bhp,hlp->bhl", query, uk)
    latent_scores = (torch.einsum("bhl,bsl->bhs", latent_query, cache) + rope_scores) * scale
    expanded_output = torch.einsum("bhs,bhsv->bhv", expanded_scores.softmax(-1), values)
    latent_output = torch.einsum("bhs,bsl->bhl", latent_scores.softmax(-1), cache)
    absorbed_output = torch.einsum("bhl,hlv->bhv", latent_output, uv)
    torch.testing.assert_close(expanded_scores, latent_scores)
    torch.testing.assert_close(expanded_output, absorbed_output)
