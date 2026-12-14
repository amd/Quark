#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Profile-guided estimates retain measured fixed work and native identity."""

import json
from dataclasses import asdict, replace

import pytest

from quark.experimental.torch.mix_precision.config import MixPrecisionConfig, get_layer_config
from quark.experimental.torch.roofline import RooflineScenario
from quark.experimental.torch.roofline.operators import OpDtypeInfo
from quark.experimental.torch.roofline.profile import PerformanceProfile, ProfileGemm, model_fingerprint
from quark.experimental.torch.roofline.profile_guided import predict_profile_roofline
from quark.experimental.torch.roofline.trace import profile_from_trace
from quark.torch.quantization.config.config import QConfig, QLayerConfig

# Runtime identity of the default MI355X target; ROCm may report an empty name.
MI355X_DEVICE = {"device_name": "", "device_arch": "gfx950:sramecc+:xnack-"}
VLLM_WORKER = "vllm.v1.worker.gpu_worker:Worker"
VLLM_ENGINE_ARGS = "vllm:EngineArgs"


def require_vllm(*interfaces):
    """Skip unless a real vLLM provides every ``module[:attribute]`` interface.

    ``integrations/conftest.py`` installs a partial vLLM stub into ``sys.modules``
    when vLLM is absent, so ``pytest.importorskip("vllm")`` alone is insufficient.
    """
    vllm = pytest.importorskip("vllm")
    if getattr(vllm, "_quark_test_vllm_stub", False):
        pytest.skip("requires a real vLLM installation; the integration test stub is active")
    for interface in interfaces:
        module_name, _, attribute = interface.partition(":")
        module = pytest.importorskip(module_name)
        if attribute and not hasattr(module, attribute):
            pytest.skip(f"installed vLLM does not provide {interface}")


def baseline(**kwargs):
    gemm = ProfileGemm(
        "qkv",
        ("model.layers.0.q_proj",),
        OpDtypeInfo(2, 2, 2, 2, "bf16", "bf16", "bf16", 2),
        0.02,
        1e9,
        1024,
        1024,
        1024,
        1,
        (32, 32, 32),
    )
    return PerformanceProfile(
        RooflineScenario(batch_size=1, isl=1024, osl=1024, include_prefill=False),
        "checkpoint",
        {"framework": "vllm", **MI355X_DEVICE},
        "decode",
        0.1,
        1,
        (gemm,),
        **kwargs,
    )


def test_native_identity_and_three_times():
    profile = baseline()
    result = predict_profile_roofline(profile)
    assert result.predicted_speedup == pytest.approx(1)
    assert result.predicted_time_s == pytest.approx(0.1)
    assert result.fixed_time_s == pytest.approx(0.08)
    assert result.gemms[0].native_roofline_time_s == result.gemms[0].target_roofline_time_s
    assert result.gemms[0].measured_native_time_s == 0.02
    assert not result.gemms[0].is_quantized
    assert not result.gemms[0].target_compute_assumed
    assert result.quantized_gemm_time_s == 0
    assert result.non_quantized_gemm_time_s == pytest.approx(0.02)
    assert result.unchanged_time_s == pytest.approx(0.1)


@pytest.mark.parametrize("shared_mode", ["native", "mxfp4", "ptpc_fp8"])
def test_shared_expert_internal_projections_and_output_gate_have_separate_time_categories(shared_mode):
    from types import SimpleNamespace

    import torch.nn as nn

    from quark.experimental.torch.mix_precision.utils import create_qconfig_from_quant_config

    model = nn.Module()
    model.config = SimpleNamespace(model_type="qwen3_5_moe")
    model.mlp = nn.Module()
    model.mlp.experts = nn.ModuleList([nn.Linear(4, 4, bias=False, device="meta")])
    model.mlp.shared_expert = nn.Module()
    model.mlp.shared_expert.gate_proj = nn.Linear(4, 8, bias=False, device="meta")
    model.mlp.shared_expert.up_proj = nn.Linear(4, 8, bias=False, device="meta")
    model.mlp.shared_expert.down_proj = nn.Linear(8, 4, bias=False, device="meta")
    model.mlp.shared_expert_gate = nn.Linear(4, 1, bias=False, device="meta")
    source = baseline()

    def region(name, targets, n, k, measured):
        return ProfileGemm(
            name,
            targets,
            source.gemms[0].source_dtype,
            measured,
            2 * n * k,
            n * k,
            k,
            n,
            1,
            (1, n, k),
        )

    profile = replace(
        source,
        gemms=(
            region(
                "mlp.shared_expert.gate_up_proj",
                ("mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"),
                16,
                4,
                0.01,
            ),
            region("mlp.shared_expert.down_proj", ("mlp.shared_expert.down_proj",), 4, 8, 0.02),
            region("mlp.shared_expert_gate", ("mlp.shared_expert_gate",), 1, 4, 0.005),
        ),
    )
    original_id = profile.artifact_id
    qconfig = create_qconfig_from_quant_config(
        model,
        {"routed_moe_mode": "mxfp4" if shared_mode == "native" else shared_mode, "shared_expert_mode": shared_mode},
    )
    result = predict_profile_roofline(profile, qconfig)
    gate_up, down, output_gate = result.gemms
    assert gate_up.is_quantized is (shared_mode != "native")
    assert down.is_quantized is (shared_mode != "native")
    assert not output_gate.is_quantized
    assert output_gate.predicted_time_s == pytest.approx(0.005)
    assert output_gate.target_roofline_time_s == output_gate.native_roofline_time_s
    expected_quantized = 0 if shared_mode == "native" else 0.03
    detail = result.to_dict()
    assert detail["quantized_gemm_time_s"] == pytest.approx(expected_quantized)
    assert detail["non_quantized_gemm_time_s"] == pytest.approx(0.035 - expected_quantized)
    assert detail["unchanged_time_s"] == pytest.approx(0.1 - expected_quantized)
    assert result.predicted_time_s == pytest.approx(
        result.unchanged_time_s + sum(row.predicted_time_s for row in result.gemms if row.is_quantized)
    )
    # Classification must neither remove measured evidence nor alter its identity.
    assert len(detail["gemms"]) == 3
    assert profile.artifact_id == original_id


def test_measured_mla_cost_is_fixed_and_gemm_scales_only():
    profile = baseline()
    result = predict_profile_roofline(profile, QConfig(global_quant_config=get_layer_config("ptpc_fp8")))
    expected = 0.08 + 0.02 * (1686 / 3567)
    assert result.predicted_time_s == pytest.approx(expected)
    assert result.predicted_speedup == pytest.approx(0.1 / expected)
    assert 1 < result.predicted_speedup < 1.25
    assert result.gemms[0].predicted_time_s == pytest.approx(0.02 * 1686 / 3567)
    assert result.gemms[0].target_compute_assumed


def test_added_cost_and_exclusions():
    profile = baseline()
    excluded = QConfig(global_quant_config=get_layer_config("mxfp4"), exclude=["model.layers.0.q_proj"])
    assert predict_profile_roofline(profile, excluded).predicted_speedup == pytest.approx(1)
    assert predict_profile_roofline(
        profile, excluded, added_quantization_time_s=0.01
    ).predicted_time_s == pytest.approx(0.11)
    with pytest.raises(ValueError):
        predict_profile_roofline(profile, added_quantization_time_s=-1)


def test_fused_members_cannot_be_split():
    profile = baseline()
    profile = replace(profile, gemms=(replace(profile.gemms[0], module_names=("q_proj", "k_proj")),))
    config = QConfig(global_quant_config=get_layer_config("mxfp4"), exclude=["k_proj"])
    with pytest.raises(ValueError, match="fused"):
        predict_profile_roofline(profile, config)
    # Equal bit widths are insufficient: these schemes use different scales
    # and cannot share one runtime fused linear implementation.
    config = QConfig(
        global_quant_config=get_layer_config("fp8"),
        layer_quant_config={"q_proj": get_layer_config("ptpc_fp8")},
    )
    with pytest.raises(ValueError, match="fused"):
        predict_profile_roofline(profile, config)


def test_prequantized_source_native_is_preserved():
    profile = baseline()
    source = OpDtypeInfo(0.5, 2, 0.5, 2, "nvfp4", "nvfp4", "bf16", 0.5)
    profile = replace(profile, gemms=(replace(profile.gemms[0], source_dtype=source),))
    original = predict_profile_roofline(profile)
    assert original.predicted_speedup == pytest.approx(1)
    assert not original.gemms[0].is_quantized
    result = predict_profile_roofline(profile, QConfig(global_quant_config=get_layer_config("mxfp4")))
    assert result.predicted_speedup == pytest.approx(1)
    assert result.gemms[0].is_quantized
    assert result.quantized_gemm_time_s == pytest.approx(0.02)


def test_profile_integrity_and_compatibility(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    profile = replace(baseline(), model_fingerprint=model_fingerprint(str(tmp_path)))
    path = tmp_path / "profile.json"
    profile.save(path)
    restored = PerformanceProfile.load(path)
    assert restored == profile
    restored.validate_compatibility(str(tmp_path), profile.scenario)
    with pytest.raises(ValueError, match="runtime"):
        restored.validate_compatibility(str(tmp_path), profile.scenario, runtime={"framework": "different"})
    with pytest.raises(ValueError, match="workload"):
        restored.validate_compatibility(str(tmp_path), replace(profile.scenario, batch_size=64))
    (tmp_path / "config.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="checkpoint"):
        restored.validate_compatibility(str(tmp_path), profile.scenario)
    data = json.loads(path.read_text())
    data["total_time_s"] = 0.2
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="integrity"):
        PerformanceProfile.load(path)


def test_overlap_invalid_values_and_mode_validation():
    with pytest.raises(ValueError, match="exceed"):
        replace(baseline(), total_time_s=0.01)
    with pytest.raises(ValueError):
        replace(baseline(), total_time_s=float("nan"))
    assert MixPrecisionConfig().roofline_method == "op_roofline"
    assert MixPrecisionConfig(roofline_method="profile_roofline").roofline_method == "profile_roofline"
    with pytest.raises(ValueError):
        MixPrecisionConfig(roofline_method="typo")
    with pytest.raises(ValueError, match="KV|kv"):
        MixPrecisionConfig(roofline_method="profile_roofline", kv_cache_quant=True)
    config = QConfig(global_quant_config=QLayerConfig(), kv_cache_quant_config={"*k_proj": get_layer_config("fp8")})
    with pytest.raises(ValueError, match="KV"):
        predict_profile_roofline(baseline(), config)


def test_profile_roofline_rejects_other_deployment_frameworks():
    from quark.experimental.torch.quant_perf.session.spec import Spec

    with pytest.raises(ValueError, match="requires the vllm inference framework"):
        Spec(
            model_dir="/model",
            base_model="/model",
            framework="atom",
            gpu_type="mi355x",
            gpu_arch="MI355X",
            isl=1024,
            osl=1024,
            quant_strategy=None,
            roofline_method="profile_roofline",
            kv_cache_precision_candidates=["native"],
        )


@pytest.mark.parametrize("overlapping_copy", [False, True])
@pytest.mark.parametrize("gpu_only", [False, True])
@pytest.mark.parametrize(
    "gemm_kernel",
    [
        None,
        "_mxfp8_linear_kernel.kd",
        "gemm1_a16w4_port_test.kd",
        "gemm1_a16w4_port_mixed_test.kd",
        "aiter::fmoe_bf16_blockscaleFp8_g1u1_vs_silu_1tg_ps_32x256",
        "mfma_moe1_silu_mul_afp4_wfp4_bf16_t32x128x256",
    ],
)
def test_trace_keeps_mla_and_idle_time_and_counts_fused_gemm_once(tmp_path, overlapping_copy, gpu_only, gemm_kernel):
    moe = gemm_kernel is not None and not gemm_kernel.startswith("_mxfp8_linear")
    events = []
    source = baseline().gemms[0].source_dtype
    mixed_compute = gemm_kernel == "gemm1_a16w4_port_mixed_test.kd"
    a16w4 = gemm_kernel is not None and gemm_kernel.startswith("gemm1_a16w4")
    if a16w4:
        source = replace(source, weight_bpe=0.5, weight_compute_bpe=0.5, input_compute_bpe=0.5)
    from dataclasses import asdict

    region = dict(
        name="qkv_proj",
        module_names=["q_proj", "k_proj", "v_proj"],
        source_dtype=asdict(source),
        m=1,
        n=96,
        k=32,
        experts=1,
        topk=1,
        moe=bool(moe),
    )
    for step in range(6):
        cpu_start = step * 1000
        events += [
            {
                "name": "quark_roofline_step:" + json.dumps(dict(step=step, tokens=1, decode=True)),
                "cat": "user_annotation",
                "tid": 1,
                "ts": cpu_start,
                "dur": 100,
            },
            {
                "name": "quark_roofline_gemm:" + json.dumps(region),
                "cat": "user_annotation",
                "tid": 1,
                "ts": cpu_start + 1,
                "dur": 20,
            },
            {
                "name": "aiter::fused_moe" if moe else "aten::mm",
                "cat": "cpu_op",
                "tid": 1,
                "ts": cpu_start + 2,
                "dur": 5,
                "args": {"External id": step * 2},
            },
            {
                "name": "mla",
                "cat": "cpu_op",
                "tid": 1,
                "ts": cpu_start + 40,
                "dur": 5,
                "args": {"External id": step * 2 + 1},
            },
            {
                "name": gemm_kernel or "gemm",
                "cat": "kernel",
                "tid": 2,
                "ts": cpu_start + 101,
                "dur": 100,
                "args": {"External id": step * 2},
            },
            {
                "name": "aiter::opus_moe_sorting_entry" if moe else "mla_attention",
                "cat": "kernel",
                "tid": 2,
                "ts": cpu_start + 201,
                "dur": 700,
                "args": {"External id": step * 2 + 1},
            },
        ]
        if a16w4 or (gemm_kernel and gemm_kernel.startswith("mfma_moe1")):
            events[-2]["dur"] = 50
            events.append(
                {
                    "name": "gemm2_a16w4_port_test.kd"
                    if a16w4 and not mixed_compute
                    else "mfma_moe2_afp4_wfp4_bf16_cshuffle_t32x128x256",
                    "cat": "kernel",
                    "tid": 2,
                    "ts": cpu_start + 151,
                    "dur": 50,
                    "args": {"External id": step * 2},
                }
            )
        if overlapping_copy and (step == 2 or mixed_compute):
            events.append({"name": "Memcpy HtoD", "cat": "gpu_memcpy", "ts": cpu_start + 120, "dur": 30, "tid": 3})
    path = tmp_path / "trace.json"
    base_ns = 1_000_000_000
    if gpu_only:
        spans = []
        remaining = []
        for event in events:
            if event.get("cat") == "user_annotation":
                spans.append(
                    dict(
                        name=event["name"],
                        tid=event["tid"],
                        start_ns=base_ns + event["ts"] * 1000,
                        end_ns=base_ns + (event["ts"] + event["dur"]) * 1000,
                    )
                )
            else:
                if event.get("cat") == "cpu_op":
                    event["cat"] = "cuda_runtime"
                    event["name"] = "hipLaunchKernel"
                if "External id" in event.get("args", {}):
                    event["args"]["correlation"] = event["args"]["External id"]
                remaining.append(event)
        (tmp_path / "rank0.annotations.json").write_text(json.dumps(spans))
        events = remaining
    path.write_text(json.dumps({"traceEvents": events, "baseTimeNanoseconds": base_ns}))
    if mixed_compute:
        with pytest.raises(ValueError, match="no mapped GEMMs"):
            profile_from_trace(
                path, scenario=baseline().scenario, checkpoint_fingerprint="test", runtime={"framework": "vllm"}
            )
        return
    profile = profile_from_trace(
        path, scenario=baseline().scenario, checkpoint_fingerprint="test", runtime={"framework": "vllm"}
    )
    assert profile.total_time_s == pytest.approx(0.004)
    if a16w4:
        dtype = profile.gemms[0].source_dtype
        assert dtype.weight_bpe == 0.5
        assert dtype.input_compute_bpe == dtype.weight_compute_bpe == 2
    if overlapping_copy:
        expected = 0.0003  # both stages of the affected invocation stay fixed
        assert profile.gemm_time_s == pytest.approx(expected)
        assert profile.fixed_time_s == pytest.approx(0.004 - expected)
        assert profile.gemms[0].calls == 3
        return
    assert profile.gemm_time_s == pytest.approx(0.0004)
    assert profile.fixed_time_s == pytest.approx(0.0036)
    assert profile.token_count == 4
    assert len(profile.gemms) == 1
    assert profile.gemms[0].calls == 4


def test_overlapping_mapped_gemm_must_not_cross_scored_window(tmp_path):
    test_trace_keeps_mla_and_idle_time_and_counts_fused_gemm_once(tmp_path, False, False, None)
    path = tmp_path / "trace.json"
    document = json.loads(path.read_text())
    for event in document["traceEvents"]:
        if event["cat"] == "kernel" and event["name"] == "gemm" and event["args"]["External id"] == 8:
            event["dur"] = 1200
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="crosses selected profile window"):
        profile_from_trace(
            path, scenario=baseline().scenario, checkpoint_fingerprint="test", runtime={"framework": "vllm"}
        )


def test_vllm_mapping_preserves_scopes_and_gdn_fusions():
    require_vllm(VLLM_WORKER)
    from quark.experimental.torch.roofline._vllm_profile import _targets

    text = "language_model.model.layers.0.self_attn."
    visual = "vision_tower.vision_model.encoder.layers.0.self_attn."
    names = [prefix + leaf for prefix in (text, visual) for leaf in ("q_proj", "k_proj", "v_proj")]
    assert _targets("model.layers.0.self_attn.qkv_proj", names, moe=False) == tuple(sorted(names[:3]))
    names = ["model.language_model.layers.0.mlp.experts.gate_up_proj", "mtp.layers.0.mlp.experts.0.gate_proj"]
    assert _targets("model.layers.0.mlp.experts.routed_experts", names, moe=True) == (names[0],)
    names = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_z",
    ]
    assert _targets("model.layers.0.linear_attn.in_proj_qkvz", names, moe=False) == tuple(names)


@pytest.mark.parametrize("projection", ["qkv_proj", "o_proj"])
def test_vllm_attention_alias_maps_complete_source_projections(projection):
    require_vllm(VLLM_WORKER)
    from vllm.model_executor.models.gpt_oss import GptOssForCausalLM

    from quark.experimental.torch.roofline._vllm_profile import _mapped_target_index, _targets

    leaves = ("q_proj", "k_proj", "v_proj") if projection == "qkv_proj" else ("o_proj",)
    expected = tuple(sorted("model.layers.0.self_attn." + leaf for leaf in leaves))
    unrelated = [
        "model.layers.1.self_attn.q_proj",
        "mtp.layers.0.self_attn.q_proj",
        "vision_tower.layers.0.self_attn.q_proj",
    ]
    names = list(expected) + unrelated
    mapped = _mapped_target_index(names, GptOssForCausalLM.hf_to_vllm_mapper)
    assert _targets("model.layers.0.attn." + projection, names, moe=False, mapped_targets=mapped) == expected


def test_vllm_declared_mapper_uses_full_weight_names():
    require_vllm(VLLM_WORKER)
    from vllm.model_executor.models.utils import WeightsMapper

    from quark.experimental.torch.roofline._vllm_profile import _mapped_target_index, _targets

    names = ["source.attention." + leaf for leaf in ("query", "ignored", "key", "value")]
    original = names.copy()
    mapper = WeightsMapper(
        orig_to_new_prefix={"source.": "model.layers.0."},
        orig_to_new_substr={".attention.": ".attn.", ".ignored.": None},
        orig_to_new_suffix={
            ".query.weight": ".q_proj.weight",
            ".key.weight": ".k_proj.weight",
            ".value.weight": ".v_proj.weight",
        },
    )
    mapped = _mapped_target_index(names, mapper)
    expected = ("source.attention.key", "source.attention.query", "source.attention.value")
    assert _targets("model.layers.0.attn.qkv_proj", names, moe=False, mapped_targets=mapped) == expected
    assert _targets("model.layers.0.attn.ignored", names, moe=False, mapped_targets=mapped) == ()
    assert names == original
    mapper.orig_to_new_suffix[".duplicate.weight"] = ".q_proj.weight"
    names.append("source.attention.duplicate")
    mapped = _mapped_target_index(names, mapper)
    assert _targets("model.layers.0.attn.qkv_proj", names, moe=False, mapped_targets=mapped) == ()
    names = ["source.attention.query.weight"]
    mapped = _mapped_target_index(names, mapper)
    assert _targets("model.layers.0.attn.q_proj", names, moe=False, mapped_targets=mapped) == tuple(names)


def test_vllm_attention_alias_preserves_exact_and_incomplete_fused_mappings():
    require_vllm(VLLM_WORKER)
    from vllm.model_executor.models.gpt_oss import GptOssForCausalLM

    from quark.experimental.torch.roofline._vllm_profile import _mapped_target_index, _targets

    aliases = ["model.layers.0.self_attn." + leaf for leaf in ("q_proj", "k_proj", "v_proj")]
    exact = ["model.layers.0.attn." + leaf for leaf in ("q_proj", "k_proj", "v_proj")]
    runtime = "model.layers.0.attn.qkv_proj"
    for names, expected in ((aliases + exact, tuple(sorted(exact))), (aliases + exact[:1], ()), (aliases[:2], ())):
        mapped = _mapped_target_index(names, GptOssForCausalLM.hf_to_vllm_mapper)
        assert _targets(runtime, names, moe=False, mapped_targets=mapped) == expected
    assert _targets(runtime, aliases, moe=False) == ()
    assert _mapped_target_index(aliases, None) == {}
    names = aliases + ["language_model." + aliases[0]]
    mapped = _mapped_target_index(names, GptOssForCausalLM.hf_to_vllm_mapper)
    assert _targets(runtime, names, moe=False, mapped_targets=mapped) == ()


@pytest.mark.parametrize(
    "source_parent,runtime_parent,projection,leaves",
    [
        ("attn", "attn", "qkv_proj", ("q_proj", "q_proj", "k_proj")),
        ("self_attn", "attn", "qkv_proj", ("q_proj", "q_proj", "k_proj")),
        ("mlp", "mlp", "gate_up_proj", ("gate_proj", "gate_proj")),
        ("linear_attn", "linear_attn", "in_proj_ba", ("in_proj_b", "in_proj_b")),
    ],
)
def test_vllm_fused_mapping_rejects_duplicate_projection_with_missing_leaf(
    source_parent, runtime_parent, projection, leaves
):
    require_vllm(VLLM_WORKER)
    from vllm.model_executor.models.gpt_oss import GptOssForCausalLM

    from quark.experimental.torch.roofline._vllm_profile import _mapped_target_index, _targets

    prefixes = ("model", "language_model.model", "model")
    names = [f"{prefix}.layers.0.{source_parent}.{leaf}" for prefix, leaf in zip(prefixes, leaves, strict=False)]
    mapped = _mapped_target_index(names, GptOssForCausalLM.hf_to_vllm_mapper)
    assert _targets(f"model.layers.0.{runtime_parent}.{projection}", names, moe=False, mapped_targets=mapped) == ()


@pytest.mark.parametrize("runtime_child", ["", ".routed_experts"])
@pytest.mark.parametrize("fused_source", [False, True])
def test_vllm_moe_wrapper_maps_direct_decoder_experts(runtime_child, fused_source):
    require_vllm(VLLM_WORKER)
    from quark.experimental.torch.roofline._vllm_profile import _targets

    source = "model.language_model.layers.0.experts"
    leaves = ("gate_up_proj", "down_proj") if fused_source else ("0.gate_proj", "0.up_proj", "0.down_proj")
    expected = tuple(sorted(source + "." + leaf for leaf in leaves))
    unrelated = [
        "model.language_model.layers.1.experts.gate_up_proj",
        "mtp.layers.0.experts.gate_up_proj",
        "vision_tower.layers.0.experts.gate_up_proj",
        "model.language_model.layers.0.shared_experts.gate_up_proj",
    ]
    runtime = "language_model.model.layers.0.moe.experts" + runtime_child
    assert _targets(runtime, list(expected) + unrelated, moe=True) == expected


def test_vllm_moe_wrapper_preserves_exact_source_container():
    require_vllm(VLLM_WORKER)
    from quark.experimental.torch.roofline._vllm_profile import _targets

    exact = "model.layers.0.moe.experts.gate_up_proj"
    alternative = "model.layers.0.experts.gate_up_proj"
    assert _targets("model.layers.0.moe.experts.routed_experts", [alternative, exact], moe=True) == (exact,)


@pytest.mark.parametrize("activation,width", [(None, 2), ({"dtype": "fp8_e4m3"}, 1), ({"dtype": "fp4"}, 0.5)])
def test_vllm_quark_source_reads_independent_weight_activation_specs(activation, width):
    require_vllm(VLLM_WORKER)
    from types import SimpleNamespace

    import torch

    from quark.experimental.torch.roofline._vllm_profile import _source_dtype

    method = type("QuarkLinearMethod", (), {})()
    scheme = SimpleNamespace(weight_quant_spec={"dtype": "fp4"}, input_quant_spec=activation)
    layer = SimpleNamespace(quant_method=method, scheme=scheme, params_dtype=torch.bfloat16)
    source = _source_dtype(layer, moe=False)
    assert source.weight_bpe == 0.5
    assert source.input_compute_bpe == width
    method = type("QuarkOCP_MX_MoEMethod", (), {})()
    method.weight_quant = {"dtype": "fp4"}
    method.input_quant = activation
    layer = SimpleNamespace(quant_method=SimpleNamespace(old_quant_method=method), params_dtype=torch.bfloat16)
    assert _source_dtype(layer, moe=True).input_compute_bpe == width


def test_vllm_routed_experts_actual_entrypoint_is_annotated(tmp_path):
    require_vllm(VLLM_WORKER)
    from types import SimpleNamespace

    import torch
    from vllm.model_executor.layers.linear import LinearBase
    from vllm.model_executor.models.utils import WeightsMapper

    from quark.experimental.torch.roofline._vllm_profile import ProfileRooflineWorker

    class Routed(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w13_weight = torch.nn.Parameter(torch.empty(2, 64, 32, dtype=torch.bfloat16))
            self.w2_weight = torch.nn.Parameter(torch.empty(2, 32, 32, dtype=torch.bfloat16))
            self.hidden_size = self.intermediate_size_per_partition = 32
            self.local_num_experts = 2
            self.top_k = 1
            self.quant_method = type("UnquantizedFusedMoEMethod", (), {})()

        def forward(self, *args):
            raise AssertionError("RoutedExperts does not call forward")

        def forward_modular(self, x):
            return x + 1

    model = torch.nn.Module()
    model.experts = Routed()
    model.linear = LinearBase(32, 32, params_dtype=torch.bfloat16, disable_tp=True)
    model.linear.weight = torch.nn.Parameter(torch.empty(32, 32, dtype=torch.bfloat16))
    model.hf_to_vllm_mapper = WeightsMapper(orig_to_new_prefix={"source.": ""})
    worker = object.__new__(ProfileRooflineWorker)
    worker.rank = 0
    # vLLM assigns each worker its own device; profiling state must follow it.
    worker.device = torch.device("cpu")
    worker.model_runner = SimpleNamespace(get_model=lambda: model)
    worker.configure_roofline_profile(
        str(tmp_path), ["experts.0.gate_proj", "experts.0.up_proj", "experts.0.down_proj", "source.linear"], 2, 4
    )
    assert worker._roofline_regions["linear"]["module_names"] == ("source.linear",)
    assert worker._roofline_unsupported == []
    assert worker._roofline_drain.device == worker.device
    worker._roofline_active = True
    result = model.experts.forward_modular(torch.zeros(3, 32))
    assert result.sum() == 96
    recorded = worker._roofline_annotations
    assert len(recorded) == 1 and recorded[0]["kind"] == "gemm"
    assert recorded[0]["info"]["m"] == 3
    assert recorded[0]["end_ns"] > recorded[0]["start_ns"]


def test_only_selected_rank_installs_profiling_hooks(tmp_path):
    require_vllm(VLLM_WORKER)
    from quark.experimental.torch.roofline._vllm_profile import ProfileRooflineWorker

    worker = object.__new__(ProfileRooflineWorker)
    worker.rank = 1
    result = worker.configure_roofline_profile(str(tmp_path), [], 2, 8, profile_rank=0)
    assert result["skipped"]
    assert not hasattr(worker, "_roofline_decode")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("async_spec_decode", [False, True])
@pytest.mark.parametrize("runner_version", ["v1", "v2"])
@pytest.mark.parametrize("lengths", [[1536, 1541], []])
def test_decode_workload_reaches_vllm_forward_annotations(monkeypatch, async_spec_decode, runner_version, lengths):
    import importlib.util
    import sys
    from contextlib import nullcontext
    from dataclasses import dataclass
    from pathlib import Path
    from types import SimpleNamespace

    import torch

    from quark.experimental.torch.roofline import _capture

    mode = SimpleNamespace(name="NONE")

    @dataclass
    class Descriptor:
        cg_mode: object
        num_tokens: int

    descriptor = Descriptor(mode, len(lengths))
    context = SimpleNamespace(cudagraph_runtime_mode=mode, batch_descriptor=descriptor, skip_compiled=False)
    for name, module in {
        "vllm.v1.worker.gpu_worker": SimpleNamespace(Worker=object),
        "vllm.config": SimpleNamespace(CUDAGraphMode=SimpleNamespace(NONE=mode)),
        "vllm.forward_context": SimpleNamespace(get_forward_context=lambda: context),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    # Load the actual hooks without initializing a vLLM engine or importing its GPU runtime.
    spec = importlib.util.spec_from_file_location(
        "quark.experimental.torch.roofline._test_profile_worker", Path(_capture.__file__).with_name("_vllm_profile.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    worker = object.__new__(module.ProfileRooflineWorker)
    worker._roofline_active, worker._roofline_timing, worker._roofline_annotations = True, None, []

    batch = SimpleNamespace(num_reqs=len(lengths), seq_lens_cpu_upper_bound=torch.tensor([*lengths, 0]))
    runner = type("Runner", (), {"__module__": "test_roofline_runner"})()
    runner.input_batch, runner.max_model_len = batch, 40960
    runner.optimistic_seq_lens_cpu, runner.use_async_spec_decode = batch.seq_lens_cpu_upper_bound, async_spec_decode
    if runner_version == "v2":
        runner.num_speculative_steps = int(async_spec_decode)
        del runner.optimistic_seq_lens_cpu
        runner.prepare_inputs = lambda: batch
        runner.cudagraph_manager = SimpleNamespace(run_fullgraph=lambda descriptor: "replayed")
        runner_module = SimpleNamespace(
            dispatch_cg_and_sync_dp=lambda: (descriptor, False), set_forward_context=lambda: nullcontext()
        )
        monkeypatch.setitem(sys.modules, "test_roofline_runner", runner_module)
    else:
        runner.num_spec_tokens = 3
        runner._model_forward = lambda **kwargs: "forwarded"
    worker.model_runner = runner
    worker._install_roofline_forward_observer()
    if runner_version == "v2":
        assert runner.prepare_inputs() is batch
        captured, _ = runner_module.dispatch_cg_and_sync_dp()
        with runner_module.set_forward_context():
            pass
        captured.cg_mode = SimpleNamespace(name="FULL")
        assert runner.cudagraph_manager.run_fullgraph(captured) == "replayed"
    else:
        assert runner._model_forward(positions=torch.arange(len(lengths))) == "forwarded"
    workloads = [span["info"] for span in worker._roofline_annotations if span["kind"] == "workload"]
    assert len(workloads) == (2 if runner_version == "v2" else 1)
    for workload in workloads:
        if async_spec_decode or not lengths:
            assert workload == {}
        else:
            assert workload["sequence_lengths"] == [1536, 1541]
            assert workload["total_sequence_length"] == 3077
            assert workload["max_sequence_length"] == 1541
            assert workload["model_max_sequence_length"] == 40960
    worker._roofline_active = False
    if runner_version == "v2":
        runner.prepare_inputs()
        assert worker._roofline_v2_workload == {}


@pytest.mark.parametrize("arch,lds_bytes", [("gfx942", 128), ("gfx950", 256), ("unknown", 0)])
def test_instruction_issue_rates_use_captured_device(arch, lds_bytes):
    from quark.experimental.torch.roofline.hardware import instruction_issue_rates

    runtime = {"device_arch": arch, "device_compute_units": 256, "device_clock_khz": 2200000}
    rates = instruction_issue_rates(runtime)
    if lds_bytes:
        cycles = 256 * 2200000000
        assert rates == {
            "vector_lane_issues_per_s": 64 * cycles,
            "scalar_issues_per_s": cycles,
            "lds_bytes_per_s": lds_bytes * cycles,
        }
    else:
        assert rates == {}
    assert instruction_issue_rates({"device_arch": arch}) == {}


@pytest.mark.parametrize(
    "module_name,class_name,weight_width,activation_width",
    [
        ("quark_w8a8_fp8", "QuarkW8A8Fp8", 1, 1),
        ("quark_w4a8_mxfp4_fp8", "QuarkW4A8_MXFP4_FP8", 0.5, 1),
    ],
)
def test_vllm_concrete_quark_schemes_without_saved_specs(module_name, class_name, weight_width, activation_width):
    require_vllm(VLLM_WORKER, "vllm.model_executor.layers.quantization.quark.schemes." + module_name)
    import importlib
    from types import SimpleNamespace

    import torch

    from quark.experimental.torch.roofline._vllm_profile import _source_dtype

    module = importlib.import_module("vllm.model_executor.layers.quantization.quark.schemes." + module_name)
    scheme = object.__new__(getattr(module, class_name))
    layer = SimpleNamespace(
        quant_method=type("QuarkLinearMethod", (), {})(), scheme=scheme, params_dtype=torch.bfloat16
    )
    source = _source_dtype(layer, moe=False)
    assert source.weight_bpe == weight_width
    assert source.input_compute_bpe == activation_width


def _score_search_candidates(tmp_path, monkeypatch, cached_profile):
    from types import SimpleNamespace

    from quark.experimental.torch.mix_precision import profile_roofline

    (tmp_path / "config.json").write_text("{}")
    profile = replace(baseline(), model_fingerprint=model_fingerprint(str(tmp_path)))
    path = tmp_path / "profile.json"
    if cached_profile:
        profile.save(path)
    collected = []

    def collect_original(model_path, scenario, output_dir, **kwargs):
        assert model_path == output_dir == str(tmp_path)
        assert scenario == profile.scenario
        collected.append(model_path)
        profile.save(path)
        return str(path)

    monkeypatch.setattr(profile_roofline, "collect_baseline_profile", collect_original)
    monkeypatch.setattr(
        profile_roofline.RooflineCalculator,
        "from_model",
        lambda model: SimpleNamespace(metadata=SimpleNamespace(linear_ops=[], moe_ops=[])),
    )
    monkeypatch.setattr(profile_roofline, "profile_runtime_identity", lambda *args, **kwargs: profile.runtime)
    monkeypatch.setattr(
        profile_roofline,
        "create_qconfig_from_quant_config",
        lambda model, candidate, **kwargs: QConfig(global_quant_config=get_layer_config(candidate["mode"])),
    )
    config = MixPrecisionConfig(
        roofline_method="profile_roofline",
        roofline_profile_dir=str(tmp_path),
        roofline_scenario=asdict(profile.scenario),
    )
    scores, metrics, context = profile_roofline.score_profile_candidates(
        [{"mode": "ptpc_fp8"}, {"mode": "mxfp4"}],
        model=object(),
        model_path=str(tmp_path),
        config=config,
        gpu_type=profile.scenario.gpu_type,
        num_gpus=1,
        runtime_args=[],
    )
    return profile, collected, scores, metrics, context


@pytest.mark.parametrize("cached_profile", [True, False])
def test_search_profile_scores_retain_evidence(tmp_path, monkeypatch, cached_profile):
    _, collected, scores, metrics, context = _score_search_candidates(tmp_path, monkeypatch, cached_profile)
    assert scores == [0, 1]
    assert len(collected) == (0 if cached_profile else 1)
    assert metrics[0].predicted_speedup == pytest.approx(1)
    assert metrics[2].predicted_speedup > metrics[1].predicted_speedup
    assert metrics[1].theoretical_speedup is None
    assert context["method"] == "profile_roofline"


def test_search_profile_display_retains_evidence(tmp_path, monkeypatch):
    # run_helpers imports the Quark vLLM plugin, which requires a real vLLM.
    require_vllm()
    from types import SimpleNamespace

    from quark.experimental.torch.mix_precision import run_helpers

    profile, _, _, metrics, context = _score_search_candidates(tmp_path, monkeypatch, cached_profile=True)
    result = SimpleNamespace(
        baseline_metrics={"ppl": 5},
        roofline_context=context,
        baseline_roofline=metrics[0],
        all_results=[],
    )
    # The profile branch must finish without accessing the analytical model.
    run_helpers.display_results(result, model=None, metric_name="ppl")
    assert result.baseline_roofline.profile_prediction["profile_id"] == profile.artifact_id


@pytest.mark.parametrize(
    "device_name,device_arch",
    [
        ("AMD Instinct MI300X", "gfx942:sramecc+:xnack-"),
        ("", "gfx942:sramecc+:xnack-"),
        ("AMD Instinct MI308X", "gfx950:sramecc+:xnack-"),
        ("", ""),
    ],
)
def test_search_rejects_profile_captured_on_another_gpu(tmp_path, monkeypatch, device_name, device_arch):
    from quark.experimental.torch.mix_precision import profile_roofline

    (tmp_path / "config.json").write_text("{}")
    runtime = {"framework": "vllm", "device_name": device_name, "device_arch": device_arch}
    profile = replace(baseline(), model_fingerprint=model_fingerprint(str(tmp_path)), runtime=runtime)
    profile.save(tmp_path / "profile.json")
    # The search process runs on the same machine, so its runtime identity matches.
    monkeypatch.setattr(profile_roofline, "profile_runtime_identity", lambda *args, **kwargs: runtime)
    config = MixPrecisionConfig(
        roofline_method="profile_roofline",
        roofline_profile_dir=str(tmp_path),
        roofline_scenario=asdict(profile.scenario),
    )
    assert profile.scenario.gpu_type == "mi355x"
    with pytest.raises(ValueError, match="captured"):
        profile_roofline.score_profile_candidates(
            [{"mode": "mxfp4"}],
            model=object(),
            model_path=str(tmp_path),
            config=config,
            gpu_type="mi355x",
            num_gpus=1,
            runtime_args=[],
        )


@pytest.mark.parametrize(
    "gpu_type,device_name,device_arch,accepted",
    [
        ("mi355x", "", "gfx950:sramecc+:xnack-", True),
        ("mi355x", "AMD Instinct MI355X", "gfx950", True),
        ("mi355x", "AMD Instinct MI350X", "gfx950", True),
        ("mi355x", "AMD Instinct MI300X", "gfx942", False),
        ("mi300x", "AMD Instinct MI300X VF", "gfx942:sramecc+:xnack-", True),
        ("mi300x", "AMD Instinct MI325X", "gfx942", False),
        ("mi325x", "", "gfx942", True),
        ("mi325x", "", "gfx950", False),
    ],
)
def test_profile_device_must_match_roofline_target(gpu_type, device_name, device_arch, accepted):
    from quark.experimental.torch.roofline.profile import validate_profile_device

    runtime = {"device_name": device_name, "device_arch": device_arch}
    if accepted:
        validate_profile_device(runtime, gpu_type)
    else:
        with pytest.raises(ValueError, match="does not match roofline target"):
            validate_profile_device(runtime, gpu_type)


def test_search_retry_rejects_incompatible_cached_profile(tmp_path, monkeypatch):
    from quark.experimental.torch.mix_precision import profile_roofline

    (tmp_path / "config.json").write_text("{}")
    profile = replace(baseline(), model_fingerprint=model_fingerprint(str(tmp_path)))
    profile.save(tmp_path / "profile.json")
    monkeypatch.setattr(profile_roofline, "profile_runtime_identity", lambda *args, **kwargs: {"framework": "changed"})
    config = MixPrecisionConfig(
        roofline_method="profile_roofline",
        roofline_profile_dir=str(tmp_path),
        roofline_scenario=asdict(profile.scenario),
    )
    with pytest.raises(ValueError, match="runtime mismatch"):
        profile_roofline.score_profile_candidates(
            [{"mode": "mxfp4"}],
            model=object(),
            model_path=str(tmp_path),
            config=config,
            gpu_type=profile.scenario.gpu_type,
            num_gpus=1,
            runtime_args=[],
        )
    assert PerformanceProfile.load(tmp_path / "profile.json").artifact_id == profile.artifact_id


@pytest.mark.parametrize("change", [None, "workload", "artifact", "checkpoint", "missing_identity"])
def test_completed_search_validates_profile_identity(tmp_path, change):
    from types import SimpleNamespace

    from quark.experimental.torch.quant_perf.quantize import search
    from quark.experimental.torch.quant_perf.session.spec import StageError

    (tmp_path / "config.json").write_text("{}")
    profile = replace(baseline(), model_fingerprint=model_fingerprint(str(tmp_path)))
    path = tmp_path / "profile.json"
    profile.save(path)
    context = {"method": "profile_roofline", "profile_path": str(path), "profile_id": profile.artifact_id}
    scenario = replace(profile.scenario, batch_size=64) if change == "workload" else profile.scenario
    if change == "artifact":
        replace(profile, total_time_s=0.2).save(path)
    elif change == "checkpoint":
        (tmp_path / "config.json").write_text('{"changed": true}')
    elif change == "missing_identity":
        context.pop("profile_id")
    state = {"config": {"roofline_scenario": asdict(scenario)}, "result": {"roofline_context": context}}
    spec = SimpleNamespace(base_model=str(tmp_path))
    if change is None:
        search._validate_profile_search_resume(spec, state)
    else:
        with pytest.raises(StageError, match="Saved profile scoring evidence is invalid") as failure:
            search._validate_profile_search_resume(spec, state)
        assert failure.value.code == "search_profile_changed"


@pytest.mark.parametrize("change", [None, "source", "packet", "missing_identity", "native_trace", "native_annotations"])
def test_completed_search_keeps_historical_kv_evidence(tmp_path, change):
    from types import SimpleNamespace

    from quark.experimental.torch.quant_perf.quantize import search
    from quark.experimental.torch.quant_perf.session.spec import StageError
    from quark.experimental.torch.roofline.kv_cache import document_id

    (tmp_path / "config.json").write_text("{}")
    profile = replace(baseline(), model_fingerprint=model_fingerprint(str(tmp_path)))
    path = tmp_path / "profile.json"
    profile.save(path)
    source = tmp_path / "kernel.py"
    source.write_text("old source")
    packet = {"profile_id": profile.artifact_id, "sources": {str(source): source.read_text()}}
    for name in ("native_trace", "native_annotations"):
        evidence = {"evidence": name}
        evidence_path = tmp_path / f"{name}.json"
        evidence_path.write_text(json.dumps(evidence))
        packet[f"{name}_path"] = str(evidence_path)
        packet[f"{name}_id"] = document_id(evidence)
    packet_path = tmp_path / "packet.json"
    packet_path.write_text(json.dumps(packet))
    context = {
        "method": "profile_roofline",
        "profile_path": str(path),
        "profile_id": profile.artifact_id,
        "kv_cache_analysis_packet_id": document_id(packet),
    }
    if change == "source":
        source.write_text("repaired source")
    elif change == "packet":
        packet_path.write_text(json.dumps({**packet, "sources": {}}))
    elif change == "missing_identity":
        context.pop("kv_cache_analysis_packet_id")
    elif change in {"native_trace", "native_annotations"}:
        (tmp_path / f"{change}.json").write_text("{}")
    state = {
        "config": {
            "roofline_scenario": asdict(profile.scenario),
            "roofline_kv_analysis_provider": "saved:provider",
            "roofline_kv_analysis_options": {"output_dir": str(tmp_path)},
        },
        "result": {"roofline_context": context},
    }
    spec = SimpleNamespace(base_model=str(tmp_path))
    if change in {None, "source"}:
        search._validate_profile_search_resume(spec, state)
    else:
        with pytest.raises(StageError, match="KV .* was replaced"):
            search._validate_profile_search_resume(spec, state)


def test_quant_perf_fallback_queue_uses_profile_prediction():
    from types import SimpleNamespace

    from quark.experimental.torch.quant_perf.quantize.search import _candidate_queue_from_result

    def row(rank, speed):
        return SimpleNamespace(
            config={"candidate": rank},
            metrics={"gsm8k": 0.9},
            relative_change={},
            rank=rank,
            is_valid=True,
            roofline=SimpleNamespace(source="profile_roofline", predicted_speedup=speed),
        )

    result = SimpleNamespace(best_config={"candidate": 2}, all_results=[row(1, 1.8), row(2, 2), row(3, 1.1)])
    queue = _candidate_queue_from_result(result)
    assert [item["config"]["candidate"] for item in queue] == [2, 1, 3]


@pytest.mark.parametrize("timeout", [None, "2400", "3600"])
@pytest.mark.parametrize("backend_changed", [False, True])
def test_completed_search_startup_timeout_does_not_change_execution_identity(tmp_path, timeout, backend_changed):
    (tmp_path / "config.json").write_text("{}")
    recorded = {"VLLM_ENGINE_READY_TIMEOUT_S": "2400", "VLLM_ROCM_USE_AITER_MOE": "1"}
    profile = replace(
        baseline(),
        model_fingerprint=model_fingerprint(str(tmp_path)),
        runtime={"environment": recorded, **MI355X_DEVICE},
    )
    profile.save(tmp_path / "profile.json")
    loaded = PerformanceProfile.load(tmp_path / "profile.json")
    current = {"VLLM_ROCM_USE_AITER_MOE": "0" if backend_changed else "1"}
    if timeout is not None:
        current["VLLM_ENGINE_READY_TIMEOUT_S"] = timeout
    if backend_changed:
        with pytest.raises(ValueError, match="environment.VLLM_ROCM_USE_AITER_MOE"):
            loaded.validate_compatibility(
                str(tmp_path), loaded.scenario, runtime={"environment": current, **MI355X_DEVICE}
            )
    else:
        loaded.validate_compatibility(str(tmp_path), loaded.scenario, runtime={"environment": current, **MI355X_DEVICE})
    assert loaded.runtime["environment"] == recorded
    assert loaded.artifact_id == profile.artifact_id


def test_source_modelopt_dispatcher_and_nvfp4_a16():
    require_vllm(VLLM_WORKER)
    from types import SimpleNamespace

    import torch

    from quark.experimental.torch.roofline._vllm_profile import _source_dtype

    method = type("ModelOptLinearMethod", (), {})()
    method.spec = SimpleNamespace(
        weight=SimpleNamespace(dtype=torch.float8_e4m3fn), activation=SimpleNamespace(dtype=torch.float8_e4m3fn)
    )
    layer = SimpleNamespace(quant_method=method, params_dtype=torch.bfloat16)
    source = _source_dtype(layer, moe=False)
    assert source.weight_bpe == source.input_compute_bpe == 1
    method = type("CompressedTensorsW4A4Nvfp4MoEMethod", (), {"use_a16": True})()
    layer.quant_method = method
    source = _source_dtype(layer, moe=True)
    assert source.weight_bpe == 0.5
    assert source.input_compute_bpe == 2


def test_profile_environment_restores_native_flags_without_mutating_search(monkeypatch):
    import os

    from quark.experimental.torch.roofline.collect import profile_environment

    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "0")
    monkeypatch.setenv("AITER_FLYDSL_FORCE", "1")
    monkeypatch.setenv("QUARK_ROOFLINE_NATIVE_BACKEND_ENV", "transport")
    monkeypatch.setenv("QUARK_QUANT_PERF_PREPARATION_DEADLINE", "1234")
    env = profile_environment({"VLLM_ROCM_USE_AITER_MOE": "1", "AITER_FLYDSL_FORCE": None})
    assert env["VLLM_ROCM_USE_AITER_MOE"] == "1"
    assert "AITER_FLYDSL_FORCE" not in env
    assert "QUARK_ROOFLINE_NATIVE_BACKEND_ENV" not in env
    assert "QUARK_QUANT_PERF_PREPARATION_DEADLINE" not in env
    assert os.environ["VLLM_ROCM_USE_AITER_MOE"] == "0"
    assert os.environ["AITER_FLYDSL_FORCE"] == "1"


def test_runtime_identity_serializes_typed_engine_options_without_mutation(monkeypatch):
    from dataclasses import dataclass
    from types import SimpleNamespace

    import torch

    from quark.experimental.torch.roofline import collect

    @dataclass
    class QuantSpec:
        dtype: torch.dtype
        activation: str | None = None

    spec = QuantSpec(torch.float8_e4m3fn)
    options = {"quantization_config": {"moe": spec}}
    monkeypatch.setattr(collect, "resolve_profile_engine_options", lambda *args: options)
    monkeypatch.setattr(collect, "model_fingerprint", lambda path: "checkpoint")
    monkeypatch.setattr(collect.importlib.metadata, "version", lambda name: "test")
    device = SimpleNamespace(multi_processor_count=256, clock_rate=2200000)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda rank: device)
    runtime = collect.profile_runtime_identity("/model", baseline().scenario, [])
    assert runtime["device_compute_units"] == 256
    assert runtime["device_clock_khz"] == 2200000
    assert runtime["engine_options"]["quantization_config"]["moe"] == {
        "dtype": "torch.float8_e4m3fn",
        "activation": None,
    }
    assert options["quantization_config"]["moe"] is spec
    assert json.loads(json.dumps(runtime)) == runtime


@pytest.mark.parametrize("captured_fingerprint", [None, "old-checkpoint"])
def test_collection_rejects_missing_or_changed_checkpoint_identity(tmp_path, captured_fingerprint):
    from dataclasses import asdict

    from quark.experimental.torch.roofline.collect import parse_collected_profile

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "runtime.json").write_text(json.dumps({"checkpoint_fingerprint": captured_fingerprint}))
    with pytest.raises(ValueError, match="checkpoint fingerprint"):
        parse_collected_profile(
            {"model_path": str(tmp_path), "output_dir": str(tmp_path), "scenario": asdict(baseline().scenario)}
        )


@pytest.mark.parametrize("collector_version", [1, 6])
def test_collection_rejects_unsealed_capture_regardless_of_version(tmp_path, collector_version):
    from dataclasses import asdict

    from quark.experimental.torch.roofline.collect import parse_collected_profile

    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "runtime.json").write_text(
        json.dumps({"checkpoint_fingerprint": model_fingerprint(str(tmp_path)), "collector_version": collector_version})
    )
    (tmp_path / "unprofiled_decode_windows.json").write_text("[]")
    (tmp_path / "baseline_measurement.json").write_text("[]")
    (tmp_path / "collection.json").write_text(json.dumps({"profile_ranks": [0]}))
    with pytest.raises(ValueError, match="Capture runtime identity"):
        parse_collected_profile(
            {"model_path": str(tmp_path), "output_dir": str(tmp_path), "scenario": asdict(baseline().scenario)}
        )


def test_spawn_bootstrap_initializes_vllm_before_quark(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    from quark.experimental.torch.roofline import collect

    (tmp_path / "vllm.py").write_text(
        "import sys, cProfile\nassert 'torch' not in sys.modules\nassert 'quark' not in sys.modules\n"
    )
    bootstrap = Path(collect.__file__).with_name("_collect_bootstrap.py")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy, sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); "
            "sys.path.insert(0, str(Path(sys.argv[2]).parent)); "
            "runpy.run_path(sys.argv[2], run_name='__mp_main__'); "
            "assert 'vllm' in sys.modules; assert 'quark' not in sys.modules",
            str(tmp_path),
            str(bootstrap),
        ],
        check=True,
    )


def test_quant_perf_profile_uses_serving_environment(tmp_path, monkeypatch):
    require_vllm(VLLM_ENGINE_ARGS)
    import os

    from quark.experimental.torch.quant_perf.quantize.search import _build_mix_precision_config_kwargs
    from quark.experimental.torch.quant_perf.runtime.backends import ROOFLINE_NATIVE_ENV
    from quark.experimental.torch.quant_perf.session.spec import Spec
    from quark.experimental.torch.roofline.collect import profile_environment

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "deepseek_v3", "n_routed_experts": 4}))
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "0")
    monkeypatch.setenv(ROOFLINE_NATIVE_ENV, json.dumps({"VLLM_ROCM_USE_AITER_MOE": None}))
    spec = Spec(
        model_dir=str(tmp_path),
        base_model=str(tmp_path),
        session_dir=str(tmp_path),
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=1024,
        osl=1024,
        quant_strategy=None,
        roofline_method="profile_roofline",
        kv_cache_precision_candidates=["native"],
    )
    kwargs = _build_mix_precision_config_kwargs(spec)
    env = profile_environment(kwargs["roofline_runtime_env"])
    assert env["VLLM_PLUGINS"] == ""
    assert env["VLLM_ROCM_USE_AITER"] == "1"
    assert "VLLM_ROCM_USE_AITER_MOE" not in env
    assert os.environ["VLLM_ROCM_USE_AITER_MOE"] == "0"


@pytest.mark.parametrize("moe,input_dtype", [(False, "mxfp8_e4m3"), (True, "mxfp4"), (True, None)])
def test_source_ocp_mx_interfaces_and_emulation(moe, input_dtype):
    require_vllm(VLLM_WORKER)
    from types import SimpleNamespace

    import torch

    from quark.experimental.torch.roofline._vllm_profile import _source_dtype

    name = "QuarkOCP_MX_MoEMethod" if moe else "QuarkOCP_MX"
    scheme = type(name, (), {})()
    scheme.weight_dtype = "mxfp4" if moe else "mxfp8_e4m3"
    scheme.input_dtype = input_dtype
    layer = SimpleNamespace(quant_method=scheme, scheme=scheme, params_dtype=torch.bfloat16)
    source = _source_dtype(layer, moe=moe)
    assert source.weight_bpe == (0.5 if moe else 1)
    assert source.input_compute_bpe == (2 if input_dtype is None else 0.5 if moe else 1)
    scheme.ocp_mx_linear = type("Mxfp8EmulationLinearKernel", (), {})()
    with pytest.raises(ValueError, match="emulation"):
        _source_dtype(layer, moe=moe)


@pytest.mark.parametrize("activation_only", [False, True])
def test_empty_config_preserves_upconverted_weight_compute(activation_only):
    from quark.experimental.torch.roofline.profile_guided import _target_dtype
    from quark.experimental.torch.roofline.quant_config import LayerConfigResolver

    row = baseline().gemms[0]
    row = replace(row, source_dtype=replace(row.source_dtype, weight_bpe=0.5, weight_compute_bpe=2))
    layer = QLayerConfig(input_tensors=get_layer_config("mxfp4").input_tensors) if activation_only else QLayerConfig()
    config = QConfig(global_quant_config=layer)
    assert _target_dtype(row, LayerConfigResolver(config, exported=True)).weight_compute_bpe == 2
    profile = replace(baseline(), gemms=(row,))
    assert predict_profile_roofline(profile, config).predicted_speedup == pytest.approx(1)


def test_same_packed_payload_preserves_observed_bf16_compute():
    row = baseline().gemms[0]
    row = replace(row, source_dtype=replace(row.source_dtype, weight_bpe=0.5, weight_compute_bpe=2))
    profile = replace(baseline(), gemms=(row,))
    result = predict_profile_roofline(profile, QConfig(global_quant_config=get_layer_config("mxfp4")))
    assert result.predicted_speedup == pytest.approx(1)
    assert result.gemms[0].is_quantized
    assert not result.gemms[0].target_compute_assumed
    assert result.gemms[0].native_roofline_time_s == result.gemms[0].target_roofline_time_s


@pytest.mark.parametrize(
    "setting",
    [
        "HIP_LAUNCH_BLOCKING",
        "HSA_ENABLE_SDMA",
        "FLYDSL_RUNTIME_ENABLE_CACHE",
        "NCCL_ALGO",
        "AITER_CONFIG_GEMM_BF16",
        "AITER_CONFIG_FMOE",
        "collector_version",
    ],
)
def test_cache_rejects_execution_environment_and_tuning_content_changes(tmp_path, monkeypatch, setting):
    import torch

    from quark.experimental.torch.roofline import collect

    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(collect, "resolve_profile_engine_options", lambda *args: {})
    monkeypatch.setattr(collect.importlib.metadata, "version", lambda name: "test")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda rank: "test GPU")
    overrides = {}
    tuning = tmp_path / "tuning.csv"
    if setting.startswith("AITER_CONFIG_"):
        tuning.write_text("kernel_A\n")
        overrides[setting] = str(tuning)
    elif setting != "collector_version":
        overrides[setting] = "0"
    runtime = collect.profile_runtime_identity(str(tmp_path), baseline().scenario, [], runtime_env=overrides)
    if setting == "collector_version":
        runtime["collector_version"] = 6
    profile = replace(baseline(), model_fingerprint=model_fingerprint(str(tmp_path)), runtime=runtime)
    profile.save(tmp_path / "profile.json")
    if setting.startswith("AITER_CONFIG_"):
        tuning.write_text("kernel_B\n")  # Same path and size, different kernel selection.
    elif setting != "collector_version":
        overrides[setting] = "1"
    current = collect.profile_runtime_identity(str(tmp_path), profile.scenario, [], runtime_env=overrides)
    with pytest.raises(ValueError, match="runtime mismatch"):
        PerformanceProfile.load(tmp_path / "profile.json").validate_compatibility(
            str(tmp_path), profile.scenario, runtime=current
        )


@pytest.mark.parametrize("setting", ["AITER_CONFIG_GEMM_BF16", "AITER_CONFIG_FMOE"])
@pytest.mark.parametrize("change", [None, "first_content", "last_content", "order", "missing"])
def test_profile_cache_tracks_ordered_tuning_config_chains(tmp_path, monkeypatch, setting, change):
    import hashlib
    import os
    from types import SimpleNamespace

    import torch

    from quark.experimental.torch.roofline import collect

    (tmp_path / "config.json").write_text("{}")
    files = [tmp_path / "base.csv", tmp_path / "tuned.csv"]
    for path, content in zip(files, ["kernel_A\n", "kernel_B\n"], strict=True):
        path.write_text(content)
    chain = os.pathsep.join(str(path) for path in files)
    overrides = {setting: chain}
    monkeypatch.setattr(collect, "resolve_profile_engine_options", lambda *args: {})
    monkeypatch.setattr(collect, "profile_environment", lambda env: dict(env or {}))
    monkeypatch.setattr(collect.importlib.metadata, "version", lambda name: "test")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda rank: SimpleNamespace(gcnArchName="gfx950"))
    runtime = collect.profile_runtime_identity(str(tmp_path), baseline().scenario, [], runtime_env=overrides)
    assert runtime["environment"][setting] == chain
    assert runtime["tuning_configs"][setting] == [
        {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in files
    ]
    profile = replace(baseline(), model_fingerprint=model_fingerprint(str(tmp_path)), runtime=runtime)
    profile.save(tmp_path / "profile.json")
    loaded = PerformanceProfile.load(tmp_path / "profile.json")
    if change == "missing":
        files[-1].unlink()
        with pytest.raises(ValueError, match="tuning file does not exist.*tuned.csv"):
            collect.profile_runtime_identity(str(tmp_path), profile.scenario, [], runtime_env=overrides)
        return
    if change in {"first_content", "last_content"}:
        files[0 if change == "first_content" else -1].write_text("kernel_C\n")
    elif change == "order":
        overrides[setting] = os.pathsep.join(str(path) for path in reversed(files))
    current = collect.profile_runtime_identity(str(tmp_path), profile.scenario, [], runtime_env=overrides)
    if change is None:
        loaded.validate_compatibility(str(tmp_path), profile.scenario, runtime=current)
    else:
        with pytest.raises(ValueError, match="runtime mismatch"):
            loaded.validate_compatibility(str(tmp_path), profile.scenario, runtime=current)


@pytest.mark.parametrize(
    "distributions,expected",
    [
        ({"amd-aiter": "0.1.16.post2"}, "0.1.16.post2"),
        ({"aiter": "0.1.15"}, "0.1.15"),
        ({"amd-aiter": "0.1.16.post2", "aiter": "0.1.15"}, "0.1.16.post2"),
        ({}, None),
    ],
)
def test_profile_cache_tracks_aiter_distribution_version(tmp_path, monkeypatch, distributions, expected):
    from types import SimpleNamespace

    import torch

    from quark.experimental.torch.roofline import collect

    def version(name):
        if name == "vllm":
            return "test"
        if name not in distributions:
            raise collect.importlib.metadata.PackageNotFoundError(name)
        return distributions[name]

    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(collect, "resolve_profile_engine_options", lambda *args: {})
    monkeypatch.setattr(collect, "profile_environment", lambda env: {})
    monkeypatch.setattr(collect.importlib.metadata, "version", version)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda rank: SimpleNamespace(gcnArchName="gfx950"))
    runtime = collect.profile_runtime_identity(str(tmp_path), baseline().scenario, [])
    assert runtime["aiter_version"] == expected
    if expected is not None:
        profile = replace(baseline(), model_fingerprint=model_fingerprint(str(tmp_path)), runtime=runtime)
        profile.save(tmp_path / "profile.json")
        distributions["amd-aiter" if "amd-aiter" in distributions else "aiter"] = "new-version"
        current = collect.profile_runtime_identity(str(tmp_path), profile.scenario, [])
        with pytest.raises(ValueError, match="aiter_version"):
            PerformanceProfile.load(tmp_path / "profile.json").validate_compatibility(
                str(tmp_path), profile.scenario, runtime=current
            )


@pytest.mark.parametrize("explicit", [False, True])
def test_managed_profile_and_throughput_resolve_the_same_deployment_options(tmp_path, monkeypatch, explicit):
    require_vllm(VLLM_ENGINE_ARGS)
    from types import SimpleNamespace

    from quark.experimental.torch.mix_precision.vllm_args import VllmArgs
    from quark.experimental.torch.quant_perf.evaluation import throughput
    from quark.experimental.torch.quant_perf.quantize.search import _build_mix_precision_config_kwargs
    from quark.experimental.torch.quant_perf.runtime.inference import get_backend
    from quark.experimental.torch.quant_perf.session.spec import Spec
    from quark.experimental.torch.roofline.collect import resolve_profile_engine_options

    (tmp_path / "config.json").write_text("{}")
    spec = Spec(
        model_dir=str(tmp_path),
        base_model=str(tmp_path),
        session_dir=str(tmp_path),
        framework="vllm",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=1024,
        osl=1024,
        quant_strategy=None,
        roofline_method="profile_roofline",
        kv_cache_precision_candidates=["native"],
        bench_concurrency=64,
        vllm_extra_args=(
            ["--gpu-memory-utilization=0.72", "--max-model-len=4096", "--max-num-seqs=64", "--enforce-eager"]
            if explicit
            else []
        ),
    )
    config = _build_mix_precision_config_kwargs(spec)
    options = resolve_profile_engine_options(
        spec.base_model, RooflineScenario(**config["roofline_scenario"]), config["roofline_runtime_args"]
    )
    measured_options = []
    original_to_dict = VllmArgs.to_dict

    def capture_request(request):
        measured_options.append(request.resolve(required={"model": spec.base_model, "tensor_parallel_size": spec.tp}))
        return original_to_dict(request)

    monkeypatch.setattr(VllmArgs, "to_dict", capture_request)
    monkeypatch.setattr(throughput, "configure_gpu_visibility", lambda *args: None)
    monkeypatch.setattr(
        throughput,
        "run_isolated_subprocess",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stderr="",
            stdout='THROUGHPUT_RESULT={"samples_tps": [100, 100, 100], "warmup_tps": 100, "stable": true}\n',
        ),
    )
    get_backend("vllm").measure(spec, spec.base_model)
    options.pop("worker_cls")  # The collector's sole instrumentation override.
    assert options == measured_options[0]
    assert options["gpu_memory_utilization"] == (0.72 if explicit else 0.85)
    assert options["max_model_len"] == (4096 if explicit else 2304)


@pytest.mark.parametrize("mapped", [True, False])
def test_opaque_kernel_fixes_all_stages_of_an_eager_invocation(tmp_path, mapped):
    source = baseline().gemms[0].source_dtype
    events = []
    for step in range(6):
        start = step * 1000
        events.append(
            dict(
                name="quark_roofline_step:" + json.dumps(dict(step=step, tokens=1, decode=True)),
                cat="user_annotation",
                tid=1,
                ts=start,
                dur=90,
            )
        )
        for index, name in enumerate(("opaque", "mapped")):
            info = dict(
                name=name,
                module_names=[name],
                source_dtype=asdict(source),
                m=1,
                n=4,
                k=4,
                experts=1,
                topk=1,
                moe=False,
                invocation=step * 2 + index,
            )
            external = step * 2 + index
            events.extend(
                [
                    dict(
                        name="quark_roofline_gemm:" + json.dumps(info),
                        cat="user_annotation",
                        tid=1,
                        ts=start + 10 + 30 * index,
                        dur=20,
                    ),
                    dict(
                        name="aten::mm",
                        cat="cpu_op",
                        tid=1,
                        ts=start + 12 + 30 * index,
                        dur=5,
                        args={"External id": external},
                    ),
                    dict(
                        name="gemm" if mapped or index == 0 else "triton_poi_fused_addmm_0",
                        cat="kernel",
                        tid=2,
                        ts=start + 100 + 200 * index,
                        dur=100,
                        args={"External id": external},
                    ),
                ]
            )
        events.append(
            dict(
                name="triton_red_fused_gemv_mul_sum_0",
                cat="kernel",
                tid=2,
                ts=start + 200,
                dur=30,
                args={"External id": step * 2},
            )
        )
    path = tmp_path / "trace.json"
    path.write_text(json.dumps({"traceEvents": events}))
    if not mapped:
        with pytest.raises(ValueError, match="no mapped GEMMs.*opaque compiled time=.*Use op_roofline"):
            profile_from_trace(
                path, scenario=baseline().scenario, checkpoint_fingerprint="test", runtime={"framework": "vllm"}
            )
        return
    profile = profile_from_trace(
        path, scenario=baseline().scenario, checkpoint_fingerprint="test", runtime={"framework": "vllm"}
    )
    assert profile.total_time_s == pytest.approx(0.004)
    assert profile.gemm_time_s == pytest.approx(0.0004)
    assert len(profile.gemms) == 1
    assert profile.gemms[0].module_names == ("mapped",)
    assert profile.gemms[0].calls == 4
    assert any("Opaque compiler-generated kernel time retained as fixed" in note for note in profile.notes)
