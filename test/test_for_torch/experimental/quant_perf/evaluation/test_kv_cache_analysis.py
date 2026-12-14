#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Source-only cost ratios, dispatch changes and trace coverage boundaries."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from quark.experimental.torch.roofline.kv_cache import evaluate_analysis, expression, ideal_time, validate_references


def evidence():
    return [{"path": "attention.py", "quote": "cache_load; bf16_dot"}]


def test_source_catalog_prompt_preserves_paths_without_repeating_directories(tmp_path):
    from quark.experimental.torch.quant_perf.evaluation.kv_cache_analysis import render_packet

    root = tmp_path / "source root"
    paths = [str(root / repo / f"kernel_{index}.py") for repo in ("vllm", "aiter") for index in range(50)]
    packet = {"source_catalog": paths, "sources": {}}
    original = deepcopy(packet)
    prompt = render_packet(packet)
    catalog = json.loads(prompt)["source_catalog"]
    for part in root.parts:
        assert list(catalog) == [part]
        catalog = catalog[part]
    assert catalog == {repo: {".": [f"kernel_{index}.py" for index in range(50)]} for repo in ("vllm", "aiter")}
    assert len(prompt) < len(json.dumps(paths)) / 2
    assert packet == original


@pytest.mark.parametrize(
    "change", [None, "framework", "kernel", "runtime", "workload", "hardware", "rates", "checkpoint", "patterns"]
)
def test_profile_kv_analysis_refreshes_saved_request(tmp_path, monkeypatch, change):
    from dataclasses import asdict, replace
    from types import SimpleNamespace

    from quark.experimental.torch.mix_precision import utils
    from quark.experimental.torch.quant_perf.evaluation import kv_cache_analysis
    from quark.experimental.torch.roofline import RooflineScenario
    from quark.experimental.torch.roofline.hardware import HW_ACHIEVABLE_TFLOPS, HW_HBM_BW_GBPS

    profile = SimpleNamespace(
        scenario=RooflineScenario(gpu_type="mi355x"),
        runtime={
            "framework": "vllm",
            "device_arch": "gfx950",
            "device_compute_units": 256,
            "device_clock_khz": 2200000,
        },
        trace_path="native.trace.json",
        artifact_id="profile",
        total_time_s=0.1,
        rank=0,
    )
    options = {
        "output_dir": str(tmp_path),
        "model_path": str(tmp_path),
        "framework_repo": str(tmp_path / "vllm"),
        "kernel_repo": str(tmp_path / "aiter"),
    }
    requests = []

    def analyze(request, directory, **kwargs):
        requests.append(request)
        (directory / "request.json").write_text(json.dumps(request))
        (directory / "prediction.json").write_text(json.dumps({"profile_id": profile.artifact_id}))
        return {"profile_id": profile.artifact_id, "source_roots": request["source_roots"]}

    monkeypatch.setattr(kv_cache_analysis, "analyze_request", analyze)
    kv_cache_analysis.analyze_profile_kv_cache(profile, options=options)
    assert requests[0]["source_roots"] == [options["framework_repo"], options["kernel_repo"]]
    if change is None:
        monkeypatch.setattr(
            kv_cache_analysis, "validate_saved_kv_analysis", lambda directory: {"profile_id": "profile"}
        )
    else:
        if change in {"framework", "kernel"}:
            options[f"{change}_repo"] += "-repaired"
        elif change == "runtime":
            profile.runtime = {**profile.runtime, "vllm_version": "new"}
        elif change == "workload":
            profile.scenario = replace(profile.scenario, batch_size=64)
        elif change == "hardware":
            profile.scenario = replace(profile.scenario, gpu_type="mi300x")
        elif change == "rates":
            monkeypatch.setitem(HW_HBM_BW_GBPS, "mi355x", HW_HBM_BW_GBPS["mi355x"] + 100)
        elif change == "checkpoint":
            model = tmp_path / "replacement"
            model.mkdir()
            (model / "config.json").write_text('{"model_type": "new"}')
            options["model_path"] = str(model)
        elif change == "patterns":
            monkeypatch.setattr(utils, "_KV_PROJ_PATTERNS", ["*new.k", "*new.v"])
        if change in {"runtime", "workload", "hardware", "checkpoint"}:
            profile.artifact_id = "new-profile"

        def reject_stale_cache(directory):
            pytest.fail("KV prediction with an old request must not be reused")

        monkeypatch.setattr(kv_cache_analysis, "validate_saved_kv_analysis", reject_stale_cache)
    kv_cache_analysis.analyze_profile_kv_cache(profile, options=options)
    assert len(requests) == (1 if change is None else 2)
    assert requests[-1]["source_roots"] == [options["framework_repo"], options["kernel_repo"]]
    assert requests[-1]["runtime"] == profile.runtime
    assert requests[-1]["scenario"] == asdict(profile.scenario)
    assert requests[-1]["rates"] == {
        "hbm_bytes_per_s": HW_HBM_BW_GBPS[profile.scenario.gpu_type] * 1e9,
        "vector_lane_issues_per_s": 64 * 256 * 2200000000,
        "scalar_issues_per_s": 256 * 2200000000,
        "lds_bytes_per_s": 256 * 256 * 2200000000,
        **{
            name + "_flops_per_s": value * 1e12
            for name, value in HW_ACHIEVABLE_TFLOPS[profile.scenario.gpu_type].items()
        },
    }
    assert requests[-1]["quant_config_patterns"] == list(utils._KV_PROJ_PATTERNS)
    if change == "checkpoint":
        assert str(Path(options["model_path"]) / "config.json") in requests[-1]["source_paths"]


@pytest.mark.parametrize("framework_repo", [False, True])
@pytest.mark.parametrize("kernel_repo", [False, True])
@pytest.mark.parametrize("aiter_installed", [False, True])
def test_profile_kv_source_catalog_combines_repositories_and_installed_sources(
    tmp_path, monkeypatch, framework_repo, kernel_repo, aiter_installed
):
    from types import SimpleNamespace

    from quark.experimental.torch.quant_perf.evaluation import kv_cache_analysis
    from quark.experimental.torch.roofline import RooflineScenario

    modules = {"vllm": SimpleNamespace(submodule_search_locations=[str(tmp_path / "installed-vllm")])}
    if aiter_installed:
        modules["aiter"] = SimpleNamespace(submodule_search_locations=[str(tmp_path / "installed-aiter")])
    monkeypatch.setattr(kv_cache_analysis.importlib.util, "find_spec", lambda name: modules.get(name))
    monkeypatch.setattr(kv_cache_analysis, "analyze_request", lambda request, *args, **kwargs: request)
    options = {
        "output_dir": str(tmp_path),
        "model_path": str(tmp_path),
        "framework_repo": str(tmp_path / "vllm-worktree") if framework_repo else "",
        "kernel_repo": str(tmp_path / "aiter-worktree") if kernel_repo else "",
    }
    profile = SimpleNamespace(
        scenario=RooflineScenario(gpu_type="mi355x"),
        runtime={"framework": "vllm"},
        trace_path="trace.json",
        artifact_id="profile",
        total_time_s=0.1,
        rank=0,
    )
    request = kv_cache_analysis.analyze_profile_kv_cache(profile, options=options)
    sources = [Path(path) for path in request.get("source_paths", [])]
    assert [path.name for path in sources] == ["_vllm_profile.py"]
    assert all(path.is_file() for path in sources)
    expected = [str(tmp_path / ("vllm-worktree" if framework_repo else "installed-vllm"))]
    if kernel_repo or aiter_installed:
        expected.append(str(tmp_path / ("aiter-worktree" if kernel_repo else "installed-aiter")))
    assert request["source_roots"] == expected


def inputs():
    packet = {
        "target_kv_dtype": "fp8",
        "profile_id": "profile",
        "baseline_time_s": 0.1,
        "quant_config_patterns": ["*k_proj", "*v_proj"],
        "sources": {"attention.py": "cache_load; bf16_dot; fp8_unpack", "new.py": "fp8_matrix(new_cache)"},
        "rates": {"memory": 1000, "bf16": 1000, "fp8": 2000},
        "overlap_policy": "native-only",
        "events": [
            {
                "id": "read",
                "kernel": "native_attention",
                "calls": 5,
                "time_s": 0.04,
                "timeline_weight": 1,
                "workload": {"native_bytes": 10, "target_bytes": 5, "flops": 10},
            },
            {"id": "gemm", "kernel": "gemm", "time_s": 0.02, "timeline_weight": 1},
        ],
    }
    model = {
        "op": "sum",
        "evidence": evidence(),
        "terms": [
            {"op": "service", "rate": "memory", "work": "native_bytes"},
            {"op": "service", "rate": "bf16", "work": "flops"},
        ],
    }
    target = deepcopy(model)
    target["terms"][0]["work"] = "target_bytes"
    analysis = {
        "schema_version": 1,
        "status": "complete",
        "target_kv_dtype": "fp8",
        "regions": [
            {
                "name": "reader",
                "event_ids": ["read"],
                "dispatch": {
                    "relationship": "same_implementation",
                    "native": {
                        "kernels": ["native_attention"],
                        "specialization": "BF16 cache/BF16 matrix",
                        "evidence": evidence(),
                    },
                    "target": {
                        "kernels": ["native_attention"],
                        "specialization": "FP8 cache/BF16 matrix",
                        "evidence": evidence(),
                    },
                },
                "native_model": model,
                "target_model": target,
            }
        ],
        "unchanged": [{"event_ids": ["gemm"], "reason": "does not consume cache", "evidence": evidence()}],
    }
    return analysis, packet


def test_bf16_compute_stays_fixed_and_only_memory_changes():
    analysis, packet = inputs()
    result = evaluate_analysis(analysis, packet)
    assert result["regions"][0]["calls"] == 5
    assert result["regions"][0]["raw_predicted_time_s"] == pytest.approx(0.03)
    assert result["predicted_time_s"] == pytest.approx(0.09)
    assert result["target_timings_used"] is False


def test_changed_dispatch_uses_new_kernel_work_and_compute_precision():
    analysis, packet = inputs()
    region = analysis["regions"][0]
    refs = [{"path": "new.py", "quote": "fp8_matrix(new_cache)"}]
    region["dispatch"]["relationship"] = "different_implementation"
    region["dispatch"]["target"] = {"kernels": ["new_fp8_attention"], "specialization": "FP8 dot", "evidence": refs}
    region["target_model"] = {"op": "service", "rate": "fp8", "work": 80, "evidence": refs}
    assert evaluate_analysis(analysis, packet)["predicted_time_s"] == pytest.approx(0.14)


def test_prefetch_fill_and_drain_are_not_discarded():
    tree = {
        "op": "pipeline",
        "count": 3,
        "memory": {"op": "service", "rate": "memory", "work": 2},
        "execution": {"op": "service", "rate": "compute", "work": 1},
    }
    assert ideal_time(tree, {}, {"memory": 1, "compute": 1}) == 7


def test_composed_cost_can_cite_evidence_on_its_terms():
    analysis, packet = inputs()
    for key in ("native_model", "target_model"):
        tree = analysis["regions"][0][key]
        tree.pop("evidence")
        for term in tree["terms"]:
            term["evidence"] = evidence()
    assert evaluate_analysis(analysis, packet)["status"] == "complete"


def test_supplied_instruction_work_must_not_be_omitted():
    analysis, packet = inputs()
    packet["required_cost_rates"] = {"native_attention": ["memory", "bf16", "vector"]}
    with pytest.raises(ValueError, match="native_model omits.*vector"):
        evaluate_analysis(analysis, packet)


def test_recurring_cache_calls_cannot_be_hidden_as_unchanged():
    analysis, packet = inputs()
    recurring = {**packet["events"][0], "id": "read_next_step"}
    packet["events"].append(recurring)
    analysis["unchanged"].append(
        {"event_ids": ["read_next_step"], "reason": "same kernel in the next decode step", "evidence": evidence()}
    )
    with pytest.raises(ValueError, match="Recurring.*read_next_step"):
        evaluate_analysis(analysis, packet)


def test_json_source_evidence_ignores_formatting_but_preserves_values():
    sources = {"counts.json": '{"vector": 131,\n  "scalar": 39, "stage": "a b"}'}
    validate_references([{"path": "counts.json", "quote": '"vector": 131,\n          "scalar": 39'}], sources)
    for quote in ('"vector": 130', '"vector": 13', '"stage": "ab"'):
        with pytest.raises(ValueError, match="quote"):
            validate_references([{"path": "counts.json", "quote": quote}], sources)


def test_overlapping_kernel_is_reported_without_subtracting_its_duration():
    analysis, packet = inputs()
    packet["events"][0]["timeline_weight"] = 0
    result = evaluate_analysis(analysis, packet)
    assert result["regions"][0]["raw_predicted_time_s"] == pytest.approx(0.03)
    assert result["predicted_time_s"] == pytest.approx(0.1)


@pytest.mark.parametrize(
    "value", ["__import__('os').system('false')", "x.__class__", "x[0]", "unknown", "1 / 0", True, float("nan")]
)
def test_invalid_work_expressions_are_rejected(value):
    with pytest.raises(ValueError):
        expression(value, {"x": 1})


@pytest.mark.parametrize(
    "mutation,match",
    [
        (lambda a: a["regions"][0]["dispatch"].update(relationship="unknown"), "dispatch"),
        (lambda a: a["regions"][0]["event_ids"].append("read"), "duplicate"),
        (lambda a: a.update(unchanged=[]), "unclassified"),
        (lambda a: a["regions"][0]["target_model"].update(evidence=[{"path": "new.py", "quote": "invented"}]), "quote"),
        (lambda a: a.update(predicted_time_s=0.001), "target times"),
        (lambda a: a["regions"][0]["target_model"]["terms"][0].update(rate="missing"), "capacity"),
    ],
)
def test_unverified_analysis_is_rejected(mutation, match):
    analysis, packet = inputs()
    mutation(analysis)
    with pytest.raises(ValueError, match=match):
        evaluate_analysis(analysis, packet)


def test_kv_prediction_replaces_fixed_cost_once_in_profile_scoring():
    from quark.experimental.torch.mix_precision.config import get_layer_config
    from quark.experimental.torch.roofline import RooflineScenario
    from quark.experimental.torch.roofline.operators import OpDtypeInfo
    from quark.experimental.torch.roofline.profile import PerformanceProfile, ProfileGemm
    from quark.experimental.torch.roofline.profile_guided import predict_profile_roofline
    from quark.torch.quantization.config.config import QConfig, QLayerConfig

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
    profile = PerformanceProfile(
        RooflineScenario(batch_size=1, include_prefill=False),
        "checkpoint",
        {"framework": "vllm"},
        "decode",
        0.1,
        1,
        (gemm,),
    )
    analysis, packet = inputs()
    packet["profile_id"] = profile.artifact_id
    prediction = evaluate_analysis(analysis, packet)
    kv_layer = QLayerConfig(output_tensors=get_layer_config("fp8").input_tensors)
    qconfig = QConfig(
        global_quant_config=QLayerConfig(), kv_cache_quant_config={"*k_proj": kv_layer, "*v_proj": kv_layer}
    )
    result = predict_profile_roofline(profile, qconfig, kv_cache_prediction=prediction)
    assert result.predicted_time_s == pytest.approx(0.09)
    assert result.fixed_time_s == pytest.approx(0.04)
    assert len(result.cache_regions) == 1
    prediction["profile_id"] = "changed"
    with pytest.raises(ValueError, match="exact profile"):
        predict_profile_roofline(profile, qconfig, kv_cache_prediction=prediction)


def test_search_analyzes_once_before_scoring_native_and_fp8_candidates(tmp_path, monkeypatch):
    import sys
    from dataclasses import asdict
    from types import ModuleType

    from quark.experimental.torch.mix_precision import profile_roofline
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig, get_layer_config
    from quark.experimental.torch.roofline import RooflineScenario
    from quark.experimental.torch.roofline.operators import OpDtypeInfo
    from quark.experimental.torch.roofline.profile import PerformanceProfile, ProfileGemm, model_fingerprint
    from quark.torch.quantization.config.config import QConfig, QLayerConfig

    (tmp_path / "config.json").write_text("{}")
    profile = PerformanceProfile(
        RooflineScenario(batch_size=1, include_prefill=False),
        model_fingerprint(str(tmp_path)),
        {"framework": "vllm", "device_arch": "gfx950", "device_name": ""},
        "decode",
        0.1,
        1,
        (
            ProfileGemm(
                "q_proj",
                ("model.layers.0.q_proj",),
                OpDtypeInfo(2, 2, 2, 2, "bf16", "bf16", "bf16", 2),
                0.02,
                1e9,
                1024,
                1024,
                1024,
                1,
                (32, 32, 32),
            ),
        ),
    )
    profile.save(tmp_path / "profile.json")
    analysis, packet = inputs()
    packet["profile_id"] = profile.artifact_id
    cache_prediction = evaluate_analysis(analysis, packet)
    calls = []
    provider_module = ModuleType("kv_provider_test")

    def analyze(loaded_profile, *, options):
        assert loaded_profile.artifact_id == profile.artifact_id
        calls.append("analysis")
        return cache_prediction

    provider_module.analyze = analyze
    monkeypatch.setitem(sys.modules, "kv_provider_test", provider_module)
    monkeypatch.setattr(profile_roofline, "profile_runtime_identity", lambda *args, **kwargs: profile.runtime)
    kv_layer = QLayerConfig(output_tensors=get_layer_config("fp8").input_tensors)

    def candidate_config(model, candidate, **kwargs):
        assert calls[0] == "analysis"
        calls.append(candidate)
        return QConfig(
            global_quant_config=QLayerConfig(),
            kv_cache_quant_config={"*k_proj": kv_layer, "*v_proj": kv_layer} if candidate == "fp8" else {},
        )

    monkeypatch.setattr(profile_roofline, "create_qconfig_from_quant_config", candidate_config)
    config = MixPrecisionConfig(
        roofline_method="profile_roofline",
        kv_cache_quant=True,
        roofline_profile_dir=str(tmp_path),
        roofline_scenario=asdict(profile.scenario),
        roofline_kv_analysis_provider="kv_provider_test:analyze",
    )
    scores, metrics, context = profile_roofline.score_profile_candidates(
        ["native", "fp8"],
        model=object(),
        model_path=str(tmp_path),
        config=config,
        gpu_type=profile.scenario.gpu_type,
        num_gpus=1,
        runtime_args=[],
    )
    assert calls == ["analysis", "native", "fp8"]
    assert scores == [0, 1]
    assert metrics[1].predicted_speedup == 1
    assert metrics[2].predicted_speedup == pytest.approx(0.1 / 0.09)
    assert context["kv_cache_analysis_packet_id"] == cache_prediction["packet_id"]


def test_source_request_protocol_uses_native_trace_timings(tmp_path):
    from quark.experimental.torch.quant_perf.evaluation.kv_cache_analysis import (
        analyze_request,
        validate_saved_kv_analysis,
    )

    source = tmp_path / "attention.py"
    source.write_text("cache_load; bf16_dot")
    trace_path = tmp_path / "rank0.trace.json"
    trace_events = []
    annotations = []
    for step in range(4):
        start = step * 1000
        annotations.append(
            {
                "name": "quark_roofline_step:" + json.dumps({"step": step, "tokens": 1, "decode": True}),
                "tid": 7,
                "start_ns": start * 1000,
                "end_ns": (start + 900) * 1000,
            }
        )
        trace_events += [
            {"cat": "hip_runtime", "ts": start + 1, "tid": 7, "args": {"correlation": step}},
            {
                "cat": "kernel",
                "name": "native_attention",
                "ts": start + 10,
                "dur": 100,
                "args": {"correlation": step, "grid": [1, 1, 1], "block": [64, 1, 1], "stream": 0},
            },
        ]
    trace_path.write_text(json.dumps({"baseTimeNanoseconds": 0, "traceEvents": trace_events}))
    (tmp_path / "rank0.annotations.json").write_text(json.dumps(annotations))
    analysis, packet = inputs()
    analysis["schema_version"] = 2
    analysis["regions"][0].pop("event_ids")
    analysis["regions"][0]["event_selector"] = {"kernel": "native_attention"}
    analysis["regions"][0]["mapping"] = {
        "reason": "Recorded per-call workload matches this reader's source",
        "workload": {},
        "evidence": [{"path": str(source), "quote": "cache_load; bf16_dot"}],
    }
    analysis["unchanged"] = []
    for container in (
        analysis["regions"][0]["native_model"],
        analysis["regions"][0]["target_model"],
        analysis["regions"][0]["dispatch"]["native"],
        analysis["regions"][0]["dispatch"]["target"],
    ):
        container["evidence"] = [{"path": str(source), "quote": "cache_load; bf16_dot"}]
    incorrect = deepcopy(analysis)
    incorrect["regions"][0]["native_model"]["evidence"][0]["quote"] = "invented source quote"
    answers = [
        json.dumps({"status": "need_sources", "paths": [str(source)]}),
        json.dumps(incorrect),
        "Explanation before JSON.\n```json\n" + json.dumps(analysis) + "\n```",
    ]
    request = {
        "native_trace_path": str(trace_path),
        "baseline_time_s": 0.002,
        "runtime": {"framework": "test"},
        "scenario": {"batch_size": 1},
        "rates": packet["rates"],
        "source_paths": [str(source)],
        "initial_sources": [],
        "event_workloads": {f"{step}/native_attention/0": packet["events"][0]["workload"] for step in (1, 2)},
    }
    result = analyze_request(request, tmp_path / "output", call=lambda **kwargs: answers.pop(0))
    assert result["regions"][0]["calls"] == 2
    assert result["regions"][0]["raw_native_time_s"] == pytest.approx(0.0002)
    assert result["predicted_time_s"] == pytest.approx(0.00195)
    assert "invented source quote" in (tmp_path / "output/packet.json").read_text()
    assert validate_saved_kv_analysis(tmp_path / "output")["packet_id"] == result["packet_id"]
    restored = analyze_request(
        {**request, "initial_sources": [str(source)]},
        tmp_path / "restored",
        previous_analysis=analysis,
        call=lambda **kwargs: pytest.fail("Valid source evidence must be reevaluated without another model call"),
    )
    assert restored["predicted_time_s"] == result["predicted_time_s"]
    source.write_text("changed implementation")
    with pytest.raises(ValueError, match="source evidence changed"):
        validate_saved_kv_analysis(tmp_path / "output")


@pytest.mark.parametrize("name", ["rank0.trace.json", "metrics.json", "attention_timings.json"])
def test_target_measurement_files_are_not_in_the_source_catalog(tmp_path, name):
    from quark.experimental.torch.quant_perf.evaluation.kv_cache_analysis import _source_file

    trace = tmp_path / name
    trace.write_text("{}")
    assert not _source_file(trace)
    compiled = tmp_path / "attention.ttir"
    compiled.write_text("tt.dot")
    assert _source_file(compiled)


def native_call_request(tmp_path, *, streams=(0,)):
    """Two guards and six graph replays with 25 sliding and 5 full readers."""
    source = tmp_path / "attention.py"
    source.write_text("for layer in layers: cache_load; bf16_dot; sliding_or_full(layer)")
    trace = tmp_path / "rank0.trace.json"
    rows = []
    annotations = []
    for step in range(512, 520):
        start = (step - 512) * 1000
        length = 1024 + step
        for kind, payload, offset, end in (
            ("step", {"step": step, "tokens": 64, "decode": True}, 0, 900),
            ("forward", {"mode": "FULL", "input_tokens": 64}, 1, 800),
            (
                "workload",
                {
                    "sequence_lengths": [length] * 64,
                    "min_sequence_length": length,
                    "max_sequence_length": length,
                    "total_sequence_length": length * 64,
                    "model_max_sequence_length": 40960,
                },
                1,
                800,
            ),
        ):
            annotations.append(
                {
                    "name": "quark_roofline_" + kind + ":" + json.dumps(payload),
                    "tid": 7,
                    "start_ns": (start + offset) * 1000,
                    "end_ns": (start + end) * 1000,
                }
            )
        rows.append(
            {
                "cat": "hip_runtime",
                "name": "hipGraphLaunch",
                "ts": start + 2,
                "tid": 7,
                "args": {"correlation": step},
            }
        )
        for ordinal in range(30):
            rows.append(
                {
                    "cat": "kernel",
                    "name": "same_attention",
                    "ts": start + 10 + 20 * ordinal,
                    "dur": 2 + ordinal % 7,
                    "args": {"correlation": step, "device": 0, "stream": streams[ordinal % len(streams)]},
                }
            )
    trace.write_text(json.dumps({"baseTimeNanoseconds": 0, "traceEvents": rows}))
    (tmp_path / "rank0.annotations.json").write_text(json.dumps(annotations))
    return {
        "native_trace_path": str(trace),
        "baseline_time_s": 0.006,
        "scenario": {"batch_size": 64, "isl": 1024},
        "runtime": {"framework": "test"},
        "rates": {"memory": 1000, "bf16": 1000},
        "source_paths": [str(source)],
    }


def test_native_workload_annotations_reach_each_call(tmp_path):
    from quark.experimental.torch.quant_perf.evaluation.kv_cache_analysis import trace_packet

    request = native_call_request(tmp_path)
    path = tmp_path / "rank0.annotations.json"
    annotations = json.loads(path.read_text())
    packet = trace_packet(request)
    assert all(event["workload"]["total_sequence_length"] == 64 * (1024 + event["step"]) for event in packet["events"])
    request["event_workloads"] = {"513/same_attention/0": {"total_sequence_length": 1}}
    with pytest.raises(ValueError, match="conflicts"):
        trace_packet(request)
    request.pop("event_workloads")
    annotations.extend(span for span in list(annotations) if span["name"].startswith("quark_roofline_workload:"))
    path.write_text(json.dumps(annotations))
    with pytest.raises(ValueError, match="Ambiguous native workload"):
        trace_packet(request)


def mapped_attention_analysis(request):
    """Source-backed selectors assign different ratios to same-name readers."""
    source = request["source_paths"][0]
    refs = [{"path": source, "quote": "for layer in layers: cache_load; bf16_dot; sliding_or_full(layer)"}]
    regions = []
    for name, ordinals, head_dim, flops in (
        ("sliding", [i for i in range(30) if i % 6 != 5], 256, 1),
        ("full", [5, 11, 17, 23, 29], 512, 20),
    ):
        native_model = {
            "op": "max",
            "evidence": refs,
            "terms": [
                {"op": "service", "rate": "memory", "work": "native_bytes"},
                {"op": "service", "rate": "bf16", "work": "flops"},
            ],
        }
        target_model = deepcopy(native_model)
        target_model["terms"][0]["work"] = "target_bytes"
        regions.append(
            {
                "name": name,
                "event_selector": {
                    "kernel": "same_attention",
                    "steps": list(range(513, 519)),
                    "call_ordinals": ordinals,
                },
                "mapping": {
                    "reason": "The forward has one reader per layer; every sixth layer is full attention",
                    "evidence": refs,
                    "workload": {
                        "target_bytes": "native_bytes / 2",
                        "native_bytes": 10,
                        "head_dim": head_dim,
                        "flops": flops,
                    },
                },
                "dispatch": {
                    "relationship": "same_implementation",
                    "native": {"kernels": ["same_attention"], "specialization": name + " BF16 cache", "evidence": refs},
                    "target": {
                        "kernels": ["same_attention"],
                        "specialization": name + " FP8 cache/BF16 dot",
                        "evidence": refs,
                    },
                },
                "native_model": native_model,
                "target_model": target_model,
            }
        )
    return {"schema_version": 2, "status": "complete", "target_kv_dtype": "fp8", "regions": regions, "unchanged": []}


def test_mapping_separates_same_name_attention_without_prepared_workloads(tmp_path):
    from quark.experimental.torch.quant_perf.evaluation.kv_cache_analysis import (
        analyze_request,
        trace_packet,
        validate_saved_kv_analysis,
    )

    request = native_call_request(tmp_path)
    native_events = trace_packet(request)["events"]
    analysis = mapped_attention_analysis(request)
    analysis["regions"][0]["mapping"]["workload"].update(native_bytes="total_sequence_length / 10000", flops=5)

    def source_analysis(**kwargs):
        metadata = json.loads(kwargs["user"].split("\n<source", 1)[0])
        assert len(metadata["events"]) == 1
        group = metadata["events"][0]
        assert group["calls_by_step"] == {
            str(step): [[ordinal] * 4 for ordinal in range(30)] for step in range(513, 519)
        }
        assert group["workload"] == {"batch_size": 64, "model_max_sequence_length": 40960}
        assert group["per_call_workload_fields"] == [
            "decode_step",
            "max_sequence_length",
            "min_sequence_length",
            "total_sequence_length",
        ]
        assert group["contexts"] == [{"kind": "quark_roofline_forward", "info": {"mode": "FULL", "input_tokens": 64}}]
        assert "time_s" not in group
        return json.dumps(analysis)

    result = analyze_request(request, tmp_path / "output", call=source_analysis)
    packet = json.loads((tmp_path / "output/packet.json").read_text())
    assert packet["events"] == native_events
    assert len(packet["events"]) == 180
    assert all(event["calls"] == 1 for event in packet["events"])
    assert len({event["time_s"] for event in packet["events"]}) == 7
    sliding, full = result["regions"]
    assert [sliding["calls"], full["calls"]] == [150, 30]
    expected_time = request["baseline_time_s"]
    for region, is_full in ((sliding, False), (full, True)):
        selected = [event for event in native_events if (event["call_ordinal"] % 6 == 5) == is_full]
        actual = sum(event["time_s"] for event in selected)
        predicted = sum(
            event["time_s"] * (1 if is_full else 50000 / (64 * (1024 + event["step"]))) for event in selected
        )
        assert region["raw_native_time_s"] == pytest.approx(actual)
        assert region["raw_predicted_time_s"] == pytest.approx(predicted)
        assert sum(len(group["event_ids"]) for group in region["events"]) == region["calls"]
        assert all(group["workload"]["head_dim"] == (512 if is_full else 256) for group in region["events"])
        expected_time -= actual - predicted
    assert len({group["ideal_ratio"] for group in sliding["events"]}) == 6
    assert result["predicted_time_s"] == pytest.approx(expected_time)
    assert validate_saved_kv_analysis(tmp_path / "output") == result


def test_prompt_groups_preserve_configuration_and_field_availability(tmp_path):
    from quark.experimental.torch.quant_perf.evaluation.kv_cache_analysis import render_packet, trace_packet

    packet = trace_packet(native_call_request(tmp_path))
    packet["events"] = [deepcopy(event) for event in packet["events"][:2]]
    for section, key, value in (
        ("geometry", "grid", [1, 1, 1]),
        ("workload", "head_dim", 256),
        ("workload", "model_max_sequence_length", 32768),
        ("contexts", "mode", "PIECEWISE"),
        ("workload", "total_sequence_length", None),
        ("workload", "total_sequence_length", "unavailable"),
        ("workload", "total_sequence_length", True),
    ):
        candidate = deepcopy(packet)
        event = candidate["events"][0]
        fields = event["contexts"][0]["info"] if section == "contexts" else event[section]
        if value is None:
            fields.pop(key)
        else:
            fields[key] = value
        original = deepcopy(candidate)
        groups = json.loads(render_packet(candidate))["events"]
        assert candidate == original
        assert len(groups) == 2
        assert all(len(group["calls_by_step"]["513"]) == 1 for group in groups)
        if key == "total_sequence_length":
            assert sum(key in group["per_call_workload_fields"] for group in groups) == 1


@pytest.mark.parametrize(
    "change,match",
    [
        ("schema", "must match native packet schema_version=2"),
        ("aggregation", "individual native calls before aggregation"),
        ("mapping", "source-backed invocation mapping"),
        ("evidence", "source evidence"),
        ("batch", "conflicts with recorded workload"),
        ("missing_step", "missing requested decode steps"),
        ("missing_call", "missing requested call ordinals"),
        ("duplicate", "Unknown or duplicate KV event"),
        ("gap", "unclassified"),
        ("timing_selector", "must not supply target times"),
        ("unknown_selector", "Invalid KV event selector"),
        ("both_selectors", "cannot combine event IDs and a selector"),
        ("cycle", "Unresolved or cyclic"),
    ],
)
def test_call_mapping_rejects_incomplete_or_conflicting_evidence(tmp_path, change, match):
    from quark.experimental.torch.quant_perf.evaluation.kv_cache_analysis import trace_packet

    request = native_call_request(tmp_path)
    packet = trace_packet(request)
    packet["sources"] = {path: Path(path).read_text() for path in request["source_paths"]}
    analysis = mapped_attention_analysis(request)
    sliding = analysis["regions"][0]
    if change == "schema":
        analysis["schema_version"] = 1
    elif change == "aggregation":
        packet["events"][0]["calls"] = 25
    elif change == "mapping":
        sliding.pop("mapping")
    elif change == "evidence":
        sliding["mapping"]["evidence"] = []
    elif change == "batch":
        sliding["mapping"]["workload"]["batch_size"] = 1
    elif change == "missing_step":
        sliding["event_selector"]["steps"].append(519)
    elif change == "missing_call":
        sliding["event_selector"]["call_ordinals"].append(30)
    elif change == "duplicate":
        analysis["regions"][1]["event_selector"] = sliding["event_selector"]
    elif change == "gap":
        analysis["regions"].pop()
    elif change == "timing_selector":
        sliding["event_selector"]["time_s"] = 0.00001
    elif change == "unknown_selector":
        sliding["event_selector"]["unknown"] = True
    elif change == "both_selectors":
        sliding["event_ids"] = [packet["events"][0]["id"]]
    elif change == "cycle":
        sliding["mapping"]["workload"].update(a="b + 1", b="a + 1")
    with pytest.raises(ValueError, match=match):
        evaluate_analysis(analysis, packet)


def test_stream_mapping_uses_local_ordinals_and_preserves_overlap_weights(tmp_path):
    from quark.experimental.torch.quant_perf.evaluation.kv_cache_analysis import trace_packet

    request = native_call_request(tmp_path, streams=(0, 1))
    document = json.loads(Path(request["native_trace_path"]).read_text())
    first = next(
        row for row in document["traceEvents"] if row.get("cat") == "kernel" and row["args"]["correlation"] == 513
    )
    first["dur"] = 25  # overlaps the next, independent-stream call
    Path(request["native_trace_path"]).write_text(json.dumps(document))
    packet = trace_packet(request)
    packet["sources"] = {path: Path(path).read_text() for path in request["source_paths"]}
    analysis = mapped_attention_analysis(request)
    with pytest.raises(ValueError, match="across streams"):
        evaluate_analysis(analysis, packet)
    for region, stream in zip(analysis["regions"], (0, 1), strict=True):
        region["event_selector"] = {
            "kernel": "same_attention",
            "geometry": {"device": 0, "stream": stream},
            "stream_call_ordinals": list(range(15)),
        }
    result = evaluate_analysis(analysis, packet)
    assert [region["calls"] for region in result["regions"]] == [90, 90]
    assert sum(event["timeline_weight"] == 0 for event in packet["events"]) == 2
    assert result["regions"][0]["native_time_s"] < result["regions"][0]["raw_native_time_s"]


def test_prepared_workloads_remain_separate_and_cannot_replace_native_batch(tmp_path):
    from quark.experimental.torch.quant_perf.evaluation.kv_cache_analysis import trace_packet

    request = native_call_request(tmp_path)
    request["event_workloads"] = {"513/same_attention/0": {"head_dim": 256}}
    packet = trace_packet(request)
    assert len(packet["events"]) == 180
    assert packet["events"][0]["workload"]["head_dim"] == 256
    assert "head_dim" not in packet["events"][1]["workload"]
    request["event_workloads"]["513/same_attention/0"]["batch_size"] = 1
    with pytest.raises(ValueError, match="conflicts with native batch/step"):
        trace_packet(request)
