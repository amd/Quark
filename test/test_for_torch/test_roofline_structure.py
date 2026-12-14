#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Regression checks for graph attribution without per-node profiler IDs."""

import copy

import pytest
from test_profile_roofline import VLLM_ENGINE_ARGS, VLLM_WORKER, require_vllm  # shared vLLM gating

from quark.experimental.torch.roofline.structure import match_graph_structure


def _trace(*, template=False):
    rows = []
    for step in range(6):
        forward = {"mode": "FULL", "batch_descriptor": {"num_tokens": 4}, "input_tokens": 4, "template": template}
        for layer in range(3):
            for offset, (kernel, module) in enumerate(
                (("gemm_qkv", "qkv_proj"), ("mla_attention", None), ("gemm_o", "o_proj"))
            ):
                event = {
                    "name": kernel,
                    "ts": step * 1000 + layer * 100 + offset * 10,
                    "dur": 8 if template else 2,
                    "roofline_forward": forward,
                    "args": {"device": 0, "stream": 1, "correlation": step},
                }
                region = (
                    {
                        "name": f"model.layers.{layer}.self_attn.{module}",
                        "m": 4,
                        "invocation": (step * 3 + layer) * 2 + offset,
                    }
                    if template and module
                    else None
                )
                rows.append(
                    (event, {"step": step}, region, {"name": "hipLaunchKernel" if template else "hipGraphLaunch"})
                )
    return {"attributed": rows}


def test_repeated_layers_are_matched_by_structure_and_keep_graph_times():
    graph, template = _trace(), _trace(template=True)
    original = copy.deepcopy(graph)
    matched, report = match_graph_structure(graph, template)
    assert report["layers"] == [0, 1, 2]
    assert report["steps"] == 6
    assert report["auxiliary_timings_used"] is False
    assert sum(row[0]["dur"] for row in matched) == 108
    assert [row[2]["name"] for row in matched if row[2]][:6] == [
        f"model.layers.{layer}.self_attn.{module}" for layer in range(3) for module in ("qkv_proj", "o_proj")
    ]
    assert len({row[2]["invocation"] for row in matched if row[2]}) == 36
    assert graph == original


@pytest.mark.parametrize("change", ["missing", "extra", "reorder", "padding", "no_replay", "mode", "streams"])
def test_graph_changes_are_rejected_instead_of_shifting_module_names(change):
    graph = _trace()
    rows = graph["attributed"]
    if change == "missing":
        rows.pop(3)
    elif change == "extra":
        extra = copy.deepcopy(rows[0])
        extra[0]["ts"] += 3
        rows.insert(1, extra)
    elif change == "reorder":
        rows[0][0]["name"], rows[2][0]["name"] = rows[2][0]["name"], rows[0][0]["name"]
    elif change == "padding":
        rows[0][0]["roofline_forward"]["input_tokens"] = 8
    elif change == "no_replay":
        for row in rows:
            row[3]["name"] = "hipLaunchKernel"
    elif change == "mode":
        rows[0][0]["roofline_forward"]["mode"] = "NONE"
    elif change == "streams":
        rows[1][0]["args"]["stream"] = 2
    with pytest.raises(ValueError):
        match_graph_structure(graph, _trace(template=True))


@pytest.mark.parametrize("change", [None, "equal_start", "scored", "missing", "descriptor"])
def test_same_stream_overlap_keeps_structure_and_original_timestamps(change):
    graph = _trace()
    rows = graph["attributed"]
    rows[0][0]["dur"] = 10.2
    if change == "equal_start":
        rows[1][0]["ts"] = rows[0][0]["ts"]
    elif change == "scored":
        rows[9][0]["dur"] = 10.2
    elif change == "missing":
        rows.pop(4)
    elif change == "descriptor":
        rows[0][0]["roofline_forward"]["input_tokens"] = 8
    if change not in (None, "scored"):
        with pytest.raises(ValueError):
            match_graph_structure(graph, _trace(template=True))
    else:
        matched, report = match_graph_structure(graph, _trace(template=True))
        assert report["structural_overlap_evidence"][0]["step"] == 0
        assert [row[0] for row in matched] == [row[0] for row in rows]
        assert len(report["structural_overlap_evidence"]) == (2 if change == "scored" else 1)
        assert len([row for row in matched if row[2] and row[1]["step"] in report["scored_steps"]]) == 24


def test_auxiliary_structure_must_repeat_consistently():
    template = _trace(template=True)
    template["attributed"][0][2]["m"] = 8
    with pytest.raises(ValueError, match="changes between"):
        match_graph_structure(_trace(), template)


def test_only_unscored_template_tail_guard_may_be_a_partial_prefix():
    graph, template = _trace(), _trace(template=True)
    trace = template
    trace["attributed"] = trace["attributed"][:-4]
    _, report = match_graph_structure(graph, template)
    assert report["partial_guard_steps"]["template"] == [5]
    assert report["scored_steps"] == [1, 2, 3, 4]
    # Dropping a middle kernel from that guard is not an exact prefix.
    trace["attributed"].pop(-3)
    with pytest.raises(ValueError, match="structure"):
        match_graph_structure(graph, template)


@pytest.mark.parametrize("drop", ["head", "tail"])
def test_graph_guard_requires_complete_sequence_even_for_repeated_signatures(drop):
    graph = _trace()
    start = 45 if drop == "head" else 51
    del graph["attributed"][start : start + 3]
    with pytest.raises(ValueError):
        match_graph_structure(graph, _trace(template=True))


@pytest.mark.parametrize("change", [None, "head", "middle", "tail", "extra", "reorder", "stream", "earlier_event"])
def test_partial_graph_guard_needs_complete_independent_gpu_boundary(change):
    graph, template = _trace(), _trace(template=True)
    for row in graph["attributed"]:
        row[3]["ts"] = row[1]["step"] * 1000
    for step in range(6):
        for offset, name in enumerate(("prepare_indices", "prepare_positions", "prepare_slots")):
            event = {
                "name": name,
                "ts": step * 1000 - 25 + offset * 5,
                "dur": 2,
                "args": {"device": 0, "stream": 1},
            }
            graph["attributed"].append((event, {"step": step}, None, {"name": "hipLaunchKernel", "ts": event["ts"]}))
    # Missing a repeated first layer of the guard is safe only because the
    # complete preparation sequence still fixes the same GPU window end.
    del graph["attributed"][45:48]
    rows = graph["attributed"]
    if change in ("head", "middle", "tail"):
        del rows[{"head": -3, "middle": -2, "tail": -1}[change]]
    elif change == "extra":
        extra = copy.deepcopy(rows[-1])
        extra[0]["ts"] += 5
        extra[3]["ts"] += 5
        rows.append(extra)
    elif change == "reorder":
        rows[-3][0]["name"], rows[-2][0]["name"] = rows[-2][0]["name"], rows[-3][0]["name"]
    elif change == "stream":
        rows[-1][0]["args"]["stream"] = 2
    elif change == "earlier_event":
        extra = copy.deepcopy(rows[-1])
        extra[0]["ts"] = 4970
        extra[3]["ts"] = 5002
        rows.append(extra)
    if change is not None:
        with pytest.raises(ValueError):
            match_graph_structure(graph, template)
    else:
        matched, report = match_graph_structure(graph, template)
        assert report["guard_start_evidence"]["gpu_timestamp_us"] == 4975
        assert report["partial_guard_steps"]["graph"] == [5]
        assert all(row[2] is None for row in matched if row[1]["step"] == 5)


@pytest.mark.parametrize("side", ["graph", "template"])
def test_truncated_scored_step_is_always_rejected(side):
    graph, template = _trace(), _trace(template=True)
    trace = graph if side == "graph" else template
    trace["attributed"] = [row for i, row in enumerate(trace["attributed"]) if not 9 + 5 <= i < 18]
    with pytest.raises(ValueError, match="structure"):
        match_graph_structure(graph, template)


@pytest.mark.parametrize(
    "change", [None, "missing", "shared_signature", "stream_change", "reorder", "lost_guard_stream"]
)
def test_disjoint_stream_sequences_preserve_real_timestamps(change):
    graph, template = _trace(), _trace(template=True)
    for row in graph["attributed"]:
        if row[0]["name"] == "gemm_qkv":
            row[0]["args"]["stream"] = 2
            row[0]["ts"] += 15  # a different merge of the two serial streams
    if change == "missing":
        graph["attributed"].pop(9)
    elif change == "shared_signature":
        for row in graph["attributed"]:
            if row[0]["name"] == "gemm_o":
                row[0]["name"] = "gemm_qkv"
    elif change == "stream_change":
        graph["attributed"][9][0]["args"]["stream"] = 3
    elif change == "reorder":
        a, b = graph["attributed"][10], graph["attributed"][11]
        a[0]["name"], b[0]["name"] = b[0]["name"], a[0]["name"]
    elif change == "lost_guard_stream":
        graph["attributed"] = [
            row for row in graph["attributed"] if not (row[1]["step"] == 5 and row[0]["args"]["stream"] == 2)
        ]
    if change is not None:
        with pytest.raises(ValueError):
            match_graph_structure(graph, template)
    else:
        original = copy.deepcopy(graph)
        rows, report = match_graph_structure(graph, template)
        assert report["stream_signature_partition"]["gemm_qkv"] == [0, 2]
        assert [row[0] for row in rows] == [row[0] for row in original["attributed"]]
        assert len({row[2]["invocation"] for row in rows if row[2]}) == 36


@pytest.mark.parametrize(
    "change",
    [
        None,
        "missing_gpu",
        "uniform_missing_gpu",
        "missing_cpu",
        "duplicate",
        "unknown_api",
        "duplicate_cpu",
        "no_correlation",
        "context_query",
        "context_query_gpu",
        "context_query_no_correlation",
    ],
)
def test_dynamic_guard_requires_complete_cpu_gpu_preparation_inventory(change):
    graph = _trace()
    graph["pre_forward_runtime"] = {}
    for row in graph["attributed"]:
        row[3]["ts"] = row[1]["step"] * 1000
    for step in range(6):
        inventory = []
        # A conditional preparation kernel legitimately disappears halfway.
        for index in range(0 if step < 3 else 1, 3):
            event = {
                "name": f"prepare_{index}",
                "cat": "kernel",
                "ts": step * 1000 - 25 + index * 5,
                "dur": 2,
                "args": {"device": 0, "stream": 1, "correlation": 10000 + 3 * step + index},
            }
            cpu = {"name": "hipLaunchKernel", "ts": event["ts"], "args": {"correlation": event["args"]["correlation"]}}
            inventory.append(cpu)
            graph["attributed"].append((event, {"step": step}, None, cpu))
        if change in {"context_query", "context_query_gpu", "context_query_no_correlation"}:
            inventory.append({"name": "hipCtxGetCurrent", "args": {"correlation": 20000 + step}})
        graph["pre_forward_runtime"][step] = inventory
    del graph["attributed"][51:54]  # final graph guard has a missing layer
    graph["device_events"] = [row[0] for row in graph["attributed"]]
    if change == "missing_gpu":
        graph["attributed"].pop(-2)
    elif change == "uniform_missing_gpu":
        graph["attributed"] = [row for row in graph["attributed"] if row[0]["name"] != "prepare_0"]
    elif change == "missing_cpu":
        graph["pre_forward_runtime"][5].pop(0)
    elif change == "duplicate":
        graph["device_events"].append(copy.deepcopy(graph["device_events"][-1]))
    elif change == "unknown_api":
        graph["pre_forward_runtime"][5].append({"name": "hipUnknownLaunch", "args": {"correlation": 20000}})
    elif change == "duplicate_cpu":
        graph["pre_forward_runtime"][5].append(copy.deepcopy(graph["pre_forward_runtime"][5][0]))
    elif change == "no_correlation":
        graph["pre_forward_runtime"][5].append({"name": "hipLaunchKernel", "args": {}})
    elif change == "context_query_gpu":
        extra = copy.deepcopy(graph["device_events"][-1])
        extra["args"]["correlation"] = 20005
        graph["device_events"].append(extra)
    elif change == "context_query_no_correlation":
        graph["pre_forward_runtime"][5][-1]["args"] = {}
    if change not in (None, "context_query"):
        message = (
            "Unexpected GPU work associated with a non-launch preparation API"
            if change == "context_query_gpu"
            else None
        )
        with pytest.raises(ValueError, match=message):
            match_graph_structure(graph, _trace(template=True))
    else:
        rows, report = match_graph_structure(graph, _trace(template=True))
        assert report["guard_start_evidence"]["method"] == "complete_cpu_gpu_preparation_inventory"
        assert report["guard_start_evidence"]["gpu_timestamp_us"] == 4980
        assert all(row[2] is None for row in rows if row[1]["step"] == 5)


def test_auxiliary_durations_do_not_supply_graph_overlap_or_timing():
    template = _trace(template=True)
    template["attributed"][9][0]["dur"] = 50
    rows, _ = match_graph_structure(_trace(), template)
    assert all(row[0]["dur"] == 2 for row in rows)


def test_auxiliary_shared_expert_stream_is_restored_on_failure():
    from types import SimpleNamespace

    require_vllm(VLLM_WORKER)
    from quark.experimental.torch.roofline._vllm_profile import ProfileRooflineWorker

    shared_cls = type("SharedExperts", (), {"__module__": "vllm.model_executor.layers.fused_moe.runner.shared_experts"})
    shared = shared_cls()
    shared._stream = object()
    original = shared._stream

    def fail(scheduler):
        assert shared._stream is None
        raise RuntimeError("auxiliary failure")

    worker = SimpleNamespace(
        _roofline_template_window={"decode": 0, "start": 1, "steps": 8},
        model_runner=SimpleNamespace(get_model=lambda: SimpleNamespace(modules=lambda: [shared])),
        _execute_roofline_model=fail,
    )
    with pytest.raises(RuntimeError, match="auxiliary failure"):
        ProfileRooflineWorker.execute_model(worker, SimpleNamespace(num_scheduled_tokens={"a": 1}))
    assert shared._stream is original


def test_independent_equal_signature_branches_are_not_assigned_by_position():
    graph, template = _trace(), _trace(template=True)
    for trace in (graph, template):
        for i, row in enumerate(trace["attributed"]):
            if i % 3 == 0 and row[2]:
                row[2]["name"] = row[2]["name"].replace("self_attn.qkv_proj", "mlp.gate")
            if i % 3 == 2:
                row[0]["name"] = "gemm_qkv"
                if row[2]:
                    row[2]["name"] = row[2]["name"].replace("self_attn.o_proj", "mlp.shared_expert.gate_up_proj")
    matched, report = match_graph_structure(graph, template)
    assert all(row[2] is None for row in matched)
    assert len(report["ambiguous_regions_retained_as_fixed"]) == 6
    assert len(report["ambiguous_signature_evidence"]) == 3
    assert [row[0] for row in matched] == [row[0] for row in graph["attributed"]]
    graph["attributed"].pop(9)
    with pytest.raises(ValueError, match="structure mismatch"):
        match_graph_structure(graph, template)


def test_ambiguity_fixes_whole_multistage_invocations_and_preserves_other_modules():
    graph, template = _trace(), _trace(template=True)
    for trace in (graph, template):
        extra_rows = []
        for i, row in enumerate(trace["attributed"]):
            if i % 9 not in (0, 2):
                continue
            row[0]["name"] = "gemm_shared_signature"
            if row[2]:
                row[2]["name"] = row[2]["name"].replace("qkv_proj", "q_proj").replace("o_proj", "k_proj")
            extra = copy.deepcopy(row)
            extra[0]["roofline_forward"] = row[0]["roofline_forward"]
            extra[0]["ts"] += 9
            extra[0]["name"] = f"gemm_unique_stage_{i % 9}"
            extra_rows.append(extra)
        trace["attributed"].extend(extra_rows)
    matched, report = match_graph_structure(graph, template)
    assert all(row[2] is None for row in matched if "stage" in row[0]["name"] or "shared_signature" in row[0]["name"])
    assert len([row for row in matched if row[2]]) == 24
    assert report["ambiguous_regions_retained_as_fixed"] == [
        "model.layers.0.self_attn.k_proj",
        "model.layers.0.self_attn.q_proj",
    ]


@pytest.mark.parametrize(
    "kernel",
    [
        "triton_fused_linear_0",
        "triton_fused_silu_dot_0",
        "unknown_quant_dot",
        "__amd_rocclr_fillBufferAligned_extra",
        "_fused_add_rmsnorm_pad_gemm",
        "_fused_add_rmsnorm_pad_extra",
        "_ZN5aiter30allreduce_fusion_kernel_1stage_gemmIDF16b",
        "_ZN5aiter26cross_device_reduce_1stage_extraIDF16b",
    ],
)
def test_unknown_compute_kernel_is_not_filtered_out(kernel):
    graph = _trace()
    extra = copy.deepcopy(graph["attributed"][0])
    extra[0]["roofline_forward"] = graph["attributed"][0][0]["roofline_forward"]
    extra[0].update(name=kernel, ts=3)
    graph["attributed"].insert(1, extra)
    with pytest.raises(ValueError, match="structure mismatch"):
        match_graph_structure(graph, _trace(template=True))


def test_two_identical_forward_descriptors_are_still_two_invocations():
    graph = _trace()
    graph["attributed"][1][0]["roofline_forward"] = dict(graph["attributed"][0][0]["roofline_forward"])
    with pytest.raises(ValueError, match="Multiple forward"):
        match_graph_structure(graph, _trace(template=True))


def test_pointwise_only_extra_forward_is_rejected_before_filtering():
    graph = _trace()
    extra = copy.deepcopy(graph["attributed"][0])
    extra[0].update(name="void at::native::vectorized_elementwise_kernel<4>", ts=3)
    extra[0]["roofline_forward"].update(mode="NONE", input_tokens=99)
    graph["attributed"].insert(1, extra)
    with pytest.raises(ValueError, match="Multiple forward"):
        match_graph_structure(graph, _trace(template=True))


@pytest.mark.parametrize(
    "graph_norm_kernel,template_reduce_kernel",
    [
        ("_ZN5aiter25local_device_load_rmsnormIDF16bLi512E", "_ZN5aiter26cross_device_reduce_2stageIDF16bLi8E"),
        ("_fused_add_rmsnorm_pad", "_ZN5aiter26cross_device_reduce_2stageIDF16bLi8E"),
        ("_fused_add_rmsnorm_pad.kd", "_ZN5aiter26cross_device_reduce_2stageIDF16bLi8E"),
        (
            "_ZN5aiter30allreduce_fusion_kernel_1stageIDF16bDF16bLi2E",
            "_ZN5aiter26cross_device_reduce_1stageIDF16bLi2ELb0E",
        ),
        (
            "_ZN5aiter30allreduce_fusion_kernel_1stageIDF16bDF16bLi2E.kd",
            "_ZN5aiter26cross_device_reduce_1stageIDF16bLi2ELb0E",
        ),
    ],
)
def test_known_runtime_norm_communication_fusion_keeps_original_times(graph_norm_kernel, template_reduce_kernel):
    graph, template = _trace(), _trace(template=True)
    for trace, kernels in (
        (graph, [graph_norm_kernel]),
        (template, [template_reduce_kernel, "_ZN7ck_tile6kentryILi1ENS_12Rmsnorm2dFwdIabc"]),
    ):
        for name in kernels:
            extra = copy.deepcopy(trace["attributed"][0])
            extra[0]["roofline_forward"] = trace["attributed"][0][0]["roofline_forward"]
            extra[0].update(name=name, ts=3)
            trace["attributed"].append((extra[0], extra[1], None, extra[3]))
    matched, _ = match_graph_structure(graph, template)
    assert len(matched) == len(graph["attributed"])
    assert matched[-1][0] is graph["attributed"][-1][0]
    assert matched[-1][2] is None
    assert len([row for row in matched if row[2]]) == 36
    assert sum(row[0]["dur"] for row in matched) == sum(row[0]["dur"] for row in graph["attributed"])


@pytest.mark.parametrize("kernel", ["__amd_rocclr_fillBufferAligned", "__amd_rocclr_fillBufferAligned.kd"])
def test_graph_buffer_fill_keeps_gemm_attribution_and_original_events(kernel):
    graph, template = _trace(), _trace(template=True)
    for step in range(6):
        original = graph["attributed"][step * 9]
        extra = copy.deepcopy(original)
        extra[0]["roofline_forward"] = original[0]["roofline_forward"]
        extra[0].update(name=kernel, ts=step * 1000 + 3, dur=1)
        graph["attributed"].append((extra[0], extra[1], None, extra[3]))
    original_events = copy.deepcopy([row[0] for row in graph["attributed"]])

    matched, report = match_graph_structure(graph, template)

    assert [row[0] for row in matched] == original_events
    assert len([row for row in matched if row[2]]) == 36
    assert all(row[2] is None for row in matched if row[0]["name"] == kernel)
    assert sum(row[0]["dur"] for row in matched) == 114
    assert report["auxiliary_timings_used"] is False


def test_forward_without_gpu_events_is_checked_from_span_inventory():
    graph = _trace()
    graph["steps"] = [{"info": {"step": step}} for step in range(6)]
    graph["forward_invocations"] = {step: [graph["attributed"][step * 9][0]["roofline_forward"]] for step in range(6)}
    graph["forward_invocations"][0].append(dict(graph["forward_invocations"][0][0]))
    with pytest.raises(ValueError, match="Multiple forward"):
        match_graph_structure(graph, _trace(template=True))


@pytest.mark.parametrize("key,value", [("mode", "NONE"), ("template", False), ("input_tokens", 8)])
def test_every_template_forward_descriptor_is_checked(key, value):
    template = _trace(template=True)
    template["attributed"][0][0]["roofline_forward"][key] = value
    with pytest.raises(ValueError, match="descriptor changes"):
        match_graph_structure(_trace(), template)


@pytest.mark.parametrize(
    "left,right",
    [
        ("kv_a_proj_with_mqa", "q_b_proj"),
        ("q_a_proj", "kv_b_proj"),
        ("q_a_proj", "q_b_proj"),
        ("kv_a_proj_with_mqa", "kv_b_proj"),
    ],
)
def test_module_names_do_not_disambiguate_equal_kernel_signatures(left, right):
    graph, template = _trace(), _trace(template=True)
    for trace in (graph, template):
        for i, row in enumerate(trace["attributed"]):
            if i % 3 != 1:
                row[0]["name"] = "gemm_projection"
            if row[2]:
                row[2]["name"] = row[2]["name"].replace("qkv_proj", left).replace("o_proj", right)
    matched, report = match_graph_structure(graph, template)
    assert all(row[2] is None for row in matched)
    assert len(report["ambiguous_regions_retained_as_fixed"]) == 6


@pytest.mark.parametrize(
    "kernel",
    [
        "triton_poi_fused_rocm_unquantized_gemm_copy_12",
        "triton_red_fused_gemv_mul_sum_0",
        "triton_per_fused_rms_norm_37",
        "triton_tem_fused_mm_1",
    ],
)
def test_anonymous_compiled_work_stays_fixed_without_source_classification(kernel):
    graph = _trace()
    for step in range(6):
        original = graph["attributed"][step * 9]
        extra = copy.deepcopy(original)
        extra[0]["roofline_forward"] = original[0]["roofline_forward"]
        extra[0].update(name=kernel, ts=step * 1000 + 3, dur=1)
        graph["attributed"].append(extra)
    graph["opaque_compiled_kernels"] = {kernel: 6}
    matched, report = match_graph_structure(graph, _trace(template=True))
    assert len([row for row in matched if row[2]]) == 36
    assert all(row[2] is None for row in matched if row[0]["name"] == kernel)
    assert sum(row[0]["dur"] for row in matched) == 114
    assert report["opaque_compiled_kernels"] == {kernel: 6}


def test_opaque_template_stage_fixes_the_entire_module_invocation():
    graph, template = _trace(), _trace(template=True)
    for trace in (graph, template):
        for step in range(6):
            original = trace["attributed"][step * 9]
            extra = copy.deepcopy(original)
            extra[0]["roofline_forward"] = original[0]["roofline_forward"]
            extra[0].update(name="triton_red_fused_gemv_0", ts=step * 1000 + 3, dur=1)
            trace["attributed"].append(extra)
    matched, report = match_graph_structure(graph, template)
    assert report["opaque_regions_retained_as_fixed"] == ["model.layers.0.self_attn.qkv_proj"]
    assert all(row[2] is None for row in matched if row[0]["name"] == "triton_red_fused_gemv_0")
    assert not any(row[2] and row[2]["name"] == "model.layers.0.self_attn.qkv_proj" for row in matched)
    assert len([row for row in matched if row[2]]) == 30


def test_template_must_cover_model_layer_inventory():
    graph, template = _trace(), _trace(template=True)
    regions = {str(i): {"name": f"model.layers.{i}.self_attn.qkv_proj"} for i in range(4)}
    graph["regions"] = template["regions"] = regions
    with pytest.raises(ValueError, match="every decoder layer"):
        match_graph_structure(graph, template)


def test_geometry_mismatch_rejected_even_when_kernel_names_match():
    graph, template = _trace(), _trace(template=True)
    graph["regions"] = {"qkv": {"name": "qkv", "k": 128}}
    template["regions"] = {"qkv": {"name": "qkv", "k": 256}}
    with pytest.raises(ValueError, match="geometry/source precision"):
        match_graph_structure(graph, template)


def test_q_and_k_with_equal_signatures_are_independent():
    graph, template = _trace(), _trace(template=True)
    for trace in (graph, template):
        for i, row in enumerate(trace["attributed"]):
            if i % 3 != 1:
                row[0]["name"] = "gemm_qkv"
            if row[2]:
                row[2]["name"] = row[2]["name"].replace("qkv_proj", "q_proj").replace("o_proj", "k_proj")
    matched, report = match_graph_structure(graph, template)
    assert all(row[2] is None for row in matched)
    assert len(report["ambiguous_regions_retained_as_fixed"]) == 6


def test_capture_manifest_rejects_old_or_modified_template(tmp_path):
    from quark.experimental.torch.roofline._capture import seal_capture, validate_capture

    for suffix in ("trace", "annotations", "mapping"):
        (tmp_path / f"rank0.{suffix}.json").write_text("{}")
    seal_capture(tmp_path, 0, "capture-a", complete=True)
    validate_capture(tmp_path, 0, "capture-a")
    with pytest.raises(ValueError, match="capture identity"):
        validate_capture(tmp_path, 0, "capture-b")
    (tmp_path / "rank0.mapping.json").write_text('{"different":true}')
    with pytest.raises(ValueError, match="modified"):
        validate_capture(tmp_path, 0, "capture-a")
    seal_capture(tmp_path, 0, "capture-b", complete=False)
    with pytest.raises(ValueError, match="Incomplete"):
        validate_capture(tmp_path, 0, "capture-b")


def test_collector_keeps_graph_default_and_explicit_eager_choice():
    require_vllm(VLLM_ENGINE_ARGS)
    from quark.experimental.torch.roofline.collect import resolve_profile_engine_options
    from quark.experimental.torch.roofline.estimator import RooflineScenario

    scenario = RooflineScenario(gpu_type="mi355x", num_gpus=1, batch_size=4, isl=64, osl=32)
    graph = resolve_profile_engine_options("/model", scenario, [])
    assert not graph.get("enforce_eager", False)
    eager = resolve_profile_engine_options("/model", scenario, ["--enforce-eager"])
    assert eager["enforce_eager"] is True


def test_explicit_compilation_config_has_stable_runtime_identity():
    import json

    require_vllm(VLLM_ENGINE_ARGS)
    from quark.experimental.torch.roofline.collect import _runtime_json_default, resolve_profile_engine_options
    from quark.experimental.torch.roofline.estimator import RooflineScenario

    scenario = RooflineScenario(gpu_type="mi355x", num_gpus=1, batch_size=4, isl=64, osl=32)
    options = resolve_profile_engine_options(
        "/model", scenario, ['--compilation-config={"cudagraph_mode":"PIECEWISE"}']
    )
    first = json.dumps(options, default=_runtime_json_default, sort_keys=True)
    assert first == json.dumps(options, default=_runtime_json_default, sort_keys=True)
    assert json.loads(json.dumps({"b", "a"}, default=_runtime_json_default)) == ["a", "b"]
