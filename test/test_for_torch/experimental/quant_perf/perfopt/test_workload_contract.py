#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import dataclasses
import json

import pytest

from quark.experimental.torch.quant_perf.perfopt.workload_contract import (
    ServingWorkload,
    WorkloadContract,
    scale_cases_to_serving_wave,
)

_SERVING = ServingWorkload(isl=1024, osl=1024, concurrency=64, num_prompts=320, kv_cache_dtype="fp8")


def _attention_kernel() -> dict:
    return {
        "name": "kernel_unified_attention.kd",
        "cases": [
            {"dims": [[16384, 16, 256], [16384, 8, 256]], "count": 75, "service_trace_latency_ms": 1.7},
            {"dims": [[64, 16, 256], [64, 8, 256]], "count": 275, "service_trace_latency_ms": 0.2},
            {"dims": [[1026, 16, 256], [1026, 8, 256]], "count": 25, "service_trace_latency_ms": 0.14},
        ],
    }


def test_serving_wave_scales_profiled_counts_to_benchmark_passes():
    kernel = _attention_kernel()

    assert scale_cases_to_serving_wave(kernel, _SERVING, calls_per_pass=30.0)

    prefill, decode, mixed = kernel["cases"]
    # 64 requests x 1024 prompt tokens fit in 4 passes of 16384 tokens; 1024 decode passes follow.
    assert kernel["serving_wave"]["prefill_passes"] == 4
    assert kernel["serving_wave"]["decode_passes"] == 1024
    assert (decode["serving_regime"], decode["trace_count"], decode["count"]) == ("decode", 275, 1024 * 30)
    assert (prefill["serving_regime"], prefill["count"], mixed["count"]) == ("prefill", 90, 30)
    assert decode["weight"] == pytest.approx(1024 * 30 * 0.2 * 1000)
    assert decode["weight_norm"] > 0.97


def test_serving_wave_skips_cases_the_trace_never_launched():
    kernel = _attention_kernel()
    kernel["cases"][2]["count"] = 0

    assert scale_cases_to_serving_wave(kernel, _SERVING, calls_per_pass=30.0)

    assert kernel["cases"][2]["count"] == 0
    assert "serving_regime" not in kernel["cases"][2]


def test_serving_wave_leaves_cases_without_token_dims_unchanged():
    kernel = {"cases": [{"dims": [[0]], "count": 5, "weight": 1.0}]}

    assert not scale_cases_to_serving_wave(kernel, _SERVING, calls_per_pass=None)

    assert kernel["cases"][0] == {"dims": [[0]], "count": 5, "weight": 1.0}
    assert "serving_wave" not in kernel


def test_contract_prompt_describes_serving_sequences(tmp_path):
    kernel = _attention_kernel()
    scale_cases_to_serving_wave(kernel, _SERVING, calls_per_pass=30.0)
    spec = tmp_path / "workload.json"
    spec.write_text(json.dumps({"schema": "workload-v1", "kernels": [kernel]}))
    serving = dataclasses.replace(_SERVING, model_attention={"sliding_window": 1024})

    contract = WorkloadContract.from_spec(str(spec), {}, serving=serving)

    assert contract is not None
    prompt = contract.prompt_suffix()
    assert "4 prefill passes of about 16384 new tokens (16 sequences of 1024 tokens" in prompt
    assert "T sequences of 1 query token over 1536 cached tokens each" in prompt
    assert "KV cache dtype `fp8`" in prompt
    assert "Scatter each sequence's blocks across a pool" in prompt
    assert "the way the serving backend derives them for that layer" in prompt
    assert '"sliding_window": 1024' in prompt
    assert '"serving_regime": "decode"' in prompt


def test_contract_prompt_omits_serving_without_a_benchmark(tmp_path):
    spec = tmp_path / "workload.json"
    spec.write_text(json.dumps({"schema": "workload-v1", "kernels": [_attention_kernel()]}))

    contract = WorkloadContract.from_spec(str(spec), {})

    assert contract is not None
    assert "Serving workload" not in contract.prompt_suffix()


def test_contract_prompt_states_the_patch_scope(tmp_path):
    spec = tmp_path / "workload.json"
    spec.write_text(json.dumps({"schema": "workload-v1", "kernels": [_attention_kernel()]}))

    contract = WorkloadContract.from_spec(str(spec), {})

    assert contract is not None
    assert "new files such as tuned-config JSON are rejected" in contract.prompt_suffix()
    assert "The deliverable patch must edit the target kernel source and may only" in contract.prompt_suffix()


def test_contract_prompt_puts_the_bound_launcher_in_the_patch_scope(tmp_path):
    spec = tmp_path / "workload.json"
    spec.write_text(json.dumps({"schema": "workload-v1", "kernels": [_attention_kernel()]}))
    launcher = "/repo/vllm/v1/attention/backends/triton_attn.py"

    contract = WorkloadContract.from_spec(str(spec), {"launcher_source_file": launcher})

    assert contract is not None
    assert f"must edit the target kernel source or its launcher `{launcher}`" in contract.prompt_suffix()


def test_contract_prompt_replays_recorded_live_launches(tmp_path):
    kernel = _attention_kernel()
    kernel["live_launches"] = {
        "capture_dir": str(tmp_path / "capture"),
        "total_signatures": 3,
        "total_launches": 4800,
        "signatures": [{"signature": "abc", "count": 4000, "record_file": "abc.json", "values_file": "abc.pt"}],
    }
    spec = tmp_path / "workload.json"
    spec.write_text(json.dumps({"schema": "workload-v1", "kernels": [kernel]}))

    prompt = WorkloadContract.from_spec(str(spec), {}).prompt_suffix()

    assert "Live launches: 4800 launches of this kernel in 3 distinct signatures" in prompt
    assert "arguments with the same `storage` index share one storage" in prompt
    assert "confirm the pristine harness issues the recorded launches" in prompt
    assert "capturing them in a HIP graph and timing graph replays" in prompt
    spec.write_text(json.dumps({"schema": "workload-v1", "kernels": [_attention_kernel()]}))
    assert "Live launches" not in WorkloadContract.from_spec(str(spec), {}).prompt_suffix()


def _contract() -> WorkloadContract:
    return WorkloadContract(
        spec_path="workload.json",
        schema="workload-v1",
        kernel_name="kernel",
        cases=(
            {
                "dims": [
                    [32, 2048],
                    [256, 1024, 1024],
                    [256, 2048, 256],
                ],
                "dtypes": ["bfloat16", "uint8", "bfloat16"],
                "count": 440,
            },
        ),
        logical_semantics={},
        managed_sources=(),
    )


def _write_measurement(
    tmp_path,
    *,
    dims,
    dtypes=None,
    count=440,
    latency_ms=None,
):
    dtypes = dtypes or ["bfloat16"] * len(dims)
    (tmp_path / "baseline_timing.json").write_text(
        json.dumps(
            {
                "workload_aligned": True,
                "test_cases": [
                    {
                        "dims": dims,
                        "dtypes": dtypes,
                        "count": count,
                        **({"latency_ms": latency_ms} if latency_ms is not None else {}),
                    }
                ],
            }
        )
    )


def test_alignment_accepts_kernel_operand_projection(tmp_path):
    _write_measurement(
        tmp_path,
        dims=[
            [32, 2048],
            [256, 2048, 256],
        ],
        dtypes=["bfloat16", "bfloat16"],
    )

    valid, _ = _contract().validate_alignment(str(tmp_path))

    assert valid is True


@pytest.mark.parametrize(
    ("dims", "count"),
    [
        ([[32, 2048], [1, 2, 3]], 440),
        ([[32, 2048], [256, 2048, 256]], 1),
    ],
)
def test_alignment_rejects_measurements_outside_trace_contract(
    tmp_path,
    dims,
    count,
):
    _write_measurement(tmp_path, dims=dims, count=count)

    valid, reason = _contract().validate_alignment(str(tmp_path))

    assert valid is False
    assert "dimensions/counts" in reason
    assert f"dims={dims}" in reason
    assert f"count={count}" in reason
    assert "expected=" in reason
    assert str(_contract().cases[0]["dims"]) in reason


def test_alignment_rejects_missing_measured_dtypes(tmp_path):
    case = _contract().cases[0]
    (tmp_path / "baseline_timing.json").write_text(
        json.dumps(
            {
                "workload_aligned": True,
                "test_cases": [
                    {
                        "dims": case["dims"],
                        "count": case["count"],
                    }
                ],
            }
        )
    )

    valid, _ = _contract().validate_alignment(str(tmp_path))

    assert valid is False


@pytest.mark.parametrize("latency", [None, 0, -1, float("nan"), float("inf"), True, "invalid", 0.0066, 0.0049, 0.0225])
@pytest.mark.parametrize("workload_aligned", [True, False])
def test_trace_timing_requires_a_valid_matching_measurement(tmp_path, latency, workload_aligned):
    contract = _contract()
    contract.cases[0]["baseline_latency_ms"] = 0.0066
    _write_measurement(
        tmp_path,
        dims=contract.cases[0]["dims"],
        dtypes=contract.cases[0]["dtypes"],
    )
    path = tmp_path / "baseline_timing.json"
    timing = json.loads(path.read_text())
    timing["workload_aligned"] = workload_aligned
    if latency is not None:
        timing["test_cases"][0]["latency_ms"] = latency
    path.write_text(json.dumps(timing))

    valid, reason = contract.validate_alignment(str(tmp_path))

    assert valid is (latency == 0.0066 and workload_aligned)
    if latency is None or latency in (0.0049, 0.0225):
        assert f"dims={contract.cases[0]['dims']}" in reason
        assert "count=440" in reason
        assert "baseline=6.600000 us" in reason
    if latency in (0.0049, 0.0225):
        assert f"measured={latency * 1000:.6f} us" in reason
        assert f"deviation={(latency / 0.0066 - 1) * 100:+.4f}%" in reason
        assert "tolerance=+/-25%" in reason


@pytest.mark.parametrize("workload_aligned", [True, False])
def test_alignment_rejects_malformed_case_evidence(tmp_path, workload_aligned):
    (tmp_path / "baseline_timing.json").write_text(
        json.dumps({"workload_aligned": workload_aligned, "test_cases": [None]})
    )
    valid, reason = _contract().validate_alignment(str(tmp_path))
    assert valid is False
    assert "dimensions/counts" in reason


def test_alignment_accepts_harness_spellings_of_trace_dtypes(tmp_path):
    dims = [[64, 7168], [64, 8, 7168], [7168], [64, 7168]]
    contract = dataclasses.replace(
        _contract(),
        cases=(
            {
                "dims": dims,
                "dtypes": ["c10::BFloat16", "c10::BFloat16", "float", "Scalar", "c10::BFloat16"],
                "count": 23,
            },
        ),
    )
    _write_measurement(tmp_path, dims=dims, dtypes=["bf16", "torch.bfloat16", "float32", "bf16"], count=23)

    assert contract.validate_alignment(str(tmp_path)) == (True, "GEAK workload alignment confirmed")

    _write_measurement(tmp_path, dims=dims, dtypes=["bf16", "bf16", "bf16", "bf16"], count=23)
    valid, reason = contract.validate_alignment(str(tmp_path))

    assert valid is False
    assert "dtypes=['bf16', 'bf16', 'bf16', 'bf16']" in reason


def test_alignment_treats_empty_trace_dtypes_as_unknown(tmp_path):
    case = _contract().cases[0]
    contract = dataclasses.replace(_contract(), cases=({**case, "dtypes": []},))
    _write_measurement(tmp_path, dims=case["dims"], dtypes=["bfloat16", "uint8", "bfloat16"])

    valid, _ = contract.validate_alignment(str(tmp_path))

    assert valid is True


def test_alignment_rejects_wrong_dtype_and_operand_order(tmp_path):
    _write_measurement(
        tmp_path,
        dims=[[256, 2048, 256], [32, 2048]],
        dtypes=["bfloat16", "bfloat16"],
    )
    valid, _ = _contract().validate_alignment(str(tmp_path))
    assert valid is False

    _write_measurement(
        tmp_path,
        dims=[[32, 2048], [256, 2048, 256]],
        dtypes=["float16", "bfloat16"],
    )
    valid, _ = _contract().validate_alignment(str(tmp_path))
    assert valid is False


def test_alignment_accepts_trace_dtypes_with_omitted_scalar_dimensions(
    tmp_path,
):
    contract = WorkloadContract(
        spec_path="workload.json",
        schema="workload-v1",
        kernel_name="kernel_with_scalar",
        cases=(
            {
                "dims": [[32, 2048], [2048, 2048]],
                "dtypes": ["bfloat16", "int64", "bfloat16"],
                "count": 12,
            },
        ),
        logical_semantics={},
        managed_sources=(),
    )
    _write_measurement(
        tmp_path,
        dims=[[32, 2048], [2048, 2048]],
        dtypes=["bfloat16", "bfloat16"],
        count=12,
    )

    valid, reason = contract.validate_alignment(str(tmp_path))

    assert valid is True
    assert "confirmed" in reason


def test_alignment_rejects_wrong_tensor_dtype_when_scalar_shape_is_omitted(
    tmp_path,
):
    contract = WorkloadContract(
        spec_path="workload.json",
        schema="workload-v1",
        kernel_name="kernel_with_scalar",
        cases=(
            {
                "dims": [[32, 2048], [2048, 2048]],
                "dtypes": ["bfloat16", "int64", "bfloat16"],
                "count": 12,
            },
        ),
        logical_semantics={},
        managed_sources=(),
    )
    _write_measurement(
        tmp_path,
        dims=[[32, 2048], [2048, 2048]],
        dtypes=["float32", "float32"],
        count=12,
    )

    valid, _ = contract.validate_alignment(str(tmp_path))

    assert valid is False
    _write_measurement(
        tmp_path,
        dims=[[32, 2048], [2048, 2048]],
        dtypes=["int64", "bfloat16"],
        count=12,
    )

    valid, _ = contract.validate_alignment(str(tmp_path))

    assert valid is False


@pytest.mark.parametrize(
    ("measured_dtypes", "expected_valid"),
    [
        (["float32", "bfloat16"], True),
        (["int64", "bfloat16"], True),
        (["float16", "bfloat16"], False),
    ],
)
def test_alignment_accepts_any_plausible_tensor_dtype_alignment(tmp_path, measured_dtypes, expected_valid):
    # Either float32 or int64 can be the scalar whose shape the trace omitted.
    contract = WorkloadContract(
        spec_path="workload.json",
        schema="workload-v1",
        kernel_name="kernel_with_scalar",
        cases=(
            {
                "dims": [[32, 2048], [2048, 2048]],
                "dtypes": ["float32", "int64", "bfloat16"],
                "count": 12,
            },
        ),
        logical_semantics={},
        managed_sources=(),
    )
    _write_measurement(tmp_path, dims=[[32, 2048], [2048, 2048]], dtypes=measured_dtypes, count=12)

    valid, _ = contract.validate_alignment(str(tmp_path))

    assert valid is expected_valid


def test_service_trace_latency_is_advisory_for_isolated_harness(tmp_path):
    contract = WorkloadContract(
        spec_path="workload.json",
        schema="workload-v1",
        kernel_name="gemm2",
        cases=(
            {
                "dims": [[1024, 384], [896, 3584, 192]],
                "dtypes": ["bfloat16", "mxfp4_preshuffled"],
                "count": 2944,
                "service_trace_latency_ms": 0.040670,
            },
        ),
        logical_semantics={},
        managed_sources=(),
    )
    _write_measurement(
        tmp_path,
        dims=[[1024, 384], [896, 3584, 192]],
        dtypes=["bfloat16", "mxfp4_preshuffled"],
        count=2944,
        latency_ms=0.101970,
    )

    valid, reason = contract.validate_alignment(str(tmp_path))

    assert valid is True
    assert "confirmed" in reason
    prompt = contract.prompt_suffix()
    assert "service_trace_latency_ms is advisory" in prompt
    assert "same harness session" in prompt


def test_declared_isolated_baseline_still_enforces_tolerance(tmp_path):
    contract = WorkloadContract(
        spec_path="workload.json",
        schema="workload-v1",
        kernel_name="gemm2",
        cases=(
            {
                "dims": [[1024, 384], [896, 3584, 192]],
                "dtypes": ["bfloat16", "mxfp4_preshuffled"],
                "count": 2944,
                "baseline_latency_ms": 0.100,
            },
        ),
        logical_semantics={},
        managed_sources=(),
    )
    _write_measurement(
        tmp_path,
        dims=[[1024, 384], [896, 3584, 192]],
        dtypes=["bfloat16", "mxfp4_preshuffled"],
        count=2944,
        latency_ms=0.150,
    )

    valid, reason = contract.validate_alignment(str(tmp_path))

    assert valid is False
    assert "declared isolated workload baseline" in reason


def _a16w4_stage2_contract(tmp_path, kernel_name):
    spec = tmp_path / "workload.json"
    spec.write_text(
        json.dumps(
            {
                "schema": "workload-v1",
                "kernels": [
                    {
                        "name": kernel_name,
                        "cases": [{"dims": [[64, 3584]], "count": 100}],
                    }
                ],
            }
        )
    )
    return WorkloadContract.from_spec(
        str(spec),
        {
            "compiler": "flydsl",
            "builder_symbol": "launch_gemm2",
            "source_relpath": "aiter/ops/flydsl/kernels/moe_2stage_a16wmix/gemm2.py",
        },
    )


@pytest.mark.parametrize(
    ("kernel_name", "weight_dtype"),
    [
        ("gemm2_a16w4_port_ne896_h3584_i384_bm32_tn128", "mxfp4"),
        ("gemm2_a16w4_int4_port_ne896_h3584_i384_bm32_tn128_xcd1", "int4"),
    ],
)
def test_contract_decodes_a16w4_moe_stage2_geometry(tmp_path, kernel_name, weight_dtype):
    contract = _a16w4_stage2_contract(tmp_path, kernel_name)

    assert contract is not None
    assert contract.logical_semantics == {
        "operator_family": "flydsl_a16wmix_moe_stage2",
        "experts": 896,
        "model_dim": 3584,
        "inter_dim": 384,
        "block_m": 32,
        "tile_n": 128,
        "weight_dtype": weight_dtype,
        "activation_dtype": "bf16",
        "epilogue": "routing_weighted_atomic_scatter",
    }


def test_contract_does_not_describe_reduce_epilogue_as_atomic_scatter(tmp_path):
    contract = _a16w4_stage2_contract(tmp_path, "gemm2_a16w4_port_ne896_h3584_i384_bm32_tn128_reduce_tk8")

    assert contract is not None
    assert contract.logical_semantics == {}


def test_contract_decodes_weighted_fp8_preshuffle_shapes(tmp_path):
    spec = tmp_path / "workload.json"
    cases = [
        {
            "dims": [[64 + index, 7168], [6144, 7168], [64 + index, 1], [6144, 1]],
            "dtypes": [
                "c10::Float8_e4m3fn",
                "c10::Float8_e4m3fn",
                "float",
                "float",
            ],
            "count": 10 + index,
            "weight": float(index),
        }
        for index in range(8)
    ]
    cases.append({"dims": [], "count": 1000, "weight": 1000.0})
    spec.write_text(
        json.dumps(
            {
                "schema": "workload-v1",
                "kernels": [{"name": "kernel_gemm_0", "cases": cases}],
            }
        )
    )

    contract = WorkloadContract.from_spec(
        str(spec),
        {
            "compiler": "flydsl",
            "builder_symbol": "compile_preshuffle_gemm",
            "source_relpath": "aiter/ops/flydsl/kernels/preshuffle_gemm.py",
        },
    )

    assert contract is not None
    assert len(contract.cases) == 8
    assert contract.cases[0]["dims"][0] == [64, 7168]
    assert contract.logical_semantics["operator_family"] == ("flydsl_fp8_preshuffle_gemm")
    assert contract.logical_semantics["shape_buckets"][0] == {
        "M": 71,
        "N": 6144,
        "K": 7168,
    }
    assert len(contract.logical_semantics["shape_buckets"]) == 8
    assert contract.logical_semantics["activation_dtype"] == "fp8_e4m3fn"
    assert contract.logical_semantics["weight_dtype"] == "fp8_e4m3fn_preshuffled"
    prompt = contract.prompt_suffix()
    assert '"total_case_count": 8' in prompt
    assert '"cases_are_representative": true' in prompt
    assert '"dims": [[71, 7168]' in prompt
    assert prompt.count("Build and benchmark the harness") == 1


def test_contract_reads_fp8_flavor_from_trace_dtypes(tmp_path):
    spec = tmp_path / "workload.json"
    case = {
        "dims": [[64, 7168], [6144, 7168], [64, 1], [6144, 1]],
        "dtypes": ["c10::Float8_e4m3fnuz", "c10::Float8_e4m3fnuz", "float", "float"],
        "count": 10,
        "weight": "unknown",
    }
    spec.write_text(json.dumps({"schema": "workload-v1", "kernels": [{"name": "kernel_gemm_0", "cases": [case]}]}))

    contract = WorkloadContract.from_spec(
        str(spec),
        {
            "compiler": "flydsl",
            "builder_symbol": "compile_preshuffle_gemm",
            "source_relpath": "aiter/ops/flydsl/kernels/preshuffle_gemm.py",
        },
    )

    assert contract is not None
    assert contract.logical_semantics["activation_dtype"] == "fp8_e4m3fnuz"
    assert contract.logical_semantics["weight_dtype"] == "fp8_e4m3fnuz_preshuffled"
    assert contract.logical_semantics["shape_buckets"] == [{"M": 64, "N": 6144, "K": 7168}]


def test_exact_contract_validates_every_case_beyond_prompt_limit(tmp_path):
    cases = [
        {
            "dims": [[index + 1, 16], [16, 16]],
            "dtypes": ["bfloat16", "bfloat16"],
            "count": index + 1,
            "weight": float(8 - index),
        }
        for index in range(8)
    ]
    spec = tmp_path / "workload.json"
    spec.write_text(
        json.dumps(
            {
                "schema": "workload-v1",
                "kernels": [{"name": "kernel", "cases": cases}],
            }
        )
    )
    contract = WorkloadContract.from_spec(str(spec), {})
    assert contract is not None
    (tmp_path / "baseline_timing.json").write_text(
        json.dumps(
            {
                "workload_aligned": True,
                "test_cases": [
                    {
                        **case,
                        "latency_ms": 1.0,
                    }
                    for case in cases
                ],
            }
        )
    )

    valid, reason = contract.validate_alignment(str(tmp_path))

    assert len(contract.cases) == 8
    assert valid is True
    assert "confirmed" in reason


def test_workload_contract_prefers_audited_declared_semantics(tmp_path):
    spec = tmp_path / "workload.json"
    spec.write_text(
        json.dumps(
            {
                "schema": "workload-v1",
                "kernels": [
                    {
                        "name": "custom_kernel",
                        "cases": [
                            {
                                "dims": [[64, 7168]],
                                "dtypes": ["bfloat16"],
                                "count": 10,
                            }
                        ],
                        "logical_semantics": {
                            "rows": 64,
                            "cols": 7168,
                            "qscheme": "per_token",
                        },
                    }
                ],
            }
        )
    )

    contract = WorkloadContract.from_spec(str(spec), {})

    assert contract is not None
    assert contract.logical_semantics == {
        "rows": 64,
        "cols": 7168,
        "qscheme": "per_token",
    }
