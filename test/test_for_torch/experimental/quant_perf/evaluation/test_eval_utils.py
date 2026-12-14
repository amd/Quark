#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for Quark Quant-Perf's offline GSM8K and throughput helpers."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from test_for_torch.experimental.quant_perf.testing import mock_vllm_parser as _mock_vllm_parser  # noqa: F401

from quark.experimental.torch.quant_perf.evaluation import execution, gsm8k, throughput
from quark.experimental.torch.quant_perf.runtime import backends as runtime_backends
from quark.experimental.torch.quant_perf.runtime.inference import get_backend
from quark.experimental.torch.quant_perf.session.spec import (
    EvalProfile,
    RuntimeContext,
    Spec,
)

pytestmark = pytest.mark.usefixtures("isolated_gpu_visibility")


@pytest.fixture(autouse=True)
def prepared_context(monkeypatch):
    monkeypatch.setattr(gsm8k, "prepare_eval_context", lambda model, profile, **kwargs: profile)


@pytest.mark.parametrize(
    "tokens,expected",
    [
        (["--trust-remote-code", "--no-trust-remote-code"], {"trust_remote_code": False}),
        (["--tensor_parallel_size=2", "-tp", "4"], {"tensor_parallel_size": 4}),
        (["--dtype", "auto", "--max-num-batched-tokens", "1k"], {"dtype": "auto", "max_num_batched_tokens": 1000}),
        (["--hf-overrides", '{"a": [1, 2], "b": false}'], {"hf_overrides": {"a": [1, 2], "b": False}}),
    ],
)
def test_native_vllm_request_preserves_explicit_settings(tokens, expected, mock_vllm_parser):
    parser = mock_vllm_parser((tokens, expected))
    from quark.experimental.torch.mix_precision.vllm_args import VllmArgs

    request = VllmArgs(tokens, defaults={"trust_remote_code": True, "dtype": "bfloat16"})
    restored = VllmArgs.from_dict(json.loads(json.dumps(request.to_dict())))
    actual = restored.resolve()
    assert actual == {"trust_remote_code": True, "dtype": "bfloat16", **expected}
    parser.parse_args.assert_called_once_with(tokens)
    assert restored.to_cli() == ["--trust-remote-code", "--dtype", "bfloat16", *tokens]
    if "hf_overrides" in expected:
        from quark.experimental.torch.quant_perf.session.spec import Spec

        mock_vllm_parser((["=".join(tokens)], expected))
        for extra in (tokens, [" ".join(tokens)], ["=".join(tokens)]):
            spec = Spec("model", "model", "vllm", "mi350x", "gfx950", 64, 32, None, vllm_extra_args=extra)
            assert spec.vllm_engine_options == expected


def test_native_parser_binds_selected_runtime_and_invalidates_cache(monkeypatch):
    from quark.experimental.torch.mix_precision import vllm_args

    calls = []
    monkeypatch.setattr(
        vllm_args.subprocess,
        "run",
        lambda command, **kwargs: (
            calls.append((command, kwargs))
            or subprocess.CompletedProcess(command, 0, 'QUARK_VLLM_ARGS={"values":{"tensor_parallel_size":3}}\n', "")
        ),
    )
    vllm_args.clear_vllm_args_cache()
    request = vllm_args.VllmArgs(["-tp", "3"])
    options = {"python_exe": "/candidate/python", "env": {"PYTHONPATH": "/selected/source"}}
    assert request.resolve(**options) == request.resolve(**options) == {"tensor_parallel_size": 3}
    assert len(calls) == 1
    assert calls[0][0][0] == options["python_exe"]
    assert calls[0][1]["env"]["PYTHONSAFEPATH"] == "1"
    assert calls[0][1]["env"]["PYTHONPATH"] == "/selected/source"
    vllm_args.clear_vllm_args_cache()
    request.resolve(**options)
    assert len(calls) == 2


def test_native_vllm_request_rejects_conflicting_execution_constraints(mock_vllm_parser):
    mock_vllm_parser((["--no-enforce-eager"], {"enforce_eager": False}))
    from quark.experimental.torch.mix_precision.vllm_args import VllmArgs

    with pytest.raises(ValueError, match="enforce.eager"):
        VllmArgs(["--no-enforce-eager"]).resolve(required={"enforce_eager": True})


@pytest.mark.parametrize("parser_module", ["vllm.utils.argparse_utils", "vllm.utils"])
def test_vllm_parser_adapter_suppresses_defaults_and_converts_errors(monkeypatch, parser_module):
    from quark.experimental.torch.mix_precision.vllm_args import _load_vllm_engine_cli_parser, parse_vllm_args

    def add_cli_args(parser):
        parser.add_argument("--seed", type=int, default=0)
        parser.add_argument("--trust-remote-code", action=argparse.BooleanOptionalAction, default=True)
        return parser

    vllm = ModuleType("vllm")
    vllm.EngineArgs = MagicMock(add_cli_args=add_cli_args)
    utils = ModuleType("vllm.utils")
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    monkeypatch.setitem(sys.modules, "vllm.utils", utils)
    monkeypatch.setitem(sys.modules, "vllm.utils.argparse_utils", None)
    parser_api = ModuleType(parser_module)
    parser_api.FlexibleArgumentParser = argparse.ArgumentParser
    monkeypatch.setitem(sys.modules, parser_module, parser_api)
    _load_vllm_engine_cli_parser.cache_clear()
    try:
        assert parse_vllm_args(["--seed=0"]) == {"seed": 0}
        assert parse_vllm_args(["--no-trust-remote-code"]) == {"trust_remote_code": False}
        with pytest.raises(ValueError, match="unrecognized arguments.*Server options.*--server-port"):
            parse_vllm_args(["--port=9001"])
        with pytest.raises(ValueError, match="Invalid vLLM engine arguments.*seed"):
            parse_vllm_args(["--seed=invalid"])
    finally:
        _load_vllm_engine_cli_parser.cache_clear()


def test_vllm_args_import_does_not_load_quantizer():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from quark.experimental.torch.mix_precision.vllm_args import VllmArgs; "
            "assert 'quark.experimental.torch.mix_precision.quantizer' not in sys.modules; "
            "assert 'vllm' not in sys.modules; assert VllmArgs().resolve() == {}",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def _llm_kwargs(script):
    vllm = ModuleType("vllm")
    executors = ModuleType("quark.experimental.torch.quant_perf.evaluation.vllm_executor")
    for name in ("PreparedUniProcExecutor", "PreparedMultiprocExecutor"):
        setattr(executors, name, type(name, (), {"__module__": executors.__name__}))
    vllm.LLM = llm = MagicMock(side_effect=StopIteration)
    vllm.SamplingParams = MagicMock()
    with patch.dict(os.environ), patch.dict(sys.modules, {"vllm": vllm, executors.__name__: executors}):
        with pytest.raises(StopIteration):
            exec(script, {"__name__": "__main__"})
    options = llm.call_args.kwargs
    executor = options.get("distributed_executor_backend")
    if isinstance(executor, type):
        options["distributed_executor_backend"] = f"{executor.__module__}.{executor.__name__}"
    return options


def _profile(**overrides):
    fields = dict(
        profile_id="gsm8k-chat-nothink-v1",
        profile_hash="hash",
        model_mode="chat",
        apply_chat_template=True,
        enable_thinking=False,
        detection_reason="chat_template",
    )
    fields.update(overrides)
    return EvalProfile(**fields)


def test_atom_perfopt_only_accuracy_uses_deployed_server(tmp_path):
    spec = Spec(
        model_dir="/models/Kimi-K3",
        base_model="/models/Kimi-K3",
        framework="atom",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=1024,
        osl=128,
        quant_strategy=None,
        skip_quantization=True,
        performance_mode="optimize",
        target_gain=1.01,
        server_extra_args=["-tp 8", "--gpu-memory-utilization 0.93"],
        eval_profile=_profile(),
        session_dir=str(tmp_path),
        runtime=RuntimeContext(
            runtime_python="/session/python",
            runtime_env={"PYTHONPATH": "/session/ATOM:/session/aiter"},
        ),
    )
    handle = MagicMock(port=8765)

    with (
        patch(
            "quark.experimental.torch.quant_perf.landing.atom_adapter.serve",
            return_value=handle,
        ) as serve,
        patch(
            "quark.experimental.torch.quant_perf.evaluation.gsm8k.gsm8k_eval_openai",
            return_value=0.81,
        ) as evaluate,
    ):
        score = get_backend("atom").evaluate(
            spec,
            spec.model_dir,
            num_questions=20,
            gpu_memory_utilization=0.77,
            request_cache_dir=tmp_path / "requests",
        )

    assert score == pytest.approx(0.81)
    server_args = serve.call_args.args[1].expanded_server_args
    assert server_args.count("--gpu-memory-utilization") == 1
    assert server_args[server_args.index("--gpu-memory-utilization") + 1] == "0.77"
    assert server_args[server_args.index("--default-chat-template-kwargs") + 1] == '{"enable_thinking":false}'
    assert evaluate.call_args.kwargs["num_questions"] == 20
    handle.stop.assert_called_once()


@pytest.mark.parametrize(
    "native_kwargs,expected",
    [
        ('{"foo":1}', '{"foo":1,"enable_thinking":false}'),
        ('{"enable_thinking":false}', '{"enable_thinking":false}'),
        ('{"enable_thinking":true}', None),
    ],
)
def test_atom_accuracy_merges_native_chat_template_kwargs(tmp_path, native_kwargs, expected):
    spec = Spec(
        model_dir="/models/Kimi-K3",
        base_model="/models/Kimi-K3",
        framework="atom",
        gpu_type="mi355x",
        gpu_arch="MI355X",
        isl=1024,
        osl=128,
        quant_strategy=None,
        skip_quantization=True,
        performance_mode="optimize",
        target_gain=1.01,
        server_extra_args=["-tp 8", f"--default-chat-template-kwargs '{native_kwargs}'"],
        eval_profile=_profile(),
        session_dir=str(tmp_path),
    )

    if expected is None:
        with pytest.raises(ValueError, match="enable_thinking differently from the frozen evaluation profile"):
            gsm8k._atom_accuracy_spec(spec, gpu_memory_utilization=0.77, runtime_env={})
        return
    server_args = gsm8k._atom_accuracy_spec(spec, gpu_memory_utilization=0.77, runtime_env={}).expanded_server_args
    last = len(server_args) - 1 - server_args[::-1].index("--default-chat-template-kwargs")
    assert server_args[last + 1] == expected


def test_completions_eval_loads_the_tokenizer_from_the_checkpoint_not_the_served_alias():
    profile = _profile(model_mode="base", apply_chat_template=False, detection_reason="no_chat_template")

    with patch.object(gsm8k, "_run_lm_eval", return_value=0.8) as run_lm_eval:
        gsm8k.gsm8k_eval_openai(
            "/models/Kimi-K3",
            host="0.0.0.0",
            port=8080,
            concurrency=64,
            profile=profile,
            served_model_name="kimi-k3",
        )

    command = run_lm_eval.call_args.kwargs["command"]
    model_args = dict(item.split("=", 1) for item in command[command.index("--model_args") + 1].split(","))
    assert command[command.index("--model") + 1] == "local-completions"
    assert model_args["model"] == "kimi-k3"
    assert model_args["tokenizer"] == "/models/Kimi-K3"


def _write_w4a4_moe_config(model_dir: Path) -> None:
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "num_experts": 256,
                "quantization_config": {
                    "global_quant_config": {
                        "weight": {"dtype": "fp4"},
                        "input_tensors": {"dtype": "fp4"},
                    }
                },
            }
        )
    )


@pytest.mark.parametrize(
    ("dtype", "expected"),
    [
        ("fp4", True),
        ("mxfp4", True),
        ("fp8_e4m3fn", False),
    ],
)
def test_is_mxfp4_model_detects_weight_dtype(tmp_path, dtype, expected):
    cfg = {"quantization_config": {"global_quant_config": {"weight": {"dtype": dtype}}}}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    assert runtime_backends.is_mxfp4_model(str(tmp_path)) is expected


def test_is_mxfp4_model_returns_false_without_config(tmp_path):
    assert runtime_backends.is_mxfp4_model(str(tmp_path)) is False
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))
    assert runtime_backends.is_mxfp4_model(str(tmp_path)) is False


def test_is_w4a8_mxfp4_model_detects_static_fp8_activation(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "quantization_config": {
                    "global_quant_config": {
                        "weight": {"dtype": "fp4"},
                        "input_tensors": {
                            "dtype": "fp8_e4m3",
                            "qscheme": "per_tensor",
                            "is_dynamic": False,
                        },
                    }
                }
            }
        )
    )

    assert runtime_backends.is_w4a8_mxfp4_model(str(tmp_path)) is True


def test_aiter_w4a4_moe_uses_safe_single_k_runtime(tmp_path):
    _write_w4a4_moe_config(tmp_path)

    env = {"AITER_KSPLIT": "4"}
    runtime_backends.configure_aiter_mxfp4_moe_ksplit(env, str(tmp_path), "aiter")
    assert env["AITER_KSPLIT"] == "1"

    env = {}
    runtime_backends.configure_aiter_mxfp4_moe_ksplit(env, str(tmp_path), "flydsl")
    assert "AITER_KSPLIT" not in env

    config = json.loads((tmp_path / "config.json").read_text())
    config["quantization_config"]["global_quant_config"]["input_tensors"]["dtype"] = "fp8_e4m3"
    (tmp_path / "config.json").write_text(json.dumps(config))
    env = {}
    runtime_backends.configure_aiter_mxfp4_moe_ksplit(env, str(tmp_path), "aiter")
    assert "AITER_KSPLIT" not in env

    config["model_type"] = "qwen3"
    config.pop("num_experts")
    config["quantization_config"]["global_quant_config"]["input_tensors"]["dtype"] = "fp4"
    (tmp_path / "config.json").write_text(json.dumps(config))
    env = {}
    runtime_backends.configure_aiter_mxfp4_moe_ksplit(env, str(tmp_path), "aiter")
    assert "AITER_KSPLIT" not in env


@pytest.mark.parametrize(
    "metadata,weight_dtype,expected",
    [
        ({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}, "fp4", False),
        ({"model_type": "qwen3_moe", "num_experts": 128}, "fp4", True),
        ({"model_type": "deepseek_v3", "n_routed_experts": 256}, "fp4", True),
        ({"text_config": {"model_type": "deepseek_v3", "n_routed_experts": 256}}, "fp4", True),
        ({"text_config": {"model_type": "deepseek_v3"}, "n_routed_experts": 256}, "fp4", True),
        ({"model_type": "deepseek_v3", "n_routed_experts": 256}, "fp8_e4m3", False),
    ],
)
def test_mxfp4_moe_detection_requires_experts_and_fp4(tmp_path, metadata, weight_dtype, expected):
    config = {
        **metadata,
        "quantization_config": {
            "global_quant_config": {
                "weight": {"dtype": weight_dtype},
                "input_tensors": {"dtype": "fp8_e4m3"},
            }
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert runtime_backends.is_mxfp4_moe_model(str(tmp_path)) is expected


def test_dense_asm_backend_preserves_aiter_for_non_moe_model():
    env = {
        "QUARK_QUANT_PERF_MXFP4_GEMM_BACKEND": "asm",
        "VLLM_ROCM_MXFP4_GEMM_BACKEND": "triton",
        "VLLM_ROCM_USE_AITER_FP4_ASM_GEMM": "1",
    }

    backend = runtime_backends.configure_mxfp4_runtime_env(
        env,
        enable_aiter_moe=False,
        select_mxfp4_moe_backend=False,
    )

    assert backend == ""
    assert env["VLLM_ROCM_USE_AITER"] == "1"
    assert env["VLLM_ROCM_USE_AITER_FP4_ASM_GEMM"] == "1"


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"num_experts": 8}, True),
        ({"text_config": {"n_routed_experts": 256}}, True),
        ({"model_type": "qwen3_5_moe"}, True),
        ({"model_type": "llama"}, False),
    ],
)
def test_is_moe_model_detects_expert_layers_whatever_their_precision(tmp_path, config, expected):
    (tmp_path / "config.json").write_text(json.dumps(config))

    assert runtime_backends.is_moe_model(str(tmp_path)) is expected


def test_is_moe_model_returns_false_without_config(tmp_path):
    assert runtime_backends.is_moe_model(str(tmp_path)) is False


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"text_config": {"hidden_activation": "gelu_pytorch_tanh"}, "hidden_act": "silu"}, "gelu_pytorch_tanh"),
        ({"hidden_act": "SiLU"}, "silu"),
        ({"num_experts": 8}, ""),
        (["not", "a", "config"], ""),
    ],
)
def test_hidden_activation_prefers_the_text_config(tmp_path, config, expected):
    (tmp_path / "config.json").write_text(json.dumps(config))

    assert runtime_backends.hidden_activation(str(tmp_path)) == expected


def test_hidden_activation_is_empty_without_config(tmp_path):
    assert runtime_backends.hidden_activation(str(tmp_path)) == ""


def test_aiter_runtime_is_enabled_for_moe_models_without_mxfp4_experts():
    env: dict[str, str] = {}

    backend = runtime_backends.configure_mxfp4_runtime_env(
        env,
        enable_aiter_moe=False,
        select_mxfp4_moe_backend=False,
        has_experts=True,
    )

    assert backend == ""
    assert env["VLLM_ROCM_USE_AITER"] == "1"
    assert "VLLM_ROCM_USE_AITER_MOE" not in env


@pytest.mark.parametrize(
    ("expert_activation", "expected_aiter", "expected_aiter_moe"),
    [("gelu_pytorch_tanh", None, "0"), ("gelu_tanh", None, "0"), ("silu", "1", None)],
)
def test_auto_moe_backend_keeps_aiter_off_for_experts_it_cannot_run(
    expert_activation, expected_aiter, expected_aiter_moe
):
    env = {"VLLM_ROCM_USE_AITER": "1"}

    runtime_backends.configure_mxfp4_runtime_env(
        env,
        enable_aiter_moe=False,
        select_mxfp4_moe_backend=False,
        has_experts=True,
        expert_activation=expert_activation,
    )

    assert env.get("VLLM_ROCM_USE_AITER") == expected_aiter
    assert env.get("VLLM_ROCM_USE_AITER_MOE") == expected_aiter_moe


@pytest.mark.parametrize(
    "dense_backend",
    [
        {"QUARK_QUANT_PERF_MXFP4_GEMM_BACKEND": "flydsl"},
        {"QUARK_QUANT_PERF_MXFP4_GEMM_BACKEND": "asm"},
        {"QUARK_QUANT_PERF_W4A8_GEMM_BACKEND": "flydsl"},
    ],
    ids=["mxfp4-flydsl", "mxfp4-asm", "w4a8-flydsl"],
)
def test_dense_aiter_backend_keeps_aiter_moe_off_for_experts_it_cannot_run(dense_backend):
    env = {"VLLM_ROCM_USE_AITER": "1", "VLLM_ROCM_USE_AITER_MOE": "1", **dense_backend}

    runtime_backends.configure_mxfp4_runtime_env(
        env,
        enable_aiter_moe=False,
        select_mxfp4_moe_backend=False,
        has_experts=True,
        expert_activation="gelu_pytorch_tanh",
    )

    assert env["VLLM_ROCM_USE_AITER"] == "1"
    assert env["VLLM_ROCM_USE_AITER_MOE"] == "0"


def test_aiter_runtime_is_not_enabled_for_dense_models_that_do_not_require_it():
    env = {"VLLM_ROCM_USE_AITER": "1"}

    runtime_backends.configure_mxfp4_runtime_env(
        env,
        enable_aiter_moe=False,
        select_mxfp4_moe_backend=False,
    )

    assert "VLLM_ROCM_USE_AITER" not in env


@pytest.mark.parametrize("uses_mxfp4_moe", [False, True], ids=["original", "exported"])
def test_auto_moe_backend_gives_original_and_exported_model_the_same_aiter_runtime(uses_mxfp4_moe):
    env: dict[str, str] = {}

    runtime_backends.configure_mxfp4_runtime_env(
        env,
        enable_aiter_moe=uses_mxfp4_moe,
        select_mxfp4_moe_backend=uses_mxfp4_moe,
        moe_backend="auto",
        has_experts=True,
    )

    assert env["VLLM_ROCM_USE_AITER"] == "1"


@pytest.mark.parametrize(
    ("uses_mxfp4_moe", "moe_backend", "expected_aiter", "expected_aiter_moe"),
    [
        (False, "triton", None, "0"),
        (False, "emulation", None, "0"),
        (False, "aiter", "1", "1"),
        (True, "triton", "1", "0"),
        (True, "aiter", "1", "1"),
    ],
    ids=["original-triton", "original-emulation", "original-aiter", "exported-triton", "exported-aiter"],
)
def test_explicit_moe_backend_keeps_the_previous_aiter_policy(
    uses_mxfp4_moe, moe_backend, expected_aiter, expected_aiter_moe
):
    env: dict[str, str] = {}

    runtime_backends.configure_mxfp4_runtime_env(
        env,
        enable_aiter_moe=uses_mxfp4_moe,
        select_mxfp4_moe_backend=uses_mxfp4_moe,
        moe_backend=moe_backend,
        has_experts=True,
    )

    assert env.get("VLLM_ROCM_USE_AITER") == expected_aiter
    assert env.get("VLLM_ROCM_USE_AITER_MOE") == expected_aiter_moe


@pytest.mark.parametrize(
    ("requested", "vllm_options", "expected"),
    [
        ("triton", {"moe_backend": "aiter"}, "triton"),
        ("", {"moe_backend": "triton"}, "triton"),
        ("", {"moe_backend": None}, ""),
        ("", {}, ""),
    ],
)
def test_effective_moe_backend_falls_back_to_the_vllm_args(requested, vllm_options, expected):
    assert runtime_backends.effective_moe_backend(requested, vllm_options) == expected


@pytest.mark.parametrize(
    ("task", "score"),
    [
        ("gsm8k", 0.83),
        ("gsm8k_cot_zeroshot", 0.75),
    ],
)
def test_read_gsm8k_score_accepts_task_variants(
    tmp_path,
    task,
    score,
):
    data = {"results": {task: {"exact_match,flexible-extract": score}}}
    (tmp_path / "results.json").write_text(json.dumps(data))
    assert gsm8k.read_gsm8k_score(tmp_path) == pytest.approx(score)


def test_read_gsm8k_score_uses_newest_result_file(tmp_path):
    older = tmp_path / "older" / "results.json"
    newer = tmp_path / "newer" / "results.json"
    older.parent.mkdir()
    newer.parent.mkdir()
    older.write_text(json.dumps({"results": {"gsm8k": {"exact_match,flexible-extract": 0.1}}}))
    newer.write_text(json.dumps({"results": {"gsm8k": {"exact_match,flexible-extract": 0.9}}}))
    os.utime(older, (1, 1))
    os.utime(newer, (2, 2))

    with patch.object(Path, "rglob", return_value=[older, newer]):
        assert gsm8k.read_gsm8k_score(tmp_path) == pytest.approx(0.9)


def test_read_gsm8k_score_rejects_missing_results(tmp_path):
    with pytest.raises(RuntimeError, match="no results"):
        gsm8k.read_gsm8k_score(tmp_path)


def test_read_gsm8k_score_rejects_non_gsm8k_results(tmp_path):
    data = {"results": {"other_task": {"exact_match,flexible-extract": 0.5}}}
    (tmp_path / "results.json").write_text(json.dumps(data))
    with pytest.raises(RuntimeError, match="no gsm8k task"):
        gsm8k.read_gsm8k_score(tmp_path)


def test_run_isolated_subprocess_terminates_process_group_on_timeout():
    process = MagicMock()
    process.pid = 1234
    process.communicate.side_effect = [
        subprocess.TimeoutExpired(["python"], 1),
        ("complete stdout", "complete stderr"),
    ]

    with (
        patch.object(execution.subprocess, "Popen", return_value=process) as popen,
        patch.object(execution.os, "killpg") as killpg,
        pytest.raises(subprocess.TimeoutExpired) as exc_info,
    ):
        execution.run_isolated_subprocess(
            ["python", "-c", "pass"],
            timeout=1,
            env={"KEY": "value"},
        )

    assert popen.call_args.kwargs["start_new_session"] is True
    killpg.assert_called_once_with(process.pid, signal.SIGTERM)
    assert exc_info.value.stdout == "complete stdout"
    assert exc_info.value.stderr == "complete stderr"


def test_run_isolated_subprocess_can_inherit_output_streams():
    process = MagicMock()
    process.returncode = 0
    process.communicate.return_value = (None, None)

    with patch.object(execution.subprocess, "Popen", return_value=process) as popen:
        result = execution.run_isolated_subprocess(
            ["python", "-c", "pass"],
            timeout=1,
            capture_output=False,
        )

    assert popen.call_args.kwargs["stdout"] is None
    assert popen.call_args.kwargs["stderr"] is None
    assert result.stdout == ""
    assert result.stderr == ""


def test_run_isolated_subprocess_output_file_is_not_held_open_by_a_leftover_process(tmp_path):
    log = tmp_path / "command.log"
    leaves_a_process = "import subprocess, sys; print(subprocess.Popen(['sleep', '60']).pid, flush=True); print('done', file=sys.stderr)"

    started = time.monotonic()
    result = execution.run_isolated_subprocess([sys.executable, "-c", leaves_a_process], timeout=30, output_path=log)
    elapsed = time.monotonic() - started

    leftover, message = log.read_text().split()
    os.kill(int(leftover), signal.SIGKILL)
    assert elapsed < 20
    assert result.returncode == 0
    assert (result.stdout, result.stderr) == ("", "")
    assert message == "done"


@pytest.mark.parametrize("marker", ["", "managed", "managed" * 3, "unknown", "managedunknown", "managedmanage"])
def test_remove_stale_aiter_jit_locks_is_scoped_to_lock_files(tmp_path, marker):
    jit_dir = tmp_path / "aiter_jit"
    outer_lock = jit_dir / "build" / "lock_module_quant"
    inner_lock = jit_dir / "build" / "module_quant" / "build" / "lock"
    compiled_object = jit_dir / "build" / "module_quant" / "build" / "kernel.o"
    outer_lock.parent.mkdir(parents=True)
    inner_lock.parent.mkdir(parents=True)
    outer_lock.touch()
    inner_lock.touch()
    compiled_object.write_bytes(b"object")

    env = {"AITER_JIT_DIR": str(jit_dir)}
    lease = jit_dir / ".quant-perf-lease"
    lease.write_text(marker)
    inode = lease.stat().st_ino
    for invocation in range(4):
        outer_lock.touch()
        inner_lock.touch()
        with execution.aiter_cache_lease(env):
            managed = invocation > 0 or marker in {"managed", "managed" * 3}
            assert outer_lock.exists() is not managed
            assert inner_lock.exists() is not managed
            assert lease.read_text() == "managed"
            assert lease.stat().st_ino == inode
            assert compiled_object.read_bytes() == b"object"


def test_aiter_cache_lease_preserves_active_compilation_lock(tmp_path):
    env = {"AITER_JIT_DIR": str(tmp_path)}
    path = tmp_path / "build" / "lock_active"
    path.parent.mkdir()
    with execution.aiter_cache_lease(env):
        path.touch()
        with execution.aiter_cache_lease(env):
            assert path.exists()


def test_vllm_cache_uses_selected_environment_and_runtime(tmp_path):
    env = {"QUARK_QUANT_PERF_VLLM_CACHE_BASE": str(tmp_path / "cache"), "PYTHONPATH": "/first/runtime"}
    first = execution.configure_vllm_cache_env(env, str(tmp_path))
    env["PYTHONPATH"] = "/second/runtime"
    second = execution.configure_vllm_cache_env(env, str(tmp_path))
    assert first != second
    assert Path(second).is_relative_to(tmp_path / "cache")


def test_model_startup_timeout_scales_with_checkpoint_size(tmp_path):
    shard = tmp_path / "model-00001-of-00001.safetensors"
    with shard.open("wb") as handle:
        handle.truncate(700 * 1024**3)

    assert (
        execution.model_startup_timeout_s(
            str(tmp_path),
            minimum_s=600,
        )
        == 3100
    )


def test_gsm8k_rejects_invalid_preparation_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("QUARK_QUANT_PERF_PREPARATION_TIMEOUT_S", "nan")
    with pytest.raises(gsm8k.EvaluationFailure, match="finite positive") as error:
        gsm8k.gsm8k_eval_offline(str(tmp_path), profile=_profile())
    assert error.value.phase == "preparation"


@pytest.mark.parametrize("phase", ["preparation", "evaluation"])
def test_gsm8k_timeout_guidance_preserves_diagnostics(tmp_path, monkeypatch, phase):
    def timeout(*args, **kwargs):
        raise execution.EvaluationTimeout(["eval"], 10, phase, 10, stderr="worker detail")

    monkeypatch.setattr(gsm8k, "run_isolated_subprocess", timeout)
    with pytest.raises(gsm8k.EvaluationFailure) as error:
        gsm8k.gsm8k_eval_offline(str(tmp_path), profile=_profile())
    assert "worker detail" in error.value.stderr
    assert ("QUARK_QUANT_PERF_PREPARATION_TIMEOUT_S" in error.value.stderr) == (phase == "preparation")


def test_gsm8k_passes_explicit_runtime_settings(tmp_path, mock_vllm_parser):
    mock_vllm_parser((["--dtype=bfloat16", "--seed=0"], {"dtype": "bfloat16", "seed": 0}))
    _write_w4a4_moe_config(tmp_path)
    with (
        patch(
            "quark.experimental.torch.quant_perf.evaluation.gsm8k.is_mxfp4_moe_model",
            return_value=True,
        ),
        patch("quark.experimental.torch.quant_perf.runtime.backends.mxfp4_moe_backend", return_value="aiter"),
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.run_isolated_subprocess") as mock_run,
        patch(
            "quark.experimental.torch.quant_perf.evaluation.gsm8k.read_gsm8k_score",
            return_value=0.8,
        ),
    ):
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = ""
        mock_run.return_value.stderr = ""

        gsm8k.gsm8k_eval_offline(
            str(tmp_path),
            num_questions=1,
            profile=_profile(),
            moe_backend="triton",
            kv_cache_dtype="fp8",
            vllm_args=["--dtype=bfloat16", "--seed=0"],
            output_dir=tmp_path,
        )

    env = mock_run.call_args.kwargs["env"]
    argv = mock_run.call_args.args[0]
    model_args = json.loads(argv[argv.index("--model_args") + 1])
    assert model_args["moe_backend"] == "triton"
    assert model_args["kv_cache_dtype"] == "fp8"
    from quark.experimental.torch.mix_precision.vllm_args import VllmArgs

    payload = json.loads((tmp_path / "vllm_args.json").read_text())
    options = VllmArgs.from_dict(payload["request"]).resolve(required=payload["required"])
    assert options["dtype"] == "bfloat16" and options["seed"] == 0
    assert "AITER_KSPLIT" not in env


@pytest.mark.parametrize(
    ("moe_backend", "vllm_args"),
    [("triton", []), ("", ["--moe-backend=triton"])],
    ids=["argument", "vllm-args"],
)
def test_gsm8k_takes_the_moe_backend_from_vllm_args_like_normal_evaluation(
    tmp_path, mock_vllm_parser, moe_backend, vllm_args
):
    # Repair evaluation passes the backend only through vllm_args; it must get the same environment.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mixtral", "num_local_experts": 8}))
    if vllm_args:
        mock_vllm_parser((vllm_args, {"moe_backend": "triton"}))
    with (
        patch.dict(os.environ, {"VLLM_ROCM_USE_AITER": "1"}, clear=False),
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.run_isolated_subprocess") as mock_run,
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.read_gsm8k_score", return_value=0.8),
    ):
        mock_run.return_value.returncode = 0
        gsm8k.gsm8k_eval_offline(
            str(tmp_path), num_questions=1, profile=_profile(), moe_backend=moe_backend, vllm_args=vllm_args
        )

    env = mock_run.call_args.kwargs["env"]
    assert "VLLM_ROCM_USE_AITER" not in env
    assert env["VLLM_ROCM_USE_AITER_MOE"] == "0"


@pytest.mark.parametrize(
    ("moe_backend", "vllm_args"),
    [("triton", []), ("", ["--moe-backend=triton"])],
    ids=["argument", "vllm-args"],
)
def test_throughput_takes_the_moe_backend_from_vllm_args(tmp_path, mock_vllm_parser, moe_backend, vllm_args):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "mixtral", "num_local_experts": 8}))
    if vllm_args:
        mock_vllm_parser((vllm_args, {"moe_backend": "triton"}))
    with (
        patch.dict(os.environ, {"VLLM_ROCM_USE_AITER": "1"}, clear=False),
        patch("quark.experimental.torch.quant_perf.evaluation.throughput.run_isolated_subprocess") as mock_run,
    ):
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = "THROUGHPUT=123.0\n"
        mock_run.return_value.stderr = ""
        throughput.throughput_benchmark(
            str(tmp_path), isl=1, osl=1, num_prompts=1, concurrency=1, moe_backend=moe_backend, vllm_args=vllm_args
        )

    env = mock_run.call_args.kwargs["env"]
    assert "VLLM_ROCM_USE_AITER" not in env
    assert env["VLLM_ROCM_USE_AITER_MOE"] == "0"


def test_gsm8k_aiter_backend_uses_safe_single_k_with_cuda_graphs(tmp_path):
    _write_w4a4_moe_config(tmp_path)
    with (
        patch.dict(os.environ, {"VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE": "1"}, clear=False),
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.is_mxfp4_moe_model", return_value=True),
    ):
        with patch("quark.experimental.torch.quant_perf.runtime.backends.mxfp4_moe_backend", return_value="aiter"):
            with patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.run_isolated_subprocess") as mock_run:
                mock_run.return_value.returncode = 0
                with patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.read_gsm8k_score", return_value=0.8):
                    gsm8k.gsm8k_eval_offline(
                        str(tmp_path),
                        num_questions=1,
                        profile=_profile(),
                    )

    env = mock_run.call_args.kwargs["env"]
    argv = mock_run.call_args.args[0]
    model_args = json.loads(argv[argv.index("--model_args") + 1])
    assert "VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE" not in env
    assert not model_args.get("enforce_eager", False)
    assert "compilation_config=" not in model_args
    assert env["AITER_KSPLIT"] == "1"


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "deepseek_v4"])
@pytest.mark.parametrize(
    ("backend", "disable_aiter_moe", "moe_enabled"),
    [("", False, "1"), ("", True, "0"), ("triton", False, "0"), ("triton", True, "0"), ("aiter", True, "1")],
)
def test_gsm8k_preserves_aiter_for_sparse_attention_with_moe_override(
    tmp_path, model_type, backend, disable_aiter_moe, moe_enabled
):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "quantization_config": {
                    "quant_method": "fp8",
                    "weight_block_size": [128, 128],
                },
            }
        )
    )
    runtime_env = {
        "VLLM_ROCM_USE_AITER": "1",
    }
    if disable_aiter_moe:
        runtime_env["VLLM_ROCM_USE_AITER_MOE"] = "0"
    with (
        patch("quark.experimental.torch.quant_perf.runtime.backends.mxfp4_moe_backend", return_value="flydsl"),
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.run_isolated_subprocess") as mock_run,
        patch(
            "quark.experimental.torch.quant_perf.evaluation.gsm8k.read_gsm8k_score",
            return_value=0.8,
        ),
    ):
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = ""
        mock_run.return_value.stderr = ""

        gsm8k.gsm8k_eval_offline(
            str(tmp_path),
            num_questions=1,
            profile=_profile(),
            runtime_env=runtime_env,
            moe_backend=backend,
        )

    env = mock_run.call_args.kwargs["env"]
    argv = mock_run.call_args.args[0]
    model_args = json.loads(argv[argv.index("--model_args") + 1])
    assert env["VLLM_ROCM_USE_AITER"] == "1"
    assert env["VLLM_ROCM_USE_AITER_MOE"] == moe_enabled
    assert "VLLM_ROCM_USE_AITER_FLYDSL_MOE" not in env
    assert "AITER_FLYDSL_FORCE" not in env
    assert "AITER_KSPLIT" not in env
    assert "enable_prefix_caching=False" not in model_args
    assert not model_args.get("enforce_eager", False)
    assert "compilation_config=" not in model_args


@pytest.mark.parametrize("tp,pp", [(1, 1), (8, 1), (1, 2)])
@pytest.mark.parametrize("trust_remote_code", [False, True])
def test_gsm8k_uses_native_backend_and_session_runtime(tp, pp, trust_remote_code, tmp_path, mock_vllm_parser):
    tokens = ["--max-model-len=auto", f"--pipeline-parallel-size={pp}"]
    mock_vllm_parser((tokens, {"max_model_len": -1, "pipeline_parallel_size": pp}))
    with (
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.is_mxfp4_moe_model", return_value=False),
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.run_isolated_subprocess") as mock_run,
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.read_gsm8k_score", return_value=0.8),
    ):
        mock_run.return_value.returncode = 0
        gsm8k.gsm8k_eval_offline(
            "model",
            num_questions=1,
            tp=tp,
            profile=_profile(),
            runtime_python="/session/venv/bin/python",
            runtime_env={"PYTHONPATH": "/session/overlay"},
            trust_remote_code=trust_remote_code,
            vllm_args=tokens,
            output_dir=tmp_path,
        )

    payload = json.loads((tmp_path / "vllm_args.json").read_text())
    assert gsm8k.VllmArgs.from_dict(payload["request"]).resolve()["max_model_len"] == _profile().max_model_len
    cmd = mock_run.call_args.args[0]
    env = mock_run.call_args.kwargs["env"]
    launcher = "quark.experimental.torch.quant_perf.evaluation.lm_eval_launcher"
    assert cmd[:5] == ["/session/venv/bin/python", "-m", launcher, "--model", "quark-prepared-vllm"]
    executor = "PreparedUniProcExecutor" if tp * pp == 1 else "PreparedMultiprocExecutor"
    model_args = json.loads(cmd[cmd.index("--model_args") + 1])
    assert model_args["distributed_executor_backend"].endswith(f"evaluation.vllm_executor.{executor}")
    assert model_args["trust_remote_code"] is trust_remote_code
    assert env["PYTHONPATH"] == "/session/overlay"
    assert env["ROCR_VISIBLE_DEVICES"] == ",".join(str(i) for i in range(tp * pp))


def test_throughput_aiter_backend_uses_safe_single_k_with_cuda_graphs(tmp_path):
    _write_w4a4_moe_config(tmp_path)
    with (
        patch.dict(os.environ, {"VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE": "1"}, clear=False),
        patch("quark.experimental.torch.quant_perf.evaluation.throughput.is_mxfp4_moe_model", return_value=True),
    ):
        with patch("quark.experimental.torch.quant_perf.runtime.backends.mxfp4_moe_backend", return_value="aiter"):
            with patch("quark.experimental.torch.quant_perf.evaluation.throughput.run_isolated_subprocess") as mock_run:
                mock_run.return_value.returncode = 0
                mock_run.return_value.stdout = "THROUGHPUT=123.0\n"
                mock_run.return_value.stderr = ""
                throughput.throughput_benchmark(str(tmp_path), isl=1, osl=1, num_prompts=1, concurrency=1)

    env = mock_run.call_args.kwargs["env"]
    script = mock_run.call_args.args[0][2]
    assert "VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE" not in env
    assert "enforce_eager=True" not in script
    assert "compilation_config=" not in script
    assert env["AITER_KSPLIT"] == "1"


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "deepseek_v4"])
def test_throughput_preserves_aiter_for_fp8_sparse_attention(tmp_path, model_type):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "quantization_config": {
                    "quant_method": "fp8",
                },
            }
        )
    )
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("quark.experimental.torch.quant_perf.runtime.backends.mxfp4_moe_backend", return_value="flydsl"),
        patch("quark.experimental.torch.quant_perf.evaluation.throughput.run_isolated_subprocess") as mock_run,
    ):
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = "THROUGHPUT=123.0\n"
        mock_run.return_value.stderr = ""

        throughput.throughput_benchmark(
            str(tmp_path),
            isl=1,
            osl=1,
            num_prompts=1,
            concurrency=1,
        )

    env = mock_run.call_args.kwargs["env"]
    script = mock_run.call_args.args[0][2]
    assert env["VLLM_ROCM_USE_AITER"] == "1"
    assert env["VLLM_ROCM_USE_AITER_MOE"] == "1"
    assert "VLLM_ROCM_USE_AITER_FLYDSL_MOE" not in env
    assert "AITER_FLYDSL_FORCE" not in env
    assert "AITER_KSPLIT" not in env
    assert "moe_backend='aiter'" not in script
    assert "compilation_config=" not in script


def test_throughput_uses_session_runtime_python_and_env():
    with (
        patch("quark.experimental.torch.quant_perf.evaluation.throughput.is_mxfp4_moe_model", return_value=False),
        patch("quark.experimental.torch.quant_perf.evaluation.throughput.run_isolated_subprocess") as mock_run,
    ):
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = "THROUGHPUT=123.0\n"
        mock_run.return_value.stderr = ""
        throughput.throughput_benchmark(
            "model",
            isl=1,
            osl=1,
            num_prompts=1,
            concurrency=1,
            runtime_python="/session/venv/bin/python",
            runtime_env={"PYTHONPATH": "/session/overlay"},
        )

    cmd = mock_run.call_args.args[0]
    env = mock_run.call_args.kwargs["env"]
    assert cmd[:2] == ["/session/venv/bin/python", "-c"]
    assert env["PYTHONPATH"] == "/session/overlay"


def test_gsm8k_flydsl_backend_uses_tuned_aiter_with_cuda_graphs():
    with (
        patch.dict(
            os.environ,
            {
                "AITER_CONFIG_FMOE": "/configs/qwen35.csv",
                "VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE": "1",
            },
            clear=False,
        ),
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.is_mxfp4_moe_model", return_value=True),
    ):
        with patch("quark.experimental.torch.quant_perf.runtime.backends.mxfp4_moe_backend", return_value="flydsl"):
            with patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.run_isolated_subprocess") as mock_run:
                mock_run.return_value.returncode = 0
                with patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.read_gsm8k_score", return_value=0.8):
                    gsm8k.gsm8k_eval_offline(
                        "model",
                        num_questions=1,
                        profile=_profile(),
                    )

    env = mock_run.call_args.kwargs["env"]
    cmd = mock_run.call_args.args[0]
    model_args = json.loads(cmd[cmd.index("--model_args") + 1])
    assert env["AITER_CONFIG_FMOE"] == "/configs/qwen35.csv"
    assert env["AITER_FLYDSL_FORCE"] == "1"
    assert env["VLLM_ROCM_USE_AITER"] == "1"
    assert env["VLLM_ROCM_USE_AITER_MOE"] == "1"
    assert env["VLLM_ROCM_USE_AITER_FLYDSL_MOE"] == "1"
    assert "VLLM_ROCM_USE_AITER_TRITON_FUSED_MOE" not in env
    assert model_args["moe_backend"] == "aiter"
    assert model_args["enable_prefix_caching"] is False
    assert not model_args.get("enforce_eager", False)


def test_vllm_cache_root_isolated_by_checkpoint_quant_config(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "quantization_config": {"layer_quant_config": {"self_attn": {"scheme": "mxfp4"}}},
            }
        )
    )
    (second / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "quantization_config": {"layer_quant_config": {"self_attn": {"scheme": "mxfp4_fp8"}}},
            }
        )
    )

    first_env = {}
    second_env = {}
    execution.configure_vllm_cache_env(first_env, str(first))
    execution.configure_vllm_cache_env(second_env, str(second))

    assert first_env["VLLM_CACHE_ROOT"] != second_env["VLLM_CACHE_ROOT"]
    assert first_env["VLLM_CACHE_ROOT"].startswith("/tmp/quark_quant_perf_vllm_cache/")
    assert second_env["VLLM_CACHE_ROOT"].startswith("/tmp/quark_quant_perf_vllm_cache/")


def test_accuracy_and_throughput_share_cache_for_same_checkpoint(tmp_path):
    model = tmp_path / "quant_ckpt"
    model.mkdir()
    (model / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_5_moe",
                "quantization_config": {"layer_quant_config": {"self_attn": {"scheme": "mxfp4_fp8"}}},
            }
        )
    )
    cache_roots = []

    def run(*_args, **kwargs):
        cache_roots.append(kwargs["env"]["VLLM_CACHE_ROOT"])
        return subprocess.CompletedProcess(
            ["test"],
            returncode=0,
            stdout="THROUGHPUT=123.0\n",
            stderr="",
        )

    with (
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.is_mxfp4_moe_model", return_value=False),
        patch(
            "quark.experimental.torch.quant_perf.evaluation.throughput.is_mxfp4_moe_model",
            return_value=False,
        ),
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.run_isolated_subprocess", side_effect=run),
        patch("quark.experimental.torch.quant_perf.evaluation.throughput.run_isolated_subprocess", side_effect=run),
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.read_gsm8k_score", return_value=0.8),
    ):
        gsm8k.gsm8k_eval_offline(
            str(model),
            num_questions=1,
            profile=_profile(),
        )
        throughput.throughput_benchmark(
            str(model),
            isl=1,
            osl=1,
            num_prompts=1,
            concurrency=1,
        )

    assert cache_roots[0] == cache_roots[1]


def test_throughput_flydsl_backend_uses_tuned_aiter_with_cuda_graphs():
    with (
        patch.dict(
            os.environ,
            {"AITER_CONFIG_FMOE": "/configs/qwen35.csv"},
            clear=False,
        ),
        patch("quark.experimental.torch.quant_perf.evaluation.throughput.is_mxfp4_moe_model", return_value=True),
    ):
        with patch("quark.experimental.torch.quant_perf.runtime.backends.mxfp4_moe_backend", return_value="flydsl"):
            with patch("quark.experimental.torch.quant_perf.evaluation.throughput.run_isolated_subprocess") as mock_run:
                mock_run.return_value.returncode = 0
                mock_run.return_value.stdout = "THROUGHPUT=123.0\n"
                mock_run.return_value.stderr = ""
                throughput.throughput_benchmark("model", isl=1, osl=1, num_prompts=1, concurrency=1)

    env = mock_run.call_args.kwargs["env"]
    script = mock_run.call_args.args[0][2]
    assert env["AITER_CONFIG_FMOE"] == "/configs/qwen35.csv"
    assert env["AITER_FLYDSL_FORCE"] == "1"
    assert env["VLLM_ROCM_USE_AITER_FLYDSL_MOE"] == "1"
    assert _llm_kwargs(script)["moe_backend"] == "aiter"
    assert "enforce_eager=True" not in script


def test_throughput_failure_preserves_stdout_root_cause():
    with patch("quark.experimental.torch.quant_perf.evaluation.throughput.is_mxfp4_moe_model", return_value=False):
        with patch("quark.experimental.torch.quant_perf.evaluation.throughput.run_isolated_subprocess") as mock_run:
            mock_run.return_value.stdout = "worker rank root cause from stdout\n"
            mock_run.return_value.stderr = "engine wrapper failure from stderr\n"

            with pytest.raises(RuntimeError) as error:
                throughput.throughput_benchmark("model", isl=1, osl=1, num_prompts=1, concurrency=1)

    message = str(error.value)
    assert "worker rank root cause from stdout" in message
    assert "engine wrapper failure from stderr" in message


def test_throughput_uses_requested_gpu_memory_utilization():
    with patch("quark.experimental.torch.quant_perf.evaluation.throughput.is_mxfp4_moe_model", return_value=False):
        with patch("quark.experimental.torch.quant_perf.evaluation.throughput.run_isolated_subprocess") as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stdout = "THROUGHPUT=123.0\n"
            mock_run.return_value.stderr = ""

            throughput.throughput_benchmark(
                "model",
                isl=1,
                osl=1,
                num_prompts=1,
                concurrency=1,
                gpu_memory_utilization=0.75,
            )

    script = mock_run.call_args.args[0][2]
    assert _llm_kwargs(script)["gpu_memory_utilization"] == 0.75


@pytest.mark.parametrize("pp", [1, 2])
def test_throughput_passes_explicit_runtime_settings(tmp_path, mock_vllm_parser, pp):
    tokens = ["--dtype=bfloat16", "--seed=0", f"--pipeline-parallel-size={pp}"]
    mock_vllm_parser((tokens, {"dtype": "bfloat16", "seed": 0, "pipeline_parallel_size": pp}))
    _write_w4a4_moe_config(tmp_path)
    with (
        patch(
            "quark.experimental.torch.quant_perf.evaluation.throughput.is_mxfp4_moe_model",
            return_value=True,
        ),
        patch("quark.experimental.torch.quant_perf.runtime.backends.mxfp4_moe_backend", return_value="aiter"),
        patch("quark.experimental.torch.quant_perf.evaluation.throughput.run_isolated_subprocess") as mock_run,
    ):
        mock_run.return_value.returncode = 0
        mock_run.return_value.stdout = "THROUGHPUT=123.0\n"
        mock_run.return_value.stderr = ""

        throughput.throughput_benchmark(
            str(tmp_path),
            isl=1,
            osl=1,
            num_prompts=1,
            concurrency=1,
            moe_backend="triton",
            kv_cache_dtype="fp8",
            trust_remote_code=True,
            max_num_seqs=8,
            vllm_args=tokens,
        )

    env = mock_run.call_args.kwargs["env"]
    script = mock_run.call_args.args[0][2]
    options = _llm_kwargs(script)
    assert options["moe_backend"] == "triton"
    assert options["kv_cache_dtype"] == "fp8"
    assert options["trust_remote_code"] is True
    assert options["max_num_seqs"] == 8
    assert options["dtype"] == "bfloat16" and options["seed"] == 0
    assert options["pipeline_parallel_size"] == pp
    assert env["ROCR_VISIBLE_DEVICES"] == ",".join(str(i) for i in range(pp))
    assert "AITER_KSPLIT" not in env


@pytest.mark.parametrize("entry", ["accuracy", "throughput", "verify"])
def test_offline_entries_reject_dp_before_launch(entry, mock_vllm_parser):
    from quark.experimental.torch.quant_perf.repair.verifiers import verify_load_and_inference

    tokens = ["--data-parallel-size=2"]
    mock_vllm_parser((tokens, {"data_parallel_size": 2}))
    with patch("subprocess.Popen") as popen, pytest.raises(ValueError, match="data_parallel_size=1"):
        if entry == "accuracy":
            gsm8k.gsm8k_eval_offline("model", profile=_profile(), vllm_args=tokens)
        elif entry == "throughput":
            throughput.measure_throughput("model", vllm_args=tokens)
        else:
            verify_load_and_inference("model", gpu_id=0, vllm_args=tokens)
    popen.assert_not_called()


def test_throughput_timeout_raises_structured_failure():
    timeout = subprocess.TimeoutExpired(
        cmd=["python3"],
        timeout=3600,
        output="partial stdout",
        stderr="partial stderr",
    )
    with (
        patch("quark.experimental.torch.quant_perf.evaluation.throughput.is_mxfp4_moe_model", return_value=False),
        patch(
            "quark.experimental.torch.quant_perf.evaluation.throughput.run_isolated_subprocess",
            side_effect=timeout,
        ) as mock_run,
        pytest.raises(throughput.BenchmarkFailure) as error,
    ):
        throughput.throughput_benchmark("model", isl=1, osl=1, num_prompts=1, concurrency=1)

    assert error.value.timed_out is True
    assert error.value.stdout == "partial stdout"
    assert error.value.stderr == "partial stderr"
    assert mock_run.call_args.kwargs["timeout"] == 3600
    assert mock_run.call_args.kwargs["capture_output"] is True


def test_measure_throughput_returns_robust_sample_summary():
    payload = {
        "samples_tps": [100.0, 102.0, 101.0],
        "warmup_tps": 99.0,
        "stable": True,
    }
    with patch("quark.experimental.torch.quant_perf.evaluation.throughput.is_mxfp4_moe_model", return_value=False):
        with patch("quark.experimental.torch.quant_perf.evaluation.throughput.run_isolated_subprocess") as mock_run:
            mock_run.return_value.returncode = 0
            mock_run.return_value.stdout = "THROUGHPUT_RESULT=" + json.dumps(payload) + "\n"
            mock_run.return_value.stderr = ""

            measurement = throughput.measure_throughput("model", isl=1, osl=1, num_prompts=1, concurrency=1)
            assert throughput.throughput_benchmark(
                "model", isl=1, osl=1, num_prompts=1, concurrency=1
            ) == pytest.approx(101.0)

    assert measurement.samples_tps == (100.0, 102.0, 101.0)
    assert measurement.median_tps == pytest.approx(101.0)
    assert measurement.mad_tps == pytest.approx(1.0)
    assert measurement.relative_mad == pytest.approx(1.0 / 101.0)
    assert measurement.warmup_tps == pytest.approx(99.0)
    assert measurement.stable is True


@pytest.mark.parametrize("outcome", ["success", "failure", "timeout"])
def test_managed_profile_command_preserves_source_workload_and_native_failure(tmp_path, monkeypatch, outcome):
    monkeypatch.setattr(throughput, "is_mxfp4_moe_model", lambda model: False)
    expected = {str(tmp_path / "vllm/model.py"): "source hash"}
    command = []

    def run(argv, **kwargs):
        command.extend(argv)
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(argv, 3600, output="partial stdout", stderr="partial stderr")
        return subprocess.CompletedProcess(argv, 0 if outcome == "success" else 3, "native stdout", "native stderr")

    monkeypatch.setattr(throughput, "run_isolated_subprocess", run)
    directory = tmp_path / "profile"
    options = dict(isl=1024, osl=1024, concurrency=64, profiler_dir=str(directory), source_expected=expected)
    if outcome == "success":
        assert throughput._run_throughput("model", **options).returncode == 0
    else:
        with pytest.raises(throughput.BenchmarkFailure) as error:
            throughput._run_throughput("model", **options)
        assert error.value.stdout == ("partial stdout" if outcome == "timeout" else "native stdout")
    request = json.loads((directory / "invocation.json").read_text())
    assert request["num_prompts"] == 320 and request["concurrency"] == 64
    assert request["isl"] == request["osl"] == 1024 and request["source_expected"] == expected
    assert request["profile_max_iterations"] == 32 and request["profile_delay_iterations"] == 128
    assert command == request["argv"]
    compile((directory / "run.py").read_text(), str(directory / "run.py"), "exec")
    # Spawn imports the driver as __mp_main__; this must not construct another engine.
    import runpy

    monkeypatch.setitem(sys.modules, "vllm", None)
    imported = runpy.run_path(str(directory / "run.py"), run_name="__mp_main__")
    assert callable(imported["main"]) and "llm" not in imported
    completion = json.loads((directory / "completion.json").read_text())
    assert completion.get("timed_out", False) == (outcome == "timeout")
    assert (directory / "stderr.log").read_text() == ("partial stderr" if outcome == "timeout" else "native stderr")


@pytest.mark.parametrize("outcome", ["complete", "missing_completion", "missing_trace", "stale_trace"])
def test_profile_returns_only_a_complete_fresh_engine_trace(tmp_path, monkeypatch, outcome):
    from quark.experimental.torch.quant_perf.perfopt import collect

    trace = tmp_path / "rank0.pt.trace.json.gz"
    if outcome == "stale_trace":
        trace.write_bytes(b"stale fixture")

    def run(model, **kwargs):
        if outcome != "missing_trace":
            trace.write_bytes(b"fresh fixture")
        return subprocess.CompletedProcess([], 0, "" if outcome == "missing_completion" else "PROFILE_RESULT={}", "")

    monkeypatch.setattr(throughput, "_run_throughput", run)
    monkeypatch.setattr(collect, "select_engine_rank0_trace", lambda paths: next(iter(paths), None))
    if outcome == "complete":
        assert throughput.profile_throughput("model", str(tmp_path)) == trace
    elif outcome == "stale_trace":
        with pytest.raises(ValueError, match="already contains a trace"):
            throughput.profile_throughput("model", str(tmp_path))
        assert trace.read_bytes() == b"stale fixture"
    else:
        with pytest.raises(throughput.BenchmarkFailure, match="missing complete rank-0 profile"):
            throughput.profile_throughput("model", str(tmp_path))


def test_gsm8k_failure_preserves_process_output_and_graph_error():
    failure = subprocess.CompletedProcess(
        ["lm_eval"],
        returncode=1,
        stdout="worker startup failed",
        stderr="hipErrorStreamCaptureInvalidated during capture",
    )
    dependency_probe = subprocess.CompletedProcess(
        ["/session/venv/bin/python", "-c", "import vllm"],
        returncode=0,
        stdout="",
        stderr="",
    )
    with patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.is_mxfp4_moe_model", return_value=False):
        with patch(
            "quark.experimental.torch.quant_perf.evaluation.gsm8k.run_isolated_subprocess", return_value=failure
        ):
            with (
                patch(
                    "quark.experimental.torch.quant_perf.evaluation.gsm8k.subprocess.run",
                    return_value=dependency_probe,
                ) as mock_probe,
                pytest.raises(gsm8k.EvaluationFailure) as error,
            ):
                gsm8k.gsm8k_eval_offline(
                    "model",
                    num_questions=1,
                    profile=_profile(),
                    runtime_python="/session/venv/bin/python",
                )

    assert error.value.returncode == 1
    assert "worker startup failed" in error.value.stdout
    assert "hipErrorStreamCaptureInvalidated" in error.value.stderr
    assert mock_probe.call_args.args[0][:2] == [
        "/session/venv/bin/python",
        "-c",
    ]


def test_gsm8k_missing_result_after_zero_exit_is_structured_failure():
    completed = subprocess.CompletedProcess(
        ["lm_eval"],
        returncode=0,
        stdout="evaluation ended without result artifact",
        stderr="hipErrorStreamCaptureInvalidated",
    )
    with patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.is_mxfp4_moe_model", return_value=False):
        with patch(
            "quark.experimental.torch.quant_perf.evaluation.gsm8k.run_isolated_subprocess", return_value=completed
        ):
            with patch(
                "quark.experimental.torch.quant_perf.evaluation.gsm8k.read_gsm8k_score",
                side_effect=RuntimeError("lm_eval produced no results*.json"),
            ):
                with pytest.raises(gsm8k.EvaluationFailure) as error:
                    gsm8k.gsm8k_eval_offline(
                        "model",
                        num_questions=1,
                        profile=_profile(),
                    )

    assert error.value.returncode == 0
    assert "evaluation ended without result artifact" in error.value.stdout
    assert "hipErrorStreamCaptureInvalidated" in error.value.stderr


@pytest.mark.parametrize("thinking,marker", [(False, None), (True, "</think>"), (True, "<｜end▁of▁thinking｜>,x=y")])
def test_gsm8k_command_uses_chat_thinking_profile(thinking, marker, monkeypatch):
    HarnessCLI = pytest.importorskip("lm_eval._cli").HarnessCLI

    with patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.is_mxfp4_moe_model", return_value=False):
        with patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.run_isolated_subprocess") as mock_run:
            mock_run.return_value.returncode = 0
            with patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.read_gsm8k_score", return_value=0.8):
                gsm8k.gsm8k_eval_offline(
                    "model",
                    num_questions=1,
                    profile=_profile(enable_thinking=thinking, think_end_token=marker),
                )

    cmd = mock_run.call_args.args[0]
    monkeypatch.setattr(sys, "argv", ["lm_eval", *cmd[3:]])
    model_args = HarnessCLI().parse_args().model_args
    assert "--apply_chat_template" in cmd
    assert model_args["enable_thinking"] is thinking
    assert model_args.get("think_end_token") == marker
    assert model_args["max_model_len"] == 8192
    assert cmd[cmd.index("--tasks") + 1] == "gsm8k_cot_zeroshot"


def test_gsm8k_command_omits_chat_settings_for_base_profile():
    with patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.is_mxfp4_moe_model", return_value=False):
        with patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.run_isolated_subprocess") as mock_run:
            mock_run.return_value.returncode = 0
            with patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.read_gsm8k_score", return_value=0.8):
                gsm8k.gsm8k_eval_offline(
                    "model",
                    num_questions=1,
                    profile=_profile(
                        profile_id="gsm8k-base-default-v1",
                        model_mode="base",
                        apply_chat_template=False,
                        enable_thinking=None,
                        max_model_len=4096,
                    ),
                )

    cmd = mock_run.call_args.args[0]
    model_args = json.loads(cmd[cmd.index("--model_args") + 1])
    assert "--apply_chat_template" not in cmd
    assert "enable_thinking" not in model_args
    assert model_args["max_model_len"] == 4096


def test_gsm8k_persists_profile_command_and_process_logs(tmp_path):
    completed = subprocess.CompletedProcess(
        ["lm_eval"],
        returncode=0,
        stdout="eval stdout",
        stderr="eval stderr",
    )
    output_dir = tmp_path / "evaluation"
    profile = _profile(
        schema_version=2,
        policy_version="quark-quant-perf-gsm8k-profile-v2",
        task="gsm8k",
        num_fewshot=5,
        prompting_strategy="cot",
        gen_kwargs={"temperature": 0, "top_p": 1},
        settings_source="quark_policy_default",
        source_reference="quark-quant-perf-gsm8k-v2",
    ).with_computed_hash()

    with (
        patch("quark.experimental.torch.quant_perf.evaluation.gsm8k.is_mxfp4_moe_model", return_value=False),
        patch(
            "quark.experimental.torch.quant_perf.evaluation.gsm8k.run_isolated_subprocess",
            return_value=completed,
        ) as mock_run,
        patch(
            "quark.experimental.torch.quant_perf.evaluation.gsm8k.read_gsm8k_score",
            return_value=0.8,
        ),
    ):
        score = gsm8k.gsm8k_eval_offline(
            "model",
            num_questions=20,
            profile=profile,
            output_dir=output_dir,
        )

    assert score == 0.8
    cmd = mock_run.call_args.args[0]
    assert cmd[cmd.index("--num_fewshot") + 1] == "5"
    assert cmd[cmd.index("--gen_kwargs") + 1] == "temperature=0,top_p=1"
    assert "--log_samples" in cmd
    assert cmd[cmd.index("--output_path") + 1] == str(output_dir)
    assert mock_run.call_args.kwargs["timeout"] == 7200
    assert mock_run.call_args.kwargs["preparation_timeout"] == 5400
    assert mock_run.call_args.kwargs["preparation_status_path"] == output_dir / "preparation.json"
    assert mock_run.call_args.kwargs["capture_output"] is True
    assert json.loads((output_dir / "command.json").read_text())["argv"] == cmd
    assert json.loads((output_dir / "profile.json").read_text())["profile_hash"] == profile.profile_hash
    assert (output_dir / "stdout.log").read_text() == "eval stdout"
    assert (output_dir / "stderr.log").read_text() == "eval stderr"
