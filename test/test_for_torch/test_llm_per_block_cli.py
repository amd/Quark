#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Exercise the real LLM CLI control flow without model downloads or GPU allocation."""

import argparse
import importlib.util
import os
import runpy
import subprocess
import sys
import textwrap
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader

pytest.importorskip("accelerate")

from quark.torch.utils import hf_per_block  # noqa: E402

SCRIPT = Path(__file__).resolve().parents[2] / "examples/torch/language_modeling/llm_ptq/quantize_quark.py"


@pytest.fixture
def cli(monkeypatch):
    # Isolate the example's import-time changes to sys.path and profiling env.
    with monkeypatch.context() as imports:
        imports.setattr(sys, "path", sys.path[:])
        imports.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
        spec = importlib.util.spec_from_file_location("_quark_llm_cli_test", SCRIPT)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def cli_case(cli, monkeypatch, tmp_path):
    args = argparse.Namespace(
        revision=None,
        model_dir=str(tmp_path),
        output_dir=str(tmp_path),
        quant_flow="per_block",
        quant_scheme=None,
        layer_quant_scheme=None,
        file2file_quantization=False,
        multi_gpu="auto",
        multi_device=False,
        skip_quantization=False,
        model_reload=False,
        import_model_dir=None,
        params_load=False,
        use_tp=False,
        device="cuda:0",
        data_type="float32",
        model_attn_implementation="eager",
        trust_remote_code=False,
        seq_len=4,
        batch_size=2,
        num_calib_data=5,
        dataset="pileval",
        gpu_resident_blocks=0,
        enable_native_inference=False,
        model_export=None,
        torch_compile=False,
        params_save=False,
        skip_evaluation=False,
        save_metrics_to_csv=False,
        metrics_output_dir=str(tmp_path),
        json_path="unused.json",
        safetensors_path="unused.safetensors",
    )
    # Device metadata is enough to verify routing; no CUDA tensors are allocated.
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="opt", architectures=["OPTForCausalLM"]),
        device=torch.device("cuda:1"),
        hf_device_map={"model.layers.0": "cuda:1", "model.layers.1": "cpu"},
    )
    events = []
    quantizer = Mock()
    quantizer.config = SimpleNamespace(exclude=[])

    def quantize(model, dataloader):
        events.append("quantize")
        return model

    quantizer.quantize_model.side_effect = quantize
    quantizer.freeze.return_value = model
    replacements = {
        "GlobalProfiler": Mock(return_value=SimpleNamespace(scope=lambda step: nullcontext())),
        "get_model": Mock(return_value=(model, torch.float32)),
        "check_compatibility_before_quantization": Mock(),
        "get_tokenizer": Mock(return_value=object()),
        "get_calib_dataloader": Mock(
            side_effect=lambda **kwargs: DataLoader(
                torch.arange(5), batch_size=kwargs["batch_size"], drop_last=kwargs["drop_last"]
            )
        ),
        "get_per_block_calib_batch_size": Mock(return_value=3),
        "preprocess_for_quantization": Mock(side_effect=lambda model, **kwargs: events.append("preprocess")),
        "_build_quant_config": Mock(return_value=SimpleNamespace()),
        "ModelQuantizer": Mock(return_value=quantizer),
        "import_model_from_safetensors": Mock(return_value=model),
        "load_params": Mock(return_value=model),
        "move_model_to_device_if_it_fits": Mock(return_value=model),
        "eval_model": Mock(),
    }
    for name, value in replacements.items():
        monkeypatch.setattr(cli, name, value)
    monkeypatch.setattr(
        hf_per_block,
        "_prepare_hf_per_block",
        Mock(side_effect=AssertionError("The CLI must leave HF preparation to ModelQuantizer")),
    )
    return SimpleNamespace(args=args, model=model, quantizer=quantizer, mocks=replacements, events=events)


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize(
    "flow,multi_gpu,multi_device",
    [
        pytest.param("per_block", "auto", False, id="per-block-multi-gpu"),
        pytest.param("per_block", None, True, id="per-block-multi-device"),
        pytest.param("per_block", None, False, id="per-block-single-device"),
        pytest.param("standard", "auto", False, id="standard"),
    ],
)
def test_cli_quantization_routing(cli, cli_case, batch_size, flow, multi_gpu, multi_device):
    case = cli_case
    args = case.args
    args.quant_flow, args.multi_gpu, args.multi_device = flow, multi_gpu, multi_device
    args.batch_size = batch_size
    cli.main(args)

    per_block = flow == "per_block"
    expected_device = case.model.device if multi_gpu or multi_device else args.device
    # Only the single-device per_block flow loads on CPU; the other flows load through the device map.
    assert case.mocks["get_model"].call_args.args[2:5] == (
        "cpu" if per_block and not (multi_gpu or multi_device) else args.device,
        multi_gpu,
        multi_device,
    )
    # The batch size is decided by the helper for every per_block run, whatever the model placement.
    helper = case.mocks["get_per_block_calib_batch_size"]
    assert helper.call_count == int(per_block)
    if per_block:
        assert helper.call_args.kwargs["requested_batch_size"] == batch_size
    assert args.batch_size == (3 if per_block else batch_size)
    loader_args = case.mocks["get_calib_dataloader"].call_args.kwargs
    assert loader_args["batch_size"] == args.batch_size
    assert loader_args["device"] == expected_device
    assert loader_args["drop_last"] == (not per_block)
    case.quantizer.quantize_model.assert_called_once()
    assert case.quantizer.quantize_model.call_args.args[0] is case.model
    if per_block:
        batches = list(case.quantizer.quantize_model.call_args.args[1])
        assert torch.cat(batches).tolist() == list(range(5))
    # per_block preprocesses inside quantize_model; the other flows keep preprocessing before it.
    assert case.events == (["quantize"] if per_block else ["preprocess", "quantize"])
    assert case.mocks["ModelQuantizer"].call_args.args[1] is multi_device
    case.quantizer.freeze.assert_called_once_with(case.model, runtime_options=None)
    assert case.mocks["move_model_to_device_if_it_fits"].call_count == int(per_block)
    case.mocks["eval_model"].assert_called_once()
    assert case.mocks["eval_model"].call_args.args[1:3] == (case.model, expected_device)


@pytest.mark.parametrize("architecture_config", [None, "qwen35.json"])
def test_cli_passes_the_gguf_architecture_config_to_export_gguf(cli, cli_case, monkeypatch, architecture_config):
    case = cli_case
    case.args.model_export, case.args.custom_mode, case.args.export_weight_format = ["gguf"], None, "real_quantized"
    case.args.gguf_architecture_config = architecture_config
    export_gguf = Mock()
    monkeypatch.setattr(cli, "export_gguf", export_gguf)
    monkeypatch.setattr(cli, "maybe_save_preprocessors", Mock())
    cli.main(case.args)

    export_gguf.assert_called_once()
    assert export_gguf.call_args.kwargs["architecture_config"] == architecture_config


@pytest.mark.parametrize(
    "hf_device_map",
    [
        pytest.param({"model.layers.0": "cuda:0", "model.layers.1": "cuda:1"}, id="multi-device"),
        pytest.param({"model.layers.0": "cuda:1", "model.layers.1": "cpu"}, id="cpu-offload"),
        pytest.param({"": "cuda:1"}, id="single-device"),
        pytest.param(None, id="no-device-map"),
    ],
)
def test_cli_does_not_depend_on_the_model_placement(cli, cli_case, hf_device_map):
    case = cli_case
    # Placement is ModelQuantizer's concern; the CLI acts on its flags and flow only.
    if hf_device_map is None:
        del case.model.hf_device_map
    else:
        case.model.hf_device_map = hf_device_map
    case.args.multi_gpu, case.args.multi_device = "auto", False
    cli.main(case.args)
    assert case.events == ["quantize"]
    assert case.mocks["get_per_block_calib_batch_size"].call_count == 1
    assert case.mocks["move_model_to_device_if_it_fits"].call_count == 1
    assert case.mocks["ModelQuantizer"].call_args.args[1] is False


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"skip_quantization": True}, id="skip"),
        pytest.param({"model_reload": True}, id="reload"),
        pytest.param({"model_reload": True, "import_model_dir": "quantized"}, id="reload-with-base"),
        pytest.param({"params_load": True}, id="params-load"),
    ],
)
def test_cli_skip_paths_preserve_hf_placement(cli, cli_case, overrides):
    case = cli_case
    # For an HF-dispatched model the helpers keep the requested batch size and leave the model where it is.
    case.mocks["get_per_block_calib_batch_size"].side_effect = lambda *args, requested_batch_size=None, **kwargs: (
        requested_batch_size
    )
    vars(case.args).update(overrides)
    cli.main(case.args)
    assert case.events == []
    case.mocks["ModelQuantizer"].assert_not_called()
    case.mocks["preprocess_for_quantization"].assert_not_called()
    assert case.args.batch_size == 2
    assert case.mocks["get_calib_dataloader"].call_args.kwargs["batch_size"] == 2
    case.mocks["eval_model"].assert_called_once()
    assert case.mocks["eval_model"].call_args.args[1] is case.model


def test_cli_starts_without_accelerate():
    # A fresh interpreter avoids imports and dependency probes cached by other tests.
    script = textwrap.dedent(
        f"""
        import runpy
        import sys

        sys.modules["accelerate"] = None
        sys.argv = [{str(SCRIPT)!r}, "--help"]
        runpy.run_path({str(SCRIPT)!r}, run_name="__main__")
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=SCRIPT.parents[4],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    assert "--multi_gpu" in result.stdout


def test_cli_help_exposes_placement_and_batch_options(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "--help"])
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(SCRIPT), run_name="__main__")
    assert result.value.code == 0
    help_text = capsys.readouterr().out
    for option in (
        "--quant_flow",
        "--multi_gpu",
        "--multi_device",
        "--batch_size",
        "--gpu_resident_blocks",
        "--gguf_architecture_config",
    ):
        assert option in help_text
    assert "--max_memory" not in help_text
