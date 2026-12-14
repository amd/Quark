#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for the scripts of skills/quark-torch-ptq that ask the installed Quark what a plan may use.

A plan takes the file2file flow only when two things hold, and each has a script.

- Its schemes need no calibration. ``scripts/quark_support.py`` builds the configuration of the plan and names the
  activation quantizers that are static.
- Quark can load what file2file writes for them. file2file writes its output without the exporter, and for some
  schemes the result is not loadable; ``scripts/check_file2file_scheme.py`` finds out on a tiny random model.

``references/quant-plan.md`` of the skill lists what both report for current source. These tests fail when Quark
changes one of the listed facts, so that the list is corrected in the same change. Everything runs on the CPU,
which is how the skill runs the scripts.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from quark.torch import ModelQuantizer

SKILL_DIR = Path(__file__).resolve().parents[2] / "skills" / "quark-torch-ptq"
SNAPSHOT_CHANGED = "the verdict changed: correct the snapshot in references/quant-plan.md of the skill with it"


# The schemes whose activation scales are observed from calibration data, as references/quant-plan.md lists them.
SCHEMES_THAT_NEED_CALIBRATION = {
    "amdfp4_global16",
    "amdfp4_global32",
    "bfp16",
    "fp4_block16_scale_e4m3",
    "fp8",
    "int8",
    "mx6",
    "mx9",
    "mxfp4_fp8",
    "nvfp4",
}


def _script(name: str) -> ModuleType:
    path = SKILL_DIR / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # No __pycache__ beside the script: the whole skill directory is installed and packaged.
    write_bytecode, sys.dont_write_bytecode = sys.dont_write_bytecode, True
    try:
        spec.loader.exec_module(module)
    finally:
        sys.dont_write_bytecode = write_bytecode
    return module


@pytest.fixture(scope="module")
def scheme_check() -> ModuleType:
    return _script("check_file2file_scheme")


@pytest.fixture(scope="module")
def quark_support() -> ModuleType:
    return _script("quark_support")


@pytest.fixture(scope="module")
def checkpoint(scheme_check: ModuleType, tmp_path_factory: pytest.TempPathFactory) -> Path:
    source = tmp_path_factory.mktemp("tiny-llama")
    scheme_check.build_tiny_checkpoint(source)
    return source


def test_file2file_writes_mxfp4_exactly_as_the_exporter_does(
    scheme_check: ModuleType, checkpoint: Path, tmp_path: Path
) -> None:
    result = scheme_check.check_scheme("mxfp4", checkpoint, tmp_path, "cpu")
    # 14 Linear weights with their scales, the embedding, the excluded lm_head, and 5 norms.
    assert result == {
        "scheme": "mxfp4",
        "tensors_compared": 35,
        "tensors_differing": 0,
        "differences": [],
        "relative_output_difference": 0.0,
        "verdict": "identical",
    }, SNAPSHOT_CHANGED


def test_file2file_stores_ptpc_fp8_scales_in_float32(
    scheme_check: ModuleType, checkpoint: Path, tmp_path: Path
) -> None:
    result = scheme_check.check_scheme("ptpc_fp8", checkpoint, tmp_path, "cpu")
    assert result["verdict"] == "reloads", SNAPSHOT_CHANGED
    # The weights are equal; only the scale of each Linear layer is stored in another dtype.
    assert result["tensors_differing"] == 14
    assert result["differences"] == [
        "weight_scale: BF16 [256] in the standard export, F32 [256] from file2file",
        "weight_scale: BF16 [512] in the standard export, F32 [512] from file2file",
    ]
    # The standard export rounds the scales to bfloat16, so the logits move, but only slightly.
    assert 0 < result["relative_output_difference"] < 0.1


def test_quark_cannot_load_what_file2file_writes_for_int4(
    scheme_check: ModuleType, checkpoint: Path, tmp_path: Path
) -> None:
    result = scheme_check.check_scheme("int4_wo_128", checkpoint, tmp_path, "cpu")
    assert result["verdict"] == "not_reloadable", SNAPSHOT_CHANGED
    assert "weight_zero_point: only in the standard export" in result["differences"]
    assert "zero_point" in result["error"]
    assert "relative_output_difference" not in result


def test_a_file2file_run_that_writes_nothing_is_a_failure(
    scheme_check: ModuleType, checkpoint: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # file2file can return normally without having written a shard.
    monkeypatch.setattr(ModelQuantizer, "direct_quantize_checkpoint", lambda self, **kwargs: None)
    assert scheme_check.check_scheme("mxfp4", checkpoint, tmp_path, "cpu") == {
        "scheme": "mxfp4",
        "verdict": "file2file_failed",
        "error": "RuntimeError: file2file returned without writing a shard",
    }


def test_the_command_line_prints_one_result_line_per_scheme(
    scheme_check: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # A scheme Quark does not know fails in the standard flow, before anything is quantized.
    monkeypatch.setattr(sys, "argv", ["check_file2file_scheme.py", "no_such_scheme", "another_one"])
    scheme_check.main()
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("RESULT ")]
    assert [json.loads(line.removeprefix("RESULT ")) for line in lines] == [
        {
            "scheme": scheme,
            "verdict": "standard_failed",
            "error": f"ValueError: Unsupported quantization scheme: {scheme}",
        }
        for scheme in ("no_such_scheme", "another_one")
    ]


def test_the_calibration_check_names_each_static_activation_quantizer(quark_support: ModuleType) -> None:
    static = quark_support.static_activation_quantizers
    assert static("llama", "mxfp4") == []
    assert static("llama", "fp8") == ["global.input_tensors"]
    # One override with static activations makes the whole plan need calibration.
    assert static("llama", "mxfp4", layer_config={"*self_attn*": "fp8"}) == ["*self_attn*.input_tensors"]
    # The quantizers of the KV cache are static whatever the scheme of the weights.
    kv_cache = static("llama", "mxfp4", kv_cache_scheme="fp8")
    assert kv_cache and all("k_proj" in where or "v_proj" in where for where in kv_cache)


def test_the_calibration_check_tells_which_schemes_quantize_activations(quark_support: ModuleType) -> None:
    # Both need no calibration, but only one of them leaves the activations alone.
    assert quark_support.activation_quantizers("llama", "mxfp4") == {
        "static": [],
        "dynamic": ["global.input_tensors"],
    }
    assert quark_support.activation_quantizers("llama", "mxfp4_weight_only") == {"static": [], "dynamic": []}


def test_the_support_script_lists_the_weight_converters_of_a_template(quark_support: ModuleType) -> None:
    # Fused expert tensors have no `weight` leaf; file2file quantizes them only through these converters.
    assert quark_support.weight_converters("qwen3_5_moe") == [
        "gate_up_proj -> gate_proj.weight, up_proj.weight (SplitFusedExperts)",
        "down_proj -> down_proj.weight (SplitFusedExperts)",
    ]
    assert quark_support.weight_converters("llama") == []


def test_the_schemes_that_need_calibration_are_the_documented_ones(quark_support: ModuleType) -> None:
    schemes = quark_support.supported()["schemes"]
    static = {scheme for scheme in schemes if quark_support.static_activation_quantizers("llama", scheme)}
    assert static == SCHEMES_THAT_NEED_CALIBRATION, SNAPSHOT_CHANGED


def test_the_support_script_prints_what_a_plan_and_a_template_file_need(
    quark_support: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["quark_support.py", "list"])
    quark_support.main()
    listed = dict(line.split(": ", 1) for line in capsys.readouterr().out.splitlines())
    assert list(listed) == ["schemes", "algorithms", "templates"]
    assert all(f"'{name}'" in listed["schemes"] for name in ("mxfp4", "fp8", "int4_wo_128"))
    assert all(f"'{name}'" in listed["algorithms"] for name in ("awq", "gptq", "rotation"))
    assert "'llama'" in listed["templates"]

    # The registered template, in the keys that `quark-cli torch-llm-ptq --template_file` accepts.
    monkeypatch.setattr(sys, "argv", ["quark_support.py", "template", "llama"])
    quark_support.main()
    fields = json.loads(capsys.readouterr().out)
    assert fields["model_type"] == "llama"
    assert fields["exclude_layers_name"] == ["lm_head"]
    assert set(fields) <= set(quark_support.TEMPLATE_FIELDS)

    monkeypatch.setattr(sys, "argv", ["quark_support.py", "calibration", "llama", "--scheme", "fp8"])
    quark_support.main()
    assert capsys.readouterr().out == (
        "static activation quantizers: ['global.input_tensors']\ndynamic activation quantizers: none\n"
    )


def test_the_support_script_reports_what_quark_rejects(
    quark_support: ModuleType, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["quark_support.py", "calibration", "no_such_model", "--scheme", "mxfp4"])
    with pytest.raises(SystemExit) as stopped:
        quark_support.main()
    assert stopped.value.code == 2
    assert "There is no model template defined for the model type 'no_such_model'" in capsys.readouterr().err
