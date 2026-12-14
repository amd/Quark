#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""``quark-cli torch-llm-ptq llama`` (QUARK-1620).

L2: every allowlist row runs through the recipe in this interpreter with the model, data, quantizer
and export faked (``recipe_kit.py``); one dry run plans the family venv. ``test_recipes.py`` runs the
checks every recipe shares, ``test_torch_llm_ptq_template.py`` those of every template recipe (each
row builds a real Quark config); this module tests the family's run and flags through llama.
L3: combinations outside the allowlist, bad values and other model types are refused.
The tiny-model case runs the real flow when ``CUSTOM_CI_TINY_MODELS_CACHE`` points at a Llama checkpoint.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from quark.experimental.cli import api
from quark.experimental.cli import main as cli_main
from quark.experimental.cli.core.errors import UnsupportedError, ValidationError
from quark.experimental.cli.core.host import HostProbe
from quark.experimental.cli.shared.calib_data import llm as calib_llm
from quark.experimental.cli.shared.evaluation import perplexity
from quark.experimental.cli.shared.export import safetensors as export_st
from quark.experimental.cli.shared.model_loaders import hf
from quark.experimental.cli.shared.quant_config import llm_template
from quark.experimental.cli.subcommands.torch_llm_ptq.llama.recipe import TEMPLATE, recipe

ROWS = recipe.support.rows
FAMILY = Path(cli_main.__file__).parent / "subcommands" / "torch_llm_ptq"
CONFIG_MODEL_TYPE = hf.config_model_type  # before conftest.no_hub replaces it


# --- L2 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("row", ROWS, ids=[str(sorted(r.items())) for r in ROWS])
def test_every_supported_row_runs_the_recipe(
    row: dict[str, Any], tmp_path: Path, fake_flow: dict[str, list[Any]]
) -> None:
    qcli = api.QuarkCLI(cache_root=tmp_path / "cache")
    plan = qcli.plan("torch-llm-ptq", "llama", environment="current", model_dir="m", output_dir=tmp_path / "out", **row)
    result = qcli.run(plan)
    assert result.ok, result.error
    assert fake_flow["config"] == [(TEMPLATE, row["quant_scheme"], row["algo"], row["kv_cache_dtype"], None, {})]
    assert fake_flow["export"] == [tmp_path / "out"]
    assert result.artifacts == {"model": str(tmp_path / "out")} and result.metrics == {"perplexity": 12.5}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_a_cpu_run_is_allowed_to_place_the_model_on_the_cpu(
    device: str, tmp_path: Path, fake_flow: dict[str, list[Any]]
) -> None:
    """ModelQuantizer rejects CPU-placed layers unless told they are intended (multi_device)."""
    qcli = api.QuarkCLI(cache_root=tmp_path / "cache")
    plan = qcli.plan(
        "torch-llm-ptq",
        "llama",
        environment="current",
        model_dir="m",
        output_dir=tmp_path / "o",
        quant_scheme="fp8",
        device=device,
    )
    assert qcli.run(plan).ok
    assert fake_flow["load"][0][1] == device and fake_flow["multi_device"] == [device == "cpu"]


def test_data_free_schemes_load_no_dataset(
    tmp_path: Path, fake_flow: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A dataset download would make an offline run of a local checkpoint fail for nothing."""
    monkeypatch.setattr(llm_template, "needs_calibration_data", lambda config: False)
    qcli = api.QuarkCLI(cache_root=tmp_path / "cache")
    plan = qcli.plan(
        "torch-llm-ptq", "llama", environment="current", model_dir="m", output_dir=tmp_path / "o", quant_scheme="mxfp4"
    )
    result = qcli.run(plan)
    assert result.ok
    assert fake_flow["calibration"] == [] and fake_flow["data"] == [None]
    events = [json.loads(line) for line in (result.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    progress = [e["message"] for e in events if e["kind"] == "progress"]
    assert "no calibration data needed" in progress and "calibrating" not in progress  # agents relay these


def test_auto_device_is_the_gpu_when_torch_sees_one(
    tmp_path: Path, fake_flow: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    qcli = api.QuarkCLI(cache_root=tmp_path / "cache")
    for available, device in ((False, "cpu"), (True, "cuda")):
        monkeypatch.setattr(torch.cuda, "is_available", lambda available=available: available)
        fake_flow["load"].clear()
        fake_flow["multi_device"].clear()
        plan = qcli.plan(
            "torch-llm-ptq",
            "llama",
            environment="current",
            model_dir="m",
            output_dir=tmp_path / device,
            quant_scheme="fp8",
        )
        assert plan.params.device == "auto" and qcli.run(plan).ok
        assert fake_flow["load"][0][1] == device and fake_flow["multi_device"] == [device == "cpu"]


def test_evaluation_can_be_skipped_and_calibration_follows_the_flags(
    tmp_path: Path, fake_flow: dict[str, list[Any]]
) -> None:
    qcli = api.QuarkCLI(cache_root=tmp_path / "cache")
    values = {"quant_scheme": "int4_wo_128", "algo": "awq", "dataset": "pileval_for_awq_benchmark"}  # one: a string
    plan = qcli.plan(
        "torch-llm-ptq",
        "llama",
        environment="current",
        model_dir="m",
        output_dir=tmp_path / "o",
        evaluate=False,
        num_calib_data=8,
        seq_len=64,
        exclude_layers=["lm_head"],
        **values,
    )
    result = qcli.run(plan)
    assert result.ok and result.metrics == {}
    assert fake_flow["calibration"][0][0] == "pileval_for_awq_benchmark" and fake_flow["calibration"][0][2:4] == (8, 64)
    assert fake_flow["config"][0][-2:] == (["lm_head"], {})


def test_exclude_layers_without_a_pattern_quantizes_every_layer(
    tmp_path: Path, fake_flow: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """As with the previous command: the flag alone replaces the template's exclusions with none."""
    monkeypatch.setattr(cli_main, "_require_backends", lambda: None)
    argv = ["torch-llm-ptq", "llama", "--model-dir", "m", "--output-dir", str(tmp_path / "o"), "--no-venv"]
    cli_main.main([*argv, "--quant-scheme", "int4_wo_128", "--exclude-layers", "--algo", "gptq", "--format", "json"])
    assert fake_flow["config"][0][2] == ["gptq"] and fake_flow["config"][0][-2:] == ([], {})


def test_dry_run_plans_the_family_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("QUARK_CLI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("QUARK_CLI_ACCELERATOR", "cpu")
    monkeypatch.setattr(api, "_default", None)
    # However this machine installed Quark, plan as for a release (a managed venv takes Quark from an index).
    monkeypatch.setattr(HostProbe, "quark_install_spec", ("amd-quark==0.14",))
    cli_main.main(
        [
            "torch-llm-ptq",
            "llama",
            "--model-dir",
            "m",
            "--output-dir",
            str(tmp_path / "o"),
            "--quant-scheme",
            "fp8",
            "--kv-cache-dtype",
            "fp8",
            "--dry-run",
            "--format",
            "json",
        ]
    )
    plan = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["data"]
    assert plan["environment"]["project"] == str(FAMILY) and plan["environment"]["extras"] == ["cpu"]
    assert plan["argv"][:3] == ["quark-cli", "torch-llm-ptq", "llama"]
    assert not (tmp_path / "cache" / "venvs").exists()


# --- L3 ---------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "flags,code",
    [
        (["--quant-scheme", "nvfp4", "--algo", "awq"], 3),
        (["--quant-scheme", "nvfp4", "--algo", "gptq"], 3),
        (["--quant-scheme", "bf16"], 3),  # offered by the template, fails with the previous command too
        (["--quant-scheme", "fp3"], 2),
        (["--quant-scheme", "fp8", "--num-calib-data", "0"], 2),
        (["--quant-scheme", "fp8", "--unknown-flag"], 2),
        (["--quant-scheme", "fp8", "--algo"], 2),  # at least one algorithm, or no flag
    ],
)
def test_unsupported_and_invalid_requests_are_refused(
    flags: list[str], code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QUARK_CLI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("QUARK_CLI_ACCELERATOR", "cpu")
    monkeypatch.setattr(api, "_default", None)
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(
            [
                "torch-llm-ptq",
                "llama",
                "--model-dir",
                "m",
                "--output-dir",
                str(tmp_path / "o"),
                *flags,
                "--dry-run",
                "--format",
                "json",
            ]
        )
    assert excinfo.value.code == code


def test_other_model_types_are_refused_before_the_venv_is_built(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hf, "config_model_type", lambda model_dir: "qwen2")
    request = ["torch-llm-ptq", "llama", "--model-dir", "m", "--output-dir", str(tmp_path / "o")]
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main([*request, "--quant-scheme", "fp8", "--dry-run", "--format", "json"])
    assert excinfo.value.code == 3 and "'qwen2' model" in json.loads(capsys.readouterr().out)["error"]["message"]
    qcli = api.QuarkCLI(cache_root=tmp_path / "cache")
    with pytest.raises(UnsupportedError):
        qcli.plan("torch-llm-ptq", "llama", model_dir="m", output_dir=tmp_path / "o", quant_scheme="fp8")
    assert not (tmp_path / "cache").exists()


def test_model_types_plan_could_not_read_are_refused_before_loading(
    tmp_path: Path, fake_flow: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hf, "config_model_type", lambda model_dir: None)  # a gated model, offline, ...
    monkeypatch.setattr(hf, "read_model_type", lambda model_dir, trust: "qwen2")
    qcli = api.QuarkCLI(cache_root=tmp_path / "cache")
    result = qcli.run(
        qcli.plan(
            "torch-llm-ptq",
            "llama",
            environment="current",
            model_dir="m",
            output_dir=tmp_path / "o",
            quant_scheme="fp8",
        )
    )
    assert result.exit_code == 3 and result.error is not None and "'qwen2' model" in result.error["message"]
    assert fake_flow["load"] == []


def test_config_model_type_reads_only_config_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    (tmp_path / "ckpt").mkdir()
    assert CONFIG_MODEL_TYPE(str(tmp_path / "ckpt")) is None  # no config.json
    (tmp_path / "ckpt" / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    assert CONFIG_MODEL_TYPE(str(tmp_path / "ckpt")) == "llama"
    (tmp_path / "ckpt" / "config.json").write_text("[]", encoding="utf-8")
    assert CONFIG_MODEL_TYPE(str(tmp_path / "ckpt")) is None
    (tmp_path / "hub.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda repo, name: str(tmp_path / "hub.json"))
    assert CONFIG_MODEL_TYPE("org/model") == "qwen2"

    def gated(repo: str, name: str) -> str:
        raise OSError("401 Client Error")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", gated)
    assert CONFIG_MODEL_TYPE("org/model") is None


def test_the_flat_form_still_runs_the_flat_command(capsys: pytest.CaptureFixture[str]) -> None:
    (command,) = [c for c in cli_main.COMMANDS if c.name == "torch-llm-ptq"]
    assert cli_main._resolve(command, ["--model_dir", "m"]).__name__ == "TorchLLM_PTQ_CLI"
    assert capsys.readouterr().err == ""  # no note: it serves the models without a recipe
    assert cli_main._resolve(command, ["llama"]).__name__ == "TorchLLMPTQCommand"


@pytest.mark.parametrize("model_dir", ["--model_dir=m", "--model_dir m"])
def test_the_flat_form_refuses_a_model_its_recipe_serves(model_dir: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """One path per model: a Llama checkpoint goes through the llama recipe only."""
    (command,) = [c for c in cli_main.COMMANDS if c.name == "torch-llm-ptq"]
    monkeypatch.setattr(hf, "config_model_type", lambda model_dir: "llama")
    with pytest.raises(UnsupportedError, match="quantized by the 'llama' recipe: run 'quark-cli torch-llm-ptq llama"):
        cli_main._resolve(command, [*model_dir.split(), "--quant_scheme", "fp8"])
    # its help is never refused, nor a model of another type, nor one whose config cannot be read
    assert cli_main._resolve(command, ["--model_dir", "m", "--help"]).__name__ == "TorchLLM_PTQ_CLI"
    for other in ("qwen2", None):
        monkeypatch.setattr(hf, "config_model_type", lambda model_dir, other=other: other)
        assert cli_main._resolve(command, ["--model_dir", "m"]).__name__ == "TorchLLM_PTQ_CLI"


def test_the_refusal_reads_model_dir_as_the_flat_command_does(monkeypatch: pytest.MonkeyPatch) -> None:
    """argparse keeps the last of a repeated option and accepts abbreviations, so the check does too."""
    (command,) = [c for c in cli_main.COMMANDS if c.name == "torch-llm-ptq"]
    types = {"llama-dir": "llama", "qwen-dir": "qwen2"}
    monkeypatch.setattr(hf, "config_model_type", lambda model_dir: types[model_dir])
    with pytest.raises(UnsupportedError):
        cli_main._resolve(command, ["--model_dir", "qwen-dir", "--model_dir", "llama-dir"])
    assert cli_main._resolve(command, ["--model_dir", "llama-dir", "--model_dir", "qwen-dir"]).__name__ == (
        "TorchLLM_PTQ_CLI"
    )
    with pytest.raises(UnsupportedError):
        cli_main._resolve(command, ["--model_d", "llama-dir"])


def test_the_flat_form_refusal_exits_3_with_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(hf, "config_model_type", lambda model_dir: "llama")
    monkeypatch.setattr(cli_main, "_require_backends", lambda: None)
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["torch-llm-ptq", "--model_dir", "m", "--quant_scheme", "fp8"])
    assert excinfo.value.code == 3 and "torch-llm-ptq llama --help" in capsys.readouterr().err


def test_per_layer_schemes_and_multi_device_reach_the_loader_the_config_and_the_quantizer(
    tmp_path: Path, fake_flow: dict[str, list[Any]]
) -> None:
    qcli = api.QuarkCLI(cache_root=tmp_path / "cache")
    plan = qcli.plan(
        "torch-llm-ptq",
        "llama",
        environment="current",
        model_dir="m",
        output_dir=tmp_path / "o",
        quant_scheme="int4_wo_128",
        layer_quant_scheme=["lm_head=int4_wo_32", "*down_proj=fp8"],
        multi_device=True,
        device="cuda",
    )
    assert "--layer-quant-scheme" in plan.argv and "--multi-device" in plan.argv
    assert qcli.run(plan).ok
    assert fake_flow["config"][0][-1] == {"lm_head": "int4_wo_32", "*down_proj": "fp8"}
    assert fake_flow["load"][0][-1] is True and fake_flow["multi_device"] == [True]


def test_the_previous_commands_options_are_regular_flags_and_checked(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Per-layer schemes, multi-device placement and a template file stay after the previous command goes."""
    schema = api.QuarkCLI(cache_root=tmp_path / "cache").describe("torch-llm-ptq", "llama")["params_schema"]
    assert {"layer_quant_scheme", "multi_device", "template_file"} <= set(schema["properties"])
    assert not [n for n, p in schema["properties"].items() if p.get("transition")]
    qcli = api.QuarkCLI(cache_root=tmp_path / "cache")
    request = {"model_dir": "m", "output_dir": tmp_path / "o", "environment": "current"}
    with pytest.raises(ValidationError, match="not PATTERN=SCHEME"):
        qcli.plan("torch-llm-ptq", "llama", quant_scheme="fp8", layer_quant_scheme=["lm_head"], **request)
    with pytest.raises(UnsupportedError, match="--multi-device runs without an algorithm"):
        qcli.plan("torch-llm-ptq", "llama", quant_scheme="int4_wo_128", algo=["awq"], multi_device=True, **request)
    with pytest.raises(SystemExit):
        cli_main.main(["torch-llm-ptq", "llama", "-h"])
    assert "[transition]" not in capsys.readouterr().out
    with pytest.raises(SystemExit):
        cli_main.main(["torch-llm-ptq", "llama", "--quant-scheme", "fp8", "--algo", "awq,gptq", "--check"])
    assert "Separate several values with spaces: --algo awq gptq" in capsys.readouterr().err


# --- shared helpers, against Quark's own functions ----------------------------------------------


def test_shared_helpers_call_quarks_llm_utilities(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import quark.contrib.llm_eval as llm_eval
    import quark.torch as quark_torch
    import quark.torch.utils.llm as llm_utils

    (tmp_path / "ckpt").mkdir()
    (tmp_path / "ckpt" / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    assert hf.read_model_type(str(tmp_path / "ckpt"), False) == "llama"

    model = SimpleNamespace(config=SimpleNamespace(model_type="llama"), device="cuda:0")
    loads: list[tuple[Any, ...]] = []
    monkeypatch.setattr(llm_utils, "get_model", lambda *a, **k: loads.append(a) or (model, None))
    monkeypatch.setattr(llm_utils, "preprocess_for_quantization", lambda m, **kwargs: None)
    monkeypatch.setattr(llm_utils, "get_tokenizer", lambda *a, **k: "tok")
    loaded = hf.load_llm("m", "cuda", False, 64)
    assert (loaded.model, loaded.tokenizer, loaded.model_type, loaded.device) == (model, "tok", "llama", "cuda:0")
    assert loads == [("m", "auto", "cuda", False, False)]  # the requested device, never accelerate's choice

    monkeypatch.setattr(llm_utils, "get_calib_dataloader", lambda **k: k)
    calibration = calib_llm.llm_calibration_loader("pileval", "tok", 8, 64, 16, "cpu")
    assert calibration["num_calib_data"] == 8 and calibration["drop_last"] is False  # 8 samples, batch 16: one batch

    saved: list[str] = []
    monkeypatch.setattr(quark_torch, "export_safetensors", lambda **k: saved.append(f"weights {k['output_dir']}"))
    tokenizer = SimpleNamespace(save_pretrained=lambda d: saved.append(f"tokenizer {d}"))
    export_st.export_quantized_llm(model, tokenizer, tmp_path / "out")
    assert saved == [f"tokenizer {tmp_path / 'out'}", f"weights {tmp_path / 'out'}"]  # the export restores last

    import datasets

    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: {"text": ["a", "b"]})
    monkeypatch.setattr(llm_eval, "ppl_eval", lambda m, enc, dev: SimpleNamespace(item=lambda: 7.0))
    assert perplexity.wikitext_perplexity(model, lambda text, return_tensors: text, "cpu") == 7.0


# --- tiny model, real flow ----------------------------------------------------------------------


# The tiny model's hidden size (192) is a multiple of 32 and 64 but not 128, so the group-128 rows
# were validated on TinyLlama-1.1B (hidden size 2048, see the recipe's validated_on) on an H100.
# Every combination the CI ran with the previous command on this model (test_torch_recipe_quick.py),
# and one of each other kind.
TINY_ROWS = [
    {"quant_scheme": "fp8", "kv_cache_dtype": "fp8"},
    {"quant_scheme": "int8"},
    {"quant_scheme": "int4_wo_32", "algo": ["awq"], "dataset": "pileval_for_awq_benchmark"},
    {"quant_scheme": "uint4_wo_32", "algo": ["awq"]},
    {"quant_scheme": "int4_wo_64", "algo": ["gptq"]},
    {"quant_scheme": "mxfp4"},
]


@pytest.mark.skipif(not os.environ.get("CUSTOM_CI_TINY_MODELS_CACHE"), reason="no tiny model cache")
@pytest.mark.parametrize(
    "row", TINY_ROWS, ids=[r["quant_scheme"] + "-" + "+".join(r.get("algo") or ["none"]) for r in TINY_ROWS]
)
def test_tiny_llama_quantizes_and_exports(row: dict[str, Any], tmp_path: Path) -> None:
    import torch

    qcli = api.QuarkCLI(cache_root=tmp_path / "cache")
    plan = qcli.plan(
        "torch-llm-ptq",
        "llama",
        environment="current",
        model_dir=os.environ["CUSTOM_CI_TINY_MODELS_CACHE"],
        output_dir=tmp_path / "out",
        device="cuda" if torch.cuda.is_available() else "cpu",
        num_calib_data=8,
        evaluate=False,
        **row,
    )
    result = qcli.run(plan)
    assert result.ok, result.error
    assert any(p.suffix == ".safetensors" for p in (tmp_path / "out").iterdir())
