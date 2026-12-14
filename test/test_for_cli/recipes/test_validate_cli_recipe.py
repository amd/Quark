#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""``tools/dev/validate_cli_recipe.py``, the GPU validation of a recipe's allowlist, with the model faked."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from quark.experimental.cli import api

TOOL = Path(__file__).resolve().parents[3] / "tools" / "dev" / "validate_cli_recipe.py"
# The rows these tests run: llama's int4_wo_128 rows without a KV cache.
WHERE = ["--where", "quant_scheme=int4_wo_128", "--where", "kv_cache_dtype=none"]
ALGOS = [
    r["algo"]
    for r in api.QuarkCLI().supported("torch-llm-ptq", "llama")
    if r["quant_scheme"] == "int4_wo_128" and r["kv_cache_dtype"] is None
]


@pytest.fixture
def tool(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    monkeypatch.setenv("QUARK_CLI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(api, "_default", None)
    spec = importlib.util.spec_from_file_location("validate_cli_recipe", TOOL)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The previous command, faked: it gives what the faked recipe gives (recipe_kit: perplexity 12.5).
    module.LEGACY["torch-llm-ptq"] = lambda params, output_dir: {"perplexity": 12.5}
    # Each row in this process, where the fakes apply (a real sweep runs each as its own quark-cli).
    module.run_as_command = module._run_as_command  # the real one, for the test of it
    module._run_as_command = lambda plan: module._run_in_process(api.QuarkCLI(), plan)
    return module


def test_the_matching_rows_run_and_make_a_table(
    tool: ModuleType, tmp_path: Path, fake_flow: dict[str, list[Any]], capsys: pytest.CaptureFixture[str]
) -> None:
    baselines: list[Any] = []
    tool.BASELINES["torch-llm-ptq"] = lambda params: baselines.append(params) or {"perplexity": 7.25}
    argv = ["torch-llm-ptq", "llama", "--model-dir", "m", *WHERE]
    argv += ["--set", "num-calib-data=128", "--baseline", "--report-dir", str(tmp_path / "report")]
    assert tool.main(argv) == 0
    table = capsys.readouterr().out
    header = "| quant_scheme | algo | kv_cache_dtype | status | perplexity | perplexity (previous command) | verdict |"
    assert header in table and "Unquantized: perplexity 7.25" in table
    assert "| int4_wo_128 | awq | none | succeeded | 12.5 | 12.5 | pass: matches the previous command |" in table
    assert "`--num-calib-data 128`" in table
    report = json.loads((tmp_path / "report" / "validation.json").read_text(encoding="utf-8"))
    assert [r["combination"]["algo"] for r in report["rows"]] == ALGOS and ["awq"] in ALGOS
    assert baselines[0].num_calib_data == 128 and baselines[0].multi_device is False  # the recipe's validated Params
    tool.main([*argv[:-2], "--report-dir", str(tmp_path / "half"), "--shard", "1/2"])
    half = json.loads((tmp_path / "half" / "validation.json").read_text(encoding="utf-8"))
    assert [r["combination"]["algo"] for r in half["rows"]] == ALGOS[1::2]
    assert (tmp_path / "report" / "validation.md").read_text(encoding="utf-8") == table.rstrip("\n") + "\n"
    assert fake_flow["calibration"][-1][2] == 128
    # Each row exported into a directory of its own; its model went, its run directory stayed.
    exports = sorted((tmp_path / "report" / "models").iterdir())
    assert len(exports) == len(ALGOS) and all([p.name for p in d.iterdir()] == [".quark-cli"] for d in exports)
    tool.main([*argv[:-2], "--report-dir", str(tmp_path / "report")])  # a rerun never touches earlier exports
    assert len(list((tmp_path / "report" / "models").iterdir())) == 2 * len(ALGOS)


def test_a_failed_row_is_reported_and_fails_the_run(
    tool: ModuleType, tmp_path: Path, fake_flow: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    from quark.experimental.cli.shared.export import safetensors as export_st

    def broken(model: Any, tokenizer: Any, output_dir: Path) -> None:
        raise RuntimeError("export failed")

    monkeypatch.setattr(export_st, "export_quantized_llm", broken)
    argv = [
        "torch-llm-ptq",
        "llama",
        "--model-dir",
        "m",
        "--where",
        "quant_scheme=fp8",
        "--where",
        "kv_cache_dtype=none",
    ]
    assert tool.main([*argv, "--report-dir", str(tmp_path / "r"), "--keep-models"]) == 1
    markdown = (tmp_path / "r" / "validation.md").read_text(encoding="utf-8")
    assert "| fp8 | none | none | failed |" in markdown and "export failed" in markdown
    with pytest.raises(SystemExit, match="no supported combination"):
        tool.main(["torch-llm-ptq", "llama", "--model-dir", "m", "--where", "quant_scheme=bf16"])
    with pytest.raises(SystemExit, match="K/N"):
        tool.main(["torch-llm-ptq", "llama", "--model-dir", "m", "--shard", "2/2"])
    with pytest.raises(SystemExit, match="NAME=VALUE"):
        tool.main(["torch-llm-ptq", "llama", "--model-dir", "m", "--set", "device"])
    with pytest.raises(SystemExit, match="cannot give quant_scheme: choose allowlist columns with --where"):
        tool.main(["torch-llm-ptq", "llama", "--model-dir", "m", "--set", "quant_scheme=fp8"])
    with pytest.raises(SystemExit, match="refuses these values"):
        tool.main(["torch-llm-ptq", "llama", "--model-dir", "m", "--set", "num_calib_data=0"])


def test_set_takes_json_lists_and_ctrl_c_stops_the_sweep(
    tool: ModuleType, tmp_path: Path, fake_flow: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    argv = ["torch-llm-ptq", "llama", "--model-dir", "m", *WHERE]
    assert tool.main([*argv, "--set", 'exclude_layers=["lm_head", "*gate*"]', "--report-dir", str(tmp_path / "a")]) == 0
    assert fake_flow["config"][-1][-2] == ["lm_head", "*gate*"]
    from quark.experimental.cli.shared.quant_config import llm_template

    def interrupted(*args: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(llm_template, "build_llm_config", interrupted)
    assert tool.main([*argv, "--report-dir", str(tmp_path / "b")]) == 130
    report = json.loads((tmp_path / "b" / "validation.json").read_text(encoding="utf-8"))
    assert report["interrupted"] and [r["status"] for r in report["rows"]] == ["interrupted"]  # nothing after it


def test_the_verdict_compares_with_the_previous_command_then_the_baseline(
    tool: ModuleType, tmp_path: Path, fake_flow: dict[str, list[Any]]
) -> None:
    tool.BASELINES["torch-llm-ptq"] = lambda params: {"perplexity": 10.0}
    argv = [
        "torch-llm-ptq",
        "llama",
        "--model-dir",
        "m",
        "--where",
        "quant_scheme=fp8",
        "--where",
        "kv_cache_dtype=none",
    ]

    def verdict(name: str, *flags: str) -> str:
        assert tool.main([*argv, *flags, "--report-dir", str(tmp_path / name)]) in (0, 1)
        return json.loads((tmp_path / name / "validation.json").read_text(encoding="utf-8"))["rows"][0]["verdict"]

    assert verdict("same", "--baseline") == "pass: matches the previous command"
    tool.LEGACY["torch-llm-ptq"] = lambda params, output_dir: {"perplexity": 12.0}
    assert verdict("off", "--baseline") == "FAIL: perplexity differs from the previous command by more than 1%"
    assert verdict("tolerant", "--baseline", "--tolerance", "0.05") == "pass: matches the previous command"

    def refuses(params: Any, output_dir: Path) -> dict[str, float]:
        raise RuntimeError("the previous command failed (exit 1): boom")

    tool.LEGACY["torch-llm-ptq"] = refuses
    assert verdict("baseline", "--baseline") == "pass: within 1.5x unquantized"  # 12.5 <= 15
    assert verdict("strict", "--baseline", "--max-ratio", "1.2") == "FAIL: perplexity above 1.2x unquantized"
    assert verdict("nothing") == "ran (no criterion)"
    assert verdict("skipped", "--no-legacy", "--baseline") == "pass: within 1.5x unquantized"
    markdown = (tmp_path / "strict" / "validation.md").read_text(encoding="utf-8")
    assert "previous command: the previous command failed (exit 1): boom" in markdown


def test_the_previous_command_gets_the_rows_settings(
    tool: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    calls: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> Any:
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="[QUARK-INFO]: Perplexity: 9.5\n", stderr="")

    monkeypatch.setattr(tool.subprocess, "run", run)
    params = SimpleNamespace(
        model_dir="m",
        quant_scheme="int4_wo_128",
        device="cpu",
        dataset="pileval",
        seq_len=64,
        num_calib_data=8,
        batch_size=1,
        algo=["rotation", "gptq"],
        kv_cache_dtype="fp8",
        exclude_layers=[],
        multi_device=False,
        layer_quant_scheme=["lm_head=int4_wo_32"],
        trust_remote_code=False,
        template_file=None,
    )
    assert tool._torch_llm_legacy(params, tmp_path / "row" / "previous-command") == {"perplexity": 9.5}
    argv = calls[0][3:]
    assert argv[argv.index("--quant_algo") + 1] == "rotation,gptq" and argv[argv.index("--kv_cache_dtype") + 1] == "fp8"
    assert argv[argv.index("--exclude_layers") + 1] == "--layer_quant_scheme"  # an empty list: exclude nothing
    assert "--no_trust_remote_code" in argv and "--multi_device" not in argv
    assert (tmp_path / "row" / "previous-command.log").read_text(encoding="utf-8").startswith("[QUARK-INFO]")


def test_resume_keeps_the_reported_rows_and_runs_the_rest(
    tool: ModuleType, tmp_path: Path, fake_flow: dict[str, list[Any]]
) -> None:
    argv = ["torch-llm-ptq", "llama", "--model-dir", "m", *WHERE]
    report_dir = tmp_path / "r"
    assert tool.main([*argv, "--shard", "0/2", "--report-dir", str(report_dir)]) == 0  # rows 0, 2, ...
    first = json.loads((report_dir / "validation.json").read_text(encoding="utf-8"))["rows"]
    runs = len(fake_flow["export"])
    assert tool.main([*argv, "--resume", "--report-dir", str(report_dir)]) == 0
    rows = json.loads((report_dir / "validation.json").read_text(encoding="utf-8"))["rows"]
    missing = len(ALGOS) - len(first)
    assert rows[: len(first)] == first and len(rows) == len(ALGOS) and len(fake_flow["export"]) == runs + missing
    with pytest.raises(SystemExit, match="reports another request"):
        tool.main([*argv, "--resume", "--set", "seq_len=64", "--report-dir", str(report_dir)])


def test_a_row_runs_as_its_own_quark_cli_command(
    tool: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    commands: list[list[str]] = []
    answers = iter(
        [
            {"kind": "result", "data": {"status": "succeeded", "metrics": {"perplexity": 9.5}, "run_dir": "/r"}},
            {"kind": "result", "data": {"status": "failed", "metrics": {}, "error": {"message": "boom"}}},
            {"kind": "error", "error": {"message": "unsupported"}},
        ]
    )

    def run(command: list[str], **kwargs: Any) -> Any:
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="log\n" + json.dumps(next(answers)) + "\n", stderr="")

    monkeypatch.setattr(tool.subprocess, "run", run)
    plan = SimpleNamespace(argv=("quark-cli", "torch-llm-ptq", "llama", "--quant-scheme", "fp8", "--no-venv"))
    assert tool.run_as_command(plan) == {"status": "succeeded", "metrics": {"perplexity": 9.5}, "run_dir": "/r"}
    assert commands[0][1:] == ["-m", "quark.experimental.cli.main", *plan.argv[1:], "--yes", "--format", "json"]
    assert tool.run_as_command(plan)["error"] == "boom"
    assert tool.run_as_command(plan) == {"status": "refused", "metrics": {}, "error": "unsupported"}
    monkeypatch.setattr(tool.subprocess, "run", lambda c, **k: SimpleNamespace(returncode=130, stdout="", stderr=""))
    assert tool.run_as_command(plan)["status"] == "interrupted"
