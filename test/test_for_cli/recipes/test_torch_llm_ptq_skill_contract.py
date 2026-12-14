#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""What the ``quark-torch-ptq`` agent skill relies on when it runs ``quark-cli torch-llm-ptq <recipe>``.

``skills/quark-torch-ptq/references/recipe-command.md`` tells an agent to drive the recipe with
``--format json`` and exit codes only. These tests walk its steps in order, the way the skill does,
and fail when the CLI stops answering the way that reference says: one JSON object on stdout per
command, the documented ``kind`` and fields, and the documented exit codes. The skill finds a model's
recipe by its ``model_type``; the steps are walked with ``llama``. The model, dataset and quantizer are
faked (``conftest.py``).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from recipe_kit import model_type_of

from quark.experimental.cli import api
from quark.experimental.cli import main as cli_main
from quark.experimental.cli.core.environment import ManagedVenv, venv_python
from quark.experimental.cli.core.host import HostProbe
from quark.experimental.cli.core.registry import PackageSource, RecipeRegistry
from quark.experimental.cli.core.runner import InProcessRunner

REPO_ROOT = Path(__file__).resolve().parents[3]
REFERENCE = REPO_ROOT / "skills" / "quark-torch-ptq" / "references" / "recipe-command.md"
RECIPE = ["torch-llm-ptq", "llama"]


@pytest.fixture(autouse=True)
def fresh_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("QUARK_CLI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("QUARK_CLI_ACCELERATOR", "cpu")
    monkeypatch.setattr(api, "_default", None)
    # However this machine installed Quark, plan as for a release (a managed venv takes Quark from an index).
    monkeypatch.setattr(HostProbe, "quark_install_spec", ("amd-quark==0.14",))


def quark_cli(capsys: pytest.CaptureFixture[str], *flags: str) -> tuple[int, dict[str, Any]]:
    """Run ``quark-cli torch-llm-ptq llama <flags> --format json`` as the skill does: exit code + stdout."""
    try:
        cli_main.main([*RECIPE, *flags, "--format", "json"])
        code = 0
    except SystemExit as e:
        code = int(e.code or 0)
    (line,) = capsys.readouterr().out.splitlines()  # one JSON object, nothing else on stdout
    answer = json.loads(line)
    assert answer["schema_version"] == 1
    return code, answer


class RecordingInstaller:
    """Builds an empty venv instead of syncing the family lock. The recipe then runs in this
    interpreter (see ``managed``), where the faked model and quantizer apply."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def create_venv(self, venv_dir: Path, base_python: Path) -> None:
        self.calls.append("create_venv")
        venv_python(venv_dir).parent.mkdir(parents=True)
        venv_python(venv_dir).touch()

    def sync(self, *args: Any, **kwargs: Any) -> None:
        self.calls.append("sync")

    def install_quark(self, *args: Any) -> None:
        self.calls.append("install_quark")

    def check_import(self, *args: Any) -> None:
        self.calls.append("check_import")


@pytest.fixture
def managed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> RecordingInstaller:
    """The recipe's own environment, as the skill uses it by default, without uv or a download."""
    installer = RecordingInstaller()
    monkeypatch.setattr(api, "_default", api.QuarkCLI(installer=installer, cache_root=tmp_path / "cache"))
    monkeypatch.setattr(ManagedVenv, "runner", lambda self, python, output: InProcessRunner(output))
    return installer


def request(tmp_path: Path, *flags: str) -> list[str]:
    return ["--model-dir", str(tmp_path / "TinyLlama"), "--output-dir", str(tmp_path / "out"), *flags]


def test_quark_cli_answers_as_a_process(tmp_path: Path) -> None:
    """The steps below call quark-cli in this process; an agent runs it as a command. One real process
    each for a read-only answer and a refusal: one JSON line on stdout and the documented exit code."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")])}
    command = [sys.executable, "-m", "quark.experimental.cli.main", *RECIPE]
    described = subprocess.run([*command, "--describe", "--format", "json"], capture_output=True, text=True, env=env)
    assert described.returncode == 0, described.stderr
    assert json.loads(described.stdout)["kind"] == "describe"
    checked = subprocess.run(
        [*command, "--quant-scheme", "nvfp4", "--algo", "awq", "--check", "--format", "json"],
        capture_output=True,
        text=True,
        env=env,
    )
    (line,) = checked.stdout.splitlines()
    assert checked.returncode == 3 and json.loads(line)["data"]["near_matches"]


def test_describe_and_list_supported_give_the_choices(capsys: pytest.CaptureFixture[str]) -> None:
    code, described = quark_cli(capsys, "--describe")
    assert code == 0 and described["kind"] == "describe"
    properties = described["data"]["params_schema"]["properties"]
    assert set(described["data"]["params_schema"]["required"]) == {"model_dir", "output_dir", "quant_scheme"}
    assert "fp8" in properties["quant_scheme"]["enum"] and properties["trust_remote_code"]["default"] is False

    code, supported = quark_cli(capsys, "--list-supported")
    assert code == 0 and supported["kind"] == "supported"
    assert {"quant_scheme": "fp8", "algo": None, "kv_cache_dtype": "fp8"} in supported["data"]


def test_check_answers_0_or_3_with_near_matches(capsys: pytest.CaptureFixture[str]) -> None:
    code, checked = quark_cli(capsys, "--quant-scheme", "fp8", "--kv-cache-dtype", "fp8", "--check")
    assert code == 0 and checked["kind"] == "check" and checked["data"]["ok"] is True

    code, checked = quark_cli(capsys, "--quant-scheme", "nvfp4", "--algo", "awq", "--check")
    assert code == 3 and checked["data"]["ok"] is False
    assert {"quant_scheme": "nvfp4", "algo": None, "kv_cache_dtype": None} in checked["data"]["near_matches"]


def test_dry_run_shows_the_command_and_where_it_runs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code, plan = quark_cli(
        capsys, *request(tmp_path, "--quant-scheme", "fp8", "--no-evaluate", "--no-venv", "--dry-run")
    )
    assert code == 0 and plan["kind"] == "plan"
    assert plan["data"]["argv"][:3] == ["quark-cli", *RECIPE] and "--no-venv" in plan["data"]["argv"]
    assert plan["data"]["environment"]["kind"] == "current" and not plan["data"]["environment"]["needs_confirmation"]

    code, plan = quark_cli(capsys, *request(tmp_path, "--quant-scheme", "fp8", "--dry-run"))
    environment = plan["data"]["environment"]
    assert code == 0 and environment["kind"] == "managed" and environment["needs_confirmation"]
    assert environment["venv_dir"] and environment["extras"] == ["cpu"]
    assert not (tmp_path / "out").exists() and not (tmp_path / "cache").exists()


def test_installing_without_yes_exits_4_and_installs_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code, refused = quark_cli(capsys, *request(tmp_path, "--quant-scheme", "fp8"))
    assert code == 4 and refused["kind"] == "error" and refused["error"]["type"] == "ConfirmationRequired"
    assert not (tmp_path / "out").exists() and not (tmp_path / "cache" / "venvs").exists()


def test_by_default_the_run_builds_the_recipes_environment_once_approved(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fake_flow: dict[str, list[Any]], managed: RecordingInstaller
) -> None:
    flags = request(tmp_path, "--quant-scheme", "fp8", "--kv-cache-dtype", "fp8")
    _, previewed = quark_cli(capsys, *flags, "--dry-run")  # what Checkpoint 3 shows
    environment = previewed["data"]["environment"]
    assert environment["kind"] == "managed" and environment["needs_confirmation"] and not environment["reuse"]
    assert not {"--no-venv", "--venv", "--yes"} & set(previewed["data"]["argv"])

    code, refused = quark_cli(capsys, *flags)  # the user has not approved the build
    assert code == 4 and refused["error"]["type"] == "ConfirmationRequired" and managed.calls == []

    code, result = quark_cli(capsys, *flags, "--yes")  # approved at Checkpoint 3
    assert code == 0 and result["data"]["status"] == "succeeded", result
    assert managed.calls == ["create_venv", "sync", "install_quark", "check_import"]
    run_dir = Path(result["data"]["run_dir"])
    assert json.loads((run_dir / "plan.json").read_text(encoding="utf-8")) == previewed["data"]

    _, again = quark_cli(capsys, *flags, "--dry-run")  # later runs reuse it, and need no approval
    assert again["data"]["environment"]["reuse"] and not again["data"]["environment"]["needs_confirmation"]
    code, _ = quark_cli(capsys, *flags)
    assert code == 0 and managed.calls.count("create_venv") == 1


def test_a_run_runs_the_dry_run_and_records_its_progress_and_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fake_flow: dict[str, list[Any]]
) -> None:
    flags = request(tmp_path, "--quant-scheme", "fp8", "--kv-cache-dtype", "fp8", "--no-venv")
    _, previewed = quark_cli(capsys, *flags, "--dry-run")  # the skill's cli_plan
    code, result = quark_cli(capsys, *flags)
    data = result["data"]
    assert code == 0 and result["kind"] == "result" and data["status"] == "succeeded" and data["error"] is None
    assert data["artifacts"] == {"model": str(tmp_path / "out")} and data["metrics"] == {"perplexity": 12.5}

    run_dir = Path(data["run_dir"])
    assert [p.name for p in (tmp_path / "out" / ".quark-cli").glob("llama-*")] == [run_dir.name]
    assert json.loads((run_dir / "result.json").read_text(encoding="utf-8")) == data
    assert json.loads((run_dir / "plan.json").read_text(encoding="utf-8")) == previewed["data"]  # the approved run

    lines = (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    assert all(isinstance(e["time"], float) for e in events)
    assert [e["message"] for e in events if e["kind"] == "progress"] == [
        "loading model",
        "calibrating",
        "exporting",
        "evaluating",
    ]
    assert {"kind": "artifact", "name": "model", "path": str(tmp_path / "out")}.items() <= events[3].items()
    assert {"kind": "metric", "name": "perplexity", "value": 12.5}.items() <= events[-1].items()


def test_a_failed_run_exits_5_with_the_error_and_its_log(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fake_flow: dict[str, list[Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def out_of_memory(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("HIP out of memory")

    monkeypatch.setattr("quark.experimental.cli.shared.model_loaders.hf.load_llm", out_of_memory)
    code, result = quark_cli(capsys, *request(tmp_path, "--quant-scheme", "fp8", "--no-venv"))
    error = result["data"]["error"]
    assert code == 5 and result["data"]["status"] == "failed" and error["type"] == "RecipeRunError"
    assert "HIP out of memory" in error["message"] and "Traceback" in Path(error["log"]).read_text(encoding="utf-8")


def test_other_model_types_and_bad_values_are_refused_before_running(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("quark.experimental.cli.shared.model_loaders.hf.config_model_type", lambda model_dir: "qwen2")
    code, refused = quark_cli(capsys, *request(tmp_path, "--quant-scheme", "fp8", "--no-venv", "--dry-run"))
    assert code == 3 and refused["error"]["type"] == "UnsupportedError"
    code, refused = quark_cli(capsys, *request(tmp_path, "--quant-scheme", "fp8", "--num-calib-data", "0"))
    assert code == 2 and refused["kind"] == "error"


def test_the_references_flag_table_names_real_recipe_flags(capsys: pytest.CaptureFixture[str]) -> None:
    """Every recipe flag the skill maps a flat flag to is one the recipe accepts."""
    _, described = quark_cli(capsys, "--describe")
    accepted = {"--no-venv", "--yes", "--format"}
    for name, schema in described["data"]["params_schema"]["properties"].items():
        flag = "--" + name.replace("_", "-")
        accepted |= {flag, "--no-" + flag[2:]} if schema.get("type") == "boolean" else {flag}
    table = REFERENCE.read_text(encoding="utf-8").split("## Flag mapping", 1)[1].split("\n## ", 1)[0]
    mapped = set(re.findall(r"\|[^|\n]*\| `(--[a-z][a-z-]*)", table))
    assert mapped and mapped <= accepted, mapped - accepted


@pytest.mark.parametrize("name", RecipeRegistry([PackageSource()]).recipes("torch-llm-ptq"))
def test_each_recipe_is_found_from_its_model_type(name: str) -> None:
    """The skill looks for the model_type in lowercase with dashes for underscores."""
    loaded = RecipeRegistry([PackageSource()]).load("torch-llm-ptq", name)
    assert model_type_of(loaded).lower().replace("_", "-") == name


def test_a_model_type_without_a_recipe_answers_exit_2(capsys: pytest.CaptureFixture[str]) -> None:
    """The skill then uses the flat command."""
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["torch-llm-ptq", "qwen3-5-moe", "--describe", "--format", "json"])
    (line,) = capsys.readouterr().out.splitlines()
    answer = json.loads(line)
    assert (
        excinfo.value.code == 2
        and answer["kind"] == "error"
        and "Unknown recipe 'qwen3-5-moe'" in answer["error"]["message"]
    )
