#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""End-to-end tests of the Python API, both runners and the CLI dispatch (QUARK-681 Phase 0).

The recipes come from ``fixture_recipes``; uv and GPU probing are faked, the managed venv is a
real venv that sees this interpreter's packages, so the subprocess runner really runs a child.
Nothing here is skipped on Windows.
"""

from __future__ import annotations

import argparse
import dataclasses
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from cli_core_fakes import (
    DEMO_PROJECT,
    FIXTURE_PACKAGE,
    REPO_ROOT,
    DemoCommand,
    FakeInstaller,
    LegacyDemo,
    fixture_service,
)

from quark.experimental.cli import api
from quark.experimental.cli import main as cli_main
from quark.experimental.cli.core import child, prompts, recipe_command
from quark.experimental.cli.core.environment import remove_tree, venv_python
from quark.experimental.cli.core.errors import (
    ConfirmationRequired,
    EnvironmentBuildError,
    QuarkCLIError,
    RecipeRunError,
    UnsupportedError,
    ValidationError,
)
from quark.experimental.cli.core.lock import FileLock
from quark.experimental.cli.core.output import RunOutput
from quark.experimental.cli.core.params import Params
from quark.experimental.cli.core.presenters import TextPresenter
from quark.experimental.cli.core.recipe import Recipe, RunContext
from quark.experimental.cli.core.recipe_command import RecipeCommand
from quark.experimental.cli.core.registry import LoadedRecipe, PackageSource, RecipeRegistry
from quark.experimental.cli.core.runner import PROTOCOL, PROTOCOL_VAR, InProcessRunner, SubprocessRunner
from quark.experimental.cli.core.support_matrix import SupportMatrix

TEST_ROOT = REPO_ROOT / "test"


# --- Python API -------------------------------------------------------------------------------


def test_discovery_and_describe(tmp_path: Path) -> None:
    qcli = fixture_service(tmp_path)
    assert qcli.subcommands() == ["demo"]
    assert qcli.recipes("demo") == ["echo", "fail-hard"]
    described = qcli.describe("demo", "echo")
    assert described["params_schema"]["properties"]["times"]["exclusiveMinimum"] == 0
    assert {"mode": "upper", "shout": False} in qcli.supported("demo", "echo")


def test_check_uses_defaults_and_never_raises(tmp_path: Path) -> None:
    qcli = fixture_service(tmp_path)
    assert qcli.check("demo", "echo").ok
    result = qcli.check("demo", "echo", shout=True)
    assert not result.ok and result.near_matches


def test_plan_refuses_exactly_what_check_calls_unsupported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    qcli = fixture_service(tmp_path)
    asked: list[dict[str, Any]] = []
    check = qcli.check
    monkeypatch.setattr(
        qcli, "check", lambda sub, recipe, **values: asked.append(values) or check(sub, recipe, **values)
    )
    with pytest.raises(UnsupportedError) as excinfo:
        qcli.plan("demo", "echo", message="hi", shout=True)
    assert asked == [{"mode": "lower", "shout": True}]  # the request's supported-combination columns
    near = [dict(r) for r in qcli.check("demo", "echo", shout=True).near_matches]
    assert excinfo.value.details["near_matches"] == near


def test_plan_validates_like_the_cli_and_builds_nothing(tmp_path: Path) -> None:
    qcli = fixture_service(tmp_path)
    with pytest.raises(ValidationError, match="--times"):
        qcli.plan("demo", "echo", message="hi", times=0)
    with pytest.raises(UnsupportedError):
        qcli.plan("demo", "echo", message="hi", shout=True)
    plan = qcli.plan("demo", "echo", message="hi", mode="upper")
    assert plan.argv == ("quark-cli", "demo", "echo", "--message", "hi", "--mode", "upper")
    assert plan.environment.needs_confirmation
    assert not (tmp_path / "venvs").exists()


def test_plan_without_an_equivalent_command_line(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The API accepts values flags cannot express; the plan then has no command line."""

    def unwritable(params: object, given: object) -> list[str]:
        raise ValueError("--algo (algo) = None cannot be given on the command line")

    monkeypatch.setattr(api, "to_argv", unwritable)
    plan = fixture_service(tmp_path).plan("demo", "echo", message="hi")
    assert plan.argv == () and plan.to_dict()["argv"] == []
    out = io.StringIO()
    TextPresenter(out).show("plan", plan.to_dict())
    assert "Command:     (these values cannot be written as quark-cli flags)" in out.getvalue()


def test_run_in_process(tmp_path: Path) -> None:
    qcli = fixture_service(tmp_path)
    out = tmp_path / "out"
    result = qcli.run(qcli.plan("demo", "echo", environment="current", message="Hi", times=2, output_dir=out))
    assert result.ok and result.metrics == {"length": 4.0, "times": 2}
    assert (out / "echo.txt").read_text(encoding="utf-8") == "hihi"
    assert result.run_dir.parent == out / ".quark-cli"
    assert {"plan.json", "result.json", "events.jsonl"} <= {p.name for p in result.run_dir.iterdir()}


@pytest.mark.parametrize(
    "message,exit_code,error_type", [("boom", 5, "RecipeRunError"), ("invalid", 2, "ValidationError")]
)
def test_failures_are_structured_results(tmp_path: Path, message: str, exit_code: int, error_type: str) -> None:
    qcli = fixture_service(tmp_path)
    result = qcli.run(qcli.plan("demo", "echo", environment="current", message=message))
    assert result.exit_code == exit_code and result.error is not None and result.error["type"] == error_type
    with pytest.raises((RecipeRunError, ValidationError)):
        result.raise_for_status()


def test_managed_run_needs_approval_then_runs_in_a_child_process(tmp_path: Path) -> None:
    installer = FakeInstaller()
    qcli = fixture_service(tmp_path / "cache", installer)
    plan = qcli.plan("demo", "echo", message="hi", output_dir=tmp_path / "out")
    with pytest.raises(ConfirmationRequired) as excinfo:
        qcli.run(plan)
    assert excinfo.value.exit_code == 4 and not installer.calls
    with pytest.raises(ConfirmationRequired):
        qcli.run(plan, confirm=lambda p: False)

    result = qcli.run(plan, confirm=lambda p: True)
    assert result.ok, result.error
    assert (result.run_dir / "params.json").is_file()
    assert result.metrics["length"] == 2.0
    # Second run reuses the venv: nothing to approve, nothing installed.
    second = qcli.plan("demo", "echo", message="again")
    assert second.environment.reuse and not second.environment.needs_confirmation


def test_child_crash_without_result_is_reported(tmp_path: Path) -> None:
    qcli = fixture_service(tmp_path)
    result = qcli.run(qcli.plan("demo", "fail-hard"), yes=True)
    assert result.exit_code == 5 and result.error is not None and "code 9" in result.error["message"]


def test_the_working_directory_never_shadows_the_venvs_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A user running quark-cli from a Quark checkout still gets the venv's amd-quark in the recipe."""
    (tmp_path / "cwd" / "quark").mkdir(parents=True)
    (tmp_path / "cwd" / "quark" / "__init__.py").write_text("raise ImportError('shadowed')\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path / "cwd")
    qcli = fixture_service(tmp_path / "cache")
    result = qcli.run(qcli.plan("demo", "echo", message="hi"), yes=True)
    assert result.ok, result.error


def test_non_ascii_values_and_paths_survive_the_child_process(tmp_path: Path) -> None:
    """params.json, result.json and the recipe's files are UTF-8 whatever the OS's code page is."""
    qcli = fixture_service(tmp_path / "cache")
    out = tmp_path / "saída 输出"
    result = qcli.run(qcli.plan("demo", "echo", message="Grüße 模型", output_dir=out), yes=True)
    assert result.ok, result.error
    assert (out / "echo.txt").read_text(encoding="utf-8") == "grüße 模型"
    assert result.artifacts["echo"] == str(out / "echo.txt") and result.metrics["length"] == 8.0


# --- CLI dispatch (main.py + RecipeCommand) ---------------------------------------------------


@pytest.fixture
def demo_cli(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    monkeypatch.setenv("QUARK_CLI_TEST_CACHE", str(tmp_path / "cache"))
    demo = cli_main._Command("demo", "demo", "cli_core_fakes:DemoCommand", needs_backends=False)
    monkeypatch.setattr(cli_main, "COMMANDS", (*cli_main.COMMANDS, demo))
    # The demo's flat command is a stand-in that imports neither torch nor onnxruntime, which the
    # framework jobs do not install.
    monkeypatch.setattr(cli_main, "_require_backends", lambda: None)
    return tmp_path


def _json(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    out: dict[str, object] = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    return out


def test_cli_json_outputs(demo_cli: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cli_main.main(["demo", "echo", "--list-supported", "--format", "json"])
    assert _json(capsys)["kind"] == "supported"
    cli_main.main(["demo", "echo", "--describe", "--format", "json"])
    assert _json(capsys)["kind"] == "describe"
    cli_main.main(["demo", "echo", "--message", "hi", "--dry-run", "--format", "json"])
    plan = _json(capsys)
    assert plan["kind"] == "plan" and plan["data"]["environment"]["needs_confirmation"]  # type: ignore[index]
    cli_main.main(["demo", "echo", "--message", "hi", "--no-venv", "--format", "json"])
    assert _json(capsys)["data"]["status"] == "succeeded"  # type: ignore[index]


# The CLI form of each API call: drift between the two fails the tests below.
CLI_FORM = {
    "subcommands": ["-h"],
    "recipes": ["demo", "-h"],
    "describe": ["--describe"],
    "supported": ["--list-supported"],
    "check": ["--check"],
    "plan": ["--dry-run"],
    "run": [],
}


def test_every_api_call_has_a_cli_form(demo_cli: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A method added to the API without a CLI form, or a module-level function without its method, fails."""
    methods = {name for name, value in vars(api.QuarkCLI).items() if callable(value) and not name.startswith("_")}
    functions = {
        name
        for name, value in vars(api).items()
        if callable(value) and not isinstance(value, type) and value.__module__ == api.__name__ and name[0] != "_"
    }
    assert methods == set(CLI_FORM) == functions, (methods, functions)
    for call in ("subcommands", "recipes"):  # what -h lists is what the API returns
        with pytest.raises(SystemExit):
            cli_main.main(CLI_FORM[call])
        listed = capsys.readouterr().out
        args = ("demo",) if call == "recipes" else ()
        assert all(name in listed for name in getattr(DemoCommand.service(), call)(*args))


@pytest.mark.parametrize(
    ("call", "kind"), [("describe", "describe"), ("supported", "supported"), ("check", "check"), ("plan", "plan")]
)
def test_the_cli_prints_what_the_api_returns(
    call: str, kind: str, demo_cli: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The CLI prints the API's own answer, so the two cannot drift: same request, same data."""
    request = ["--message", "hi", "--mode", "upper"]
    flags = [] if call in ("describe", "supported") else request
    cli_main.main(["demo", "echo", *flags, *CLI_FORM[call], "--format", "json"])
    printed = _json(capsys)
    service = DemoCommand.service()
    values = {} if call in ("describe", "supported") else {"message": "hi", "mode": "upper"}
    answer = getattr(service, call)("demo", "echo", **values)
    expected = answer.to_dict() if hasattr(answer, "to_dict") else answer
    if call == "check":
        expected = {**expected, "message": answer.message()}
    assert printed["kind"] == kind and printed["data"] == json.loads(json.dumps(expected, default=str))


@pytest.mark.parametrize(
    "argv,code,error_type",
    [
        (["demo", "echo", "--check", "--shout"], 3, None),
        (["demo", "echo", "--message", "hi", "--times", "0"], 2, "ValidationError"),
        (["demo", "echo", "--message", "hi"], 4, "ConfirmationRequired"),
        (["demo", "echo", "--message", "boom", "--no-venv"], 5, None),
    ],
)
def test_cli_exit_codes(
    demo_cli: Path, capsys: pytest.CaptureFixture[str], argv: list[str], code: int, error_type: str | None
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main([*argv, "--format", "json"])
    assert excinfo.value.code == code
    payload = _json(capsys)
    if error_type:
        assert payload["error"]["type"] == error_type  # type: ignore[index]


def test_cli_bad_choice_is_one_line_exit_2(demo_cli: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["demo", "echo", "--message", "hi", "--mode", "shouty"])
    assert excinfo.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_no_recipe_token_runs_the_flat_command_silently(demo_cli: Path, capsys: pytest.CaptureFixture[str]) -> None:
    LegacyDemo.ran_with.clear()
    cli_main.main(["demo", "--old_flag", "x"])
    assert LegacyDemo.ran_with[-1].old_flag == "x"
    assert capsys.readouterr().err == ""  # it serves the models without a recipe: no note


def test_a_mistyped_recipe_is_one_json_error_not_the_flat_command(
    demo_cli: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    LegacyDemo.ran_with.clear()
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["demo", "ecko", "--message", "hi", "--format", "json"])
    error = _json(capsys)["error"]
    assert excinfo.value.code == 2 and error["type"] == "ValidationError"  # type: ignore[index]
    assert "Did you mean: echo?" in error["message"] and not LegacyDemo.ran_with  # type: ignore[index]


def test_an_unknown_flag_is_one_json_error_exit_2(demo_cli: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["demo", "echo", "--message", "hi", "--bogus-flag", "--check", "--format", "json"])
    assert excinfo.value.code == 2
    out = capsys.readouterr().out
    error = json.loads(out)
    assert error["kind"] == "error" and error["error"]["type"] == "ValidationError"
    assert "--bogus-flag" in error["error"]["message"] and "usage:" not in out


def test_a_recipe_that_cannot_load_leaves_its_family_working(
    demo_cli: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    load = RecipeRegistry.load

    def broken_echo(self: RecipeRegistry, subcommand: str, name: str) -> LoadedRecipe:
        if name == "echo":
            raise QuarkCLIError(f"Recipe '{subcommand} {name}' cannot be loaded: ImportError: no torch")
        return load(self, subcommand, name)

    monkeypatch.setattr(RecipeRegistry, "load", broken_echo)
    with pytest.raises(SystemExit):
        cli_main.main(["demo", "-h"])
    assert "cannot be loaded" in capsys.readouterr().out  # listed, with the reason
    cli_main.main(["demo", "fail-hard", "--describe", "--format", "json"])
    assert _json(capsys)["kind"] == "describe"  # the other recipes still work
    LegacyDemo.ran_with.clear()
    cli_main.main(["demo", "--old_flag", "x"])
    assert LegacyDemo.ran_with  # and so does the flat command
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["demo", "echo", "--message", "hi", "--format", "json"])
    assert excinfo.value.code == 1 and "ImportError: no torch" in _json(capsys)["error"]["message"]  # type: ignore[index]


def test_the_flat_command_refuses_the_migrated_model_types(demo_cli: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert DemoCommand.flat_model_type(argparse.Namespace(old_flag="x")) is None  # a family that cannot tell
    DemoCommand.refuse_flat(["--old_flag", "x"], LegacyDemo)
    monkeypatch.setattr(DemoCommand, "migrated", {"demo": "fail-hard"})
    seen: list[argparse.Namespace] = []
    monkeypatch.setattr(DemoCommand, "flat_model_type", classmethod(lambda cls, args: seen.append(args) or "demo"))
    with pytest.raises(UnsupportedError, match="quantized by the 'fail-hard' recipe"):
        DemoCommand.refuse_flat(["--old_flag", "x", "--old_flag", "y"], LegacyDemo)
    assert seen[-1].old_flag == "y"  # read with the flat command's own parser: the last one wins, as there
    DemoCommand.refuse_flat(["--old_flag", "x", "--help"], LegacyDemo)  # help is never refused
    DemoCommand.refuse_flat(["--old_flag"], LegacyDemo)  # the flat command rejects these arguments itself
    monkeypatch.setattr(DemoCommand, "flat_model_type", classmethod(lambda cls, args: "other"))
    DemoCommand.refuse_flat(["--old_flag", "x"], LegacyDemo)  # not migrated: the flat command runs


def test_missing_packages_of_a_subcommand_give_a_friendly_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ghost = cli_main._Command("ghost", "x", "no_such_module_xyz:Cmd", needs_backends=False)
    monkeypatch.setattr(cli_main, "COMMANDS", (ghost,))
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["ghost"])
    assert excinfo.value.code == 1 and "pip install amd-quark[cli]" in capsys.readouterr().err
    with pytest.raises(ImportError, match="no_such_module_xyz"):  # what callers of the whole parser catch
        cli_main.get_cli_parser()


def test_top_level_help_imports_no_subcommand_module() -> None:
    code = (
        "import sys\n"
        "from quark.experimental.cli.main import main\n"
        "try:\n    main(['-h'])\nexcept SystemExit:\n    pass\n"
        "loaded = [m for m in sys.modules if m.startswith(('quark.experimental.cli.quark_onnx', 'torch', 'timm'))]\n"
        "print('LOADED', loaded)\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")])}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True).stdout
    assert "LOADED []" in out


def test_fixture_package_is_importable() -> None:
    __import__(FIXTURE_PACKAGE + ".demo.echo.recipe")
    assert DemoCommand.legacy


# --- concurrent runs --------------------------------------------------------------------------


def test_second_run_on_the_same_output_dir_fails_fast(tmp_path: Path) -> None:
    qcli = fixture_service(tmp_path)
    out = tmp_path / "out"
    plan = qcli.plan("demo", "echo", environment="current", message="hi", output_dir=out)
    with (
        FileLock(out / ".quark-cli" / "output.lock"),
        pytest.raises(QuarkCLIError, match="Another quark-cli run .* is writing to"),
    ):
        qcli.run(plan)
    assert qcli.run(plan).ok  # free again once the other run is done


def test_every_run_gets_its_own_run_directory(tmp_path: Path) -> None:
    qcli = fixture_service(tmp_path)
    plan = qcli.plan("demo", "echo", environment="current", message="hi")
    assert len({qcli.run(plan).run_dir for _ in range(3)}) == 3


def test_unexpected_errors_get_a_traceback_file_per_process(
    demo_cli: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("QUARK_CLI_CACHE", str(demo_cli / "qcli-cache"))

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("kaboom")

    monkeypatch.setattr(api.QuarkCLI, "plan", explode)
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["demo", "echo", "--message", "hi", "--no-venv"])
    assert excinfo.value.code == 1
    logs = list((demo_cli / "qcli-cache" / "errors").glob(f"*-{os.getpid()}.log"))
    assert len(logs) == 1 and "kaboom" in logs[0].read_text(encoding="utf-8")
    assert str(logs[0]) in capsys.readouterr().err


# --- the rest of the adapters: shortcuts, child entry point, presenters, prompts ---------------


def test_module_level_shortcuts_use_one_default_service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(api, "_default", None)
    monkeypatch.setenv("QUARK_CLI_CACHE", str(tmp_path / "default-cache"))
    assert api._api() is api._api() and api._api().cache_root == tmp_path / "default-cache"
    monkeypatch.setattr(api, "_default", fixture_service(tmp_path))
    assert api.subcommands() == ["demo"] and api.recipes("demo") == ["echo", "fail-hard"]
    assert api.describe("demo", "echo")["name"] == "echo" and api.supported("demo", "echo")
    assert api.check("demo", "echo").ok
    assert api.run(api.plan("demo", "echo", environment="current", message="hi")).ok
    assert RecipeCommand.service() is api._api()
    with pytest.raises(ValidationError, match="no Python interpreter"):
        api.plan("demo", "echo", environment=tmp_path / "not-a-venv", message="hi")


def test_child_entry_point_runs_in_this_process(tmp_path: Path) -> None:
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"message": "Olá"}), encoding="utf-8")
    module = FIXTURE_PACKAGE + ".demo.echo.recipe"
    assert child.main([module, str(params), str(tmp_path / "result.json")]) == 0
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))["metrics"]["length"] == 3.0
    with pytest.raises(TypeError, match="not a Recipe"):
        child.main(["cli_core_fakes", str(params), str(tmp_path / "r.json")])


def test_a_child_refuses_a_contract_version_it_does_not_know(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A frozen recipe's venv holds an older Quark, whose child must not misread a newer quark-cli."""
    params = tmp_path / "params.json"
    params.write_text(json.dumps({"message": "hi"}), encoding="utf-8")
    module = FIXTURE_PACKAGE + ".demo.echo.recipe"
    monkeypatch.setenv(PROTOCOL_VAR, PROTOCOL)
    assert child.main([module, str(params), str(tmp_path / "ok.json")]) == 0
    monkeypatch.setenv(PROTOCOL_VAR, "99")
    assert child.main([module, str(params), str(tmp_path / "result.json")]) == 1
    result = json.loads((tmp_path / "result.json").read_text(encoding="utf-8"))
    assert result["status"] == "failed" and result["error"]["supported"] == PROTOCOL
    assert "version 99 of the recipe-process contract" in result["error"]["message"]


def test_text_presenter_renders_every_kind(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = io.StringIO()
    text = TextPresenter(out)
    qcli = fixture_service(tmp_path)
    text.show("supported", qcli.supported("demo", "echo"))
    text.show("check", {"message": qcli.check("demo", "echo").message()})
    text.show("plan", qcli.plan("demo", "echo", message="hi").to_dict())
    text.show("plan", qcli.plan("demo", "echo", environment="current", message="hi").to_dict())
    result = qcli.run(qcli.plan("demo", "echo", environment="current", message="boom", output_dir=tmp_path / "o"))
    text.show("result", result.to_dict())
    ok = qcli.run(qcli.plan("demo", "echo", environment="current", message="hi", output_dir=tmp_path / "o2"))
    text.show("result", ok.to_dict())
    text.show("describe", {"name": "echo"})
    shown = out.getvalue()
    for expected in (
        "mode  shout",
        "Supported:",
        "locked packages:",
        "extras rocm",
        "install the locked packages",
        "Environment: current",
        "Run failed",
        "echo: ",
        "length = 2.0",
        '"name": "echo"',
    ):
        assert expected in shown, expected
    assert "RuntimeError: boom" in capsys.readouterr().err


def test_prompts_without_and_with_a_terminal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert prompts.interactive() is False  # pytest's stdin is not a terminal
    assert prompts._color() is False  # nor is its stderr
    monkeypatch.setattr(prompts, "interactive", lambda: False)
    assert prompts.confirm("Install?") is False
    monkeypatch.setattr(prompts, "interactive", lambda: True)
    monkeypatch.setitem(sys.modules, "rich.prompt", None)  # rich missing: plain input()
    monkeypatch.setattr("builtins.input", lambda: "")
    assert prompts.confirm("Install?") is False  # Enter does not approve a download of several GB
    monkeypatch.setattr("builtins.input", lambda: "y")
    assert prompts.confirm("Install?") is True
    asked = capsys.readouterr()
    assert "Install? [y/N]" in asked.err and not asked.out  # seen even with stdout redirected
    monkeypatch.delitem(sys.modules, "rich.prompt")

    class Confirm:
        @staticmethod
        def ask(message: str, default: bool, console: Any) -> bool:
            assert console.stderr
            return not default

    monkeypatch.setattr("rich.prompt.Confirm", Confirm)
    assert prompts.confirm("Install?") is True

    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(prompts, "_color", lambda: True)
    prompts.echo_error("in colour")
    monkeypatch.setitem(sys.modules, "rich.console", None)
    prompts.echo_error("plain")
    assert "in colour" in capsys.readouterr().err


def test_cli_asks_before_installing_on_a_terminal(
    demo_cli: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[str] = []

    def decline(message: str) -> bool:
        asked.append(message)
        return False

    monkeypatch.setattr(recipe_command, "interactive", lambda: True)
    monkeypatch.setattr(recipe_command, "confirm", decline)
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["demo", "echo", "--message", "hi"])
    assert excinfo.value.code == 4 and "locked packages:" in asked[0]


def test_cli_without_a_recipe_lists_them(demo_cli: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["demo"])
    assert excinfo.value.code == 2 and "Choose a recipe: echo, fail-hard" in capsys.readouterr().err


def test_cli_interrupt_and_debug(demo_cli: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupt(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(api.QuarkCLI, "plan", interrupt)
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["demo", "echo", "--message", "hi", "--no-venv"])
    assert excinfo.value.code == 130

    def explode(*args: object, **kwargs: object) -> None:
        raise RuntimeError("kaboom")

    monkeypatch.setattr(api.QuarkCLI, "plan", explode)
    with pytest.raises(RuntimeError, match="kaboom"):
        cli_main.main(["demo", "echo", "--message", "hi", "--no-venv", "--debug"])

    monkeypatch.setattr(cli_main, "get_cli_parser", interrupt)
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["demo"])
    assert excinfo.value.code == 130
    assert cli_main._selected(["-h"]) == (None, [])


def test_running_without_installing_needs_no_uv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """--no-venv, or a ready venv, must work on a machine without uv."""
    from quark.experimental.cli.core import host
    from quark.experimental.cli.core.installer import UvInstaller

    monkeypatch.setattr(host.shutil, "which", lambda name, path=None: None)
    qcli = api.QuarkCLI(registry=fixture_service(tmp_path).registry, cache_root=tmp_path)
    assert qcli.run(qcli.plan("demo", "echo", environment="current", message="hi")).ok
    installer = UvInstaller(lambda: qcli.probe.uv)
    with pytest.raises(QuarkCLIError, match="'uv' package manager is required"):
        installer.create_venv(tmp_path / "venv", Path(sys.executable))


# --- review fixes: each test fails without its fix ---------------------------------------------


def test_check_validates_values_like_plan(tmp_path: Path) -> None:
    qcli = fixture_service(tmp_path)
    assert qcli.plan("demo", "echo", environment="current", message="hi", shout="false").params.shout is False
    assert qcli.check("demo", "echo", shout="false").ok  # the value plan() would run with
    with pytest.raises(ValidationError, match="--times"):
        qcli.check("demo", "echo", times=0)
    with pytest.raises(ValidationError, match="not permitted"):
        qcli.check("demo", "echo", shoutt=True)


def test_the_planned_command_keeps_the_environment(tmp_path: Path) -> None:
    qcli = fixture_service(tmp_path)
    assert qcli.plan("demo", "echo", environment="current", message="hi").argv[-1] == "--no-venv"
    venv = tmp_path / "venv"
    FakeInstaller().create_venv(venv, Path(sys.executable))
    assert qcli.plan("demo", "echo", environment=venv, message="hi").argv[-2:] == ("--venv", str(venv))
    assert "--venv" not in qcli.plan("demo", "echo", message="hi").argv


def test_a_venv_removed_after_planning_is_not_rebuilt_unasked(tmp_path: Path) -> None:
    installer = FakeInstaller()
    qcli = fixture_service(tmp_path / "cache", installer)
    assert qcli.run(qcli.plan("demo", "echo", message="hi"), yes=True).ok
    plan = qcli.plan("demo", "echo", message="hi")
    assert not plan.environment.needs_confirmation  # ready when planned...
    remove_tree(Path(str(plan.environment.venv_dir)))  # ...removed before the run
    installer.calls.clear()
    with pytest.raises(ConfirmationRequired):
        qcli.run(plan)
    assert installer.calls == []
    asked: list[api.Plan] = []
    assert qcli.run(plan, confirm=lambda p: asked.append(p) is None).ok
    assert len(asked) == 1


def test_api_output_goes_to_the_run_directory(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    """The Python API prints nothing: what the recipe prints, in-process or in its venv, is in output.log."""
    qcli = fixture_service(tmp_path / "cache")
    current = qcli.run(qcli.plan("demo", "echo", environment="current", message="hi"))
    managed = qcli.run(qcli.plan("demo", "echo", message="hi"), yes=True)
    assert capfd.readouterr().out == ""
    for result in (current, managed):
        assert result.ok, result.error
        assert "echo: hi" in (result.run_dir / "output.log").read_text(encoding="utf-8")
    shown = qcli.run(qcli.plan("demo", "echo", environment="current", message="hi"), output="stderr")
    assert "echo: hi" in capfd.readouterr().err and not (shown.run_dir / "output.log").exists()


def test_the_recipe_writes_its_log_in_utf8_whatever_the_locale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With PYTHONUTF8=0 on Windows a child writes files in the code page; output.log is UTF-8."""
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")  # an encoding that cannot write the message
    qcli = fixture_service(tmp_path / "cache")
    result = qcli.run(qcli.plan("demo", "echo", message="Grüße 模型"), yes=True)
    assert result.ok, result.error
    assert "echo: grüße 模型" in (result.run_dir / "output.log").read_text(encoding="utf-8")
    assert RunOutput("stderr").environ() == {}  # a console or pipe keeps the user's settings


def test_cli_json_output_is_the_only_thing_on_stdout(demo_cli: Path, capfd: pytest.CaptureFixture[str]) -> None:
    for where in ("--no-venv", "--yes"):
        cli_main.main(["demo", "echo", "--message", "hi", where, "--format", "json"])
        captured = capfd.readouterr()
        assert json.loads(captured.out)["data"]["status"] == "succeeded"
        assert "echo: hi" in captured.err


@pytest.mark.parametrize("fmt", [["--format", "json"], ["--format=json"]])
def test_cli_flag_errors_are_json_when_asked(
    demo_cli: Path, capsys: pytest.CaptureFixture[str], fmt: list[str]
) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["demo", "echo", "--message", "hi", "--mode", "shouty", *fmt])
    assert excinfo.value.code == 2
    error = json.loads(capsys.readouterr().out)
    assert error["kind"] == "error" and error["error"]["type"] == "ValidationError"


def test_quiet_does_not_approve_installing(demo_cli: Path) -> None:
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["demo", "echo", "--message", "hi", "--quiet"])
    assert excinfo.value.code == 2  # not a flag: only -y/--yes approves


def test_a_failed_child_still_leaves_its_result(tmp_path: Path) -> None:
    qcli = fixture_service(tmp_path)
    result = qcli.run(qcli.plan("demo", "fail-hard"), yes=True)
    recorded = json.loads((result.run_dir / "result.json").read_text(encoding="utf-8"))
    assert recorded["exit_code"] == 5 and "code 9" in recorded["error"]["message"]


def test_a_recipe_outside_quark_runs_in_its_venv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The venv gets the recipe's own package explicitly, never the host's PYTHONPATH."""
    venv = tmp_path / "venv"
    FakeInstaller().create_venv(venv, Path(sys.executable))  # before the package is importable here
    package = tmp_path / "pkgroot" / "ext_recipes" / "ext" / "hello"
    package.mkdir(parents=True)
    for d in (package.parents[1], package.parent, package):
        (d / "__init__.py").write_text("", encoding="utf-8")
    (package / "recipe.py").write_text(
        "from quark.experimental.cli.core.params import Params\n"
        "from quark.experimental.cli.core.recipe import Recipe, RecipeResult\n"
        "from quark.experimental.cli.core.support_matrix import SupportMatrix\n"
        "recipe = Recipe(name='hello', summary='', params=Params, support=SupportMatrix([{}]),\n"
        "                run=lambda params, ctx: RecipeResult(metrics={'ok': 1}))\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path / "pkgroot"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "elsewhere"))
    loaded = RecipeRegistry([PackageSource("ext_recipes")]).load("ext", "hello")
    assert loaded.import_root == tmp_path / "pkgroot"
    result = SubprocessRunner(venv_python(venv)).run(loaded, Params(), tmp_path / "run")
    assert result.ok and result.metrics == {"ok": 1}, result.error


def test_recipe_errors_with_any_details_are_recorded(tmp_path: Path) -> None:
    def failing(params: Params, ctx: RunContext) -> None:
        raise QuarkCLIError("bad checkpoint", path=tmp_path / "ckpt")

    recipe = Recipe(name="bad", summary="", params=Params, support=SupportMatrix([{}]), run=failing)
    result = InProcessRunner().run(LoadedRecipe("s", recipe, "m", tmp_path), Params(), tmp_path / "run")
    assert result.error is not None and result.error["raised"] == "QuarkCLIError" and result.exit_code == 5
    recorded = json.loads((tmp_path / "run" / "result.json").read_text(encoding="utf-8"))
    assert recorded["error"]["path"] == str(tmp_path / "ckpt")


def test_quark_requires_pydantic_2_everywhere() -> None:
    """Legacy commands go through the recipe dispatch, which uses pydantic 2."""
    import tomllib

    with open(REPO_ROOT / "pyproject.toml", "rb") as f:
        dynamic = tomllib.load(f)["tool"]["setuptools"]["dynamic"]
    assert dynamic["dependencies"]["file"] == ["requirements.txt"]
    requirements = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").split()
    assert "pydantic>=2" in requirements and "pydantic" not in requirements


# --- design review (Siyi): fail before building anything, and keep the flat form findable ------


def test_a_recipes_own_checks_run_at_plan_time(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from test_for_cli.framework.fixture_recipes.demo.echo import recipe as echo

    def only_hi(params: Any) -> None:
        if params.message != "hi":
            raise UnsupportedError("only 'hi' is supported")

    monkeypatch.setattr(echo, "recipe", dataclasses.replace(echo.recipe, validate=only_hi))
    qcli = fixture_service(tmp_path)
    assert qcli.plan("demo", "echo", message="hi").params.message == "hi"
    with pytest.raises(UnsupportedError, match="only 'hi'"):
        qcli.plan("demo", "echo", message="bye")
    assert not (tmp_path / "venvs").exists()


@pytest.mark.parametrize(
    "quark,refused",
    [
        (("amd-quark==0.13",), False),
        (("amd-quark==0.14.dev3",), True),
        (("amd-quark==0.13+rocm7.2",), True),
        (("amd-quark-nightly==0.14.0",), True),
        (("amd-quark==not-a-version",), False),
    ],
)
def test_quark_that_pypi_cannot_have_is_refused_before_installing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quark: tuple[str, ...], refused: bool
) -> None:
    for name in ("UV_INDEX", "UV_DEFAULT_INDEX", "UV_INDEX_URL", "UV_EXTRA_INDEX_URL"):
        monkeypatch.delenv(name, raising=False)
    qcli = fixture_service(tmp_path)
    qcli.probe.__dict__["quark_install_spec"] = quark
    assert qcli.plan("demo", "echo", environment="current", message="hi")  # nothing to install
    if not refused:
        assert qcli.plan("demo", "echo", message="hi")
        return
    with pytest.raises(EnvironmentBuildError, match="--no-venv"):
        qcli.plan("demo", "echo", message="hi")
    monkeypatch.setenv("UV_INDEX", "https://example.invalid/simple")
    assert qcli.plan("demo", "echo", message="hi")


def test_subcommand_help_lists_the_recipes_only(demo_cli: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        cli_main.main(["demo", "-h"])
    help_text = capsys.readouterr().out
    assert "echo" in help_text and "fail-hard" in help_text
    assert "--old_flag" not in help_text and "--legacy" not in help_text and "deprecated" not in help_text


# --- second review: approval, interruption, output routing, import roots, reserved names ---------


def test_a_venv_built_by_another_run_since_planning_needs_no_approval(tmp_path: Path) -> None:
    qcli = fixture_service(tmp_path / "cache")
    stale = qcli.plan("demo", "echo", message="hi")
    assert stale.environment.needs_confirmation
    assert qcli.run(qcli.plan("demo", "echo", message="hi"), yes=True).ok  # another run builds it
    assert qcli.run(stale).ok  # reuses it, nothing to approve


def test_ctrl_c_in_the_host_still_records_an_interrupted_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted(*args: Any, **kwargs: Any) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "run", interrupted)
    loaded = RecipeRegistry([PackageSource(FIXTURE_PACKAGE)]).load("demo", "echo")
    result = SubprocessRunner(Path(sys.executable)).run(loaded, loaded.recipe.params(message="hi"), tmp_path / "run")
    assert result.status == "interrupted" and result.exit_code == 130
    recorded = json.loads((tmp_path / "run" / "result.json").read_text(encoding="utf-8"))
    assert recorded["status"] == "interrupted" and "was interrupted" in recorded["error"]["message"]


def _noisy(params: Params, ctx: RunContext) -> None:
    import logging

    os.write(1, b"native stdout\n")
    os.write(2, b"native stderr\n")
    subprocess.run([sys.executable, "-c", "print('child stdout')"], check=True)
    handler = logging.StreamHandler()  # bound to sys.stderr during the run, as Quark's ScreenLogger is
    logging.getLogger("qcli-test-noisy").addHandler(handler)
    print("python stdout")


def test_in_process_output_is_routed_at_the_descriptor_level(tmp_path: Path, capfd: pytest.CaptureFixture[str]) -> None:
    import logging

    recipe = Recipe(name="noisy", summary="", params=Params, support=SupportMatrix([{}]), run=_noisy)
    loaded = LoadedRecipe("s", recipe, "m", tmp_path)
    with RunOutput("log", tmp_path / "output.log") as out:
        assert InProcessRunner(out).run(loaded, Params(), tmp_path / "run").ok
    logged = (tmp_path / "output.log").read_text(encoding="utf-8")
    for line in ("native stdout", "native stderr", "child stdout", "python stdout"):
        assert line in logged
    assert capfd.readouterr().out == ""
    logging.getLogger("qcli-test-noisy").warning("after the run")  # the log file is closed: no error
    assert "after the run" in capfd.readouterr().err

    assert InProcessRunner(RunOutput("stderr")).run(loaded, Params(), tmp_path / "run2").ok
    captured = capfd.readouterr()
    assert captured.out == "" and "native stdout" in captured.err and "child stdout" in captured.err
    logging.getLogger("qcli-test-noisy").handlers.clear()


def test_a_recipe_imported_from_site_packages_cannot_run_in_a_venv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "site-packages" / "ext_recipes2" / "ext" / "hello"
    package.mkdir(parents=True)
    (tmp_path / "site-packages" / "torch-9.dist-info").mkdir()
    for name in ("pyproject.toml", "uv.lock"):
        shutil.copy(DEMO_PROJECT / name, package.parent / name)
    (package / "recipe.py").write_text(
        "from quark.experimental.cli.core.params import Params\n"
        "from quark.experimental.cli.core.recipe import Recipe, RecipeResult\n"
        "from quark.experimental.cli.core.support_matrix import SupportMatrix\n"
        "recipe = Recipe(name='hello', summary='', params=Params, support=SupportMatrix([{}]),\n"
        "                run=lambda params, ctx: RecipeResult(metrics={'ok': 1}))\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path / "site-packages"))
    qcli = fixture_service(tmp_path / "cache")
    qcli.registry = RecipeRegistry([PackageSource("ext_recipes2")])
    with pytest.raises(QuarkCLIError, match="would shadow the venv's locked ones"):
        qcli.plan("ext", "hello")
    assert qcli.run(qcli.plan("ext", "hello", environment="current")).ok  # in this interpreter it is fine


def test_every_framework_flag_is_a_reserved_field() -> None:
    from quark.experimental.cli.core import recipe

    parser = argparse.ArgumentParser()
    recipe_command._add_framework_flags(parser)
    flags = {o[2:].replace("-", "_") for a in parser._actions for o in a.option_strings if o.startswith("--")}
    assert flags <= recipe._RESERVED_FIELDS
    format_field = type("P", (Params,), {"__annotations__": {"format": str}, "format": ""})
    with pytest.raises(ValueError, match="field 'format' is reserved"):
        Recipe(name="r", summary="", params=format_field, support=SupportMatrix([{}]), run=lambda p, c: None)


def test_check_skips_defaults_that_need_the_other_fields(tmp_path: Path) -> None:
    from pydantic import Field

    class Derived(Params):
        model_dir: str = "m"
        output_dir: str = Field(default_factory=lambda data: data["model_dir"] + "-out")

    recipe = Recipe(name="derived", summary="", params=Derived, support=SupportMatrix([{}]), run=lambda p, c: None)

    class OneRecipe:
        def subcommands(self) -> list[str]:
            return ["s"]

        def names(self, subcommand: str) -> list[str]:
            return ["derived"]

        def load(self, subcommand: str, name: str) -> LoadedRecipe:
            return LoadedRecipe("s", recipe, "m", tmp_path)

    qcli = fixture_service(tmp_path / "cache")
    qcli.registry = RecipeRegistry([OneRecipe()])
    assert qcli.check("s", "derived", model_dir="x").ok
