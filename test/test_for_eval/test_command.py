# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``Command`` is the one place that says how a user types quark-eval's commands: every message that tells them to
run one takes it from there, so a host that mounts quark-eval under its own command sets it once."""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from quark_eval import ConfigError, EvalRequest
from quark_eval.backends import evalscope
from quark_eval.cli import ExitCode, cli
from quark_eval.command import Command
from quark_eval.config import SubprocessRuntimeSpec

HOST = "quark-cli eval"
# A child process does not get the import aliasing of the test run (tests/mounted_package.py), so it names the
# package the run is configured for: the one the host mounts, or quark_eval.
_PACKAGE = os.environ.get("QUARK_EVAL_TEST_PACKAGE", "quark_eval")
SRC = Path(__file__).parent.parent / "src" / "quark_eval"


@pytest.fixture
def host(monkeypatch):
    """quark-eval mounted under a command of the host's own."""
    monkeypatch.setattr(Command, "name", HOST)


@pytest.fixture
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)


def _invoke(*args):
    return CliRunner().invoke(cli, [str(a) for a in args])


def test_standalone_the_command_is_quark_eval():
    assert Command.name == "quark-eval"
    assert Command.of("envs clean") == "quark-eval envs clean"


def test_the_default_name_follows_the_package():
    """Standalone it is ``quark-eval``; mounted as quark.experimental.eval it is ``quark-cli eval``, so the Python API
    says it right too (the suite itself pins the standalone wording: tests/conftest.py)."""
    done = subprocess.run(
        [sys.executable, "-c", f"from {_PACKAGE}.command import Command; print(Command.name)"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == ("quark-cli eval" if _PACKAGE == "quark.experimental.eval" else "quark-eval")


def test_only_a_host_that_ships_it_as_experimental_warns_when_it_is_imported():
    """Quark ships it as an experimental feature (quark.experimental.eval); the standalone package is not one."""
    code = (
        "import json, warnings\n"
        "with warnings.catch_warnings(record=True) as caught:\n"
        "    warnings.simplefilter('always')\n"
        f"    import {_PACKAGE}\n"
        "print(json.dumps([type(w.message).__name__ for w in caught]))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0, done.stderr
    experimental = _PACKAGE == "quark.experimental.eval"
    assert json.loads(done.stdout) == (["ExperimentalWarning"] if experimental else [])
    assert Command.experimental is experimental


def test_the_host_sets_the_name_once(host):
    assert Command.of("run --config c.yaml") == f"{HOST} run --config c.yaml"


def test_the_stderr_lines_carry_the_hosts_name(host, tmp_path, _cache):
    result = _invoke("echo", "run", "--runtime", "subprocess", "--tasks", "a", "-o", tmp_path / "o", "--dry-run")
    assert result.exit_code == 0, result.output
    lines = [line for line in result.output.splitlines() if line.startswith(("quark-", "quark "))]
    assert lines and all(line.startswith(f"{HOST}: ") for line in lines), result.output


def test_the_tasks_usage_error_names_the_hosts_command(host, tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text(
        yaml.safe_dump({"workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}]}),
        encoding="utf-8",
    )
    result = _invoke("run", "-C", config, "--tasks", "b", "--dry-run")
    assert result.exit_code == ExitCode.USAGE
    assert f"--tasks applies to '{HOST} <backend> run'" in result.output


def test_the_exit_code_table_names_the_hosts_command(host):
    assert ExitCode.ERROR.meaning.startswith(f"{HOST} refused the request")


def test_a_workload_with_no_tasks_says_which_command_sets_them(host, tmp_path, _cache):
    result = _invoke("echo", "run", "--runtime", "subprocess", "-o", tmp_path / "o", "--dry-run")
    assert f"(--tasks on '{HOST} echo run')" in result.output


def test_a_replaced_backend_names_the_hosts_command(host, tmp_path, _cache):
    result = _invoke(
        "echo",
        "run",
        "--runtime",
        "subprocess",
        "--tasks",
        "a",
        "-O",
        "workloads.0.backend=lm-eval",
        "-o",
        tmp_path / "o",
        "--dry-run",
    )
    assert f"replaces '{HOST} echo run': both set workloads[0].backend" in result.output


def test_the_one_backend_form_conflict_names_the_hosts_commands(host, tmp_path):
    config = tmp_path / "c.yaml"
    config.write_text(
        yaml.safe_dump({"workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]}]}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError) as caught:
        EvalRequest.for_backend("echo", ["a"], config=config, runtime=SubprocessRuntimeSpec())
    assert f"('{HOST} echo run', EvalRequest.for_backend)" in str(caught.value)
    assert f"('{HOST} run --config', EvalRequest.load)" in str(caught.value)


def test_the_snapshot_header_says_how_to_re_run_it(host, tmp_path):
    snapshot = EvalRequest.for_backend(
        "echo", ["a"], output_dir=tmp_path / "o", runtime=SubprocessRuntimeSpec()
    ).snapshot()
    assert f"# {HOST} run --config {EvalRequest.SNAPSHOT}" in snapshot


def test_a_backends_own_warning_carries_the_hosts_name(host, capsys):
    evalscope._warn("careful")
    assert capsys.readouterr().err == f"{HOST}: warning: careful\n"


# The help is made when it is shown, so a host may set the name after cli is imported (here it does, to prove it).
_HELP = f"""
import sys
from {_PACKAGE}.cli import cli
from {_PACKAGE}.command import Command
Command.name = "quark-cli eval"
cli.main(args=sys.argv[1:], prog_name="quark-cli eval")
"""

_HELP_CASES = [
    (["--help"], ["quark-cli eval — a backend-neutral evaluation broker.", "quark-cli eval refused the request"]),
    (["ls", "--help"], ["`quark-cli eval <backend> info` tells more."]),
    (["run", "--help"], ["quark-cli eval refused the request"]),
    (["envs", "--help"], []),
    (["echo", "run", "--help"], ["quark-cli eval refused the request"]),
    (["echo", "info", "--help"], []),
]


@pytest.mark.parametrize(("args", "expected"), _HELP_CASES)
def test_the_help_names_the_hosts_command_even_when_it_is_set_after_cli_is_imported(args, expected):
    # The help holds an em dash. On Windows with the ANSI code page (CI runs PYTHONUTF8=0, as a user would) the
    # child prints it in that code page; this test is about the command's name, so the child writes UTF-8.
    done = subprocess.run(
        [sys.executable, "-c", _HELP, *args],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    text = " ".join(done.stdout.split())
    assert done.returncode == 0, done.stderr
    for line in expected:
        assert line in text, done.stdout
    assert "quark-eval " not in text.replace("quark-cli eval", ""), done.stdout


@pytest.mark.parametrize(("args", "expected"), _HELP_CASES)
def test_the_help_reads_the_name_when_it_is_shown(host, args, expected):
    result = _invoke(*args)
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    for line in expected:
        assert line in text, result.output
    assert "quark-eval " not in text.replace(HOST, ""), result.output


# A command string written out in the source says it for one host only: a verb a message can tell the user to
# type, or the `quark-eval: ` prefix of a stderr line. Prose that merely names the product ("quark-eval builds the
# venv", "is set by quark-eval: results go ...") is not one.
_HARD_CODED = re.compile(
    r"quark-eval (run|ls|envs|info|clean|build)\b|quark-eval [<{]|quark-eval [\w.-]+ (run|info)\b|^quark-eval: "
)


def _is_click_command(node: ast.AST) -> bool:
    """A function click turns into a command, whose docstring it shows as the command's help."""
    return isinstance(node, ast.FunctionDef) and any(
        isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr in ("command", "group")
        for d in node.decorator_list
    )


def _strings_users_can_see(path: Path) -> list[tuple[int, str]]:
    """Every string of ``path`` a user can read except docstrings that only a developer reads: those of a click
    command are help text, so they count."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        and not _is_click_command(node)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings
    ]


def test_no_message_writes_a_command_out_instead_of_asking_command():
    found = {
        f"{path.relative_to(SRC)}:{line}": text
        for path in sorted(SRC.rglob("*.py"))
        if path.name != "command.py"
        for line, text in _strings_users_can_see(path)
        if _HARD_CODED.search(text)
    }
    assert not found, f"use Command.of(...) / Command.name, so a host that mounts quark-eval can rename it: {found}"


def test_no_click_decorator_is_given_a_function_as_help():
    """click 8.0 (the floor pyproject.toml allows) cleans a ``help=`` up as text in the decorator, so a function there
    fails at import; the help functions are set on the made command instead (CI runs only the newest click)."""
    tree = ast.parse(Path(sys.modules[cli.__module__].__file__ or "").read_text(encoding="utf-8"))
    given = [
        node.lineno
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "help" and isinstance(keyword.value, ast.Lambda)
    ]
    assert not given, f"cli.py passes a function as help= at lines {given}"
