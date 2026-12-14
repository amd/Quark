# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The CLI and the Python API do the same things.

``PARITY`` maps every command and option of the click tree to its API equivalent; a test
fails when the CLI gains one without an entry (the design's §3 table). The other tests run a
command and its API counterpart and compare what they produce: the same effective config and
result file, the same dry-run text, the same JSON and listings, the same errors.
"""

from __future__ import annotations

import json

import click
import pytest
import yaml
from click.testing import CliRunner

from quark_eval import (
    ApiEngine,
    EvalRequest,
    Evaluator,
    OutputDirInUseWarning,
    QuarkEvalError,
    QuarkResult,
    ServiceConfig,
    envs,
)
from quark_eval.cli import cli

PARITY = {
    ("run", "config"): "EvalRequest.load(config)",
    ("run", "tasks"): "none: a usage error without a backend; set a config's tasks with overrides",
    ("run", "model_url"): "overrides={'services.main.engine.url': ...} (with engine.type api)",
    ("run", "model_id"): "overrides={'services.main.engine.id': ...}",
    ("run", "model_source"): "overrides={'services.main.engine.source': ...}",
    ("run", "output_dir"): "overrides={'output_dir': ...}",
    ("run", "ext"): "overrides={'ext': ...}",
    ("run", "dry_run"): "Evaluator.plan(request)",
    ("run", "backend_plugin"): "Evaluator(plugins=[...])",
    ("run", "override"): "EvalRequest.load(config, overrides={path: value})",
    ("<backend> run", "config"): "EvalRequest.for_backend(backend, config=...)",
    ("<backend> run", "tasks"): "EvalRequest.for_backend(backend, tasks)",
    ("<backend> run", "model_url"): "for_backend(service=ServiceConfig(engine=ApiEngine(url=...)))",
    ("<backend> run", "model_id"): "ApiEngine(id=...)",
    ("<backend> run", "model_source"): "ApiEngine(source=...)",
    ("<backend> run", "output_dir"): "for_backend(output_dir=...)",
    ("<backend> run", "ext"): "for_backend(ext=...)",
    ("<backend> run", "dry_run"): "Evaluator.plan(request)",
    ("<backend> run", "backend_plugin"): "Evaluator(plugins=[...])",
    ("<backend> run", "override"): "for_backend(overrides={path: value})",
    ("<backend> info", None): "Evaluator.backend(name), str()",
    ("<backend> info", "as_json"): "Evaluator.backend(name).to_dict()",
    ("<backend> info", "backend_plugin"): "Evaluator(plugins=[...])",
    ("ls", None): "Evaluator.backends()",
    ("envs list", None): "Evaluator.environments()",
    ("envs clean", "backends"): "Evaluator.clean_environments(names)",
    ("envs clean", "remove_all"): "Evaluator.clean_environments(everything=True)",
    ("envs clean", "force"): "none: the API never asks",
    ("envs build", "backends"): "Evaluator.prepare(names)",
}


def _tree() -> set[tuple[str, str | None]]:
    """Every (command, option) of the CLI, ``<backend>`` standing for any backend name."""
    found: set[tuple[str, str | None]] = set()

    def walk(cmd: click.Command, path: str) -> None:
        if isinstance(cmd, click.Group):
            for name, sub in cmd.commands.items():
                walk(sub, f"{path} {name}".strip())
            return
        found.add((path, None))
        found.update((path, p.name) for p in cmd.params if p.name != "help")

    walk(cli, "")
    walk(cli.get_command(click.Context(cli), "echo"), "<backend>")
    return found


def test_every_command_and_option_has_an_api_equivalent():
    tree = _tree()
    commands = {path for path, _ in tree}
    options = {key for key in tree if key[1] is not None}
    assert commands - {path for path, _ in PARITY} == set(), "add the API equivalent of each new command to PARITY"
    assert options - set(PARITY) == set(), "add the API equivalent of each new option to PARITY"
    assert set(PARITY) - tree == set(), "PARITY names a command or option the CLI lacks"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)


def _config(tmp_path):
    path = tmp_path / "exp.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "services": {"main": {"engine": {"type": "api", "url": "http://h/v1", "id": "M"}}},
                "output_dir": str(tmp_path / "out"),
                "workloads": [
                    {"id": "first", "backend": "echo", "tasks": ["a"]},
                    {"backend": "echo", "tasks": ["b"]},
                ],
            }
        )
    )
    return path


def _invoke(*args):
    result = CliRunner().invoke(cli, [str(a) for a in args])
    return result


def _files(out):
    snapshot = yaml.safe_load((out / EvalRequest.SNAPSHOT).read_text())
    for change in snapshot.get("_provenance", []):
        change["source"] = "?"  # who made the change is the one thing that differs
    return snapshot, (out / QuarkResult.FILE).read_text()


def test_run_with_overrides_writes_the_same_files(tmp_path, cache):
    config = _config(tmp_path)
    out = tmp_path / "o"
    cli_run = _invoke("run", "-C", config, "-O", "workloads[id=first].tasks=[x, y]", "-O", f"output_dir={out}")
    assert cli_run.exit_code == 0, cli_run.output
    by_cli = _files(out)
    overrides = {"workloads[id=first].tasks": ["x", "y"], "output_dir": str(out)}
    with pytest.warns(OutputDirInUseWarning):  # the CLI run's files
        Evaluator().run(EvalRequest.load(config, overrides=overrides))
    assert _files(out) == by_cli


def test_the_one_backend_form_writes_the_same_files(tmp_path, cache):
    out = tmp_path / "o"
    args = ("echo", "run", "--tasks", "a,b", "--model-url", "http://h/v1", "--model-id", "M", "-o", out)
    assert _invoke(*args).exit_code == 0
    by_cli = _files(out)
    service = ServiceConfig(engine=ApiEngine(url="http://h/v1", id="M"))
    with pytest.warns(OutputDirInUseWarning):  # the CLI run's files
        Evaluator().run(EvalRequest.for_backend("echo", ["a", "b"], service=service, output_dir=out))
    assert _files(out) == by_cli


def test_the_dry_run_prints_the_plan(tmp_path, cache):
    config = _config(tmp_path)
    result = CliRunner().invoke(cli, ["run", "-C", str(config), "--dry-run"])
    plan = Evaluator().plan(EvalRequest.load(config))
    assert plan.commands() in result.output
    assert f"quark-eval: {plan.overview()}" in result.output
    assert not (tmp_path / "out").exists()


def test_info_ls_and_envs_show_what_the_api_returns(tmp_path, cache):
    ev = Evaluator()
    assert json.loads(_invoke("bfcl", "info", "--json").output) == ev.backend("bfcl").to_dict()
    assert _invoke("bfcl", "info").output == str(ev.backend("bfcl")) + "\n"
    assert [line.split()[0] for line in _invoke("ls").output.splitlines()] == [d.name for d in ev.backends()]
    assert _invoke("envs", "build", "echo").exit_code == 0
    [venv] = ev.environments()
    assert str(venv.path) in _invoke("envs", "list").output
    assert _invoke("envs", "clean", "echo", "--all", "--force").exit_code == 0
    assert ev.environments() == []


@pytest.mark.parametrize(
    ("args", "api"),
    [
        (["nope", "info"], lambda tmp: Evaluator().backend("nope")),
        (
            ["run", "--backend-plugin", "no_such_module:X", "--dry-run"],
            lambda tmp: Evaluator(plugins=["no_such_module:X"]),
        ),
        (
            ["run", "-C", "{config}", "--dry-run", "-O", "services.main.engin.url=x"],
            lambda tmp: EvalRequest.load(tmp / "exp.yaml", overrides={"services.main.engin.url": "x"}),
        ),
        (
            ["echo", "run", "-C", "{config}", "--tasks", "a", "--dry-run"],
            lambda tmp: EvalRequest.for_backend("echo", ["a"], config=tmp / "exp.yaml"),
        ),
    ],
    ids=["unknown backend", "broken plugin", "bad config", "sugar over workloads"],
)
def test_errors_are_the_same_error(tmp_path, args, api):
    config = _config(tmp_path)
    result = _invoke(*(a.format(config=config) for a in args))
    with pytest.raises(QuarkEvalError) as caught:
        api(tmp_path)
    assert result.exit_code == 1
    assert result.output == f"Error: {caught.value}\n"
