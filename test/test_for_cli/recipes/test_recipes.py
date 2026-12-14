#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Every recipe Quark ships, tested the same way with its family's fakes (``recipe_kit.py``).

L2: every allowlist row runs in this interpreter and records its progress, artifacts and result.
L3: a combination outside the allowlist is refused by ``check()`` and ``plan()``.
Each recipe plans its managed venv without building it, describes itself, and its examples parse
and plan. A recipe added to a family that has fakes is covered without writing a test.
"""

from __future__ import annotations

import itertools
import json
import shlex
from pathlib import Path
from typing import Any

import pytest
from recipe_kit import FAMILIES, model_type_of

from quark.experimental.cli import api
from quark.experimental.cli import main as cli_main
from quark.experimental.cli.core.errors import UnsupportedError
from quark.experimental.cli.core.host import HostProbe
from quark.experimental.cli.core.registry import PackageSource, RecipeRegistry

REGISTRY = RecipeRegistry([PackageSource()])
RECIPES = [(sub, name) for sub in REGISTRY.subcommands() for name in REGISTRY.recipes(sub)]
ROWS = [(sub, name, row) for sub, name in RECIPES for row in REGISTRY.load(sub, name).recipe.support.rows]


def _id(value: Any) -> str:
    return "/".join(value) if isinstance(value, tuple) else ",".join(f"{v}" for v in value.values())


@pytest.fixture
def service(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> api.QuarkCLI:
    """The API and the CLI as a ROCm-less CPU host on a Quark release, with a cache under ``tmp_path``."""
    monkeypatch.setenv("QUARK_CLI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("QUARK_CLI_ACCELERATOR", "cpu")
    monkeypatch.setattr(HostProbe, "quark_install_spec", ("amd-quark==0.14",))
    qcli = api.QuarkCLI(registry=REGISTRY, cache_root=tmp_path / "cache")
    monkeypatch.setattr(api, "_default", qcli)
    return qcli


def _fake(sub: str, name: str, monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    return FAMILIES[sub].install(monkeypatch, model_type_of(REGISTRY.load(sub, name)))


def test_every_family_has_fakes() -> None:
    missing = sorted(set(REGISTRY.subcommands()) - set(FAMILIES))
    assert not missing, f"add the fakes of {missing} to test/test_for_cli/recipes/recipe_kit.py"


@pytest.mark.parametrize("sub,name,row", ROWS, ids=[f"{s}/{n}/{_id(r)}" for s, n, r in ROWS])
def test_every_supported_row_runs(
    sub: str, name: str, row: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: api.QuarkCLI
) -> None:
    _fake(sub, name, monkeypatch)
    result = service.run(service.plan(sub, name, environment="current", **FAMILIES[sub].request(tmp_path), **row))
    assert result.ok, result.error
    assert set(FAMILIES[sub].artifacts) <= set(result.artifacts)
    recorded = json.loads((result.run_dir / "result.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (result.run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert recorded["status"] == "succeeded" and any(e["kind"] == "progress" for e in events)


def _unsupported(sub: str, name: str) -> dict[str, Any] | None:
    """A combination of allowed values that is not in the allowlist: one column of a row changed."""
    recipe = REGISTRY.load(sub, name).recipe
    properties = recipe.params.model_json_schema()["properties"]

    def choices(field: str) -> list[Any]:
        schema = properties[field]
        options = schema.get("anyOf", [schema])
        return [v for option in options for v in option.get("enum", [None] if option.get("type") == "null" else [])]

    rows = recipe.support.rows
    for row, column in itertools.product(rows, recipe.support.keys):
        for value in choices(column):
            candidate = {**row, column: value}
            if candidate not in rows:
                return candidate
    return None


@pytest.mark.parametrize("sub,name", RECIPES, ids=[_id(r) for r in RECIPES])
def test_a_combination_outside_the_allowlist_is_refused(
    sub: str, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: api.QuarkCLI
) -> None:
    combination = _unsupported(sub, name)
    if combination is None:
        pytest.skip("every combination of the allowed values is supported")
    _fake(sub, name, monkeypatch)
    checked = service.check(sub, name, **combination)
    assert not checked.ok and checked.near_matches
    with pytest.raises(UnsupportedError) as excinfo:
        service.plan(sub, name, environment="current", **FAMILIES[sub].request(tmp_path), **combination)
    assert excinfo.value.exit_code == 3


@pytest.mark.parametrize("sub,name", RECIPES, ids=[_id(r) for r in RECIPES])
def test_the_managed_venv_is_planned_never_built(
    sub: str, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, service: api.QuarkCLI
) -> None:
    _fake(sub, name, monkeypatch)
    row = REGISTRY.load(sub, name).recipe.support.rows[0]
    plan = service.plan(sub, name, **FAMILIES[sub].request(tmp_path), **row)
    environment = plan.environment
    assert environment.kind == "managed" and environment.needs_confirmation and environment.extras[0] == "cpu"
    assert environment.project is not None and (environment.project / "uv.lock").is_file()
    assert plan.argv[:3] == ("quark-cli", sub, name)
    assert not (tmp_path / "cache" / "venvs").exists()


@pytest.mark.parametrize("sub,name", RECIPES, ids=[_id(r) for r in RECIPES])
def test_a_recipe_describes_itself(sub: str, name: str, service: api.QuarkCLI) -> None:
    described = service.describe(sub, name)
    recipe = REGISTRY.load(sub, name).recipe
    assert described["summary"] and described["support_matrix"] == recipe.support.rows
    assert described["validated_on"], "name the models the allowlist was validated on (validated_on)"
    assert described["examples"], "give at least one example command (examples)"


@pytest.mark.parametrize("sub,name", RECIPES, ids=[_id(r) for r in RECIPES])
def test_the_examples_parse_and_plan(
    sub: str,
    name: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    service: api.QuarkCLI,
) -> None:
    """What the help and the docs show must run: every example, as a dry run."""
    _fake(sub, name, monkeypatch)
    monkeypatch.chdir(tmp_path)  # examples name relative output directories
    for example in REGISTRY.load(sub, name).recipe.examples:
        words = shlex.split(example)
        assert words[:3] == ["quark-cli", sub, name], example
        cli_main.main([*words[1:], "--dry-run", "--format", "json"])
        answer = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert answer["kind"] == "plan", (example, answer)
