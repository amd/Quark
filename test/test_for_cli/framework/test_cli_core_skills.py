#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""A skill adds a quark-cli command (QUARK-681 Pattern B): ``SkillSource`` and ``quark-cli skill``.

The commands come from ``fixture_skills``: ``demo-skill/cli/greet/recipe.py``, listed as
``demo-skill-greet``, calls the skill's own ``scripts/greet.py``. uv and GPU probing are faked; the managed venv is a real venv.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
from cli_core_fakes import FIXTURE_SKILLS, REPO_ROOT, FakeInstaller, fixture_service

import quark
from quark.experimental.cli import api
from quark.experimental.cli import main as cli_main
from quark.experimental.cli.core import child
from quark.experimental.cli.core.errors import QuarkCLIError
from quark.experimental.cli.core.registry import (
    SKILL_PACKAGE_PREFIX,
    RecipeRegistry,
    SkillSource,
    bundled_skills_roots,
    mount_package,
    skill_package,
)

SKILL = FIXTURE_SKILLS / "demo-skill"
COMMAND = "demo-skill-greet"


def skills(*roots: Path) -> RecipeRegistry:
    return RecipeRegistry([SkillSource(list(roots))])


def copy_skill(root: Path, name: str = "demo-skill") -> Path:
    shutil.copytree(SKILL, root / name, ignore=shutil.ignore_patterns("__pycache__"))
    return root / name


def test_only_skills_with_a_command_are_listed(tmp_path: Path) -> None:
    copy_skill(tmp_path)
    (tmp_path / "plain-skill").mkdir()
    (tmp_path / "plain-skill" / "SKILL.md").write_text("---\nname: plain-skill\n---\n", encoding="utf-8")
    shutil.copytree(SKILL / "cli", tmp_path / "not-a-skill" / "cli")  # a cli/ without SKILL.md
    shutil.copytree(SKILL, tmp_path / "bad.name")  # no package can be named after it
    shutil.copytree(SKILL, tmp_path / "3d-skill")  # quark_skill_3d_skill can
    registry = skills(tmp_path, tmp_path / "missing")
    assert registry.subcommands() == ["skill"] and registry.recipes("skill") == ["3d-skill-greet", COMMAND]
    with pytest.raises(
        QuarkCLIError, match="declares name 'demo-skill-greet', but where it lives names it '3d-skill-greet'"
    ):
        registry.load("skill", "3d-skill-greet")  # listed, so its error is reported instead of hidden
    assert registry.recipes("torch-llm-ptq") == [] and skills(tmp_path / "missing").subcommands() == []
    assert SkillSource([tmp_path]).load("torch-llm-ptq", COMMAND) is None


def test_a_skill_ships_one_command_per_folder_of_cli(tmp_path: Path) -> None:
    """Each folder of ``cli/`` with a ``recipe.py`` is a command named ``<skill>-<folder>``; they share
    the environment in ``cli/`` unless a command has its own."""
    skill = copy_skill(tmp_path)
    shutil.copytree(skill / "cli" / "greet", skill / "cli" / "wave", ignore=shutil.ignore_patterns("__pycache__"))
    recipe = skill / "cli" / "wave" / "recipe.py"
    recipe.write_text(recipe.read_text(encoding="utf-8").replace(COMMAND, "demo-skill-wave"), encoding="utf-8")
    shutil.copytree(skill / "cli" / "greet", skill / "cli" / "say_hello", ignore=shutil.ignore_patterns("__pycache__"))
    recipe = skill / "cli" / "say_hello" / "recipe.py"
    recipe.write_text(recipe.read_text(encoding="utf-8").replace(COMMAND, "demo-skill-say-hello"), encoding="utf-8")
    (skill / "cli" / "notes").mkdir()  # no recipe.py: not a command
    for folder in ("bad.name", "say-hi"):  # no module can be named after them
        (skill / "cli" / folder).mkdir()
        (skill / "cli" / folder / "recipe.py").write_text("", encoding="utf-8")
    registry = skills(tmp_path)
    assert registry.recipes("skill") == [COMMAND, "demo-skill-say-hello", "demo-skill-wave"]
    wave = registry.load("skill", "demo-skill-wave")
    assert wave.module_name == skill_package(skill) + ".cli.wave.recipe" and wave.project == skill / "cli"
    # A folder's underscores are dashes in the command's name, as for recipes.
    assert registry.load("skill", "demo-skill-say-hello").module_name == skill_package(skill) + ".cli.say_hello.recipe"


def test_a_skills_command_is_its_own_package(tmp_path: Path) -> None:
    loaded = skills(FIXTURE_SKILLS).load("skill", COMMAND)
    package = skill_package(SKILL)
    assert package.startswith(SKILL_PACKAGE_PREFIX + "demo_skill_") and package.isidentifier()
    assert loaded.module_name == f"{package}.cli.greet.recipe" and loaded.mount == (package, SKILL)
    assert loaded.directory == SKILL / "cli" / "greet" and loaded.project == SKILL / "cli"
    assert loaded.import_root is None  # the child mounts the package instead


def test_the_first_root_holding_a_skill_wins(tmp_path: Path) -> None:
    first, second = copy_skill(tmp_path / "first"), copy_skill(tmp_path / "second")
    (second / "cli" / "greet" / "recipe.py").write_text("raise ImportError('not this one')\n", encoding="utf-8")
    assert skills(tmp_path / "first", tmp_path / "second").load("skill", COMMAND).mount == (skill_package(first), first)


def test_each_copy_of_a_skill_is_a_package_of_its_own(tmp_path: Path) -> None:
    """Mounting another copy never replaces the modules a command of the first copy runs with."""
    copy = copy_skill(tmp_path)
    (copy / "scripts" / "greet.py").write_text("def greet(name):\n    return 'hi ' + name\n", encoding="utf-8")
    original, copied = skill_package(SKILL), skill_package(copy)
    assert original != copied
    mount_package(original, SKILL)
    greet = __import__(f"{original}.scripts.greet", fromlist=["greet"])
    mount_package(original, SKILL)  # the same directory again: nothing changes
    mount_package(copied, copy)
    assert sys.modules[f"{original}.scripts.greet"] is greet and greet.greet("x") == "hello x"
    assert __import__(f"{copied}.scripts.greet", fromlist=["greet"]).greet("x") == "hi x"


def test_a_reused_package_name_mounts_the_new_directory(tmp_path: Path) -> None:
    copy = copy_skill(tmp_path)
    (copy / "scripts" / "greet.py").write_text("def greet(name):\n    return 'hi ' + name\n", encoding="utf-8")
    package = SKILL_PACKAGE_PREFIX + "reused"
    mount_package(package, SKILL)
    __import__(f"{package}.scripts.greet")
    mount_package(package, copy)
    assert f"{package}.scripts.greet" not in sys.modules
    assert __import__(f"{package}.scripts.greet", fromlist=["greet"]).greet("x") == "hi x"


def test_a_command_must_be_named_after_its_skill_and_folder(tmp_path: Path) -> None:
    copy_skill(tmp_path, "other-skill")
    with pytest.raises(
        QuarkCLIError, match="declares name 'demo-skill-greet', but where it lives names it 'other-skill-greet'"
    ):
        skills(tmp_path).load("skill", "other-skill-greet")


def test_a_skills_command_runs_its_scripts_in_this_interpreter(tmp_path: Path) -> None:
    qcli = fixture_service(tmp_path / "cache", registry=skills(FIXTURE_SKILLS))
    result = qcli.run(qcli.plan("skill", COMMAND, environment="current", name="ada"))
    assert result.ok, result.error
    assert result.metrics == {"length": 9.0}
    assert Path(result.artifacts["greeting"]).read_text(encoding="utf-8") == "hello ada"


def test_a_skills_command_runs_in_its_own_venv(tmp_path: Path) -> None:
    """The child process mounts the skill's package; the venv is built from the skill's own lock."""
    installer = FakeInstaller()
    qcli = fixture_service(tmp_path / "cache", installer, registry=skills(FIXTURE_SKILLS))
    result = qcli.run(qcli.plan("skill", COMMAND, name="grace"), yes=True)
    assert result.ok, result.error
    assert result.metrics == {"length": 11.0}
    assert ("sync", (SKILL / "cli", ("rocm",), True)) in installer.calls


def test_the_child_mounts_the_package_it_is_given(tmp_path: Path) -> None:
    params = tmp_path / "run" / "params.json"
    params.parent.mkdir()
    params.write_text(json.dumps({"name": "lin"}), encoding="utf-8")
    package = skill_package(SKILL)
    for name in [m for m in sys.modules if m.startswith(package)]:
        del sys.modules[name]
    argv = [f"{package}.cli.greet.recipe", str(params), str(tmp_path / "run" / "result.json"), package, str(SKILL)]
    assert child.main(argv) == 0
    assert json.loads((tmp_path / "run" / "result.json").read_text(encoding="utf-8"))["metrics"] == {"length": 9.0}


def test_quark_cli_skill_runs_a_skills_command(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("QUARK_CLI_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(api, "_default", fixture_service(tmp_path / "cache", registry=skills(FIXTURE_SKILLS)))
    cli_main.main(["skill", COMMAND, "--describe", "--format", "json"])
    described = json.loads(capsys.readouterr().out)
    assert described["data"]["name"] == COMMAND and "name" in described["data"]["params_schema"]["properties"]
    cli_main.main(["skill", COMMAND, "--name", "ada", "--no-venv", "--format", "json"])
    result = json.loads(capsys.readouterr().out)
    assert result["kind"] == "result" and result["data"]["metrics"] == {"length": 9.0}
    with pytest.raises(SystemExit) as excinfo:
        cli_main.main(["skill", "-h"])
    assert excinfo.value.code == 0 and COMMAND in capsys.readouterr().out


def test_skills_are_found_in_the_wheel_or_the_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(quark, "__file__", str(REPO_ROOT / "quark" / "__init__.py"))  # CI tests a wheel
    assert bundled_skills_roots() == [REPO_ROOT / "skills"]
    package = tmp_path / "site-packages" / "quark"
    package.mkdir(parents=True)
    monkeypatch.setattr(quark, "__file__", str(package / "__init__.py"))
    assert bundled_skills_roots() == []  # neither a wheel's copy nor a checkout
    (package / "_bundled_skills").mkdir()
    assert bundled_skills_roots() == [package / "_bundled_skills"]


def test_a_run_uses_the_copy_of_the_skill_it_was_planned_with(tmp_path: Path) -> None:
    """Loading another copy of a skill remounts its package; an earlier plan still runs its own copy."""
    first = copy_skill(tmp_path / "first")
    second = copy_skill(tmp_path / "second")
    (second / "scripts" / "greet.py").write_text("def greet(name):\n    return 'hi ' + name\n", encoding="utf-8")
    planner = fixture_service(tmp_path / "cache", registry=skills(tmp_path / "first"))
    plan = planner.plan("skill", COMMAND, environment="current", name="ada")
    skills(tmp_path / "second").load("skill", COMMAND)  # mounts the second copy
    result = planner.run(plan)
    assert result.ok and Path(result.artifacts["greeting"]).read_text(encoding="utf-8") == "hello ada"
    assert plan._loaded.mount == (skill_package(first), first)


def test_the_python_api_finds_the_skills_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(quark, "__file__", str(REPO_ROOT / "quark" / "__init__.py"))
    monkeypatch.setattr(api, "_default", None)
    assert "quark-torch-ptq-validate" in api.recipes("skill")
    assert api.describe("skill", "quark-torch-ptq-validate")["name"] == "quark-torch-ptq-validate"
