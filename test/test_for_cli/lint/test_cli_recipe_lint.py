#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""L1: every quark-cli recipe obeys the leaf rules, and each rule catches what it should (QUARK-681)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from cli_recipe_lint import (
    check_project,
    check_recipe,
    check_skill_folders,
    check_source,
    family_param_count,
    own_param_count,
    quark_requirements,
    sibling_folders,
    transition_fields,
)

from quark.experimental.cli.core.params import Params
from quark.experimental.cli.core.recipe import Recipe
from quark.experimental.cli.core.registry import (
    DEFAULT_PACKAGE,
    LoadedRecipe,
    PackageSource,
    RecipeRegistry,
    SkillSource,
    bundled_skills_roots,
)
from quark.experimental.cli.core.support_matrix import SupportMatrix

FIXTURE_PACKAGE = "test_for_cli.framework.fixture_recipes"
FIXTURE_SKILLS = Path(__file__).resolve().parents[1] / "framework" / "fixture_skills"
PKG = "quark.experimental.cli.subcommands.torch_llm_ptq.llama"


def _recipes(registry: RecipeRegistry, fixture: bool) -> list[tuple[RecipeRegistry, str, str, bool]]:
    return [(registry, sub, name, fixture) for sub in registry.subcommands() for name in registry.recipes(sub)]


ALL_RECIPES = (
    _recipes(RecipeRegistry([PackageSource()]), fixture=False)
    + _recipes(RecipeRegistry([SkillSource(bundled_skills_roots())]), fixture=False)
    + _recipes(RecipeRegistry([PackageSource(FIXTURE_PACKAGE)]), fixture=True)
    + _recipes(RecipeRegistry([SkillSource([FIXTURE_SKILLS])]), fixture=True)
)


@pytest.mark.parametrize("registry,sub,name,fixture", ALL_RECIPES, ids=[f"{s}/{n}" for _, s, n, _ in ALL_RECIPES])
def test_recipe_follows_the_leaf_rules(registry: RecipeRegistry, sub: str, name: str, fixture: bool) -> None:
    loaded = registry.load(sub, name)
    problems = check_recipe(loaded, sibling_folders(loaded), require_quark=not fixture)
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    "source,expected",
    [
        ("import torch\n", "heavy package 'torch'"),
        ("from transformers import AutoModel\n", "heavy package 'transformers'"),
        ("try:\n    import onnxruntime\nexcept ImportError:\n    pass\n", "heavy package 'onnxruntime'"),
        ("import sys\nsys.path.append('x')\n", "sys.path manipulation"),
        ("import sys\nsys.path.extend(['x'])\n", "sys.path manipulation"),
        ("import sys\nsys.path += ['x']\n", "sys.path manipulation"),
        ("import sys\nsys.path[:0] = ['x']\n", "sys.path manipulation"),
        ("import sys as s\ns.path.insert(0, 'x')\n", "sys.path manipulation"),
        ("from sys import path\npath.append('x')\n", "sys.path manipulation"),
        ("class Holder:\n    import torch\n", "heavy package 'torch'"),
        ("with open('f') as f:\n    import torch\n", "heavy package 'torch'"),
        ("for _ in range(1):\n    import torch\n", "heavy package 'torch'"),
        (
            "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    pass\nelse:\n    import torch\n",
            "heavy package 'torch'",
        ),
        ("from quark import torch\n", "heavy package 'quark.torch'"),
        (f"import {PKG.rsplit('.', 1)[0]}.qwen.recipe\n", "sibling recipe 'qwen'"),
        ("from .. import qwen\n", "sibling recipe 'qwen'"),
        ("from ..qwen.recipe import run\n", "sibling recipe 'qwen'"),
        (f"from {PKG.rsplit('.', 1)[0]}.qwen import helpers\n", "sibling recipe 'qwen'"),
        ("def helper():\n" + "    x = 1\n" * 60, "helper 'helper' is 61 lines"),
        ("x = '\\n' * 1\n" * 201, "201 lines of code"),
        (
            "def run(p, c):\n    if p.model_type == 'llama':\n        pass\n    elif p.model_type == 'qwen':\n        pass\n",
            "if/elif ladder on 'model_type'",
        ),
        ("import sys\nsys.path.sort()\n", "sys.path manipulation"),
        ("import sys\nsys.path.reverse()\n", "sys.path manipulation"),
        ("import sys\nsys.path.__delitem__(0)\n", "sys.path manipulation"),
        ("import sys\nsys.path.__imul__(1)\n", "sys.path manipulation"),
        ("def run(p, c):\n    from sys import path\n    path.append('x')\n", "sys.path manipulation"),
        (
            "import torch\ndef run(p, c):\n    if p.dtype == torch.float16:\n        pass\n"
            "    elif p.dtype == torch.bfloat16:\n        pass\n",
            "if/elif ladder on 'dtype'",
        ),
        (
            "def run(p, c):\n    if p.kv_cache_dtype in ('fp8',):\n        pass\n    elif p.kv_cache_dtype is None:\n"
            "        pass\n",
            "if/elif ladder on 'kv_cache_dtype'",
        ),
        (
            "def run(p, c):\n    match p.quant_scheme:\n        case 'fp8':\n            pass\n"
            "        case _:\n            pass\n",
            "match on 'quant_scheme'",
        ),
    ],
)
def test_source_rules_catch_violations(source: str, expected: str) -> None:
    problems = check_source(source, PKG, {"qwen"})
    assert any(expected in p for p in problems), problems


def test_source_rules_allow_what_recipes_need() -> None:
    source = (
        "from __future__ import annotations\n"
        "from ..params import TorchLLMParams\n"
        "from quark.experimental.cli.core.recipe import Recipe\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    import torch\n"
        "def run(params, ctx):\n"
        "    import torch\n"
        "    if params.quant_scheme == 'w_int4':\n"
        "        pass\n"
        "class Steps:\n"
        "    def add(self, step):\n"
        "        self.path.append(step)\n"
        "from .. import params\n"
        "def helper():\n"
        "    from sys import path\n"
        "    return path\n"
        "def other(params):\n"
        "    path = list(params.exclude_layers)\n"  # not sys.path: the helper's import is its own
        "    path.append('lm_head')\n"
        "def shadowed(path):\n"
        "    path.append('x')\n"
        "def single(params):\n"
        "    match params.quant_scheme:\n"  # one case is a guard, not a ladder
        "        case 'fp8':\n"
        "            pass\n"
        "    match params.output:\n"  # not a dispatch field
        "        case 'a':\n"
        "            pass\n"
        "        case _:\n"
        "            pass\n"
    )
    assert check_source(source, PKG, {"qwen"}) == []


VALID_PROJECT = """\
[project]
name = "quark-cli-fam"
version = "0"
requires-python = ">=3.11,<3.15"
dependencies = ["amd-quark==0.13", "transformers==5.15.0", "lm-eval @ git+https://github.com/org/lm-eval@0123456789abcdef0123456789abcdef01234567"]

[project.optional-dependencies]
cpu = ["torch==2.14.1"]
cuda = ["torch==2.14.1"]
rocm = ["torch==2.14.1"]
glm = ["einops==0.8.1"]

[tool.uv]
package = false
conflicts = [[{ extra = "cpu" }, { extra = "cuda" }, { extra = "rocm" }]]

[[tool.uv.index]]
name = "pytorch-rocm"
url = "https://download.pytorch.org/whl/rocm7.2"
explicit = true
"""


def _family(tmp_path: Path, pyproject: str = VALID_PROJECT) -> Path:
    family = tmp_path / "fam"
    (family / "glm").mkdir(parents=True)
    (family / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    (family / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    return family


def test_project_rules_accept_a_valid_family(tmp_path: Path) -> None:
    family = _family(tmp_path)
    assert check_project(family, family / "glm", ("glm",)) == []


@pytest.mark.parametrize(
    "old,new,expected",
    [
        ('"transformers==5.15.0"', '"transformers>=5"', "not pinned exactly"),
        ('"transformers==5.15.0"', '"transformers==5.*"', "not pinned exactly"),
        ('"amd-quark==0.13", ', "", "list Quark's own requirements (requirements.txt)"),
        ('"amd-quark==0.13"', '"amd-quark>=0.13"', "must pin a release on PyPI"),
        ('"amd-quark==0.13"', '"amd-quark==0.14.dev20261124"', "must pin a release on PyPI"),
        ('"amd-quark==0.13"', '"amd-quark==0.13+rocm7.2"', "must pin a release on PyPI"),
        ('"transformers==5.15.0"', '"transformers==5.15.0+cpu"', "no local versions"),
        ("@0123456789abcdef0123456789abcdef01234567", "@main", "full commit"),
        ("package = false", "package = true", "package = false"),
        ('rocm = ["torch==2.14.1"]\n', "", "missing accelerator extras ['rocm']"),
        (', { extra = "rocm" }', "", "conflicts group"),
        ("explicit = true", "explicit = false", "must be explicit = true"),
        (
            "[[tool.uv.index]]",
            '[dependency-groups]\ndev = ["pytest>=8"]\n\n[[tool.uv.index]]',
            "'pytest>=8' is not pinned",
        ),
        ("package = false", 'package = false\ndev-dependencies = ["ruff"]', "'ruff' is not pinned"),
        (
            "explicit = true\n",
            'explicit = true\n\n[tool.uv.sources]\ntransformers = { git = "https://github.com/h/t", branch = "main" }\n',
            "git source of 'transformers' must set rev to a full commit",
        ),
        (
            "explicit = true\n",
            'explicit = true\n\n[tool.uv.sources]\ntransformers = [{ git = "https://github.com/h/t", tag = "v5", extra = "glm" }]\n',
            "git source of 'transformers' must set rev to a full commit",
        ),
    ],
)
def test_project_rules_catch_violations(tmp_path: Path, old: str, new: str, expected: str) -> None:
    assert old in VALID_PROJECT
    family = _family(tmp_path, VALID_PROJECT.replace(old, new))
    problems = check_project(family, family / "glm", ("glm",))
    assert any(expected in p for p in problems), problems


def test_project_rules_on_files_and_extras(tmp_path: Path) -> None:
    family = _family(tmp_path)
    (family / "uv.lock").unlink()
    (family / "glm" / "requirements.txt").write_text("einops\n")
    problems = check_project(family, family / "glm", ("glm", "nope"))
    assert any("uv.lock is missing" in p for p in problems)
    assert any("glm/requirements.txt: replaced by pyproject.toml + uv.lock" in p for p in problems)
    assert any("extra 'nope' is not declared" in p for p in problems)
    assert any("no pyproject.toml" in p for p in check_project(None, family / "glm", ()))


def test_a_recipe_with_its_own_environment_says_why(tmp_path: Path) -> None:
    family = _family(tmp_path)
    recipe_dir = family / "glm"
    (recipe_dir / "pyproject.toml").write_text(VALID_PROJECT, encoding="utf-8")
    (recipe_dir / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    assert any("own-environment" in p for p in check_project(recipe_dir, recipe_dir, ()))
    reason = VALID_PROJECT + '\n[tool.quark-cli]\nown-environment = "needs triton==3.5.1"\n'
    (recipe_dir / "pyproject.toml").write_text(reason, encoding="utf-8")
    assert check_project(recipe_dir, recipe_dir, ()) == []


def _manifest_dir(directory: Path) -> Path | None:
    """The recipe's or its family's ``pyproject.toml`` folder; its lock is checked by the test, so a
    missing one fails that test instead of the collection of the whole module."""
    return next((d for d in (directory, directory.parent) if (d / "pyproject.toml").is_file()), None)


PROJECTS = sorted({p for r, s, n, _ in ALL_RECIPES if (p := _manifest_dir(r.load(s, n).directory)) is not None})


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
@pytest.mark.parametrize("project", PROJECTS, ids=[f"{p.parent.name}/{p.name}" for p in PROJECTS])
def test_lock_matches_its_pyproject(project: Path, tmp_path: Path) -> None:
    """``uv sync --frozen`` installs the lock without checking it, so check it here."""
    check = subprocess.run(
        [str(shutil.which("uv")), "lock", "--check", "--no-python-downloads", "--python", sys.executable]
        + ["--project", str(project)],
        capture_output=True,
        text=True,
        env={**os.environ, "UV_CACHE_DIR": str(tmp_path / "uv-cache")},
    )
    assert check.returncode == 0, check.stderr


def test_parameter_budget_counts_only_fields_declared_by_the_recipe(tmp_path: Path) -> None:
    family = type(
        "FamilyParams", (Params,), {"__annotations__": {f"f{i}": int for i in range(5)}, "__module__": "family"}
    )
    own: dict[str, Any] = {"__annotations__": {f"p{i}": int for i in range(11)}, "__module__": "recipe_mod"}
    recipe_params = type("RecipeParams", (family,), own)
    recipe = Recipe(name="x", summary="", params=recipe_params, support=SupportMatrix([{}]), run=lambda p, c: None)
    (tmp_path / "recipe.py").write_text("")
    loaded = LoadedRecipe("demo", recipe, "recipe_mod", tmp_path)
    assert own_param_count(loaded) == 11
    assert any("11 parameters" in p for p in check_recipe(loaded, set()))


def test_family_parameters_have_their_own_budget(tmp_path: Path) -> None:
    family = type(
        "FamilyParams", (Params,), {"__annotations__": {f"f{i}": int for i in range(16)}, "__module__": "family"}
    )
    own: dict[str, Any] = {"__annotations__": {"p": int}, "__module__": "recipe_mod"}
    recipe = Recipe(
        name="x", summary="", params=type("P", (family,), own), support=SupportMatrix([{}]), run=lambda p, c: None
    )
    (tmp_path / "recipe.py").write_text("")
    loaded = LoadedRecipe("demo", recipe, "recipe_mod", tmp_path)
    assert (own_param_count(loaded), family_param_count(loaded)) == (1, 16)
    assert any("16 parameters inherited from the family's Params (max 15)" in p for p in check_recipe(loaded, set()))


def test_transition_fields_have_their_own_budget(tmp_path: Path) -> None:
    from quark.experimental.cli.core.params import transition

    fields: dict[str, Any] = {f"f{i}": transition(default=0, description="x") for i in range(6)}
    family = type(
        "FamilyParams",
        (Params,),
        {"__annotations__": {**{f"f{i}": int for i in range(6)}, "g": int}, "g": 0, "__module__": "family", **fields},
    )
    own: dict[str, Any] = {"__annotations__": {"p": int}, "p": 0, "__module__": "recipe_mod"}
    recipe = Recipe(
        name="x", summary="", params=type("P", (family,), own), support=SupportMatrix([{}]), run=lambda p, c: None
    )
    (tmp_path / "recipe.py").write_text("")
    loaded = LoadedRecipe("demo", recipe, "recipe_mod", tmp_path)
    assert (own_param_count(loaded), family_param_count(loaded), len(transition_fields(loaded))) == (1, 1, 6)
    assert any("6 transition parameters (max 5)" in p for p in check_recipe(loaded, set()))


def test_parameter_budget_counts_params_modules_beside_the_recipe(tmp_path: Path) -> None:
    """Fields declared in ``llama/params.py`` belong to the recipe, those in the family's ``params.py`` do not."""
    family = type("FamilyParams", (Params,), {"__annotations__": {"f": int}, "__module__": "pkg.fam.params"})
    own: dict[str, Any] = {"__annotations__": {f"p{i}": int for i in range(11)}, "__module__": "pkg.fam.llama.params"}
    recipe = Recipe(
        name="x", summary="", params=type("P", (family,), own), support=SupportMatrix([{}]), run=lambda p, c: None
    )
    assert own_param_count(LoadedRecipe("demo", recipe, "pkg.fam.llama.recipe", tmp_path)) == 11


def test_git_pins_may_name_a_subdirectory(tmp_path: Path) -> None:
    commit = "0123456789abcdef0123456789abcdef01234567"
    with_fragment = VALID_PROJECT.replace(f"lm-eval@{commit}", f"lm-eval@{commit}#subdirectory=python")
    family = _family(tmp_path, with_fragment)
    assert check_project(family, family / "glm", ("glm",)) == []
    branch = VALID_PROJECT.replace(f"lm-eval@{commit}", "lm-eval@main")
    assert any(
        "full commit" in p for p in check_project(_family(tmp_path / "b", branch), tmp_path / "b" / "glm", ("glm",))
    )


def test_fixtures_need_no_amd_quark_pin(tmp_path: Path) -> None:
    family = _family(tmp_path, VALID_PROJECT.replace('"amd-quark==0.13", ', ""))
    assert check_project(family, family / "glm", ("glm",), require_quark=False) == []


def test_a_pinned_git_source_is_accepted(tmp_path: Path) -> None:
    commit = "0123456789abcdef0123456789abcdef01234567"
    source = f'\n[tool.uv.sources]\ntransformers = {{ git = "https://github.com/h/t", rev = "{commit}" }}\n'
    family = _family(tmp_path, VALID_PROJECT + source)
    assert check_project(family, family / "glm", ("glm",)) == []


def test_params_declared_in_the_recipe_packages_init_count(tmp_path: Path) -> None:
    own: dict[str, Any] = {"__annotations__": {f"p{i}": int for i in range(11)}, "__module__": "pkg.fam.llama"}
    recipe = Recipe(
        name="x", summary="", params=type("P", (Params,), own), support=SupportMatrix([{}]), run=lambda p, c: None
    )
    assert own_param_count(LoadedRecipe("demo", recipe, "pkg.fam.llama.recipe", tmp_path)) == 11


def _quark_recipe(root: Path, files: dict[str, str]) -> tuple[LoadedRecipe, Path]:
    """A recipe laid out as in Quark: ``root/quark/experimental/cli/subcommands/fam/rec``."""
    directory = root.joinpath(*DEFAULT_PACKAGE.split("."), "fam", "rec")
    directory.mkdir(parents=True)
    for name, text in {"recipe.py": "", **files}.items():
        (directory / name).parent.mkdir(parents=True, exist_ok=True)
        (directory / name).write_text(text, encoding="utf-8")
    (directory.parent / "pyproject.toml").write_text(VALID_PROJECT, encoding="utf-8")
    (directory.parent / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    recipe = Recipe(name="rec", summary="", params=Params, support=SupportMatrix([{}]), run=lambda p, c: None)
    return LoadedRecipe("fam", recipe, f"{DEFAULT_PACKAGE}.fam.rec.recipe", directory), directory


def test_every_module_of_the_recipe_follows_the_source_rules(tmp_path: Path) -> None:
    loaded, _ = _quark_recipe(
        tmp_path,
        {"params.py": "import torch\n", "steps/load.py": "import sys\nsys.path.append('x')\n"},
    )
    problems = check_recipe(loaded, set())
    assert "params.py: line 1: module-level import of heavy package 'torch'" in problems
    assert "steps/load.py: line 2: sys.path manipulation is not allowed" in problems


def test_a_quark_recipe_and_its_family_are_packages(tmp_path: Path) -> None:
    loaded, directory = _quark_recipe(tmp_path, {})
    problems = check_recipe(loaded, set())
    assert any("fam/rec has no __init__.py" in p for p in problems) and any(
        "fam has no __init__.py" in p for p in problems
    )
    (directory / "__init__.py").write_text("", encoding="utf-8")
    (directory.parent / "__init__.py").write_text("", encoding="utf-8")
    assert not any("__init__" in p for p in check_recipe(loaded, set()))


def test_a_recipe_is_documented_in_its_docstring_and_the_user_guide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import cli_recipe_lint

    guide = tmp_path / "quark_cli.rst"
    guide.write_text("Run ``quark-cli fam other`` or ``quark-cli fam rec-other``.\n", encoding="utf-8")
    monkeypatch.setattr(cli_recipe_lint, "USER_GUIDE", guide)
    loaded, directory = _quark_recipe(tmp_path / "q", {})
    problems = check_recipe(loaded, set())
    assert any("recipe.py has no module docstring" in p for p in problems)
    assert "'quark-cli fam rec' is not documented in docs/source/quark_cli.rst" in problems
    (directory / "recipe.py").write_text('"""Quantize rec checkpoints."""\n', encoding="utf-8")
    guide.write_text(".. code-block:: bash\n\n   quark-cli fam rec --help\n", encoding="utf-8")
    assert "docs/source/quark_cli.rst has no '.. quark-cli-support:: fam rec'" in check_recipe(loaded, set())
    guide.write_text(guide.read_text(encoding="utf-8") + "\n.. quark-cli-support:: fam rec\n", encoding="utf-8")
    problems = check_recipe(loaded, set())
    assert not any("docstring" in p or "quark_cli.rst" in p for p in problems)


def test_a_skills_command_is_documented_in_the_user_guide(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import cli_recipe_lint

    guide = tmp_path / "quark_cli.rst"
    guide.write_text("Nothing about skills.\n", encoding="utf-8")
    monkeypatch.setattr(cli_recipe_lint, "USER_GUIDE", guide)
    loaded = RecipeRegistry([SkillSource([FIXTURE_SKILLS])]).load("skill", "demo-skill-greet")
    assert "'quark-cli skill demo-skill-greet' is not documented in docs/source/quark_cli.rst" in check_recipe(
        loaded, set()
    )
    assert not any("quark_cli.rst" in p for p in check_recipe(loaded, set(), require_quark=False))  # a test fixture
    guide.write_text("``quark-cli skill demo-skill-greet --help``\n", encoding="utf-8")
    assert not any("quark_cli.rst" in p for p in check_recipe(loaded, set()))


def test_source_files_are_read_from_the_checkout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """CI imports Quark from its wheel, which holds no forbidden requirements.txt."""
    import cli_recipe_lint

    loaded, checkout_dir = _quark_recipe(tmp_path / "checkout", {"requirements.txt": "x\n"})
    wheel_dir = tmp_path / "wheel" / "rec"
    wheel_dir.mkdir(parents=True)
    (wheel_dir / "recipe.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(cli_recipe_lint, "CHECKOUT", tmp_path / "checkout")
    installed = LoadedRecipe("fam", loaded.recipe, loaded.module_name, wheel_dir)
    problems = check_recipe(installed, set())
    assert any("rec/requirements.txt: replaced by pyproject.toml + uv.lock" in p for p in problems)


def _current(project: str, requirements: Sequence[str]) -> str:
    """``project`` as a current project: Quark's own requirements instead of the amd-quark pin."""
    return project.replace('"amd-quark==0.13", ', "".join(f'"{line}", ' for line in requirements))


def test_a_current_project_lists_quarks_own_requirements(tmp_path: Path) -> None:
    """Its venv gets the host's amd-quark without dependencies, so the lock must hold every one of
    them, as requirements.txt states them (the one exception to exact pins); a fixture is exempt."""
    own = quark_requirements()
    assert own and "numpy>=2.0" in own  # a range, accepted as Quark states it
    current = _current(VALID_PROJECT, own)
    assert check_project(_family(tmp_path / "a", current), tmp_path / "a" / "fam" / "glm", ("glm",)) == []
    changed = _current(VALID_PROJECT, [("numpy>=2.1" if line == "numpy>=2.0" else line) for line in own])
    problems = check_project(_family(tmp_path / "b", changed), tmp_path / "b" / "fam" / "glm", ("glm",))
    assert any("missing or different: numpy>=2.0" in p for p in problems), problems
    assert any("'numpy>=2.1' is not pinned exactly" in p for p in problems), problems
    bare = _current(VALID_PROJECT, [])
    assert (
        check_project(_family(tmp_path / "c", bare), tmp_path / "c" / "fam" / "glm", ("glm",), require_quark=False)
        == []
    )


def test_shipped_projects_are_current() -> None:
    """No recipe or skill command is frozen yet: the first release a recipe can pin is 0.14."""
    for project in PROJECTS:
        if "fixture" not in project.as_posix():
            text = (project / "pyproject.toml").read_text(encoding="utf-8")
            assert "amd-quark==" not in text, project


def test_a_skill_command_may_not_import_its_sibling_command(tmp_path: Path) -> None:
    """The sibling rule needs folder names (``greet``), not CLI names (``demo-skill-greet``)."""
    import shutil

    skill = tmp_path / "demo-skill"
    shutil.copytree(FIXTURE_SKILLS / "demo-skill", skill, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(skill / "cli" / "greet", skill / "cli" / "wave")
    recipe = skill / "cli" / "wave" / "recipe.py"
    text = recipe.read_text(encoding="utf-8").replace("demo-skill-greet", "demo-skill-wave")
    recipe.write_text(text + "\nfrom ..greet.recipe import run as greet_run  # noqa: E402\n", encoding="utf-8")
    loaded = RecipeRegistry([SkillSource([tmp_path])]).load("skill", "demo-skill-wave")
    assert sibling_folders(loaded) == {"greet"}
    assert any("imports from sibling recipe 'greet'" in p for p in check_recipe(loaded, sibling_folders(loaded)))


def test_every_command_folder_of_a_skill_is_a_command(tmp_path: Path) -> None:
    """A ``cli/<folder>/recipe.py`` the skill source cannot import as a command is reported, not dropped."""
    import shutil

    assert check_skill_folders(SkillSource(bundled_skills_roots())) == []
    assert check_skill_folders(SkillSource([FIXTURE_SKILLS])) == []
    skill = tmp_path / "demo-skill"
    shutil.copytree(FIXTURE_SKILLS / "demo-skill", skill, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(skill / "cli" / "greet", skill / "cli" / "say-hello")
    source = SkillSource([tmp_path])
    assert "demo-skill-say-hello" not in source.names("skill")
    (problem,) = check_skill_folders(source)
    assert "the folder 'say-hello' is not a Python identifier; name it 'say_hello'" in problem
    assert "quark-cli skill demo-skill-say-hello" in problem
