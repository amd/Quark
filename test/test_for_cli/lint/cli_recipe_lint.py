#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""L1 lint rules for quark-cli recipe leaves (QUARK-681 D2).

Each check returns a list of human-readable problems; an empty list means the recipe
complies. The rules keep a recipe small, self-contained and cheap to import:

* ``recipe.py`` has at most 200 lines of code; helpers (any function but ``run``) at most 50;
* no ``sys.path`` manipulation and no imports from sibling recipes;
* no module-level import of heavy packages (the host imports recipe modules to build parsers);
* no if/elif ladder or ``match`` on model family, model type, a dtype or a scheme;
* these rules hold in every module of the recipe's folder, not only ``recipe.py``;
* a recipe in Quark and its family are regular packages (``__init__.py``): the wheel ships only those;
* at most 10 parameters declared by the recipe itself, and at most 15 inherited from the
  family's ``Params`` (they count once, at the family; a family that replaces a previous command
  carries that command's options); transition fields (``core.params.transition``,
  the flat command's options a recipe keeps for now) have their own budget of 5;
* ``recipe.py`` has a module docstring: what the recipe does, rendered in the API reference;
* a recipe in Quark, and the command of a Quark skill, is documented in the user guide,
  ``docs/source/quark_cli.rst`` (reStructuredText, built by Sphinx), not in a Markdown file next to
  the code, and a recipe's supported combinations there are the ``quark-cli-support`` directive's
  table, rendered from its allowlist;
* every ``cli/<folder>/recipe.py`` of a skill is a command: its folder is a Python identifier
  (``say_hello``, run as ``<skill>-say-hello``), so no command is silently missing;
* the recipe's environment is a ``pyproject.toml`` + ``uv.lock`` (its family's, or its own with
  a stated reason), and no ``requirements*.txt``. The project is not a package
  (``[tool.uv] package = false``), declares the accelerator extras ``cpu``, ``cuda`` and ``rocm``
  as conflicting, and every extra the recipe names; every requirement (dependencies, extras,
  dependency groups) is pinned exactly (``==`` without a local version, or a git URL at a full
  commit), and so is every git source in ``[tool.uv.sources]``; every extra index is ``explicit``
  so it serves only the packages assigned to it;
* every project Quark ships decides its amd-quark (:py:mod:`~quark.experimental.cli.core.installer`):
  a *current* project lists Quark's own requirements, ``requirements.txt`` as it is (the one
  exception to exact pins), so its lock holds what the Quark it ships in needs and quark-cli adds
  that Quark without dependencies; a *pinned* project (a frozen recipe) requires
  ``amd-quark==<release>``, a release on PyPI, so its venv keeps that Quark.
"""

from __future__ import annotations

import ast
import re
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from packaging.requirements import InvalidRequirement, Requirement
from packaging.version import Version

from quark.experimental.cli.core.params import is_transition
from quark.experimental.cli.core.recipe import ACCELERATOR_EXTRAS
from quark.experimental.cli.core.registry import DEFAULT_PACKAGE, LoadedRecipe, SkillSource

CHECKOUT = Path(__file__).resolve().parents[3]
QUARK_REQUIREMENTS = CHECKOUT / "requirements.txt"
USER_GUIDE = CHECKOUT / "docs" / "source" / "quark_cli.rst"

MAX_CODE_LINES = 200
MAX_HELPER_LINES = 50
MAX_OWN_PARAMS = 10
MAX_FAMILY_PARAMS = 15
MAX_TRANSITION_PARAMS = 5
HEAVY_MODULES = frozenset(
    {
        "accelerate",
        "datasets",
        "diffusers",
        "onnx",
        "onnxruntime",
        "timm",
        "torch",
        "torchaudio",
        "torchvision",
        "transformers",
        "quark.onnx",
        "quark.torch",
    }
)
LADDER_NAMES = frozenset({"model_family", "model_type", "family", "dtype", "quant_scheme", "scheme"})
LADDER_SUFFIXES = ("_dtype", "_scheme")  # kv_cache_dtype, torch_dtype, layer_quant_scheme, ...


def _code_lines(source: str) -> int:
    return sum(1 for line in source.splitlines() if line.strip() and not line.strip().startswith("#"))


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _module_level_imports(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    """Imports that run when the module is imported: everywhere but inside functions, and
    except under ``if TYPE_CHECKING:`` (its ``else`` does run). Class, ``with``, loop, ``try``
    and ``match`` bodies all run at import time."""
    found: list[ast.Import | ast.ImportFrom] = []
    stack: list[ast.AST] = list(tree.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Import | ast.ImportFrom):
            found.append(node)
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda):
            continue
        elif isinstance(node, ast.If) and _is_type_checking(node.test):
            stack += node.orelse
        else:
            stack += [
                c for c in ast.iter_child_nodes(node) if isinstance(c, ast.stmt | ast.excepthandler | ast.match_case)
            ]
    return found


_PATH_MUTATORS = frozenset(
    {
        "append",
        "insert",
        "extend",
        "remove",
        "pop",
        "clear",
        "sort",
        "reverse",
        "__setitem__",
        "__delitem__",
        "__iadd__",
        "__imul__",
    }
)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _scope(body: list[ast.stmt]) -> list[ast.AST]:
    """The nodes of one function or module scope: nested function definitions are listed, not entered."""
    found: list[ast.AST] = []
    stack: list[ast.AST] = list(body)
    while stack:
        node = stack.pop()
        found.append(node)
        if isinstance(node, _FUNCTIONS):
            stack += [*node.decorator_list, *node.args.defaults, *node.args.kw_defaults]  # evaluated here
            continue
        stack += list(ast.iter_child_nodes(node))
    return [n for n in found if n is not None]


def _sys_path_changes(tree: ast.Module) -> list[int]:
    """Lines that change ``sys.path``, through ``sys`` or a name bound to it or to ``sys.path``
    (``import sys as s``, ``from sys import path``) in the scope or an enclosing one; a name the
    scope binds to something else is not ``sys.path`` there."""
    lines: list[int] = []

    def scan(body: list[ast.stmt], modules: set[str], paths: set[str], args: set[str]) -> None:
        nodes = _scope(body)
        stored = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} | args
        modules, paths = set(modules) - stored, set(paths) - stored
        for node in nodes:
            if isinstance(node, ast.Import):
                modules |= {a.asname or a.name for a in node.names if a.name == "sys"}
            elif isinstance(node, ast.ImportFrom) and node.module == "sys" and node.level == 0:
                paths |= {a.asname or a.name for a in node.names if a.name == "path"}
        for node in nodes:
            if _changes_sys_path(node, modules, paths):
                lines.append(getattr(node, "lineno", 0))
            if isinstance(node, _FUNCTIONS):
                a = node.args
                names = {x.arg for x in [*a.posonlyargs, *a.args, *a.kwonlyargs, a.vararg, a.kwarg] if x is not None}
                scan(node.body, modules, paths, names)

    scan(tree.body, {"sys"}, set(), set())
    return sorted(lines)


def _is_sys_path(node: ast.expr, modules: set[str], paths: set[str]) -> bool:
    if isinstance(node, ast.Subscript):
        return _is_sys_path(node.value, modules, paths)
    if isinstance(node, ast.Attribute) and node.attr == "path":
        return isinstance(node.value, ast.Name) and node.value.id in modules
    return isinstance(node, ast.Name) and node.id in paths


def _changes_sys_path(node: ast.AST, modules: set[str], paths: set[str]) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in _PATH_MUTATORS:
        return _is_sys_path(node.func.value, modules, paths)
    if isinstance(node, ast.Assign | ast.Delete):
        return any(_is_sys_path(t, modules, paths) for t in node.targets)
    if isinstance(node, ast.AugAssign | ast.AnnAssign):
        return _is_sys_path(node.target, modules, paths)
    return False


def _absolute(node: ast.ImportFrom, package: str) -> str:
    if node.level == 0:
        return node.module or ""
    base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
    return ".".join([*base, *([node.module] if node.module else [])])


def _ladder_name(node: ast.expr) -> str | None:
    """``node``'s name if it is a dispatch field (``params.quant_scheme``, ``kv_cache_dtype``)."""
    name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else None
    return name if name is not None and (name in LADDER_NAMES or name.endswith(LADDER_SUFFIXES)) else None


def _ladder_subject(test: ast.expr) -> str | None:
    """The dispatch field a test compares (``==``, ``in``, ``is``, ...), whatever it compares it to:
    a string, ``torch.float16``, a tuple of schemes or ``None``."""
    if isinstance(test, ast.Compare) and len(test.comparators) == 1:
        return _ladder_name(test.left) or _ladder_name(test.comparators[0])
    return None


def check_source(
    source: str, recipe_package: str, sibling_recipes: set[str], module_package: str | None = None
) -> list[str]:
    """Rules that only need the text of one module of the recipe: ``recipe.py`` when
    ``module_package`` is ``None``, else a neighbouring module of package ``module_package``
    (``params.py``; the line cap is ``recipe.py``'s).

    ``recipe_package`` is the dotted package of the recipe (``...subcommands.<sub>.<recipe>``);
    ``sibling_recipes`` are the other recipe folder names of the same subcommand.
    """
    problems: list[str] = []
    tree = ast.parse(source)
    if module_package is None and (lines := _code_lines(source)) > MAX_CODE_LINES:
        problems.append(f"recipe.py has {lines} lines of code (max {MAX_CODE_LINES})")
    package = module_package or recipe_package
    subcommand_package = recipe_package.rsplit(".", 1)[0]
    problems += [f"line {line}: sys.path manipulation is not allowed" for line in _sys_path_changes(tree)]

    def sibling(module: str) -> str | None:
        return next(
            (
                s
                for s in sibling_recipes
                if module == f"{subcommand_package}.{s}" or module.startswith(f"{subcommand_package}.{s}.")
            ),
            None,
        )

    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name != "run":
            length = (node.end_lineno or node.lineno) - node.lineno + 1
            if length > MAX_HELPER_LINES:
                problems.append(f"helper '{node.name}' is {length} lines (max {MAX_HELPER_LINES}); move it to shared/")
        if isinstance(node, ast.Import | ast.ImportFrom):
            found = {s for name in _imported_names(node, package) if (s := sibling(name))}
            problems += [f"line {node.lineno}: imports from sibling recipe '{s}'" for s in sorted(found)]
        if isinstance(node, ast.If) and (subject := _ladder_subject(node.test)):
            branches = 1
            orelse = node.orelse
            while len(orelse) == 1 and isinstance(orelse[0], ast.If) and _ladder_subject(orelse[0].test) == subject:
                branches += 1
                orelse = orelse[0].orelse
            if branches >= 2:
                problems.append(
                    f"line {node.lineno}: if/elif ladder on '{subject}'; use separate recipes or a registry"
                )
        if isinstance(node, ast.Match) and (subject := _ladder_name(node.subject)) and len(node.cases) >= 2:
            problems.append(f"line {node.lineno}: match on '{subject}'; use separate recipes or a registry")

    for node in _module_level_imports(tree):
        heavy = sorted({h for n in _imported_names(node, package) if (h := _heavy_root(n))})
        problems += [f"line {node.lineno}: module-level import of heavy package '{h}'" for h in heavy]
    return problems


def _imported_names(node: ast.Import | ast.ImportFrom, package: str) -> list[str]:
    """Every module an import can load: ``from quark import torch`` loads ``quark.torch``."""
    if isinstance(node, ast.Import):
        return [a.name for a in node.names]
    target = _absolute(node, package)
    return [target, *(f"{target}.{a.name}" for a in node.names if a.name != "*")]


def _heavy_root(module: str) -> str | None:
    return next((h for h in sorted(HEAVY_MODULES) if module == h or module.startswith(h + ".")), None)


_FULL_COMMIT = re.compile(r"@[0-9a-f]{40}(#[^@]*)?$")  # e.g. #subdirectory=python


def _name(line: str) -> str:
    try:
        return Requirement(line).name.lower().replace("_", "-")
    except InvalidRequirement:
        return ""


def _pin_problem(line: str) -> str | None:
    try:
        requirement = Requirement(line)
    except InvalidRequirement as e:
        return f"cannot parse '{line}': {e}"
    if requirement.url:
        return None if _FULL_COMMIT.search(requirement.url) else f"'{line}' must pin a git URL to a full commit"
    specifiers = list(requirement.specifier)
    if len(specifiers) != 1 or specifiers[0].operator != "==" or "*" in specifiers[0].version:
        return f"'{line}' is not pinned exactly (name==version)"
    if "+" in specifiers[0].version:
        return f"'{line}': no local versions (+rocm/+cu); the accelerator extra's index decides the build"
    return None


def quark_requirements() -> list[str]:
    """Quark's own requirements, ``requirements.txt`` (amd-quark's ``install_requires``), each as
    :py:class:`Requirement` writes it, so a project's copy compares equal however it is spaced."""
    lines = QUARK_REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    return [str(Requirement(line)) for line in (raw.strip() for raw in lines) if line and not line.startswith("#")]


def _same(line: str) -> str:
    try:
        return str(Requirement(line))
    except InvalidRequirement:
        return line


def _quark_problems(dependencies: Sequence[str]) -> tuple[list[str], set[str]]:
    """What a shipped project gets wrong about amd-quark, and the lines that are Quark's own
    requirements (exempt from exact pins)."""
    pins = [line for line in dependencies if _name(line) == "amd-quark"]
    if pins:  # pinned: a frozen recipe keeps the Quark it was validated with
        try:
            versions = [s.version for s in Requirement(pins[0]).specifier if s.operator == "=="]
            release = len(versions) == 1 and not Version(versions[0]).is_prerelease and "+" not in versions[0]
        except (InvalidRequirement, ValueError):
            release = False
        return ([] if release else [f"pyproject.toml: '{pins[0]}' must pin a release on PyPI (amd-quark==0.14)"]), set()
    own = set(quark_requirements())
    if missing := sorted(own - {_same(line) for line in dependencies}):
        return [
            "pyproject.toml: list Quark's own requirements (requirements.txt) in dependencies as they are, "
            f"then run `uv lock`; missing or different: {', '.join(missing)}. A frozen recipe pins "
            "amd-quark==<release> instead"
        ], own
    return [], own


def check_project(
    project: Path | None, recipe_dir: Path, extras: Sequence[str], require_quark: bool = True
) -> list[str]:
    """Rules for the ``pyproject.toml`` + ``uv.lock`` a recipe's venv is built from. Test fixtures
    (``require_quark=False``) skip the amd-quark rules, which would make their lock need a network."""
    problems = [
        f"{path.relative_to(recipe_dir.parent).as_posix()}: replaced by pyproject.toml + uv.lock; remove it"
        for directory in (recipe_dir, recipe_dir.parent)
        for path in sorted(directory.glob("requirements*.txt"))
    ]
    if project is None:
        return [*problems, "no pyproject.toml in the recipe's family directory"]
    if not (project / "uv.lock").is_file():
        problems.append(f"{project.name}/uv.lock is missing; run `uv lock` there")
    data = tomllib.loads((project / "pyproject.toml").read_text(encoding="utf-8"))
    uv: dict[str, Any] = data.get("tool", {}).get("uv", {})
    if uv.get("package") is not False:
        problems.append("pyproject.toml: set [tool.uv] package = false (the project only holds the environment)")
    if project == recipe_dir and not data.get("tool", {}).get("quark-cli", {}).get("own-environment"):
        problems.append("a recipe with its own pyproject.toml must say why in [tool.quark-cli] own-environment")
    optional: dict[str, list[str]] = data.get("project", {}).get("optional-dependencies", {})
    if missing := [e for e in ACCELERATOR_EXTRAS if e not in optional]:
        problems.append(f"pyproject.toml: missing accelerator extras {missing}")
    groups = [{item.get("extra") for item in group} for group in uv.get("conflicts", [])]
    if set(ACCELERATOR_EXTRAS) not in groups:
        problems.append("pyproject.toml: declare the accelerator extras in one [tool.uv] conflicts group")
    problems += [f"extra '{e}' is not declared in pyproject.toml" for e in extras if e not in optional]
    dependencies: list[str] = data.get("project", {}).get("dependencies", [])
    dependency_groups: dict[str, list[Any]] = data.get("dependency-groups", {})
    lines = [*dependencies, *(d for deps in optional.values() for d in deps)]
    lines += [d for deps in dependency_groups.values() for d in deps if isinstance(d, str)]  # not {include-group = ...}
    lines += list(uv.get("dev-dependencies", []))
    quark_problems, quarks_own = _quark_problems(dependencies) if require_quark else ([], set())
    problems += quark_problems
    problems += [
        f"pyproject.toml: {problem}"
        for line in lines
        if not (line in dependencies and _same(line) in quarks_own) and (problem := _pin_problem(line))
    ]
    for name, source in uv.get("sources", {}).items():
        for entry in source if isinstance(source, list) else [source]:
            if "git" in entry and not re.fullmatch(r"[0-9a-f]{40}", str(entry.get("rev", ""))):
                problems.append(f"pyproject.toml: the git source of '{name}' must set rev to a full commit")
    problems += [
        f"pyproject.toml: index '{index.get('name')}' must be explicit = true"
        for index in uv.get("index", [])
        if index.get("explicit") is not True
    ]
    return problems


def transition_fields(loaded: LoadedRecipe) -> set[str]:
    """Fields declared with ``core.params.transition``, wherever in the hierarchy."""
    return {name for name, info in loaded.recipe.params.model_fields.items() if is_transition(info)}


def own_param_count(loaded: LoadedRecipe) -> int:
    """Fields declared by ``Params`` classes defined in the recipe's own package (``recipe.py`` or a
    neighbouring module such as ``params.py``); fields inherited from the family, and transition
    fields, are not counted."""
    module = loaded.module_name
    package = module.rsplit(".", 1)[0]
    own: set[str] = set()
    for cls in loaded.recipe.params.__mro__:
        defined_in = getattr(cls, "__module__", "")
        if defined_in in (module, package) or defined_in.startswith(package + "."):
            own |= set(getattr(cls, "__annotations__", {})) & set(loaded.recipe.params.model_fields)
    return len(own - transition_fields(loaded))


def family_param_count(loaded: LoadedRecipe) -> int:
    """Fields the recipe inherits from its family's ``Params``: every field it does not declare,
    transition fields aside."""
    fields = len(loaded.recipe.params.model_fields) - len(transition_fields(loaded))
    return fields - own_param_count(loaded)


def source_directory(loaded: LoadedRecipe) -> Path:
    """The recipe's folder in this checkout: CI imports Quark from its wheel, whose recipe folders
    hold the modules and the environment, not a forbidden ``requirements.txt``."""
    parts = loaded.module_name.split(".")[:-1]
    checkout = CHECKOUT.joinpath(*parts)
    return checkout if parts[:1] == ["quark"] and (checkout / "recipe.py").is_file() else loaded.directory


def sibling_folders(loaded: LoadedRecipe) -> set[str]:
    """The folders of the recipes next to this one, as its imports would name them (``qwen``,
    ``fail_hard``, a skill's ``greet``): not the CLI names, which add dashes and a skill's prefix."""
    directory = source_directory(loaded)
    return {d.name for d in directory.parent.iterdir() if (d / "recipe.py").is_file()} - {directory.name}


def check_skill_folders(source: SkillSource) -> list[str]:
    """A ``cli/<folder>/recipe.py`` that the skill source does not load as a command, so the command
    would be silently missing (:py:meth:`SkillSource.ignored`)."""
    problems = []
    for recipe in source.ignored():
        folder, skill = recipe.parent.name, recipe.parents[2].name
        if not folder.isidentifier():
            fixed = folder.replace("-", "_")
            problems.append(
                f"{recipe}: not a command: the folder '{folder}' is not a Python identifier; name it "
                f"'{fixed}' to get 'quark-cli skill {skill}-{fixed.replace('_', '-')}'"
            )
        else:
            problems.append(f"{recipe}: not a command: the skill name '{skill}' cannot be part of a package name")
    return problems


def check_recipe(loaded: LoadedRecipe, sibling_recipes: set[str], require_quark: bool | None = None) -> list[str]:
    """All L1 rules for one loaded recipe. The projects of Quark's recipes and of its skills'
    commands decide their amd-quark (current or pinned); test fixtures (``require_quark=False``) need not."""
    directory = source_directory(loaded)
    recipe_package = loaded.module_name.rsplit(".", 1)[0]
    problems: list[str] = []
    for path in sorted(directory.rglob("*.py")):
        relative = path.relative_to(directory)
        if relative == Path("recipe.py"):
            problems += check_source(path.read_text(encoding="utf-8"), recipe_package, sibling_recipes)
            continue
        package = ".".join([recipe_package, *relative.parent.parts])
        found = check_source(path.read_text(encoding="utf-8"), recipe_package, sibling_recipes, package)
        problems += [f"{relative.as_posix()}: {problem}" for problem in found]
    if (count := own_param_count(loaded)) > MAX_OWN_PARAMS:
        problems.append(f"{count} parameters declared by the recipe (max {MAX_OWN_PARAMS})")
    if (count := family_param_count(loaded)) > MAX_FAMILY_PARAMS:
        problems.append(f"{count} parameters inherited from the family's Params (max {MAX_FAMILY_PARAMS})")
    if (count := len(transition_fields(loaded))) > MAX_TRANSITION_PARAMS:
        problems.append(f"{count} transition parameters (max {MAX_TRANSITION_PARAMS})")
    problems += loaded.recipe.support.problems(loaded.recipe.params)
    real_family = loaded.module_name.startswith(DEFAULT_PACKAGE + ".")
    if require_quark is None:
        require_quark = real_family or loaded.mount is not None
    shipped = real_family or (loaded.mount is not None and require_quark)  # not a test fixture
    # The project's folder in the checkout too: the recipe's own, or its family's.
    project = loaded.project
    if project is not None and directory != loaded.directory:
        project = directory if project == loaded.directory else directory.parent
    problems += check_project(project, directory, loaded.recipe.extras, require_quark=require_quark)
    if real_family:
        problems += [
            f"{d.relative_to(directory.parent.parent).as_posix()} has no __init__.py: the wheel would leave it out"
            for d in (directory, directory.parent)
            if not (d / "__init__.py").is_file()
        ]
    if not ast.get_docstring(ast.parse((directory / "recipe.py").read_text(encoding="utf-8"))):
        problems.append("recipe.py has no module docstring: say what the recipe does (its API reference page)")
    command = f"quark-cli {loaded.subcommand} {loaded.recipe.name}"
    # The whole command: "quark-cli fam rec-other" does not document "quark-cli fam rec".
    mention = rf"quark-cli\s+{re.escape(loaded.subcommand)}\s+{re.escape(loaded.recipe.name)}(?![\w-])"
    guide = USER_GUIDE.read_text(encoding="utf-8") if shipped else ""
    if shipped and not re.search(mention, guide):
        problems.append(f"'{command}' is not documented in docs/source/quark_cli.rst")
    # Its supported combinations are rendered from the allowlist, never copied by hand.
    table = rf"^\.\. quark-cli-support::\s+{re.escape(loaded.subcommand)}\s+{re.escape(loaded.recipe.name)}\s*$"
    if real_family and not re.search(table, guide, re.MULTILINE):
        problems.append(
            f"docs/source/quark_cli.rst has no '.. quark-cli-support:: {loaded.subcommand} {loaded.recipe.name}'"
        )
    return problems
