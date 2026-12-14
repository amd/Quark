#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Recipe discovery behind one registry with pluggable sources (QUARK-681 D7).

:py:class:`PackageSource` finds ``<package>/<sub>/<recipe>/recipe.py`` modules that define
``recipe = Recipe(...)``; :py:class:`SkillSource` finds the commands agent skills ship in
``<skill>/cli/<command>/recipe.py`` (``quark-cli skill <skill-name>-<command>``). Other sources (entry points for
out-of-tree recipes) implement the same :py:class:`RecipeSource` protocol and are added to the
:py:class:`RecipeRegistry` without touching the dispatch code.

Listing names never imports a recipe; loading one imports only that module.

>>> registry = default_registry()
>>> "llama" in registry.recipes("torch-llm-ptq")
True
>>> loaded = registry.load("torch-llm-ptq", "llama")
>>> loaded.recipe.name, loaded.module_name
('llama', 'quark.experimental.cli.subcommands.torch_llm_ptq.llama.recipe')
>>> registry.load("torch-llm-ptq", "lama")
Traceback (most recent call last):
...
quark.experimental.cli.core.errors.ValidationError: Unknown recipe 'lama' for 'torch-llm-ptq'. Did you mean: llama?
"""

from __future__ import annotations

import difflib
import hashlib
import importlib
import importlib.machinery
import importlib.util
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from quark.experimental.cli.core.errors import QuarkCLIError, ValidationError
from quark.experimental.cli.core.recipe import Recipe

DEFAULT_PACKAGE = "quark.experimental.cli.subcommands"
SKILL_SUBCOMMAND = "skill"
"""The subcommand whose recipes are the skills' commands: ``quark-cli skill <skill-name>-<command> ...``."""
SKILL_PACKAGE_PREFIX = "quark_skill_"


def _is_package_dir(path: Path) -> bool:
    """Recipe and subcommand folders use underscores (``fail_hard``), so their names are module
    names; a folder that is not a Python identifier (``fail-hard``) is never listed."""
    return path.is_dir() and path.name.isidentifier()


def _segment(name: str) -> str:
    """CLI token (dashes) -> package segment (underscores)."""
    return name.replace("-", "_")


def skill_package(skill: Path) -> str:
    """The package a skill directory is mounted as: ``quark_skill_<name>_<hash of its path>``.

    One name per copy of a skill, so loading another copy (another root, a test's copy) mounts a
    package of its own and never replaces the modules a command of the first copy is running with.
    """
    digest = hashlib.sha256(str(skill.resolve()).encode("utf-8")).hexdigest()[:8]
    return f"{SKILL_PACKAGE_PREFIX}{_segment(skill.name)}_{digest}"


def mount_package(name: str, directory: Path) -> None:
    """Make ``directory`` importable as the top-level package ``name``.

    A skill's directory is named in kebab-case (``quark-torch-ptq``), which no
    ``import`` can name, so its commands are imported as ``<name>.cli.<command>.recipe`` and reach
    the skill's own scripts with ``from ...scripts import ...``; ``cli/``, its command folders and
    ``scripts/`` need no ``__init__.py``. The recipe's child process mounts the same package before importing it.
    """
    mounted = sys.modules.get(name)
    if mounted is not None and list(getattr(mounted, "__path__", [])) == [str(directory)]:
        return
    # A package name names one directory (:py:func:`skill_package`); only a reused name gets here.
    for stale in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
        del sys.modules[stale]
    spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
    spec.submodule_search_locations = [str(directory)]
    sys.modules[name] = importlib.util.module_from_spec(spec)


@dataclass(frozen=True)
class LoadedRecipe:
    """A loaded recipe plus what is needed to run it in another interpreter.

    Returned by :py:meth:`RecipeRegistry.load`. The runner sends ``module_name`` (and, for a recipe
    outside Quark, ``import_root``) to the venv process, which imports the recipe again there;
    ``project`` tells the environment planner which lock file builds that venv.
    """

    subcommand: str
    """The subcommand the recipe belongs to."""
    recipe: Recipe[Any]
    """The ``recipe`` object of its module."""
    module_name: str
    """The dotted name of its ``recipe.py``, importable in the recipe's environment."""
    directory: Path
    """The recipe's folder."""
    mount: tuple[str, Path] | None = None
    """``(package, directory)`` for :py:func:`mount_package`, for a recipe imported from a directory
    that is not a Python package (a skill's)."""

    @property
    def import_root(self) -> Path | None:
        """The ``sys.path`` entry the recipe's package is imported from, for a recipe outside
        Quark; ``None`` for Quark's own recipes, which the venv's amd-quark provides, and for a
        mounted one. Refused when that entry holds installed distributions (a ``site-packages``):
        the venv would import the host's packages from it instead of its locked ones."""
        if self.module_name.split(".", 1)[0] == "quark" or self.mount is not None:
            return None
        root = self.directory.parents[self.module_name.count(".") - 1]
        if any(root.glob("*.dist-info")) or any(root.glob("*.egg-info")):
            raise QuarkCLIError(
                f"Recipe '{self.subcommand} {self.recipe.name}' is imported from {root}, which holds other "
                "installed packages that would shadow the venv's locked ones. Run it with --no-venv, or "
                "from a directory that holds only its package."
            )
        return root

    @property
    def project(self) -> Path | None:
        """Directory of the ``pyproject.toml`` + ``uv.lock`` that define the recipe's environment:
        its family's, unless the recipe ships its own because it cannot share the family's. A
        ``pyproject.toml`` without its ``uv.lock`` is an error, never a reason to fall back."""
        for directory in (self.directory, self.directory.parent):
            if (directory / "pyproject.toml").is_file():
                if not (directory / "uv.lock").is_file():
                    raise QuarkCLIError(
                        f"{directory / 'pyproject.toml'} has no uv.lock next to it; run `uv lock` there."
                    )
                return directory
        return None


class RecipeSource(Protocol):
    """Where a :py:class:`RecipeRegistry` finds recipes: Quark's own package, an installed skill, ...
    Listing must not import recipes; :py:meth:`load` returns ``None`` for a name it does not know."""

    def subcommands(self) -> list[str]:
        """The subcommands this source has recipes for."""
        ...

    def names(self, subcommand: str) -> list[str]:
        """The recipe names of ``subcommand``, without importing them."""
        ...

    def load(self, subcommand: str, name: str) -> LoadedRecipe | None:
        """Import and validate one recipe, or ``None`` if this source does not have it."""
        ...


class PackageSource:
    """Recipes laid out as ``<package>/<sub>/<recipe>/recipe.py`` in an importable package:
    Quark's own under ``quark.experimental.cli.subcommands`` (the default), or a test fixture
    package. Folder names use underscores; recipe names on the command line use dashes."""

    def __init__(self, package: str = DEFAULT_PACKAGE) -> None:
        self.package = package

    def _roots(self) -> list[Path]:
        try:
            spec = importlib.util.find_spec(self.package)
        except ModuleNotFoundError:
            return []
        if spec is None or spec.submodule_search_locations is None:
            return []
        return [Path(p) for p in spec.submodule_search_locations]

    def subcommands(self) -> list[str]:
        found = {
            d.name.replace("_", "-")
            for root in self._roots()
            for d in root.iterdir()
            if _is_package_dir(d) and any((c / "recipe.py").is_file() for c in d.iterdir() if _is_package_dir(c))
        }
        return sorted(found)

    def names(self, subcommand: str) -> list[str]:
        found = {
            child.name.replace("_", "-")
            for root in self._roots()
            if (root / _segment(subcommand)).is_dir()
            for child in (root / _segment(subcommand)).iterdir()
            if _is_package_dir(child) and (child / "recipe.py").is_file()
        }
        return sorted(found)

    def load(self, subcommand: str, name: str) -> LoadedRecipe | None:
        if name not in self.names(subcommand):
            return None
        module_name = f"{self.package}.{_segment(subcommand)}.{_segment(name)}.recipe"
        recipe, directory = _import_recipe(module_name, subcommand, name)
        return LoadedRecipe(subcommand, recipe, module_name, directory)


class SkillSource:
    """The commands agent skills ship, as recipes of the ``skill`` subcommand.

    A skill directory ``<root>/<skill-name>/`` (beside its ``SKILL.md``) adds commands in ``cli/``,
    one folder each: ``cli/<command>/recipe.py`` is ``quark-cli skill <skill-name>-<command>``, so a
    skill can ship several and their names say which skill they come from. A command's folder is a
    Python identifier, and its underscores are dashes in the command's name, as for recipes:
    ``cli/say_hello/`` is ``<skill-name>-say-hello``. The commands share the
    environment in ``cli/`` (``pyproject.toml`` + ``uv.lock``), or one ships its own in its folder,
    as recipes share their family's. Everything travels with the skill wherever its directory is
    copied. The first root that holds a skill wins.
    """

    def __init__(self, roots: Sequence[Path]) -> None:
        self.roots = list(roots)

    def _scan(self) -> tuple[dict[str, tuple[Path, str]], list[Path]]:
        """The commands, ``<skill-name>-<command>`` -> (the skill's directory, the command's folder
        name), and the ``cli/<folder>/recipe.py`` files that are not commands (:py:meth:`ignored`)."""
        skills: dict[str, Path] = {}
        for root in self.roots:
            for skill in sorted(root.iterdir()) if root.is_dir() else []:
                if (skill / "SKILL.md").is_file() and (skill / "cli").is_dir():
                    skills.setdefault(skill.name, skill)
        found: dict[str, tuple[Path, str]] = {}
        ignored: list[Path] = []
        for name, skill in skills.items():
            importable = (SKILL_PACKAGE_PREFIX + _segment(name)).isidentifier()
            for command in sorted((skill / "cli").iterdir()):
                if not (command / "recipe.py").is_file():
                    continue
                if importable and command.name.isidentifier():
                    found[f"{name}-{command.name.replace('_', '-')}"] = (skill, command.name)
                else:
                    ignored.append(command / "recipe.py")
        return found, ignored

    def _commands(self) -> dict[str, tuple[Path, str]]:
        return self._scan()[0]

    def ignored(self) -> list[Path]:
        """The ``cli/<folder>/recipe.py`` files that are not commands: their folder is not a Python
        identifier (``cli/say-hello/``, not ``cli/say_hello/``), or their skill's name cannot be part of
        a package name. The L1 lint reports them, so a misnamed command is not silently missing."""
        return self._scan()[1]

    def subcommands(self) -> list[str]:
        return [SKILL_SUBCOMMAND] if self._commands() else []

    def names(self, subcommand: str) -> list[str]:
        return sorted(self._commands()) if subcommand == SKILL_SUBCOMMAND else []

    def load(self, subcommand: str, name: str) -> LoadedRecipe | None:
        found = self._commands().get(name) if subcommand == SKILL_SUBCOMMAND else None
        if found is None:
            return None
        skill, command = found
        package = skill_package(skill)
        mount_package(package, skill)
        module_name = f"{package}.cli.{command}.recipe"
        recipe, directory = _import_recipe(module_name, subcommand, name)
        return LoadedRecipe(subcommand, recipe, module_name, directory, mount=(package, skill))


def _import_recipe(module_name: str, subcommand: str, name: str) -> tuple[Recipe[Any], Path]:
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise QuarkCLIError(
            f"Recipe '{subcommand} {name}' cannot be imported: {e}. Recipe modules must not import "
            "heavy packages at module level; move them into run()."
        ) from e
    except Exception as e:  # an invalid Recipe(...) declaration, a syntax error, ...
        raise QuarkCLIError(f"Recipe '{subcommand} {name}' cannot be loaded: {type(e).__name__}: {e}") from e
    recipe = getattr(module, "recipe", None)
    if not isinstance(recipe, Recipe):
        raise QuarkCLIError(f"{module_name} must define 'recipe = Recipe(...)'.")
    if recipe.name != name:
        raise QuarkCLIError(f"{module_name} declares name '{recipe.name}', but where it lives names it '{name}'.")
    return recipe, Path(module.__file__ or "").parent


class RecipeRegistry:
    """All recipes from all sources; the first source that knows a name wins. The CLI and the
    Python API ask it which recipes exist and load the selected one (see the module's example).
    An unknown name raises ``ValidationError`` (exit 2) with close matches."""

    def __init__(self, sources: Sequence[RecipeSource]) -> None:
        self.sources = list(sources)

    def subcommands(self) -> list[str]:
        """Every subcommand with recipes, sorted."""
        return sorted({s for source in self.sources for s in source.subcommands()})

    def recipes(self, subcommand: str) -> list[str]:
        """Every recipe name of ``subcommand``, sorted; no recipe is imported."""
        return sorted({n for source in self.sources for n in source.names(subcommand)})

    def load(self, subcommand: str, name: str) -> LoadedRecipe:
        """Import one recipe. Raises ``ValidationError`` (2) for an unknown name and
        ``QuarkCLIError`` (1) for a recipe that cannot be imported or is invalid."""
        for source in self.sources:
            loaded = source.load(subcommand, name)
            if loaded is not None:
                return loaded
        known = self.recipes(subcommand)
        if not known:
            raise ValidationError(
                f"Unknown subcommand '{subcommand}'. Known: {', '.join(self.subcommands()) or 'none'}."
            )
        close = difflib.get_close_matches(name, known, n=3)
        hint = f" Did you mean: {', '.join(close)}?" if close else f" Known recipes: {', '.join(known)}."
        raise ValidationError(f"Unknown recipe '{name}' for '{subcommand}'.{hint}")


def default_registry() -> RecipeRegistry:
    """The registry ``quark-cli`` and ``api`` use: Quark's recipes and the commands of its agent skills."""
    return RecipeRegistry([PackageSource(), SkillSource(bundled_skills_roots())])


def bundled_skills_roots() -> list[Path]:
    """Where Quark's agent skills are: in the wheel (``quark/_bundled_skills``, copied there by
    ``setup.py``) or, in a source checkout, its ``skills/`` directory."""
    import quark

    package = Path(quark.__file__).resolve().parent
    if (package / "_bundled_skills").is_dir():
        return [package / "_bundled_skills"]
    checkout = package.parent
    return [checkout / "skills"] if (checkout / "setup.py").is_file() and (checkout / "skills").is_dir() else []
