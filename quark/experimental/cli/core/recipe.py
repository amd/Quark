#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""The recipe leaf contract: one declarative object per recipe (QUARK-681 D2).

A *recipe* is one leaf of ``quark-cli <subcommand> <recipe>``: a small, tested way to do one
thing (quantize Llama checkpoints, say). ``subcommands/<sub>/<recipe>/recipe.py`` defines a
module-level ``recipe = Recipe(...)``; the registry finds it, the CLI builds its flags from its
``Params``, and :py:func:`~quark.experimental.cli.core.runner.execute` calls its ``run``.

>>> class EchoParams(Params):
...     message: str
...     mode: str = "lower"
>>> def run(params: EchoParams, ctx: RunContext) -> RecipeResult:
...     ctx.metric("length", len(params.message))
...     return RecipeResult(artifacts={"text": params.message.upper() if params.mode == "upper" else params.message})
>>> echo = Recipe(
...     name="echo",
...     summary="Print a message",
...     params=EchoParams,
...     support=SupportMatrix.product(mode=["lower", "upper"]),
...     run=run,
...     examples=("quark-cli demo echo --message hi --mode upper",),
... )
>>> echo.describe()["support_matrix"]
[{'mode': 'lower'}, {'mode': 'upper'}]

A recipe is validated when its module is imported, so a mistake fails the import, not a run:

>>> Recipe(name="Echo", summary="", params=EchoParams, support=SupportMatrix([{}]), run=run)
Traceback (most recent call last):
...
ValueError: Invalid recipe 'Echo': name 'Echo' must be lowercase kebab-case, starting with a letter

``run(params, ctx)`` receives validated ``Params`` and a :py:class:`RunContext`; heavy
imports (torch, transformers, ...) stay inside it because the module itself is imported
by the host CLI to build parsers.

The recipe's packages come from the ``pyproject.toml`` + ``uv.lock`` of its family
(``subcommands/<sub>/``): one optional extra per accelerator (``cpu``, ``cuda``, ``rocm``)
and, when a recipe needs more than the family's base, one extra named in ``extras``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar

from quark.experimental.cli.core.params import Params
from quark.experimental.cli.core.support_matrix import SupportMatrix

P = TypeVar("P", bound=Params)

_NAME_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
# A recipe's folder is a Python package named after it (dashes become underscores): it starts with a letter.
_RECIPE_NAME_RE = re.compile(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*$")
# Windows reserves these names in every directory, with or without an extension.
_WINDOWS_DEVICE_NAMES = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)
ACCELERATOR_EXTRAS = ("cpu", "cuda", "rocm")
"""Extras every environment project declares; the one for this machine is always installed."""
_LOGGER = logging.getLogger("quark.cli")


@dataclass(frozen=True)
class RecipeResult:
    """What a recipe produced. ``run()`` may return one; artifacts and metrics recorded
    through :py:class:`RunContext` are merged in, and the run's
    :py:class:`~quark.experimental.cli.core.runner.RunResult` reports the union."""

    artifacts: Mapping[str, str] = field(default_factory=dict)
    """Named outputs, name to path (``{"model": "/out/llama-fp8"}``)."""
    metrics: Mapping[str, float] = field(default_factory=dict)
    """Named numbers (``{"perplexity": 8.81}``)."""


class RunContext:
    """Services handed to ``Recipe.run``: logging, progress events, artifact and metric registration.

    The framework creates one per run, in the run directory. Events are appended to
    ``<run_dir>/events.jsonl``, one JSON object per line, so agents and UIs can follow a long run
    without parsing logs; the recipe never prints for the framework.

    >>> import json, tempfile
    >>> from pathlib import Path
    >>> ctx = RunContext(Path(tempfile.mkdtemp()))
    >>> ctx.progress("calibrating", samples=8)
    >>> ctx.metric("perplexity", 8.81)
    >>> [json.loads(line)["kind"] for line in (ctx.run_dir / "events.jsonl").read_text().splitlines()]
    ['progress', 'metric']
    >>> ctx.merge(RecipeResult(artifacts={"model": "out"}))
    RecipeResult(artifacts={'model': 'out'}, metrics={'perplexity': 8.81})
    """

    def __init__(self, run_dir: Path, logger: logging.Logger | None = None) -> None:
        self.run_dir = run_dir
        self.logger = logger or _LOGGER
        self._artifacts: dict[str, str] = {}
        self._metrics: dict[str, float] = {}

    def progress(self, message: str, /, **data: Any) -> None:
        """Log ``message`` and record a ``progress`` event with ``data`` (``dataset=``, ``samples=``)."""
        self.logger.info(message)
        self._event("progress", **{**data, "message": message})

    def artifact(self, name: str, path: str | Path) -> None:
        """Register an output; it appears in the result's ``artifacts``."""
        self._artifacts[name] = str(path)
        self._event("artifact", name=name, path=str(path))

    def metric(self, name: str, value: float) -> None:
        """Record a number; it appears in the result's ``metrics``."""
        self._metrics[name] = float(value)
        self._event("metric", name=name, value=float(value))

    def merge(self, returned: RecipeResult | None) -> RecipeResult:
        """What was registered here plus what ``run()`` returned; the returned values win."""
        returned = returned or RecipeResult()
        return RecipeResult(
            artifacts={**self._artifacts, **returned.artifacts}, metrics={**self._metrics, **returned.metrics}
        )

    def _event(self, kind: str, /, **data: Any) -> None:
        with (self.run_dir / "events.jsonl").open("a", encoding="utf-8") as f:
            # The framework's own keys win over the recipe's metadata.
            f.write(json.dumps({**data, "time": time.time(), "kind": kind}, default=str) + "\n")


_RESERVED_FIELDS = frozenset(
    # argparse's own names, then the flags every recipe command adds (core/recipe_command.py):
    # a field of the same name would make the subcommand's parser fail to build.
    {"recipe", "func", "help"}
    | {"venv", "no_venv", "dry_run", "yes", "list_supported", "check", "describe", "format", "debug"}
)


@dataclass(frozen=True)
class Recipe(Generic[P]):
    """Declarative description of one recipe; validated when the module is imported (see the
    module's example). Every recipe module defines one as ``recipe``; the registry loads it, the
    CLI and the Python API read it, and the runner calls its ``run``."""

    name: str
    """The recipe's name on the command line: lowercase kebab-case. Its folder is the name with
    dashes as underscores (``fail-hard`` lives in ``fail_hard/``), a Python package."""
    summary: str
    """One line for ``--help``."""
    params: type[P]
    """Its parameters (a :py:class:`~quark.experimental.cli.core.params.Params` subclass): flags, API
    keyword arguments and the JSON Schema of ``--describe`` come from it."""
    support: SupportMatrix
    """The allowlist of validated combinations; any other is refused with exit 3 before anything runs."""
    run: Callable[[P, RunContext], RecipeResult | None]
    """Does the work, in the recipe's environment. Imports heavy packages inside, not at module level."""
    examples: tuple[str, ...] = ()
    """Example command lines, shown by ``--help`` and run as dry runs by the tests."""
    validated_on: tuple[str, ...] = ()
    """The models the allowlist was validated on."""
    extras: tuple[str, ...] = ()
    """Optional extras of the family's ``pyproject.toml`` this recipe installs on top of its base."""
    validate: Callable[[P], None] | None = None
    """Checks of a request the allowlist cannot express, such as the checkpoint's model type.
    Called by ``plan()`` in quark-cli's own interpreter before any venv is built, so it must be
    quick and import only what that interpreter has; raises ``UnsupportedError`` (3) or
    ``ValidationError`` (2)."""

    def __post_init__(self) -> None:
        problems: list[str] = []
        if not _RECIPE_NAME_RE.match(self.name):
            problems.append(f"name '{self.name}' must be lowercase kebab-case, starting with a letter")
        if self.name.replace("-", "_") in _WINDOWS_DEVICE_NAMES:
            problems.append(f"name '{self.name}' is a reserved device name on Windows")
        problems += [f"extra '{e}' must be lowercase kebab-case" for e in self.extras if not _NAME_RE.match(e)]
        problems += [
            f"extra '{e}' is an accelerator extra, installed automatically"
            for e in self.extras
            if e in ACCELERATOR_EXTRAS
        ]
        problems += [f"field '{f}' is reserved" for f in _RESERVED_FIELDS & set(self.params.model_fields)]
        problems += [
            f"field '{name}' has an alias; flags, API keywords and --describe use the field name"
            for name, info in self.params.model_fields.items()
            if info.alias is not None or info.validation_alias is not None
        ]
        problems += self.support.problems(self.params)
        if problems:
            raise ValueError(f"Invalid recipe '{self.name}': " + "; ".join(problems))

    def describe(self) -> dict[str, Any]:
        """Machine-readable description served by ``--describe`` and ``api.describe()``."""
        return {
            "name": self.name,
            "summary": self.summary,
            "params_schema": self.params.model_json_schema(),
            "support_matrix": self.support.rows,
            "examples": list(self.examples),
            "validated_on": list(self.validated_on),
        }
