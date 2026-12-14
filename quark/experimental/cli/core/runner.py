#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Run a recipe in-process or in its venv, with one contract for both (QUARK-681 D5, D13).

Host and child exchange files in a run directory instead of re-parsing argv:

* ``params.json`` — the validated ``Params``, written by the host;
* ``result.json`` — a :py:class:`RunResult`, written by :py:func:`execute`;
* ``events.jsonl`` / ``error.log`` — progress events and the traceback of a failure.

:py:func:`execute` is the single place that calls ``Recipe.run``: :py:class:`InProcessRunner`
calls it directly and the child process (``python -P -m quark.experimental.cli.core.child``;
``-P`` keeps the working directory off ``sys.path``, so a Quark checkout there never shadows
the venv's amd-quark) calls it inside the venv, so both modes behave the same. Exit codes form a closed set:
0 ok, 1-4 framework errors, 5 recipe failure, 130 interrupted. What a recipe prints goes where
its :py:class:`~quark.experimental.cli.core.output.RunOutput` says.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from quark.experimental.cli.core.errors import (
    EXIT_INTERRUPTED,
    QuarkCLIError,
    RecipeRunError,
    UnsupportedError,
    ValidationError,
    error_from_dict,
)
from quark.experimental.cli.core.host import HOST_PYTHON_VARS, Host
from quark.experimental.cli.core.output import RunOutput
from quark.experimental.cli.core.params import Params
from quark.experimental.cli.core.recipe import Recipe, RunContext
from quark.experimental.cli.core.registry import LoadedRecipe, mount_package

CHILD_MODULE = "quark.experimental.cli.core.child"
PROTOCOL = "1"
"""The version of the host/recipe-process contract (``core/child.py``)
this quark-cli speaks; a change that an older child would misread raises it."""
PROTOCOL_VAR = "QUARK_CLI_PROTOCOL"


@dataclass(frozen=True)
class RunResult:
    """How a run ended: what ``api.run()`` returns, ``result.json`` in the run directory holds, and
    ``quark-cli`` prints (``--format json``: under ``data``). A failed recipe is a result, not an
    exception; :py:meth:`raise_for_status` raises it.

    >>> import tempfile
    >>> from pathlib import Path
    >>> from quark.experimental.cli.core.support_matrix import SupportMatrix
    >>> def run(params, ctx):
    ...     ctx.metric("answer", 42)
    >>> recipe = Recipe(name="answer", summary="", params=Params, support=SupportMatrix([{}]), run=run)
    >>> result = InProcessRunner().run(LoadedRecipe("demo", recipe, "demo", Path(".")), Params(), Path(tempfile.mkdtemp()))
    >>> result.status, result.exit_code, dict(result.metrics)
    ('succeeded', 0, {'answer': 42.0})
    >>> import json
    >>> json.loads((result.run_dir / "result.json").read_text())["status"]
    'succeeded'
    """

    status: Literal["succeeded", "failed", "interrupted"]
    """``succeeded``, ``failed`` (the recipe raised) or ``interrupted`` (Ctrl-C)."""
    exit_code: int
    """0 on success; 2 or 3 when the recipe refused the request; 5 for any other failure; 130 when
    interrupted."""
    run_dir: Path
    """The run's directory: ``plan.json`` (the plan ``api.run()`` ran), ``result.json``,
    ``events.jsonl``; ``params.json`` when the recipe ran in a child process; ``output.log`` when
    ``api.run(output="log")``, the API's default; ``error.log`` when the recipe raised an
    unexpected exception."""
    duration_s: float = 0.0
    """Seconds the recipe ran, environment preparation excluded."""
    artifacts: Mapping[str, str] = field(default_factory=dict)
    """What the recipe produced, name to path (``{"model": "/out/llama-fp8"}``)."""
    metrics: Mapping[str, float] = field(default_factory=dict)
    """What the recipe measured (``{"perplexity": 8.81}``)."""
    error: Mapping[str, Any] | None = None
    """For a failure: ``type``, ``exit_code``, ``message`` and details (``log``, the traceback file)."""

    @property
    def ok(self) -> bool:
        return self.status == "succeeded"

    def raise_for_status(self) -> None:
        """Raise the error the recipe failed with (``RecipeRunError`` for unexpected failures)."""
        if self.error is not None:
            raise error_from_dict(dict(self.error))
        if not self.ok:
            raise RecipeRunError(f"Recipe {self.status} with exit code {self.exit_code}.", run_dir=str(self.run_dir))

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form (``duration_s`` rounded to milliseconds)."""
        return {
            "status": self.status,
            "exit_code": self.exit_code,
            "run_dir": str(self.run_dir),
            "duration_s": round(self.duration_s, 3),
            "artifacts": dict(self.artifacts),
            "metrics": dict(self.metrics),
            "error": dict(self.error) if self.error is not None else None,
        }

    def write(self, path: Path) -> None:
        """``result.json``. Error details are whatever a recipe passed (paths, say): ``str`` them."""
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RunResult:
        """Read back what :py:meth:`to_dict` wrote (``result.json``)."""
        return cls(
            status=data["status"],
            exit_code=int(data["exit_code"]),
            run_dir=Path(data["run_dir"]),
            duration_s=float(data.get("duration_s", 0.0)),
            artifacts=dict(data.get("artifacts", {})),
            metrics=dict(data.get("metrics", {})),
            error=data.get("error"),
        )


def execute(recipe: Recipe[Any], params: Params, run_dir: Path) -> RunResult:
    """Call ``recipe.run`` and capture the outcome as a :py:class:`RunResult` written to ``result.json``."""
    run_dir.mkdir(parents=True, exist_ok=True)
    ctx = RunContext(run_dir)
    start = time.monotonic()
    error: dict[str, Any] | None = None
    try:
        produced = ctx.merge(recipe.run(params, ctx))
        status: Literal["succeeded", "failed", "interrupted"] = "succeeded"
        exit_code = 0
    except (ValidationError, UnsupportedError, RecipeRunError) as e:
        produced, status, exit_code, error = ctx.merge(None), "failed", e.exit_code, e.to_dict()
    except QuarkCLIError as e:
        # A run ends with 0, 2, 3, 5 or 130: never a code that reads as "approve the install" (4)
        # or that a caller could mistake for a framework failure.
        failure = RecipeRunError(e.user_message, **{**e.details, "raised": type(e).__name__})
        produced, status, exit_code, error = ctx.merge(None), "failed", failure.exit_code, failure.to_dict()
    except KeyboardInterrupt:
        produced, status, exit_code = ctx.merge(None), "interrupted", EXIT_INTERRUPTED
    except Exception as e:  # noqa: BLE001 - every recipe failure becomes a structured result
        (run_dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        failure = RecipeRunError(f"{type(e).__name__}: {e}", log=str(run_dir / "error.log"))
        produced, status, exit_code, error = ctx.merge(None), "failed", failure.exit_code, failure.to_dict()
    result = RunResult(
        status=status,
        exit_code=exit_code,
        run_dir=run_dir,
        duration_s=time.monotonic() - start,
        artifacts=produced.artifacts,
        metrics=produced.metrics,
        error=error,
    )
    result.write(run_dir / "result.json")
    return result


class Runner(ABC):
    """Runs a loaded recipe with validated parameters in a run directory. ``api.run()`` picks the
    runner from the plan's environment: :py:class:`InProcessRunner` or :py:class:`SubprocessRunner`."""

    @abstractmethod
    def run(self, loaded: LoadedRecipe, params: Params, run_dir: Path) -> RunResult:
        """Run the recipe; a failure of the recipe is returned in the result, not raised."""


class InProcessRunner(Runner):
    """Runs the recipe in this interpreter (``--no-venv``, ``environment="current"``): no process,
    so a notebook keeps its objects and a debugger stops in the recipe."""

    def __init__(self, output: RunOutput | None = None) -> None:
        self.output = output or RunOutput()

    def run(self, loaded: LoadedRecipe, params: Params, run_dir: Path) -> RunResult:
        if loaded.mount is not None:  # mounted when loaded; mount again if the package was removed since
            mount_package(*loaded.mount)
        with self.output.redirect():
            return execute(loaded.recipe, params, run_dir)


class SubprocessRunner(Runner):
    """Runs the recipe with another interpreter, a venv's (managed or ``--venv PATH``): the child
    process imports the recipe there, reads ``params.json`` and writes ``result.json``."""

    def __init__(self, python: Path, output: RunOutput | None = None) -> None:
        self.python = python
        self.output = output or RunOutput()

    def environ(self, import_root: Path | None = None) -> dict[str, str]:
        """The recipe process's environment: as if its venv were activated, so tools the venv
        installs (``ninja``, which torch needs to compile Quark's kernels) are found on ``PATH``,
        and UTF-8 files and output on every OS. The host's ``PYTHONPATH`` and ``PYTHONHOME`` are
        dropped so the venv's locked packages are the ones imported; a recipe from outside Quark
        gets the one directory its package is imported from (``import_root``)."""
        scripts = str(self.python.parent)
        environ = {k: v for k, v in os.environ.items() if k not in HOST_PYTHON_VARS}
        if import_root is not None:
            environ["PYTHONPATH"] = str(import_root)
        return {
            "PYTHONUTF8": "1",
            **environ,
            "PATH": os.pathsep.join(p for p in (scripts, os.environ.get("PATH", "")) if p),
            "VIRTUAL_ENV": str(self.python.parent.parent),
        }

    def run(self, loaded: LoadedRecipe, params: Params, run_dir: Path) -> RunResult:
        run_dir.mkdir(parents=True, exist_ok=True)
        params_file = run_dir / "params.json"
        params_file.write_text(params.model_dump_json(indent=2) + "\n", encoding="utf-8")
        result_file = run_dir / "result.json"
        result_file.unlink(missing_ok=True)
        start = time.monotonic()
        mount = [loaded.mount[0], str(loaded.mount[1])] if loaded.mount else []
        command = [str(self.python), "-P", "-m", CHILD_MODULE, loaded.module_name, str(params_file), str(result_file)]
        try:
            code: int | None = subprocess.run(
                [*command, *mount],
                env={**self.environ(loaded.import_root), **self.output.environ(), PROTOCOL_VAR: PROTOCOL},
                **self.output.streams(),
            ).returncode
        except KeyboardInterrupt:  # Ctrl-C reaches both processes; subprocess has stopped the child
            code = None
        if result_file.is_file():
            return RunResult.from_dict(json.loads(result_file.read_text(encoding="utf-8")))
        interrupted = code is None or code in Host.current().interrupted_exit_codes
        ended = "was interrupted" if code is None else f"exited with code {code}"
        failure = RecipeRunError(f"The recipe process {ended} before writing a result.")
        result = RunResult(
            status="interrupted" if interrupted else "failed",
            exit_code=EXIT_INTERRUPTED if interrupted else failure.exit_code,
            run_dir=run_dir,
            duration_s=time.monotonic() - start,
            error=failure.to_dict(),
        )
        result.write(result_file)  # the run record says how it ended even when the child could not
        return result
