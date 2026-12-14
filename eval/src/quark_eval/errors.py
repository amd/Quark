# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What quark-eval raises and warns about.

Every error is a ``QuarkEvalError`` and also the built-in it replaces (``ConfigError`` is a
``ValueError``, ``UnknownBackendError`` a ``KeyError``, …), so code that catches the built-in
keeps working. The CLI turns any ``QuarkEvalError`` into ``Error: <message>`` and exit code 1.
Warnings go through the ``warnings`` module under ``QuarkEvalWarning``, so they can be
filtered or turned into errors (``-W error::<package>.UnvalidatedArgsWarning``, where ``<package>`` is
``quark_eval``, or the name the package is mounted as).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from pydantic import ValidationError

if TYPE_CHECKING:
    from .result import BackendRun


class QuarkEvalError(Exception):
    """Base of every error quark-eval raises."""


class ConfigError(QuarkEvalError, ValueError):
    """A request that does not load or validate: the schema, services, a workload's ``args``
    or ``extra_args``, a backend's own checks, an override path."""

    @classmethod
    def from_validation(cls, exc: ValidationError) -> ConfigError:
        """Pydantic's report, but just the message for a check of the request as a whole."""
        errors = exc.errors()
        if errors and all(not e["loc"] and e["type"] == "value_error" for e in errors):
            return cls("\n".join(str(e["msg"]).removeprefix("Value error, ") for e in errors))
        return cls(str(exc))


class UnknownBackendError(QuarkEvalError, KeyError):
    """A backend name that no installed backend or loaded plugin provides."""

    def __str__(self) -> str:  # KeyError would quote the message
        return str(self.args[0]) if self.args else ""


class PluginError(QuarkEvalError, ImportError):
    """A backend plugin (``module:Class``) or an installed backend that does not load."""


class UnsupportedError(QuarkEvalError, NotImplementedError):
    """A valid request that quark-eval cannot run yet, such as launching a model server."""


class EnvironmentBuildError(QuarkEvalError, RuntimeError):
    """A backend's virtualenv could not be built, or the interpreter that replaces it cannot run it."""


class InterpreterOverrideError(EnvironmentBuildError):
    """An interpreter a ``QUARK_EVAL_<NAME>_PYTHON`` override names cannot run what it is for:
    it does not exist, is not an executable Python 3 or lacks the evaluator's package."""


class ServerStartError(QuarkEvalError, RuntimeError):
    """A model server quark-eval launches could not be prepared or did not start. Preparing it
    (building its engine's venv, pulling its image) fails before any server starts; starting it
    fails when its port was taken, it exited before it was ready, or it was not ready in time (the
    message names its log). Nothing ran, and every server already started was stopped. The run
    writes no ``quark_eval_result.yaml`` then; its effective-config snapshot and the server logs
    stay."""


class PinError(QuarkEvalError, ValueError):
    """A backend's declaration of how its layers are pinned breaks the contract: it does not
    declare ``layers``, returns pins for other layers, or declares a ``lock``, ``ref`` or
    ``digest`` pin and returns no value for it. In a run, the last one fails its workload."""


class BackendRunError(QuarkEvalError):
    """One or more workloads failed (``QuarkResult.raise_for_failures``); ``runs`` holds them."""

    def __init__(self, runs: Sequence[BackendRun]) -> None:
        self.runs = list(runs)
        lines = [f"{run.id or run.backend.get('name')}: {run.error}" for run in self.runs]
        super().__init__(f"{len(self.runs)} workload(s) failed:\n" + "\n".join(lines))


class QuarkEvalWarning(UserWarning):
    """Base of every warning quark-eval issues."""


class UnvalidatedArgsWarning(QuarkEvalWarning):
    """A workload's ``extra_args`` reach the backend unchecked."""


class UnmanagedInterpreterWarning(QuarkEvalWarning):
    """A backend runs outside its pinned venv (a ``QUARK_EVAL_<BACKEND>_PYTHON`` override, or an
    adapter's own interpreter), so the run may not be reproducible."""


class EvaluatorMismatchWarning(QuarkEvalWarning):
    """A backend runs in an interpreter other than its managed venv, whose evaluator is not the
    version its ``args`` were checked against: an option they take or refuse may be missing or
    named differently there."""


class InterpreterChangedWarning(QuarkEvalWarning):
    """A re-run of a snapshot runs a backend in another interpreter than the snapshot's run did
    (its ``_interpreters``), so the commands, and maybe the packages, are not the same."""


class ServerWarning(QuarkEvalWarning):
    """Something about a model server quark-eval launched that did not stop the run: the GPU
    device groups could not be read in its image, it could not be stopped or removed, or it
    listens beyond loopback without an API key."""


class OverrideReplacedWarning(QuarkEvalWarning):
    """A request sets one field twice: a later override replaces what an earlier one, or a field
    of the one-backend form, set (``-O x=a -O x=b``; ``--output-dir`` and ``-O output_dir``;
    ``--tasks`` and ``-O workloads.0.tasks``). The later one wins; this says which it replaced."""


class OutputDirInUseWarning(QuarkEvalWarning):
    """The run's ``output_dir`` already holds files; the run replaces the ones it writes too."""
