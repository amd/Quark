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

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError
from pydantic_core import ErrorDetails

if TYPE_CHECKING:
    from .result import BackendRun


class QuarkEvalError(Exception):
    """Base of every error quark-eval raises."""


@dataclass(frozen=True)
class FieldError:
    """One field of a request that does not validate, as a :py:class:`ConfigError` lists it.

    ``path`` is where the field is, written as in the config and in ``-O``:
    ``services.main.runtime.env.X``, ``workloads[0].args.model``. It never holds a name pydantic
    gives the member of a union it tried (``subprocess``, ``constrained-int``), which the config
    does not have. ``message`` says what is wrong; ``types`` are pydantic's error types behind it
    (``string_type``, ``missing``, …), one per member of a union that refused the value.
    ``set_by`` is the override that set the field, as it is shown (an ``-O`` as typed with its
    secrets masked, ``override '<path>'`` from Python), or the one-backend form's flag (``--tasks``);
    None when the value came from the config.
    The value itself is not kept: it may be a secret."""

    path: str
    message: str
    types: tuple[str, ...] = ()
    set_by: str | None = None

    def __str__(self) -> str:
        return f"{self.path}: {self.message}" if self.path else self.message

    @classmethod
    def of(
        cls,
        exc: ValidationError,
        data: Any,
        *,
        under: str = "",
        describe: Callable[[ErrorDetails], str] | None = None,
        set_by: Callable[[str], str | None] | None = None,
    ) -> list[FieldError]:
        """``exc``'s errors, one per field, in the order pydantic reports them. ``data`` is what
        was validated, at the path ``under``: a step of an error's location that ``data`` does not
        have is the name of a union member, and is left out. A value that no member of a union
        takes fails once per member, so its messages are joined into one. ``describe`` words an
        error (the default: pydantic's message); ``set_by`` says what set a field, given its path."""
        found: dict[str, list[ErrorDetails]] = {}
        for error in exc.errors():
            found.setdefault(cls._join(under, cls._written(error, data)), []).append(error)
        word = describe or cls.message_of
        return [
            cls(
                path,
                cls._joined([word(e) for e in errors]),
                tuple(dict.fromkeys(e["type"] for e in errors)),
                set_by(path) if set_by else None,
            )
            for path, errors in found.items()
        ]

    @staticmethod
    def message_of(error: ErrorDetails) -> str:
        """Pydantic's message, without the ``Value error,`` a validator's own error gets."""
        return str(error["msg"]).removeprefix("Value error, ")

    @staticmethod
    def _join(path: str, steps: Iterable[str | int]) -> str:
        """``steps`` below ``path``: a key after a dot, a list index in brackets
        (``workloads[0].runtime.env``)."""
        written = path
        for step in steps:
            written += f"[{step}]" if isinstance(step, int) else f".{step}"
        return written.lstrip(".")

    @staticmethod
    def _written(error: ErrorDetails, data: Any) -> list[str | int]:
        """The steps of ``error``'s location that ``data`` has. A required field that is missing
        is not in ``data`` either: the last step of a ``missing`` error is kept."""
        loc, node, steps = error["loc"], data, []
        for n, step in enumerate(loc):
            in_data = (isinstance(node, Mapping) and step in node) or (
                isinstance(node, list) and isinstance(step, int) and 0 <= step < len(node)
            )
            if in_data:
                node = node[step]
            elif not (error["type"] == "missing" and n == len(loc) - 1):
                continue  # pydantic's name for a member of a union
            steps.append(step)
        return steps

    @staticmethod
    def _joined(messages: list[str]) -> str:
        unique = list(dict.fromkeys(messages))
        prefix = "Input should be "
        if len(unique) > 1 and all(m.startswith(prefix) for m in unique):
            return prefix + " or ".join(m.removeprefix(prefix) for m in unique)
        return "; ".join(unique)


class ConfigError(QuarkEvalError, ValueError):
    """A request that does not load or validate: the schema, services, a workload's ``args``
    or ``extra_args``, a backend's own checks, an override path. ``errors`` lists the fields at
    fault when a schema refused them (see :py:class:`FieldError`); it is empty otherwise."""

    def __init__(self, message: str = "", errors: Iterable[FieldError] = ()) -> None:
        super().__init__(message)
        self.errors = tuple(errors)

    @classmethod
    def of(cls, errors: Sequence[FieldError], *, header: str, whole: str = "") -> ConfigError:
        """An error listing ``errors``, ``<path>: <message>`` one per line under ``header``.
        An error at ``whole`` (the part checked, as a whole) is its message alone; when every
        error is one, the message is those messages, with no header."""
        lines = [error.message if error.path == whole else str(error) for error in errors]
        if all(error.path == whole for error in errors):
            return cls("\n".join(lines), errors)
        return cls("\n".join([header, *(f"  {line}" for line in lines)]), errors)

    def located(self, path: str, set_by: Callable[[str], str | None]) -> ConfigError:
        """This error, about a part of a request checked on its own (a workload, by its
        backend), with each field's ``path`` from the top of the request (the part is at ``path``)
        and the override that set it (``set_by``, given that path). The message is unchanged."""
        located = []
        for error in self.errors:
            full = f"{path}.{error.path}" if error.path else path
            located.append(replace(error, path=full, set_by=set_by(full)))
        return ConfigError(str(self), located)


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


class InstallNotAcceptedError(QuarkEvalError):
    """A run would install backends (or an engine it launches a server with) that are not installed
    yet, and nobody accepted it: no evaluator comes with quark-eval, so it installs one only with
    the user's consent (``Evaluator(accept_backend_install=True)``,
    ``QUARK_EVAL_ACCEPT_BACKEND_INSTALL=1``, the CLI's ``--accept-backend-install`` or its prompt).
    Raised before anything runs; ``names`` are what the run would install."""

    def __init__(self, message: str, names: Iterable[str] = ()) -> None:
        super().__init__(message)
        self.names = tuple(names)


class InterpreterOverrideError(EnvironmentBuildError):
    """An interpreter a ``QUARK_EVAL_<NAME>_PYTHON`` override names cannot run what it is for:
    it does not exist, is not an executable Python 3 or lacks the evaluator's package."""


class ServerStartError(QuarkEvalError, RuntimeError):
    """A model server quark-eval launches could not be prepared (building its engine's venv,
    pulling its image) or did not start (its port was taken, it exited before it was ready, or it
    was not ready in time; the message names its log). Raised by ``LaunchedServers`` used on its
    own, after stopping every server already started. A run raises none: it records the server's
    workloads as failed runs, runs the others and writes its result (QUARK-1735)."""


class PinError(QuarkEvalError, ValueError):
    """A backend's declaration of how its layers are pinned breaks the contract: it does not
    declare ``layers``, returns pins for other layers, or declares a ``lock``, ``ref`` or
    ``digest`` pin and returns no value for it. In a run, the last one fails its workload."""


class BackendRunError(QuarkEvalError):
    """One or more workloads failed or were interrupted (``QuarkResult.raise_for_failures``);
    ``runs`` holds them, and the message says which is which."""

    def __init__(self, runs: Sequence[BackendRun]) -> None:
        self.runs = list(runs)
        lines = [
            f"{run.id or run.backend.get('name')}{'' if run.status == 'failed' else f' ({run.status})'}: {run.error}"
            for run in self.runs
        ]
        others = sum(run.status != "failed" for run in self.runs)
        failed = len(self.runs) - others
        if not others:
            counts = f"{failed} workload(s) failed"
        elif not failed:
            counts = f"{others} workload(s) interrupted"
        else:
            counts = f"{failed} workload(s) failed, {others} interrupted"
        super().__init__(f"{counts}:\n" + "\n".join(lines))


class QuarkEvalWarning(UserWarning):
    """Base of every warning quark-eval issues."""


class ExperimentalWarning(QuarkEvalWarning):
    """The package is mounted by a host that ships it as an experimental feature (Quark:
    ``quark.experimental.eval``): raised once, when it is imported, as ``pydantic.experimental`` does. The
    standalone package raises none."""

    @classmethod
    def of(cls, package: str, command: str) -> ExperimentalWarning:
        """The warning for ``package``, reached by ``command``."""
        return cls(
            f"{package} is an experimental feature: its Python API, command line ({command}), configuration and "
            'result formats may change or be removed at any time, without notice. It is provided "as is", without '
            "warranty of any kind, and you use it at your own risk."
        )


class UnvalidatedArgsWarning(QuarkEvalWarning):
    """A workload's ``extra_args`` reach the backend unchecked."""


class UnmanagedInterpreterWarning(QuarkEvalWarning):
    """A backend runs outside its pinned venv (a ``QUARK_EVAL_<BACKEND>_PYTHON`` override, or an
    adapter's own interpreter), so the run may not be reproducible."""


class ImageEnvironmentWarning(UnmanagedInterpreterWarning):
    """A backend runs in a container with the image's own Python and packages
    (``workloads[].runtime: {kind: docker, environment: image}``), not its pinned venv: the run
    records the image's digest and what it has installed, but what the image holds is not what
    quark-eval's lock pins."""


class BackendInstallWarning(QuarkEvalWarning):
    """quark-eval is installing a backend (or an engine it launches a server with) and its
    dependencies into a managed venv, which is not built yet: a run the user accepted the install
    for (:py:class:`InstallNotAcceptedError`), or ``quark-eval envs build``."""


class ReducedBuildWarning(QuarkEvalWarning):
    """A backend's venv is built without an optional extra of its lock, because the index the extra's packages come
    from does not answer from this machine (lm-eval's ``hip-ep``, only on AMD's own index): what the extra would let
    it run, it refuses before any work; everything else runs as usual."""


class EvaluatorMismatchWarning(QuarkEvalWarning):
    """A backend runs in an interpreter other than its managed venv, whose evaluator is not the
    version its ``args`` were checked against: an option they take or refuse may be missing or
    named differently there."""


class InterpreterChangedWarning(QuarkEvalWarning):
    """A re-run of a snapshot runs a backend in another interpreter than the snapshot's run did
    (its ``_interpreters``), so the commands, and maybe the packages, are not the same."""


class EnvironmentChangedWarning(QuarkEvalWarning):
    """A re-run of a snapshot has an environment variable that changes results (one its components
    declare, or the config's ``compare_env``) set differently from the snapshot's run: one added,
    removed or changed, so two runs of the same snapshot can differ with nothing else saying why. The
    message names each, with the old and new value (``set`` and ``unset`` for a secret)."""


class ServerWarning(QuarkEvalWarning):
    """Something about a model server quark-eval launched that did not stop the run: the GPU
    device groups could not be read in its image, it could not be stopped or removed, it listens
    beyond loopback without an API key, or it stopped answering for a while during a workload and
    answered again (the workload's score stands; its requests may have failed and been retried).
    Also what was done about a server or a backend's container a quark-eval process that is gone
    left running."""


class OverrideReplacedWarning(QuarkEvalWarning):
    """A request sets one field twice: a later override replaces what an earlier one, or a field
    of the one-backend form, set (``-O x=a -O x=b``; ``--output-dir`` and ``-O output_dir``;
    ``--tasks`` and ``-O workloads.0.tasks``), or a service's ``runtime.labels`` sets a label the
    run's ``containers.labels`` sets too. The later (or more local) one wins; this says which it
    replaced."""


class UnvalidatedDatasetWarning(QuarkEvalWarning):
    """A workload runs a dataset its backend was not validated for: the run goes ahead, but its
    score depends on that dataset's own scoring and may not compare with the benchmark's native
    harness (Harbor's adapters of benchmarks other than Terminal-Bench)."""


class PartialResultWarning(QuarkEvalWarning):
    """A backend's result stands for less than the workload asked, or assumes something it could not
    read: trials that failed on the host before a reward (Harbor counts them as 0), trials whose
    verifier's own grader crashed (Pier counts their reward of -1 in its mean), or a dataset whose task
    count could not be read, so ``n_samples.original`` is the number that ran."""


class OutputDirInUseWarning(QuarkEvalWarning):
    """The run's ``output_dir`` already holds files; the run replaces the ones it writes too."""


class FreshUnusedWarning(QuarkEvalWarning):
    """``--fresh`` (``fresh=True``) where no workload has finished yet: every workload runs anyway,
    so it changes nothing."""


class MovedOutputDirWarning(QuarkEvalWarning):
    """Workloads that finished in another ``output_dir`` (since moved or copied here) are reused:
    the paths their runs record point to where they ran."""
