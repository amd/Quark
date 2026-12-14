#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Typed, user-facing errors and the closed set of exit codes (QUARK-681 D8).

Python callers of ``quark.experimental.cli.api`` catch these exceptions; the CLI maps
each class to its ``exit_code``. ``to_dict()`` is the JSON shape printed by
``--format json`` and stored in a run's ``result.json``, so agents never parse text.
No rich import here so the module stays importable without the ``[cli]`` extra.

Exit codes:

* 0: succeeded.
* 1: :py:class:`QuarkCLIError`, :py:class:`EnvironmentBuildError`, :py:class:`LockBusyError`: a framework or
  environment failure (uv missing, an install failed, a recipe that cannot be imported).
* 2: :py:class:`ValidationError`: a bad value or flag, an unknown recipe.
* 3: :py:class:`UnsupportedError`: not in the allowlist, or another model type.
* 4: :py:class:`ConfirmationRequired`: installing the environment needs approval (``--yes``).
* 5: :py:class:`RecipeRunError`: the recipe failed; the error is in the run's ``result.json``,
  with the traceback in ``error.log`` when the recipe raised an unexpected exception.
* 130: interrupted (Ctrl-C).

>>> error = UnsupportedError("Requested combination is not supported", near_matches=[{"algo": "awq"}])
>>> error.exit_code, error.to_dict()["type"]
(3, 'UnsupportedError')
>>> error_from_dict(error.to_dict()).near_matches
[{'algo': 'awq'}]
"""

from __future__ import annotations

from typing import Any, ClassVar

EXIT_OK = 0
EXIT_INTERRUPTED = 130


class QuarkCLIError(Exception):
    """Base for all user-facing errors. Generic failures use exit code 1.

    :param user_message: the one line the CLI prints.
    :param details: JSON-serializable facts for programs (``near_matches``, ``log``, ``holder``).
    """

    exit_code: ClassVar[int] = 1

    def __init__(self, user_message: str, **details: Any) -> None:
        super().__init__(user_message)
        self.user_message = user_message
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        """The error as JSON: ``type``, ``exit_code``, ``message`` and the details. Printed by
        ``--format json`` and stored in ``result.json``."""
        # The framework's own keys win over the details, so a detail cannot change the error's type or code.
        return {**self.details, "type": type(self).__name__, "exit_code": self.exit_code, "message": self.user_message}


class EnvironmentBuildError(QuarkCLIError):
    """Creating or installing the recipe environment failed (uv missing, resolution error, ...)."""


class ValidationError(QuarkCLIError):
    """Bad value or inconsistent arguments, including argparse errors."""

    exit_code: ClassVar[int] = 2


class UnsupportedError(QuarkCLIError):
    """The requested combination is not in the recipe's ``SupportMatrix``."""

    exit_code: ClassVar[int] = 3

    def __init__(self, user_message: str, near_matches: list[dict[str, Any]] | None = None) -> None:
        super().__init__(user_message, near_matches=near_matches or [])

    @property
    def near_matches(self) -> list[dict[str, Any]]:
        matches: list[dict[str, Any]] = self.details["near_matches"]
        return matches


class ConfirmationRequired(QuarkCLIError):
    """An environment must be built or changed and nobody approved it (no TTY, no ``--yes``)."""

    exit_code: ClassVar[int] = 4


class RecipeRunError(QuarkCLIError):
    """The recipe itself failed; details and the log path are in the run's ``result.json``."""

    exit_code: ClassVar[int] = 5


class LockBusyError(QuarkCLIError):
    """Another process holds a lock quark-cli needs (immediately with ``timeout=0``, or after the timeout)."""

    def __init__(self, user_message: str, holder: dict[str, Any] | None = None) -> None:
        super().__init__(user_message, holder=holder)


_BY_NAME: dict[str, type[QuarkCLIError]] = {
    cls.__name__: cls
    for cls in (
        QuarkCLIError,
        EnvironmentBuildError,
        ValidationError,
        UnsupportedError,
        ConfirmationRequired,
        RecipeRunError,
        LockBusyError,
    )
}


def error_from_dict(data: dict[str, Any]) -> QuarkCLIError:
    """Rebuild an error serialized by :py:meth:`QuarkCLIError.to_dict` (e.g. read from ``result.json``)."""
    cls = _BY_NAME.get(str(data.get("type")), RecipeRunError)
    details = {k: v for k, v in data.items() if k not in ("type", "exit_code", "message")}
    message = str(data.get("message", "recipe failed"))
    if cls is UnsupportedError:
        return UnsupportedError(message, near_matches=details.get("near_matches"))
    return cls(message, **details)
