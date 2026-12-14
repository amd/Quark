# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How a user types quark-eval's commands, and how a host project ships it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class Mount:
    """How a host project ships quark-eval, by the name the package has there.

    Args:
        command: What a user types to reach quark-eval there.
        experimental: Whether the host ships it as an experimental feature: then importing the package raises an
            ``ExperimentalWarning`` and the command line's help says so. The standalone package is not.
    """

    command: str
    experimental: bool = False


# The hosts' mounts, by the package name. Quark ships quark-eval to the public as an experimental feature.
_HOSTED = {"quark.experimental.eval": Mount("quark-cli eval", experimental=True)}
_MOUNT = _HOSTED.get(__package__ or "")


class Command:
    """The command a user types to reach quark-eval, so each message that tells them to run one says it the
    way they have it.

    Standalone it is ``quark-eval``; mounted in Quark (``quark.experimental.eval``) it is ``quark-cli eval``, so the
    Python API says it right too. A host that reaches quark-eval another way sets :py:attr:`name` at any time: every
    message, and the help of the CLI, read it when they are made."""

    name: ClassVar[str] = _MOUNT.command if _MOUNT else "quark-eval"
    experimental: ClassVar[bool] = bool(_MOUNT and _MOUNT.experimental)
    """Whether the package is mounted by a host that ships it as an experimental feature."""

    @classmethod
    def of(cls, rest: str) -> str:
        """The command line that continues the name with ``rest``: ``Command.of("envs clean")``."""
        return f"{cls.name} {rest}"
