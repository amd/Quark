# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How a user types quark-eval's commands."""

from __future__ import annotations

from typing import ClassVar

# What a user types to reach quark-eval when it is mounted in a host project, by the name the package has there.
_HOSTED = {"quark.eval": "quark-cli eval"}


class Command:
    """The command a user types to reach quark-eval, so each message that tells them to run one says it the
    way they have it.

    Standalone it is ``quark-eval``; mounted in Quark (``quark.eval``) it is ``quark-cli eval``, so the Python API
    says it right too. A host that reaches quark-eval another way sets :py:attr:`name` at any time: every message,
    and the help of the CLI, read it when they are made."""

    name: ClassVar[str] = _HOSTED.get(__package__ or "", "quark-eval")

    @classmethod
    def of(cls, rest: str) -> str:
        """The command line that continues the name with ``rest``: ``Command.of("envs clean")``."""
        return f"{cls.name} {rest}"
