#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Terminal interaction for humans; used only by the CLI layer, never by the API (QUARK-681 D8).

Without a TTY nothing is ever approved implicitly: :py:func:`confirm` returns False, so the
caller raises ``ConfirmationRequired`` (exit 4) instead of installing silently. Colour is
used only on a TTY and when ``NO_COLOR`` is unset. rich is imported lazily.
"""

from __future__ import annotations

import os
import sys


def interactive() -> bool:
    return bool(sys.stdin and sys.stdin.isatty() and sys.stderr.isatty())


def _color() -> bool:
    return sys.stderr.isatty() and "NO_COLOR" not in os.environ


def confirm(message: str, *, default: bool = False) -> bool:
    """Ask a y/N question on the terminal, on stderr like every prompt, so it is seen even when
    stdout is redirected. Enter means no: an install can download several GB. Returns False
    when there is no terminal to ask."""
    if not interactive():
        return False
    try:
        from rich.console import Console
        from rich.prompt import Confirm

        return bool(Confirm.ask(message, default=default, console=Console(stderr=True)))
    except ImportError:
        print(f"{message} {'[Y/n]' if default else '[y/N]'} ", end="", file=sys.stderr, flush=True)
        reply = input().strip().lower()
        return default if not reply else reply in ("y", "yes")


def echo_error(message: str) -> None:
    """Print a user-facing error to stderr (red with rich on a colour terminal)."""
    if _color():
        try:
            from rich.console import Console
            from rich.text import Text

            Console(stderr=True).print(Text(message, style="bold red"))
            return
        except ImportError:
            pass
    print(message, file=sys.stderr)
