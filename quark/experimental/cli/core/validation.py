#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Reusable field types for recipe ``Params`` and the argparse error bridge (QUARK-681 D12).

Validation lives on the ``Params`` model, not in argparse ``type=`` callbacks, so the
CLI and the Python API apply exactly the same checks. Use these annotated types as
field annotations, e.g. ``output_dir: OutputDir``.

>>> from quark.experimental.cli.core.params import Params, parse_params
>>> class Calib(Params):
...     num_calib_data: PositiveInt = 512
>>> parse_params(Calib, {"num_calib_data": 0})
Traceback (most recent call last):
...
quark.experimental.cli.core.errors.ValidationError: Invalid arguments:
  --num-calib-data (num_calib_data): Input should be greater than 0
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from typing import Annotated, NoReturn

from pydantic import AfterValidator, Field

from quark.experimental.cli.core.errors import ValidationError


def _existing_dir(path: Path) -> Path:
    if not path.is_dir():
        raise ValueError(f"not an existing directory: {path}")
    return path


def _existing_file(path: Path) -> Path:
    if not path.is_file():
        raise ValueError(f"not an existing file: {path}")
    return path


def _output_dir(path: Path) -> Path:
    if path.exists() or path.is_symlink():  # a dangling link is not a place to create a directory
        if not path.is_dir():
            raise ValueError(f"not a directory: {path}")
        if not os.access(path, os.W_OK):
            raise ValueError(f"directory is not writable: {path}")
        return path
    parent = next((p for p in path.absolute().parents if p.exists() or p.is_symlink()), None)
    if parent is None or not parent.is_dir() or not os.access(parent, os.W_OK):
        raise ValueError(f"cannot create directory: {path}")
    return path


ExistingDir = Annotated[Path, AfterValidator(_existing_dir)]
"""A directory that must already exist (e.g. a local model or dataset directory)."""

ExistingFile = Annotated[Path, AfterValidator(_existing_file)]
"""A file that must already exist (e.g. a JSON template)."""

OutputDir = Annotated[Path, AfterValidator(_output_dir)]
"""An output directory: created later if missing, otherwise must be writable."""

PositiveInt = Annotated[int, Field(gt=0)]
"""A strictly positive integer (e.g. ``num_calib_data``)."""


class QuarkArgumentParser(argparse.ArgumentParser):
    """argparse parser whose usage errors raise :py:class:`ValidationError` instead of exiting.

    The CLI's error funnel then prints one line and exits 2, and ``--format json`` can
    render the same error as JSON. ``quark-cli``'s top-level parser is one, so the parsers of
    every subcommand and recipe created through ``add_subparsers`` are too.

    >>> parser = QuarkArgumentParser(prog="quark-cli demo")
    >>> _ = parser.add_argument("--mode", choices=["lower", "upper"])
    >>> parser.parse_args(["--mode", "shouty"])  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    quark.experimental.cli.core.errors.ValidationError: quark-cli demo: argument --mode: invalid choice: 'shouty' ...
    Run 'quark-cli demo --help' for usage.
    """

    def error(self, message: str) -> NoReturn:
        hint = ""
        # The previous commands took several values comma-separated (--quant_algo awq,gptq).
        if listed := re.search(r"argument (--[\w-]+): invalid choice: '([^']*,[^']*)'", message):
            flag, values = listed.groups()
            hint = f"\nSeparate several values with spaces: {flag} {' '.join(v for v in values.split(',') if v)}"
        raise ValidationError(f"{self.prog}: {message}{hint}\nRun '{self.prog} --help' for usage.")
