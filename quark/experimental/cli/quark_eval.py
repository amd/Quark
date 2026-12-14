#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""``quark-cli eval``: quark-eval's own command line (the ``quark.experimental.eval`` package, the ``eval/``
submodule), an experimental feature.

Everything after ``eval`` is handed to quark-eval unchanged, so ``quark-cli eval run -C run.yaml`` is what
``quark-eval run -C run.yaml`` is in the standalone repo. quark-eval's dependencies are the ``eval`` extra
(``pip install amd-quark[eval]``)."""

import argparse
import importlib
import sys
import warnings
from typing import ClassVar

from quark.experimental.cli.base_cli import BaseQuarkCLICommand

# What the extra installs and quark.experimental.eval imports at load time; a missing one is the user's to fix.
_EXTRA_MODULES = frozenset({"click", "pydantic", "yaml", "uv"})


class QuarkEval_CLI(BaseQuarkCLICommand):
    name: ClassVar[str] = "eval"
    # What a user types. quark-eval names it in its own messages and help: mounted as quark.experimental.eval, its
    # Command defaults to it, for the Python API as well as for this command line.
    command: ClassVar[str] = "quark-cli eval"
    help: ClassVar[str] = "Evaluate models on benchmarks with Quark Eval (experimental)"

    @staticmethod
    def register_subcommand(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("eval_args", nargs=argparse.REMAINDER, help="arguments for quark-eval; see `eval --help`")

    def run(self) -> None:
        try:
            # Imported by name: quark.experimental.eval exists only once setup.py has mapped it, so the source tree (and
            # mypy) has no such module. Its import warns that it is an experimental feature; recorded (the warning
            # filters still apply) to be shown below as quark-eval's console shows a warning, not as this line's.
            with warnings.catch_warnings(record=True) as raised:
                cli = importlib.import_module("quark.experimental.eval.cli").cli
        except ModuleNotFoundError as exc:
            if exc.name not in _EXTRA_MODULES:
                raise
            raise SystemExit(
                f"{self.command} needs {exc.name!r}, which the eval extra installs: pip install amd-quark[eval]"
            ) from exc
        for warning in raised:
            print(f"{self.command}: warning: {warning.message}", file=sys.stderr)
        cli.main(args=self.args.eval_args, prog_name=self.command)
