#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Entry point executed inside a recipe venv by :py:class:`~quark.experimental.cli.core.runner.SubprocessRunner`.

``python -m quark.experimental.cli.core.child <recipe module> <params.json> <result.json> [<package> <dir>]``

It reads the already-validated parameters (no argv re-parsing, so host and child cannot
disagree), runs the recipe through the same :py:func:`execute` as the in-process runner and
exits with the result's exit code. A recipe imported from a directory that is not a Python
package (a skill's command) names the package to mount that directory as first.

This command line, ``params.json`` and ``result.json`` are a contract between two Quark versions:
a frozen recipe's venv holds the Quark it pins, so a newer quark-cli runs this module of an older
Quark. The host says which version of the contract it speaks in ``QUARK_CLI_PROTOCOL``, and the
child refuses one it does not know, with a result that says so, instead of misreading it.
"""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

from quark.experimental.cli.core.errors import EnvironmentBuildError
from quark.experimental.cli.core.recipe import Recipe
from quark.experimental.cli.core.registry import mount_package
from quark.experimental.cli.core.runner import PROTOCOL, PROTOCOL_VAR, RunResult, execute


def main(argv: list[str] | None = None) -> int:
    module_name, params_file, result_file, *mount = argv if argv is not None else sys.argv[1:]
    spoken = os.environ.get(PROTOCOL_VAR, PROTOCOL)
    if spoken != PROTOCOL:
        error = EnvironmentBuildError(
            f"This quark-cli speaks version {spoken} of the recipe-process contract, and the Quark in the "
            f"recipe's environment knows version {PROTOCOL} only. Use a quark-cli that supports it.",
            protocol=spoken,
            supported=PROTOCOL,
        )
        RunResult(
            status="failed", exit_code=error.exit_code, run_dir=Path(result_file).parent, error=error.to_dict()
        ).write(Path(result_file))
        return error.exit_code
    if mount:
        package, directory = mount
        mount_package(package, Path(directory))
    recipe = getattr(importlib.import_module(module_name), "recipe", None)
    if not isinstance(recipe, Recipe):
        raise TypeError(f"{module_name}.recipe is not a Recipe")
    params = recipe.params.model_validate_json(Path(params_file).read_text(encoding="utf-8"))
    return execute(recipe, params, Path(result_file).parent).exit_code


if __name__ == "__main__":
    sys.exit(main())
