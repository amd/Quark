#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""The ``skill`` subcommand: the commands Quark's agent skills ship (QUARK-681, Pattern B).

A skill adds one by holding ``cli/<command>/recipe.py`` in its own directory, run as
``quark-cli skill <skill-name>-<command>``; its recipes are not in this package, so it has no
recipe folders here. The default registry's ``SkillSource`` finds them, so
the Python API (``api.recipes("skill")``) sees them too.
"""

from __future__ import annotations

from quark.experimental.cli.core.recipe_command import RecipeCommand
from quark.experimental.cli.core.registry import SKILL_SUBCOMMAND


class SkillCommand(RecipeCommand):
    """``quark-cli skill <skill-name>-<command> ...``: run a helper that a Quark agent skill ships, with the
    same typed flags, ``--format json``, exit codes and environments as any recipe."""

    name = SKILL_SUBCOMMAND
    help = "Run the commands that Quark's agent skills ship"
