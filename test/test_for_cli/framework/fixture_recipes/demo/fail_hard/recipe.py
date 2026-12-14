#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Test-only recipe whose process dies without writing a result (simulates a crash)."""

from __future__ import annotations

import os

from quark.experimental.cli.core.params import Params
from quark.experimental.cli.core.recipe import Recipe, RecipeResult, RunContext
from quark.experimental.cli.core.support_matrix import SupportMatrix


class NoParams(Params):
    pass


def run(params: NoParams, ctx: RunContext) -> RecipeResult:
    os._exit(9)


recipe = Recipe(
    name="fail-hard",
    summary="Crash (test fixture)",
    params=NoParams,
    support=SupportMatrix([{}]),
    run=run,
    extras=("fail-hard",),
)
