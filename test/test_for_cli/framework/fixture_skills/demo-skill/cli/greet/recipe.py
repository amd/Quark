#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""``quark-cli skill demo-skill-greet``: a skill's command that calls the skill's own script."""

from __future__ import annotations

from pydantic import Field

from quark.experimental.cli.core.params import Params
from quark.experimental.cli.core.recipe import Recipe, RecipeResult, RunContext
from quark.experimental.cli.core.support_matrix import SupportMatrix


class GreetParams(Params):
    name: str = Field(description="who to greet")


def run(params: GreetParams, ctx: RunContext) -> RecipeResult:
    from ...scripts.greet import greet

    greeting = greet(params.name)
    (ctx.run_dir / "greeting.txt").write_text(greeting, encoding="utf-8")
    ctx.artifact("greeting", ctx.run_dir / "greeting.txt")
    return RecipeResult(metrics={"length": len(greeting)})


recipe = Recipe(
    name="demo-skill-greet",
    summary="Greet someone with the skill's own script (test fixture)",
    params=GreetParams,
    support=SupportMatrix([{}]),
    run=run,
)
