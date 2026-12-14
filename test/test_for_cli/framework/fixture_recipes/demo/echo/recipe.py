#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Test-only recipe: echoes a message; used by the quark-cli framework tests."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from quark.experimental.cli.core.errors import ValidationError
from quark.experimental.cli.core.params import Params
from quark.experimental.cli.core.recipe import Recipe, RecipeResult, RunContext
from quark.experimental.cli.core.support_matrix import SupportMatrix
from quark.experimental.cli.core.validation import OutputDir, PositiveInt


class EchoParams(Params):
    message: str = Field(description="text to echo")
    times: PositiveInt = Field(default=1, description="how many times")
    mode: Literal["lower", "upper"] = Field(default="lower", description="letter case")
    shout: bool = Field(default=False, description="add an exclamation mark")
    output_dir: OutputDir | None = Field(default=None, description="where to write echo.txt")


def run(params: EchoParams, ctx: RunContext) -> RecipeResult:
    if params.message == "boom":
        raise RuntimeError("boom")
    if params.message == "invalid":
        raise ValidationError("message 'invalid' is rejected at run time")
    text = (params.message.upper() if params.mode == "upper" else params.message.lower()) * params.times
    print(f"echo: {text}")  # a recipe's own output; where it goes is the framework's choice
    ctx.progress("echoing", length=len(text))
    ctx.metric("length", len(text))
    if params.output_dir is not None:
        params.output_dir.mkdir(parents=True, exist_ok=True)
        (params.output_dir / "echo.txt").write_text(text, encoding="utf-8")
        ctx.artifact("echo", params.output_dir / "echo.txt")
    return RecipeResult(metrics={"times": params.times})


recipe = Recipe(
    name="echo",
    summary="Echo a message (test fixture)",
    params=EchoParams,
    support=SupportMatrix.product(mode=["lower", "upper"], shout=[False]),
    run=run,
    examples=("quark-cli demo echo --message hi",),
    validated_on=("nothing",),
)
