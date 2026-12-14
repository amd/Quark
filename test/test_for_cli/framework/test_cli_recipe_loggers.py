#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark's loggers in a recipe that runs in this process write to the run's log (QUARK-681 D11)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from cli_core_fakes import REPO_ROOT

_REPEATED_RUNS = """
import sys
from pathlib import Path
from quark.experimental.cli.core.output import RunOutput
from quark.experimental.cli.core.params import Params
from quark.experimental.cli.core.recipe import Recipe
from quark.experimental.cli.core.registry import LoadedRecipe
from quark.experimental.cli.core.runner import InProcessRunner
from quark.experimental.cli.core.support_matrix import SupportMatrix
from quark.common.utils.log import ScreenLogger

early = ScreenLogger("qcli_test_early")  # created before any run, as by a recipe's import
late = []

def run(params, ctx):
    if not late:
        late.append(ScreenLogger("qcli_test_late"))  # created during the first run
    early.info("early logger in " + ctx.run_dir.name)
    late[0].info("late logger in " + ctx.run_dir.name)

recipe = Recipe(name="logs", summary="", params=Params, support=SupportMatrix([{}]), run=run)
root = Path(sys.argv[1])
for n in (1, 2):
    with RunOutput("log", root / f"run{n}.log") as out:
        assert InProcessRunner(out).run(LoadedRecipe("s", recipe, "m", root), Params(), root / f"run{n}").ok
late[0].info("late logger after the runs")
"""


def test_recipe_loggers_follow_each_in_process_run(tmp_path: Path) -> None:
    """A ScreenLogger keeps the stream it was created with: whether that was before a run or during
    one, its messages go to the log of the run in progress, and to stderr afterwards."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run(
        [sys.executable, "-c", _REPEATED_RUNS, str(tmp_path)], capture_output=True, text=True, env=env, check=True
    )
    for n in (1, 2):
        log = (tmp_path / f"run{n}.log").read_text(encoding="utf-8")
        assert f"early logger in run{n}" in log and f"late logger in run{n}" in log, log
    assert "late logger after the runs" in done.stderr and "Traceback" not in done.stderr
