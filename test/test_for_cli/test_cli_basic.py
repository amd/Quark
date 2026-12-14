#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import importlib.util
import subprocess
import sys
from pathlib import Path
from unittest import mock

import pytest

from quark.experimental.cli.main import get_cli_parser, main


def test_invoke_cli_help_arg():
    with pytest.raises(SystemExit):
        main(["-h"])


@pytest.mark.parametrize("missing", [("torch",), ("onnxruntime",), ("torch", "onnxruntime")])
def test_cli_stops_with_a_clear_message_when_a_backend_is_not_installed(missing):
    real_find_spec = importlib.util.find_spec

    def find_spec(name, *args, **kwargs):
        return None if name in missing else real_find_spec(name, *args, **kwargs)

    # The check runs when the subcommands are about to load, not when the module is imported.
    with mock.patch("importlib.util.find_spec", side_effect=find_spec), pytest.raises(SystemExit) as stopped:
        get_cli_parser()

    message = str(stopped.value)
    assert message.startswith(f"quark-cli needs {' and '.join(missing)},")
    assert "installed separately" in message


# `import torch` raises ImportError, and find_spec finds nothing, when sys.modules holds None under the name.
_WITHOUT_TORCH = """
import sys
sys.modules["torch"] = None
sys.modules["onnxruntime"] = None
from quark.experimental.cli.main import get_cli_parser, main
try:
    main(sys.argv[1:])
except SystemExit as stopped:
    print(f"exit: {stopped.code}")
loaded = sorted(m for m in sys.modules if m.startswith("quark.experimental.cli.") and m != "quark.experimental.cli.main")
print("loaded: " + ",".join(loaded))
"""


def _run_without_torch(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    # Run from an empty directory: `python -c` puts the working directory first on the path, and in the checkout that
    # would import the source tree's quark, which has no quark.experimental.eval (setup.py maps it into the installed
    # package).
    return subprocess.run(
        [sys.executable, "-c", _WITHOUT_TORCH, *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def test_quark_cli_eval_needs_neither_torch_nor_onnxruntime(tmp_path):
    done = _run_without_torch(tmp_path, "eval", "ls")
    assert "exit: 0" in done.stdout, done.stderr
    assert "echo" in done.stdout
    loaded = done.stdout.split("loaded: ")[1].strip().split(",")
    # base_cli is the light base class of every subcommand and core/ the framework main.py runs on (neither imports
    # torch); none of the other subcommands is loaded.
    subcommands = [
        m for m in loaded if m != "quark.experimental.cli.core" and not m.startswith("quark.experimental.cli.core.")
    ]
    assert subcommands == ["quark.experimental.cli.base_cli", "quark.experimental.cli.quark_eval"]


def test_every_other_subcommand_still_asks_for_torch_and_onnxruntime(tmp_path):
    done = _run_without_torch(tmp_path, "onnx-ptq", "--help")
    assert "quark-cli needs torch and onnxruntime" in done.stdout + done.stderr
