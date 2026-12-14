#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
Regression test of the GGUF architecture configs against llama.cpp, on the shells of the validation set.

A shell (``models/<architecture>__<repository>`` of the ``gguf-quant-reference`` repository) holds the shrunk
configuration of a real model, the names, dtypes and shapes of its tensors, the architecture config that was verified
and the answer of ``convert_hf_to_gguf.py`` (``golden.json``), but no weights: the test rebuilds the checkpoint with
deterministic weights, runs the writer stage of Quark with the architecture config and compares the file it writes
with the golden, so llama.cpp is not needed. Set ``QUARK_GGUF_REGRESSION_DIR`` to the ``models`` directory of a
checkout of that repository; without it the tests are skipped.

For an architecture whose config this repository ships (``examples/torch/language_modeling/llm_ptq/gguf/architectures``)
the test uses that file, not the copy in the shell, so a wrong edit of the shipped config fails the test. The shell is
the source of the checkpoint and the golden only; an architecture without a shipped config uses the one of the shell.
"""

import json
import os
from pathlib import Path

import pytest
from testing_gguf_regression_utils import differences, materialize_shell, run_writer_stage, summarize_gguf

from quark.common.utils.import_utils import is_gguf_available_and_minimum_version

REGRESSION_DIRECTORY_VARIABLE = "QUARK_GGUF_REGRESSION_DIR"
SHIPPED_CONFIGS_DIRECTORY = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "torch"
    / "language_modeling"
    / "llm_ptq"
    / "gguf"
    / "architectures"
)


def _shipped_config(architecture_config: dict) -> dict | None:
    """The config this repository ships for the architecture of ``architecture_config``, or ``None`` if there is none."""
    for path in sorted(SHIPPED_CONFIGS_DIRECTORY.glob("*.json")):
        shipped = json.loads(path.read_text())
        if shipped["gguf_architecture"] == architecture_config["gguf_architecture"]:
            return shipped
    return None


def _shell_directories() -> list[Path]:
    root = os.environ.get(REGRESSION_DIRECTORY_VARIABLE)
    if not root or not Path(root).is_dir():
        return []
    return sorted(path for path in Path(root).iterdir() if (path / "manifest.json").is_file())


SHELL_DIRECTORIES = _shell_directories()

pytestmark = [
    pytest.mark.skipif(not is_gguf_available_and_minimum_version(), reason="gguf is not installed"),
    pytest.mark.skipif(
        not SHELL_DIRECTORIES,
        reason=f"set {REGRESSION_DIRECTORY_VARIABLE} to the models directory of a checkout of gguf-quant-reference",
    ),
]


@pytest.mark.parametrize("shell_directory", SHELL_DIRECTORIES, ids=lambda path: path.name)
def test_architecture_config_writes_the_gguf_file_of_llama_cpp(
    shell_directory: Path, tmp_path: Path, request: pytest.FixtureRequest
) -> None:
    """
    Verify that the writer stage of Quark with the architecture config of a shell writes a GGUF file with the metadata
    and the tensors (names, types, shapes and bytes) that ``convert_hf_to_gguf.py`` wrote for the same checkpoint.
    Shells whose status is not ``pass`` record a known difference and are expected to fail.

    :param pathlib.Path shell_directory: The shell of one model.
    :param pathlib.Path tmp_path: Temporary directory for the checkpoint and the file.
    :param pytest.FixtureRequest request: Used to mark the shells with a known difference as expected failures.
    """
    manifest = json.loads((shell_directory / "manifest.json").read_text())
    if manifest["status"] != "pass":
        request.applymarker(pytest.mark.xfail(reason=f"known difference: {manifest['cause']}", strict=False))
    golden = json.loads((shell_directory / "golden.json").read_text())
    architecture_config = json.loads((shell_directory / "architecture_config.json").read_text())
    # The shipped config is what users get, so it is the one under test (the shell's copy is only the fallback).
    architecture_config = _shipped_config(architecture_config) or architecture_config
    writer_config = json.loads((shell_directory / "writer_config.json").read_text())
    model_directory = tmp_path / "model"
    has_tokenizer = materialize_shell(shell_directory, model_directory, download_tokenizer=True)

    output = tmp_path / "model.gguf"
    run_writer_stage(model_directory, writer_config, architecture_config, output, with_vocabulary=has_tokenizer)

    actual = summarize_gguf(output)
    if not has_tokenizer:
        golden["metadata"] = {
            key: value for key, value in golden["metadata"].items() if not key.startswith("tokenizer.")
        }
        actual["metadata"] = {
            key: value for key, value in actual["metadata"].items() if not key.startswith("tokenizer.")
        }
    assert not differences(golden, actual)
