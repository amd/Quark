#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""DSpark and DFlash2 drafts on the TorchSpec backend (``execution.backend=torchspec``).

Host modules use only the stdlib and PyYAML; torch/vLLM live in the container image."""

from __future__ import annotations

from pathlib import Path

_EXAMPLE_REL = Path("examples") / "experimental" / "speculative_decoding"
# Same asset root as the EAGLE-3 runner.
_INSTALLED_ASSET_DIR = "_torchspec_assets"
# Present in every checkout and wheel that carries the DFlash-family assets.
_ASSET_MARKERS = (
    Path("dspark") / "qwen3_4b_quick_start" / "configs" / "dspark_qwen3_4b_torchspec.yaml",
    Path("dflash2") / "qwen3_4b_quick_start" / "configs" / "dflash2_qwen3_4b_torchspec.yaml",
)


def find_assets() -> Path:
    """Return the packaged example root (source checkout or installed wheel) with the assets.

    :return: The asset root directory.
    :raises FileNotFoundError: If neither location carries the assets.
    """
    package_dir = Path(__file__).resolve().parent.parent
    source_tree = package_dir.parents[2] / _EXAMPLE_REL
    installed = package_dir / _INSTALLED_ASSET_DIR
    for candidate in (source_tree, installed):
        if all((candidate / marker).is_file() for marker in _ASSET_MARKERS):
            return candidate
    raise FileNotFoundError(
        "DSpark/DFlash2 runner assets are missing. Reinstall amd-quark from a wheel that includes "
        "quark.experimental.speculative_decoding runner assets."
    )
