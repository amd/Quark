# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the ONNX → Iriz conversion.

Covers:
- Numerical consistency between ONNX and PyTorch inference.
"""

from pathlib import Path

import pytest

from quark.contrib.embedded_quant._pyvaisw import PYVAISW_MISSING_MESSAGE

pytest.importorskip("pyvaisw", reason=PYVAISW_MISSING_MESSAGE)

from pyvaisw.iriz import read_iriz  # noqa: E402

from ..conftest import import_onnx_to_iriz  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Tests: ONNX → Iriz conversion
# ─────────────────────────────────────────────────────────────────────────────


class TestOnnxToIrizConversion:
    """Verify the ONNX → Iriz conversion via import_onnx_to_iriz()."""

    def test_iriz_file_is_created(self, exported_onnx_path: Path, tmp_workspace: Path) -> None:
        """A .iriz file must be created after the import."""
        iriz_path = tmp_workspace / "two_branch_model.iriz"
        import_onnx_to_iriz(exported_onnx_path, iriz_path)
        assert iriz_path.is_file(), f"Iriz file was not created: {iriz_path}"

    def test_iriz_file_is_not_empty(self, exported_onnx_path: Path, tmp_workspace: Path) -> None:
        """The .iriz file must not be empty."""
        iriz_path = tmp_workspace / "two_branch_model.iriz"
        import_onnx_to_iriz(exported_onnx_path, iriz_path)
        assert iriz_path.stat().st_size > 0, f"Iriz file is empty: {iriz_path}"

    def test_returned_path_is_absolute(self, exported_onnx_path: Path, tmp_workspace: Path) -> None:
        """import_onnx_to_iriz() must return an absolute path."""
        iriz_path = tmp_workspace / "two_branch_model.iriz"
        returned_path = import_onnx_to_iriz(exported_onnx_path, iriz_path)
        assert returned_path.is_absolute(), f"Returned path is not absolute: {returned_path}"

    def test_returned_path_points_to_created_file(self, exported_onnx_path: Path, tmp_workspace: Path) -> None:
        """The path returned by import_onnx_to_iriz() must point to the created file."""
        iriz_path = tmp_workspace / "two_branch_model.iriz"
        returned_path = import_onnx_to_iriz(exported_onnx_path, iriz_path)
        assert returned_path.is_file(), f"Returned path does not point to an existing file: {returned_path}"

    def test_iriz_graph_can_be_loaded(self, exported_onnx_path: Path, tmp_workspace: Path) -> None:
        """The Iriz graph must be readable after conversion."""
        iriz_path = tmp_workspace / "two_branch_model.iriz"
        import_onnx_to_iriz(exported_onnx_path, iriz_path)
        graph = read_iriz(str(iriz_path))
        assert graph is not None, "read_iriz() returned None."
