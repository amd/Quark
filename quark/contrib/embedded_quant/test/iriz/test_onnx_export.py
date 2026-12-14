# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Unit tests for the ONNX → Iriz conversion.

Covers:
- Validity of the ONNX file generated from PyTorch.
- Conversion from ONNX to Iriz via the import_onnx_to_iriz() utility.
- Structure of the resulting Iriz graph (nodes, inputs, outputs).
- Numerical consistency between ONNX and PyTorch inference.
"""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from quark.contrib.embedded_quant._pyvaisw import PYVAISW_MISSING_MESSAGE

# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────


def _run_onnx_inference(onnx_path: Path, input_array: np.ndarray) -> np.ndarray:
    """Run ONNX Runtime inference and return the first output array."""
    session = ort.InferenceSession(str(onnx_path))
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: input_array})
    return outputs[0]


# ─────────────────────────────────────────────────────────────────────────────
# Tests: ONNX file validity
# ─────────────────────────────────────────────────────────────────────────────


class TestOnnxExport:
    """Verify that the ONNX model generated from PyTorch is valid."""

    def test_onnx_file_exists(self, exported_onnx_path: Path) -> None:
        """The ONNX file must exist after export."""
        assert exported_onnx_path.is_file(), f"ONNX file not found: {exported_onnx_path}"

    def test_onnx_model_is_valid(self, exported_onnx_path: Path) -> None:
        """The ONNX model must pass the internal ONNX checker."""
        model = onnx.load(str(exported_onnx_path))
        onnx.checker.check_model(model)

    def test_onnx_opset_version(self, exported_onnx_path: Path) -> None:
        """The model must use opset 18.

        opset 18 is used instead of 17 because PyTorch 2.9+ defaults to opset 18
        internally and silently upgrades lower requested versions, producing a
        deprecation warning.
        """
        model = onnx.load(str(exported_onnx_path))
        opset_versions = {op.version for op in model.opset_import}
        assert 18 in opset_versions, f"Expected opset 18, found: {opset_versions}"

    def test_onnx_input_output_names(self, exported_onnx_path: Path) -> None:
        """The model must expose the correct input/output names."""
        model = onnx.load(str(exported_onnx_path))
        input_names = [inp.name for inp in model.graph.input]
        output_names = [out.name for out in model.graph.output]
        assert "input" in input_names, f"'input' missing from {input_names}"
        assert "output" in output_names, f"'output' missing from {output_names}"

    def test_onnx_inference_output_shape(self, exported_onnx_path: Path, dummy_input: torch.Tensor) -> None:
        """ONNX inference must produce the expected output shape (1, 16, 32, 32)."""
        output = _run_onnx_inference(exported_onnx_path, dummy_input.numpy())
        assert output.shape == (1, 16, 32, 32), f"Unexpected output shape: {output.shape}"

    def test_onnx_inference_matches_pytorch(
        self,
        exported_onnx_path: Path,
        two_branch_model: torch.nn.Module,
        dummy_input: torch.Tensor,
    ) -> None:
        """ONNX and PyTorch outputs must be numerically close."""
        with torch.no_grad():
            pytorch_output = two_branch_model(dummy_input).numpy()

        onnx_output = _run_onnx_inference(exported_onnx_path, dummy_input.numpy())

        np.testing.assert_allclose(
            pytorch_output,
            onnx_output,
            rtol=1e-4,
            atol=1e-5,
            err_msg="Numerical divergence between PyTorch and ONNX Runtime.",
        )

    def test_iriz_roundtrip(self, exported_onnx_path: Path, tmp_workspace: Path) -> None:
        """A graph that has been exported (written) then imported (read) must be identical"""
        pytest.importorskip("pyvaisw", reason=PYVAISW_MISSING_MESSAGE)
        import onnx
        from pyvaisw.iriz import read_iriz, write_iriz

        from quark.contrib.embedded_quant.utils import onnx_to_iriz

        model = onnx.load(str(exported_onnx_path))
        graph = onnx_to_iriz(model)
        iriz_path = tmp_workspace / "roundtrip.iriz"
        write_iriz(graph, str(iriz_path))
        graph_reloaded = read_iriz(str(iriz_path))

        assert graph_reloaded.id == graph.id
        assert len(list(graph_reloaded.topological_sort())) == len(list(graph.topological_sort()))
