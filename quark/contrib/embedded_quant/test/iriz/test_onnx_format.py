# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from pathlib import Path

import onnx
import pytest

from quark.contrib.embedded_quant._pyvaisw import PYVAISW_MISSING_MESSAGE

pytest.importorskip("pyvaisw", reason=PYVAISW_MISSING_MESSAGE)

from pyvaisw.iriz import OpType  # noqa: E402

from quark.contrib.embedded_quant.utils import onnx_to_iriz  # noqa: E402


class TestOnnxFormatAdditionalOps:
    """Test conversion of additional ONNX operator types to Iriz."""

    def test_conv_node_is_converted(self, exported_onnx_path: Path) -> None:
        """Conv nodes must be present in the converted Iriz graph."""
        model = onnx.load(str(exported_onnx_path))
        graph = onnx_to_iriz(model)
        op_types = {op.type for op in graph.topological_sort()}
        assert OpType.CONV in op_types, "Conv nodes must be converted to OpType.CONV in the Iriz graph."

    def test_relu_node_is_converted(self, exported_onnx_path: Path) -> None:
        """Relu nodes must be present in the converted Iriz graph."""
        model = onnx.load(str(exported_onnx_path))
        graph = onnx_to_iriz(model)
        op_types = {op.type for op in graph.topological_sort()}
        assert OpType.RELU in op_types, "Relu nodes must be converted to OpType.RELU in the Iriz graph."
