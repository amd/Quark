# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT


from pathlib import Path

import onnx
import pytest

from quark.contrib.embedded_quant._pyvaisw import PYVAISW_MISSING_MESSAGE

pytest.importorskip("pyvaisw", reason=PYVAISW_MISSING_MESSAGE)

from pyvaisw.iriz import OpType, read_iriz  # noqa: E402


class TestQuarkVint8QuantizedModel:
    """Verify that Quark VINT8 quantization inserts ONNX QDQ nodes."""

    def test_quantized_onnx_file_exists(self, quark_vint8_quantized_onnx_path: Path) -> None:
        """The VINT8 quantized ONNX file must exist."""
        assert quark_vint8_quantized_onnx_path.is_file()

    def test_quantized_onnx_contains_qdq_nodes(self, quark_vint8_quantized_onnx_path: Path) -> None:
        """The VINT8 quantized ONNX graph must contain QuantizeLinear and DequantizeLinear nodes."""
        model = onnx.load(str(quark_vint8_quantized_onnx_path))
        op_types = [node.op_type for node in model.graph.node]

        quantize_count = op_types.count("QuantizeLinear")
        dequantize_count = op_types.count("DequantizeLinear")

        assert quantize_count > 0, "No QuantizeLinear nodes found in the VINT8 quantized ONNX graph."
        assert dequantize_count > 0, "No DequantizeLinear nodes found in the VINT8 quantized ONNX graph."


class TestQuarkMX6QuantizedModel:
    """Verify that Quark MX6 quantization is preserved as BFP_QDQ in Iriz."""

    def test_quantized_onnx_file_exists(self, quark_mx6_quantized_onnx_path: Path) -> None:
        """The MX6 quantized ONNX file must exist."""
        assert quark_mx6_quantized_onnx_path.is_file()

    def test_quantized_iriz_file_exists(self, quark_mx6_quantized_iriz_path: Path) -> None:
        """The MX6 quantized Iriz file must exist."""
        assert quark_mx6_quantized_iriz_path.is_file()

    def test_iriz_graph_contains_bfp_qdq_nodes(self, quark_mx6_quantized_iriz_path: Path) -> None:
        """The imported Iriz graph must contain BFP_QDQ nodes for MX6 quantization."""
        graph = read_iriz(str(quark_mx6_quantized_iriz_path))
        bfp_qdq_count = sum(1 for op in graph.topological_sort() if op.type is OpType.BFP_QDQ)

        assert bfp_qdq_count > 0, (
            "No BFP_QDQ nodes found in the MX6-quantized Iriz graph. "
            "Check that MX6 quantization is correctly applied and preserved during ONNX import."
        )
