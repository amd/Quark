# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest

from quark.contrib.embedded_quant._pyvaisw import PYVAISW_MISSING_MESSAGE

pytest.importorskip("pyvaisw", reason=PYVAISW_MISSING_MESSAGE)


class TestTransformFuseQDQBFP:
    """Verify that TransformFuseQDQBFP converts BFP_QDQ nodes to FLEX_QDQ."""

    def test_iriz_graph_contains_bfp_qdq_nodes(self, quark_mx6_quantized_iriz_path: Path) -> None:
        """The MX6-quantized Iriz graph must contain BFP_QDQ nodes before transform."""
        from pyvaisw.iriz import OpType, read_iriz

        graph = read_iriz(str(quark_mx6_quantized_iriz_path))
        bfp_count = sum(1 for op in graph.topological_sort() if op.type is OpType.BFP_QDQ)
        assert bfp_count > 0, (
            "No BFP_QDQ nodes found in the MX6-quantized Iriz graph. "
            "Check that MX6Spec is correctly applied during Quark quantization."
        )

    def test_iriz_graph_contains_flex_qdq_after_bfp_transform(self, quark_mx6_quantized_iriz_path: Path) -> None:
        # After TransformFuseQDQBFP, the Iriz graph must contain FLEX_QDQ nodes.
        from pyvaisw.iriz import OpType, TransformFuseQDQBFP, read_iriz, update_shape

        graph = read_iriz(str(quark_mx6_quantized_iriz_path))
        update_shape(graph)
        transform = TransformFuseQDQBFP()
        transform.run(graph)

        flex_qdq_count = sum(1 for op in graph.topological_sort() if op.type is OpType.FLEX_QDQ)
        assert flex_qdq_count > 0, (
            "No FLEX_QDQ nodes found after TransformFuseQDQBFP. "
            "Check that BFP_QDQ nodes use bfp_method='to_bfp_prime' with block_size=16."
        )


class TestTransformFuseQDQXint8:
    """Verify that TransformFuseQDQXint8 converts VINT8 QDQ patterns to FLEX_QDQ."""

    def test_iriz_graph_contains_qdq_vint8_nodes(
        self,
        quark_vint8_quantized_onnx_path: Path,
        tmp_workspace: Path,
    ) -> None:
        """The VINT8-quantized model imported into Iriz must contain Q/DQ nodes before transform."""
        from pyvaisw.iriz import OpType, read_iriz

        from ..conftest import import_onnx_to_iriz

        iriz_path = tmp_workspace / "two_branch_model_vint8.iriz"
        import_onnx_to_iriz(quark_vint8_quantized_onnx_path, iriz_path)

        graph = read_iriz(str(iriz_path))
        op_types = [op.type for op in graph.topological_sort()]

        quant_count = sum(1 for op_type in op_types if op_type is OpType.QUANTIZE_LINEAR)
        dequant_count = sum(1 for op_type in op_types if op_type is OpType.DEQUANTIZE_LINEAR)

        assert quant_count > 0, (
            "No QUANTIZE_LINEAR nodes found in the VINT8-quantized Iriz graph. "
            "Check that Quark VINT8 quantization generates QDQ operators."
        )
        assert dequant_count > 0, (
            "No DEQUANTIZE_LINEAR nodes found in the VINT8-quantized Iriz graph. "
            "Check that Quark VINT8 quantization generates QDQ operators."
        )

    def test_iriz_graph_contains_flex_qdq_after_vint8_transform(
        self,
        quark_vint8_quantized_onnx_path: Path,
        tmp_workspace: Path,
    ) -> None:
        """After TransformFuseQDQXint8, the Iriz graph must contain FLEX_QDQ nodes."""
        from pyvaisw.iriz import OpType, TransformFuseQDQXint8, read_iriz

        from ..conftest import import_onnx_to_iriz

        iriz_path = tmp_workspace / "two_branch_model_vint8.iriz"
        import_onnx_to_iriz(quark_vint8_quantized_onnx_path, iriz_path)

        graph = read_iriz(str(iriz_path))
        transform = TransformFuseQDQXint8()
        transform.run(graph)

        flex_qdq_count = sum(1 for op in graph.topological_sort() if op.type is OpType.FLEX_QDQ)
        assert flex_qdq_count > 0, (
            "No FLEX_QDQ nodes found after TransformFuseQDQXint8. "
            "Check that the imported QDQ nodes match the expected VINT8 pattern: "
            "min_int=-128, max_int=127, zero_point=0, and matching quant/dequant scale."
        )

    def test_iriz_graph_no_longer_contains_qdq_after_vint8_transform(
        self,
        quark_vint8_quantized_onnx_path: Path,
        tmp_workspace: Path,
    ) -> None:
        """After TransformFuseQDQXint8, Q/DQ nodes should be fused away."""
        from pyvaisw.iriz import OpType, TransformFuseQDQXint8, read_iriz

        from ..conftest import import_onnx_to_iriz

        iriz_path = tmp_workspace / "two_branch_model_vint8.iriz"
        import_onnx_to_iriz(quark_vint8_quantized_onnx_path, iriz_path)

        graph = read_iriz(str(iriz_path))
        transform = TransformFuseQDQXint8()
        transform.run(graph)

        remaining_quant_count = sum(1 for op in graph.topological_sort() if op.type is OpType.QUANTIZE_LINEAR)
        remaining_dequant_count = sum(1 for op in graph.topological_sort() if op.type is OpType.DEQUANTIZE_LINEAR)

        assert remaining_quant_count == 0, "QUANTIZE_LINEAR nodes are still present after TransformFuseQDQXint8."
        assert remaining_dequant_count == 0, "DEQUANTIZE_LINEAR nodes are still present after TransformFuseQDQXint8."
