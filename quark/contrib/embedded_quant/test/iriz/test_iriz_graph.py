# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

from pathlib import Path

import pytest
from pytest import TempPathFactory

from quark.contrib.embedded_quant._pyvaisw import PYVAISW_MISSING_MESSAGE

pytest.importorskip("pyvaisw", reason=PYVAISW_MISSING_MESSAGE)

from pyvaisw.iriz import Graph, OpType, read_iriz  # noqa: E402

from ..conftest import import_onnx_to_iriz  # noqa: E402

# ─────────────────────────────────────────────────────────────────────────────
# Tests: Iriz graph structure
# ─────────────────────────────────────────────────────────────────────────────


class TestIrizGraphStructure:
    """Verify the internal structure of the converted Iriz graph."""

    @pytest.fixture(scope="class")
    @classmethod
    def iriz_graph(cls, exported_onnx_path: Path, tmp_path_factory: TempPathFactory) -> Graph:
        """Iriz graph shared across all structure tests within this class."""
        workspace = tmp_path_factory.mktemp("iriz_structure")
        iriz_path = workspace / "two_branch_model.iriz"
        import_onnx_to_iriz(exported_onnx_path, iriz_path)
        return read_iriz(str(iriz_path))

    def test_graph_has_inputs(self, iriz_graph: Graph) -> None:
        """The graph must have at least one input node."""
        assert len(iriz_graph.inputs) >= 1, f"Unexpected number of inputs: {len(iriz_graph.inputs)}"

    def test_graph_has_outputs(self, iriz_graph: Graph) -> None:
        """The graph must have at least one output node."""
        assert len(iriz_graph.outputs) >= 1, f"Unexpected number of outputs: {len(iriz_graph.outputs)}"

    def test_graph_has_exactly_two_convolutions(self, iriz_graph: Graph) -> None:
        """The two-branch model must contain exactly 2 convolution operations."""
        conv_ops = [op for op in iriz_graph.topological_sort() if op.type in [OpType.CONV, OpType.CONV3D]]
        assert len(conv_ops) == 2, f"Expected 2 convolutions, found: {len(conv_ops)}"

    def test_graph_has_concat_operation(self, iriz_graph: Graph) -> None:
        """The graph must contain a concatenation operation."""
        concat_ops = [op for op in iriz_graph.topological_sort() if op.type is OpType.CONCAT]
        assert len(concat_ops) >= 1, "No CONCAT operation found in the Iriz graph."

    def test_graph_has_relu_operations(self, iriz_graph: Graph) -> None:
        """The graph must contain at least 2 ReLU operations (one per branch)."""
        relu_ops = [op for op in iriz_graph.topological_sort() if op.type is OpType.RELU]
        assert len(relu_ops) >= 2, f"Expected at least 2 ReLU operations, found: {len(relu_ops)}"

    def test_conv_weights_are_accessible(self, iriz_graph: Graph) -> None:
        """Convolution weights must be accessible either as op attributes
        (op_params.weight) or as constant input nodes (inputs[1]).

        In Iriz, static weights from ONNX initializers are stored directly in
        the op's parameter attributes (op_params.weight) by create_op_conv(),
        which calls is_param() and sets p.weight when the input is a constant.
        As a result, the convolution op has a single graph input (the activation)
        and nb_inputs == 1.
        """
        from pyvaisw.iriz import get_op_params

        conv_ops = [op for op in iriz_graph.topological_sort() if op.type in [OpType.CONV, OpType.CONV3D]]
        assert len(conv_ops) > 0, "No convolution operations found in the Iriz graph."

        for conv_op in conv_ops:
            params = get_op_params(conv_op)
            has_weight_attribute = hasattr(params, "weight") and params.weight is not None
            has_weight_input = conv_op.nb_inputs >= 2
            assert has_weight_attribute or has_weight_input, (
                f"Convolution '{conv_op.id}' has no accessible weights: params.weight is None and nb_inputs < 2."
            )

    def test_graph_is_acyclic(self, iriz_graph: Graph) -> None:
        """The graph must be acyclic (DAG) — topological_sort() must not loop."""
        ops = list(iriz_graph.topological_sort())
        assert len(ops) > 0, "topological_sort() returned an empty graph."

    def test_graph_id_is_non_empty_string(self, iriz_graph: Graph) -> None:
        """The Iriz graph identifier must be a non-empty string."""
        assert isinstance(iriz_graph.id, str) and len(iriz_graph.id) > 0, f"Invalid graph.id: {iriz_graph.id!r}"

    @pytest.mark.parametrize("branch_idx", [0, 1])
    def test_conv_weights_shape(self, iriz_graph: Graph, branch_idx: int) -> None:
        """Each convolution must have weights of shape (8, 3, 3, 3).

        In Iriz, weights of static convolutions are stored in op attributes
        (op_params.weight as a numpy array), not as graph input nodes.
        """
        import numpy as np
        from pyvaisw.iriz import get_op_params

        conv_ops = [op for op in iriz_graph.topological_sort() if op.type in [OpType.CONV, OpType.CONV3D]]
        assert branch_idx < len(conv_ops), f"Convolution #{branch_idx} not found (total: {len(conv_ops)})."
        conv_op = conv_ops[branch_idx]
        params = get_op_params(conv_op)

        if hasattr(params, "weight") and params.weight is not None:
            weight_value = np.asarray(params.weight)
            assert weight_value.shape == (8, 3, 3, 3), (
                f"Unexpected weight shape for '{conv_op.id}' (attribute): {weight_value.shape} != (8, 3, 3, 3)"
            )
        elif conv_op.nb_inputs >= 2:
            weight_node = conv_op.inputs[1]
            if weight_node.is_constant:
                weight_value = np.asarray(weight_node.value())
                assert weight_value.shape == (8, 3, 3, 3), (
                    f"Unexpected weight shape for '{conv_op.id}' (input node): {weight_value.shape} != (8, 3, 3, 3)"
                )
        else:
            pytest.fail(f"Convolution '{conv_op.id}' has no accessible weights.")
