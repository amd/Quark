# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for equivalence helpers."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import numpy as np
import onnx
import onnx.helper as oh
import pytest
import torch

from quark.contrib.embedded_quant._pyvaisw import PYVAISW_MISSING_MESSAGE

pytest.importorskip("pyvaisw", reason=PYVAISW_MISSING_MESSAGE)

from quark.contrib.embedded_quant.utils.equivalence import (  # noqa: E402
    check_iriz_equivalence,
    check_iriz_graph_equivalence,
    run_iriz_path_inference,
)


def _make_model() -> onnx.ModelProto:
    X = oh.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
    Y = oh.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
    node = oh.make_node("Relu", ["input"], ["output"])
    graph = oh.make_graph([node], "g", [X], [Y])
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])


class TestRunIrizPathInference:
    def test_returns_list(self, tmp_path: Path) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        tensor_out = torch.zeros(1, 3, 4, 4)
        mock_graph = MagicMock()

        with (
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.read_iriz",
                return_value=mock_graph,
            ),
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.parse_input_infos",
                return_value={"input": None},
            ),
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.run_iriz_graph",
                return_value={"output": tensor_out},
            ),
        ):
            result = run_iriz_path_inference(tmp_path / "model.iriz", arr)

        assert isinstance(result, list)
        assert len(result) == 1

    def test_accepts_torch_tensor(self, tmp_path: Path) -> None:
        tensor_in = torch.zeros(1, 3, 4, 4)
        tensor_out = torch.zeros(1, 3, 4, 4)
        mock_graph = MagicMock()

        with (
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.read_iriz",
                return_value=mock_graph,
            ),
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.parse_input_infos",
                return_value={"input": None},
            ),
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.run_iriz_graph",
                return_value={"output": tensor_out},
            ),
        ):
            result = run_iriz_path_inference(tmp_path / "model.iriz", tensor_in)

        assert isinstance(result, list)


class TestCheckIrizGraphEquivalence:
    def _mock_equivalence(self, equivalent: bool) -> Any:
        return patch(
            "quark.contrib.embedded_quant.utils.equivalence.onnx_iriz_equivalence",
            return_value=equivalent,
        )

    def test_passes_when_equivalent(self) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        model = _make_model()
        graph = MagicMock()

        with (
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.parse_input_infos",
                return_value={"input": None},
            ),
            self._mock_equivalence(True),
        ):
            # Should not raise
            check_iriz_graph_equivalence(graph, model, arr)

    def test_raises_when_not_equivalent(self) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        model = _make_model()
        graph = MagicMock()

        with (
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.parse_input_infos",
                return_value={"input": None},
            ),
            self._mock_equivalence(False),
            pytest.raises(AssertionError, match="Numerical divergence"),
        ):
            check_iriz_graph_equivalence(graph, model, arr)

    def test_accepts_model_path(self, tmp_path: Path) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        model = _make_model()
        model_path = tmp_path / "model.onnx"
        onnx.save(model, str(model_path))
        graph = MagicMock()

        with (
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.parse_input_infos",
                return_value={"input": None},
            ),
            self._mock_equivalence(True),
        ):
            check_iriz_graph_equivalence(graph, model_path, arr)

    def test_accepts_str_path(self, tmp_path: Path) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        model = _make_model()
        model_path = tmp_path / "model.onnx"
        onnx.save(model, str(model_path))
        graph = MagicMock()

        with (
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.parse_input_infos",
                return_value={"input": None},
            ),
            self._mock_equivalence(True),
        ):
            check_iriz_graph_equivalence(graph, str(model_path), arr)

    def test_accepts_torch_tensor_input(self) -> None:
        tensor = torch.zeros(1, 3, 4, 4)
        model = _make_model()
        graph = MagicMock()

        with (
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.parse_input_infos",
                return_value={"input": None},
            ),
            self._mock_equivalence(True),
        ):
            check_iriz_graph_equivalence(graph, model, tensor)

    def test_custom_tolerances(self) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        model = _make_model()
        graph = MagicMock()

        with (
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.parse_input_infos",
                return_value={"input": None},
            ),
            self._mock_equivalence(True),
        ):
            check_iriz_graph_equivalence(graph, model, arr, rtol=1e-2, atol=1e-3)


class TestCheckIrizEquivalence:
    def test_delegates_to_check_iriz_graph_equivalence(self, tmp_path: Path) -> None:
        arr = np.zeros((1, 3, 4, 4), dtype=np.float32)
        model = _make_model()
        onnx_path = tmp_path / "model.onnx"
        onnx.save(model, str(onnx_path))
        iriz_path = tmp_path / "model.iriz"
        mock_graph = MagicMock()

        with (
            patch(
                "quark.contrib.embedded_quant.utils.equivalence.read_iriz",
                return_value=mock_graph,
            ),
            patch("quark.contrib.embedded_quant.utils.equivalence.check_iriz_graph_equivalence") as mock_check,
        ):
            check_iriz_equivalence(iriz_path, onnx_path, arr)
            mock_check.assert_called_once_with(mock_graph, onnx_path, arr, rtol=1e-3, atol=1e-4)
