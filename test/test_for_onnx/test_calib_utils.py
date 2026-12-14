#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Coverage tests for ``quark.onnx.calibration.calib_utils``.

All ONNX models are built directly with the ONNX helper API (no PyTorch export).
The tests cover the pure graph-analysis helpers (``build_tensor_producer_map``,
``find_nearest_non_passthrough_output``, ``nearest_non_passthrough_ancestor_mapping``,
``update_tensors_range_with_dependencies``) and the histogram utilities
(``save_tensor_hist_fig`` / ``save_tensor_histogram``, end-to-end on CPU).
"""

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper
import pytest
from onnx import TensorProto
from onnxruntime.quantization.calibrate import CalibrationMethod, TensorsData

import quark.onnx.calibration.calib_utils as calib_utils
from quark.onnx.calibration.calib_utils import (
    build_tensor_producer_map,
    find_nearest_non_passthrough_output,
    nearest_non_passthrough_ancestor_mapping,
    save_tensor_hist_fig,
    update_tensors_range_with_dependencies,
)
from quark.onnx.calibration.data_readers import CachedDataReader, RandomDataReader


def _conv_relu_model() -> onnx.ModelProto:
    """A minimal ``input -> Conv -> Relu -> out`` float model."""
    w = onnx.numpy_helper.from_array(np.random.default_rng(0).normal(0, 0.1, (4, 3, 3, 3)).astype(np.float32), "w")
    nodes = [
        onnx.helper.make_node("Conv", ["input", "w"], ["conv_out"], name="Conv", pads=[1, 1, 1, 1]),
        onnx.helper.make_node("Relu", ["conv_out"], ["out"], name="Relu"),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        "conv_relu",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [onnx.helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializer=[w],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def _passthrough_chain_model() -> onnx.ModelProto:
    """``input -> Relu -> Reshape -> Transpose -> Relu2 -> out``.

    ``Reshape`` and ``Transpose`` are the passthrough nodes; their nearest
    non-passthrough ancestor is the first ``Relu`` output ``r``.
    """
    shape_init = onnx.numpy_helper.from_array(np.array([1, 3, 4, 4], dtype=np.int64), "shape")
    nodes = [
        onnx.helper.make_node("Relu", ["input"], ["r"], name="Relu"),
        onnx.helper.make_node("Reshape", ["r", "shape"], ["rs"], name="Reshape"),
        onnx.helper.make_node("Transpose", ["rs"], ["t"], name="Transpose"),
        onnx.helper.make_node("Relu", ["t"], ["out"], name="Relu2"),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        "chain",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 3, 4, 4])],
        initializer=[shape_init],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def _tensors_data(ranges: dict[str, tuple[float, float]]) -> TensorsData:
    data = {name: (np.array(lo, dtype=np.float32), np.array(hi, dtype=np.float32)) for name, (lo, hi) in ranges.items()}
    return TensorsData(CalibrationMethod.MinMax, data)


def _cached_reader(model: onnx.ModelProto) -> CachedDataReader:
    return CachedDataReader(RandomDataReader(model, input_shape={"input": [1, 3, 8, 8]}))


# --- graph-analysis helpers -------------------------------------------------


def test_build_tensor_producer_map():
    producer = build_tensor_producer_map(_passthrough_chain_model())
    assert set(producer.keys()) == {"r", "rs", "t", "out"}
    assert producer["rs"].op_type == "Reshape"
    # Graph inputs / initializers have no producing node.
    assert "input" not in producer
    assert "shape" not in producer


@pytest.mark.parametrize(
    "tensor, expected",
    # graph input returned as-is, non-passthrough output as-is, passthrough chain walks to 'r'.
    [("input", "input"), ("r", "r"), ("t", "r")],
)
def test_find_nearest_non_passthrough_output(tensor, expected):
    producer = build_tensor_producer_map(_passthrough_chain_model())
    assert find_nearest_non_passthrough_output(tensor, producer, {"Reshape", "Transpose"}) == expected


def test_find_nearest_passthrough_without_inputs_returns_none():
    node = onnx.helper.make_node("Transpose", [], ["x"], name="DeadTranspose")
    assert find_nearest_non_passthrough_output("x", {"x": node}, {"Transpose"}) is None


def test_ancestor_mapping():
    mapping, missing = nearest_non_passthrough_ancestor_mapping(_passthrough_chain_model(), ["Reshape", "Transpose"])
    assert mapping == {"rs": "r", "t": "r"}
    assert missing == []
    # A model with no passthrough nodes yields an empty mapping.
    assert nearest_non_passthrough_ancestor_mapping(_conv_relu_model(), ["Reshape"]) == ({}, [])


def test_ancestor_mapping_records_missing_type():
    """A passthrough node whose only output has no ancestor is reported in ``missing``."""
    node = onnx.helper.make_node("Transpose", [], ["x"], name="DeadTranspose")
    graph = onnx.helper.make_graph(
        [node], "dead", [], [onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])]
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    assert nearest_non_passthrough_ancestor_mapping(model, ["Transpose"]) == ({}, ["Transpose"])


# --- update_tensors_range_with_dependencies ---------------------------------


@pytest.mark.parametrize(
    "deps, expected_b",
    # inherit from 'a', unchanged when no deps, unchanged when the source tensor is unknown.
    [({"b": "a"}, (-1.0, 2.0)), ({}, (-5.0, 9.0)), ({"b": "missing"}, (-5.0, 9.0))],
)
def test_update_tensors_range_dependency(deps, expected_b):
    tr = _tensors_data({"a": (-1.0, 2.0), "b": (-5.0, 9.0)})
    result = update_tensors_range_with_dependencies(tr, deps)
    lo, hi = result.data["b"].range_value
    assert (float(lo), float(hi)) == expected_b
    # The source tensor is never mutated.
    a_lo, a_hi = result.data["a"].range_value
    assert (float(a_lo), float(a_hi)) == (-1.0, 2.0)


def test_update_tensors_range_returns_float32():
    result = update_tensors_range_with_dependencies(_tensors_data({"a": (-1.0, 2.0)}), {})
    assert result.data["a"].range_value[0].dtype == np.float32


# --- save_tensor_hist_fig / save_tensor_histogram ---------------------------


def test_missing_matplotlib_raises_import_error(monkeypatch):
    model = _conv_relu_model()
    reader = _cached_reader(model)
    monkeypatch.setattr(calib_utils, "_is_package_available", lambda name: (False, ""))
    with pytest.raises(ImportError):
        save_tensor_hist_fig(model, reader)


def test_percentile_writes_histograms(tmp_path, monkeypatch):
    """Percentile calibration is histogram-based: figures are written to disk."""
    model = _conv_relu_model()
    reader = _cached_reader(model)
    monkeypatch.chdir(tmp_path)
    save_tensor_hist_fig(model, reader, calibrate_method=CalibrationMethod.Percentile)
    hist_dir = tmp_path / "tensor_hist"
    assert hist_dir.is_dir()
    assert any(f.suffix == ".png" for f in hist_dir.iterdir())


def test_minmax_is_not_histogram_based(tmp_path, monkeypatch):
    """MinMax has no histogram collector: the warning branch runs, no dir created."""
    model = _conv_relu_model()
    reader = _cached_reader(model)
    monkeypatch.chdir(tmp_path)
    save_tensor_hist_fig(model, reader, calibrate_method=CalibrationMethod.MinMax)
    assert not (tmp_path / "tensor_hist").is_dir()
