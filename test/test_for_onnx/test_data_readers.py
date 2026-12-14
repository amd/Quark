#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Coverage tests for ``quark.onnx.calibration.data_readers``.

All ONNX models are built directly with the ONNX helper API (no PyTorch export)
and run on the CPU execution provider. The shape/type helper methods are unit
tested with light ``_FakeNode`` stand-ins (which expose ``name`` / ``shape`` /
``type`` exactly like an onnxruntime ``NodeArg``) so the dynamic-shape fallback
branches can be exercised deterministically. Multi-scenario cases use
``pytest.mark.parametrize``.
"""

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper
import pytest
from onnx import TensorProto

from quark.common.utils.testing_utils import use_temporary_directory
from quark.onnx.calibration.data_readers import (
    CachedDataReader,
    PathDataReader,
    RandomDataReader,
    get_data_reader,
)


class _FakeNode:
    """Mimics an onnxruntime ``NodeArg`` for the pure shape/type helpers."""

    def __init__(self, name: str, shape: list, type_str: str) -> None:
        self.name = name
        self.shape = shape
        self.type = type_str


class _ListReader:
    """A trivial ``CalibrationDataReader`` yielding pre-built feed dicts."""

    def __init__(self, items: list) -> None:
        self._it = iter(items)

    def get_next(self):
        return next(self._it, None)


def _conv_model(input_shape: list[int] = [1, 3, 8, 8], oc: int = 4) -> onnx.ModelProto:
    w = onnx.numpy_helper.from_array(
        np.random.default_rng(0).normal(0, 0.1, (oc, input_shape[1], 3, 3)).astype(np.float32), "w"
    )
    nodes = [onnx.helper.make_node("Conv", ["input", "w"], ["output"], name="Conv", pads=[1, 1, 1, 1])]
    out_shape = [input_shape[0], oc, input_shape[2], input_shape[3]]
    graph = onnx.helper.make_graph(
        nodes,
        "conv",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, input_shape)],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, out_shape)],
        initializer=[w],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def _typed_input_model(type_proto: int) -> onnx.ModelProto:
    """Identity model whose single input carries the given elem type."""
    nodes = [onnx.helper.make_node("Identity", ["input"], ["output"], name="Id")]
    graph = onnx.helper.make_graph(
        nodes,
        "typed",
        [onnx.helper.make_tensor_value_info("input", type_proto, [1, 4])],
        [onnx.helper.make_tensor_value_info("output", type_proto, [1, 4])],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def _sample(shape=(1, 3, 8, 8), dtype=np.float32):
    return {"input": np.ones(shape, dtype=dtype)}


# ONNX element-type string -> numpy dtype, shared by both readers' ``_get_input_type``.
_TYPE_CASES = {
    "tensor(int8)": np.int8,
    "tensor(uint8)": np.uint8,
    "tensor(int16)": np.int16,
    "tensor(uint16)": np.uint16,
    "tensor(int32)": np.int32,
    "tensor(uint32)": np.uint32,
    "tensor(int64)": np.int64,
    "tensor(uint64)": np.uint64,
    "tensor(float16)": np.float16,
    "tensor(float)": np.float32,
    "tensor(double)": np.float64,
    "tensor(bool)": np.bool_,
}


# --- CachedDataReader -------------------------------------------------------


def test_cache_iterate_and_reset():
    reader = CachedDataReader(_ListReader([_sample(), _sample()]))
    assert len(reader) == 2
    assert reader.get_next() is not None
    assert reader.get_next() is not None
    assert reader.get_next() is None  # exhausted
    reader.reset_iter()
    assert reader.get_next() is not None  # iterable again


def test_data_size_limits_cache():
    reader = CachedDataReader(_ListReader([_sample() for _ in range(5)]), data_size=2)
    assert len(reader) == 2


def test_quantize_fp16_only_converts_float32():
    sample = {"f": np.ones((2,), np.float32), "i": np.ones((2,), np.int32)}
    out = CachedDataReader(_ListReader([sample]), quantize_fp16=True).get_next()
    assert out["f"].dtype == np.float16  # float32 -> float16
    assert out["i"].dtype == np.int32  # other dtypes untouched


@pytest.mark.parametrize(
    "in_shape, out_shape",
    # 4-D transposes; H,W<=C still transposes; non-4-D is skipped.
    [((1, 3, 8, 8), (1, 8, 8, 3)), ((1, 16, 4, 4), (1, 4, 4, 16)), ((1, 10), (1, 10))],
)
def test_convert_nchw_to_nhwc(in_shape, out_shape):
    reader = CachedDataReader(_ListReader([_sample(shape=in_shape)]), convert_nchw_to_nhwc=True)
    assert reader.get_next()["input"].shape == out_shape


def test_empty_reader_raises():
    with pytest.raises(ValueError):
        CachedDataReader(_ListReader([]))


# --- RandomDataReader: shape / type helpers ---------------------------------


@pytest.mark.parametrize(
    "arg, expected",
    # dict hit, empty dict, invalid value, batch fallback on dim0, invalid dim at index>0.
    [
        ({"input": [1, 3, 8, 8]}, [1, 3, 8, 8]),
        ({}, []),
        ({"input": 123}, []),
        ({"input": [0, 3, 8, 8]}, [1, 3, 8, 8]),
        ({"input": [1, -3, 8, 8]}, []),
    ],
)
def test_random_parse_input_shape(arg, expected):
    assert RandomDataReader(_conv_model(), input_shape=arg)._parse_input_shape(0, "input") == expected


def test_random_parse_input_shape_raises():
    with pytest.raises(ValueError):  # name not in a non-empty dict
        RandomDataReader(_conv_model(), input_shape={"other": [1, 3, 8, 8]})._parse_input_shape(0, "input")
    with pytest.raises(TypeError):  # not a dict
        RandomDataReader(_conv_model(), input_shape=[1, 3, 8, 8])._parse_input_shape(0, "input")


@pytest.mark.parametrize(
    "shape, expected",
    # concrete, then dynamic fallbacks per rank, then empty.
    [
        ([1, 3, 8, 8], [1, 3, 8, 8]),
        (["b", "c", "h", "w"], [1, 3, 32, 32]),
        (["b", "s"], [1, 16]),
        (["b", "x", "y"], [1, 1, 1]),
        (["a", "b", "c", "d", "e"], [1, 1, 1, 1, 1]),
        ([], [1]),
    ],
)
def test_random_get_input_shape(shape, expected):
    reader = RandomDataReader(_conv_model())
    assert reader._get_input_shape(_FakeNode("input", shape, "tensor(float)")) == expected


@pytest.mark.parametrize("type_str, expected", list(_TYPE_CASES.items()))
def test_random_get_input_type(type_str, expected):
    assert RandomDataReader(_conv_model())._get_input_type(_FakeNode("input", [1], type_str)) == expected


def test_random_get_input_type_unknown_returns_none():
    assert RandomDataReader(_conv_model())._get_input_type(_FakeNode("input", [1], "tensor(string)")) is None


# --- RandomDataReader: get_next ---------------------------------------------


def test_random_float_data_and_exhaustion():
    reader = RandomDataReader(_conv_model(), input_shape={"input": [1, 3, 8, 8]})
    data = reader.get_next()
    assert data["input"].shape == (1, 3, 8, 8)
    assert data["input"].dtype == np.float32
    assert reader.get_next() is None  # single sample then exhausted


def test_random_falls_back_to_model_shape():
    # Empty input_shape -> the model's own declared shape is used.
    assert RandomDataReader(_conv_model()).get_next()["input"].shape == (1, 3, 8, 8)


def test_random_data_range_missing_name_raises():
    reader = RandomDataReader(_conv_model(), input_shape={"input": [1, 3, 8, 8]}, input_data_range={"other": [0, 5]})
    with pytest.raises(ValueError):
        reader.get_next()


def test_random_data_range_generation():
    # Integer input -> randint path; float input -> uniform path.
    int_data = RandomDataReader(
        _typed_input_model(TensorProto.INT8), input_shape={"input": [1, 4]}, input_data_range={"input": [0, 5]}
    ).get_next()["input"]
    assert int_data.dtype == np.int8
    assert int_data.min() >= 0 and int_data.max() <= 5

    float_data = RandomDataReader(
        _typed_input_model(TensorProto.FLOAT), input_shape={"input": [1, 4]}, input_data_range={"input": [-2, 2]}
    ).get_next()["input"]
    assert float_data.dtype == np.float32
    assert float_data.min() >= -2 and float_data.max() <= 2


def test_random_string_input_builds_empty_strings():
    data = RandomDataReader(_typed_input_model(TensorProto.STRING), input_shape={"input": [1, 4]}).get_next()
    assert data["input"].shape == (1, 4)
    assert all(v == "" for v in data["input"].ravel())


# --- PathDataReader: shape / type helpers -----------------------------------


@pytest.mark.parametrize(
    "arg, index, name, expected",
    # dict hit/miss, list-of-lists by index, flat list, empty default, invalid value,
    # batch fallback and bad inner dim.
    [
        ({"input": [1, 3, 8, 8]}, 0, "input", [1, 3, 8, 8]),
        ({"other": [1, 3, 8, 8]}, 0, "input", []),
        ([[1, 3, 8, 8], [1, 1, 4, 4]], 0, "input", [1, 3, 8, 8]),
        ([[1, 3, 8, 8], [1, 1, 4, 4]], 1, "input2", [1, 1, 4, 4]),
        ([1, 3, 8, 8], 0, "input", [1, 3, 8, 8]),
        ([], 0, "input", []),
        ({"input": 123}, 0, "input", []),
        ([[0, 3, 8, 8]], 0, "input", [1, 3, 8, 8]),
        ([[1, -3, 8, 8]], 0, "input", []),
    ],
)
def test_path_parse_input_shape(arg, index, name, expected):
    assert PathDataReader(_conv_model(), "/tmp", input_shape=arg)._parse_input_shape(index, name) == expected


def test_path_get_input_shape():
    reader = PathDataReader(_conv_model(), "/tmp")
    assert reader._get_input_shape(_FakeNode("input", [1, 3, "h", "w"], "tensor(float)")) == [1, 3, None, None]
    assert reader._get_input_shape(_FakeNode("input", [], "tensor(float)")) == []


@pytest.mark.parametrize("type_str, expected", list(_TYPE_CASES.items()))
def test_path_get_input_type(type_str, expected):
    assert PathDataReader(_conv_model(), "/tmp")._get_input_type(_FakeNode("i", [1], type_str)) == expected


def test_path_get_input_type_unknown_returns_none():
    assert PathDataReader(_conv_model(), "/tmp")._get_input_type(_FakeNode("i", [1], "tensor(string)")) is None


# --- PathDataReader: load_npy_data / load_data ------------------------------


@pytest.mark.parametrize(
    "arr, target, expected",
    # exact match, 1-D reshape, dim expansion.
    [
        (np.ones((1, 3, 8, 8), np.float32), [1, 3, 8, 8], (1, 3, 8, 8)),
        (np.arange(12, dtype=np.float32), [1, 3, 2, 2], (1, 3, 2, 2)),
        (np.ones((3, 8, 8), np.float32), [1, 3, 8, 8], (1, 3, 8, 8)),
    ],
)
def test_path_load_npy_success(tmp_path, arr, target, expected):
    np.save(tmp_path / "a.npy", arr)
    out = PathDataReader(_conv_model(), "/tmp").load_npy_data(str(tmp_path), ["a.npy"], target)
    assert out["a.npy"].shape == expected


@pytest.mark.parametrize(
    "arr, target",
    # ndim differs by >1, and concrete-dim value mismatch.
    [(np.ones((8, 8), np.float32), [1, 3, 8, 8]), (np.ones((1, 3, 8, 8), np.float32), [1, 3, 16, 16])],
)
def test_path_load_npy_mismatch_raises(tmp_path, arr, target):
    np.save(tmp_path / "a.npy", arr)
    with pytest.raises(ValueError):
        PathDataReader(_conv_model(), "/tmp").load_npy_data(str(tmp_path), ["a.npy"], target)


def test_path_load_data_from_path_and_subdir(tmp_path):
    # .npy directly under data_path.
    np.save(tmp_path / "a.npy", np.ones((1, 3, 8, 8), np.float32))
    assert "a.npy" in PathDataReader(_conv_model(), "/tmp").load_data(str(tmp_path), [1, 3, 8, 8], "input")
    # .npy under a per-input subdir fallback.
    sub = tmp_path / "sub"
    (sub / "input").mkdir(parents=True)
    np.save(sub / "input" / "b.npy", np.ones((1, 3, 8, 8), np.float32))
    assert "b.npy" in PathDataReader(_conv_model(), "/tmp").load_data(str(sub), [1, 3, 8, 8], "input")


def test_path_load_data_missing_raises(tmp_path):
    (tmp_path / "input").mkdir()  # subdir exists but has no .npy
    with pytest.raises(FileNotFoundError):
        PathDataReader(_conv_model(), "/tmp").load_data(str(tmp_path), [1, 3, 8, 8], "input")


# --- PathDataReader: get_next (end to end) ----------------------------------


def test_path_get_next_reads_all_samples(tmp_path):
    np.save(tmp_path / "a.npy", np.ones((1, 3, 8, 8), np.float32))
    np.save(tmp_path / "b.npy", np.ones((1, 3, 8, 8), np.float32))
    reader = PathDataReader(_conv_model(), str(tmp_path))
    samples = []
    while (sample := reader.get_next()) is not None:
        samples.append(sample)
    assert len(samples) == 2


@pytest.mark.parametrize("saved_dtype", [np.float64, np.float32])
def test_path_get_next_normalizes_dtype(tmp_path, saved_dtype):
    # float64 is cast to the model's float32; an already-float32 file skips the cast
    # (the skip branch only became reachable after the ``!=`` dtype-comparison fix).
    np.save(tmp_path / "a.npy", np.ones((1, 3, 8, 8), dtype=saved_dtype))
    assert PathDataReader(_conv_model(), str(tmp_path)).get_next()["input"].dtype == np.float32


# --- get_data_reader --------------------------------------------------------


@use_temporary_directory
def test_get_data_reader_dispatch(tmpdir):
    model = _conv_model()
    reader = RandomDataReader(model, input_shape={"input": [1, 3, 8, 8]})
    # Both given -> the explicit reader wins.
    assert get_data_reader(model, calibration_data_reader=reader, calibration_data_path=tmpdir) is reader
    # Path only -> PathDataReader; no inputs + UseRandomData -> RandomDataReader.
    assert isinstance(get_data_reader(model, calibration_data_path=tmpdir), PathDataReader)
    assert isinstance(get_data_reader(model, extra_options={"UseRandomData": True}), RandomDataReader)


def test_get_data_reader_none_without_random_raises():
    with pytest.raises(ValueError):
        get_data_reader(_conv_model())
