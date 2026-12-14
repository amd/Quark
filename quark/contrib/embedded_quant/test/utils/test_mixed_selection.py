# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for the mixed quantization types of generate_qconfig (selection after the last Convs)."""

import copy
import itertools
import json
from pathlib import Path
from typing import Any, cast

import numpy as np
import onnx
import onnx.helper as oh
import pytest
from onnx import TensorProto, numpy_helper

from quark.contrib.embedded_quant.quantization import EmbeddedModelQuantizer
from quark.contrib.embedded_quant.test.conftest import NumpyCalibrationDataReader
from quark.contrib.embedded_quant.utils import generate_qconfig, preprocess_model
from quark.contrib.embedded_quant.utils.generate_qconfig import (
    _MAIN_TYPE_BUILDERS,
    _MAIN_TYPE_CONV_PRECISIONS,
    _apply_mixed_selection,
)
from quark.contrib.embedded_quant.utils.preprocess import EXCLUDED_PREPROCESSING_OPTIONS, _preprocessing_passes
from quark.onnx import QConfig
from quark.onnx.quantization.config.data_type import BFloat16
from quark.onnx.quantization.config.maps import _check_q_config, _map_q_config
from quark.onnx.quantization.config.spec import BFloat16Spec, MX6Spec, QLayerConfig, XInt8Spec

MAIN_TYPES = ["VINT8", "MX6", "MX6_BF16", "BF16", "MX6_VINT8"]
MIXED_TYPES = ["FP32", "BF16"]
SELECTIONS = ["BEFORE_LAST_CONV", "AFTER_LAST_CONV"]
MIXED_COMBINATIONS = list(itertools.product(MAIN_TYPES, MIXED_TYPES))
BF16_FORMAT = BFloat16.map_onnx_format


def _detect_model() -> onnx.ModelProto:
    """input -> conv1 -> relu1 -> conv2 -> leaky_relu2 -> reshape -> transpose -> tail_mul -> output."""
    rng = np.random.default_rng(0)
    inits = [
        numpy_helper.from_array(rng.standard_normal((4, 3, 3, 3)).astype(np.float32), "w1"),
        numpy_helper.from_array(rng.standard_normal(4).astype(np.float32), "b1"),
        numpy_helper.from_array(rng.standard_normal((6, 4, 1, 1)).astype(np.float32), "w2"),
        numpy_helper.from_array(rng.standard_normal(6).astype(np.float32), "b2"),
        numpy_helper.from_array(np.array([1, 6, 64], dtype=np.int64), "shape"),
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "scale"),
    ]
    nodes = [
        oh.make_node("Conv", ["input", "w1", "b1"], ["c1"], name="conv1", pads=[1, 1, 1, 1]),
        oh.make_node("Relu", ["c1"], ["r1"], name="relu1"),
        oh.make_node("Conv", ["r1", "w2", "b2"], ["c2"], name="conv2"),
        oh.make_node("LeakyRelu", ["c2"], ["s2"], name="leaky_relu2"),
        oh.make_node("Reshape", ["s2", "shape"], ["rs"], name="reshape"),
        oh.make_node("Transpose", ["rs"], ["tr"], name="transpose", perm=[0, 2, 1]),
        oh.make_node("Mul", ["tr", "scale"], ["output"], name="tail_mul"),
    ]
    graph = oh.make_graph(
        nodes,
        "g",
        [oh.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [oh.make_tensor_value_info("output", TensorProto.FLOAT, [1, 64, 6])],
        initializer=inits,
    )
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)], ir_version=8)


def _depthwise_model() -> onnx.ModelProto:
    """input -> conv1 -> dw (depthwise) -> leaky_relu -> tail_mul -> output."""
    rng = np.random.default_rng(5)
    inits = [
        numpy_helper.from_array(rng.standard_normal((4, 3, 3, 3)).astype(np.float32), "w1"),
        numpy_helper.from_array(rng.standard_normal((4, 1, 3, 3)).astype(np.float32), "dw_w"),
        numpy_helper.from_array(np.array(0.5, dtype=np.float32), "scale"),
    ]
    nodes = [
        oh.make_node("Conv", ["input", "w1"], ["c1"], name="conv1", pads=[1, 1, 1, 1]),
        oh.make_node("Conv", ["c1", "dw_w"], ["c2"], name="dw", group=4, pads=[1, 1, 1, 1]),
        oh.make_node("LeakyRelu", ["c2"], ["a"], name="leaky_relu"),
        oh.make_node("Mul", ["a", "scale"], ["output"], name="tail_mul"),
    ]
    graph = oh.make_graph(
        nodes,
        "g",
        [oh.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [oh.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 8, 8])],
        initializer=inits,
    )
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)], ir_version=8)


def _concat_model(concat_name: str = "cat_in") -> onnx.ModelProto:
    """input -> conv1 -> BatchNormalization -> relu1 -> Concat -> conv2 -> Split -> add -> output.

    The Concat before the last Conv is quantized by an op-type rule in the MX6 main types.
    ``preprocess_model`` folds the BatchNormalization into conv1, renamed ``c1`` after its output,
    and replaces the Split by the Slice nodes ``s0_0`` and ``s1_1``.
    """
    rng = np.random.default_rng(4)
    inits = [
        numpy_helper.from_array(rng.standard_normal((4, 3, 3, 3)).astype(np.float32), "w1"),
        numpy_helper.from_array(rng.uniform(0.5, 1.5, 4).astype(np.float32), "bn_scale"),
        numpy_helper.from_array(rng.standard_normal(4).astype(np.float32), "bn_bias"),
        numpy_helper.from_array(rng.standard_normal(4).astype(np.float32), "bn_mean"),
        numpy_helper.from_array(rng.uniform(0.5, 1.5, 4).astype(np.float32), "bn_var"),
        numpy_helper.from_array(rng.standard_normal((4, 8, 1, 1)).astype(np.float32), "w2"),
        numpy_helper.from_array(rng.standard_normal(4).astype(np.float32), "b2"),
        numpy_helper.from_array(np.array([2, 2], dtype=np.int64), "split"),
    ]
    nodes = [
        oh.make_node("Conv", ["input", "w1"], ["c1"], name="conv1", pads=[1, 1, 1, 1]),
        oh.make_node("BatchNormalization", ["c1", "bn_scale", "bn_bias", "bn_mean", "bn_var"], ["bn"], name="bn"),
        oh.make_node("Relu", ["bn"], ["r1"], name="relu1"),
        oh.make_node("Concat", ["r1", "r1"], ["ci"], name=concat_name, axis=1),
        oh.make_node("Conv", ["ci", "w2", "b2"], ["c2"], name="conv2"),
        oh.make_node("Split", ["c2", "split"], ["s0", "s1"], name="split_node", axis=1),
        oh.make_node("Add", ["s0", "s1"], ["output"], name="add"),
    ]
    graph = oh.make_graph(
        nodes,
        "g",
        [oh.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [oh.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2, 8, 8])],
        initializer=inits,
    )
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)], ir_version=8)


def _focus_model() -> onnx.ModelProto:
    """input -> four stride-2 Slices with offsets (0, 0), (1, 0), (0, 1), (1, 1) -> Concat -> conv -> output.

    This is the YOLO Focus layer that ORT's SliceConcatToSpaceToDepthFusion turns into SpaceToDepth.
    """
    offsets = [[0, 0], [1, 0], [0, 1], [1, 1]]
    inits = [numpy_helper.from_array(np.array(o, dtype=np.int64), f"start{i}") for i, o in enumerate(offsets)]
    inits += [
        numpy_helper.from_array(np.array([2**31 - 1, 2**31 - 1], dtype=np.int64), "end"),
        numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "axes"),
        numpy_helper.from_array(np.array([2, 2], dtype=np.int64), "steps"),
        numpy_helper.from_array(np.random.default_rng(5).standard_normal((4, 12, 1, 1)).astype(np.float32), "w"),
    ]
    nodes = [
        oh.make_node("Slice", ["input", f"start{i}", "end", "axes", "steps"], [f"s{i}"], name=f"slice{i}")
        for i in range(4)
    ]
    nodes += [
        oh.make_node("Concat", [f"s{i}" for i in range(4)], ["cat"], name="cat", axis=1),
        oh.make_node("Conv", ["cat", "w"], ["output"], name="conv"),
    ]
    graph = oh.make_graph(
        nodes,
        "g",
        [oh.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [oh.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 4, 4])],
        initializer=inits,
    )
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)], ir_version=8)


def _conv_output_model() -> onnx.ModelProto:
    """input -> conv -> output: the tail after the last Conv is empty."""
    weight = numpy_helper.from_array(np.ones((2, 3, 3, 3), dtype=np.float32), "w")
    graph = oh.make_graph(
        [oh.make_node("Conv", ["input", "w"], ["output"], name="conv")],
        "g",
        [oh.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [oh.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2, 6, 6])],
        initializer=[weight],
    )
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)], ir_version=8)


def _conv_softmax_model() -> onnx.ModelProto:
    """input -> conv -> softmax -> output: the only tail node produces the graph output."""
    weight = numpy_helper.from_array(np.ones((2, 3, 3, 3), dtype=np.float32), "w")
    graph = oh.make_graph(
        [
            oh.make_node("Conv", ["input", "w"], ["c"], name="conv"),
            oh.make_node("Softmax", ["c"], ["output"], name="softmax", axis=1),
        ],
        "g",
        [oh.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [oh.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2, 6, 6])],
        initializer=[weight],
    )
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)], ir_version=8)


def _silu_model() -> onnx.ModelProto:
    """input -> conv1 -> silu1 -> {conv2, pool}; conv2 -> silu2 -> add(silu2, pool) -> output.

    Each SiLU is ``Mul(x, Sigmoid(x))``: silu1 is read by a Conv and a MaxPool, silu2 by an Add.
    """
    rng = np.random.default_rng(6)
    inits = [
        numpy_helper.from_array(rng.standard_normal((16, 3, 3, 3)).astype(np.float32), "w1"),
        numpy_helper.from_array(rng.standard_normal(16).astype(np.float32), "b1"),
        numpy_helper.from_array(rng.standard_normal((16, 16, 1, 1)).astype(np.float32), "w2"),
        numpy_helper.from_array(rng.standard_normal(16).astype(np.float32), "b2"),
    ]
    nodes = [
        oh.make_node("Conv", ["input", "w1", "b1"], ["c1"], name="conv1", pads=[1, 1, 1, 1]),
        oh.make_node("Sigmoid", ["c1"], ["sig1"], name="sigmoid1"),
        oh.make_node("Mul", ["c1", "sig1"], ["silu1"], name="mul1"),
        oh.make_node("Conv", ["silu1", "w2", "b2"], ["c2"], name="conv2"),
        oh.make_node("MaxPool", ["silu1"], ["p"], name="pool", kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        oh.make_node("Sigmoid", ["c2"], ["sig2"], name="sigmoid2"),
        oh.make_node("Mul", ["c2", "sig2"], ["silu2"], name="mul2"),
        oh.make_node("Add", ["silu2", "p"], ["output"], name="add"),
    ]
    graph = oh.make_graph(
        nodes,
        "g",
        [oh.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 8, 8])],
        [oh.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 8, 8])],
        initializer=inits,
    )
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)], ir_version=8)


SELECTED_NODES = {
    "AFTER_LAST_CONV": {"split_node", "add"},
    "BEFORE_LAST_CONV": {"conv2", "split_node", "add"},
}


def _layer_items(config: QConfig) -> list[tuple[QLayerConfig, list[str]]]:
    """The ``specific_layer_config`` items; QConfig annotates their keys as DataType, but they are QLayerConfig."""
    return cast(list[tuple[QLayerConfig, list[str]]], list((config.specific_layer_config or {}).items()))


def _specific_names(config: QConfig) -> list[str]:
    return [name for _, names in _layer_items(config) for name in names]


def _layer_of(config: QConfig) -> dict[str, Any]:
    return {name: layer for layer, names in _layer_items(config) for name in names}


def _round_trip(config: QConfig) -> QConfig:
    return QConfig.from_dict(json.loads(json.dumps(config.to_dict())))


def _mapping(config: QConfig, model: onnx.ModelProto, tmp_path: Path) -> dict[str, Any]:
    """The legacy mapping Quark derives from *config*, on a copy as ``_check_q_config`` flattens it."""
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    checked = copy.deepcopy(config)
    _check_q_config(checked, str(path))
    return _map_q_config(checked, str(path))


def _tensors_used_only_by(model: onnx.ModelProto, names: set[str]) -> set[str]:
    users: dict[str, set[str]] = {}
    for node in model.graph.node:
        for tensor in [*node.input, *node.output]:
            if tensor:
                users.setdefault(tensor, set()).add(node.name)
    return {tensor for tensor, nodes in users.items() if nodes <= names}


class TestSelection:
    @pytest.mark.parametrize("mixed_selection", SELECTIONS)
    def test_bf16_names(self, mixed_selection: str) -> None:
        config = generate_qconfig(_detect_model(), "VINT8", "BF16", mixed_selection)
        expected = ["reshape", "tail_mul", "transpose"]
        if mixed_selection == "BEFORE_LAST_CONV":
            expected = ["conv2", "leaky_relu2", "reshape", "tail_mul", "transpose"]
        assert sorted(_specific_names(config)) == expected
        assert config.exclude == []

    def test_default_selection_is_before_last_conv(self) -> None:
        default = generate_qconfig(_detect_model(), "VINT8", "BF16")
        before = generate_qconfig(_detect_model(), "VINT8", "BF16", "BEFORE_LAST_CONV")
        assert default.to_dict() == before.to_dict()

    @pytest.mark.parametrize("mixed_selection", SELECTIONS)
    def test_fp32_excludes_the_selection(self, mixed_selection: str) -> None:
        config = generate_qconfig(_detect_model(), "VINT8", "FP32", mixed_selection)
        expected = ["reshape", "tail_mul", "transpose"]
        if mixed_selection == "BEFORE_LAST_CONV":
            expected = ["conv2", "leaky_relu2", "reshape", "tail_mul", "transpose"]
        assert sorted(config.exclude) == expected  # type: ignore[type-var]
        assert config.specific_layer_config == {}

    def test_mx6_main_type_walks_with_mx6_activations(self) -> None:
        """LeakyRelu is fused into a VINT8 Conv, not into an MX6 Conv, so it joins the AFTER_LAST_CONV selection."""
        config = generate_qconfig(_detect_model(), "MX6_VINT8", "FP32", "AFTER_LAST_CONV")
        assert sorted(config.exclude) == ["leaky_relu2", "reshape", "tail_mul", "transpose"]  # type: ignore[type-var]

    @pytest.mark.parametrize(
        "main_type, selected",
        [
            # LeakyRelu is not fused into an MX6 Conv, but it is into a BF16 or VINT8 depthwise Conv.
            ("MX6_BF16", {"tail_mul"}),
            ("MX6_VINT8", {"tail_mul"}),
            # Under MX6 the depthwise Conv is FP32 (excluded): nothing is fused into it.
            ("MX6", {"leaky_relu", "tail_mul"}),
        ],
    )
    def test_depthwise_last_conv_fusion(self, main_type: str, selected: set[str]) -> None:
        config = generate_qconfig(_depthwise_model(), main_type, "BF16", "AFTER_LAST_CONV")
        bf16_names = {
            name
            for layer, names in _layer_items(config)
            if isinstance(layer.input_tensors, BFloat16Spec)
            for name in names
        }
        assert bf16_names == selected

    def test_graph_output_producer_has_bf16_output(self) -> None:
        by_name = _layer_of(generate_qconfig(_detect_model(), "VINT8", "BF16", "AFTER_LAST_CONV"))
        assert isinstance(by_name["tail_mul"].output_tensors, BFloat16Spec)
        assert by_name["reshape"].output_tensors is None
        assert isinstance(by_name["reshape"].input_tensors, BFloat16Spec)

    def test_only_graph_output_producers(self) -> None:
        config = generate_qconfig(_conv_softmax_model(), "VINT8", "BF16", "AFTER_LAST_CONV")
        [(layer, names)] = _layer_items(config)
        assert names == ["softmax"]
        assert isinstance(layer.output_tensors, BFloat16Spec)

    def test_empty_selection_gives_main_config(self) -> None:
        config = generate_qconfig(_conv_output_model(), "VINT8", "BF16", "AFTER_LAST_CONV")
        assert config.specific_layer_config == {}
        assert config.exclude == []
        assert isinstance(config.global_config.weight, XInt8Spec)
        assert config.to_dict()["extra_options"]["SkipPreprocess"] is True

    @pytest.mark.parametrize("main_type", ["MX6_BF16", "MX6_VINT8"])
    def test_op_type_rule_materialized(self, main_type: str) -> None:
        """The Concat rule becomes per-node lists: kept for cat_in, absent from the selection."""
        assert generate_qconfig(_concat_model(), main_type).layer_type_config
        config = generate_qconfig(_concat_model(), main_type, "BF16", "BEFORE_LAST_CONV")
        mx6_names = {
            name for layer, names in _layer_items(config) if isinstance(layer.input_tensors, MX6Spec) for name in names
        }
        assert config.layer_type_config == {}
        assert {"conv1", "cat_in"} <= mx6_names
        assert mx6_names.isdisjoint(SELECTED_NODES["BEFORE_LAST_CONV"])

    def test_mx6_exclude_stripped_of_the_selection(self) -> None:
        """MX6 excludes the nodes it does not quantize; the BF16 selection takes them out of exclude."""
        main = generate_qconfig(_concat_model(), "MX6")
        assert {"split_node", "add"} <= set(main.exclude)  # type: ignore[arg-type]
        config = generate_qconfig(_concat_model(), "MX6", "BF16", "AFTER_LAST_CONV")
        assert set(config.exclude).isdisjoint({"split_node", "add"})  # type: ignore[arg-type]
        assert {"bn", "relu1"} <= set(config.exclude)  # type: ignore[arg-type]

    def test_op_type_exclusion_materialized(self) -> None:
        """A ``None`` op-type rule excludes its nodes, except the selected ones, which take the mixed precision."""
        main = QConfig(
            global_config=_MAIN_TYPE_BUILDERS["VINT8"](_detect_model()).global_config,
            layer_type_config={None: ["Relu", "Transpose"]},
        )
        config = _apply_mixed_selection(main, _detect_model(), "VINT8", "BF16", "AFTER_LAST_CONV")
        assert config.exclude == ["relu1"]
        assert "transpose" in _specific_names(config)

    def test_unsupported_mixed_type_raises(self) -> None:
        main = _MAIN_TYPE_BUILDERS["VINT8"](_detect_model())
        message = r"^Unsupported mixed_quantization_type: 'NONE'\. Supported: FP32, BF16\.$"
        with pytest.raises(ValueError, match=message):
            _apply_mixed_selection(main, _detect_model(), "VINT8", "NONE", "AFTER_LAST_CONV")

    def test_unnamed_node_of_an_op_type_rule_raises(self) -> None:
        with pytest.raises(ValueError, match="Concat node has no name"):
            generate_qconfig(_concat_model(concat_name=""), "MX6_BF16", "BF16")


class TestMapping:
    """What Quark receives after ``_check_q_config`` and ``_map_q_config``, for every combination."""

    @pytest.mark.parametrize("mixed_selection", SELECTIONS)
    @pytest.mark.parametrize("main_type, mixed_type", MIXED_COMBINATIONS)
    def test_selection_precision(self, main_type: str, mixed_type: str, mixed_selection: str, tmp_path: Path) -> None:
        model = _concat_model()
        selected = SELECTED_NODES[mixed_selection]
        mapping = _mapping(generate_qconfig(model, main_type, mixed_type, mixed_selection), model, tmp_path)
        overrides = mapping["extra_options"].get("TensorQuantOverrides", {})
        inner_tensors = _tensors_used_only_by(model, selected)
        assert mapping["extra_options"]["SkipPreprocess"] is True
        if mixed_type == "FP32":
            assert selected <= set(mapping["nodes_to_exclude"])
            assert inner_tensors.isdisjoint(overrides)
            assert selected.isdisjoint(mapping["extra_options"].get("NodesWithMixedPrecision", []))
        else:
            assert selected.isdisjoint(mapping["nodes_to_exclude"])
            activations = inner_tensors - {init.name for init in model.graph.initializer}
            assert activations <= set(overrides)
            assert all(overrides[tensor][0]["quant_type"] == BF16_FORMAT for tensor in inner_tensors & set(overrides))

    @pytest.mark.parametrize("main_type", ["MX6_BF16", "MX6_VINT8"])
    def test_concat_outside_selection_keeps_mx6(self, main_type: str, tmp_path: Path) -> None:
        model = _concat_model()
        reference = _mapping(generate_qconfig(model, main_type), model, tmp_path)["extra_options"]
        mixed = _mapping(generate_qconfig(model, main_type, "BF16"), model, tmp_path)["extra_options"]
        assert mixed["TensorQuantOverrides"]["r1"] == reference["TensorQuantOverrides"]["r1"]

    def test_none_skips_preprocess(self, tmp_path: Path) -> None:
        model = _concat_model()
        mapping = _mapping(generate_qconfig(model, "VINT8"), model, tmp_path)
        assert mapping["extra_options"]["SkipPreprocess"] is True


ALL_COMBINATIONS = [*MIXED_COMBINATIONS, *((main_type, "NONE") for main_type in MAIN_TYPES)]


class TestSerialization:
    """``SkipPreprocess`` is part of the serialized config, so a JSON round trip keeps it."""

    @pytest.mark.parametrize("main_type, mixed_type", ALL_COMBINATIONS)
    def test_to_dict(self, main_type: str, mixed_type: str) -> None:
        extra_options = generate_qconfig(_concat_model(), main_type, mixed_type).to_dict()["extra_options"]
        assert extra_options["SkipPreprocess"] is True

    @pytest.mark.parametrize("main_type, mixed_type", ALL_COMBINATIONS)
    def test_no_preprocessing_option(self, main_type: str, mixed_type: str) -> None:
        extra_options = generate_qconfig(_concat_model(), main_type, mixed_type).to_dict()["extra_options"]
        assert not set(extra_options) & EXCLUDED_PREPROCESSING_OPTIONS

    @pytest.mark.parametrize("main_type, mixed_type", ALL_COMBINATIONS)
    def test_json_round_trip(self, main_type: str, mixed_type: str, tmp_path: Path) -> None:
        model = _concat_model()
        config = generate_qconfig(model, main_type, mixed_type)
        restored = _round_trip(config)
        assert restored.to_dict() == config.to_dict()
        assert _mapping(restored, model, tmp_path)["extra_options"]["SkipPreprocess"] is True


class TestInterface:
    @pytest.mark.parametrize("main_type", MAIN_TYPES)
    @pytest.mark.parametrize("mixed_selection", SELECTIONS)
    def test_none_returns_the_main_builder(self, main_type: str, mixed_selection: str) -> None:
        config = generate_qconfig(_concat_model(), main_type, "NONE", mixed_selection)
        main = _MAIN_TYPE_BUILDERS[main_type](_concat_model())
        main.extra_options["extra_options"]["SkipPreprocess"] = True
        assert config.to_dict() == main.to_dict()

    @pytest.mark.parametrize("main_type, mixed_type", MIXED_COMBINATIONS)
    def test_none_selection_returns_the_main_config(self, main_type: str, mixed_type: str) -> None:
        config = generate_qconfig(_detect_model(), main_type, mixed_type, "NONE")
        assert config.to_dict() == generate_qconfig(_detect_model(), main_type).to_dict()

    def test_main_type_tables_agree(self) -> None:
        """Every main type has a builder and Conv precisions, and every one is tested here."""
        assert list(_MAIN_TYPE_CONV_PRECISIONS) == list(_MAIN_TYPE_BUILDERS) == MAIN_TYPES

    def test_case_insensitive(self) -> None:
        lower = generate_qconfig(_detect_model(), "vint8", "bf16", "after_last_conv")
        upper = generate_qconfig(_detect_model(), "VINT8", "BF16", "AFTER_LAST_CONV")
        assert lower.to_dict() == upper.to_dict()

    def test_accepts_path(self, tmp_path: Path) -> None:
        path = tmp_path / "model.onnx"
        onnx.save(_detect_model(), path)
        from_path = generate_qconfig(path, "VINT8", "BF16", "AFTER_LAST_CONV")
        from_model = generate_qconfig(_detect_model(), "VINT8", "BF16", "AFTER_LAST_CONV")
        assert from_path.to_dict() == from_model.to_dict()

    @pytest.mark.parametrize(
        "arguments, parameter",
        [
            (("BF16_MX6",), "main_quantization_type"),
            (("VINT8_BF16",), "main_quantization_type"),
            (("VINT8", "INT4"), "mixed_quantization_type"),
            (("VINT8", "BF16", "LAST_CONV"), "mixed_selection"),
            (("VINT8", "NONE", "LAST_CONV"), "mixed_selection"),
        ],
    )
    def test_unsupported_value_raises(self, arguments: tuple[str, ...], parameter: str) -> None:
        with pytest.raises(ValueError, match=f"Unsupported {parameter}"):
            generate_qconfig(_detect_model(), *arguments)


def _calibration_reader() -> NumpyCalibrationDataReader:
    return NumpyCalibrationDataReader("input", np.random.default_rng(2).standard_normal((1, 3, 8, 8)))


def _quantize(model: onnx.ModelProto, config: QConfig, tmp_path: Path) -> onnx.ModelProto:
    """Quantize *model*, the one *config* was generated on, with the JSON round trip of *config*."""
    path = tmp_path / "float.onnx"
    onnx.save(model, path)
    return EmbeddedModelQuantizer(_round_trip(config)).quantize_model(str(path), None, _calibration_reader())


def _input_producer(model: onnx.ModelProto, node_name: str, index: int) -> onnx.NodeProto | None:
    """The node producing input *index* of *node_name*, None for an initializer or a graph input."""
    node = next(n for n in model.graph.node if n.name == node_name)
    return next((n for n in model.graph.node if node.input[index] in n.output), None)


def _output_producer(model: onnx.ModelProto) -> onnx.NodeProto:
    return next(n for n in model.graph.node if "output" in n.output)


def _is_bf16_cast_pair(model: onnx.ModelProto, node: onnx.NodeProto | None) -> bool:
    """True when ``node`` is a Cast to float fed by a Cast to BF16."""
    if node is None or node.op_type != "Cast":
        return False
    if onnx.helper.get_attribute_value(node.attribute[0]) != TensorProto.FLOAT:
        return False
    previous = next(n for n in model.graph.node if node.input[0] in n.output)
    return previous.op_type == "Cast" and onnx.helper.get_attribute_value(previous.attribute[0]) == TensorProto.BFLOAT16


def _op_type(node: onnx.NodeProto | None) -> str | None:
    return None if node is None else node.op_type


def _preprocess_and_quantize(
    model: onnx.ModelProto,
    tmp_path: Path,
    main_type: str,
    mixed_type: str = "NONE",
    mixed_selection: str = "BEFORE_LAST_CONV",
) -> onnx.ModelProto:
    """The contrib flow: preprocess *model*, generate the QConfig on the result, quantize it."""
    preprocessed = preprocess_model(model)
    config = generate_qconfig(preprocessed, main_type, mixed_type, mixed_selection)
    return _quantize(preprocessed, config, tmp_path)


class TestPreprocessModel:
    def test_bn_folded_and_split_converted(self) -> None:
        """onnxslim folds bn into conv1 (named ``c1``), Split becomes Slice nodes."""
        nodes = {n.name: n.op_type for n in preprocess_model(_concat_model()).graph.node}
        assert nodes["c1"] == "Conv"
        assert "bn" not in nodes
        assert "split_node" not in nodes
        assert ("s0_0", nodes["s0_0"]) == ("s0_0", "Slice")
        assert ("s1_1", nodes["s1_1"]) == ("s1_1", "Slice")

    def test_passes_in_quark_order(self) -> None:
        expected = [
            "onnx_simplify",
            "onnx_remove_input_init",
            "onnx_optimize_with_ort_keep_slice_concat",
            "onnx_fuse_instance_norm",
            "onnx_fuse_l2_norm",
            "onnx_fuse_layer_norm",
            "onnx_fuse_gelu",
            "onnx_fold_batch_norm",
            "onnx_fold_batch_norm_after_concat",
            "onnx_convert_split_to_slice",
            "onnx_convert_bn_to_conv",
        ]
        passes = _preprocessing_passes()
        assert list(passes) == expected
        assert passes["onnx_fold_batch_norm_after_concat"] == {"fold_batch_norm_after_concat": True}

    def test_focus_slices_not_fused_into_space_to_depth(self) -> None:
        """The four stride-2 Slices and the Concat of a YOLO Focus layer stay, ORT does not fuse them."""
        op_types = [n.op_type for n in preprocess_model(_focus_model()).graph.node]
        assert op_types.count("Slice") == 4
        assert "Concat" in op_types
        assert "SpaceToDepth" not in op_types

    def test_input_model_not_modified(self) -> None:
        model = _concat_model()
        preprocess_model(model)
        assert model == _concat_model()

    def test_accepts_path(self, tmp_path: Path) -> None:
        path = tmp_path / "model.onnx"
        onnx.save(_concat_model(), path)
        assert preprocess_model(path) == preprocess_model(_concat_model())

    def test_quark_preprocessing_skipped(self, tmp_path: Path) -> None:
        """Quantizing the model given to generate_qconfig keeps its nodes: bn is not folded again."""
        out = _quantize(_concat_model(), generate_qconfig(_concat_model(), "VINT8"), tmp_path)
        assert {"conv1", "bn", "split_node"} <= {n.name for n in out.graph.node}


class TestEndToEnd:
    def test_vint8_bf16_after_last_conv(self, tmp_path: Path) -> None:
        out = _preprocess_and_quantize(_detect_model(), tmp_path, "VINT8", "BF16", "AFTER_LAST_CONV")
        assert _op_type(_input_producer(out, "conv2", 1)) == "DequantizeLinear"
        assert _op_type(_input_producer(out, "leaky_relu2", 0)) == "DequantizeLinear"
        assert _is_bf16_cast_pair(out, _input_producer(out, "reshape", 0))
        assert _is_bf16_cast_pair(out, _input_producer(out, "tail_mul", 0))
        assert _is_bf16_cast_pair(out, _output_producer(out))

    def test_vint8_bf16_before_last_conv(self, tmp_path: Path) -> None:
        out = _preprocess_and_quantize(_detect_model(), tmp_path, "VINT8", "BF16")
        assert _op_type(_input_producer(out, "conv1", 1)) == "DequantizeLinear"
        assert _is_bf16_cast_pair(out, _input_producer(out, "conv2", 0))
        assert _is_bf16_cast_pair(out, _input_producer(out, "conv2", 1))

    def test_mx6_fp32(self, tmp_path: Path) -> None:
        out = _preprocess_and_quantize(_concat_model(), tmp_path, "MX6", "FP32")
        assert _op_type(_input_producer(out, "c1", 1)) == "BFPQuantizeDequantize"
        assert _input_producer(out, "conv2", 1) is None
        assert _op_type(_input_producer(out, "s0_0", 0)) == "Conv"
        assert _op_type(_input_producer(out, "add", 0)) == "Slice"
        assert _output_producer(out).name == "add"

    def test_mx6_bf16_fp32(self, tmp_path: Path) -> None:
        out = _preprocess_and_quantize(_concat_model(), tmp_path, "MX6_BF16", "FP32")
        assert _op_type(_input_producer(out, "c1", 1)) == "BFPQuantizeDequantize"
        assert _input_producer(out, "conv2", 1) is None
        assert _op_type(_input_producer(out, "add", 0)) == "Slice"
        assert _output_producer(out).name == "add"

    def test_mx6_bf16_depthwise_in_bf16(self, tmp_path: Path) -> None:
        out = _preprocess_and_quantize(_depthwise_model(), tmp_path, "MX6_BF16")
        assert _op_type(_input_producer(out, "conv1", 1)) == "BFPQuantizeDequantize"
        assert _is_bf16_cast_pair(out, _input_producer(out, "dw", 1))

    def test_mx6_depthwise_excluded(self, tmp_path: Path) -> None:
        out = _preprocess_and_quantize(_depthwise_model(), tmp_path, "MX6")
        assert _op_type(_input_producer(out, "conv1", 1)) == "BFPQuantizeDequantize"
        assert _input_producer(out, "dw", 1) is None

    def test_vint8_bf16_slices_selected(self, tmp_path: Path) -> None:
        """The Slice nodes replacing split_node are in the selection, and take BF16."""
        out = _preprocess_and_quantize(_concat_model(), tmp_path, "VINT8", "BF16")
        assert _op_type(_input_producer(out, "c1", 1)) == "DequantizeLinear"
        assert _is_bf16_cast_pair(out, _input_producer(out, "s0_0", 0))
        assert _is_bf16_cast_pair(out, _input_producer(out, "s1_1", 0))
        assert _is_bf16_cast_pair(out, _input_producer(out, "add", 0))

    def test_mx6_fp32_slices_selected(self, tmp_path: Path) -> None:
        """The Slice nodes replacing split_node are in the selection, and stay FP32."""
        out = _preprocess_and_quantize(_concat_model(), tmp_path, "MX6", "FP32")
        assert _op_type(_input_producer(out, "s0_0", 0)) == "Conv"
        assert _op_type(_input_producer(out, "add", 0)) == "Slice"
        assert _output_producer(out).name == "add"

    def test_mx6_vint8_bf16(self, tmp_path: Path) -> None:
        out = _preprocess_and_quantize(_concat_model(), tmp_path, "MX6_VINT8", "BF16")
        assert _op_type(_input_producer(out, "c1", 1)) == "BFPQuantizeDequantize"
        assert _op_type(_input_producer(out, "relu1", 0)) == "BFPQuantizeDequantize"
        conv2_weight = _input_producer(out, "conv2", 1)
        assert conv2_weight is not None and conv2_weight.op_type == "ExtendedDequantizeLinear"
        bf16_zero_points = {init.name for init in out.graph.initializer if init.data_type == TensorProto.BFLOAT16}
        assert conv2_weight.input[2] in bf16_zero_points
        output_dequantize = _output_producer(out)
        assert output_dequantize.input[2] in bf16_zero_points

    def test_mx6_bf16_silu_after_conv_as_the_device(self, tmp_path: Path) -> None:
        """The SiLU after an MX6 Conv is in bf16; its output is converted to MX6 for a Conv only.

        (1, r) is bf16 then MX6, (2, r) bf16 only, r the bf16 rounding (0 half away from zero).
        Each consumer has its own node, so the MaxPool beside conv2 reads bf16.
        """
        out = _preprocess_and_quantize(_silu_model(), tmp_path, "MX6_BF16")
        for sigmoid, mul in (("sigmoid1", "mul1"), ("sigmoid2", "mul2")):
            assert _bfp_conversion(out, sigmoid, 0) == (2, 0)
            assert _bfp_conversion(out, mul, 0) == (2, 0)
        assert _bfp_conversion(out, "mul1", 1) == (2, 0)
        assert _bfp_conversion(out, "conv2", 0) == (1, 0)
        assert _bfp_conversion(out, "pool", 0) == (2, 0)
        assert _bfp_conversion(out, "add", 0) == (2, 0)
        assert _bfp_conversion(out, "conv1", 1) == (1, 3)
        assert _bfp_conversion(out, "conv1", 2) == (2, 3)


def _bfp_conversion(model: onnx.ModelProto, node_name: str, index: int) -> tuple[int, int]:
    """``convert_to_bfloat_before_bfp`` and ``convert_to_bfloat_with_rounding_mode`` of the BFP node
    writing input *index* of *node_name*, through the BF16 Cast pair that may follow it."""
    producer = _input_producer(model, node_name, index)
    while producer is not None and producer.op_type == "Cast":
        producer = next(n for n in model.graph.node if producer.input[0] in n.output)
    assert producer is not None and producer.op_type == "BFPQuantizeDequantize"
    attributes = {a.name: onnx.helper.get_attribute_value(a) for a in producer.attribute}
    return attributes["convert_to_bfloat_before_bfp"], attributes["convert_to_bfloat_with_rounding_mode"]
