# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT
"""Unit tests for generate_qconfig."""

from typing import Any

import numpy as np
import onnx
import onnx.helper as oh
import onnx_ir as ir
import pytest
from onnx import numpy_helper

from quark.contrib.embedded_quant.utils.generate_qconfig import (
    _build_bf16_config,
    _build_mx6_bf16_config,
    _build_mx6_config,
    _build_mx6_vint8_config,
    _build_vint8_config,
    detect_mx6_nodes,
    generate_qconfig,
    get_bfp_attributes,
    get_common_extra_options,
    is_mx6_mandatory,
)


def _make_conv_model() -> onnx.ModelProto:
    """Return a minimal ONNX model with a Conv node."""
    X = oh.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
    W = oh.make_tensor_value_info("weight", onnx.TensorProto.FLOAT, [4, 3, 1, 1])
    Y = oh.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 4, 4, 4])
    w_init = oh.make_tensor(
        "weight", onnx.TensorProto.FLOAT, [4, 3, 1, 1], np.zeros((4, 3, 1, 1), dtype=np.float32).flatten().tolist()
    )
    conv = oh.make_node("Conv", ["input", "weight"], ["output"], name="conv_0")
    graph = oh.make_graph([conv], "g", [X, W], [Y], initializer=[w_init])
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])


def _make_relu_after_conv_model() -> onnx.ModelProto:
    """Return a model: Conv → Relu."""
    X = oh.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
    W = oh.make_tensor_value_info("weight", onnx.TensorProto.FLOAT, [4, 3, 1, 1])
    Y = oh.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 4, 4, 4])
    w_init = oh.make_tensor(
        "weight", onnx.TensorProto.FLOAT, [4, 3, 1, 1], np.zeros((4, 3, 1, 1), dtype=np.float32).flatten().tolist()
    )
    conv = oh.make_node("Conv", ["input", "weight"], ["conv_out"], name="conv_0")
    relu = oh.make_node("Relu", ["conv_out"], ["output"], name="relu_0")
    graph = oh.make_graph([conv, relu], "g", [X, W], [Y], initializer=[w_init])
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])


def _make_depthwise_model() -> onnx.ModelProto:
    """Return a model: Conv → depthwise Conv → Relu."""
    X = oh.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
    Y = oh.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 4, 4, 4])
    inits = [
        numpy_helper.from_array(np.ones((4, 3, 1, 1), dtype=np.float32), "weight"),
        numpy_helper.from_array(np.ones((4, 1, 3, 3), dtype=np.float32), "dw_weight"),
    ]
    nodes = [
        oh.make_node("Conv", ["input", "weight"], ["conv_out"], name="conv_0"),
        oh.make_node("Conv", ["conv_out", "dw_weight"], ["dw_out"], name="dw_0", group=4, pads=[1, 1, 1, 1]),
        oh.make_node("Relu", ["dw_out"], ["output"], name="relu_0"),
    ]
    graph = oh.make_graph(nodes, "g", [X], [Y], initializer=inits)
    return oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])


class TestGetBfpAttributes:
    def test_returns_dict(self) -> None:
        attrs = get_bfp_attributes()
        assert isinstance(attrs, dict)

    def test_axis_is_1(self) -> None:
        attrs = get_bfp_attributes()
        assert attrs["axis"] == 1


class TestGetCommonExtraOptions:
    def test_returns_dict(self) -> None:
        opts = get_common_extra_options()
        assert isinstance(opts, dict)

    def test_contains_key_options(self) -> None:
        opts = get_common_extra_options()
        assert "EnableDualQuantNodePairs" in opts
        assert "UseRandomData" in opts
        assert opts["UseRandomData"] is False
        assert opts["ConvertClipToRelu"] is False


class TestDetectNodes:
    def test_returns_conv_nodes(self) -> None:
        model = _make_conv_model()
        nodes = detect_mx6_nodes(model, [])
        assert len(nodes) == 1
        assert nodes[0].op_type == "Conv"

    def test_aggregation_propagation(self) -> None:
        """Concat after Conv should be included when threshold=0.5."""
        X = oh.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3, 4, 4])
        W = oh.make_tensor_value_info("w", onnx.TensorProto.FLOAT, [4, 3, 1, 1])
        Y = oh.make_tensor_value_info("out", onnx.TensorProto.FLOAT, [1, 8, 4, 4])
        w_init = oh.make_tensor(
            "w", onnx.TensorProto.FLOAT, [4, 3, 1, 1], np.zeros((4, 3, 1, 1), dtype=np.float32).flatten().tolist()
        )
        conv = oh.make_node("Conv", ["x", "w"], ["c"], name="c0")
        concat = oh.make_node("Concat", ["c", "c"], ["out"], axis=1, name="cat0")
        graph = oh.make_graph([conv, concat], "g", [X, W], [Y], initializer=[w_init])
        model = oh.make_model(graph, opset_imports=[oh.make_opsetid("", 17)])

        nodes = detect_mx6_nodes(model, threshold=0.5)
        op_types = {n.op_type for n in nodes}
        assert "Conv" in op_types
        assert "Concat" in op_types

    def test_pattern_matched_names_seeded(self) -> None:
        model = _make_relu_after_conv_model()
        nodes = detect_mx6_nodes(model)
        names = {n.name for n in nodes}
        assert "relu_0" in names

    def test_depthwise_conv_and_its_activation_left_out(self) -> None:
        assert [n.name for n in detect_mx6_nodes(_make_depthwise_model())] == ["conv_0"]


class TestDepthwiseConv:
    def test_is_mx6_mandatory(self) -> None:
        graph = ir.serde.deserialize_model(_make_depthwise_model()).graph
        assert {node.name: is_mx6_mandatory(node) for node in graph} == {
            "conv_0": True,
            "dw_0": False,
            "relu_0": False,
        }

    def test_mx6_excludes_depthwise(self) -> None:
        assert _build_mx6_config(_make_depthwise_model()).exclude == ["dw_0", "relu_0"]

    @pytest.mark.parametrize("builder", [_build_mx6_bf16_config, _build_mx6_vint8_config])
    def test_mixed_mx6_keeps_depthwise_in_global(self, builder: Any) -> None:
        cfg = builder(_make_depthwise_model())
        assert list(cfg.specific_layer_config.values()) == [["conv_0"]]
        assert cfg.exclude == []


class TestBuildConfigs:
    def test_build_vint8_returns_qconfig(self) -> None:
        from quark.onnx import QConfig

        model = _make_conv_model()
        cfg = _build_vint8_config(model)
        assert isinstance(cfg, QConfig)

    def test_build_mx6_returns_qconfig(self) -> None:
        from quark.onnx import QConfig

        model = _make_conv_model()
        cfg = _build_mx6_config(model)
        assert isinstance(cfg, QConfig)

    def test_build_bf16_returns_qconfig(self) -> None:
        from quark.onnx import QConfig

        model = _make_conv_model()
        cfg = _build_bf16_config(model)
        assert isinstance(cfg, QConfig)

    def test_build_mx6_bf16_returns_qconfig(self) -> None:
        from quark.onnx import QConfig

        model = _make_relu_after_conv_model()
        cfg = _build_mx6_bf16_config(model)
        assert isinstance(cfg, QConfig)

    def test_build_mx6_vint8_returns_qconfig(self) -> None:
        from quark.onnx import QConfig

        model = _make_relu_after_conv_model()
        cfg = _build_mx6_vint8_config(model)
        assert isinstance(cfg, QConfig)

    def test_mx6_extra_options(self) -> None:
        extra_options = _build_mx6_config(_make_relu_after_conv_model()).extra_options["extra_options"]
        assert extra_options["RefineBF16RoundingMode"] is True
        assert extra_options["RemoveQDQConvSilu"] is True


class TestGenerateQConfig:
    @pytest.mark.parametrize("quant_type", ["VINT8", "MX6", "BF16", "MX6_BF16", "MX6_VINT8"])
    def test_supported_types(self, quant_type: str) -> None:
        from quark.onnx import QConfig

        model = _make_relu_after_conv_model()
        cfg = generate_qconfig(model, quant_type)
        assert isinstance(cfg, QConfig)

    @pytest.mark.parametrize("quant_type", ["vint8", "mx6", "MX6_BF16"])
    def test_case_insensitive(self, quant_type: str) -> None:
        from quark.onnx import QConfig

        model = _make_conv_model()
        cfg = generate_qconfig(model, quant_type)
        assert isinstance(cfg, QConfig)

    def test_raises_for_unsupported_type(self) -> None:
        model = _make_conv_model()
        with pytest.raises(ValueError, match="Unsupported main_quantization_type"):
            generate_qconfig(model, "UNKNOWN_TYPE")
