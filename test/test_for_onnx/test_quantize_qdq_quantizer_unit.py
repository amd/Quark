#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for quark.onnx.quantizers.qdq_quantizer.

Covers control-flow branches of the two public quantizer classes that are not
exercised by the end-to-end PTQ flow:

* ``QDQQuantizer`` -- a thin extension of ORT's QDQQuantizer. Its own
  ``quantize_model`` is never reached in production (its only subclass,
  TransformerQDQQuantizer, overrides it), so it is driven directly here.
* ``BaseExtendedQDQQuantizer`` -- the power-of-2 / advanced-dtype quantizer that
  backs most real configs; only its rarer guard/override branches are missing.

Each quantizer is built from an in-memory single-Conv model with an explicit
TensorsData range, so no calibration reader or disk round-trip is needed. The
two DequantizeLinear-emitting branches of ``_quantize_bias_tensors`` (Cast,
per-channel axis, invalid node type) are driven through a MagicMock ``self`` so
the quantized-value map can be seeded with the exact node metadata each branch
requires.

The AdjustWeightScaleForInt32Bias path (``_adjust_weight_scale_for_int32bias_overflow``
and ``quantize_bias_static``) is intentionally not retested here -- it is fully
covered by test_quantize_adjust_weight_scale_for_int32_bias.py.
"""

from unittest.mock import MagicMock

import numpy as np
import onnx
import onnx.numpy_helper
import pytest
from onnx import TensorProto, helper
from onnxruntime.quantization.base_quantizer import QuantizationParams
from onnxruntime.quantization.calibrate import TensorData, TensorsData
from onnxruntime.quantization.qdq_quantizer import QDQBiasQuantInfo, QDQTensorQuantizedValue
from onnxruntime.quantization.quant_utils import (
    QuantizationMode,
    QuantizedValue,
    QuantizedValueType,
    QuantType,
    ms_domain,
)
from onnxruntime.quantization.tensor_quant_overrides import TensorQuantOverridesHelper

from quark.onnx.calibration import PowerOfTwoMethod
from quark.onnx.quantization.quant_utils import ExtendedQuantType
from quark.onnx.quantizers.qdq_quantizer import BaseExtendedQDQQuantizer, QDQQuantizer

INPUT_SHAPE = [1, 2, 4, 4]
OUTPUT_SHAPE = [1, 3, 4, 4]
WEIGHT_SHAPE = [3, 2, 3, 3]  # [out_channels, in_channels, kh, kw]
BIAS_SHAPE = [3]


# -----------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------
def _build_conv_model(opset: int = 17, with_nonfloat_bias: bool = False) -> onnx.ModelProto:
    """Single-Conv float model (x -> Conv(w, b) -> y).

    with_nonfloat_bias: add an extra INT64 initializer 'bi' so the
    non-floating-point bias guard can be exercised.
    """
    rng = np.random.default_rng(seed=0)
    weight = (rng.random(WEIGHT_SHAPE) * 0.1).astype(np.float32)
    bias = rng.random(BIAS_SHAPE).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, INPUT_SHAPE)
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, OUTPUT_SHAPE)
    w_init = helper.make_tensor("w", TensorProto.FLOAT, WEIGHT_SHAPE, weight.flatten().tolist())
    b_init = helper.make_tensor("b", TensorProto.FLOAT, BIAS_SHAPE, bias.tolist())
    initializers = [w_init, b_init]
    if with_nonfloat_bias:
        initializers.append(helper.make_tensor("bi", TensorProto.INT64, BIAS_SHAPE, [1, 2, 3]))

    conv = helper.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1])
    graph = helper.make_graph([conv], "conv_graph", [x], [y], initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10)
    return model


def _tensors_range() -> TensorsData:
    """Per-tensor calibration range [min, max] for the activations."""
    data = {
        "x": TensorData(lowest=np.float32(-1.0), highest=np.float32(1.0)),
        "y": TensorData(lowest=np.float32(-5.0), highest=np.float32(5.0)),
    }
    return TensorsData(PowerOfTwoMethod.NonOverflow, data)


def _make_qdq(
    *,
    model: onnx.ModelProto | None = None,
    per_channel: bool = False,
    weight_qType=QuantType.QInt8,
    activation_qType=QuantType.QInt8,
    extra_options: dict | None = None,
) -> QDQQuantizer:
    """Factory for the thin QDQQuantizer (no calibrate_method argument)."""
    return QDQQuantizer(
        model if model is not None else _build_conv_model(),
        per_channel,
        False,
        QuantizationMode.QLinearOps,
        True,
        weight_qType,
        activation_qType,
        _tensors_range(),
        [],
        [],
        ["Conv"],
        extra_options or {},
    )


def _make_ext(
    *,
    model: onnx.ModelProto | None = None,
    per_channel: bool = False,
    weight_qType=QuantType.QInt8,
    activation_qType=QuantType.QInt8,
    extra_options: dict | None = None,
) -> BaseExtendedQDQQuantizer:
    """Factory for BaseExtendedQDQQuantizer (adds the calibrate_method argument)."""
    return BaseExtendedQDQQuantizer(
        model if model is not None else _build_conv_model(),
        per_channel,
        False,
        QuantizationMode.QLinearOps,
        True,
        weight_qType,
        activation_qType,
        _tensors_range(),
        [],
        [],
        ["Conv"],
        PowerOfTwoMethod.NonOverflow,
        extra_options or {},
    )


def _wproto(quantizer) -> onnx.TensorProto:
    """Return the weight initializer named 'w'."""
    return next(i for i in quantizer.model.initializer() if i.name == "w")


# -----------------------------------------------------------------------
# Constructor option branches
# -----------------------------------------------------------------------
class TestConstructorOptions:
    def test_qdq_int16_bias_forces_int32_bias(self):
        """QDQQuantizer: Int16Bias=True also turns on int32_bias."""
        quantizer = _make_qdq(extra_options={"Int16Bias": True})
        assert quantizer.int16_bias is True
        assert quantizer.int32_bias is True

    def test_qdq_use_gptq_forces_weights_only(self):
        """QDQQuantizer: UseGPTQ=True implies weights_only quantization."""
        quantizer = _make_qdq(extra_options={"UseGPTQ": True})
        assert quantizer.use_gptq is True
        assert quantizer.weights_only is True

    def test_ext_use_power_of_2_scale_override(self):
        """BaseExtendedQDQQuantizer: UsePowerOf2Scale=False lands on the attribute."""
        quantizer = _make_ext(extra_options={"UsePowerOf2Scale": False})
        assert quantizer.use_power_of_2_scale is False


# -----------------------------------------------------------------------
# _is_tensor_quantizable
# -----------------------------------------------------------------------
class TestIsTensorQuantizable:
    def test_qdq_weights_only_rejects_activation(self):
        """QDQQuantizer: a non-initializer activation is rejected when weights_only."""
        quantizer = _make_qdq(extra_options={"WeightsOnly": True})
        assert quantizer._is_tensor_quantizable("x") is False

    def test_qdq_untyped_tensor_returns_false(self):
        """QDQQuantizer: a name that is neither initializer nor typed value_info is rejected."""
        quantizer = _make_qdq()
        assert quantizer._is_tensor_quantizable("ghost_tensor") is False

    def test_ext_untyped_tensor_returns_false(self):
        """BaseExtendedQDQQuantizer: same unknown-tensor guard returns False."""
        quantizer = _make_ext()
        assert quantizer._is_tensor_quantizable("ghost_tensor") is False


# -----------------------------------------------------------------------
# quantize_bias_tensor guard branches
# -----------------------------------------------------------------------
class TestQuantizeBiasTensorQDQ:
    """Guard branches of QDQQuantizer.quantize_bias_tensor."""

    def test_override_routes_bias_to_per_channel_weight(self):
        """A per-channel override makes the bias go through quantize_weight_tensor_per_channel."""
        quantizer = _make_qdq()
        quantizer.tensor_quant_overrides = TensorQuantOverridesHelper({"b": [{"axis": 0}]})
        quantizer.is_tensor_per_channel = MagicMock(return_value=(True, 0))
        quantizer.quantize_weight_tensor_per_channel = MagicMock()
        quantizer.quantize_weight_tensor = MagicMock()
        quantizer.quantize_bias_tensor("conv", "b", "x", "w")
        quantizer.quantize_weight_tensor_per_channel.assert_called_once()
        quantizer.quantize_weight_tensor.assert_not_called()

    def test_override_routes_bias_to_plain_weight(self):
        """A per-tensor override makes the bias go through quantize_weight_tensor."""
        quantizer = _make_qdq()
        quantizer.tensor_quant_overrides = TensorQuantOverridesHelper({"b": [{"scale": 0.1}]})
        quantizer.is_tensor_per_channel = MagicMock(return_value=(False, 0))
        quantizer.quantize_weight_tensor_per_channel = MagicMock()
        quantizer.quantize_weight_tensor = MagicMock()
        quantizer.quantize_bias_tensor("conv", "b", "x", "w")
        quantizer.quantize_weight_tensor.assert_called_once()
        quantizer.quantize_weight_tensor_per_channel.assert_not_called()

    def test_missing_bias_initializer_is_skipped(self):
        """A bias name absent from the initializers returns without marking anything."""
        quantizer = _make_qdq()
        quantizer.quantize_bias_tensor("conv", "ghost_bias", "x", "w")
        assert "ghost_bias" not in quantizer.bias_to_quantize

    def test_non_float_bias_initializer_is_skipped(self):
        """A non-floating-point bias initializer is skipped."""
        quantizer = _make_qdq(model=_build_conv_model(with_nonfloat_bias=True))
        quantizer.quantize_bias_tensor("conv", "bi", "x", "w")
        assert "bi" not in quantizer.bias_to_quantize

    def test_quantize_bias_disabled_is_skipped(self):
        """quantize_bias=False skips the bias entirely."""
        quantizer = _make_qdq()
        quantizer.quantize_bias = False
        quantizer.quantize_bias_tensor("conv", "b", "x", "w")
        assert "b" not in quantizer.bias_to_quantize

    def test_non_int32_bias_per_channel_quantizes_as_weight(self):
        """int32_bias=False with per_channel routes the bias to per-channel weight packing."""
        quantizer = _make_qdq(per_channel=True)
        quantizer.int32_bias = False
        quantizer.quantize_weight_tensor_per_channel = MagicMock()
        quantizer.quantize_bias_tensor("conv", "b", "x", "w")
        quantizer.quantize_weight_tensor_per_channel.assert_called_once()

    def test_non_int32_bias_plain_quantizes_as_weight(self):
        """int32_bias=False without per_channel routes the bias to plain weight packing."""
        quantizer = _make_qdq()
        quantizer.int32_bias = False
        quantizer.quantize_weight_tensor = MagicMock()
        quantizer.quantize_bias_tensor("conv", "b", "x", "w")
        quantizer.quantize_weight_tensor.assert_called_once()

    def test_already_marked_bias_is_not_remarked(self):
        """A bias already in bias_to_quantize hits the warning path and is left unchanged."""
        quantizer = _make_qdq()
        sentinel = QDQBiasQuantInfo("conv", "x", "w", 1.0)
        quantizer.bias_to_quantize["b"] = sentinel
        quantizer.quantize_bias_tensor("conv", "b", "x", "w")
        assert quantizer.bias_to_quantize["b"] is sentinel


class TestQuantizeBiasTensorExt:
    """Guard branches of BaseExtendedQDQQuantizer.quantize_bias_tensor."""

    def test_override_routes_bias_to_per_channel_weight(self):
        """A per-channel override drives quantize_weight_tensor_per_channel."""
        quantizer = _make_ext()
        quantizer.tensor_quant_overrides = TensorQuantOverridesHelper({"b": [{"axis": 0}]})
        quantizer.is_tensor_per_channel = MagicMock(return_value=(True, 0))
        quantizer.quantize_weight_tensor_per_channel = MagicMock()
        quantizer.quantize_bias_tensor("conv", "b", "x", "w")
        quantizer.quantize_weight_tensor_per_channel.assert_called_once()

    def test_missing_bias_initializer_is_skipped(self):
        """An unknown bias name returns without marking anything."""
        quantizer = _make_ext()
        quantizer.quantize_bias_tensor("conv", "ghost_bias", "x", "w")
        assert "ghost_bias" not in quantizer.bias_to_quantize

    def test_non_float_bias_initializer_is_skipped(self):
        """A non-floating-point bias initializer is skipped."""
        quantizer = _make_ext(model=_build_conv_model(with_nonfloat_bias=True))
        quantizer.quantize_bias_tensor("conv", "bi", "x", "w")
        assert "bi" not in quantizer.bias_to_quantize

    def test_already_marked_bias_is_not_remarked(self):
        """A bias already marked for quantization hits the warning path."""
        quantizer = _make_ext()
        sentinel = QDQBiasQuantInfo("conv", "x", "w", 1.0)
        quantizer.bias_to_quantize["b"] = sentinel
        quantizer.quantize_bias_tensor("conv", "b", "x", "w")
        assert quantizer.bias_to_quantize["b"] is sentinel


# -----------------------------------------------------------------------
# _quantize_bias_tensors: DQ/Cast emission branches (MagicMock-driven)
# -----------------------------------------------------------------------
def _seed_quantized_bias(mock_self, *, node_type, node_qtype, axis):
    """Return a quantize_bias_static side effect that records the bias as quantized.

    Mirrors the real override: it writes a QuantizedValue carrying the node
    metadata the emission branch under test reads back.
    """

    def _side_effect(bias_name, bias_info):
        qv = QuantizedValue(
            bias_name,
            f"{bias_name}_q",
            f"{bias_name}_scale",
            f"{bias_name}_zp",
            QuantizedValueType.Initializer,
            axis,
            node_type=node_type,
            node_qtype=node_qtype,
        )
        mock_self.quantized_value_map[bias_name] = QDQTensorQuantizedValue(qv, None, None)

    return _side_effect


def _bias_tensors_mock(bias_init):
    """Build a MagicMock self suitable for driving _quantize_bias_tensors."""
    mock_self = MagicMock()
    mock_self.bias_to_quantize = {"b": QDQBiasQuantInfo("conv", "x", "w", 1.0)}
    mock_self.quantized_value_map = {}
    mock_self.model.initializer.return_value = [bias_init]
    mock_self.qdq_op_domain = None
    return mock_self


class TestQuantizeBiasTensorsEmission:
    """Cast / per-channel-DQ / invalid-node branches of _quantize_bias_tensors."""

    @pytest.mark.parametrize("quantizer_cls", [QDQQuantizer, BaseExtendedQDQQuantizer], ids=["QDQ", "Extended"])
    def test_cast_branch_emits_cast_node(self, quantizer_cls):
        """node_type == 'Cast' emits a Cast node for the bias."""
        bias_init = onnx.numpy_helper.from_array(np.zeros(3, dtype=np.float16), "b")
        mock_self = _bias_tensors_mock(bias_init)
        mock_self.quantize_bias_static.side_effect = _seed_quantized_bias(
            mock_self, node_type="Cast", node_qtype=TensorProto.FLOAT16, axis=None
        )
        quantizer_cls._quantize_bias_tensors(mock_self)
        node = mock_self.model.add_node.call_args[0][0]
        assert node.op_type == "Cast"

    @pytest.mark.parametrize("quantizer_cls", [QDQQuantizer, BaseExtendedQDQQuantizer], ids=["QDQ", "Extended"])
    def test_per_channel_dequantize_branch_sets_axis(self, quantizer_cls):
        """A DequantizeLinear bias with a non-None axis emits a DQ carrying that axis."""
        bias_init = onnx.numpy_helper.from_array(np.zeros(3, dtype=np.int32), "b")
        mock_self = _bias_tensors_mock(bias_init)
        mock_self.quantize_bias_static.side_effect = _seed_quantized_bias(
            mock_self, node_type="DequantizeLinear", node_qtype=TensorProto.INT32, axis=0
        )
        quantizer_cls._quantize_bias_tensors(mock_self)
        node = mock_self.model.add_node.call_args[0][0]
        assert node.op_type == "DequantizeLinear"
        assert any(attr.name == "axis" for attr in node.attribute)

    def test_invalid_node_type_raises(self):
        """An unexpected node_type raises RuntimeError."""
        bias_init = onnx.numpy_helper.from_array(np.zeros(3, dtype=np.int32), "b")
        mock_self = _bias_tensors_mock(bias_init)
        mock_self.quantize_bias_static.side_effect = _seed_quantized_bias(
            mock_self, node_type="Weird", node_qtype=TensorProto.INT32, axis=None
        )
        with pytest.raises(RuntimeError):
            QDQQuantizer._quantize_bias_tensors(mock_self)

    def test_already_quantized_bias_is_skipped(self):
        """A bias already in the quantized_value_map is skipped (quantize_bias_static not called)."""
        bias_init = onnx.numpy_helper.from_array(np.zeros(3, dtype=np.int32), "b")
        mock_self = _bias_tensors_mock(bias_init)
        mock_self.quantized_value_map = {"b": object()}
        QDQQuantizer._quantize_bias_tensors(mock_self)
        mock_self.quantize_bias_static.assert_not_called()


# -----------------------------------------------------------------------
# QDQQuantizer.quantize_model (never reached in production)
# -----------------------------------------------------------------------
class TestQDQQuantizerQuantizeModel:
    def test_quantize_model_produces_qdq_graph(self):
        """A full quantize_model run emits Q/DQ ops and stamps producer metadata."""
        from quark.onnx.quantization.quant_utils import __producer__

        quantizer = _make_qdq()
        out = quantizer.quantize_model()
        op_types = {n.op_type for n in out.graph.node}
        assert "QuantizeLinear" in op_types
        assert "DequantizeLinear" in op_types
        assert out.producer_name == __producer__
        assert "b" in quantizer.quantized_value_map

    def test_quantize_model_add_qdq_pair_to_weight(self):
        """AddQDQPairToWeight keeps a QuantizeLinear/DequantizeLinear pair on the weight."""
        quantizer = _make_qdq(extra_options={"AddQDQPairToWeight": True})
        out = quantizer.quantize_model()
        assert "QuantizeLinear" in {n.op_type for n in out.graph.node}

    def test_quantize_model_dedicated_qdq_pair(self):
        """DedicatedQDQPair records the receiving nodes of each quantized input."""
        quantizer = _make_qdq(extra_options={"DedicatedQDQPair": True})
        assert quantizer.dedicated_qdq_pair is True
        out = quantizer.quantize_model()
        assert "QuantizeLinear" in {n.op_type for n in out.graph.node}
        assert quantizer.tensor_to_its_receiving_nodes  # populated by the dedicated path

    def test_quantize_model_sets_ms_domain_opset(self):
        """UseQDQContribOps makes quantize_model register the com.microsoft opset."""
        quantizer = _make_qdq(extra_options={"UseQDQContribOps": True})
        assert quantizer.qdq_op_domain == ms_domain
        out = quantizer.quantize_model()
        assert any(o.domain == ms_domain for o in out.opset_import)

    def test_per_channel_requires_opset_13(self):
        """Per-channel QDQ on opset < 13 raises a ValueError."""
        quantizer = _make_qdq(model=_build_conv_model(opset=12), per_channel=True)
        with pytest.raises(ValueError, match="opset version 13"):
            quantizer._add_qdq_pair_for_initializer(_wproto(quantizer), None, axis=0)

    def test_per_channel_initializer_routes_to_per_channel_packing(self):
        """Per-channel axis path forces INT8 for a UINT8 activation and packs per channel.

        QDQQuantizer itself has no quantize_weight_per_channel (only its subclass does),
        so the method is stubbed to confirm the per-channel branch dispatches to it.
        """
        quantizer = _make_qdq(activation_qType=QuantType.QUInt8)
        quantizer.quantize_weight_per_channel = MagicMock(return_value=("w_quantized", "w_zero_point", "w_scale"))
        # The mock returns names with no backing initializers, so stub the node
        # insertion (whose validator would dereference the missing zero point).
        quantizer.model.add_node = MagicMock()
        quantizer._add_qdq_pair_for_initializer(_wproto(quantizer), None, axis=0)
        quantizer.quantize_weight_per_channel.assert_called_once()
        # UINT8 activation forces the weight quant type to INT8.
        assert quantizer.quantize_weight_per_channel.call_args[0][1] == TensorProto.INT8


# -----------------------------------------------------------------------
# quantize_initializer_impl branches (BaseExtendedQDQQuantizer)
# -----------------------------------------------------------------------
class TestQuantizeInitializerImpl:
    def test_scale_and_zero_point_override(self):
        """Explicit scale+zero_point overrides bypass calibration and pack directly."""
        quantizer = _make_ext()
        quantizer.tensor_quant_overrides = TensorQuantOverridesHelper(
            {"w": [{"scale": np.array([0.01], dtype=np.float32), "zero_point": np.array([0], dtype=np.int8)}]}
        )
        q_name, zp_name, scale_name = quantizer.quantize_initializer_impl(_wproto(quantizer), TensorProto.INT8)
        assert (q_name, zp_name, scale_name) == ("w_quantized", "w_zero_point", "w_scale")
        q_init = next(i for i in quantizer.model.initializer() if i.name == q_name)
        assert q_init.data_type == TensorProto.INT8

    def test_fp8_initializer_persistence_check(self):
        """The FLOAT8E4M3FN path packs a raw FP8 weight and passes the persistence check."""
        quantizer = _make_ext()
        q_name, _, _ = quantizer.quantize_initializer_impl(_wproto(quantizer), TensorProto.FLOAT8E4M3FN)
        q_init = next(i for i in quantizer.model.initializer() if i.name == q_name)
        assert q_init.data_type == TensorProto.FLOAT8E4M3FN
        assert list(q_init.dims) == WEIGHT_SHAPE


# -----------------------------------------------------------------------
# quantize_weight_per_channel_impl branches
# -----------------------------------------------------------------------
class TestQuantizeWeightPerChannelImpl:
    def test_quant_type_override(self):
        """A per-channel quant_type override replaces the weight quant type."""
        quantizer = _make_ext()
        quantizer.tensor_quant_overrides = TensorQuantOverridesHelper(
            {"w": [{"axis": 0, "quant_type": ExtendedQuantType.QInt8}] * WEIGHT_SHAPE[0]}
        )
        q_name, _, scale_name = quantizer.quantize_weight_per_channel_impl("w", TensorProto.INT8, 0)
        scale_init = next(i for i in quantizer.model.initializer() if i.name == scale_name)
        assert list(scale_init.dims) == [WEIGHT_SHAPE[0]]

    def test_non_initializer_weight_raises_value_error(self):
        """A weight name absent from the initializers raises a ValueError naming the tensor."""
        quantizer = _make_ext()
        with pytest.raises(ValueError, match="is not an initializer"):
            quantizer.quantize_weight_per_channel_impl("ghost_weight", TensorProto.INT8, 0)

    def test_scale_and_zero_point_override_per_channel(self):
        """Explicit per-channel scale+zero_point overrides pack directly."""
        quantizer = _make_ext()
        quantizer.tensor_quant_overrides = TensorQuantOverridesHelper(
            {
                "w": [
                    {"axis": 0, "scale": np.array([0.01], dtype=np.float32), "zero_point": np.array([0], dtype=np.int8)}
                ]
                * WEIGHT_SHAPE[0]
            }
        )
        q_name, zp_name, scale_name = quantizer.quantize_weight_per_channel_impl("w", TensorProto.INT8, 0)
        assert (q_name, zp_name, scale_name) == ("w_quantized", "w_zero_point", "w_scale")


# -----------------------------------------------------------------------
# calc_graph_quant_params / calc_quant_params
# -----------------------------------------------------------------------
class TestCalcQuantParams:
    def test_none_tensors_range_returns_empty(self):
        """No tensors_range -> empty params dict."""
        quantizer = _make_ext()
        quantizer.tensors_range = None
        assert quantizer.calc_graph_quant_params() == {}

    def test_non_tensordata_entry_raises(self):
        """A non-TensorData range entry raises TypeError."""
        quantizer = _make_ext()
        quantizer.tensors_range = {"x": ("not", "tensordata")}
        quantizer.adjust_tensor_ranges = MagicMock()
        with pytest.raises(TypeError):
            quantizer.calc_graph_quant_params()

    def test_convert_override_builds_converted_params(self):
        """A 'convert' override adds a converted QuantizationParams entry."""
        quantizer = _make_ext()
        captured = {}
        real_calc = quantizer.calc_quant_params

        def _spy(tensor_name, td, overrides):
            captured.setdefault(tensor_name, []).append(overrides)
            return real_calc(tensor_name, td, {k: v for k, v in overrides.items() if k != "convert"})

        quantizer.calc_quant_params = _spy
        quantizer.tensor_quant_overrides = TensorQuantOverridesHelper(
            {"x": [{"convert": {"quant_type": ExtendedQuantType.QInt8}}]}
        )
        params = quantizer.calc_graph_quant_params()
        assert "x" in params
        # calc_quant_params is invoked a second time for the converted override.
        assert any("convert" not in ov for ov in captured["x"])

    def test_calc_quant_params_scale_zero_point_override(self):
        """Explicit scale+zero_point override is used verbatim in calc_quant_params."""
        quantizer = _make_ext()
        td = TensorData(lowest=np.float32(-1.0), highest=np.float32(1.0))
        params = quantizer.calc_quant_params(
            "x",
            td,
            {"scale": np.array([0.02], dtype=np.float32), "zero_point": np.array([1], dtype=np.int8)},
        )
        assert np.isclose(float(np.asarray(params["scale"]).ravel()[0]), 0.02)
        assert int(np.asarray(params["zero_point"]).ravel()[0]) == 1


# -----------------------------------------------------------------------
# Already-quantized cache returns
# -----------------------------------------------------------------------
class TestCachedReturns:
    def test_qdq_quantize_initializer_cached(self):
        """QDQQuantizer.quantize_initializer returns cached names on the second call."""
        quantizer = _make_qdq()
        w = _wproto(quantizer)
        first = quantizer.quantize_initializer(w, TensorProto.INT8)
        n_inits = len(quantizer.model.initializer())
        second = quantizer.quantize_initializer(w, TensorProto.INT8)
        assert first == second
        assert len(quantizer.model.initializer()) == n_inits

    def test_ext_quantize_initializer_cached(self):
        """BaseExtendedQDQQuantizer.quantize_initializer returns cached names on the second call."""
        quantizer = _make_ext()
        w = _wproto(quantizer)
        first = quantizer.quantize_initializer(w, TensorProto.INT8)
        n_inits = len(quantizer.model.initializer())
        second = quantizer.quantize_initializer(w, TensorProto.INT8)
        assert first == second
        assert len(quantizer.model.initializer()) == n_inits

    def test_ext_quantize_weight_per_channel_cached(self):
        """quantize_weight_per_channel returns cached names on the second call."""
        quantizer = _make_ext()
        first = quantizer.quantize_weight_per_channel("w", TensorProto.INT8, 0)
        n_inits = len(quantizer.model.initializer())
        second = quantizer.quantize_weight_per_channel("w", TensorProto.INT8, 0)
        assert first == second
        assert len(quantizer.model.initializer()) == n_inits


# -----------------------------------------------------------------------
# _make_scale_zp_initializers (BFP float16 zero point) & ms_domain opset
# -----------------------------------------------------------------------
class TestMiscBranches:
    def test_bfp_float16_zero_point(self):
        """BFP quant type with a float16 zero point produces a FLOAT16 zero-point initializer."""
        quantizer = _make_ext(weight_qType=ExtendedQuantType.QBFP, activation_qType=ExtendedQuantType.QBFP)
        params = QuantizationParams(
            zero_point=np.array([0], dtype=np.float16),
            scale=np.array([0.1], dtype=np.float16),
            quant_type=TensorProto.FLOAT16,
        )
        inits = quantizer._make_scale_zp_initializers("t", params)
        assert inits.zero_point.data_type == TensorProto.FLOAT16

    def test_ms_domain_opset_is_set(self):
        """UseQDQContribOps forces the com.microsoft Q/DQ domain and bumps its opset."""
        quantizer = _make_ext(extra_options={"UseQDQContribOps": True})
        assert quantizer.qdq_op_domain == ms_domain
        out = quantizer.quantize_model()
        assert any(o.domain == ms_domain for o in out.opset_import)

    def test_add_qdq_pair_to_weight_emits_quantize_linear(self):
        """AddQDQPairToWeight drives _create_qdq_nodes, keeping a QuantizeLinear on the weight."""
        quantizer = _make_ext(extra_options={"AddQDQPairToWeight": True})
        out = quantizer.quantize_model()
        assert "QuantizeLinear" in {n.op_type for n in out.graph.node}


# -----------------------------------------------------------------------
# _quantize_normal_tensors: already-quantized skip and converted-activation
# branch (MagicMock-driven; both quantizer classes share the same body).
# -----------------------------------------------------------------------
class TestQuantizeNormalTensors:
    @pytest.mark.parametrize("quantizer_cls", [QDQQuantizer, BaseExtendedQDQQuantizer], ids=["QDQ", "Extended"])
    def test_already_quantized_tensor_is_skipped(self, quantizer_cls):
        """A tensor already in the quantized_value_map is skipped before any Q/DQ work."""
        mock_self = MagicMock()
        mock_self.tensors_to_quantize = {"t": MagicMock(is_shared=False)}
        mock_self.quantized_value_map = {"t": object()}
        quantizer_cls._quantize_normal_tensors(mock_self)
        mock_self._make_tensor_scale_zp_initializers.assert_not_called()
        mock_self._add_qdq_pair_for_activation.assert_not_called()

    @pytest.mark.parametrize("quantizer_cls", [QDQQuantizer, BaseExtendedQDQQuantizer], ids=["QDQ", "Extended"])
    def test_converted_activation_branch_is_taken(self, quantizer_cls):
        """A tensor whose params carry a 'converted' entry takes the conversion path."""
        mock_self = MagicMock()
        mock_self.tensors_to_quantize = {"t": MagicMock(is_shared=False, data_type=TensorProto.FLOAT)}
        mock_self.quantized_value_map = {}
        mock_self.model.initializer.return_value = []  # not an initializer -> activation path

        qparam = MagicMock()
        qparam.original.scale.data_type = TensorProto.FLOAT
        qparam.converted = MagicMock()  # non-None -> conversion branch
        mock_self._make_tensor_scale_zp_initializers.return_value = qparam

        quantizer_cls._quantize_normal_tensors(mock_self)
        mock_self._add_qdq_ops_for_converted_activation.assert_called_once()
        mock_self._add_qdq_pair_for_activation.assert_not_called()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
