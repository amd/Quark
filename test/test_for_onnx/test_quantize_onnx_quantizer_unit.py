#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for quark.onnx.quantizers.onnx_quantizer.ExtendedONNXQuantizer.

Each quantizer is built from an in-memory single-Conv model with an explicit
TensorsData range, so no calibration reader or disk round-trip is needed. Tests
target the quantizer's own control-flow branches (not just its callers).
"""

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from onnxruntime.quantization.base_quantizer import QuantizationParams
from onnxruntime.quantization.calibrate import TensorData, TensorsData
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
from quark.onnx.quantizers.onnx_quantizer import ExtendedONNXQuantizer, ONNXQuantizer

INPUT_SHAPE = [1, 2, 4, 4]
OUTPUT_SHAPE = [1, 3, 4, 4]
WEIGHT_SHAPE = [3, 2, 3, 3]  # [out_channels, in_channels, kh, kw]
BIAS_SHAPE = [3]


def _build_conv_model(
    with_qdq: bool = False,
    with_infer_metadata: bool = False,
    with_ms_opset: bool = False,
) -> onnx.ModelProto:
    """Single-Conv float model with optional variations.

    with_qdq: prepend a QuantizeLinear/DequantizeLinear pair (has_QDQ_nodes True).
    with_infer_metadata: run shape inference + stamp onnx.infer so the ctor skips reload.
    with_ms_opset: pre-register the com.microsoft opset so injection is a no-op.
    """
    rng = np.random.default_rng(seed=0)
    weight = (rng.random(WEIGHT_SHAPE) * 0.1).astype(np.float32)
    bias = rng.random(BIAS_SHAPE).astype(np.float32)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, INPUT_SHAPE)
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, OUTPUT_SHAPE)
    w_init = helper.make_tensor("w", TensorProto.FLOAT, WEIGHT_SHAPE, weight.flatten().tolist())
    b_init = helper.make_tensor("b", TensorProto.FLOAT, BIAS_SHAPE, bias.tolist())

    nodes = []
    initializers = [w_init, b_init]
    conv_input = "x"
    if with_qdq:
        initializers.append(helper.make_tensor("xs", TensorProto.FLOAT, [], [0.1]))
        initializers.append(helper.make_tensor("xz", TensorProto.INT8, [], [0]))
        nodes.append(helper.make_node("QuantizeLinear", ["x", "xs", "xz"], ["xq"]))
        nodes.append(helper.make_node("DequantizeLinear", ["xq", "xs", "xz"], ["xd"]))
        conv_input = "xd"

    nodes.append(helper.make_node("Conv", [conv_input, "w", "b"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]))
    graph = helper.make_graph(nodes, "conv_graph", [x], [y], initializer=initializers)
    opset_imports = [helper.make_opsetid("", 17)]
    if with_ms_opset:
        opset_imports.append(helper.make_opsetid(ms_domain, 1))
    model = helper.make_model(graph, opset_imports=opset_imports, ir_version=10)
    if with_infer_metadata:
        model = onnx.shape_inference.infer_shapes(model)
        entry = model.metadata_props.add()
        entry.key = "onnx.infer"
        entry.value = "onnxruntime.quant"
    return model


def _build_gemm_model() -> onnx.ModelProto:
    """Minimal Gemm (Y = X @ W + B) used to observe replace_gemm_with_matmul."""
    rng = np.random.default_rng(seed=0)
    weight = (rng.random((4, 3)) * 0.1).astype(np.float32)
    bias = rng.random(3).astype(np.float32)
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    y = helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])
    w_init = helper.make_tensor("w", TensorProto.FLOAT, [4, 3], weight.flatten().tolist())
    b_init = helper.make_tensor("b", TensorProto.FLOAT, [3], bias.tolist())
    gemm = helper.make_node("Gemm", ["x", "w", "b"], ["y"], alpha=1.0, beta=1.0, transA=0, transB=0)
    graph = helper.make_graph([gemm], "gemm_graph", [x], [y], initializer=[w_init, b_init])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)


def _tensors_range() -> TensorsData:
    """Per-tensor calibration range [min, max] used to derive scale/zero-point."""
    data = {
        "x": TensorData(lowest=np.float32(-1.0), highest=np.float32(1.0)),
        "xd": TensorData(lowest=np.float32(-1.0), highest=np.float32(1.0)),
        "y": TensorData(lowest=np.float32(-5.0), highest=np.float32(5.0)),
    }
    return TensorsData(PowerOfTwoMethod.NonOverflow, data)


def _make_quantizer(
    *,
    model: onnx.ModelProto | None = None,
    per_channel: bool = False,
    static: bool = True,
    weight_qType=QuantType.QInt8,
    activation_qType=QuantType.QInt8,
    tensors_range: TensorsData | None = None,
    extra_options: dict | None = None,
) -> ExtendedONNXQuantizer:
    """Factory centralizing the verbose ctor; tests override only what they need."""
    return ExtendedONNXQuantizer(
        model=model if model is not None else _build_conv_model(),
        per_channel=per_channel,
        reduce_range=False,
        mode=QuantizationMode.QLinearOps,
        static=static,
        weight_qType=weight_qType,
        activation_qType=activation_qType,
        tensors_range=tensors_range if tensors_range is not None else _tensors_range(),
        nodes_to_quantize=[],
        nodes_to_exclude=[],
        op_types_to_quantize=["Conv"],
        calibrate_method=PowerOfTwoMethod.NonOverflow,
        extra_options=extra_options or {},
    )


def _override_helper(mapping: dict) -> TensorQuantOverridesHelper:
    """Build a TensorQuantOverridesHelper for tests.

    :param mapping: Tensor name -> quantization override specification.
    :return: Helper initialized with the provided mapping.
    """
    return TensorQuantOverridesHelper(mapping)


def _weight_initializer(quantizer: ExtendedONNXQuantizer):
    """Return the weight initializer named 'w' from the quantizer's model.

    :param quantizer: Quantizer whose model holds the initializers.
    :return: The initializer tensor named 'w'.
    """
    return next(i for i in quantizer.model.initializer() if i.name == "w")


@pytest.fixture
def quantizer() -> ExtendedONNXQuantizer:
    """Default quantizer: single-Conv float graph, INT8 static. Fresh per test."""
    return _make_quantizer()


@pytest.fixture
def per_channel_quantizer() -> ExtendedONNXQuantizer:
    """Per-channel quantizer: single-Conv float graph with per-channel quantization enabled."""
    return _make_quantizer(per_channel=True)


@pytest.fixture
def conv_node(quantizer: ExtendedONNXQuantizer):
    """Provide the Conv node from the quantizer's model graph for node-level tests.

    :param quantizer: The default ExtendedONNXQuantizer fixture.
    :return: The first (Conv) node of the quantizer's model graph.
    """
    return quantizer.model.model.graph.node[0]


# Target: ExtendedONNXQuantizer.quantize_model / quantize_bias_static
class TestQuantizeModelEndToEnd:
    def test_quantize_model_produces_expected_graph(self, quantizer):
        """A single quantize_model run is asserted from three angles (all share one pass)."""
        from quark.onnx.quantization.quant_utils import __producer__

        out = quantizer.quantize_model()

        # Emitted op types: QuantizeLinear -> QLinearConv -> DequantizeLinear.
        op_types = [n.op_type for n in out.graph.node]
        assert "QuantizeLinear" in op_types
        assert "QLinearConv" in op_types
        assert "DequantizeLinear" in op_types

        # Weight packed as INT8; weight/bias/input registered in quantized_value_map.
        by_name = {i.name: i for i in out.graph.initializer}
        assert by_name["w_quantized"].data_type == TensorProto.INT8
        assert "b" in quantizer.quantized_value_map
        assert "x" in quantizer.quantized_value_map

        # Producer metadata stamped.
        assert out.producer_name == __producer__

    def test_quantize_bias_static_returns_cached_name_on_second_call(self, quantizer):
        """Second call for the same bias hits the already-in-map early return."""
        quantizer.quantize_model()
        cached = quantizer.quantized_value_map["b"].q_name
        again = quantizer.quantize_bias_static("b", "x", "w")
        assert again == cached

    def test_quantize_bias_static_uses_input_from_quantization_params(self, quantizer):
        """Bias quant resolves the input scale from quantization_params when not yet in the map."""
        w = _weight_initializer(quantizer)
        quantizer.quantize_initializer(w, TensorProto.INT8, PowerOfTwoMethod.NonOverflow)
        assert "x" not in quantizer.quantized_value_map
        assert "x" in quantizer.quantization_params
        q_bias = quantizer.quantize_bias_static("b", "x", "w")
        assert q_bias == "b_quantized"
        assert "b" in quantizer.quantized_value_map

    def test_enable_subgraph_routes_nodes_through_subgraph_quantizer(self, monkeypatch):
        """Verify that a regular Conv model can still be quantized to QLinearConv with EnableSubgraph enabled.
        The model contains no subgraph, and the assertions do not check whether the dispatch method was called.
        """
        quantizer = _make_quantizer(extra_options={"EnableSubgraph": True})
        assert quantizer.enable_subgraph_quantization is True
        original_op_types = [n.op_type for n in quantizer.model.nodes()]
        seen_op_types = []
        original = quantizer.quantize_node_with_sub_graph

        def _spy(node):
            seen_op_types.append(node.op_type)
            return original(node)

        monkeypatch.setattr(quantizer, "quantize_node_with_sub_graph", _spy)
        out = quantizer.quantize_model()
        assert seen_op_types == original_op_types
        assert "QLinearConv" in [n.op_type for n in out.graph.node]

    def test_quantize_model_injects_ms_domain_when_microsoft_nodes_present(self, quantizer):
        """A com.microsoft node in new_nodes forces ms_domain into opset_import."""
        quantizer.new_nodes.append(helper.make_node("MyMSOp", ["x"], ["ms_out"], domain="com.microsoft"))
        assert not any(o.domain == ms_domain for o in quantizer.model.model.opset_import)
        out = quantizer.quantize_model()
        assert any(o.domain == ms_domain for o in out.opset_import)

    def test_quantize_model_keeps_single_ms_opset_when_already_present(self):
        """ms_domain already present -> injection adds no duplicate."""
        quantizer = _make_quantizer(model=_build_conv_model(with_ms_opset=True))
        quantizer.new_nodes.append(helper.make_node("MyMSOp", ["x"], ["ms_out"], domain="com.microsoft"))
        out = quantizer.quantize_model()
        assert len([o for o in out.opset_import if o.domain == ms_domain]) == 1

    def test_child_quantizer_skips_initializer_cleanup(self, quantizer):
        """Non-None parent makes quantize_model skip clean_initializers (float 'w' remains)."""
        quantizer.parent = object()
        out = quantizer.quantize_model()
        assert "w" in [i.name for i in out.graph.initializer]


# Target: ExtendedONNXQuantizer._get_quantization_params
class TestGetQuantizationParams:
    @pytest.mark.parametrize(
        ("zero_point_type", "expected_zp_dtype"),
        [
            (ExtendedQuantType.QFloat16, TensorProto.FLOAT16),
            (ExtendedQuantType.QBFloat16, TensorProto.BFLOAT16),
        ],
        ids=["QFloat16", "QBFloat16"],
    )
    def test_float_family_zero_point_and_scale_shortcut(self, quantizer, zero_point_type, expected_zp_dtype):
        """QFloat16/QBFloat16 take the fixed (zp=0, scale=1) shortcut; zp dtype follows qType."""
        rc, scale_name, zp_name, _, _ = quantizer._get_quantization_params("tensorA", zero_point_type=zero_point_type)
        assert rc is True
        assert scale_name == "tensorA_scale"
        assert zp_name == "tensorA_zero_point"
        scale_init = next(i for i in quantizer.model.initializer() if i.name == "tensorA_scale")
        assert scale_init.data_type == TensorProto.FLOAT
        assert np.isclose(float(onnx.numpy_helper.to_array(scale_init).ravel()[0]), 1.0)
        zp_init = next(i for i in quantizer.model.initializer() if i.name == "tensorA_zero_point")
        assert zp_init.data_type == expected_zp_dtype
        assert float(onnx.numpy_helper.to_array(zp_init).ravel()[0]) == 0.0

    def test_missing_param_returns_false_tuple(self, quantizer):
        """Tensor absent from quantization_params -> (False, '', '', '', '') sentinel."""
        assert quantizer._get_quantization_params("does_not_exist") == (False, "", "", "", "")

    def test_non_quantization_params_type_raises(self, quantizer):
        """params not a QuantizationParams -> TypeError guard."""
        quantizer.quantization_params["bad"] = {"zero_point": 0, "scale": 1.0}
        with pytest.raises(TypeError):
            quantizer._get_quantization_params("bad")

    def test_params_with_wrong_length_raises(self, quantizer):
        """QuantizationParams missing quant_type (len != 3) -> ValueError guard."""
        quantizer.quantization_params["shorty"] = QuantizationParams(
            zero_point=np.array([0], dtype=np.int8),
            scale=np.array([0.1], dtype=np.float32),
        )
        with pytest.raises(ValueError):
            quantizer._get_quantization_params("shorty")

    def test_explicit_use_scale_and_zeropoint_path(self, quantizer):
        """use_scale/use_zeropoint take the else-branch; scale cast to the params dtype."""
        rc, scale_name, zp_name, _, _ = quantizer._get_quantization_params(
            "x", use_scale=np.float32(0.5), use_zeropoint=np.int8(0)
        )
        assert rc is True
        scale_init = next(i for i in quantizer.model.initializer() if i.name == "x_scale")
        assert scale_init.data_type == TensorProto.FLOAT
        arr = onnx.numpy_helper.to_array(scale_init)
        assert np.isclose(float(arr.ravel()[0]), 0.5)

    @pytest.mark.parametrize(
        "call_kwargs",
        [
            pytest.param({}, id="from_params"),
            pytest.param(
                {"use_scale": np.array([0.1], dtype=np.float32), "use_zeropoint": np.int8(0)},
                id="use_scale_cast",
            ),
        ],
    )
    def test_float16_scale_initializer_dtype(self, quantizer, call_kwargs):
        """float16 params scale -> FLOAT16 scale init, via auto-read and float32 use_scale cast."""
        quantizer.quantization_params["fp16t"] = QuantizationParams(
            zero_point=np.array([0], dtype=np.int8),
            scale=np.array([0.1], dtype=np.float16),
            quant_type=TensorProto.INT8,
        )
        _, scale_name, *_ = quantizer._get_quantization_params("fp16t", **call_kwargs)
        scale_init = next(i for i in quantizer.model.initializer() if i.name == scale_name)
        assert scale_init.data_type == TensorProto.FLOAT16

    @pytest.mark.parametrize(
        "call_kwargs",
        [
            pytest.param({"zero_point_type": QuantType.QInt8}, id="params_path"),
            pytest.param(
                {"use_scale": np.float32(0.3), "use_zeropoint": np.int8(2), "zero_point_type": QuantType.QInt8},
                id="use_scale_path",
            ),
        ],
    )
    def test_explicit_zero_point_type(self, quantizer, call_kwargs):
        """Explicit zero_point_type resolves to INT8 on both params and use_scale paths."""
        rc, _, zp_name, _, _ = quantizer._get_quantization_params("x", **call_kwargs)
        assert rc is True
        zp_init = next(i for i in quantizer.model.initializer() if i.name == zp_name)
        assert zp_init.data_type == TensorProto.INT8

    def test_use_scale_path_without_scale_key_skips_dtype_cast(self, quantizer):
        """use_scale path with no 'scale' key skips the dtype re-cast (source 323->326)."""
        quantizer.quantization_params["nosc"] = QuantizationParams(
            zero_point=np.array([0], dtype=np.int8), quant_type=TensorProto.INT8
        )
        assert "scale" not in quantizer.quantization_params["nosc"]
        rc, scale_name, *_ = quantizer._get_quantization_params(
            "nosc", use_scale=np.float32(0.2), use_zeropoint=np.int8(0)
        )
        assert rc is True
        scale_init = next(i for i in quantizer.model.initializer() if i.name == scale_name)
        assert scale_init.data_type == TensorProto.FLOAT


# Target: ExtendedONNXQuantizer.quantize_weight_per_channel / quantize_weight
class TestQuantizeWeightPerChannel:
    def test_per_channel_packing_produces_channelwise_scale(self, per_channel_quantizer):
        """Full per-channel path packs one scale/zero-point per output channel."""
        q_name, zp_name, scale_name = per_channel_quantizer.quantize_weight_per_channel(
            "w", TensorProto.INT8, 0, PowerOfTwoMethod.NonOverflow
        )
        assert (q_name, zp_name, scale_name) == ("w_quantized", "w_zero_point", "w_scale")
        scale_init = next(i for i in per_channel_quantizer.model.initializer() if i.name == "w_scale")
        assert list(scale_init.dims) == [WEIGHT_SHAPE[0]]  # axis 0 -> 3 channels
        q_init = next(i for i in per_channel_quantizer.model.initializer() if i.name == "w_quantized")
        assert list(q_init.dims) == WEIGHT_SHAPE
        assert q_init.data_type == TensorProto.INT8

    def test_per_channel_returns_cached_value_on_second_call(self, per_channel_quantizer):
        """Weight already in quantized_value_map returns cached names, no new initializers."""
        first = per_channel_quantizer.quantize_weight_per_channel(
            "w", TensorProto.INT8, 0, PowerOfTwoMethod.NonOverflow
        )
        n_inits = len(per_channel_quantizer.model.initializer())
        second = per_channel_quantizer.quantize_weight_per_channel(
            "w", TensorProto.INT8, 0, PowerOfTwoMethod.NonOverflow
        )
        assert first == second
        assert len(per_channel_quantizer.model.initializer()) == n_inits

    def test_per_channel_non_initializer_raises(self, per_channel_quantizer):
        """Non-initializer name -> ValueError with the name interpolated into the message."""
        with pytest.raises(ValueError, match="not_an_initializer is not an initializer"):
            per_channel_quantizer.quantize_weight_per_channel(
                "not_an_initializer", TensorProto.INT8, 0, PowerOfTwoMethod.NonOverflow
            )

    def test_quantize_weight_routes_to_per_channel_on_op_level(self, per_channel_quantizer):
        """quantize_weight with op_level_per_channel drives the per-channel initializer branch."""
        conv = per_channel_quantizer.model.model.graph.node[0]
        q_names, zp_names, scale_names, _ = per_channel_quantizer.quantize_weight(
            conv, [1], op_level_per_channel=True, axis=0
        )
        assert q_names == ["w_quantized"]
        scale_init = next(i for i in per_channel_quantizer.model.initializer() if i.name == scale_names[0])
        assert list(scale_init.dims) == [WEIGHT_SHAPE[0]]

    def test_per_channel_keep_float_weight_skips_packing(self, per_channel_quantizer):
        """keep_float_weight=True packs scale/zp but not the quantized weight (source 780->788)."""
        q_name, zp_name, scale_name = per_channel_quantizer.quantize_weight_per_channel(
            "w", TensorProto.INT8, 0, PowerOfTwoMethod.NonOverflow, keep_float_weight=True
        )
        names = [i.name for i in per_channel_quantizer.model.initializer()]
        assert scale_name in names
        assert zp_name in names
        assert q_name not in names


# Target: ExtendedONNXQuantizer.calculate_quantization_params
class TestCalculateQuantizationParams:
    def test_scale_and_zero_point_override(self, quantizer):
        """Overriding both scale and zero_point uses them verbatim."""
        quantizer.tensor_quant_overrides = _override_helper(
            {"x": [{"scale": np.array([0.02], dtype=np.float32), "zero_point": np.array([1], dtype=np.int8)}]}
        )
        params = quantizer.calculate_quantization_params()
        assert np.isclose(float(np.asarray(params["x"]["scale"]).ravel()[0]), 0.02)
        assert int(np.asarray(params["x"]["zero_point"]).ravel()[0]) == 1

    @pytest.mark.parametrize(
        "quant_type",
        [QuantType.QInt8, ExtendedQuantType.QFloat16],
        ids=["QInt8_compute_scale_zp", "QFloat16_compute_scale_zp_fp"],
    )
    def test_quant_type_override(self, quantizer, quant_type):
        """Integer quant_type -> compute_scale_zp; float -> compute_scale_zp_fp."""
        quantizer.tensor_quant_overrides = _override_helper({"x": [{"quant_type": quant_type}]})
        params = quantizer.calculate_quantization_params()
        assert "x" in params
        assert params["x"]["quant_type"] == quant_type.tensor_type

    def test_non_tensordata_range_raises(self, quantizer):
        """A non-TensorData range entry -> TypeError."""
        quantizer.tensors_range = {"x": ("not", "tensordata")}
        with pytest.raises(TypeError):
            quantizer.calculate_quantization_params()

    def test_none_tensors_range_returns_none(self, quantizer):
        """No tensors_range -> params are None."""
        quantizer.tensors_range = None
        assert quantizer.calculate_quantization_params() is None


# Target: ExtendedONNXQuantizer.__init__ options / has_QDQ_nodes
class TestConstructorOptions:
    @pytest.mark.parametrize(
        ("extra_options", "attr", "expected"),
        [
            ({}, "use_qdq_vitis_custom_ops", True),
            ({"UseQDQVitisCustomOps": False}, "use_qdq_vitis_custom_ops", False),
            ({}, "use_power_of_2_scale", True),
            ({"UsePowerOf2Scale": False}, "use_power_of_2_scale", False),
        ],
        ids=[
            "UseQDQVitisCustomOps_default",
            "UseQDQVitisCustomOps_false",
            "UsePowerOf2Scale_default",
            "UsePowerOf2Scale_false",
        ],
    )
    def test_bool_extra_option_default_and_override(self, extra_options, attr, expected):
        """Bool extra_options default to True; explicit False lands on the attribute."""
        quantizer = _make_quantizer(extra_options=extra_options)
        assert getattr(quantizer, attr) is expected

    def test_dynamic_mode_replaces_gemm_with_matmul(self):
        """static=False rewrites Gemm into MatMul; static=True leaves Gemm in place."""
        static_q = _make_quantizer(model=_build_gemm_model(), static=True)
        static_ops = [n.op_type for n in static_q.model.model.graph.node]
        assert "Gemm" in static_ops
        assert "MatMul" not in static_ops

        dynamic_q = _make_quantizer(model=_build_gemm_model(), static=False)
        dynamic_ops = [n.op_type for n in dynamic_q.model.model.graph.node]
        assert "Gemm" not in dynamic_ops
        assert "MatMul" in dynamic_ops

    def test_has_qdq_nodes_warns_on_already_quantized_model(self):
        """A model with QDQ nodes hits the already-quantized warning path (non-fatal)."""
        quantizer = _make_quantizer(model=_build_conv_model(with_qdq=True))
        assert quantizer.has_QDQ_nodes() is True
        assert quantizer.quantize_model() is not None

    def test_existing_infer_metadata_skips_reload(self):
        """A model with onnx.infer metadata skips save_and_reload; value_info stays available."""
        quantizer = _make_quantizer(model=_build_conv_model(with_infer_metadata=True))
        assert "x" in quantizer.value_infos
        out = quantizer.quantize_model()
        assert "QLinearConv" in [n.op_type for n in out.graph.node]


def _quantize_inputs(quantizer, node, indices):
    """Call the name-mangled ExtendedONNXQuantizer.__quantize_inputs helper.

    :param quantizer: An ExtendedONNXQuantizer instance.
    :param node: The ONNX node whose inputs are to be quantized.
    :param indices: Input indices to quantize.
    :return: Tuple of (q_names, zp_names, scale_names, nodes) -- the quantized
        input names, zero-point names, scale names, and the new ONNX nodes.
    """
    return quantizer._ExtendedONNXQuantizer__quantize_inputs(node, indices)


# Target: ExtendedONNXQuantizer.__quantize_inputs
class TestQuantizeInputs:
    def test_activation_input_inserts_quantize_linear(self, quantizer, conv_node):
        """Non-initializer activation takes the contains_tensor path and emits QuantizeLinear."""
        q_names, zp_names, scale_names, nodes = _quantize_inputs(quantizer, conv_node, [0])
        assert q_names == ["x_quantized"]
        assert scale_names == ["x_scale"]
        assert [n.op_type for n in nodes] == ["QuantizeLinear"]

    def test_already_quantized_input_returns_cached_names(self, quantizer, conv_node):
        """Input already in quantized_value_map short-circuits to its stored names."""
        quantizer.quantized_value_map["x"] = QuantizedValue(
            "x", "x_q", "x_scale_c", "x_zp_c", QuantizedValueType.Input, None
        )
        q_names, zp_names, scale_names, nodes = _quantize_inputs(quantizer, conv_node, [0])
        assert q_names == ["x_q"]
        assert scale_names == ["x_scale_c"]
        assert zp_names == ["x_zp_c"]
        assert nodes == []

    def test_empty_input_name_yields_empty_placeholders(self, quantizer):
        """An empty (optional) input name produces empty placeholders."""
        node = helper.make_node("Conv", ["x", "", ""], ["y_opt"])
        q_names, zp_names, scale_names, _ = _quantize_inputs(quantizer, node, [1])
        assert q_names == [""]
        assert scale_names == [""]
        assert zp_names == [""]

    def test_invalid_tensor_name_raises(self, quantizer):
        """Input that is neither initializer, tracked tensor, nor parent-owned -> ValueError."""
        node = helper.make_node("Conv", ["ghost_tensor", "w", "b"], ["y_bad"])
        with pytest.raises(ValueError):
            _quantize_inputs(quantizer, node, [0])

    def test_tensor_names_fallback_when_shape_inference_missing(self, quantizer):
        """value_infos miss -> elem type falls back to self.tensor_names."""
        node = helper.make_node("Conv", ["x", "w", "b"], ["y_fb"])
        quantizer.value_infos.pop("x", None)
        quantizer.tensor_names["x"] = TensorProto.FLOAT
        q_names, _, _, nodes = _quantize_inputs(quantizer, node, [0])
        assert q_names == ["x_quantized"]
        assert [n.op_type for n in nodes] == ["QuantizeLinear"]

    def test_from_subgraph_appends_to_new_nodes(self, quantizer, conv_node):
        """from_subgraph=True pushes the QuantizeLinear into new_nodes, not the return list."""
        q_names, _, _, nodes = quantizer._ExtendedONNXQuantizer__quantize_inputs(conv_node, [0], from_subgraph=True)
        assert q_names == ["x_quantized"]
        assert nodes == []
        assert any(n.op_type == "QuantizeLinear" for n in quantizer.new_nodes)

    def test_reuse_existing_non_quantizelinear_node_uses_outputs(self, quantizer, conv_node):
        """A pre-existing <input>_QuantizeLinear that is not a QuantizeLinear reuses its outputs."""
        existing = helper.make_node(
            "VitisQuantizeLinear", ["x", "s", "z"], ["x_q", "x_s", "x_z"], name="x_QuantizeLinear"
        )
        quantizer.new_nodes.append(existing)
        q_names, zp_names, scale_names, _ = _quantize_inputs(quantizer, conv_node, [0])
        assert q_names == ["x_q"]
        assert scale_names == ["x_s"]
        assert zp_names == ["x_z"]

    def test_missing_calibration_data_returns_none_tuple(self):
        """Shape-known activation without calibration data -> (None, None, None, None) sentinel."""
        range_without_x = TensorsData(
            PowerOfTwoMethod.NonOverflow,
            {"y": TensorData(lowest=np.float32(-5.0), highest=np.float32(5.0))},
        )
        quantizer = _make_quantizer(tensors_range=range_without_x)
        assert "x" not in (quantizer.quantization_params or {})
        assert quantizer.contains_tensor("x")
        conv = quantizer.model.model.graph.node[0]
        assert _quantize_inputs(quantizer, conv, [0]) == (None, None, None, None)

    def test_parent_scope_recursion_returns_parent_names(self, quantizer):
        """A tensor owned only by the parent is resolved via parent.__quantize_inputs."""
        child = quantizer
        parent = _make_quantizer()
        child.parent = parent
        parent.quantized_value_map["x"] = QuantizedValue(
            "x", "x_pq", "x_pscale", "x_pzp", QuantizedValueType.Input, None
        )
        child.value_infos.pop("x", None)
        child.tensor_names.pop("x", None)
        child.generated_value_names.discard("x")
        assert not child.contains_tensor("x")
        node = helper.make_node("Conv", ["x", "w", "b"], ["y_child"])
        q_names, zp_names, scale_names, _ = _quantize_inputs(child, node, [0])
        assert q_names == ["x_pq"]
        assert scale_names == ["x_pscale"]
        assert zp_names == ["x_pzp"]


# Target: ExtendedONNXQuantizer.quantize_initializer
class TestQuantizeInitializer:
    def test_cached_value_returned_on_second_call(self, quantizer):
        """Already-quantized weight returns cached (q, zp, scale) names, no new initializers."""
        w = _weight_initializer(quantizer)
        first = quantizer.quantize_initializer(w, TensorProto.INT8, PowerOfTwoMethod.NonOverflow)
        n_inits = len(quantizer.model.initializer())
        second = quantizer.quantize_initializer(w, TensorProto.INT8, PowerOfTwoMethod.NonOverflow)
        assert first == second == ("w_quantized", "w_zero_point", "w_scale")
        assert len(quantizer.model.initializer()) == n_inits

    def test_int8_weight_initializer_is_packed(self, quantizer):
        """Integer path packs an INT8 weight of the original shape."""
        w = _weight_initializer(quantizer)
        q_name, _, _ = quantizer.quantize_initializer(w, TensorProto.INT8, PowerOfTwoMethod.NonOverflow)
        q_init = next(i for i in quantizer.model.initializer() if i.name == q_name)
        assert q_init.data_type == TensorProto.INT8
        assert list(q_init.dims) == WEIGHT_SHAPE

    def test_float16_weight_initializer_branch(self):
        """Float qType packs via ONNX_FP_QTYPES_LIST as a raw FLOAT16 tensor."""
        quantizer = _make_quantizer(
            weight_qType=ExtendedQuantType.QFloat16, activation_qType=ExtendedQuantType.QFloat16
        )
        w = _weight_initializer(quantizer)
        q_name, _, _ = quantizer.quantize_initializer(w, TensorProto.FLOAT16, PowerOfTwoMethod.NonOverflow)
        q_init = next(i for i in quantizer.model.initializer() if i.name == q_name)
        assert q_init.data_type == TensorProto.FLOAT16
        assert list(q_init.dims) == WEIGHT_SHAPE

    @pytest.mark.parametrize(
        ("activation_qType", "expected_zp_dtype"),
        [
            (ExtendedQuantType.QBFP, TensorProto.FLOAT),
            (QuantType.QInt8, TensorProto.INT8),
            (ExtendedQuantType.QFloat16, TensorProto.FLOAT16),
        ],
        ids=["act_BFP", "act_QInt8", "act_QFloat16"],
    )
    def test_bfp_weight_zero_point_dtype(self, activation_qType, expected_zp_dtype):
        """BFP weight zero-point dtype follows the activation qType; the weight stays FLOAT."""
        quantizer = _make_quantizer(weight_qType=ExtendedQuantType.QBFP, activation_qType=activation_qType)
        w = _weight_initializer(quantizer)
        q_name, zp_name, _ = quantizer.quantize_initializer(w, TensorProto.UNDEFINED, PowerOfTwoMethod.NonOverflow)
        zp_init = next(i for i in quantizer.model.initializer() if i.name == zp_name)
        assert zp_init.data_type == expected_zp_dtype
        q_init = next(i for i in quantizer.model.initializer() if i.name == q_name)
        assert q_init.data_type == TensorProto.FLOAT

    def test_keep_float_weight_does_not_pack_quantized_weight(self, quantizer):
        """keep_float_weight=True registers scale/zp but skips the quantized weight (source 660->682)."""
        w = _weight_initializer(quantizer)
        q_name, zp_name, scale_name = quantizer.quantize_initializer(
            w, TensorProto.INT8, PowerOfTwoMethod.NonOverflow, keep_float_weight=True
        )
        names = [i.name for i in quantizer.model.initializer()]
        assert scale_name in names
        assert zp_name in names
        assert q_name not in names


# Target: ExtendedONNXQuantizer (thin subclass ctor)
class TestPlainONNXQuantizer:
    def test_constructs_and_forwards_to_base(self):
        """The thin ONNXQuantizer wrapper constructs via the base __init__ path."""
        quantizer = ONNXQuantizer(
            model=_build_conv_model(),
            per_channel=False,
            reduce_range=False,
            mode=QuantizationMode.QLinearOps,
            static=True,
            weight_qType=QuantType.QInt8,
            activation_qType=QuantType.QInt8,
            tensors_range=None,
            nodes_to_quantize=[],
            nodes_to_exclude=[],
            op_types_to_quantize=["Conv"],
            extra_options={},
        )
        assert isinstance(quantizer, ONNXQuantizer)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
