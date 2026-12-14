#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for RefineBF16RoundingMode and RemoveQDQConvSilu post-processing options.

Float model topology (built directly in ONNX, no PyTorch export):
  input [1,3,32,32]
    -> Conv1 (3->16, 3x3, pad=1)    [1,16,32,32]
    -> Conv2 (16->32, 3x3, pad=1)   [1,32,32,32]
    -> AvgPool (2x2, stride=2)      [1,32,16,16]
    -> Conv3 (32->32, 3x3, pad=1)   [1,32,16,16]   <- SiLU follows
    -> Sigmoid                       [1,32,16,16]
    -> Mul (SiLU = x * Sigmoid(x))  [1,32,16,16]
    -> Conv4 (32->16, 1x1)          [1,16,16,16]
    -> output

refine_bf16_rounding_mode behaviour tested here:

  Pass 1 — weight/bias BFP:
    weight BFP → cbfp=1, crm=3
    bias   BFP → cbfp=2, crm=3

  Pass 2 — activation BFP:
    Rule 1: producer is a compute node (Conv/ConvTranspose)
      → crm=0; cbfp=1 if consumer is compute, else cbfp=2
    Rule 2: producer is a fused op (Add/Relu/AveragePool/Mul/…) that itself
      follows a compute node (traced back through quant/BFP nodes)
      → crm=0; cbfp=1 if consumer is compute, else cbfp=2
    BFP nodes whose producer is a graph input (no node entry in the graph)
      are NOT modified.

  Concrete expectations for the quantized conv_silu model:
    input_DequantizeLinear        → not modified (graph-input producer)
    conv1_out_DequantizeLinear    → Rule 1, consumer=Conv2  → cbfp=1, crm=0
    conv2_out_DequantizeLinear    → Rule 1, consumer=AvgPool → cbfp=2, crm=0
    pool_out_DequantizeLinear     → Rule 2 (AvgPool←Conv2), consumer=Conv3 → cbfp=1, crm=0
    conv3_out_DequantizeLinear    → Rule 1, consumers=Sigmoid/Mul → cbfp=2, crm=0
    silu_out_DequantizeLinear     → Rule 2 (Mul←Conv3 chain), consumer=Conv4 → cbfp=1, crm=0
    output_DequantizeLinear       → Rule 1, no compute consumer → cbfp=2, crm=0
"""

import unittest
from pathlib import Path

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper
from onnx import TensorProto

import quark.onnx.utils.model_utils as _model_utils_mod
from quark.common.utils.testing_utils import use_temporary_directory
from quark.onnx import CalibrationMethod, ExtendedQuantFormat, ExtendedQuantType, ModelQuantizer
from quark.onnx.quantization.config.config import Config, QuantizationConfig
from quark.onnx.utils.model_utils import refine_bf16_rounding_mode, remove_qdq_conv_silu

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------
_BFP_OP = "BFPQuantizeDequantize"
_INPUT_SHAPE = (1, 3, 32, 32)
_DEFAULT_MX6_PARAMS = {
    "bfp_method": "to_bfp_prime",
    "axis": 1,
    "bit_width": 13,
    "block_size": 16,
    "sub_block_size": 2,
    "sub_block_shift_bits": 1,
    "rounding_mode": 2,
}


# ---------------------------------------------------------------------------
# Float model builder
# ---------------------------------------------------------------------------


def _conv_weight(out_ch: int, in_ch: int, kh: int, kw: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0, 0.1, (out_ch, in_ch, kh, kw)).astype(np.float32)


def _conv_bias(out_ch: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed + 100).normal(0, 0.01, (out_ch,)).astype(np.float32)


def build_conv_silu_model() -> onnx.ModelProto:
    """Build the 4-conv + SiLU float ONNX model."""
    inits = [
        onnx.numpy_helper.from_array(_conv_weight(16, 3, 3, 3, 1), "conv1.weight"),
        onnx.numpy_helper.from_array(_conv_bias(16, 1), "conv1.bias"),
        onnx.numpy_helper.from_array(_conv_weight(32, 16, 3, 3, 2), "conv2.weight"),
        onnx.numpy_helper.from_array(_conv_bias(32, 2), "conv2.bias"),
        onnx.numpy_helper.from_array(_conv_weight(32, 32, 3, 3, 3), "conv3.weight"),
        onnx.numpy_helper.from_array(_conv_bias(32, 3), "conv3.bias"),
        onnx.numpy_helper.from_array(_conv_weight(16, 32, 1, 1, 4), "conv4.weight"),
        onnx.numpy_helper.from_array(_conv_bias(16, 4), "conv4.bias"),
    ]
    nodes = [
        onnx.helper.make_node(
            "Conv", ["input", "conv1.weight", "conv1.bias"], ["conv1_out"], name="Conv1", pads=[1, 1, 1, 1]
        ),
        onnx.helper.make_node(
            "Conv", ["conv1_out", "conv2.weight", "conv2.bias"], ["conv2_out"], name="Conv2", pads=[1, 1, 1, 1]
        ),
        onnx.helper.make_node(
            "AveragePool", ["conv2_out"], ["pool_out"], name="AvgPool", kernel_shape=[2, 2], strides=[2, 2]
        ),
        onnx.helper.make_node(
            "Conv", ["pool_out", "conv3.weight", "conv3.bias"], ["conv3_out"], name="Conv3", pads=[1, 1, 1, 1]
        ),
        onnx.helper.make_node("Sigmoid", ["conv3_out"], ["sigmoid_out"], name="Sigmoid"),
        onnx.helper.make_node("Mul", ["conv3_out", "sigmoid_out"], ["silu_out"], name="SiLU_Mul"),
        onnx.helper.make_node("Conv", ["silu_out", "conv4.weight", "conv4.bias"], ["output"], name="Conv4"),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        "conv_silu",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, list(_INPUT_SHAPE))],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 16, 16, 16])],
        initializer=inits,
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_int_attr(node: onnx.NodeProto, name: str) -> int | None:
    """Return the integer value of a named attribute on an ONNX node, or None if absent."""
    for a in node.attribute:
        if a.name == name and a.type in (1, 2):  # INT or FLOAT stored in .i
            return a.i
    return None


def _bfp_nodes(model: onnx.ModelProto) -> dict[str, onnx.NodeProto]:
    """Return all BFPQuantizeDequantize nodes in the model, keyed by node name."""
    return {n.name: n for n in model.graph.node if n.op_type == _BFP_OP}


def _run_quantization(model_path: str, output_path: str, extra_options: dict) -> onnx.ModelProto:
    """Quantize an ONNX model with QBFP/MX6 settings and return the loaded quantized model."""
    quant_config = QuantizationConfig(
        calibrate_method=CalibrationMethod.MinMax,
        quant_format=ExtendedQuantFormat.QDQ,
        activation_type=ExtendedQuantType.QBFP,
        weight_type=ExtendedQuantType.QBFP,
        extra_options={"UseRandomData": True, "BFPAttributes": {**_DEFAULT_MX6_PARAMS}, **extra_options},
    )
    ModelQuantizer(Config(global_quant_config=quant_config)).quantize_model(model_path, output_path, None)
    return onnx.load(output_path)


# ---------------------------------------------------------------------------
# Unit tests for refine_bf16_rounding_mode
# ---------------------------------------------------------------------------


class TestRefineBF16RoundingMode(unittest.TestCase):
    """Unit tests for the refine_bf16_rounding_mode post-processing function."""

    # ── Pass 1: weight / bias ────────────────────────────────────────────────

    @use_temporary_directory
    def test_weight_bfp_gets_cbfp1_crm3(self, tmpdir: str) -> None:
        """Weight BFP nodes (input[1] of Conv) get cbfp=1 and crm=3 (truncate)."""
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = refine_bf16_rounding_mode(model)

        bfp = _bfp_nodes(model)
        for name in (
            "conv1.weight_DequantizeLinear",
            "conv2.weight_DequantizeLinear",
            "conv3.weight_DequantizeLinear",
            "conv4.weight_DequantizeLinear",
        ):
            node = bfp[name]
            self.assertEqual(_get_int_attr(node, "convert_to_bfloat_before_bfp"), 1, msg=f"{name}: expected cbfp=1")
            self.assertEqual(
                _get_int_attr(node, "convert_to_bfloat_with_rounding_mode"), 3, msg=f"{name}: expected crm=3 (trunc)"
            )

    @use_temporary_directory
    def test_bias_bfp_gets_cbfp2_crm3(self, tmpdir: str) -> None:
        """Bias BFP nodes (input[2] of Conv) get cbfp=2 (bf16-only, skip BFP) and crm=3 (truncate)."""
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = refine_bf16_rounding_mode(model)

        bfp = _bfp_nodes(model)
        for name in (
            "conv1.bias_DequantizeLinear",
            "conv2.bias_DequantizeLinear",
            "conv3.bias_DequantizeLinear",
            "conv4.bias_DequantizeLinear",
        ):
            node = bfp[name]
            self.assertEqual(_get_int_attr(node, "convert_to_bfloat_before_bfp"), 2, msg=f"{name}: expected cbfp=2")
            self.assertEqual(
                _get_int_attr(node, "convert_to_bfloat_with_rounding_mode"), 3, msg=f"{name}: expected crm=3 (trunc)"
            )

    # ── Pass 2 Rule 1: producer is a compute node ────────────────────────────

    @use_temporary_directory
    def test_rule1_compute_output_feeding_compute_gets_cbfp1(self, tmpdir: str) -> None:
        """Rule 1: BFP after a compute node whose consumer is another compute node gets cbfp=1, crm=0."""
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = refine_bf16_rounding_mode(model)

        bfp = _bfp_nodes(model)
        # conv1_out_DequantizeLinear: producer=Conv1 (compute), consumer=Conv2 (compute)
        node = bfp["conv1_out_DequantizeLinear"]
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_before_bfp"), 1)
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_with_rounding_mode"), 0)

    @use_temporary_directory
    def test_rule1_compute_output_feeding_fused_gets_cbfp2(self, tmpdir: str) -> None:
        """Rule 1: BFP after a compute node whose consumer is a fused op (AvgPool) gets cbfp=2, crm=0."""
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = refine_bf16_rounding_mode(model)

        bfp = _bfp_nodes(model)
        # conv2_out_DequantizeLinear: producer=Conv2 (compute), consumer=AvgPool (fused, not compute)
        node = bfp["conv2_out_DequantizeLinear"]
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_before_bfp"), 2)
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_with_rounding_mode"), 0)

    @use_temporary_directory
    def test_rule1_compute_output_at_silu_gets_cbfp2(self, tmpdir: str) -> None:
        """Rule 1: BFP after Conv3 whose consumers are Sigmoid/Mul (not compute) gets cbfp=2, crm=0."""
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = refine_bf16_rounding_mode(model)

        bfp = _bfp_nodes(model)
        # conv3_out_DequantizeLinear: producer=Conv3 (compute), consumers=Sigmoid+Mul (neither compute)
        node = bfp["conv3_out_DequantizeLinear"]
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_before_bfp"), 2)
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_with_rounding_mode"), 0)

    @use_temporary_directory
    def test_rule1_graph_output_gets_cbfp2(self, tmpdir: str) -> None:
        """Rule 1: BFP at the graph output (Conv4 → output) gets cbfp=2 (no compute successor)."""
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = refine_bf16_rounding_mode(model)

        bfp = _bfp_nodes(model)
        node = bfp["output_DequantizeLinear"]
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_before_bfp"), 2)
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_with_rounding_mode"), 0)

    # ── Pass 2 Rule 2: producer is a fused node following a compute node ─────

    @use_temporary_directory
    def test_rule2_avgpool_after_conv_feeds_compute_gets_cbfp1(self, tmpdir: str) -> None:
        """Rule 2: BFP after AveragePool (which follows Conv2) feeding Conv3 gets cbfp=1, crm=0."""
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = refine_bf16_rounding_mode(model)

        bfp = _bfp_nodes(model)
        # pool_out_DequantizeLinear: producer=AvgPool (fused, follows Conv2), consumer=Conv3 (compute)
        node = bfp["pool_out_DequantizeLinear"]
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_before_bfp"), 1)
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_with_rounding_mode"), 0)

    @use_temporary_directory
    def test_rule2_mul_silu_after_compute_chain_feeds_compute_gets_cbfp1(self, tmpdir: str) -> None:
        """Rule 2: BFP after Mul (SiLU, follows compute chain) feeding Conv4 gets cbfp=1, crm=0."""
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = refine_bf16_rounding_mode(model)

        bfp = _bfp_nodes(model)
        # silu_out_DequantizeLinear: producer=Mul (fused, compute ancestor=Conv3), consumer=Conv4 (compute)
        node = bfp["silu_out_DequantizeLinear"]
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_before_bfp"), 1)
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_with_rounding_mode"), 0)

    # ── Graph-input BFP not modified ─────────────────────────────────────────

    @use_temporary_directory
    def test_graph_input_bfp_rule3(self, tmpdir: str) -> None:
        """Rule 3: BFP on graph input feeding Conv1 (compute) gets cbfp=1, crm=2.

        input_DequantizeLinear reads from the graph input tensor (no producing node),
        and its consumer is Conv1 (compute), so Rule 3 applies:
          convert_to_bfloat_before_bfp = 1, convert_to_bfloat_with_rounding_mode = 2
        """
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = refine_bf16_rounding_mode(model)

        node = _bfp_nodes(model)["input_DequantizeLinear"]
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_before_bfp"), 1)
        self.assertEqual(_get_int_attr(node, "convert_to_bfloat_with_rounding_mode"), 2)

    # ── End-to-end via extra_option ───────────────────────────────────────────

    @use_temporary_directory
    def test_refine_via_extra_option(self, tmpdir: str) -> None:
        """End-to-end: RefineBF16RoundingMode=True applies all attribute patches."""
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {"RefineBF16RoundingMode": True})

        bfp = _bfp_nodes(model)
        self.assertEqual(_get_int_attr(bfp["conv1.weight_DequantizeLinear"], "convert_to_bfloat_with_rounding_mode"), 3)
        self.assertEqual(_get_int_attr(bfp["output_DequantizeLinear"], "convert_to_bfloat_before_bfp"), 2)


# ---------------------------------------------------------------------------
# Unit tests for remove_qdq_conv_silu
# ---------------------------------------------------------------------------


class TestRemoveQDQConvSilu(unittest.TestCase):
    """Unit tests for the remove_qdq_conv_silu post-processing function."""

    @use_temporary_directory
    def test_bfp_around_sigmoid_present(self, tmpdir: str) -> None:
        """BFP node between Conv3 output and Sigmoid input is left in place.

        remove_qdq_conv_silu only removes quant nodes after Sigmoid's output
        (between sig_out and Mul). The pre-Sigmoid BFP node is not touched.
        """
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})

        self.assertIn("conv3_out_DequantizeLinear", _bfp_nodes(model))
        model = remove_qdq_conv_silu(model)
        self.assertIn(
            "conv3_out_DequantizeLinear",
            _bfp_nodes(model),
            "BFP node before Sigmoid is not removed by remove_qdq_conv_silu",
        )

    @use_temporary_directory
    def test_bfp_after_sigmoid_removed(self, tmpdir: str) -> None:
        """BFP node between Sigmoid output and SiLU Mul input is removed."""
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = remove_qdq_conv_silu(model)
        self.assertNotIn(
            "sigmoid_out_DequantizeLinear", _bfp_nodes(model), "BFP node after Sigmoid in SiLU must be removed"
        )

    @use_temporary_directory
    def test_sigmoid_reads_from_bfp_output(self, tmpdir: str) -> None:
        """After remove_qdq_conv_silu, Sigmoid still reads from the pre-Sigmoid BFP output.

        The pre-Sigmoid BFP node is not removed; only post-Sigmoid quant nodes
        (between sig_out and Mul) are removed.
        """
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = remove_qdq_conv_silu(model)

        sigmoid = next(n for n in model.graph.node if n.op_type == "Sigmoid")
        bfp_output = next(n.output[0] for n in model.graph.node if n.name == "conv3_out_DequantizeLinear")
        self.assertEqual(sigmoid.input[0], bfp_output, "Sigmoid reads from BFP output, not directly from conv3_out")

    @use_temporary_directory
    def test_mul_bypass_reads_from_bfp_output(self, tmpdir: str) -> None:
        """After remove_qdq_conv_silu, Mul's bypass input is the pre-Sigmoid BFP output.

        The BFP node between conv3_out and Sigmoid is not removed. Mul reads
        from conv3_out_DequantizeLinear's output (via the pre-existing quantized
        activation path), not directly from conv3_out.
        """
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = remove_qdq_conv_silu(model)

        mul = next(n for n in model.graph.node if n.op_type == "Mul")
        bfp_output = next(n.output[0] for n in model.graph.node if n.name == "conv3_out_DequantizeLinear")
        self.assertIn(bfp_output, mul.input, "Mul bypass input must be the BFP output tensor")

    @use_temporary_directory
    def test_graph_is_valid_dag_after_removal(self, tmpdir: str) -> None:
        """The graph remains a valid, checkable ONNX model after node removal."""
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = remove_qdq_conv_silu(model)
        try:
            onnx.checker.check_model(model)
        except Exception as e:
            self.fail(f"Model is invalid after remove_qdq_conv_silu: {e}")

    @use_temporary_directory
    def test_other_bfp_nodes_unchanged(self, tmpdir: str) -> None:
        """BFP nodes not part of the SiLU Sigmoid path are not removed."""
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {})
        model = remove_qdq_conv_silu(model)

        bfp_after = _bfp_nodes(model)
        for name in (
            "conv1_out_DequantizeLinear",
            "conv2_out_DequantizeLinear",
            "silu_out_DequantizeLinear",
            "output_DequantizeLinear",
        ):
            self.assertIn(name, bfp_after, f"Non-SiLU BFP node {name!r} must not be removed")

    @use_temporary_directory
    def test_remove_via_extra_option(self, tmpdir: str) -> None:
        """End-to-end: RemoveQDQConvSilu=True removes post-Sigmoid BFP nodes via the pipeline.

        The pre-Sigmoid BFP node (conv3_out_DequantizeLinear) is not removed.
        Only the post-Sigmoid BFP node (sigmoid_out_DequantizeLinear) is removed.
        """
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {"RemoveQDQConvSilu": True})

        bfp = _bfp_nodes(model)
        self.assertIn("conv3_out_DequantizeLinear", bfp, "Pre-Sigmoid BFP node is kept")
        self.assertNotIn("sigmoid_out_DequantizeLinear", bfp, "Post-Sigmoid BFP node must be removed")

    @use_temporary_directory
    def test_both_options_together(self, tmpdir: str) -> None:
        """Both RemoveQDQConvSilu and RefineBF16RoundingMode can be applied together.

        With both options, conv3's activation BFP node may be renamed (e.g.,
        conv3_out_DequantizeLinear_1/_2) by the quantizer pipeline. We verify
        that the model remains valid and that weight/output BFP attributes are
        correctly set by RefineBF16RoundingMode.
        """
        float_path = str(Path(tmpdir) / "float.onnx")
        quant_path = str(Path(tmpdir) / "quant.onnx")
        onnx.save(build_conv_silu_model(), float_path)
        model = _run_quantization(float_path, quant_path, {"RemoveQDQConvSilu": True, "RefineBF16RoundingMode": True})

        bfp = _bfp_nodes(model)
        self.assertIn("conv3.weight_DequantizeLinear", bfp)
        self.assertEqual(_get_int_attr(bfp["conv3.weight_DequantizeLinear"], "convert_to_bfloat_with_rounding_mode"), 3)
        self.assertEqual(_get_int_attr(bfp["output_DequantizeLinear"], "convert_to_bfloat_before_bfp"), 2)
        try:
            onnx.checker.check_model(model)
        except Exception as e:
            self.fail(f"Model is invalid after both options: {e}")


# ---------------------------------------------------------------------------
# Helpers for branch-coverage tests
# ---------------------------------------------------------------------------

_QUARK_OPSET = [onnx.helper.make_opsetid("", 17), onnx.helper.make_opsetid("com.amd.quark", 1)]


def _make_bfp(name: str, inp: str, out: str) -> onnx.NodeProto:
    """Minimal BFPQuantizeDequantize node with required attributes."""
    node = onnx.helper.make_node(_BFP_OP, [inp], [out], name=name, domain="com.amd.quark")
    for k, v in [
        ("bfp_method", b"to_bfp_prime"),
        ("axis", 1),
        ("bit_width", 13),
        ("block_size", 16),
        ("sub_block_size", 2),
        ("sub_block_shift_bits", 1),
        ("rounding_mode", 2),
    ]:
        node.attribute.append(onnx.helper.make_attribute(k, v))
    return node


def _build_conv_no_bfp_on_act() -> onnx.ModelProto:
    """Conv where activation comes directly from graph input — no BFP producer."""
    w = onnx.numpy_helper.from_array(_conv_weight(4, 3, 1, 1, 20), "w")
    bfp_w = _make_bfp("bfp_w", "w", "bfp_w_out")
    bfp_out = _make_bfp("bfp_out", "conv_out", "output")
    conv = onnx.helper.make_node("Conv", ["input", "bfp_w_out"], ["conv_out"], name="Conv1")
    graph = onnx.helper.make_graph(
        [bfp_w, conv, bfp_out],
        "no_bfp_act",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=[w],
    )
    model = onnx.helper.make_model(graph, opset_imports=_QUARK_OPSET)
    model.ir_version = 8
    return model


def _build_conv_no_bfp_output() -> onnx.ModelProto:
    """Conv whose output goes directly to the graph output — no BFP consumer node."""
    w = onnx.numpy_helper.from_array(_conv_weight(4, 3, 1, 1, 21), "w")
    bfp_act = _make_bfp("bfp_act", "input", "bfp_act_out")
    bfp_w = _make_bfp("bfp_w", "w", "bfp_w_out")
    conv = onnx.helper.make_node("Conv", ["bfp_act_out", "bfp_w_out"], ["output"], name="Conv1")
    graph = onnx.helper.make_graph(
        [bfp_act, bfp_w, conv],
        "no_bfp_output",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=[w],
    )
    model = onnx.helper.make_model(graph, opset_imports=_QUARK_OPSET)
    model.ir_version = 8
    return model


def _build_conv_avgpool_bfp_conv() -> onnx.ModelProto:
    """Conv1 → AveragePool → BFP → Conv2.

    bfp_pool's producer is AveragePool (fused op) which itself follows Conv1
    (compute). Rule 2 applies; the consumer Conv2 is compute so cbfp=1, crm=0.
    """
    w1 = onnx.numpy_helper.from_array(_conv_weight(4, 3, 1, 1, 30), "w1")
    w2 = onnx.numpy_helper.from_array(_conv_weight(4, 4, 1, 1, 31), "w2")
    nodes = [
        _make_bfp("bfp_w1", "w1", "bfp_w1_out"),
        _make_bfp("bfp_w2", "w2", "bfp_w2_out"),
        _make_bfp("bfp_act", "input", "bfp_act_out"),
        onnx.helper.make_node("Conv", ["bfp_act_out", "bfp_w1_out"], ["conv1_out"], name="Conv1"),
        onnx.helper.make_node("AveragePool", ["conv1_out"], ["pool_out"], name="AvgPool", kernel_shape=[1, 1]),
        _make_bfp("bfp_pool", "pool_out", "bfp_pool_out"),
        onnx.helper.make_node("Conv", ["bfp_pool_out", "bfp_w2_out"], ["output"], name="Conv2"),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        "conv_pool_conv",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=[w1, w2],
    )
    model = onnx.helper.make_model(graph, opset_imports=_QUARK_OPSET)
    model.ir_version = 8
    return model


def _build_relu_then_bfp() -> onnx.ModelProto:
    """Relu → BFP → output (fused op with no compute ancestor)."""
    nodes = [
        onnx.helper.make_node("Relu", ["input"], ["relu_out"], name="Relu1"),
        _make_bfp("bfp_out", "relu_out", "output"),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        "relu_bfp",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
    )
    model = onnx.helper.make_model(graph, opset_imports=_QUARK_OPSET)
    model.ir_version = 8
    return model


def _build_silu_with_qdq() -> onnx.ModelProto:
    """Conv → QL → DQL → SiLU (Sigmoid + Mul)."""
    scale = onnx.numpy_helper.from_array(np.array(0.1, dtype=np.float32), "scale")
    zp = onnx.numpy_helper.from_array(np.array(0, dtype=np.int8), "zp")
    w = onnx.numpy_helper.from_array(_conv_weight(8, 3, 1, 1, 22), "w")
    nodes = [
        onnx.helper.make_node("Conv", ["input", "w"], ["conv_out"], name="Conv1"),
        onnx.helper.make_node("QuantizeLinear", ["conv_out", "scale", "zp"], ["q_out"], name="QL"),
        onnx.helper.make_node("DequantizeLinear", ["q_out", "scale", "zp"], ["dq_out"], name="DQL"),
        onnx.helper.make_node("Sigmoid", ["dq_out"], ["sig_out"], name="Sigmoid"),
        onnx.helper.make_node("Mul", ["dq_out", "sig_out"], ["output"], name="Mul"),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        "qdq_silu",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=[w, scale, zp],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def _build_silu_with_orphan_q() -> onnx.ModelProto:
    """Conv → QL → {Sigmoid, Mul} directly (QL output has two consumers, no DQL)."""
    scale = onnx.numpy_helper.from_array(np.array(0.1, dtype=np.float32), "scale")
    zp = onnx.numpy_helper.from_array(np.array(0, dtype=np.int8), "zp")
    w = onnx.numpy_helper.from_array(_conv_weight(8, 3, 1, 1, 23), "w")
    nodes = [
        onnx.helper.make_node("Conv", ["input", "w"], ["conv_out"], name="Conv1"),
        onnx.helper.make_node("QuantizeLinear", ["conv_out", "scale", "zp"], ["q_out"], name="QL"),
        onnx.helper.make_node("Sigmoid", ["q_out"], ["sig_out"], name="Sigmoid"),
        onnx.helper.make_node("Mul", ["q_out", "sig_out"], ["output"], name="Mul"),
    ]
    graph = onnx.helper.make_graph(
        nodes,
        "orphan_q_silu",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=[w, scale, zp],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


def _build_relu_bfp_conv() -> onnx.ModelProto:
    """Relu → BFP → Conv.

    BFP producer is Relu (fused op, no compute ancestor — Rule 2 does not apply).
    BFP consumer is Conv (compute) — Rule 4 applies: cbfp=1, crm=2.
    """
    w = onnx.numpy_helper.from_array(_conv_weight(4, 3, 1, 1, 25), "w")
    bfp_w = _make_bfp("bfp_w", "w", "bfp_w_out")
    bfp_act = _make_bfp("bfp_act", "relu_out", "bfp_act_out")
    relu = onnx.helper.make_node("Relu", ["input"], ["relu_out"], name="Relu1")
    conv = onnx.helper.make_node("Conv", ["bfp_act_out", "bfp_w_out"], ["output"], name="Conv1")
    graph = onnx.helper.make_graph(
        [relu, bfp_act, bfp_w, conv],
        "relu_bfp_conv",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=[w],
    )
    model = onnx.helper.make_model(graph, opset_imports=_QUARK_OPSET)
    model.ir_version = 8
    return model


def _build_conv_bfp_relu() -> onnx.ModelProto:
    """Conv → BFP → Relu. Used to verify _is_silu short-circuits on non-Sigmoid."""
    w = onnx.numpy_helper.from_array(_conv_weight(4, 3, 1, 1, 24), "w")
    bfp_w = _make_bfp("bfp_w", "w", "bfp_w_out")
    bfp_out = _make_bfp("bfp_out", "conv_out", "bfp_relu_in")
    conv = onnx.helper.make_node("Conv", ["input", "bfp_w_out"], ["conv_out"], name="Conv1")
    relu = onnx.helper.make_node("Relu", ["bfp_relu_in"], ["output"], name="Relu1")
    graph = onnx.helper.make_graph(
        [bfp_w, conv, bfp_out, relu],
        "conv_bfp_relu",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=[w],
    )
    model = onnx.helper.make_model(graph, opset_imports=_QUARK_OPSET)
    model.ir_version = 8
    return model


# ---------------------------------------------------------------------------
# Branch-coverage tests
# ---------------------------------------------------------------------------


class TestBranchCoverage(unittest.TestCase):
    """Targeted tests for branches in refine_bf16_rounding_mode and remove_qdq_conv_silu
    that cannot be reached through the standard quantization pipeline."""

    def test_refine_skips_input_without_bfp_producer(self) -> None:
        """Activation input whose producer is not a BFP node is skipped without error."""
        model = _build_conv_no_bfp_on_act()
        model = refine_bf16_rounding_mode(model)  # must not raise
        nodes = {n.name: n for n in model.graph.node}
        # Weight BFP node should still be patched normally (Pass 1)
        self.assertEqual(_get_int_attr(nodes["bfp_w"], "convert_to_bfloat_before_bfp"), 1)

    def test_refine_skips_output_without_bfp_consumer(self) -> None:
        """Conv output with no BFP consumer node is skipped without error."""
        model = _build_conv_no_bfp_output()
        refine_bf16_rounding_mode(model)  # must not raise

    def test_refine_rule2_fused_following_compute(self) -> None:
        """Rule 2: BFP after AveragePool (fused, follows Conv1) feeding Conv2 gets cbfp=1, crm=0."""
        model = _build_conv_avgpool_bfp_conv()
        model = refine_bf16_rounding_mode(model)
        nodes = {n.name: n for n in model.graph.node}
        bfp_pool = nodes["bfp_pool"]
        self.assertEqual(_get_int_attr(bfp_pool, "convert_to_bfloat_with_rounding_mode"), 0)
        self.assertEqual(_get_int_attr(bfp_pool, "convert_to_bfloat_before_bfp"), 1)

    def test_refine_fused_node_no_compute_ancestor(self) -> None:
        """Rule 2 does not apply when the fused node has no compute ancestor.

        Relu → BFP → output: Relu's input is the graph input (no compute node reachable),
        so Rule 2 is skipped. The consumer is the graph output (not compute), so
        Rule 4 applies with successor_is_compute=False: cbfp=2, crm=0.
        """
        model = _build_relu_then_bfp()
        model = refine_bf16_rounding_mode(model)
        bfp = next(n for n in model.graph.node if n.op_type == _BFP_OP and n.name == "bfp_out")
        self.assertEqual(_get_int_attr(bfp, "convert_to_bfloat_before_bfp"), 2)
        self.assertEqual(_get_int_attr(bfp, "convert_to_bfloat_with_rounding_mode"), 0)

    def test_rule4_other_producer_feeding_compute(self) -> None:
        """Rule 4: BFP after Relu (no compute ancestor) whose consumer is Conv gets cbfp=1, crm=2."""
        model = _build_relu_bfp_conv()
        model = refine_bf16_rounding_mode(model)
        nodes = {n.name: n for n in model.graph.node}
        bfp_act = nodes["bfp_act"]
        self.assertEqual(_get_int_attr(bfp_act, "convert_to_bfloat_before_bfp"), 1)
        self.assertEqual(_get_int_attr(bfp_act, "convert_to_bfloat_with_rounding_mode"), 2)

    def test_rule4_other_producer_not_feeding_compute(self) -> None:
        """Rule 4: BFP after Relu (no compute ancestor) with no compute consumer gets cbfp=2, crm=0."""
        model = _build_relu_then_bfp()
        model = refine_bf16_rounding_mode(model)
        bfp = next(n for n in model.graph.node if n.op_type == _BFP_OP and n.name == "bfp_out")
        self.assertEqual(_get_int_attr(bfp, "convert_to_bfloat_before_bfp"), 2)
        self.assertEqual(_get_int_attr(bfp, "convert_to_bfloat_with_rounding_mode"), 0)

    def test_remove_qdq_pair_before_silu(self) -> None:
        """QL→DQL pair before SiLU is left in place; only post-Sigmoid quant nodes are removed.

        _collect_quant_forward traverses past QL→DQL to reach dq_out as act_input,
        then detects the SiLU pattern on dq_out. However, there are no quant nodes
        between sig_out and Mul, so remove_qdq_conv_silu makes no changes.
        """
        model = _build_silu_with_qdq()
        node_count = len(model.graph.node)
        model = remove_qdq_conv_silu(model)
        self.assertEqual(len(model.graph.node), node_count)

    def test_remove_orphan_quantizelinear(self) -> None:
        """QL with multiple consumers (no single DQL) is left in place without error.

        _collect_quant_forward sees QL with q_out consumed by both Sigmoid and Mul
        (len != 1), so it returns q_out as act_input without collecting DQL.
        The SiLU pattern is still detected on q_out, but there are no quant nodes
        after Sigmoid's output (between sig_out and Mul), so nothing is removed.
        """
        model = _build_silu_with_orphan_q()
        node_count = len(model.graph.node)
        model = remove_qdq_conv_silu(model)
        # No quant nodes between sig_out and Mul — graph is unchanged
        self.assertEqual(len(model.graph.node), node_count)

    def test_is_silu_returns_false_for_non_sigmoid(self) -> None:
        """_is_silu returns False immediately when act_node is not Sigmoid.

        Temporarily adds 'Relu' to _COMPUTE_OP_TYPES so that remove_qdq_conv_silu
        iterates the Relu node as a compute node. _is_silu checks op_type != 'Sigmoid'
        and returns False, so nothing is removed from the graph.
        """
        model = _build_conv_bfp_relu()
        node_count = len(model.graph.node)
        _model_utils_mod._COMPUTE_OP_TYPES.add("Relu")
        try:
            model = remove_qdq_conv_silu(model)
        finally:
            _model_utils_mod._COMPUTE_OP_TYPES.discard("Relu")
        self.assertEqual(len(model.graph.node), node_count)


# ---------------------------------------------------------------------------
# Helpers for _is_silu_fused_op and split-BFP fallback tests
# ---------------------------------------------------------------------------


def _build_mul_no_sigmoid_arm() -> onnx.ModelProto:
    """Mul(input, input) → BFP → output.

    Neither Mul input comes from a Sigmoid node, so sigmoid_arm stays None.
    Exercises the ``sigmoid_arm is None`` branch in _is_silu_fused_op.
    Rule 4 is applied (Mul in _FUSED_OP_TYPES, no compute ancestor).
    """
    mul = onnx.helper.make_node("Mul", ["input", "input"], ["mul_out"], name="Mul1")
    bfp = _make_bfp("bfp_out", "mul_out", "output")
    graph = onnx.helper.make_graph(
        [mul, bfp],
        "mul_no_sigmoid_arm",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
    )
    model = onnx.helper.make_model(graph, opset_imports=_QUARK_OPSET)
    model.ir_version = 8
    return model


def _build_mul_both_sigmoid_arms() -> onnx.ModelProto:
    """Sigmoid(input)→s1; Sigmoid(input)→s2; Mul(s1, s2) → BFP → output.

    Both Mul inputs come from Sigmoid nodes, so direct_arm is never set (None).
    Exercises the ``direct_arm is None`` branch in _is_silu_fused_op.
    Rule 4 is applied.
    """
    sig1 = onnx.helper.make_node("Sigmoid", ["input"], ["sig1_out"], name="Sigmoid1")
    sig2 = onnx.helper.make_node("Sigmoid", ["input"], ["sig2_out"], name="Sigmoid2")
    mul = onnx.helper.make_node("Mul", ["sig1_out", "sig2_out"], ["mul_out"], name="Mul1")
    bfp = _make_bfp("bfp_out", "mul_out", "output")
    graph = onnx.helper.make_graph(
        [sig1, sig2, mul, bfp],
        "mul_both_sigmoid_arms",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
    )
    model = onnx.helper.make_model(graph, opset_imports=_QUARK_OPSET)
    model.ir_version = 8
    return model


def _build_silu_sigmoid_no_compute() -> onnx.ModelProto:
    """Sigmoid(input)→sig; Mul(input, sig) → BFP → output.

    Both arms resolve to the graph input via _skip_quant_nodes.  The same-source
    check passes, but the source has no producer (graph input), so
    ``producer.op_type in _COMPUTE_OP_TYPES`` fails.  Rule 4 is applied.
    """
    sig = onnx.helper.make_node("Sigmoid", ["input"], ["sig_out"], name="Sigmoid1")
    mul = onnx.helper.make_node("Mul", ["input", "sig_out"], ["mul_out"], name="Mul1")
    bfp = _make_bfp("bfp_out", "mul_out", "output")
    graph = onnx.helper.make_graph(
        [sig, mul, bfp],
        "silu_sigmoid_no_compute",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
    )
    model = onnx.helper.make_model(graph, opset_imports=_QUARK_OPSET)
    model.ir_version = 8
    return model


def _build_silu_direct_no_compute() -> onnx.ModelProto:
    """Conv→conv_out→Sigmoid→sig; Relu(input)→relu; Mul(relu, sig) → BFP → output.

    sigmoid_source resolves to conv_out, but arms[direct_idx] resolves to relu_out
    (Relu is not transparent).  The same-source check (sigmoid_source != arms[direct_idx])
    fails for both loop iterations, so _is_silu_fused_op returns False.  Rule 4 is applied.
    """
    w = onnx.numpy_helper.from_array(_conv_weight(3, 3, 1, 1, 50), "w")
    conv = onnx.helper.make_node("Conv", ["input", "w"], ["conv_out"], name="Conv1")
    relu = onnx.helper.make_node("Relu", ["input"], ["relu_out"], name="Relu1")
    sig = onnx.helper.make_node("Sigmoid", ["conv_out"], ["sig_out"], name="Sigmoid1")
    mul = onnx.helper.make_node("Mul", ["relu_out", "sig_out"], ["mul_out"], name="Mul1")
    bfp = _make_bfp("bfp_out", "mul_out", "output")
    graph = onnx.helper.make_graph(
        [conv, relu, sig, mul, bfp],
        "silu_direct_no_compute",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=[w],
    )
    model = onnx.helper.make_model(graph, opset_imports=_QUARK_OPSET)
    model.ir_version = 8
    return model


def _build_split_bfp_silu() -> onnx.ModelProto:
    """Conv→conv_out (two BFP consumers): BFP_sig→Sigmoid→BFP_post→Mul; BFP_mul→Mul.

    conv_out has two consumers (BFP_sig and BFP_mul), so _collect_quant_forward
    returns conv_out unchanged (len(consumers) != 1). The fallback loop in
    remove_qdq_conv_silu iterates the consumers, finds BFP_sig as a functional
    node, and discovers the Sigmoid via _collect_quant_forward on BFP_sig's output.
    Exercises the split-BFP fallback body (lines 1489-1496).
    """
    w = onnx.numpy_helper.from_array(_conv_weight(4, 3, 1, 1, 60), "w")
    conv = onnx.helper.make_node("Conv", ["input", "w"], ["conv_out"], name="Conv1")
    bfp_sig = _make_bfp("bfp_sig", "conv_out", "bfp_sig_out")
    bfp_mul = _make_bfp("bfp_mul", "conv_out", "bfp_mul_out")
    sig = onnx.helper.make_node("Sigmoid", ["bfp_sig_out"], ["sig_out"], name="Sigmoid1")
    bfp_post = _make_bfp("bfp_post_sig", "sig_out", "bfp_post_sig_out")
    mul = onnx.helper.make_node("Mul", ["bfp_mul_out", "bfp_post_sig_out"], ["output"], name="Mul1")
    graph = onnx.helper.make_graph(
        [conv, bfp_sig, bfp_mul, sig, bfp_post, mul],
        "split_bfp_silu",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 4, 4])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, None)],
        initializer=[w],
    )
    model = onnx.helper.make_model(graph, opset_imports=_QUARK_OPSET)
    model.ir_version = 8
    return model


# ---------------------------------------------------------------------------
# Tests for uncovered branches in _is_silu_fused_op and remove_qdq_conv_silu
# ---------------------------------------------------------------------------


class TestIsSiluFusedOpBranches(unittest.TestCase):
    """Cover all False-return branches of _is_silu_fused_op."""

    def test_no_sigmoid_arm_falls_through_to_rule4(self) -> None:
        """_is_silu_fused_op returns False when no Mul input resolves to a Sigmoid.

        Neither arm passes the ``sigmoid.op_type != "Sigmoid"`` guard, so both
        iterations of the (sigmoid_idx, direct_idx) loop continue without returning
        True.  Rule 4 is applied: cbfp=2, crm=0.
        """
        model = _build_mul_no_sigmoid_arm()
        model = refine_bf16_rounding_mode(model)
        bfp = next(n for n in model.graph.node if n.op_type == _BFP_OP and n.name == "bfp_out")
        self.assertEqual(_get_int_attr(bfp, "convert_to_bfloat_before_bfp"), 2)
        self.assertEqual(_get_int_attr(bfp, "convert_to_bfloat_with_rounding_mode"), 0)

    def test_both_sigmoid_arms_falls_through_to_rule4(self) -> None:
        """_is_silu_fused_op returns False when both Mul inputs come from Sigmoid nodes.

        When arms[direct_idx] is itself a Sigmoid output, _skip_quant_nodes resolves
        it to the Sigmoid node, not the shared compute source, so the
        ``sigmoid_source != arms[direct_idx]`` check fails for both loop iterations.
        Rule 4 is applied: cbfp=2, crm=0.
        """
        model = _build_mul_both_sigmoid_arms()
        model = refine_bf16_rounding_mode(model)
        bfp = next(n for n in model.graph.node if n.op_type == _BFP_OP and n.name == "bfp_out")
        self.assertEqual(_get_int_attr(bfp, "convert_to_bfloat_before_bfp"), 2)
        self.assertEqual(_get_int_attr(bfp, "convert_to_bfloat_with_rounding_mode"), 0)

    def test_sigmoid_input_no_compute_falls_through_to_rule4(self) -> None:
        """_is_silu_fused_op returns False when the Sigmoid and direct arm share a
        source that is not a compute node (graph input, no Conv/ConvTranspose).

        _skip_quant_nodes resolves both arms to the graph input tensor.  The
        same-source check passes, but ``producer.op_type in _COMPUTE_OP_TYPES``
        fails because the producer is None (graph input).  Rule 4: cbfp=2, crm=0.
        """
        model = _build_silu_sigmoid_no_compute()
        model = refine_bf16_rounding_mode(model)
        bfp = next(n for n in model.graph.node if n.op_type == _BFP_OP and n.name == "bfp_out")
        self.assertEqual(_get_int_attr(bfp, "convert_to_bfloat_before_bfp"), 2)
        self.assertEqual(_get_int_attr(bfp, "convert_to_bfloat_with_rounding_mode"), 0)

    def test_direct_arm_different_source_falls_through_to_rule4(self) -> None:
        """_is_silu_fused_op returns False when the direct Mul arm originates from a
        different tensor than the Sigmoid's input.

        Conv→Sigmoid is one arm; Relu(input) is the other.  After _skip_quant_nodes,
        sigmoid_source (conv_out) != arms[direct_idx] (relu_out), so the same-source
        check fails for both loop iterations.  Rule 4: cbfp=2, crm=0.
        """
        model = _build_silu_direct_no_compute()
        model = refine_bf16_rounding_mode(model)
        bfp = next(n for n in model.graph.node if n.op_type == _BFP_OP and n.name == "bfp_out")
        self.assertEqual(_get_int_attr(bfp, "convert_to_bfloat_before_bfp"), 2)
        self.assertEqual(_get_int_attr(bfp, "convert_to_bfloat_with_rounding_mode"), 0)

    def test_split_bfp_silu_detected_as_rule2(self) -> None:
        """_is_silu_fused_op returns True for split-BFP SiLU even without RemoveQDQConvSilu.

        Pattern: Conv→conv_out→{BFP_sig→Sigmoid, BFP_mul}→Mul.
        _skip_quant_nodes skips BFP_sig and BFP_mul (both in _transparent_types)
        so both arms resolve to conv_out.  The same-source check passes and
        conv_out's producer (Conv) is in _COMPUTE_OP_TYPES → Rule 2: cbfp=2, crm=0.
        This is a regression test for the bug where the old _is_silu_fused_op
        checked only the direct producer (BFP_sig ≠ Sigmoid) and returned False.
        """
        model = _build_split_bfp_silu()
        model = refine_bf16_rounding_mode(model)
        bfp_mul = next(n for n in model.graph.node if n.op_type == _BFP_OP and n.name == "bfp_mul")
        self.assertEqual(_get_int_attr(bfp_mul, "convert_to_bfloat_before_bfp"), 2)
        self.assertEqual(_get_int_attr(bfp_mul, "convert_to_bfloat_with_rounding_mode"), 0)


class TestRemoveQDQConvSiluSplitBFP(unittest.TestCase):
    """Cover the split-BFP fallback body in remove_qdq_conv_silu (lines 1489-1496)."""

    def test_split_bfp_fallback_removes_post_sigmoid_bfp(self) -> None:
        """remove_qdq_conv_silu removes the post-Sigmoid BFP via the split-BFP fallback.

        When conv_out has two BFP consumers (bfp_sig and bfp_mul), _collect_quant_forward
        returns conv_out unchanged (multiple consumers).  The fallback loop iterates
        over those consumers, detects bfp_sig as a functional node, and discovers
        Sigmoid1 via a deeper _collect_quant_forward call. bfp_post_sig (between
        Sigmoid and Mul) is then removed and Mul is rewired to read sig_out directly.
        """
        model = _build_split_bfp_silu()
        self.assertIn("bfp_post_sig", _bfp_nodes(model))

        model = remove_qdq_conv_silu(model)
        bfp_after = _bfp_nodes(model)

        self.assertNotIn("bfp_post_sig", bfp_after, "post-Sigmoid BFP must be removed by the fallback")
        self.assertIn("bfp_sig", bfp_after, "pre-Sigmoid BFP must be kept")
        self.assertIn("bfp_mul", bfp_after, "Mul-path BFP must be kept")

        mul = next(n for n in model.graph.node if n.op_type == "Mul")
        self.assertIn("sig_out", mul.input, "Mul must read Sigmoid output directly after removal")


if __name__ == "__main__":
    unittest.main()
