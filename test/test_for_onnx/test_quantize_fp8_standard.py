#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for standard (non-microscaling) FP8 support in Quark ONNX.

Covers the code added for FLOAT8E4M3FN / FLOAT8E5M2:
  * quant_utils.py
      - ONNX_FP_QTYPES_LIST / ONNX_TYPE_TO_NP_TYPE registration of both FP8 types
      - get_qmin_qmax_for_qType FP8 ranges (+/-448, +/-57344)
      - compute_scale_zp_fp FP8 branch (scale = absmax / fp8_max, zp in FP8 dtype)
      - is_fp8_qtype detection helper and FP8_MIN_OPSET constant
  * quantize.py
      - automatic opset conversion to FP8_MIN_OPSET when an FP8 type is requested
        on a low-opset input model, and the no-op path when the opset is already
        high enough.
"""

import copy
import importlib
import importlib.util
import os
import tempfile
import types
import unittest
from unittest import mock

import ml_dtypes
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnxruntime.quantization import CalibrationDataReader
from onnxruntime.quantization.calibrate import CalibrationMethod
from onnxruntime.quantization.quant_utils import QuantFormat, QuantType

import quark.onnx.quantization.quantize as quantize_mod
from quark.common.utils.testing_utils import use_temporary_directory
from quark.onnx import FP8_QCONFIG, FP8E4M3FN, Config, FP8E4M3FNSpec, ModelQuantizer
from quark.onnx.quantization import quant_utils as quant_utils_mod
from quark.onnx.quantization.config import get_default_config
from quark.onnx.quantization.config.legacy import QuantizationConfig
from quark.onnx.quantization.config.maps import _map_q_config
from quark.onnx.quantization.config.spec import (
    CalibMethod,
    QTensorConfig,
    QuantGranularity,
    ScaleType,
)
from quark.onnx.quantization.quant_utils import (
    FP8_MIN_OPSET,
    ONNX_FP_QTYPES_LIST,
    ONNX_TYPE_TO_NP_TYPE,
    compute_scale_zp_fp,
    get_opset_version,
    get_qmin_qmax_for_qType,
    is_fp8_qtype,
)

E4M3 = onnx.TensorProto.FLOAT8E4M3FN
E5M2 = onnx.TensorProto.FLOAT8E5M2


def _e5m2_qtype() -> types.SimpleNamespace:
    """QuantType-compatible stub for E5M2 (ORT's QuantType has no QFLOAT8E5M2)."""
    return types.SimpleNamespace(tensor_type=E5M2)


# ---------------------------------------------------------------------------
# quant_utils.py helper tests (no model / no I/O required)
# ---------------------------------------------------------------------------


class TestFP8QuantUtils(unittest.TestCase):
    def test_fp8_types_registered_in_fp_list(self):
        self.assertIn(E4M3, ONNX_FP_QTYPES_LIST)
        self.assertIn(E5M2, ONNX_FP_QTYPES_LIST)

    def test_fp8_types_mapped_to_numpy_dtype(self):
        self.assertIs(ONNX_TYPE_TO_NP_TYPE[E4M3], ml_dtypes.float8_e4m3fn)
        self.assertIs(ONNX_TYPE_TO_NP_TYPE[E5M2], ml_dtypes.float8_e5m2)

    def test_qmin_qmax_e4m3(self):
        qmin, qmax = get_qmin_qmax_for_qType(E4M3)
        self.assertEqual(float(qmin), -448.0)
        self.assertEqual(float(qmax), 448.0)

    def test_qmin_qmax_e5m2(self):
        qmin, qmax = get_qmin_qmax_for_qType(E5M2)
        self.assertEqual(float(qmin), -57344.0)
        self.assertEqual(float(qmax), 57344.0)

    def test_compute_scale_zp_e4m3(self):
        # scale = max(|rmin|, |rmax|) / 448 ; zero-point 0 in FP8 dtype
        rmin = np.array(-4.0, dtype=np.float32)
        rmax = np.array(8.0, dtype=np.float32)
        zero, scale = compute_scale_zp_fp(rmin, rmax, np.array(-448.0), np.array(448.0), E4M3, CalibrationMethod.MinMax)
        self.assertAlmostEqual(float(scale), 8.0 / 448.0, places=5)
        self.assertEqual(zero.dtype, ml_dtypes.float8_e4m3fn)
        self.assertEqual(float(zero), 0.0)

    def test_compute_scale_zp_e5m2(self):
        rmin = np.array(-100.0, dtype=np.float32)
        rmax = np.array(50.0, dtype=np.float32)
        zero, scale = compute_scale_zp_fp(
            rmin, rmax, np.array(-57344.0), np.array(57344.0), E5M2, CalibrationMethod.MinMax
        )
        self.assertAlmostEqual(float(scale), 100.0 / 57344.0, places=7)
        self.assertEqual(zero.dtype, ml_dtypes.float8_e5m2)
        self.assertEqual(float(zero), 0.0)

    def test_compute_scale_zp_fp16_scale_dtype(self):
        # scale dtype follows rmax.dtype -> FP16 input yields an FP16 scale
        rmin = np.array(-2.0, dtype=np.float16)
        rmax = np.array(2.0, dtype=np.float16)
        _, scale = compute_scale_zp_fp(rmin, rmax, np.array(-448.0), np.array(448.0), E4M3, CalibrationMethod.MinMax)
        self.assertEqual(scale.dtype, np.float16)

    def test_compute_scale_zp_zero_range_falls_back_to_one(self):
        # An all-zero tensor must not produce a zero/NaN scale.
        rmin = np.array(0.0, dtype=np.float32)
        rmax = np.array(0.0, dtype=np.float32)
        _, scale = compute_scale_zp_fp(rmin, rmax, np.array(-448.0), np.array(448.0), E4M3, CalibrationMethod.MinMax)
        self.assertEqual(float(scale), 1.0)

    def test_is_fp8_qtype(self):
        self.assertTrue(is_fp8_qtype(QuantType.QFLOAT8E4M3FN))
        self.assertTrue(is_fp8_qtype(_e5m2_qtype()))
        # Non-FP8 types / objects without a tensor_type return False
        self.assertFalse(is_fp8_qtype(QuantType.QInt8))
        self.assertFalse(is_fp8_qtype(QuantType.QUInt8))
        self.assertFalse(is_fp8_qtype(object()))
        self.assertFalse(is_fp8_qtype(None))

    def test_fp8_min_opset_constant(self):
        self.assertEqual(FP8_MIN_OPSET, 21)


# ---------------------------------------------------------------------------
# quantize.py end-to-end tests (auto opset conversion + FP8 QDQ insertion)
# ---------------------------------------------------------------------------


class TinyMatMulModel(nn.Module):
    """Minimal model whose only quantizable op is a MatMul (Linear)."""

    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        return self.fc(x)


class DataReader(CalibrationDataReader):
    def __init__(self, input_name: str, shape) -> None:
        self.input_name = input_name
        self.data = [{input_name: np.random.rand(*shape).astype(np.float32)} for _ in range(2)]
        self.index = 0

    def get_next(self):
        if self.index < len(self.data):
            item = self.data[self.index]
            self.index += 1
            return item
        return None

    def rewind(self):
        self.index = 0

    def reset(self):
        self.index = 0


def _export_model(path: str, opset: int) -> None:
    torch.manual_seed(0)
    dummy = torch.randn(1, 8)
    torch.onnx.export(
        TinyMatMulModel(),
        dummy,
        path,
        input_names=["input"],
        output_names=["output"],
        opset_version=opset,
        dynamo=False,
    )


def _fp8_config(fp8_type: str, per_channel: bool = False, weights_only: bool = True) -> QuantizationConfig:
    quant_type = QuantType.QFLOAT8E4M3FN if fp8_type == "e4m3" else _e5m2_qtype()
    return QuantizationConfig(
        calibrate_method=CalibrationMethod.MinMax,
        quant_format=QuantFormat.QDQ,
        activation_type=quant_type,
        weight_type=quant_type,
        op_types_to_quantize=["MatMul", "Gemm"],
        per_channel=per_channel,
        include_cle=False,
        extra_options={
            "WeightsOnly": weights_only,
            "ActivationSymmetric": True,
            "QuantizeBias": False,
        },
    )


def _quantize(in_path: str, out_path: str, cfg: QuantizationConfig) -> None:
    dr = DataReader("input", (1, 8))
    ModelQuantizer(Config(global_quant_config=cfg)).quantize_model(in_path, out_path, dr)


class TestFP8AutoOpsetConversion(unittest.TestCase):
    @use_temporary_directory
    def test_low_opset_input_is_bumped_to_fp8_min_opset(self, tmpdir: str):
        """An opset-14 input must be auto-converted to FP8_MIN_OPSET for E4M3."""
        src = f"{tmpdir}/tiny_op14.onnx"
        dst = f"{tmpdir}/tiny_op14_fp8.onnx"
        _export_model(src, opset=14)
        self.assertLess(get_opset_version(onnx.load(src)), FP8_MIN_OPSET)

        _quantize(src, dst, _fp8_config("e4m3"))

        out = onnx.load(dst)
        self.assertGreaterEqual(get_opset_version(out), FP8_MIN_OPSET)
        # Weight was quantized to FP8: a DequantizeLinear with an FP8 initializer exists.
        inits = {t.name: t for t in out.graph.initializer}
        fp8_dq = [
            n
            for n in out.graph.node
            if n.op_type == "DequantizeLinear" and n.input[0] in inits and inits[n.input[0]].data_type == E4M3
        ]
        self.assertGreaterEqual(len(fp8_dq), 1)

    @use_temporary_directory
    def test_high_opset_input_is_not_downgraded(self, tmpdir: str):
        """An input already at opset 21 must be left at >= FP8_MIN_OPSET (no-op path)."""
        src = f"{tmpdir}/tiny_op21.onnx"
        dst = f"{tmpdir}/tiny_op21_fp8.onnx"
        _export_model(src, opset=21)
        self.assertGreaterEqual(get_opset_version(onnx.load(src)), FP8_MIN_OPSET)

        _quantize(src, dst, _fp8_config("e4m3"))

        self.assertGreaterEqual(get_opset_version(onnx.load(dst)), FP8_MIN_OPSET)

    @use_temporary_directory
    def test_e4m3_output_loads_in_ort(self, tmpdir: str):
        """The weights-only FP8 E4M3 output must load and run in ONNX Runtime."""
        src = f"{tmpdir}/tiny.onnx"
        dst = f"{tmpdir}/tiny_e4m3.onnx"
        _export_model(src, opset=17)
        _quantize(src, dst, _fp8_config("e4m3", weights_only=True))

        sess = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
        out = sess.run(None, {"input": np.random.rand(1, 8).astype(np.float32)})
        self.assertEqual(out[0].shape, (1, 8))

    @use_temporary_directory
    def test_weights_only_has_no_activation_quantize(self, tmpdir: str):
        """WeightsOnly=True must not insert any QuantizeLinear (activations stay float)."""
        src = f"{tmpdir}/tiny.onnx"
        dst = f"{tmpdir}/tiny_wo.onnx"
        _export_model(src, opset=17)
        _quantize(src, dst, _fp8_config("e4m3", weights_only=True))

        out = onnx.load(dst)
        q_nodes = [n for n in out.graph.node if n.op_type == "QuantizeLinear"]
        self.assertEqual(len(q_nodes), 0)
        dq_nodes = [n for n in out.graph.node if n.op_type == "DequantizeLinear"]
        self.assertGreaterEqual(len(dq_nodes), 1)

    @use_temporary_directory
    def test_e5m2_weight_initializer_dtype(self, tmpdir: str):
        """E5M2 weight-only quantization must store weights as FLOAT8E5M2."""
        src = f"{tmpdir}/tiny.onnx"
        dst = f"{tmpdir}/tiny_e5m2.onnx"
        _export_model(src, opset=17)
        _quantize(src, dst, _fp8_config("e5m2", weights_only=True))

        out = onnx.load(dst)
        self.assertGreaterEqual(get_opset_version(out), FP8_MIN_OPSET)
        fp8_inits = [t for t in out.graph.initializer if t.data_type == E5M2]
        self.assertGreaterEqual(len(fp8_inits), 1)

    @use_temporary_directory
    def test_opset_bump_fallback_when_convert_fails(self, tmpdir: str):
        """If convert_opset_version raises, fall back to a direct opset_import bump.

        Covers the ``except`` branch in quantize_static that manually rewrites the
        ai.onnx opset and ir_version when the ONNX version converter cannot handle
        the model.
        """
        src = f"{tmpdir}/tiny_op14.onnx"
        dst = f"{tmpdir}/tiny_op14_fallback.onnx"
        _export_model(src, opset=14)

        # Force the primary conversion path to fail so the fallback executes.
        with mock.patch.object(
            quantize_mod, "convert_opset_version", side_effect=RuntimeError("forced failure")
        ) as patched:
            _quantize(src, dst, _fp8_config("e4m3"))
        self.assertTrue(patched.called)

        out = onnx.load(dst)
        self.assertGreaterEqual(get_opset_version(out), FP8_MIN_OPSET)
        self.assertGreaterEqual(out.ir_version, 9)


class TestFP8LegacyOnnxImport(unittest.TestCase):
    """Cover the onnx<1.19 import branch for the FP8 numpy dtype aliases.

    In the running environment onnx >= 1.19, so the legacy branch (which imports
    from onnx.reference.custom_element_types, falling back to None on ImportError)
    is normally never executed. We exercise it by executing a *fresh, isolated*
    copy of quant_utils (under a throwaway module name) with a spoofed onnx
    version.

    Note: we deliberately do NOT ``importlib.reload`` the canonical
    ``quant_utils`` module. Reloading re-creates ``ExtendedQuantType`` and
    ``get_tensor_type_from_qType``; other already-imported modules keep the
    original objects, and because enum equality is by identity this permanently
    breaks qtype comparisons (``Unexpected value qtype=...``) for every test that
    runs afterwards in the same process. Loading an isolated copy leaves
    ``sys.modules`` untouched, so no other test is affected.
    """

    @staticmethod
    def _load_isolated_quant_utils():
        """Execute a fresh copy of quant_utils without touching sys.modules."""
        spec = importlib.util.spec_from_file_location("quark_quant_utils_isolated_fp8test", quant_utils_mod.__file__)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    def test_legacy_import_branch_sets_fp8_aliases(self):
        with mock.patch.object(onnx, "__version__", "1.18.0"):
            isolated = self._load_isolated_quant_utils()
        # onnx.reference.custom_element_types is unavailable in modern onnx,
        # so the ImportError fallback assigns None to both aliases.
        self.assertIsNone(isolated.float8e4m3fn)
        self.assertIsNone(isolated.float8e5m2)

    def test_modern_onnx_uses_ml_dtypes_aliases(self):
        # The canonical module (onnx >= 1.19) uses the ml_dtypes aliases.
        self.assertIs(quant_utils_mod.float8e4m3fn, ml_dtypes.float8_e4m3fn)
        self.assertIs(quant_utils_mod.float8e5m2, ml_dtypes.float8_e5m2)


# ---------------------------------------------------------------------------
# FP8 preset: FP8 E4M3FN on the GEMM-core operators, FP16 everywhere else
# ---------------------------------------------------------------------------


class TinyConvBNModel(nn.Module):
    """Conv + BatchNorm + Relu, so the preset's folding passes have work to do."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 4, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(4)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


def _export_conv_bn_model(path: str, opset: int = 13) -> None:
    torch.manual_seed(0)
    model = TinyConvBNModel().eval()
    torch.onnx.export(
        model,
        torch.randn(1, 3, 8, 8),
        path,
        input_names=["input"],
        output_names=["output"],
        opset_version=opset,
        dynamo=False,
    )


class TestFP8Preset(unittest.TestCase):
    """The FP8 preset is the notebook recipe as a single named config."""

    def test_preset_is_registered_and_carries_the_expected_fields(self):
        cfg = get_default_config("FP8")

        self.assertEqual(cfg.calibrate_method, CalibrationMethod.MinMax)
        # ORT's QuantFormat, not ExtendedQuantFormat: the latter additionally enables
        # ConvertBNToConv / ConvertSplitToSlice / ... which this recipe does not want.
        self.assertIs(cfg.quant_format, QuantFormat.QDQ)
        self.assertIs(cfg.activation_type, QuantType.QFLOAT8E4M3FN)
        self.assertIs(cfg.weight_type, QuantType.QFLOAT8E4M3FN)
        self.assertEqual(
            cfg.op_types_to_quantize,
            ["Conv", "ConvTranspose", "Gemm", "MatMul", "Relu", "LeakyRelu", "Clip"],
        )
        self.assertTrue(cfg.per_channel)
        self.assertFalse(cfg.include_cle)
        self.assertEqual(cfg.extra_options["ShapeShifterYaml"], "fp8")
        self.assertTrue(cfg.extra_options["QuantizeFP16"])
        self.assertFalse(cfg.extra_options["UseFP32Scale"])
        self.assertTrue(cfg.extra_options["ActivationSymmetric"])
        self.assertTrue(cfg.extra_options["ForceQuantizeNoInputCheck"])
        self.assertFalse(cfg.extra_options["QuantizeBias"])

    def test_preset_template_resolves_to_its_own_pass_group(self):
        """'fp8' must resolve, not fall back to the general template."""
        passes = quant_utils_mod.get_pre_defined_preprocess_config("fp8")["passes"]
        self.assertEqual(
            list(passes),
            [
                "onnx_convert_opset_version",
                "onnx_optimize_with_ort",
                "onnx_fold_batch_norm",
                "onnx_convert_fp32_to_fp16",
                "onnx_simplify",
                "onnx_remove_input_init",
            ],
        )
        # Folding must precede the FP16 conversion, else the folded weights are
        # computed at half precision.
        self.assertLess(
            list(passes).index("onnx_fold_batch_norm"),
            list(passes).index("onnx_convert_fp32_to_fp16"),
        )
        self.assertEqual(passes["onnx_convert_opset_version"]["target_opset_version"], FP8_MIN_OPSET)

    @use_temporary_directory
    def test_preset_quantizes_an_fp32_model_to_fp8_plus_fp16(self, tmpdir: str):
        """An ordinary FP32 model in; FP8 weights and an otherwise-FP16 graph out."""
        in_path = os.path.join(tmpdir, "conv_bn.onnx")
        out_path = os.path.join(tmpdir, "conv_bn_fp8.onnx")
        _export_conv_bn_model(in_path)

        cfg = get_default_config("FP8")
        # The preset deliberately does not pin calibration data; supply random data here.
        cfg.extra_options["UseRandomData"] = True
        cfg.extra_options["RandomDataReaderInputShape"] = {"input": [1, 3, 8, 8]}
        ModelQuantizer(Config(global_quant_config=cfg)).quantize_model(in_path, out_path, None)

        model = onnx.load(out_path)
        init_types = {t.name: t.data_type for t in model.graph.initializer}

        # BatchNorm folded away by the template, before the FP16 conversion.
        self.assertEqual([n.op_type for n in model.graph.node].count("BatchNormalization"), 0)
        # The Conv weight is FP8 E4M3FN.
        self.assertIn(E4M3, init_types.values())
        # Nothing is left in FP32, and the graph I/O is FP16.
        self.assertNotIn(onnx.TensorProto.FLOAT, init_types.values())
        self.assertEqual(
            {vi.type.tensor_type.elem_type for vi in list(model.graph.input) + list(model.graph.output)},
            {onnx.TensorProto.FLOAT16},
        )
        onnx.checker.check_model(model, full_check=True)


# ---------------------------------------------------------------------------
# FP8E4M3FNSpec: the standard-FP8 data type and spec for the QConfig API
# ---------------------------------------------------------------------------


class TestFP8E4M3Spec(unittest.TestCase):
    """The new-API spec must describe the same quantization as the legacy quant type."""

    def test_data_type_attributes(self):
        # ExtendedQuantType has no FP8 member, so the mapping goes through ORT's QuantType.
        self.assertIs(FP8E4M3FN.map_onnx_format, QuantType.QFLOAT8E4M3FN)
        self.assertEqual(FP8E4M3FN.onnx_proto_dtype, E4M3)
        self.assertEqual(FP8E4M3FN.bitwidth, 8)
        self.assertEqual((FP8E4M3FN.min_value, FP8E4M3FN.max_value), (-448.0, 448.0))

    def test_get_tensor_type_from_qtype_handles_fp8(self):
        """Without this branch the Extended calibrator and AMP paths raise on FP8."""
        self.assertEqual(quant_utils_mod.get_tensor_type_from_qType(QuantType.QFLOAT8E4M3FN), E4M3)

    def test_spec_defaults(self):
        spec = FP8E4M3FNSpec()
        self.assertIs(spec.data_type, FP8E4M3FN)
        self.assertTrue(spec.symmetric)
        self.assertIs(spec.scale_type, ScaleType.Float32)
        self.assertIs(spec.calibration_method, CalibMethod.MinMax)
        self.assertIs(spec.quant_granularity, QuantGranularity.Tensor)

    def test_spec_survives_a_dict_round_trip(self):
        """Proves FP8E4M3FN is registered in dt_name_map; otherwise from_dict raises KeyError."""
        spec = FP8E4M3FNSpec(quant_granularity=QuantGranularity.Channel)
        restored = QTensorConfig.from_dict(spec.to_dict())
        self.assertIsInstance(restored.data_type, FP8E4M3FN)
        self.assertIs(restored.quant_granularity, QuantGranularity.Channel)
        self.assertIs(restored.calibration_method, CalibMethod.MinMax)

    def test_qconfig_maps_to_the_non_extended_quant_format(self):
        """FP8 must take the QuantFormat.QDQ path (BaseExtendedQDQQuantizer).

        ExtendedQuantFormat.QDQ selects a different quantizer and switches on
        ConvertBNToConv / ConvertSplitToSlice / ConvertReduceMeanToGlobalAvgPool /
        SplitLargeKernelPool, which this recipe does not want.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "conv_bn.onnx")
            _export_conv_bn_model(model_path)
            mapping = _map_q_config(copy.deepcopy(FP8_QCONFIG), model_path)

        self.assertIs(mapping["quant_format"], QuantFormat.QDQ)
        self.assertTrue(mapping["per_channel"])
        self.assertIs(mapping["calibrate_method"], CalibrationMethod.MinMax)
        self.assertIs(mapping["activation_type"].map_onnx_format, QuantType.QFLOAT8E4M3FN)
        self.assertIs(mapping["weight_type"].map_onnx_format, QuantType.QFLOAT8E4M3FN)
        # ActivationSymmetric is derived from the input spec rather than set by hand.
        self.assertTrue(mapping["extra_options"]["ActivationSymmetric"])

    @use_temporary_directory
    def test_qconfig_is_byte_identical_to_the_legacy_preset(self, tmpdir: str):
        """FP8_QCONFIG must reproduce FP8_CONFIG exactly.

        This is the check that makes the QConfig form a safe replacement: the mapping injects
        WeightSymmetric and WeightCalibrateMethod that the legacy config leaves unset, and this
        asserts they make no difference for FP8.
        """
        in_path = os.path.join(tmpdir, "conv_bn.onnx")
        _export_conv_bn_model(in_path)
        calib = {"UseRandomData": True, "RandomDataReaderInputShape": {"input": [1, 3, 8, 8]}}

        legacy_cfg = get_default_config("FP8")
        legacy_cfg.extra_options.update(calib)
        legacy_out = os.path.join(tmpdir, "legacy.onnx")
        ModelQuantizer(Config(global_quant_config=legacy_cfg)).quantize_model(in_path, legacy_out, None)

        q_cfg = copy.deepcopy(FP8_QCONFIG)
        q_cfg.extra_options.update(calib)
        q_out = os.path.join(tmpdir, "qconfig.onnx")
        ModelQuantizer(q_cfg).quantize_model(in_path, q_out, None)

        self.assertEqual(
            onnx.load(legacy_out).SerializeToString(),
            onnx.load(q_out).SerializeToString(),
            "FP8_QCONFIG diverged from FP8_CONFIG",
        )


if __name__ == "__main__":
    unittest.main()
