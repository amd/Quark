#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import logging
import unittest

import onnx
from onnx import TensorProto, helper

from quark.common.utils.testing_utils import use_temporary_directory
from quark.onnx import Int8Spec, QLayerConfig, UInt8Spec
from quark.onnx.quantization.config.config import QConfig
from quark.onnx.quantization.config.maps import _check_q_config


def _make_simple_model(tmp_path: str) -> str:
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    W = helper.make_tensor_value_info("W", TensorProto.FLOAT, [4, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    matmul = helper.make_node("MatMul", inputs=["X", "W"], outputs=["Y"])
    graph = helper.make_graph([matmul], "test_graph", [X, W], [Y])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    path = tmp_path + "/simple.onnx"
    onnx.save(model, path)
    return path


def _make_model_with_custom_op(tmp_path: str) -> str:
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
    custom_node = helper.make_node("MyCustomOp", inputs=["X"], outputs=["Y"], domain="com.example")
    graph = helper.make_graph([custom_node], "custom_graph", [X], [Y])
    model = helper.make_model(
        graph,
        opset_imports=[
            helper.make_opsetid("", 17),
            helper.make_opsetid("com.example", 1),
        ],
    )
    path = tmp_path + "/custom.onnx"
    onnx.save(model, path)
    return path


class TestWarnModeTypo(unittest.TestCase):
    @use_temporary_directory
    def test_warn_on_typo_emits_warning(self, tmpdir: str):
        """'Matmul' (wrong case) in warn mode should log a warning via the Quark logger."""
        model_path = _make_simple_model(tmpdir)
        q_config = QConfig(
            QLayerConfig(input_tensors=UInt8Spec(), weight=Int8Spec()),
            OpTypesToExcludeOutputQuantization=["Matmul"],
            OpTypeValidationMode="warn",
        )
        quark_logger = logging.getLogger("quark.onnx.quantization.config.maps_screen")
        with self.assertLogs(quark_logger, level="WARNING") as log:
            _check_q_config(q_config, model_path)
        self.assertTrue(any("Matmul" in m for m in log.output))


class TestMapQConfigIntegration(unittest.TestCase):
    @use_temporary_directory
    def test_check_q_config_strict_raises_on_typo_by_default(self, tmpdir: str):
        """_check_q_config should raise ValueError for a typo when OpTypeValidationMode is unset (default is strict)."""
        model_path = _make_simple_model(tmpdir)
        q_config = QConfig(
            QLayerConfig(input_tensors=UInt8Spec(), weight=Int8Spec()),
            OpTypesToExcludeOutputQuantization=["Matmul"],
        )
        with self.assertRaises(ValueError) as ctx:
            _check_q_config(q_config, model_path)
        self.assertIn("MatMul", str(ctx.exception))

    @use_temporary_directory
    def test_check_q_config_strict_raises_on_typo(self, tmpdir: str):
        """_check_q_config should raise ValueError for a typo in strict mode."""
        model_path = _make_simple_model(tmpdir)
        q_config = QConfig(
            QLayerConfig(input_tensors=UInt8Spec(), weight=Int8Spec()),
            OpTypesToExcludeOutputQuantization=["Matmul"],
            OpTypeValidationMode="strict",
        )
        with self.assertRaises(ValueError) as ctx:
            _check_q_config(q_config, model_path)
        self.assertIn("MatMul", str(ctx.exception))

    @use_temporary_directory
    def test_check_q_config_off_no_log(self, tmpdir: str):
        """_check_q_config should not log any validation warning in off mode."""
        model_path = _make_simple_model(tmpdir)
        q_config = QConfig(
            QLayerConfig(input_tensors=UInt8Spec(), weight=Int8Spec()),
            OpTypesToExcludeOutputQuantization=["Matmul"],
            OpTypeValidationMode="off",
        )
        with self.assertLogs(level="WARNING") as log:
            logging.getLogger().warning("sentinel")
            _check_q_config(q_config, model_path)
        validation_logs = [m for m in log.output if "recognized ONNX op type" in m]
        self.assertEqual(len(validation_logs), 0)


class TestValidOpType(unittest.TestCase):
    @use_temporary_directory
    def test_correct_op_type_no_error(self, tmpdir: str):
        """'MatMul' (correct) should pass silently in strict mode."""
        model_path = _make_simple_model(tmpdir)
        q_config = QConfig(
            QLayerConfig(input_tensors=UInt8Spec(), weight=Int8Spec()),
            OpTypesToExcludeOutputQuantization=["MatMul"],
            OpTypeValidationMode="strict",
        )
        _check_q_config(q_config, model_path)


class TestNoCloseMatch(unittest.TestCase):
    @use_temporary_directory
    def test_no_close_match_strict_raises(self, tmpdir: str):
        """A completely unknown op type with no close match raises in strict mode."""
        model_path = _make_simple_model(tmpdir)
        q_config = QConfig(
            QLayerConfig(input_tensors=UInt8Spec(), weight=Int8Spec()),
            OpTypesToExcludeOutputQuantization=["XyzOp123"],
            OpTypeValidationMode="strict",
        )
        with self.assertRaises(ValueError) as ctx:
            _check_q_config(q_config, model_path)
        self.assertIn("no close match", str(ctx.exception))


class TestMultipleFields(unittest.TestCase):
    @use_temporary_directory
    def test_all_violations_reported_at_once(self, tmpdir: str):
        """Strict mode collects violations from all fields into one ValueError."""
        model_path = _make_simple_model(tmpdir)
        q_config = QConfig(
            QLayerConfig(input_tensors=UInt8Spec(), weight=Int8Spec()),
            OpTypesToExcludeOutputQuantization=["Matmul"],
            CopyBiasInit=["gemm"],
            OpTypeValidationMode="strict",
        )
        with self.assertRaises(ValueError) as ctx:
            _check_q_config(q_config, model_path)
        msg = str(ctx.exception)
        self.assertIn("Matmul", msg)
        self.assertIn("gemm", msg)


class TestCustomDomainOp(unittest.TestCase):
    @use_temporary_directory
    def test_custom_domain_op_accepted(self, tmpdir: str):
        """An op from a non-standard domain present in the graph should not be flagged."""
        model_path = _make_model_with_custom_op(tmpdir)
        q_config = QConfig(
            QLayerConfig(input_tensors=UInt8Spec(), weight=Int8Spec()),
            OpTypesToQuantize=["MyCustomOp"],
            OpTypeValidationMode="strict",
        )
        _check_q_config(q_config, model_path)


class TestDefaultMode(unittest.TestCase):
    @use_temporary_directory
    def test_default_mode_is_strict(self, tmpdir: str):
        """When OpTypeValidationMode is not set, default is strict — a typo raises ValueError."""
        model_path = _make_simple_model(tmpdir)
        q_config = QConfig(
            QLayerConfig(input_tensors=UInt8Spec(), weight=Int8Spec()),
            OpTypesToExcludeOutputQuantization=["Matmul"],
            # OpTypeValidationMode deliberately omitted
        )
        with self.assertRaises(ValueError) as ctx:
            _check_q_config(q_config, model_path)
        self.assertIn("MatMul", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
