#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import struct
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import pytest
from onnx import helper
from onnx.onnx_ml_pb2 import TensorProto

from quark.common.utils.testing_utils import use_temporary_directory
from quark.onnx.operators.custom_ops import _COP_BFP_OP_NAME, _COP_DOMAIN, get_library_path

# A float32 value exactly halfway between BF16(1.0) and the next BF16 value.
# Used to verify convert_to_bfloat_with_rounding_mode behaviour.
#   mode 0 (half away from zero) → 1.0078125  (rounds up on tie)
#   mode 2 (half even)           → 1.0        (LSB is 0, rounds to even = down)
#   mode 3 (truncate)            → 1.0        (drops low bits)
_BF16_TIE_VALUE = struct.unpack("f", struct.pack("I", 0x3F808000))[0]  # 1.00390625
_BF16_FLOOR = struct.unpack("f", struct.pack("I", 0x3F800000))[0]  # 1.0
_BF16_CEIL = struct.unpack("f", struct.pack("I", 0x3F810000))[0]  # 1.0078125
# 1.01171875: halfway between BF16(1.0078125), whose last bit is odd, and BF16(1.015625).
_BF16_ODD_TIE_VALUE = struct.unpack("f", struct.pack("I", 0x3F818000))[0]


def create_custom_op(output_dir: str, use_fp16: bool = False) -> None:
    """Create an ONNX model with a single BFP custom op and save it to output_dir.

    :param str output_dir: Directory to save the generated ONNX model.
    :param bool use_fp16: If True, use float16 input/output tensors; otherwise use float32.
    """
    tensor_type = TensorProto.FLOAT16 if use_fp16 else TensorProto.FLOAT
    graph_def = helper.make_graph(
        nodes=[
            helper.make_node(
                _COP_BFP_OP_NAME,
                ["input"],
                ["out"],
                domain=_COP_DOMAIN,
                bit_width=13,
                block_size=16,
                rounding_mode=0,
                bfp_method="to_bfp_prime",
            )
        ],
        name="test-model",
        inputs=[helper.make_tensor_value_info("input", tensor_type, shape=None)],
        outputs=[helper.make_tensor_value_info("out", tensor_type, shape=None)],
    )
    model_def = helper.make_model(
        graph_def,
        producer_name="onnx-example",
        ir_version=9,
        opset_imports=[helper.make_operatorsetid("", 19)],
    )
    onnx.save(model_def, Path(output_dir, "test.onnx").as_posix())


def create_bfloat_only_model(output_dir: str, use_fp16: bool = False, rounding_mode: int = 2) -> None:
    """Create an ONNX model that casts float -> bfloat16 -> float without BFP quantization.

    Uses convert_to_bfloat_before_bfp=2: the input is rounded to BF16 precision
    and written to output directly, skipping BFP/MX quantization.

    :param str output_dir: Directory to save the generated ONNX model.
    :param bool use_fp16: If True, use float16 input/output tensors; otherwise use float32.
    :param int rounding_mode: convert_to_bfloat_with_rounding_mode value (0–3).
    """
    tensor_type = TensorProto.FLOAT16 if use_fp16 else TensorProto.FLOAT
    graph_def = helper.make_graph(
        nodes=[
            helper.make_node(
                _COP_BFP_OP_NAME,
                ["input"],
                ["out"],
                domain=_COP_DOMAIN,
                convert_to_bfloat_before_bfp=2,
                convert_to_bfloat_with_rounding_mode=rounding_mode,
            )
        ],
        name="test-bfloat-only",
        inputs=[helper.make_tensor_value_info("input", tensor_type, shape=None)],
        outputs=[helper.make_tensor_value_info("out", tensor_type, shape=None)],
    )
    model_def = helper.make_model(
        graph_def,
        producer_name="onnx-example",
        ir_version=9,
        opset_imports=[helper.make_operatorsetid("", 19)],
    )
    onnx.save(model_def, Path(output_dir, "test.onnx").as_posix())


def run(output_dir: str, use_fp16: bool = False) -> None:
    """Load the ONNX model from output_dir and run inference with random data.

    :param str output_dir: Directory containing the ONNX model to load.
    :param bool use_fp16: If True, feed float16 input and verify float16 output; otherwise use float32.
    """
    onnx_model_path = Path(output_dir, "test.onnx").as_posix()
    so = onnxruntime.SessionOptions()
    so.register_custom_ops_library(get_library_path())
    ort_session = onnxruntime.InferenceSession(onnx_model_path, so)
    inpt = np.random.rand(6).astype(np.float16 if use_fp16 else np.float32)
    for _ in range(5):
        ort_inputs = {"input": inpt}
        out = ort_session.run(None, ort_inputs)[0]
    assert out.dtype == inpt.dtype, f"Expected output dtype {inpt.dtype}, got {out.dtype}"
    print(inpt - out)


def _run_with_input(output_dir: str, inpt: np.ndarray) -> np.ndarray:
    """Load the BFP custom-op model from output_dir and run a single inference.

    :param str output_dir: Directory containing the saved ``test.onnx`` model file.
    :param np.ndarray inpt: Input tensor to feed under the ``"input"`` binding.

    :return: The first output tensor produced by the ORT session.
    """
    onnx_model_path = Path(output_dir, "test.onnx").as_posix()
    so = onnxruntime.SessionOptions()
    so.register_custom_ops_library(get_library_path())
    ort_session = onnxruntime.InferenceSession(onnx_model_path, so)
    return ort_session.run(None, {"input": inpt})[0]


class TestCustomOpsBFP(unittest.TestCase):
    @use_temporary_directory
    def test_custom_ops_bfp(self, tmpdir: str):
        create_custom_op(tmpdir)
        run(tmpdir)

    @use_temporary_directory
    def test_custom_ops_bfp_fp16(self, tmpdir: str):
        """Test BFP custom op with float16 input/output tensors."""
        create_custom_op(tmpdir, use_fp16=True)
        run(tmpdir, use_fp16=True)

    @use_temporary_directory
    def test_convert_to_bfloat_only_fp32(self, tmpdir: str):
        """convert_to_bfloat_before_bfp=2 with float32: output dtype is preserved."""
        create_bfloat_only_model(tmpdir, use_fp16=False)
        inpt = np.random.rand(16).astype(np.float32)
        out = _run_with_input(tmpdir, inpt)
        self.assertEqual(out.dtype, np.float32)

    @use_temporary_directory
    def test_convert_to_bfloat_only_fp16(self, tmpdir: str):
        """convert_to_bfloat_before_bfp=2 with float16: output dtype is preserved."""
        create_bfloat_only_model(tmpdir, use_fp16=True)
        inpt = np.random.rand(16).astype(np.float16)
        out = _run_with_input(tmpdir, inpt)
        self.assertEqual(out.dtype, np.float16)

    @use_temporary_directory
    def test_convert_to_bfloat_rounding_mode_numerical(self, tmpdir: str):
        """convert_to_bfloat_with_rounding_mode produces correct values on a tie input.

        The input 0x3F808000 is exactly halfway between BF16(1.0) and BF16(1.0078125).
          mode 0 (half away from zero) → 1.0078125
          mode 2 (half even)           → 1.0  (BF16 LSB is 0, round to even = down)
          mode 3 (truncate)            → 1.0
        """
        inpt = np.array([_BF16_TIE_VALUE], dtype=np.float32)

        rounds_up = {0: "half_away_from_zero"}
        rounds_down = {2: "half_even", 3: "truncate"}

        for rmode, name in rounds_up.items():
            with self.subTest(rounding_mode=rmode, name=name):
                create_bfloat_only_model(tmpdir, use_fp16=False, rounding_mode=rmode)
                out = _run_with_input(tmpdir, inpt)
                self.assertAlmostEqual(
                    float(out[0]), _BF16_CEIL, places=6, msg=f"rounding_mode={rmode} ({name}) should round up on tie"
                )

        for rmode, name in rounds_down.items():
            with self.subTest(rounding_mode=rmode, name=name):
                create_bfloat_only_model(tmpdir, use_fp16=False, rounding_mode=rmode)
                out = _run_with_input(tmpdir, inpt)
                self.assertAlmostEqual(
                    float(out[0]), _BF16_FLOOR, places=6, msg=f"rounding_mode={rmode} ({name}) should round down on tie"
                )


@pytest.mark.parametrize("onnx_target", ["GPU"], indirect=True)
@pytest.mark.parametrize("rounding_mode", range(4))
@pytest.mark.parametrize("use_fp16", [False, True])
def test_convert_to_bfloat_only_gpu_matches_cpu(onnx_target, tmp_path, use_fp16, rounding_mode):
    """convert_to_bfloat_before_bfp=2 on the GPU gives the output of the CPU, in every rounding mode, on ties with
    even and odd neighbours, the type's max and smallest subnormal, ±inf, NaN and an empty tensor."""
    dtype = np.float16 if use_fp16 else np.float32
    finfo = np.finfo(dtype)
    edges = [_BF16_TIE_VALUE, _BF16_ODD_TIE_VALUE, finfo.max, finfo.smallest_subnormal, np.inf, np.nan, 0.0]
    inpt = np.random.default_rng(0).standard_normal((2, 3, 17, 19)).astype(dtype)
    inpt.flat[: 2 * len(edges)] = edges + [-v for v in edges]
    create_bfloat_only_model(str(tmp_path), use_fp16=use_fp16, rounding_mode=rounding_mode)
    session = onnx_target.session(onnx.load(tmp_path / "test.onnx"))
    for x in (np.zeros((2, 0, 19), dtype), inpt):
        np.testing.assert_array_equal(session.run(None, {"input": x})[0], _run_with_input(str(tmp_path), x))


@pytest.mark.parametrize("onnx_target", ["CPU", "GPU"], indirect=True)
@pytest.mark.parametrize("rounding_mode", range(4))
@pytest.mark.parametrize("use_fp16", [False, True])
def test_convert_to_bfloat_only_keeps_nan(onnx_target, tmp_path, use_fp16, rounding_mode):
    """convert_to_bfloat_before_bfp=2 keeps every NaN a NaN, in every rounding mode: quiet, with only the lowest
    payload bit set, and with every payload bit set (CUDA's canonical NaN), of either sign."""
    if use_fp16:
        bits = np.array([0x7E00, 0x7C01, 0x7FFF, 0xFE00, 0xFC01, 0xFFFF], np.uint16)
    else:
        bits = np.array([0x7FC00000, 0x7F800001, 0x7FFFFFFF, 0xFFC00000, 0xFF800001, 0xFFFFFFFF], np.uint32)
    create_bfloat_only_model(str(tmp_path), use_fp16=use_fp16, rounding_mode=rounding_mode)
    session = onnx_target.session(onnx.load(tmp_path / "test.onnx"))
    out = session.run(None, {"input": bits.view(np.float16 if use_fp16 else np.float32)})[0]
    assert np.isnan(out).all(), out


if __name__ == "__main__":
    unittest.main()
