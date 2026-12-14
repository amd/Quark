#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import unittest
from pathlib import Path

import onnx
import torch
import torch.nn as nn
import yaml
from onnx import TensorProto

from quark.common.utils.testing_utils import use_temporary_directory
from quark.experimental.cli.main import main as cli
from quark.shapeshifter.passes.onnx_convert_fp32_to_fp16 import ONNXConvertFP32ToFP16Pass


class DoubleConvModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=1, kernel_size=3, stride=1, padding=1)
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.global_avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def prepare_model(output_dir):
    """Export an FP32 ONNX model (the input this pass is meant to convert)."""
    torch.manual_seed(42)
    model = DoubleConvModel()

    dummy_input = torch.randn(1, 3, 4, 4)
    onnx_model_path = Path(output_dir, "double_conv_model.onnx").as_posix()
    onnx_optimized_model_path = Path(output_dir, "double_conv_model_optimized.onnx").as_posix()
    torch.onnx.export(
        model, dummy_input, onnx_model_path, input_names=["input"], output_names=["output"], opset_version=17
    )

    print(f"Model has been saved to {onnx_model_path}")
    return onnx_model_path, onnx_optimized_model_path


def prepare_yaml(output_dir, onnx_model_path, onnx_optimized_model_path, keep_io_types=None, convert_fp32_to_fp16=True):
    yaml_path = Path(output_dir, "convert_fp32_to_fp16.yaml").as_posix()
    pass_config = {"convert_fp32_to_fp16": convert_fp32_to_fp16}
    if keep_io_types is not None:
        pass_config["keep_io_types"] = keep_io_types
    config = {
        "input_model_path": onnx_model_path,
        "passes": {"onnx_convert_fp32_to_fp16": pass_config},
        "output_model_path": onnx_optimized_model_path,
    }

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(config, f, allow_unicode=True, sort_keys=False)
    return yaml_path


def count_float_dtypes(onnx_optimized_model_path):
    """Return (fp32_count, fp16_count) over initializers and value infos."""
    model = onnx.load(onnx_optimized_model_path)
    fp32_count = 0
    fp16_count = 0

    for initializer in model.graph.initializer:
        if initializer.data_type == TensorProto.FLOAT:
            fp32_count += 1
        elif initializer.data_type == TensorProto.FLOAT16:
            fp16_count += 1

    for vi in list(model.graph.input) + list(model.graph.output) + list(model.graph.value_info):
        elem_type = vi.type.tensor_type.elem_type
        if elem_type == TensorProto.FLOAT:
            fp32_count += 1
        elif elem_type == TensorProto.FLOAT16:
            fp16_count += 1

    return fp32_count, fp16_count


def graph_io_dtypes(onnx_optimized_model_path):
    model = onnx.load(onnx_optimized_model_path)
    return {vi.type.tensor_type.elem_type for vi in list(model.graph.input) + list(model.graph.output)}


class TestShapeshifterConvertFP32ToFP16(unittest.TestCase):
    @use_temporary_directory
    def test_onnx_adapter_onnx_convert_fp32_to_fp16_pass(self, tmpdir: str):
        """The whole graph, including its I/O, becomes FP16."""
        onnx_model_path, onnx_optimized_model_path = prepare_model(tmpdir)
        yaml_path = prepare_yaml(tmpdir, onnx_model_path, onnx_optimized_model_path)
        cli(["shapeshifter", yaml_path])

        fp32_count, fp16_count = count_float_dtypes(onnx_optimized_model_path)
        self.assertGreater(fp16_count, 0, "Expected FP16 tensors after the conversion")
        self.assertEqual(fp32_count, 0, "Expected no FP32 tensors left after the conversion")
        self.assertEqual(graph_io_dtypes(onnx_optimized_model_path), {TensorProto.FLOAT16})
        onnx.checker.check_model(onnx.load(onnx_optimized_model_path), full_check=True)

    @use_temporary_directory
    def test_onnx_adapter_onnx_convert_fp32_to_fp16_pass_keep_io_types(self, tmpdir: str):
        """With keep_io_types the graph I/O stays FP32 while the body becomes FP16."""
        onnx_model_path, onnx_optimized_model_path = prepare_model(tmpdir)
        yaml_path = prepare_yaml(tmpdir, onnx_model_path, onnx_optimized_model_path, keep_io_types=True)
        cli(["shapeshifter", yaml_path])

        _, fp16_count = count_float_dtypes(onnx_optimized_model_path)
        self.assertGreater(fp16_count, 0, "Expected FP16 tensors in the converted body")
        self.assertEqual(graph_io_dtypes(onnx_optimized_model_path), {TensorProto.FLOAT})

    @use_temporary_directory
    def test_onnx_adapter_onnx_convert_fp32_to_fp16_pass_disabled(self, tmpdir: str):
        """With convert_fp32_to_fp16 False the pass is a no-op on the model.

        The engine hands _run_for_config the raw config dict, so a pass that is declared but
        switched off must leave the graph exactly as it found it rather than converting anyway.
        """
        onnx_model_path, onnx_optimized_model_path = prepare_model(tmpdir)
        yaml_path = prepare_yaml(tmpdir, onnx_model_path, onnx_optimized_model_path, convert_fp32_to_fp16=False)
        cli(["shapeshifter", yaml_path])

        fp32_count, fp16_count = count_float_dtypes(onnx_optimized_model_path)
        self.assertEqual(fp16_count, 0, "the disabled pass converted tensors to FP16")
        self.assertGreater(fp32_count, 0, "expected the FP32 tensors to survive untouched")
        self.assertEqual(graph_io_dtypes(onnx_optimized_model_path), {TensorProto.FLOAT})

    def test_declared_defaults_match_the_runtime_fallbacks(self):
        """The declared schema and the fallbacks the pass actually applies must agree.

        The engine calls ``_run_for_config`` with the raw config dict and never consults
        ``_default_config``, so the pass supplies its own defaults via ``config.get(...)``. Nothing
        keeps the two in step, and the first test above relies on the declared values: it omits
        ``keep_io_types`` and ``disable_shape_infer`` and expects FP16 graph I/O. This pins the
        declared defaults so that changing one without the other fails here rather than silently
        changing what an abbreviated pass config does.
        """
        declared = ONNXConvertFP32ToFP16Pass({})._default_config()

        self.assertEqual(set(declared), {"convert_fp32_to_fp16", "keep_io_types", "disable_shape_infer"})
        self.assertTrue(declared["convert_fp32_to_fp16"].required)
        self.assertIs(declared["convert_fp32_to_fp16"].default_value, True)
        self.assertIs(declared["keep_io_types"].default_value, False)
        self.assertIs(declared["disable_shape_infer"].default_value, False)

    def test_user_config_overrides_the_declared_defaults(self):
        """``config.update(self.config)`` must let a user value win over the declared default."""
        declared = ONNXConvertFP32ToFP16Pass({"keep_io_types": True})._default_config()
        self.assertIs(declared["keep_io_types"], True)


if __name__ == "__main__":
    unittest.main()
