#
# Copyright (C) 2025, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import CalibrationDataReader

from quark.common.utils.testing_utils import use_temporary_directory
from quark.onnx import (
    AdaQuantConfig,
    AdaRoundConfig,
    ModelQuantizer,
    QConfig,
    QLayerConfig,
    QuantGranularity,
    UInt8Spec,
)

input_tensor = np.array(
    [
        [
            [
                [0.26921557, 0.79500909, 0.6102178, 0.04375664],
                [0.06221361, 0.98258356, 0.38635129, 0.06492238],
                [0.49631707, 0.35442799, 0.51719146, 0.52100111],
                [0.04145599, 0.88960236, 0.50627326, 0.57204613],
            ],
            [
                [0.99185097, 0.93582153, 0.13174529, 0.42896287],
                [0.14552133, 0.02538564, 0.0732355, 0.25725371],
                [0.09856916, 0.43015628, 0.55679755, 0.66560074],
                [0.9439425, 0.45701841, 0.86791293, 0.64728276],
            ],
            [
                [0.29159685, 0.79021383, 0.3117182, 0.11342342],
                [0.16660495, 0.46426165, 0.31348552, 0.143383],
                [0.96454802, 0.63258874, 0.30295267, 0.96720039],
                [0.29879457, 0.79916527, 0.02905061, 0.20115725],
            ],
        ]
    ]
).astype(np.float32)

# Recorded on PyTorch < 2.15. PyTorch 2.15 produces values that differ by at most
# one quantization step (~0.0138), which stays within atol=1e-1, so the test still
# passes without a version branch. AdaRound only optimizes rounding direction (a
# binary per-weight decision), so its output is bounded to ±1 step regardless of
# graph changes — unlike AdaQuant whose gradient-based scale/zero-point search is
# sensitive to graph structure and can diverge much further.
adaround_output_tensor = np.array(
    [
        [
            [
                [-0.13814753, 0.34536883, -0.16577704, 1.2502352],
                [-0.08288852, 0.26248032, 0.08288852, 0.91177374],
                [-0.09670328, -0.09670328, -0.1519623, 1.5265303],
                [-0.03453688, -0.16577704, -0.16577704, 1.5541598],
                [-0.1174254, 0.10361066, 1.3331238, -0.1174254],
                [-0.08288852, 0.23485081, 0.18649918, 0.8357926],
                [1.4229196, -0.09670328, -0.02072213, -0.13124016],
                [-0.16577704, 0.1519623, 1.4229196, -0.16577704],
                [0.6147565, -0.1519623, -0.15886967, 1.0430139],
                [0.9255885, -0.16577704, -0.13124016, 0.7045525],
                [-0.1174254, 0.06216639, -0.0897959, 1.3331238],
                [1.5817894, -0.16577704, -0.06216639, -0.16577704],
                [0.40753523, 0.02072213, 0.84960735, -0.08288852],
                [-0.1519623, 0.3868131, 1.1604394, -0.1174254],
                [0.69073766, 0.01381475, 0.5664049, -0.08288852],
                [-0.16577704, 0.25557294, 1.3331238, -0.14505492],
            ]
        ]
    ]
).astype(np.float32)

adaquant_output_tensor = np.array(
    [
        [
            [
                [-0.16577704, 0.24866557, -0.15886967, 1.3538458],
                [-0.08288852, 0.31083196, 0.58712703, 0.34536883],
                [0.35227624, -0.15886967, -0.13124016, 1.2018836],
                [-0.1519623, -0.02762951, -0.14505492, 1.4989008],
                [-0.16577704, 0.1519623, 1.409105, -0.1519623],
                [-0.08288852, 0.09670328, 0.6562008, 0.52496064],
                [1.0015696, -0.01381475, 0.29701722, -0.0897959],
                [-0.13814753, 0.22103606, 1.3054942, -0.15886967],
                [0.06907377, -0.13124016, -0.13124016, 1.3952901],
                [0.5111459, -0.16577704, -0.13124016, 1.1051803],
                [-0.13124016, 0.06216639, -0.13124016, 1.3952901],
                [1.409105, -0.16577704, 0.13124016, -0.14505492],
                [1.0568286, -0.13814753, 0.43516475, -0.10361066],
                [0.37990573, 0.00690738, 0.897959, -0.08288852],
                [1.0430139, -0.08288852, 0.36609098, -0.09670328],
                [0.6009418, -0.06907377, 0.79434836, -0.0897959],
            ]
        ],
    ]
).astype(np.float32)

# PyTorch >= 2.15 changed the TorchScript ONNX export of LayerNorm, producing a
# different subgraph that shifts the per-channel quantization axis used by AdaQuant,
# causing it to converge to a different solution.
adaquant_output_tensor_torch_2_15 = np.array(
    [
        [
            [
                [-0.1519623, 0.1795918, -0.16577704, 1.3952901],
                [-0.08288852, 0.13814753, 0.46970162, 0.6285713],
                [1.1120877, -0.15886967, -0.1519623, 0.52496064],
                [-0.10361066, 0.13124016, -0.07598115, 1.2502352],
                [-0.16577704, 0.1519623, 1.409105, -0.1519623],
                [-0.08288852, 0.0897959, 0.6423861, 0.5111459],
                [1.0015696, -0.01381475, 0.29701722, -0.0897959],
                [-0.13814753, 0.22103606, 1.3054942, -0.15886967],
                [0.01381475, -0.13124016, -0.1174254, 1.409105],
                [0.9255885, -0.16577704, -0.13814753, 0.69073766],
                [-0.10361066, 0.12433279, -0.07598115, 1.2502352],
                [1.5265303, -0.16577704, -0.01381475, -0.15886967],
                [1.0568286, -0.13814753, 0.43516475, -0.10361066],
                [0.36609098, 0.00690738, 0.897959, -0.0897959],
                [1.0291991, -0.08288852, 0.36609098, -0.09670328],
                [0.6009418, -0.06907377, 0.79434836, -0.0897959],
            ]
        ],
    ]
).astype(np.float32)


def _torch_version_tuple():
    return tuple(int(x) for x in torch.__version__.split(".")[:2])


# In order to cover all the op types we supported, we create a customized model here
class CustomModel(torch.nn.Module):
    def __init__(self, in_channels=3, out_channels=4, kernel_size=3, matmul_dim=4, layernorm_dim=4):
        super().__init__()

        self.conv = torch.nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=kernel_size // 2)
        self.matmul_weight = torch.nn.Parameter(torch.randn(matmul_dim, matmul_dim))
        self.layernorm = torch.nn.LayerNorm(layernorm_dim)
        self.gelu = torch.nn.GELU()

    def forward(self, x):
        x = self.conv(x)  # [batch_size, out_channels, height, width]
        # Flatten for MatMul (assuming batch x sequence x features)
        batch_size = x.size(0)
        x = x.view(batch_size, -1, x.size(1))  # Reshape for MatMul
        x = torch.matmul(x, self.matmul_weight)
        x = self.layernorm(x)
        x = self.gelu(x)  # [batch_size, height * width, out_channels]
        return x


def prepare_model(output_dir):
    torch.manual_seed(42)
    model = CustomModel()

    dummy_input = torch.randn(1, 3, 4, 4)

    onnx_model_path = Path(output_dir, "simple_custom_model.onnx").as_posix()
    quant_onnx_model_path = Path(output_dir, "simple_custom_model_quantized.onnx").as_posix()

    torch.onnx.export(
        model,
        dummy_input,
        onnx_model_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        dynamo=False,
    )

    print(f"Model has been saved to {onnx_model_path}")
    return onnx_model_path, quant_onnx_model_path


class DataReader(CalibrationDataReader):
    def __init__(self, input_tensor):
        self.data = [input_tensor]
        self.input_name = "input"
        self.index = 0

    def get_next(self):
        if self.index < len(self.data):
            input_dict = {self.input_name: self.data[self.index]}
            self.index += 1
            return input_dict
        else:
            return None

    def rewind(self):
        self.index = 0


def prepare_adaround_config(MemOptLevel: int = 0, SelectMaxMemLayer: bool = False):
    adaround_algo = AdaRoundConfig(
        learning_rate=0.1,
        fixed_seed=1705472343,
        batch_size=1,
        num_iterations=100,
        output_qdq=True,
        mem_opt_level=MemOptLevel,
        select_max_mem_layer=SelectMaxMemLayer,
    )
    act_spec = UInt8Spec()
    act_spec.set_symmetric(False)
    weight_spec = UInt8Spec()
    weight_spec.set_symmetric(True)
    weight_spec.set_quant_granularity(QuantGranularity.Channel)
    quant_config = QConfig(
        global_config=QLayerConfig(activation=act_spec, weight=weight_spec), algo_config=[adaround_algo]
    )
    return quant_config


def prepare_adaquant_config(MemOptLevel: int = 0, SelectMaxMemLayer: bool = False):
    adaround_algo = AdaQuantConfig(
        learning_rate=0.1,
        fixed_seed=1705472343,
        batch_size=1,
        num_iterations=100,
        output_qdq=True,
        mem_opt_level=MemOptLevel,
        select_max_mem_layer=SelectMaxMemLayer,
    )
    act_spec = UInt8Spec()
    act_spec.set_symmetric(False)
    weight_spec = UInt8Spec()
    weight_spec.set_symmetric(True)
    weight_spec.set_quant_granularity(QuantGranularity.Channel)
    quant_config = QConfig(
        global_config=QLayerConfig(activation=act_spec, weight=weight_spec), algo_config=[adaround_algo]
    )
    return quant_config


def prepare_data():
    data_reader = DataReader(input_tensor)
    return data_reader


def prepare_quantizer(quant_config):
    quantizer = ModelQuantizer(quant_config)
    return quantizer


def quantize_static(quantizer, input_model_path, output_model_path, data_reader):
    quantizer.quantize_model(input_model_path, output_model_path, data_reader)
    print("Quantized the ONNX model and saved it at:", output_model_path)
    return output_model_path


def infer_quantized_model(quantized_model_path):
    # Disabling ORT Graph Optimization to achieve reproducible golden numbers across different servers
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(quantized_model_path, sess_options=so)
    input_name = sess.get_inputs()[0].name
    output_name = sess.get_outputs()[0].name
    input_data = input_tensor
    output = sess.run([output_name], {input_name: input_data})
    print(f"Model output: {output}")
    return output


def tensor_quantize(output_dir, quant_config):
    input_model_path, output_model_path = prepare_model(output_dir)
    data_reader = prepare_data()
    quantizer = prepare_quantizer(quant_config)
    quantized_model_path = quantize_static(quantizer, input_model_path, output_model_path, data_reader)
    output = infer_quantized_model(quantized_model_path)
    return output


class TestMemoryProfiling(unittest.TestCase):
    @use_temporary_directory
    def test_quantize_fastft_adaround(self, tmpdir: str):
        quant_config = prepare_adaround_config(MemOptLevel=0, SelectMaxMemLayer=True)
        output = tensor_quantize(tmpdir, quant_config)
        comp_equal = np.allclose(output, adaround_output_tensor, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    @use_temporary_directory
    def test_quantize_fastft_adaquant(self, tmpdir: str):
        quant_config = prepare_adaquant_config(MemOptLevel=0, SelectMaxMemLayer=True)
        output = tensor_quantize(tmpdir, quant_config)
        expected = adaquant_output_tensor_torch_2_15 if _torch_version_tuple() >= (2, 15) else adaquant_output_tensor
        comp_equal = np.allclose(output, expected, atol=1e-1)
        self.assertEqual(np.all(comp_equal), True)

    # @use_temporary_directory
    # def test_gpu_memory_profiling(self, tmpdir: str):
    #     save_path = os.path.join(tmpdir, "gpu_memory_usage.png")
    #     monitor_rocm_memory(gpu_ids=[6], interval=1, duration=10, save_path=save_path, save_csv=False)


if __name__ == "__main__":
    unittest.main()
