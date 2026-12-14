#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Subpixel QAT export integration requiring optional ONNX Runtime support."""

import numpy as np
import onnx
import pytest
import torch
from test_fx_subpixel_conv import UpConv, UpConvAct, config, export, limit_cpu_threads  # noqa: F401

from quark.torch import ModelQuantizer, export_onnx
from quark.torch.quantization.nn.modules.quantize_conv import QuantConv2d
from quark.torch.quantization.tensor_quantize import ScaledFakeQuantize

ort = pytest.importorskip("onnxruntime")


@pytest.mark.parametrize("mode,groups", [("zeros", 1), ("replicate", 4)])
def test_qat_training_freeze_and_onnx_export(tmp_path, mode, groups):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        graph, x = export(UpConv(mode=mode, groups=groups))
    quantizer = ModelQuantizer(config(True, quantized=True))
    prepared = quantizer.quantize_model(graph, [x])
    for module in prepared.modules():
        if isinstance(module, ScaledFakeQuantize):
            module.disable_observer()
    conv = next(m for m in prepared.modules() if isinstance(m, QuantConv2d))
    assert conv.weight.shape == (32, 4 // groups, 2, 2)
    initial = conv.weight.detach().clone()
    optimizer = torch.optim.SGD(prepared.parameters(), lr=0.01)
    optimizer.zero_grad()
    loss = prepared(x).square().mean()
    loss.backward()
    assert conv.weight.grad is not None and torch.isfinite(conv.weight.grad).all()
    optimizer.step()
    assert not torch.equal(initial, conv.weight)
    frozen = quantizer.freeze(prepared.eval())
    export_onnx(frozen, tmp_path, (x,), opset_version=20, input_names=["x"], output_names=["y"])
    model = onnx.load(tmp_path / "quark_model.onnx")
    onnx.checker.check_model(model, full_check=True)
    kinds = [n.op_type for n in model.graph.node]
    assert "Resize" not in kinds and kinds.count("DepthToSpace") == 1 and kinds.count("Slice") == 1
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    # Check the exported QDQ graph directly. Optional ORT quantized Conv
    # fusions use backend-specific kernels with different numerical behavior.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"x": x.numpy()})[0]
    with torch.no_grad():
        reference = frozen(x).numpy()
    # CPU convolution accumulation near a rounding boundary can select an
    # adjacent INT8 bin; this check compares exported execution, not FP parity.
    scales = [
        m.scale.max().item() for m in frozen.modules() if hasattr(m, "scale") and isinstance(m.scale, torch.Tensor)
    ]
    np.testing.assert_allclose(actual, reference, atol=max(scales) * 1.01, rtol=0)


@pytest.mark.parametrize("mode,groups", [("zeros", 1), ("replicate", 4)])
@pytest.mark.parametrize("consumer", [None, "conv"])
def test_onnx_qdq_count_matches_baseline(tmp_path, mode, groups, consumer):
    def quantize_and_export(enabled):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            graph, x = export(UpConvAct(torch.nn.ReLU(), consumer, mode=mode, groups=groups))
        quantizer = ModelQuantizer(config(enabled, quantized=True))
        frozen = quantizer.freeze(quantizer.quantize_model(graph, [x]).eval())
        out = tmp_path / str(enabled)
        export_onnx(frozen, out, (x,), opset_version=20, input_names=["x"], output_names=["y"])
        model = onnx.load(out / "quark_model.onnx")
        return [n.op_type for n in model.graph.node]

    baseline, converted = quantize_and_export(False), quantize_and_export(True)
    assert converted.count("QuantizeLinear") == baseline.count("QuantizeLinear")
    conv = converted.index("Conv")
    assert converted[conv + 1] == "Relu"
