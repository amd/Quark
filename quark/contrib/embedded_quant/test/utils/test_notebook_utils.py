# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Backend selection checks without requiring an accelerator."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import onnx
import onnxruntime as ort
import pytest

from examples.contrib.embedded_quant import notebook_utils


@pytest.mark.parametrize("device", ["auto", "cpu"])
def test_cpu_selection(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    assert notebook_utils.select_notebook_provider(device) == "CPUExecutionProvider"


def test_explicit_missing_rocm_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="unavailable"):
        notebook_utils.select_notebook_provider("rocm")


@pytest.mark.parametrize("device", ["auto", "rocm"])
def test_rocm_selected_after_execution(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider", "ROCMExecutionProvider"])
    session = Mock()
    session.get_providers.return_value = ["ROCMExecutionProvider", "CPUExecutionProvider"]
    monkeypatch.setattr(ort, "InferenceSession", Mock(return_value=session))
    assert notebook_utils.select_notebook_provider(device) == "ROCMExecutionProvider"
    session.run.assert_called_once()
    session.disable_fallback.assert_called_once()


@pytest.mark.parametrize("failure", ["initialization", "fallback", "execution"])
def test_auto_rejects_broken_rocm(failure: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider", "ROCMExecutionProvider"])
    session = Mock()
    session.get_providers.return_value = (
        ["CPUExecutionProvider"] if failure == "fallback" else ["ROCMExecutionProvider", "CPUExecutionProvider"]
    )
    if failure == "execution":
        session.run.side_effect = RuntimeError("GPU unavailable")
    factory = Mock(return_value=session)
    if failure == "initialization":
        factory.side_effect = RuntimeError("Missing ROCm library")
    monkeypatch.setattr(ort, "InferenceSession", factory)
    assert notebook_utils.select_notebook_provider("auto") == "CPUExecutionProvider"
    with pytest.raises(RuntimeError, match="cannot initialize or execute"):
        notebook_utils.select_notebook_provider("rocm")


def test_real_cpu_inference(tmp_path: Path) -> None:
    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [onnx.helper.make_node("MatMul", ["x", "x"], ["y"])],
            "cpu_smoke",
            [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [2, 2])],
            [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [2, 2])],
        ),
        opset_imports=[onnx.helper.make_opsetid("", 17)],
        ir_version=9,
    )
    path = tmp_path / "model.onnx"
    onnx.save(model, path)
    session = notebook_utils.make_notebook_session(str(path), "CPUExecutionProvider")
    np.testing.assert_allclose(session.run(None, {"x": np.ones((2, 2), dtype=np.float32)})[0], 2)


@pytest.mark.parametrize(
    ("provider", "expected_library"),
    [("CPUExecutionProvider", "cpu_ops.so"), ("ROCMExecutionProvider", "gpu_ops.so")],
)
def test_custom_ops_match_session_provider(
    provider: str, expected_library: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import quark.onnx.operators.custom_ops as custom_ops

    model = onnx.helper.make_model(
        onnx.helper.make_graph(
            [onnx.helper.make_node("BFPQuantizeDequantize", ["x"], ["y"], domain="com.amd.quark")],
            "custom_ops",
            [],
            [],
        )
    )
    monkeypatch.setattr(onnx, "load", lambda *args, **kwargs: model)
    monkeypatch.setattr(notebook_utils, "_cpu_custom_ops_library", lambda: "cpu_ops.so")
    monkeypatch.setattr(custom_ops, "get_library_path", lambda device: "gpu_ops.so")
    options = Mock()
    monkeypatch.setattr(ort, "SessionOptions", lambda: options)
    session = Mock()
    session.get_providers.return_value = [provider]
    factory = Mock(return_value=session)
    monkeypatch.setattr(ort, "InferenceSession", factory)
    assert notebook_utils.make_notebook_session("model.onnx", provider) is session
    options.register_custom_ops_library.assert_called_once_with(expected_library)
    assert factory.call_args.kwargs["providers"][0] == provider
