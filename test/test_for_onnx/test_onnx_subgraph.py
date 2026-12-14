#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Coverage tests for ``quark.onnx.algorithm.finetuning.onnx_subgraph``.

The full ``Subgraph`` constructor needs a matched float/quantized model pair and
ORT inference, so the self-contained helper methods are exercised against a bare
``Subgraph.__new__`` shell with only the attributes each method reads. This keeps
the execution-provider parsing, the data-concatenation and the cleanup paths unit
testable without a GPU. ``ort.get_available_providers`` is monkeypatched to stand
in for ROCm / CUDA availability.
"""

import os

import numpy as np
import onnx
import onnx.helper
import onnx.numpy_helper
from onnx import TensorProto

from quark.onnx.algorithm.finetuning import onnx_subgraph as og
from quark.onnx.algorithm.finetuning.onnx_subgraph import Subgraph


def _shell(**attrs) -> Subgraph:
    """A Subgraph instance bypassing __init__, with only the given attributes set."""
    obj = Subgraph.__new__(Subgraph)
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


class _Reader:
    """Minimal data reader with the reset_iter/get_next protocol Subgraph expects."""

    def __init__(self, items):
        self.items = items
        self._i = 0

    def reset_iter(self):
        self._i = 0

    def get_next(self):
        if self._i < len(self.items):
            v = self.items[self._i]
            self._i += 1
            return v
        return None


def _conv_model(batch=1) -> onnx.ModelProto:
    w = onnx.numpy_helper.from_array(np.zeros((4, 3, 3, 3), np.float32), "w")
    conv = onnx.helper.make_node("Conv", ["input", "w"], ["output"], name="Conv", pads=[1, 1, 1, 1])
    graph = onnx.helper.make_graph(
        [conv],
        "conv",
        [onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, [batch, 3, 8, 8])],
        [onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, [batch, 4, 8, 8])],
        initializer=[w],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model


# --- onnx_execution_providers -----------------------------------------------


def test_providers_cpu_default():
    sg = _shell(ort_infer_device="cpu")
    assert sg.onnx_execution_providers() == (["CPUExecutionProvider"], None)


def test_providers_cuda_no_gpu_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(og.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    sg = _shell(ort_infer_device="cuda")
    providers, options = sg.onnx_execution_providers()
    assert providers == ["CPUExecutionProvider"]  # warned, fell back
    assert options is None  # bare "cuda" -> no device ids


def test_providers_cuda_device_ids(monkeypatch):
    monkeypatch.setattr(og.ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    sg = _shell(ort_infer_device="cuda:0,1")
    providers, options = sg.onnx_execution_providers()
    # Two device ids -> provider list is duplicated and options carry both ids.
    assert options == [{"device_id": "0"}, {"device_id": "1"}]
    assert len(providers) == 2


def test_providers_rocm_available(monkeypatch):
    monkeypatch.setattr(og.ort, "get_available_providers", lambda: ["ROCMExecutionProvider"])
    sg = _shell(ort_infer_device="cuda:0")
    providers, options = sg.onnx_execution_providers()
    assert providers == ["ROCMExecutionProvider"]
    assert options == [{"device_id": "0"}]


def test_providers_cuda_available(monkeypatch):
    monkeypatch.setattr(og.ort, "get_available_providers", lambda: ["CUDAExecutionProvider"])
    sg = _shell(ort_infer_device="cuda:2")
    providers, options = sg.onnx_execution_providers()
    assert providers == ["CUDAExecutionProvider"]
    assert options == [{"device_id": "2"}]


# --- get_all_input ----------------------------------------------------------


def test_get_all_input_concatenates_batches():
    reader = _Reader([{"input": np.ones((1, 3), np.float32)}, {"input": np.full((1, 3), 2.0, np.float32)}])
    sg = _shell(data_reader=reader, data_size=float("inf"))
    result, count = sg.get_all_input()
    assert count == 2
    assert result["input"].shape == (2, 3)  # two batches concatenated along axis 0


def test_get_all_input_empty_reader():
    sg = _shell(data_reader=_Reader([]), data_size=float("inf"))
    assert sg.get_all_input() == ({}, 0)


# --- convert_qmodel_batch_size ----------------------------------------------


def test_convert_qmodel_batch_size():
    sg = _shell(qmodel=_conv_model(batch=1), qbatch_size=3)
    out = sg.convert_qmodel_batch_size()
    assert out.graph.input[0].type.tensor_type.shape.dim[0].dim_value == 3


# --- clean_up ---------------------------------------------------------------


def test_clean_up_removes_temp_dir():
    import tempfile

    td = tempfile.TemporaryDirectory()
    name = td.name
    assert os.path.isdir(name)
    sg = _shell(temp_dir=td, origin_launch_mode=None)
    os.environ.pop("CUDA_LAUNCH_BLOCKING", None)
    sg.clean_up()
    assert not os.path.isdir(name)  # temp dir removed


def test_clean_up_pops_cuda_launch_blocking(monkeypatch):
    # origin_launch_mode is None but the env var is set -> it is popped.
    monkeypatch.setenv("CUDA_LAUNCH_BLOCKING", "1")
    sg = _shell(temp_dir=None, origin_launch_mode=None)
    sg.clean_up()
    assert "CUDA_LAUNCH_BLOCKING" not in os.environ
