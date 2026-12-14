# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Import the pyvaisw-backed modules against a stub pyvaisw.

These tests run whether or not pyvaisw is installed: the modules are re-imported against a
stub, then the real modules (if any) are restored at the end of each test.
"""

import importlib
import sys
import types
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import onnx
import onnx.helper as oh
import pytest

_UTILS = "quark.contrib.embedded_quant.utils"
_DEEP_QUANTIZATION = "quark.contrib.embedded_quant.algorithms.deep_quantization"
_EQUIVALENCE = f"{_UTILS}.equivalence"
_DEEP_Q_MODEL_QUANTIZER = f"{_DEEP_QUANTIZATION}.deep_q_model_quantizer"
_MISSING = object()

# Names each pyvaisw submodule must provide for the modules under test to import.
_STUB_NAMES = {
    "pyvaisw.embedded_quant": (
        "build_deep_quantization_cfg",
        "run_deep_quantization",
        "parse_input_infos",
        "onnx_to_iriz",
        "iriz_to_onnx",
        "run_iriz_graph",
        "onnx_iriz_equivalence",
        "set_verbose",
    ),
    "pyvaisw.iriz": (
        "Graph",
        "OpInput",
        "OpType",
        "create_flex_qdq",
        "make_constant_node",
        "make_node",
        "update_shape",
        "read_iriz",
    ),
    "pyvaisw.quantizationv2": ("PyVaiswQuantizationFloat32",),
    "pyvaisw.utils": ("LayerMode",),
}


@pytest.fixture
def stubbed_modules(monkeypatch: pytest.MonkeyPatch) -> Iterator[dict[str, types.ModuleType]]:
    """Import equivalence and deep_q_model_quantizer against a stub pyvaisw."""
    package = types.ModuleType("pyvaisw")
    monkeypatch.setitem(sys.modules, "pyvaisw", package)
    for module_name, names in _STUB_NAMES.items():
        module = types.ModuleType(module_name)
        for name in names:
            setattr(module, name, MagicMock(name=name))
        setattr(package, module_name.rsplit(".", 1)[1], module)
        monkeypatch.setitem(sys.modules, module_name, module)

    # Unload the modules under test, and remember the package attributes the import sets.
    saved_attributes: list[tuple[types.ModuleType, str, Any]] = []
    for module_name in (_EQUIVALENCE, _DEEP_Q_MODEL_QUANTIZER):
        monkeypatch.delitem(sys.modules, module_name, raising=False)
        parent_name, attribute = module_name.rsplit(".", 1)
        parent = importlib.import_module(parent_name)
        saved_attributes.append((parent, attribute, parent.__dict__.get(attribute, _MISSING)))
        parent.__dict__.pop(attribute, None)

    try:
        yield {
            "equivalence": importlib.import_module(_EQUIVALENCE),
            "deep_q_model_quantizer": importlib.import_module(_DEEP_Q_MODEL_QUANTIZER),
        }
    finally:
        for parent, attribute, value in saved_attributes:
            if value is _MISSING:
                parent.__dict__.pop(attribute, None)
            else:
                setattr(parent, attribute, value)


class _DictReader:
    """Calibration reader that returns the given samples, then None."""

    def __init__(self, samples: list[dict[str, np.ndarray]]) -> None:
        self.input_name = "input"
        self._samples = samples
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self._samples):
            return None
        sample = self._samples[self._index]
        self._index += 1
        return sample

    def reset_iter(self) -> None:
        self._index = 0


def _tiny_model() -> onnx.ModelProto:
    node = oh.make_node("Relu", ["input"], ["output"])
    graph = oh.make_graph(
        [node],
        "tiny",
        [oh.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 2])],
        [oh.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 2])],
    )
    return oh.make_model(graph)


def _patch_pipeline(monkeypatch: pytest.MonkeyPatch, module: types.ModuleType) -> dict[str, MagicMock]:
    mocks = {
        "onnx_to_iriz": MagicMock(name="onnx_to_iriz"),
        "iriz_to_onnx": MagicMock(name="iriz_to_onnx", return_value=_tiny_model()),
        "set_verbose": MagicMock(name="set_verbose"),
    }
    for name, mock in mocks.items():
        monkeypatch.setattr(module, name, mock)
    monkeypatch.setattr(module.DeepQModelQuantizer, "_run_equivalence_check", MagicMock())
    return mocks


def test_equivalence_uses_the_pyvaisw_api_wrapper(stubbed_modules: dict[str, types.ModuleType]) -> None:
    utils = importlib.import_module(_UTILS)
    equivalence = stubbed_modules["equivalence"]
    assert equivalence.onnx_iriz_equivalence is utils.onnx_iriz_equivalence
    assert equivalence.run_iriz_graph is utils.run_iriz_graph
    assert equivalence.parse_input_infos is utils.parse_input_infos


def test_quantize_model_exports_the_iriz_graph(
    stubbed_modules: dict[str, types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    module = stubbed_modules["deep_q_model_quantizer"]
    mocks = _patch_pipeline(monkeypatch, module)
    sample = np.ones((1, 2), dtype=np.float32)

    result = module.DeepQModelQuantizer().quantize_model(_tiny_model(), _DictReader([{"input": sample}]))

    assert result is mocks["iriz_to_onnx"].return_value
    kwargs = mocks["iriz_to_onnx"].call_args.kwargs
    assert kwargs["iriz_graph"] is mocks["onnx_to_iriz"].return_value
    assert kwargs["input_data"][0] is sample
    mocks["set_verbose"].assert_called_once_with(False)


def test_quantize_model_rejects_an_empty_reader(
    stubbed_modules: dict[str, types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    module = stubbed_modules["deep_q_model_quantizer"]
    mocks = _patch_pipeline(monkeypatch, module)

    with pytest.raises(RuntimeError, match="returned no sample"):
        module.DeepQModelQuantizer().quantize_model(_tiny_model(), _DictReader([]))
    mocks["iriz_to_onnx"].assert_not_called()


def test_quantize_model_rejects_a_missing_export(
    stubbed_modules: dict[str, types.ModuleType], monkeypatch: pytest.MonkeyPatch
) -> None:
    module = stubbed_modules["deep_q_model_quantizer"]
    mocks = _patch_pipeline(monkeypatch, module)
    mocks["iriz_to_onnx"].return_value = None

    with pytest.raises(AssertionError):
        module.DeepQModelQuantizer().quantize_model(_tiny_model(), _DictReader([{"input": np.ones((1, 2))}]))
