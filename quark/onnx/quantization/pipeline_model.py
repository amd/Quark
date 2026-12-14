#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The one object that travels through the ONNX quantization pipeline.

:py:attr:`OnnxPipelineModel.model` is the model as of now: float before quantization, quantized
after. Everything else on it is an artifact the pipeline produced, which an algorithm reads instead
of taking a dozen loose arguments. Reading an artifact before the step that sets it raises.
"""

from __future__ import annotations

from typing import Any, Generic, NamedTuple, TypeVar

import onnx

__all__ = ["NodeSelection", "OnnxPipelineModel", "PipelineFieldNotSetError", "StopPipeline"]

_T = TypeVar("_T")


class PipelineFieldNotSetError(AttributeError):
    """Raised on reading an :py:class:`OnnxPipelineModel` artifact before the step that sets it."""


class StopPipeline(Exception):
    """Raised by a pipeline step to end the run, with what the run returns."""

    def __init__(self, result: onnx.ModelProto | None) -> None:
        super().__init__("The quantization pipeline stopped.")
        self.result = result


class _PipelineField(Generic[_T]):
    def __init__(self, set_by: str) -> None:
        self._set_by = set_by

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name
        self._slot = f"_{name}"

    def __get__(self, instance: Any, owner: type | None = None) -> _T:
        if instance is None:
            return self  # type: ignore[return-value]
        try:
            return getattr(instance, self._slot)  # type: ignore[no-any-return]
        except AttributeError:
            raise PipelineFieldNotSetError(
                f"OnnxPipelineModel.{self._name} is not set yet: it is recorded {self._set_by}. "
                f"An algorithm reading it must run after that point."
            ) from None

    def __set__(self, instance: Any, value: _T) -> None:
        setattr(instance, self._slot, value)


class NodeSelection(NamedTuple):
    """Which nodes the quantizer is to touch. The lists are the pipeline's own: read, do not keep."""

    nodes_to_quantize: list[str]
    nodes_to_exclude: list[str]
    op_types_to_quantize: list[str]


class OnnxPipelineModel:
    """The model being quantized, and the artifacts the pipeline has produced for it so far.

    :param onnx.ModelProto model: The model to start from.
    :param bool use_external_data_format: Whether the model is saved with external data (>2GB).
    :param dict extra_options: The run's ``extra_options``, which the built-in algorithms read their
        settings from. The pipeline keeps normalizing this same dict as it goes, so an algorithm
        reads it as of the point it runs at.
    """

    float_model: _PipelineField[onnx.ModelProto] = _PipelineField("just before quantization starts")
    node_selection: _PipelineField[NodeSelection] = _PipelineField("once the op types to quantize are resolved")
    tensors_range: _PipelineField[Any] = _PipelineField("after calibration")
    #: The ``QuantizeConfig`` the quantizer ran with, as it was normalized on the way.
    applied: _PipelineField[Any] = _PipelineField("by the quantizer, once it has run")

    def __init__(
        self,
        model: onnx.ModelProto,
        *,
        use_external_data_format: bool = False,
        extra_options: dict[str, Any] | None = None,
    ) -> None:
        self.model = model
        self.use_external_data_format = use_external_data_format
        self.extra_options: dict[str, Any] = {} if extra_options is None else extra_options

    @property
    def model(self) -> onnx.ModelProto:
        return self._model

    @model.setter
    def model(self, value: onnx.ModelProto) -> None:
        if not isinstance(value, onnx.ModelProto):
            raise TypeError(f"OnnxPipelineModel.model must be an onnx.ModelProto, got {type(value).__name__}.")
        self._model = value
