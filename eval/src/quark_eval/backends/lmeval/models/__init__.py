# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The lm-eval models quark-eval has something to say about, one class each."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ....config import InProcessEngine
from .base import (
    ChatCompletionsModel,
    CompletionsModel,
    HfModel,
    LmEvalModel,
    OpenAIChatCompletionsModel,
    OpenAICompletionsModel,
)
from .onnx import OnnxGenaiModel, OnnxRuntimeModel, WinmlModel

_MODELS: tuple[type[LmEvalModel], ...] = (
    HfModel,
    OnnxRuntimeModel,
    OnnxGenaiModel,
    WinmlModel,
    CompletionsModel,
    ChatCompletionsModel,
    OpenAICompletionsModel,
    OpenAIChatCompletionsModel,
)


def model_class(name: str) -> type[LmEvalModel]:
    """The model class for lm-eval's ``--model`` ``name``; the base class for one with nothing special."""
    return next((model for model in _MODELS if model.name == name), LmEvalModel)


def model_for(name: str, model_args: Mapping[str, Any]) -> LmEvalModel:
    """The model class for lm-eval's ``--model`` ``name``, built on its resolved ``--model_args``."""
    return model_class(name)(model_args)


def default_model_name(engine: InProcessEngine) -> str:
    """lm-eval's ``--model`` for an in-process ``engine``."""
    return next(model.name for model in _MODELS if model.engine is type(engine))


__all__ = ["CompletionsModel", "LmEvalModel", "default_model_name", "model_class", "model_for"]
