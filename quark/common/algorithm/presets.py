#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Presets for an algorithm whose configuration names no module of the model."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import TypeVar

from quark.common.config import BaseAlgoConfig

__all__ = ["EveryArchitecture"]

_C = TypeVar("_C", bound=BaseAlgoConfig)


class EveryArchitecture(Mapping[str, _C]):
    """``presets`` that serve every Hugging Face ``model_type`` with one configuration, built on each lookup.

    A preset usually names the modules its algorithm walks (``self_attn.v_proj``, ``mlp.down_proj``, ...),
    which differ per architecture, so presets are normally one entry per architecture. An algorithm whose
    configuration names none --- it reads what it needs off the model --- can serve every architecture with
    one, and declares so by using this class. ``LLMTemplate`` relies on that: it gives such an algorithm its
    default even on a template built directly, whose layout may differ from the built-in template's, where
    it gives any other algorithm none.

    It answers for every key, so it has none to enumerate: it is empty to ``len`` and iteration. It is truthy
    nonetheless, because ``QuarkAlgorithm.validate`` reads ``presets`` as a truth value to reject an ONNX
    algorithm that sets them.
    """

    def __init__(self, factory: Callable[[], _C]) -> None:
        self._factory = factory

    def __getitem__(self, model_type: str) -> _C:
        return self._factory()

    def __iter__(self) -> Iterator[str]:
        return iter(())

    def __len__(self) -> int:
        return 0

    def __bool__(self) -> bool:
        return True
