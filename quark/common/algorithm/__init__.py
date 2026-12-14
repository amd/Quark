#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The algorithm registry shared by Quark's torch and ONNX backends.

This package imports neither ``torch`` nor ``onnx``.
"""

from quark.common.algorithm.presets import EveryArchitecture
from quark.common.algorithm.processor import AlgorithmStage, Backend, BaseAlgoProcessor, QuarkAlgorithm
from quark.common.algorithm.registry import ALGORITHM_REGISTRY, UnknownAlgorithmError

__all__ = [
    "ALGORITHM_REGISTRY",
    "AlgorithmStage",
    "Backend",
    "BaseAlgoProcessor",
    "EveryArchitecture",
    "QuarkAlgorithm",
    "UnknownAlgorithmError",
]
