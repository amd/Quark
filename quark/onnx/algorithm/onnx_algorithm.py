#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from quark.common.algorithm import Backend, QuarkAlgorithm

__all__ = ["OnnxAlgorithm"]


class OnnxAlgorithm(QuarkAlgorithm):
    """A ``QuarkAlgorithm`` on the ONNX backend. Each pass runs its algorithms in an order their ``dependencies``
    allow, and otherwise as listed. List a dependency only when the algorithm must run after another: bias
    correction runs after GPTQ, as it corrects the weights GPTQ rewrites.
    """

    backend = Backend.ONNX
