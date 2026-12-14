#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from abc import abstractmethod
from typing import Any, ClassVar

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from quark.common.algorithm import BaseAlgoProcessor as CommonBaseAlgoProcessor

__all__ = ["BaseAlgoProcessor"]


class BaseAlgoProcessor(CommonBaseAlgoProcessor):
    """The PyTorch backend's processor base: the common ``(model, config, dataloader)`` contract,
    with the three parameters narrowed to their torch types.

    A torch algorithm registered with ``ALGORITHM_REGISTRY`` subclasses
    :py:class:`quark.common.algorithm.QuarkAlgorithm` instead.
    """

    #: True when the processor builds a ``SelectionPlan`` in ``__init__`` and warns about config
    #: patterns that select nothing. ``apply_advanced_quant_algo`` warns that no check is done otherwise.
    supports_selection_check: ClassVar[bool] = False

    @abstractmethod
    def __init__(
        self,
        model: nn.Module,
        quant_algo_config: Any,
        calib_data: DataLoader[torch.Tensor]
        | DataLoader[list[dict[str, torch.Tensor]]]
        | DataLoader[dict[str, torch.Tensor]],
    ) -> None:
        pass

    @abstractmethod
    def apply(self) -> None:
        pass
