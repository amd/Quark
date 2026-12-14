#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from quark.torch.quantization.config.config import QTensorConfig
from quark.common.utils.log import ScreenLogger
from quark.torch.kernel import lsq_quantize
from quark.torch.quantization.observer.learned_qparams_observer import LearnedQParamsObserver
from quark.torch.quantization.utils import calculate_qmin_qmax, get_num_bits

logger = ScreenLogger(__name__)


class LSQObserver(LearnedQParamsObserver):
    """Learned step size quantization (https://arxiv.org/abs/1902.08153), per tensor or per channel.

    The scale is initialized from the first training batch (``2 * mean(|x|) / sqrt(quant_max)``), not by calibration,
    and is empty until then.
    """

    scale: torch.nn.Parameter
    zero_point: torch.Tensor
    eps: torch.Tensor

    def __init__(self, qspec: QTensorConfig, device: torch.device | None = None) -> None:
        super().__init__(qspec, device)
        self._check_int_dtype()
        _bitwidth = get_num_bits(qspec.dtype)
        assert isinstance(_bitwidth, int)
        self.ch_axis = qspec.ch_axis

        if not qspec.symmetric:
            self.quant_min = 0
            self.quant_max = 2**_bitwidth - 1
        else:
            quant_min, quant_max = calculate_qmin_qmax(qspec.dtype)
            self.quant_min, self.quant_max = int(quant_min), int(quant_max)

        self._register_qparam("scale", learned=True, device=device)
        self._register_qparam("zero_point", learned=False, device=device)
        self.register_buffer("eps", torch.tensor([torch.finfo(torch.float32).eps], device=device), persistent=False)

    def validate_qat_spec(self) -> None:
        if self.qat_spec != type(self.qat_spec)():
            raise ValueError(
                f"LSQObserver learns the scale only and does not support QATSpec options, got {self.qat_spec}."
            )

    @property
    def _scale_name(self) -> str:
        return "scale"

    @torch.no_grad()
    def _initial_scale(self, x: torch.Tensor) -> torch.Tensor:
        x = x.detach()
        if self.ch_axis is not None:
            if not isinstance(self.ch_axis, int):
                raise RuntimeError(
                    f"An integer ch_axis must be specified for per_channel quantization, but given {self.ch_axis}"
                )
            if self.ch_axis < 0:
                self.ch_axis += x.dim()
            dims = [i for i in range(x.dim()) if i != self.ch_axis]
            mean_abs = x.abs().mean(dims) if dims else x.abs()
            return (2 * mean_abs / math.sqrt(self.quant_max)).float()
        return (2 * x.abs().mean() / math.sqrt(self.quant_max)).float().reshape(1)

    def _init_on_training(self, x: torch.Tensor) -> None:
        """Initialize the scale from the first training batch."""
        if not self.training or self.initialized or x.numel() == 0 or x.device == torch.device("meta"):
            return
        scale = self._initial_scale(x).to(self.scale).clamp_min(self.eps)
        self._set_qparam("scale", scale)
        self._set_qparam("zero_point", torch.zeros_like(scale, dtype=torch.int))

    def forward(self, x: torch.Tensor) -> None:
        self._init_on_training(x)

    def fake_quantize(self, x: torch.Tensor) -> torch.Tensor:
        self._init_on_training(x)
        if self.initialized:
            scale, zero_point = self.scale, self.zero_point
        else:
            # Before the first training batch (e.g. evaluated after `quantize_model`): scale of `x`, not kept.
            scale = self._initial_scale(x)
            zero_point = torch.zeros_like(scale, dtype=torch.int)
        grad_factor = 1.0 / math.sqrt(x.numel() * self.quant_max)
        round_mode = getattr(self.qspec.round_method, "value", None)
        return lsq_quantize(  # type: ignore[no-any-return]
            x,
            scale.to(x.device).clamp_min(self.eps.to(x.device)),
            zero_point.to(x.device),
            grad_factor,
            self.quant_min,
            self.quant_max,
            self.dtype.value,
            self.qspec.ch_axis,
            round_mode,
        )

    def _calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.scale.clamp_min(self.eps), self.zero_point

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        # Checkpoints from the explicit-flag implementation must also load into the empty-qparam scheme.
        initialized = state_dict.pop(prefix + "initialized", None)
        scale, zero_point = state_dict.get(prefix + "scale"), state_dict.get(prefix + "zero_point")
        saved_uninitialized = initialized is not None and initialized.device.type != "meta" and initialized.item() == 0
        legacy_placeholder = (
            initialized is None
            and scale is not None
            and zero_point is not None
            and tuple(scale.shape) == (1,)
            and tuple(zero_point.shape) == (1,)
            and scale.device.type != "meta"
            and scale.item() == 1.0
            and zero_point.item() == 0
        )
        if scale is not None and zero_point is not None and (saved_uninitialized or legacy_placeholder):
            state_dict[prefix + "scale"] = scale.new_empty(0)
            state_dict[prefix + "zero_point"] = zero_point.new_empty(0)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
