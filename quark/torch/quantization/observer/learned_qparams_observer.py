#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Observers with learned quantization parameters (scale, zero point) for QAT / QAD, configured with
``QTensorConfig.qat_spec=QATSpec(...)``.
"""

from __future__ import annotations

from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from quark.torch.kernel import lsq_quantize
from quark.torch.quantization.config.type import QSchemeType, ZeroPointType
from quark.torch.quantization.constants import INT_QUANT_DTYPES
from quark.torch.quantization.observer.observer import (
    ObserverBase,
    PerChannelMinMaxObserver,
    PerGroupMinMaxObserver,
    PerTensorMinMaxObserver,
)
from quark.torch.quantization.utils import calculate_qmin_qmax

if TYPE_CHECKING:
    from quark.torch.quantization.config.config import QATSpec, QTensorConfig

__all__ = [
    "LearnedAffineObserver",
    "LearnedQParamsObserver",
    "get_learnable_qparams",
]


def _ste_round(x: torch.Tensor) -> torch.Tensor:
    """Round with a straight-through gradient."""
    return (x.round() - x).detach() + x


class LearnedQParamsObserver(ObserverBase):
    """Base class of the observers with learned quantization parameters (``nn.Parameter`` of the observer).

    The quantizer runs ``fake_quantize(x)``, the observer's kernel. The parameters are calibrated from all the
    tensors observed under ``no_grad`` (``forward``), and locked at the first training forward or when loaded
    from a state dict. ``_calculate_qparams`` returns the export grid. Independent of the format: the subclasses
    define the quantization grid (e.g. integer affine).
    """

    locked: bool

    def __init__(self, qspec: QTensorConfig, device: torch.device | None = None) -> None:
        if qspec.is_dynamic:
            raise ValueError(f"{type(self).__name__} requires `is_dynamic=False`.")
        super().__init__(qspec, device)
        self.qscheme = qspec.qscheme
        self.is_dynamic = qspec.is_dynamic
        self.zero_point_type = qspec.zero_point_type
        # Lazy import: the config module imports the observers.
        from quark.torch.quantization.config.config import QATSpec

        self.qat_spec: QATSpec = qspec.qat_spec if isinstance(qspec.qat_spec, QATSpec) else QATSpec()
        self.validate_qat_spec()
        self.locked = False

    def validate_qat_spec(self) -> None:
        """Raise a ``ValueError`` if ``self.qat_spec`` sets options this observer does not support."""
        raise NotImplementedError

    @abstractmethod
    def fake_quantize(self, x: torch.Tensor) -> torch.Tensor:
        """Fake quantize ``x`` with the learned quantization parameters."""

    @property
    @abstractmethod
    def _scale_name(self) -> str:
        """Name of the scale (``nn.Parameter`` or buffer) of the observer."""

    @property
    def initialized(self) -> bool:
        """The quantization parameters are empty until initialized (no flag: a checkpoint saved before
        initialization loads as uninitialized). Shape metadata: no host sync."""
        return getattr(self, self._scale_name).numel() > 0

    def reset_state(self) -> None:
        """The learned quantization parameters are kept."""

    def _check_int_dtype(self) -> None:
        if self.dtype not in INT_QUANT_DTYPES:
            raise ValueError(f"{type(self).__name__} only supports integer dtypes, got {self.dtype}.")

    def _update_qparams(self, x: torch.Tensor) -> None:
        """Update the quantization parameters with the statistics of ``x`` (under ``no_grad``)."""

    def _lock(self) -> None:
        """Stop calibrating: the quantization parameters are only changed by training from now on."""
        self.locked = True

    def _observe(self, x: torch.Tensor) -> None:
        if x.numel() == 0 or x.device == torch.device("meta"):
            return
        with torch.no_grad():
            self._update_qparams(x.detach())

    def forward(self, x: torch.Tensor) -> None:
        """Calibration: every tensor observed under ``no_grad`` updates the quantization parameters until locked."""
        if not self.locked and not torch.is_grad_enabled():
            self._observe(x)

    def _ensure_initialized(self, x: torch.Tensor) -> None:
        """Initialize from ``x`` if not calibrated, and lock at the first training (grad enabled) forward."""
        if not self.initialized:
            self._observe(x)
        # Not locked before initialized (e.g. an empty or meta first tensor), to be initialized by the next tensors.
        if torch.is_grad_enabled() and self.initialized and not self.locked:
            self._lock()

    def _group_axis_and_size(self, x: torch.Tensor) -> tuple[int, int]:
        assert self.qspec.ch_axis is not None and self.qspec.group_size is not None
        axis = self.qspec.ch_axis % x.dim()
        group_size = self.qspec.group_size if self.qspec.group_size > 0 else x.shape[axis]
        return axis, group_size

    def _register_qparam(self, name: str, learned: bool, device: torch.device | None = None) -> None:
        """Register an empty trainable ``nn.Parameter`` (or a buffer when not ``learned``), filled by ``_init_qparams``."""
        if learned:
            self.register_parameter(name, nn.Parameter(torch.empty(0, device=device)))
        else:
            self.register_buffer(name, torch.empty(0, device=device))

    def _set_qparam(self, name: str, value: torch.Tensor) -> None:
        if name in self._parameters:
            param = self._parameters[name]
            assert param is not None
            param.data = value
        else:
            self._buffers[name] = value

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
        # The quantization parameters take their shapes at initialization: adopt the saved shapes.
        # Saved before initialization, they are empty: the observer is then initialized by the next tensors. Trained
        # (parameters) or fixed (buffers), non-empty saved quantization parameters are kept and locked.
        loaded = False
        for tensors in (self._parameters, self._buffers):
            for name, tensor in tensors.items():
                key = prefix + name
                if tensor is not None and key in state_dict and state_dict[key].shape != tensor.shape:
                    self._set_qparam(name, torch.empty_like(state_dict[key], device=tensor.device))
                loaded = loaded or (key in state_dict and state_dict[key].numel() > 0)
        if loaded:
            self._lock()
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


class LearnedAffineObserver(LearnedQParamsObserver):
    """Integer affine grid with a learned scale and / or zero point, per tensor, channel or group.

    Set with ``QTensorConfig(observer_cls=LearnedAffineObserver, qat_spec=QATSpec(...))``, see ``QATSpec``. The
    quantization parameters are first calibrated by the running min/max observer of the qscheme (before training the
    forward is the PTQ forward), then the learned ones are trained with the weights. Kernel ``lsq_quantize`` with
    ``grad_factor=1``.
    """

    minmax_observer: ObserverBase | None

    def __init__(self, qspec: QTensorConfig, device: torch.device | None = None) -> None:
        super().__init__(qspec, device)
        self._check_int_dtype()
        self.quant_min, self.quant_max = calculate_qmin_qmax(qspec.dtype)
        self._register_qparam(self._scale_name, learned=self.qat_spec.learn_scale, device=device)
        self._register_qparam("zero_point_param", learned=self.qat_spec.learn_zero_point, device=device)
        observer_cls = {
            QSchemeType.per_tensor: PerTensorMinMaxObserver,
            QSchemeType.per_channel: PerChannelMinMaxObserver,
            QSchemeType.per_group: PerGroupMinMaxObserver,
        }[self.qscheme]
        # Running min / max of the calibration tensors (non-persistent buffers), dropped when locked.
        self.minmax_observer = observer_cls(qspec, device)

    def validate_qat_spec(self) -> None:
        """A learned zero point is an integer: ``learn_zero_point`` requires ``zero_point_type=int32``."""
        if self.qat_spec.learn_zero_point and self.zero_point_type == ZeroPointType.float32:
            raise ValueError(
                "`learn_zero_point=True` requires `zero_point_type=ZeroPointType.int32`: "
                "learned float zero points are not supported yet."
            )

    @property
    def _scale_name(self) -> str:
        log = self.qat_spec.learn_scale and self.qat_spec.scale_parametrization == "log"
        return "log_scale" if log else "scale_param"

    def _update_qparams(self, x: torch.Tensor) -> None:
        assert self.minmax_observer is not None
        self.minmax_observer.to(x.device)
        self.minmax_observer(x)
        scale, zero_point = self.minmax_observer._calculate_qparams()
        if self._scale_name == "log_scale":
            scale = scale.log()
        self._set_qparam(self._scale_name, scale)
        self._set_qparam("zero_point_param", zero_point.float() if self.qat_spec.learn_zero_point else zero_point)

    def _lock(self) -> None:
        super()._lock()
        self.minmax_observer = None

    def _scale(self) -> torch.Tensor:
        return self.log_scale.exp() if self._scale_name == "log_scale" else self.scale_param

    def fake_quantize(self, x: torch.Tensor) -> torch.Tensor:
        self._ensure_initialized(x)
        zero_point = _ste_round(self.zero_point_param) if self.qat_spec.learn_zero_point else self.zero_point_param
        ch_axis = None if self.qscheme == QSchemeType.per_tensor else self.qspec.ch_axis
        group_size = self._group_axis_and_size(x)[1] if self.qscheme == QSchemeType.per_group else None
        round_mode = getattr(self.qspec.round_method, "value", None)
        # A learned zero point is an int32 held in a float parameter.
        integer_zero_point = self.qat_spec.learn_zero_point
        return lsq_quantize(  # type: ignore[no-any-return]
            x,
            self._scale(),
            zero_point,
            1.0,
            self.quant_min,
            self.quant_max,
            self.dtype.value,
            ch_axis,
            round_mode,
            group_size,
            integer_zero_point,
        )

    @torch.no_grad()
    def _calculate_qparams(self) -> tuple[torch.Tensor, torch.Tensor]:
        scale, zero_point = self._scale().detach(), self.zero_point_param.detach()
        if self.zero_point_type == ZeroPointType.float32:
            return scale.float(), zero_point.float()
        return scale.float(), zero_point.round().to(torch.int32)


def get_learnable_qparams(model: nn.Module) -> list[nn.Parameter]:
    """Return the trainable quantization parameters (learned scales and zero points) of ``model``.

    The learned scales and zero points often need a larger learning rate than the weights. Use this function to give
    them their own optimizer parameter group, and pass the optimizer to the trainer with ``optimizers=``::

        qparams = get_learnable_qparams(model)
        qparam_ids = {id(p) for p in qparams}
        weights = [p for p in model.parameters() if p.requires_grad and id(p) not in qparam_ids]
        optimizer = torch.optim.AdamW([{"params": weights, "lr": 1e-5}, {"params": qparams, "lr": 1e-3}])
        trainer = QATTrainer(model=model, args=args, train_dataset=train_ds, optimizers=(optimizer, None))

    :param model: A model quantized with ``ModelQuantizer.quantize_model``.
    :return: The ``nn.Parameter``\\ s of the ``LearnedQParamsObserver``\\ s of ``model`` that require a gradient.
    """
    return [
        param
        for module in model.modules()
        if isinstance(module, LearnedQParamsObserver)
        for param in module.parameters(recurse=False)
        if param.requires_grad
    ]
