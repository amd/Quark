#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Eager quantization target for :func:`torch.nn.functional.linear`."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from quark.common.config import BaseQLayerConfig
from quark.torch.quantization.config.config import QConfig
from quark.torch.quantization.nn.modules.mixin import QuantMixin
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase, FrozenScaledFakeQuantize, SequentialQuantize

from .types import FunctionalTargetMixin


class FunctionalLinearTarget(QuantMixin, FunctionalTargetMixin):
    """Input, weight, bias, and output quantizers for one ``F.linear`` site."""

    def __init__(
        self,
        quant_config: BaseQLayerConfig,
        device: torch.device,
    ) -> None:
        # TODO: Some of this could be abstracted in a mixin once we support more ops than F.Linear.
        super().__init__()
        if quant_config.output_tensors is not None:
            raise NotImplementedError("Functional linear output quantization is not supported yet.")
        self._input_qspec = None
        self._output_qspec = quant_config.output_tensors
        self._weight_qspec = None
        self._bias_qspec = None
        self.device = device
        self._input_quantizer = None
        self._output_quantizer = (
            FakeQuantizeBase.get_fake_quantize(self._output_qspec, device) if self._output_qspec is not None else None
        )
        self._weight_quantizer = None
        self._bias_quantizer = None

    def forward(self, input: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if weight.dtype != input.dtype:
            weight = weight.to(input.dtype)
        return F.linear(input, weight, bias)

    @staticmethod
    def key(module_name: str, call_index: int) -> str:
        """Return the stable key for one ``F.linear`` call target."""
        safe_name = module_name.replace(".", "__") or "root"
        return f"{safe_name}_linear_{call_index}"

    @classmethod
    def create_target(
        cls,
        config: QConfig,
        parameter_names: dict[int, str],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> FunctionalLinearTarget | None:
        """Create a target for a direct parameter or supported parameter view."""
        input = args[0] if args else kwargs.get("input")
        weight = args[1] if len(args) > 1 else kwargs.get("weight")

        assert isinstance(input, torch.Tensor)
        assert isinstance(weight, torch.Tensor)
        parameter_name = cls.get_parameter_name(parameter_names, weight)
        if parameter_name is None:
            return None
        quant_config = cls.get_parameter_quant_config(config, parameter_names, weight)
        if quant_config is None:
            return None
        return cls(quant_config, input.device)

    @classmethod
    def resolve_parameter(
        cls,
        parameter_names: dict[int, str],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> tuple[str, tuple[int | None, ...]] | None:
        """Resolve the parameter name and selector used by this call."""
        weight = args[1] if len(args) > 1 else kwargs.get("weight")
        assert isinstance(weight, torch.Tensor)
        parameter_name = cls.get_parameter_name(parameter_names, weight)
        if parameter_name is None:
            return None
        return parameter_name, cls.get_parameter_selector(weight)

    @staticmethod
    def apply_call(
        functional_target: FunctionalLinearTarget,
        parameter_target: FunctionalParameterTarget,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        parameter_name: str,
        parameter_selector: tuple[int | None, ...],
        occurrence_index: int,
    ) -> torch.Tensor:
        """Quantize and execute one ``F.linear`` call through its target module."""
        input = args[0] if args else kwargs["input"]
        weight = args[1] if len(args) > 1 else kwargs["weight"]
        bias = args[2] if len(args) > 2 else kwargs.get("bias")

        # FunctionalLinearTarget should be applied only if the weight member of
        # F.linear is an nn.Parameter or a supported view of one.
        parameter = weight if isinstance(weight, nn.Parameter) else weight._base
        assert isinstance(parameter, nn.Parameter)
        assert parameter_target.parameter_name == parameter_name

        quantized_weight = parameter_target.quantize_weight(parameter, parameter_selector)

        # Actual wrapped F.linear call.
        quantized_input = parameter_target.quantize_input(input, parameter_selector, occurrence_index)
        return functional_target(quantized_input, quantized_weight, bias)


class FunctionalParameterTarget(QuantMixin):
    def __init__(
        self,
        quant_config: BaseQLayerConfig,
        parameter: nn.Parameter,
        parameter_name: str,
    ) -> None:
        super().__init__()
        self.parameter_name = parameter_name
        self._input_qspec = quant_config.input_tensors
        self._output_qspec = None
        self._weight_qspec = quant_config.weight
        self._bias_qspec = None
        self.device = parameter.device
        self._input_quantizer = None
        self._output_quantizer = None
        self._weight_quantizer = (
            FakeQuantizeBase.get_fake_quantize(self._weight_qspec, parameter.device)
            if self._weight_qspec is not None and parameter.ndim != 3
            else None
        )
        self._bias_quantizer = None
        self.selector_weight_quantizers = nn.ModuleDict()
        self.weight_quantizer_identities: dict[str, tuple[int | None, ...]] = {}
        self.input_quantizers = nn.ModuleDict()
        self.input_quantizer_identities: dict[str, tuple[tuple[int | None, ...], int]] = {}
        self.calibrated_input_quantizer_keys: set[str] = set()
        self.is_frozen = False

        # TODO: eventually remove this once we support more expressive quantization on 3D tensors.
        if self._weight_qspec is not None and parameter.ndim == 3:
            for index in range(parameter.shape[0]):
                selector = (index, None, None)
                key = self._weight_quantizer_key(selector)
                self.selector_weight_quantizers[key] = FakeQuantizeBase.get_fake_quantize(
                    self._weight_qspec,
                    parameter.device,
                )
                self.weight_quantizer_identities[key] = selector

    @staticmethod
    def _selector_key(parameter_selector: tuple[int | None, ...]) -> str:
        selector = (
            "direct"
            if not parameter_selector
            else "_".join("all" if coordinate is None else str(coordinate) for coordinate in parameter_selector)
        )
        return f"selector_{selector}"

    @classmethod
    def _input_quantizer_key(cls, parameter_selector: tuple[int | None, ...], occurrence_index: int) -> str:
        return f"{cls._selector_key(parameter_selector)}__occurrence_{occurrence_index}"

    @classmethod
    def _weight_quantizer_key(cls, parameter_selector: tuple[int | None, ...]) -> str:
        return cls._selector_key(parameter_selector)

    @staticmethod
    def _parameter_index(parameter_selector: tuple[int | None, ...]) -> tuple[int | slice, ...]:
        return tuple(slice(None) if value is None else value for value in parameter_selector)

    def quantize_weight(
        self,
        parameter: torch.Tensor,
        parameter_selector: tuple[int | None, ...],
    ) -> torch.Tensor:
        """Quantize a parameter or a supported indexed view of it."""
        if parameter.ndim > 3:
            raise NotImplementedError(
                "Functional parameter quantization supports only 2-D and 3-D parameters; "
                f"got {parameter.ndim}-D parameter {self.parameter_name!r}."
            )
        parameter_index = self._parameter_index(parameter_selector)

        if self._weight_qspec is None:
            return parameter if not parameter_index else parameter[parameter_index]

        if parameter.ndim == 3:
            key = self._weight_quantizer_key(parameter_selector)
            if key not in self.selector_weight_quantizers:
                raise NotImplementedError(
                    "Functional rank-3 quantization supports only eager axis-0 weight[index] selectors; "
                    f"got {parameter_selector} for {self.parameter_name!r}."
                )
            quantizer = self.selector_weight_quantizers[key]
            selected_weight = parameter[parameter_index]
            # Non-sequential selector weights are materialized into the backing
            # parameter during freeze. Mirror QuantMixin.get_quant_weight and do
            # not fake-quantize those already-frozen values again at inference.
            if getattr(quantizer, "frozen_params", False):
                return selected_weight
            quantized_weight = quantizer(selected_weight)
            assert isinstance(quantized_weight, torch.Tensor)
            return quantized_weight

        if parameter_index:
            raise NotImplementedError(
                "Functional weight selector quantization supports only rank-3 axis-0 parameters; "
                f"got {parameter_selector} for {self.parameter_name!r}."
            )

        return super().get_quant_weight(parameter)

    def calibrate_selector_weights(self, parameter: torch.Tensor) -> None:
        """Observe every eagerly attached rank-3 weight slice."""
        for quantizer_key, selector in self.weight_quantizer_identities.items():
            quantizer = self.selector_weight_quantizers[quantizer_key]
            parameter_index = self._parameter_index(selector)
            quantized_weight = quantizer(parameter[parameter_index])
            assert isinstance(quantized_weight, torch.Tensor)

    def quantize_input(
        self,
        input: torch.Tensor,
        parameter_selector: tuple[int | None, ...],
        occurrence_index: int,
    ) -> torch.Tensor:
        if self._input_qspec is None:
            return input

        key = self._input_quantizer_key(parameter_selector, occurrence_index)
        input_quantizer = self.maybe_create_and_get_input_quantizer(parameter_selector, occurrence_index, input.device)
        has_static_qparams = (
            any(not stage.quant_spec.is_dynamic for stage in input_quantizer)
            if isinstance(input_quantizer, SequentialQuantize)
            else not input_quantizer.quant_spec.is_dynamic
        )
        records_static_calibration = has_static_qparams and getattr(input_quantizer, "is_observer_enabled", False)
        quantized_input = input_quantizer(input)

        # If static activation quantization, we record observation of activations, and check
        # that activations been cover all `parameter_selector`.
        # e.g. we require all experts to receive calibration data in F.linear(x, weight[idx]) when
        # `idx` is selected dynamically.
        if records_static_calibration:
            self.calibrated_input_quantizer_keys.add(key)

        assert isinstance(quantized_input, torch.Tensor)
        return quantized_input

    def maybe_create_and_get_input_quantizer(
        self,
        parameter_selector: tuple[int | None, ...],
        occurrence_index: int,
        device: torch.device,
    ) -> nn.Module:
        """Create an input quantizer when missing and return it."""
        if self._input_qspec is None:
            raise RuntimeError(f"Functional target {self.parameter_name!r} has no input quantization spec.")

        key = self._input_quantizer_key(parameter_selector, occurrence_index)

        # Create an input quantizer for a given parameter_selector, occurrence_index if it does not
        # already exist. This will happen when a first: `F.linear(x, weight[idx])` is encountered when
        # running forward.
        if key not in self.input_quantizers:
            input_qspecs = self._input_qspec if isinstance(self._input_qspec, list) else [self._input_qspec]
            if self.is_frozen and any(not qspec.is_dynamic for qspec in input_qspecs):
                raise RuntimeError(
                    "Cannot create a static functional input quantizer after model freeze for "
                    f"parameter {self.parameter_name!r}, selector {parameter_selector}, "
                    f"occurrence {occurrence_index}. Calibrate this functional input before freezing the model."
                )
            input_quantizer = FakeQuantizeBase.get_fake_quantize(self._input_qspec, device)
            reference_weight_quantizer = self._weight_quantizer
            if reference_weight_quantizer is None and self.selector_weight_quantizers:
                reference_weight_quantizer = next(iter(self.selector_weight_quantizers.values()))
            if reference_weight_quantizer is not None:
                fake_quant_enabled = (
                    True
                    if isinstance(reference_weight_quantizer, FrozenScaledFakeQuantize)
                    else reference_weight_quantizer.is_fake_quant_enabled
                )
                if isinstance(input_quantizer, SequentialQuantize):
                    for stage in input_quantizer:
                        stage.enable_fake_quant(fake_quant_enabled)
                else:
                    input_quantizer.enable_fake_quant(fake_quant_enabled)
            self.input_quantizers[key] = input_quantizer
            self.input_quantizer_identities[key] = (parameter_selector, occurrence_index)

        input_quantizer = self.input_quantizers[key]
        return input_quantizer

    def get_quant_weight(self, weight: torch.Tensor) -> torch.Tensor:
        # TODO: We should eventually NOT override `get_quant_weight` here.
        # TODO: Extend the Quark fake-quant kernels to accept higher-rank qparams directly.

        if weight.ndim <= 2:
            return super().get_quant_weight(weight)

        if weight.ndim != 3:
            raise NotImplementedError(
                "Functional parameter quantization supports only 2-D and 3-D parameters; "
                f"got {weight.ndim}-D parameter {self.parameter_name!r}."
            )

        expected_selectors = {(index, None, None) for index in range(weight.shape[0])}
        selectors = set(self.weight_quantizer_identities.values())
        if selectors != expected_selectors:
            raise RuntimeError(
                "Functional rank-3 quantization requires one eagerly attached weight quantizer per axis-0 slice."
            )

        quantized_weight = torch.empty_like(weight)
        for selector in self.weight_quantizer_identities.values():
            parameter_index = self._parameter_index(selector)
            quantized_weight[parameter_index] = self.quantize_weight(weight, selector)
        return quantized_weight
