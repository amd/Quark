#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Shared dispatch support for eager functional quantization targets."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import Any

from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode

from quark.torch.quantization.config.config import QConfig
from quark.torch.quantization.model_transformation import is_native_torch_module
from quark.torch.quantization.nn.modules.mixin import QuantMixin

from .linear import FunctionalLinearTarget
from .types import FunctionalTargetMixin

SUPPORTED_FUNCTIONAL_OPERATORS: dict[Callable[..., Any], type[FunctionalTargetMixin]] = {
    F.linear: FunctionalLinearTarget,
}


class FunctionalQuantizationMode(TorchFunctionMode):
    """Dispatch configured functional calls during a prepared model forward.

    Function-specific behavior belongs to the target class for each operator.
    This mode only provides the scoped TorchFunctionMode, module call-site
    tracking, and target registration shared by all functional operators.
    """

    def __init__(
        self,
        model: nn.Module,
        targets: nn.ModuleDict,
        config: QConfig,
    ) -> None:
        super().__init__()
        self.targets: nn.ModuleDict = targets
        self.parameter_names: dict[
            int, str
        ] = {}  # Registered non-QuantMixin parameters eligible for functional dispatch.

        for module_name, model_module in model.named_modules(remove_duplicate=False):
            if isinstance(model_module, QuantMixin) or is_native_torch_module(model_module):
                continue
            for parameter_name, parameter in model_module.named_parameters(recurse=False):
                full_name = f"{module_name}.{parameter_name}" if module_name else parameter_name
                self.parameter_names[id(parameter)] = full_name

        self.config = config

        self.module_stack: list[tuple[str, nn.Module]] = []
        self.counters: dict[str, dict[Callable[..., Any], int]] = defaultdict(lambda: defaultdict(int))
        self.selector_counters: dict[str, dict[tuple[Callable[..., Any], object], int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.hooks: list[Any] = []
        self._dispatching_target = False

        # Root hooks delimit the TorchFunctionMode. Child hooks identify the
        # module that owns each functional call site.
        for name, module in list(model.named_modules()):
            if name == "":
                continue
            self.hooks.append(module.register_forward_pre_hook(self._push_hook(name)))
            self.hooks.append(module.register_forward_hook(self._pop_hook(name), always_call=True))
        self.hooks.append(model.register_forward_pre_hook(self._enter_hook))
        self.hooks.append(model.register_forward_hook(self._exit_hook, always_call=True))

    def _push_hook(self, name: str) -> Callable[..., None]:
        def hook(module: nn.Module, args: tuple[Any, ...]) -> None:
            self.module_stack.append((name, module))

        return hook

    def _pop_hook(self, name: str) -> Callable[..., None]:
        def hook(module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
            if self.module_stack and self.module_stack[-1][0] == name:
                self.module_stack.pop()

        return hook

    def _enter_hook(self, module: nn.Module, args: tuple[Any, ...]) -> None:
        # Functional call counters are reset at each forward, as __torch_function__ itself
        # does not give use these information.
        # TODO: there may be a way around this?
        self.counters.clear()
        self.selector_counters.clear()

        self.module_stack.clear()
        self.__enter__()
        self.module_stack.append(("", module))

    def _exit_hook(self, module: nn.Module, args: tuple[Any, ...], output: Any) -> None:
        self.__exit__(None, None, None)
        self.module_stack.clear()

    def __torch_function__(
        self, func: Callable[..., Any], types: tuple[type[Any], ...], args: tuple[Any, ...] = (), kwargs: Any = None
    ) -> Any:
        call_kwargs = {} if kwargs is None else kwargs

        # Unsupported functional calls.
        if func not in SUPPORTED_FUNCTIONAL_OPERATORS:
            return func(*args, **call_kwargs)

        # Within execution of functional wrapper, do not re-enter.
        if self._dispatching_target:
            return func(*args, **call_kwargs)

        # Functional dispatch is active only while a prepared model is running.
        if not self.module_stack:
            return func(*args, **call_kwargs)

        target_type = SUPPORTED_FUNCTIONAL_OPERATORS[func]
        module_name, module = self.module_stack[-1]

        # Existing eager quantization modules own their internal functional
        # calls and must not be routed through a second target.
        if isinstance(module, QuantMixin):
            return func(*args, **call_kwargs)

        parameter_ref = target_type.resolve_parameter(self.parameter_names, args, call_kwargs)
        if parameter_ref is None:
            return func(*args, **call_kwargs)
        parameter_name, parameter_selector = parameter_ref
        parameter_target_key = f"parameter__{parameter_name.replace('.', '__')}"
        if parameter_target_key not in self.targets:
            return func(*args, **call_kwargs)
        parameter_target = self.targets[parameter_target_key]

        # Functional call targets retain their runtime-position identity.
        call_index = self.counters[module_name][func]
        self.counters[module_name][func] += 1

        # e.g. `"model__layer__linear_0"`
        key = target_type.key(module_name, call_index)

        occurrence_key = (func, parameter_name, parameter_selector)

        # occurence_index represents the index a given nn.Parameter is involved
        # in a functional call with the very same selector, e.g.:
        # functional(x, weight[selector]) + functional(y, weight[selector])
        # correspond to two distinct input quantization sites (x and y).
        occurrence_index = self.selector_counters[module_name][occurrence_key]
        self.selector_counters[module_name][occurrence_key] += 1

        # Create torch.nn.functional wrapper if it does not exist already.
        if key not in self.targets:
            functional_target = target_type.create_target(self.config, self.parameter_names, args, call_kwargs)
            if functional_target is None:
                return func(*args, **call_kwargs)

            # self.targets retain keys that correspond simply to module_name + call index.
            # occurrence_index / selector specification happens in FunctionalTargetMixin itself.
            self.targets[key] = functional_target

        functional_target = self.targets[key]
        self._dispatching_target = True

        try:
            return target_type.apply_call(
                functional_target,
                parameter_target,
                args,
                call_kwargs,
                parameter_name,
                parameter_selector,
                occurrence_index,
            )
        finally:
            self._dispatching_target = False
