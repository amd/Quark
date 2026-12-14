#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Local-Hessian scale calibration for static FP4 weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from quark.common.algorithm import Backend, QuarkAlgorithm
from quark.common.utils.log import ScreenLogger
from quark.torch.algorithm.blockwise_tuning.blockwise_utils import block_forward
from quark.torch.algorithm.common import BaseHessianProcessor
from quark.torch.algorithm.utils.prepare import get_model_layers
from quark.torch.quantization.config.config import LocalHessianConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType
from quark.torch.quantization.nn.functional import FunctionalParameterTarget
from quark.torch.quantization.nn.modules.mixin import QuantMixin
from quark.torch.quantization.tensor_quantize import ScaledFakeQuantize, SequentialQuantize

logger = ScreenLogger(__name__)


@dataclass
class _LocalHessianTarget:
    name: str
    module: nn.Module
    weight: torch.Tensor
    weight_quantizer: ScaledFakeQuantize | SequentialQuantize
    tensor_quantizer: ScaledFakeQuantize
    format: str
    block_size: int
    hessian: torch.Tensor | None = None
    num_samples: int = 0


def _is_static_nvfp4_weight_quantizer(quantizer: object) -> bool:
    """Return whether ``quantizer`` is Quark's static NVFP4 two-stage weight quantizer."""
    if not isinstance(quantizer, SequentialQuantize) or len(quantizer) != 2:
        return False

    tensor_quantizer, scale_quantizer = quantizer
    return (
        isinstance(tensor_quantizer, ScaledFakeQuantize)
        and isinstance(scale_quantizer, ScaledFakeQuantize)
        and tensor_quantizer.dtype is Dtype.fp4
        and tensor_quantizer.qscheme is QSchemeType.per_group
        and tensor_quantizer.group_size == 16
        and not tensor_quantizer.is_dynamic
        and not tensor_quantizer.is_scale_quant
        and scale_quantizer.dtype is Dtype.fp8_e4m3
        and scale_quantizer.is_scale_quant
    )


def is_static_mxfp4_weight_quantizer(quantizer: object) -> bool:
    """Return whether ``quantizer`` is Quark's static OCP MXFP4 weight quantizer."""
    return (
        isinstance(quantizer, ScaledFakeQuantize)
        and quantizer.quant_spec.is_ocp_mxfp4()
        and not quantizer.is_dynamic
        and quantizer.ch_axis in (-1, 1)
        and quantizer.quant_spec.scale_calculation_mode == "even"
    )


def _is_supported_weight_quantizer(quantizer: object) -> bool:
    return _is_static_nvfp4_weight_quantizer(quantizer) or is_static_mxfp4_weight_quantizer(quantizer)


def _e4m3_positive_finite_values(device: torch.device) -> torch.Tensor:
    """Return every positive finite FP8 E4M3 value as fp32."""
    bit_patterns = torch.arange(128, dtype=torch.uint8, device=device)
    values = bit_patterns.view(torch.float8_e4m3fn).float()
    return values[torch.isfinite(values) & (values > 0)]


def _block_quadratic_form(residual: torch.Tensor, hessian: torch.Tensor) -> torch.Tensor:
    """Return the per-row, per-block quadratic form ``residual^T H residual``.

    ``residual`` has shape ``(cout, n_blocks, block_size)`` and ``hessian`` has shape
    ``(n_blocks, block_size, block_size)``. This is the same contraction as
    ``einsum("cnb,nbd,cnd->cn", residual, hessian, residual)``. That one-shot
    einsum raises a GPU memory access fault on ROCm when ``cout`` is large, which
    includes the ``lm_head`` of Qwen3.5-9B. Splitting the contraction avoids it.
    """
    projected = torch.einsum("cnb,nbd->cnd", residual, hessian)
    return (projected * residual).sum(dim=-1)


def _accumulate_local_hessian(target: _LocalHessianTarget, inputs: torch.Tensor) -> None:
    inputs = inputs.detach()
    cin = target.weight.shape[1]
    if inputs.shape[-1] != cin or cin % target.block_size != 0:
        return

    x = inputs.reshape(-1, cin).to(torch.float32).T
    x = x.reshape(cin // target.block_size, target.block_size, -1)
    batch_hessian = x @ x.transpose(-1, -2)
    if target.hessian is None:
        target.hessian = batch_hessian
    else:
        target.hessian += batch_hessian
    target.num_samples += inputs.numel() // cin


def _get_target_weight(target: _LocalHessianTarget) -> torch.Tensor:
    if target.weight.device.type == "meta":
        hook = target.module._hf_hook
        return hook.weights_map["weight"].data.to(hook.execution_device)
    return target.weight


def _install_block_scales(target: _LocalHessianTarget, scales: torch.Tensor) -> None:
    """Install selected block scales and mark them as fixed for subsequent algorithms."""
    quantizer = target.tensor_quantizer
    amax = scales * float(quantizer.quant_max)
    quantizer.observer.amax = amax.to(device=quantizer.observer.amax.device, dtype=quantizer.observer.amax.dtype)
    quantizer.scale = scales.to(device=quantizer.scale.device, dtype=quantizer.scale.dtype)
    target.weight_quantizer._has_local_hessian_scales = True


@torch.no_grad()
def search_nvfp4_local_hessian_scales(
    weight: torch.Tensor,
    quantizer: SequentialQuantize,
    local_hessian: torch.Tensor,
) -> torch.Tensor:
    """Select the FP8-representable NVFP4 block scale that minimizes Local-Hessian loss."""
    if not _is_static_nvfp4_weight_quantizer(quantizer):
        raise ValueError("NVFP4 Local-Hessian scale search requires a static NVFP4 weight quantizer.")
    if weight.dim() != 2:
        raise NotImplementedError("NVFP4 Local-Hessian scale search currently supports two-dimensional weights only.")

    tensor_quantizer, scale_quantizer = quantizer
    assert isinstance(tensor_quantizer, ScaledFakeQuantize)
    assert isinstance(scale_quantizer, ScaledFakeQuantize)
    block_size = 16
    cout, cin = weight.shape
    if cin % block_size != 0:
        raise ValueError(f"Weight input width {cin} is not divisible by NVFP4 block size {block_size}.")
    expected_hessian_shape = (cin // block_size, block_size, block_size)
    if tuple(local_hessian.shape) != expected_hessian_shape:
        raise ValueError(f"Expected Local-Hessian shape {expected_hessian_shape}, got {tuple(local_hessian.shape)}.")

    global_scale = scale_quantizer.scale.detach().to(device=weight.device, dtype=torch.float32)
    if global_scale.numel() != 1 or not torch.isfinite(global_scale).all() or global_scale.item() <= 0:
        raise ValueError("NVFP4 global scale must be a positive finite scalar.")

    expected_scale_shape = (cout, cin // block_size)
    hessian = local_hessian.to(device=weight.device, dtype=torch.float32)
    weight_blocks = weight.to(torch.float32).reshape(cout, cin // block_size, block_size)
    best_loss = torch.full(expected_scale_shape, float("inf"), device=weight.device, dtype=torch.float32)
    best_scale = tensor_quantizer.scale.detach().to(device=weight.device, dtype=torch.float32).clone()

    for block_scale in global_scale * _e4m3_positive_finite_values(weight.device):
        scales = block_scale.expand(expected_scale_shape)
        zero_points = torch.zeros_like(scales)
        quantized = tensor_quantizer.fake_quantize_with_qparams(weight, scale=scales, zero_point=zero_points)
        residual = weight_blocks - quantized.to(torch.float32).reshape_as(weight_blocks)
        loss = _block_quadratic_form(residual, hessian)
        loss = torch.where(torch.isfinite(loss), loss, torch.inf)
        better = loss < best_loss
        best_loss = torch.where(better, loss, best_loss)
        best_scale = torch.where(better, block_scale, best_scale)

    return best_scale


@torch.no_grad()
def search_mxfp4_local_hessian_scales(
    weight: torch.Tensor,
    quantizer: ScaledFakeQuantize,
    local_hessian: torch.Tensor,
) -> torch.Tensor:
    """Select among 0.5x, 1x, and 2x the default Max E8M0 scale per MXFP4 weight block."""
    if not is_static_mxfp4_weight_quantizer(quantizer):
        raise ValueError("MXFP4 Local-Hessian scale search requires a static OCP MXFP4 quantizer.")
    if weight.dim() != 2:
        raise NotImplementedError("MXFP4 Local-Hessian scale search currently supports two-dimensional weights only.")

    block_size = 32
    cout, cin = weight.shape
    if cin % block_size != 0:
        raise ValueError(f"Weight input width {cin} is not divisible by MXFP4 block size {block_size}.")
    expected_hessian_shape = (cin // block_size, block_size, block_size)
    if tuple(local_hessian.shape) != expected_hessian_shape:
        raise ValueError(f"Expected Local-Hessian shape {expected_hessian_shape}, got {tuple(local_hessian.shape)}.")

    expected_scale_shape = (cout, cin // block_size)
    hessian = local_hessian.to(device=weight.device, dtype=torch.float32)
    weight_blocks = weight.to(torch.float32).reshape(cout, cin // block_size, block_size)
    block_amax = weight_blocks.abs().amax(dim=-1)
    default_scale = quantizer.observer.get_scale(
        amax=block_amax,
        eps=quantizer.observer.eps,
        scale_format=quantizer.observer.scale_format,
    ).to(device=weight.device, dtype=torch.float32)
    best_loss = torch.full(expected_scale_shape, float("inf"), device=weight.device, dtype=torch.float32)
    best_scale = default_scale.clone()

    for multiplier in (0.5, 1.0, 2.0):
        scales = torch.clamp(default_scale * multiplier, min=2.0**-126, max=2.0**127)
        zero_points = torch.zeros_like(scales)
        quantized = quantizer.fake_quantize_with_qparams(weight, scale=scales, zero_point=zero_points)
        residual = weight_blocks - quantized.to(torch.float32).reshape_as(weight_blocks)
        loss = _block_quadratic_form(residual, hessian)
        loss = torch.where(torch.isfinite(loss), loss, torch.inf)
        better = loss < best_loss
        best_loss = torch.where(better, loss, best_loss)
        best_scale = torch.where(better, scales, best_scale)

    return best_scale


class FP4LocalHessianCalibrator:
    """Collect local input Hessians and optimize static NVFP4 or MXFP4 weight block scales."""

    def __init__(self, model: nn.Module, config: LocalHessianConfig) -> None:
        self.model = model
        self.config = config
        self.targets = self._find_targets()

    def _find_targets(self) -> list[_LocalHessianTarget]:
        targets: list[_LocalHessianTarget] = []
        unsupported_functional: list[str] = []
        unsupported_batched: list[str] = []

        for name, module in self.model.named_modules():
            if isinstance(module, FunctionalParameterTarget):
                if any(_is_supported_weight_quantizer(q) for q in module.selector_weight_quantizers.values()):
                    unsupported_functional.append(name)
                continue

            quantizer = getattr(module, "_weight_quantizer", None)
            weight = getattr(module, "weight", None)
            if not _is_supported_weight_quantizer(quantizer):
                continue
            if not isinstance(module, QuantMixin) or not isinstance(weight, torch.Tensor):
                continue
            if weight.dim() != 2:
                unsupported_batched.append(name)
                continue

            if isinstance(quantizer, SequentialQuantize):
                tensor_quantizer = quantizer[0]
                format_name = "nvfp4"
                block_size = 16
            else:
                tensor_quantizer = quantizer
                format_name = "mxfp4"
                block_size = 32
            assert isinstance(tensor_quantizer, ScaledFakeQuantize)
            if self.config.hess_block is not None and self.config.hess_block != block_size:
                raise ValueError(
                    f"Local-Hessian hess_block={self.config.hess_block} does not match "
                    f"{format_name.upper()}'s block size {block_size} for {name}."
                )
            targets.append(
                _LocalHessianTarget(
                    name=name,
                    module=module,
                    weight=weight,
                    weight_quantizer=quantizer,
                    tensor_quantizer=tensor_quantizer,
                    format=format_name,
                    block_size=block_size,
                )
            )

        if unsupported_functional:
            raise NotImplementedError(
                f"Local-Hessian does not support functional parameter targets yet; matched {unsupported_functional}."
            )
        if unsupported_batched:
            raise NotImplementedError(
                f"Local-Hessian does not support fused/batched expert weights yet; matched {unsupported_batched}."
            )
        if not targets:
            raise ValueError(
                "Local-Hessian found no eligible static NVFP4 or MXFP4 Linear weights. "
                "Use --quant_scheme nvfp4 or --quant_scheme mxfp4 with eager-mode Linear modules."
            )
        return targets

    @torch.no_grad()
    def initialize_weight_qparams(self) -> None:
        """Initialize max scales, including NVFP4's second-stage global scale, from the weights."""
        for target in self.targets:
            target.weight_quantizer.enable_observer()
            target.weight_quantizer.disable_fake_quant()
            target.module.get_quant_weight(_get_target_weight(target))
            target.weight_quantizer.enable_observer(False)

    @torch.no_grad()
    def _search_target(self, target: _LocalHessianTarget) -> bool:
        if target.hessian is None or target.num_samples == 0:
            logger.warning("Local-Hessian saw no calibration inputs for %s; keeping max scales.", target.name)
            return False

        weight = _get_target_weight(target).detach()
        cout, cin = weight.shape
        block_size = target.block_size
        if cin % block_size != 0:
            logger.warning(
                "Local-Hessian input width %d for %s is not divisible by %d; keeping max scales.",
                cin,
                target.name,
                block_size,
            )
            return False

        initial_amax = target.tensor_quantizer.observer.amax
        expected_shape = (cout, cin // block_size)
        if tuple(initial_amax.shape) != expected_shape:
            logger.warning(
                "Local-Hessian expected block amax shape %s for %s, got %s; keeping max scales.",
                expected_shape,
                target.name,
                tuple(initial_amax.shape),
            )
            return False

        hessian = target.hessian / target.num_samples
        if target.format == "nvfp4":
            assert isinstance(target.weight_quantizer, SequentialQuantize)
            try:
                best_scale = search_nvfp4_local_hessian_scales(weight, target.weight_quantizer, hessian)
            except ValueError as error:
                logger.warning("Local-Hessian cannot update %s; keeping max scales: %s", target.name, error)
                return False
        else:
            best_scale = search_mxfp4_local_hessian_scales(weight, target.tensor_quantizer, hessian)

        _install_block_scales(target, best_scale)
        return True


class _BlockwiseLocalHessianAlgorithm:
    def __init__(self, layer: nn.Module, config: LocalHessianConfig) -> None:
        self.config = config
        self.calibrator: FP4LocalHessianCalibrator | None = None
        self.target: _LocalHessianTarget | None = None
        if not _is_supported_weight_quantizer(getattr(layer, "_weight_quantizer", None)):
            return

        self.calibrator = FP4LocalHessianCalibrator(layer, config)
        if len(self.calibrator.targets) != 1:
            raise RuntimeError(f"Expected one Local-Hessian target, found {len(self.calibrator.targets)}.")
        self.target = self.calibrator.targets[0]
        self.calibrator.initialize_weight_qparams()

    def add_batch(self, inputs: torch.Tensor, name: str) -> None:
        if self.target is None:
            return
        self.target.name = name
        _accumulate_local_hessian(self.target, inputs)

    def quantize(self) -> bool:
        if self.calibrator is None or self.target is None:
            return False
        return self.calibrator._search_target(self.target)

    def free(self) -> None:
        if self.target is not None and not self.config.debug:
            self.target.hessian = None


class LocalHessianProcessor(BaseHessianProcessor, QuarkAlgorithm):
    """Run FP4 Local-Hessian through the shared blockwise/offload processor."""

    name = "local_hessian"
    config_class = LocalHessianConfig
    backend = Backend.TORCH

    def __init__(self, model: nn.Module, config: LocalHessianConfig, dataloader: Any) -> None:
        if dataloader is None:
            raise ValueError("Local-Hessian requires a calibration dataloader.")
        if not config.model_decoder_layers:
            raise ValueError("Local-Hessian requires model_decoder_layers to use blockwise processing.")
        try:
            get_model_layers(model, config.model_decoder_layers)
        except AttributeError as error:
            raise ValueError(
                f"Local-Hessian model_decoder_layers path {config.model_decoder_layers!r} was not found."
            ) from error

        self.config = config
        self.dataloader = dataloader
        self._blockwise_targets: list[_LocalHessianTarget] = []
        self._num_blockwise_updates = 0
        BaseHessianProcessor.__init__(self, model, config, dataloader)

    def _get_algorithm_instance(self, layer: nn.Module) -> _BlockwiseLocalHessianAlgorithm:
        algorithm = _BlockwiseLocalHessianAlgorithm(layer, self.config)
        if self.config.debug and algorithm.target is not None:
            self._blockwise_targets.append(algorithm.target)
        return algorithm

    def _quantize_layer(
        self, algo_instance: _BlockwiseLocalHessianAlgorithm, layer: nn.Module, group_size: int
    ) -> None:
        del layer, group_size
        self._num_blockwise_updates += algo_instance.quantize()

    def _collect_statistics(
        self,
        layer: nn.Module,
        grouped_inner_layers: dict[str, nn.Module],
        algo_instances: dict[str, _BlockwiseLocalHessianAlgorithm],
        layer_inputs: list[torch.Tensor],
        orig_layer_inputs: list[torch.Tensor] | None,
        num_batches: int,
        current_layer_device: torch.device,
    ) -> None:
        del orig_layer_inputs
        handles = []
        for name, inner_layer in grouped_inner_layers.items():
            algorithm = algo_instances[name]
            if algorithm.target is None:
                continue

            def capture(
                _module: nn.Module,
                args: tuple[object, ...],
                algorithm: _BlockwiseLocalHessianAlgorithm = algorithm,
                target_name: str = name,
            ) -> None:
                if args and isinstance(args[0], torch.Tensor):
                    algorithm.add_batch(args[0], target_name)

            handles.append(inner_layer.register_forward_pre_hook(capture))

        try:
            block_forward(
                layer,
                self.module_kwargs,
                num_batches,
                current_layer_device,
                layer_inputs,
                [],
                cache_examples_on_gpu=True,
            )
        finally:
            for handle in handles:
                handle.remove()

    @torch.no_grad()
    def apply(self) -> None:
        BaseHessianProcessor.apply(self)
        if self.config.debug:
            self.model._local_hessian_targets = self._blockwise_targets
        logger.info("Local-Hessian updated %d decoder FP4 weight tensors.", self._num_blockwise_updates)


def _local_hessian_presets() -> dict[str, LocalHessianConfig]:
    from quark.torch.quantization.config.algo_configs import GPTQ_MAP

    return {
        model_type: LocalHessianConfig(model_decoder_layers=config.model_decoder_layers)
        for model_type, config in GPTQ_MAP.items()
        if config.model_decoder_layers
    }


LocalHessianProcessor.presets = _local_hessian_presets()
