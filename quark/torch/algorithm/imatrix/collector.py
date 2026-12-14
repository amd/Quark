#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Importance-matrix collection: llama.cpp's per-input-channel ``E[x^2]`` (``tools/imatrix/imatrix.cpp``),
i.e. ``diag(H)`` of GPTQ's Hessian, for every linear of every decoder layer."""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn
from tqdm import tqdm

from quark.common.algorithm import Backend, EveryArchitecture, QuarkAlgorithm
from quark.common.utils.log import ScreenLogger
from quark.torch.algorithm.blockwise_tuning.blockwise_utils import block_forward
from quark.torch.algorithm.common import CPU, META
from quark.torch.algorithm.imatrix.io import save_imatrix
from quark.torch.algorithm.utils.module import get_device, get_named_quant_linears, move_to_device
from quark.torch.algorithm.utils.prepare import init_blockwise_algo, init_device_map, reset_model_kv_cache
from quark.torch.algorithm.utils.utils import clear_memory
from quark.torch.quantization.config.config import AlgoConfig
from quark.torch.utils import get_op_name
from quark.torch.utils.per_block_runner.utils import infer_decoder_layers_path

__all__ = ["ImatrixConfig", "ImatrixCollector", "ImatrixProcessor"]

logger = ScreenLogger(__name__)


@dataclass
class ImatrixConfig(AlgoConfig):
    """Writes the imatrix of the calibration data to ``output_path``; the model is not modified."""

    name: str = "imatrix"
    # Empty: the processor infers the decoder layers from the model.
    model_decoder_layers: str = field(default_factory=str)
    output_path: str = "imatrix.safetensors"
    # llama.cpp skips dense matmuls of fewer than 16 tokens (`src1->ne[1] < 16`).
    min_rows: int = 16


class ImatrixCollector:
    """Per-input-channel ``sum(x^2)`` and row count, in float64 so that small channels are not lost."""

    def __init__(self, min_rows: int) -> None:
        self.min_rows = min_rows
        self.sum2: dict[str, torch.Tensor] = {}
        self.counts: dict[str, int] = {}
        self.skipped_rows = 0

    def accumulate(self, name: str, x: torch.Tensor, batch_rows: int) -> None:
        # `min_rows` applies to the decoder layer's batch, so a routed expert is kept whenever its layer
        # is (llama.cpp collects every expert matmul, `imatrix.cpp:245-249`).
        if x.numel() == 0:  # an expert no token was routed to
            return
        x = x.detach().reshape(-1, x.shape[-1])
        if batch_rows < self.min_rows:
            self.skipped_rows += x.shape[0]
            return
        self.sum2[name] = self.sum2.get(name, 0) + x.float().pow(2).sum(dim=0, dtype=torch.float64).to(CPU)
        self.counts[name] = self.counts.get(name, 0) + x.shape[0]

    def mean_square(self) -> dict[str, torch.Tensor]:
        return {name: (acc / self.counts[name]).to(torch.float32) for name, acc in self.sum2.items()}


class ImatrixProcessor(QuarkAlgorithm):
    name = "imatrix"
    config_class = ImatrixConfig
    backend = Backend.TORCH
    presets = EveryArchitecture(ImatrixConfig)

    def __init__(self, model: nn.Module, config: ImatrixConfig, dataloader: Any) -> None:
        super().__init__(model, config, dataloader)
        self.collector = ImatrixCollector(config.min_rows)
        self._batch_rows = 0  # token count of the batch the current decoder layer runs
        self.device_map = init_device_map(model)
        self.model_decoder_layers = config.model_decoder_layers or infer_decoder_layers_path(model)
        if not self.model_decoder_layers:
            raise ValueError(
                "imatrix cannot find this model's decoder layers: it has no `torch.nn.ModuleList`. Name them in "
                "`ImatrixConfig(model_decoder_layers=...)`."
            )
        self.modules, self.module_kwargs, self.inps = init_blockwise_algo(model, self.model_decoder_layers, dataloader)

    def _record_batch_rows(self, layer: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
        self._batch_rows = args[0].numel() // args[0].shape[-1]

    def _hook(self, module: nn.Module, args: tuple[torch.Tensor, ...], output: Any, name: str) -> None:
        self.collector.accumulate(name, args[0], self._batch_rows)

    @torch.no_grad()
    def apply(self) -> None:
        num_batches = len(self.inps)
        layer_inputs = [inp.clone() for inp in self.inps]
        layer_outputs: list[torch.Tensor] = []
        forward_pass_use_cache = reset_model_kv_cache(self.model, use_cache=False)

        for i in tqdm(range(len(self.modules)), desc="Collecting imatrix"):
            layer = self.modules[i]

            force_layer_back_to_cpu = get_device(layer) == CPU
            if force_layer_back_to_cpu:
                move_to_device(layer, self.device_map[f"{self.model_decoder_layers}.{i}"])
            current_device = get_device(layer) if get_device(layer) != META else layer._hf_hook.execution_device

            prefix = get_op_name(self.model, layer) + "."
            handles = [
                sub.register_forward_hook(functools.partial(self._hook, name=prefix + sub_name))
                for sub_name, sub in get_named_quant_linears(layer).items()
            ]
            handles.append(layer.register_forward_pre_hook(self._record_batch_rows))
            try:
                layer_outputs = block_forward(
                    layer,
                    self.module_kwargs,
                    num_batches,
                    current_device,
                    layer_inputs,
                    layer_outputs,
                    cache_examples_on_gpu=True,
                )
            finally:
                for handle in handles:
                    handle.remove()

            if force_layer_back_to_cpu:
                move_to_device(layer, CPU)

            layer_inputs, layer_outputs = layer_outputs, []
            clear_memory()

        reset_model_kv_cache(self.model, use_cache=forward_pass_use_cache)
        if self.collector.skipped_rows:
            logger.warning(
                f"imatrix: skipped {self.collector.skipped_rows} rows from layer batches of fewer than "
                f"{self.collector.min_rows} tokens."
            )

        mean_square = self.collector.mean_square()
        if not mean_square:
            raise RuntimeError(
                f"imatrix collection produced no entries: no QuantLinear was hit under "
                f"'{self.model_decoder_layers}'. Check `model_decoder_layers`."
            )
        save_imatrix(
            self.config.output_path,
            mean_square,
            self.collector.counts,
            metadata={
                "model_decoder_layers": self.model_decoder_layers,
                "num_batches": str(num_batches),
                "min_rows": str(self.collector.min_rows),
            },
        )
        logger.info(f"imatrix for {len(mean_square)} modules written to {self.config.output_path}")
