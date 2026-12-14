#
# Modifications copyright(c) 2025 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023 潘其威(William)
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from quark.common.utils.log import ScreenLogger
from quark.torch.algorithm.blockwise_tuning.blockwise_utils import block_forward
from quark.torch.algorithm.common import (
    BaseHessianAlgorithm,
    BaseHessianProcessor,
    RestoreOriginalWeights,
    dynamic_input_fake_quant,
    get_column_quantizer,
    hessian_collect_forward_context,
    is_batched_moe_expert_ids,
    iter_expert_token_groups,
    quantize_statistics_input,
)
from quark.torch.algorithm.gptq.gptq import _compute_hinv_cholesky_factor
from quark.torch.algorithm.utils.module import get_device, get_moe_layers
from quark.torch.algorithm.utils.utils import clear_memory
from quark.torch.quantization.config.config import GPTAQConfig

logger = ScreenLogger(__name__)


__all__ = ["GptaqProcessor"]


def _compute_hinv_per_expert(H: torch.Tensor, damp: torch.Tensor) -> torch.Tensor:
    """Factor each expert Hessian independently so fused GPTAQ matches unfused Linears.

    hipBLAS batched Cholesky on ``[E, C, C]`` is not numerically equivalent to ``E``
    factorizations of ``[1, C, C]`` — the shape the unfused ``nn.Linear`` path uses
    after unsqueeze. The error-feedback loop stays batched; only Hinv is sequential.
    """
    if H.shape[0] == 1:
        return _compute_hinv_cholesky_factor(H, damp, fallback_to_identity=False)
    return torch.stack(
        [
            _compute_hinv_cholesky_factor(H[i : i + 1], damp[i : i + 1], fallback_to_identity=False)[0]
            for i in range(H.shape[0])
        ]
    )


CPU = torch.device("cpu")
META = torch.device("meta")


class Gptaq(BaseHessianAlgorithm):
    """
    Handles the core Gptaq logic, an advanced post-training quantization algorithm. Implemented as proposed in https://arxiv.org/pdf/2504.02692
    """

    def __init__(self, layer: nn.Module) -> None:
        super().__init__(layer)
        # Referred to as `∆(XX.T)` in GPTAQ paper. Batched per-expert: [*E, cols, cols].
        batch = layer.weight.shape[:-2]
        self.delta_X_Xt: torch.Tensor | None = torch.zeros(
            (*batch, self.columns, self.columns), device=self.device, dtype=torch.float32
        )
        self.q_inputs: dict[int, torch.Tensor] = {}

    def add_batch_quantized(
        self, quant_inp: torch.Tensor, out: torch.Tensor, name: str, expert_idx: torch.Tensor | None = None
    ) -> None:
        if is_batched_moe_expert_ids(quant_inp, expert_idx):
            for x_e, y_e, e_idx in iter_expert_token_groups(quant_inp, out, expert_idx):
                self.add_batch_quantized(x_e, y_e if y_e is not None else out, name, e_idx)
            return
        assert self.H is not None
        quant_inp = quant_inp.float()
        if len(quant_inp.shape) == 2:
            quant_inp = quant_inp.unsqueeze(0)
        batch_size = quant_inp.shape[0]
        if isinstance(self.layer, nn.Linear) or expert_idx is not None:
            if len(quant_inp.shape) == 3:
                quant_inp = quant_inp.reshape((-1, quant_inp.shape[-1]))
            quant_inp = quant_inp.t()

        idx = () if expert_idx is None else int(expert_idx)
        # H = \tilde{X} @ \tilde{X}^T
        self.nsamples[idx] += batch_size
        self.H[idx] *= (self.nsamples[idx] - batch_size) / self.nsamples[idx]
        self.delta_X_Xt[idx] *= (self.nsamples[idx] - batch_size) / self.nsamples[idx]

        quant_inp = torch.sqrt(2 / self.nsamples[idx]) * quant_inp
        self.H[idx] += quant_inp.matmul(quant_inp.t())

        self.q_inputs[int(expert_idx) if expert_idx is not None else -1] = quant_inp

    def add_batch_nonquantized(
        self, original_input: torch.Tensor, out: torch.Tensor, name: str, expert_idx: torch.Tensor | None = None
    ) -> None:
        if is_batched_moe_expert_ids(original_input, expert_idx):
            for x_e, y_e, e_idx in iter_expert_token_groups(original_input, out, expert_idx):
                self.add_batch_nonquantized(x_e, y_e if y_e is not None else out, name, e_idx)
            return
        assert self.delta_X_Xt is not None
        key = int(expert_idx) if expert_idx is not None else -1
        q_input = self.q_inputs[key]
        original_input = original_input.float()
        if len(original_input.shape) == 2 and expert_idx is None:
            original_input = original_input.unsqueeze(0)
        if isinstance(self.layer, nn.Linear) or expert_idx is not None:
            if len(original_input.shape) == 3:
                original_input = original_input.reshape((-1, original_input.shape[-1]))
            original_input = original_input.t()

        idx = () if expert_idx is None else int(expert_idx)
        original_input = torch.sqrt(2 / self.nsamples[idx]) * original_input
        delta_input = original_input - q_input

        self.delta_X_Xt[idx] += delta_input.matmul(q_input.t())

    def quantize(
        self, blocksize: int, percdamp: float, alpha: float, group_size: int, actorder: bool, static_groups: bool
    ) -> None:
        assert self.H is not None
        assert self.delta_X_Xt is not None

        per_group = group_size is not None and group_size > 0

        if get_device(self.layer) == META:  # get from cpu dict
            W = self.layer._hf_hook.weights_map["weight"].data.to(self.layer._hf_hook.execution_device)
        else:
            W = self.layer.weight.data.clone()
        orig_dtype = W.dtype
        W = W.float()

        tick = time.time()

        H = self.H
        delta_X_Xt = self.delta_X_Xt
        del self.H, self.delta_X_Xt

        batched = W.dim() == 3
        if not batched:
            W = W.unsqueeze(0)
            H = H.unsqueeze(0)
            delta_X_Xt = delta_X_Xt.unsqueeze(0)

        # An expert no calibration token was routed to has an all-zero H, which would mark every column dead and zero
        # its whole weight. Identity H (with delta_X_Xt == 0, so P == 0) reduces GPTAQ to round-to-nearest for it.
        cold = (self.nsamples.reshape(-1) == 0).to(H.device)
        if cold.any():
            eye = torch.eye(H.shape[-1], device=H.device, dtype=H.dtype)
            H[cold] = eye
            delta_X_Xt[cold] = 0
            logger.warning(
                f"{int(cold.sum())} of {cold.numel()} experts received no calibration tokens; "
                "quantizing them with round-to-nearest instead of zeroing their weights."
            )

        H_diag = torch.diagonal(H, dim1=-2, dim2=-1)
        dead = H_diag == 0
        H_diag[dead] = 1
        W.masked_fill_(dead.unsqueeze(1), 0)
        delta_X_Xt.masked_fill_(dead.unsqueeze(1), 0)

        quantizers, scale, zero = self._setup_quantizers(W, group_size, static_groups)
        W, H, perm, invperm = self._apply_activation_order(W, H, actorder)
        if actorder:
            # Symmetric per-expert permutation ∆(XXᵀ) = P M Pᵀ (perm is [E, cols]).
            assert perm is not None
            cols = perm.shape[-1]
            delta_X_Xt = torch.gather(delta_X_Xt, -2, perm.unsqueeze(-1).expand(-1, -1, cols))
            delta_X_Xt = torch.gather(delta_X_Xt, -1, perm.unsqueeze(-2).expand(-1, cols, -1))

        damp = percdamp * torch.mean(H_diag, dim=-1)
        # Reuse GPTQ's damped upper-Cholesky-of-inverse factor. Hinv is the upper factor with
        # H^-1 = L L^T where L = Hinv^T; the error-feedback loop uses Hinv (== original `L.T`).
        # Factor each expert separately: batched [E, C, C] Cholesky is not equivalent to the
        # unfused Linear path, which factors ``[1, C, C]`` after unsqueeze.
        Hinv = _compute_hinv_per_expert(H, damp)

        L = Hinv.transpose(-2, -1)
        P = alpha * ((delta_X_Xt @ L).triu_(diagonal=1)) @ Hinv
        del delta_X_Xt

        if per_group and not static_groups:
            scales = None
            zero_points = None
        elif per_group:
            scales = torch.cat([s.view(-1, 1) for s in scale], dim=1)
            zero_points = torch.cat([z.view(-1, 1) for z in zero], dim=1)
        else:
            scales = scale[0]
            zero_points = zero[0]

        Q = torch.zeros_like(W)
        Losses = torch.zeros_like(W)
        quantizer = quantizers[0]
        now_idx = 1
        rebuilt_scale: list[torch.Tensor] = []
        rebuilt_zero: list[torch.Tensor] = []

        for i1 in range(0, self.columns, blocksize):
            i2 = min(i1 + blocksize, self.columns)
            count = i2 - i1

            W1 = W[..., i1:i2].clone()
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)
            L1T = Hinv[:, i1:i2, i1:i2]
            P1 = P[:, i1:i2, i1:i2]

            for i in range(count):
                w = W1[..., i]
                d = L1T[:, i, i]

                quantizer, col_scale, col_zero, now_idx = get_column_quantizer(
                    group_size,
                    static_groups,
                    actorder,
                    perm,
                    W,
                    scales,
                    zero_points,
                    quantizers,
                    i1 + i,
                    now_idx,
                    rebuilt_scale,
                    rebuilt_zero,
                )

                q = quantizer.fake_quantize_with_qparams(
                    w.reshape(-1, 1), scale=col_scale, zero_point=col_zero
                ).reshape(w.shape)
                Q1[..., i] = q
                Losses1[..., i] = (w - q) ** 2 / d.unsqueeze(-1) ** 2

                err1 = (w - q) / d.unsqueeze(-1)
                W1[..., i:] -= err1.unsqueeze(-1).matmul(L1T[:, i, i:].unsqueeze(1)) - w.unsqueeze(-1).matmul(
                    P1[:, i, i:].unsqueeze(1)
                )
                Err1[..., i] = err1

            Q[..., i1:i2] = Q1
            Losses[..., i1:i2] = Losses1 / 2

            W[..., i2:] -= Err1.matmul(Hinv[:, i1:i2, i2:]) - W1.matmul(P[:, i1:i2, i2:])

        if torch.cuda.is_available():
            torch.cuda.synchronize(Q.device)

        logger.info(f"duration: {(time.time() - tick)}")

        if actorder:
            assert invperm is not None
            Q = torch.gather(Q, -1, invperm.unsqueeze(1).expand_as(Q))

        if per_group and not static_groups:
            scale = rebuilt_scale
            zero = rebuilt_zero

        if not batched:
            Q = Q.squeeze(0)
        self._set_weight(Q, orig_dtype)
        self._update_layer_quantizer(scale, zero, group_size)

    def free(self) -> None:
        self.H = None
        self.delta_X_Xt = None
        self.q_inputs = {}
        clear_memory()


class GptaqProcessor(BaseHessianProcessor):
    def __init__(self, model: nn.Module, quant_algo_config: GPTAQConfig, data_loader: DataLoader[torch.Tensor]) -> None:
        super().__init__(model, quant_algo_config, data_loader)
        self.percdamp = quant_algo_config.damp_percent
        self.alpha = quant_algo_config.alpha
        self._use_original_weight = True

    def _get_algorithm_instance(self, layer: nn.Module) -> Gptaq:
        return Gptaq(layer)

    def _quantize_layer(self, algo_instance: Gptaq, layer: nn.Module, group_size: int) -> None:
        algo_instance.quantize(
            self.block_size, self.percdamp, self.alpha, group_size, self.act_order, self.static_groups
        )

    def _collect_statistics(
        self,
        layer: nn.Module,
        grouped_inner_layers: dict[str, nn.Module],
        algo_instances: dict[str, Gptaq],
        layer_inputs: list[torch.Tensor],
        orig_layer_inputs: list[torch.Tensor],
        num_batches: int,
        current_layer_device: torch.device,
    ) -> None:
        # Add router replay hooks to remove MoE token routing drift between quantized and non-quantized model
        gates = [getattr(m, "gate", None) or getattr(m, "router", None) for m in get_moe_layers(layer).values()]
        gates = [g for g in gates if g is not None]

        gate_cache: dict[int, Any] = {}
        replay = [False]

        def gate_hook(module: nn.Module, inp: tuple[torch.Tensor, ...], out: Any) -> Any:
            if replay[0]:
                return gate_cache.get(id(module))
            gate_cache[id(module)] = out
            return None

        gate_handles = [g.register_forward_hook(gate_hook) for g in gates]

        # Process one sample at a time to ensure the quantized input from each sample's
        # quantized forward pass is available for the corresponding G calculation
        with hessian_collect_forward_context(layer, grouped_inner_layers):
            for batch_idx in tqdm(range(num_batches), desc="Collecting GPTAQ statistics"):
                replay[0] = False
                # block_forward expectes List[torch.Tensor] as input.
                # tensor shape: [1, seq_length, dim]
                batch_input = [layer_inputs[batch_idx]]
                orig_batch_input = [orig_layer_inputs[batch_idx]]

                # define hook to collect H = \tilde{X} @ \tilde{X}^T
                def add_batch_quantized_hook(
                    name: str,
                ) -> Callable[[nn.Module, tuple[torch.Tensor, ...], torch.Tensor], None]:
                    def hook(module: nn.Module, input: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                        expert_idx = input[1] if len(input) > 1 else None
                        x = quantize_statistics_input(module, input[0].data, expert_idx)
                        algo_instances[name].add_batch_quantized(x, output.data, name, expert_idx)

                    return hook  # noqa: B023 — hook is local, not a captured loop variable  # pragma: no cover

                # define hook to collect G = X @ \tilde{X}^T
                def add_batch_nonquantized_hook(
                    name: str,
                ) -> Callable[[nn.Module, tuple[torch.Tensor, ...], torch.Tensor], None]:
                    def hook(module: nn.Module, input: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                        expert_idx = input[1] if len(input) > 1 else None
                        algo_instances[name].add_batch_nonquantized(input[0].data, output.data, name, expert_idx)

                    return hook  # noqa: B023 — hook is local, not a captured loop variable  # pragma: no cover

                hook_handles_H = []
                for name in grouped_inner_layers:
                    hook_handles_H.append(
                        grouped_inner_layers[name].register_forward_hook(add_batch_quantized_hook(name))
                    )

                # calculate H = \tilde{X} @ \tilde{X}^T
                with dynamic_input_fake_quant(layer):
                    _ = block_forward(
                        layer=layer,
                        module_kwargs=self.module_kwargs,
                        num_batches=1,
                        device=current_layer_device,
                        layer_inputs=batch_input,  # type: ignore[arg-type]
                        fp_layer_outputs=[],
                        cache_examples_on_gpu=True,
                    )

                for hook in hook_handles_H:
                    hook.remove()

                replay[0] = True

                hook_handles_G = []
                for name in grouped_inner_layers:
                    hook_handles_G.append(
                        grouped_inner_layers[name].register_forward_hook(add_batch_nonquantized_hook(name))
                    )

                with RestoreOriginalWeights(layer):
                    # calculate ∆(XX.T) = (\tilde{X} - X)X^T
                    _ = block_forward(
                        layer=layer,
                        module_kwargs=self.module_kwargs,
                        num_batches=1,
                        device=current_layer_device,
                        layer_inputs=orig_batch_input,  # type: ignore[arg-type]
                        fp_layer_outputs=[],
                        cache_examples_on_gpu=True,
                    )

                for hook in hook_handles_G:
                    hook.remove()

        for hook in gate_handles:
            hook.remove()
