#
# Modifications copyright(c) 2024 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023 潘其威(William)
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import math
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
    safe_cholesky,
    safe_cholesky_inverse,
)
from quark.torch.algorithm.utils.module import get_moe_layers
from quark.torch.algorithm.utils.utils import clear_memory
from quark.torch.quantization.config.config import QronosConfig
from quark.torch.quantization.tensor_quantize import ScaledFakeQuantize
from quark.torch.utils import QUARK_QRONOS_EXPERT_CHUNK

logger = ScreenLogger(__name__)

__all__ = ["QronosProcessor"]

CPU = torch.device("cpu")


class Qronos(BaseHessianAlgorithm):
    """
    Handles the core Qronos logic, an advanced post-training quantization algorithm. Implemented as proposed in https://arxiv.org/pdf/2505.11695
    """

    def __init__(self, layer: nn.Module) -> None:
        super().__init__(layer)
        batch = layer.weight.shape[:-2]
        self.G: torch.Tensor | None = torch.zeros(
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
        self.H[idx] += (quant_inp.matmul(quant_inp.t())) / self.nsamples[idx]
        self.q_inputs[int(expert_idx) if expert_idx is not None else -1] = quant_inp

    def add_batch_nonquantized(
        self, inp: torch.Tensor, out: torch.Tensor, name: str, expert_idx: torch.Tensor | None = None
    ) -> None:
        if is_batched_moe_expert_ids(inp, expert_idx):
            for x_e, y_e, e_idx in iter_expert_token_groups(inp, out, expert_idx):
                self.add_batch_nonquantized(x_e, y_e if y_e is not None else out, name, e_idx)
            return
        assert self.G is not None
        key = int(expert_idx) if expert_idx is not None else -1
        q_input = self.q_inputs[key]
        inp = inp.float()
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        batch_size = inp.shape[0]
        if isinstance(self.layer, nn.Linear) or expert_idx is not None:
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()

        idx = () if expert_idx is None else int(expert_idx)
        # G = X @ \tilde{X}^T
        self.G[idx] *= (self.nsamples[idx] - batch_size) / self.nsamples[idx]
        self.G[idx] += (inp.matmul(q_input.t())) / self.nsamples[idx]
        self.q_inputs[key] = None

    def quantize(
        self, blocksize: int, alpha: float, beta: float, group_size: int, actorder: bool, static_groups: bool
    ) -> None:
        assert self.H is not None
        assert self.G is not None

        per_group = group_size is not None and group_size > 0

        W = self._get_weight()
        orig_dtype = W.dtype
        W = W.float()

        tick = time.time()

        H = self.H
        G = self.G
        del self.H, self.G

        batched = W.dim() == 3
        if not batched:
            W = W.unsqueeze(0)
            H = H.unsqueeze(0)
            G = G.unsqueeze(0)

        # An expert no calibration token was routed to has all-zero H and G, which would mark every column
        # dead and zero its whole weight. Identity H and G (quantized input == float input, independent
        # columns) reduce Qronos to round-to-nearest for it instead.
        cold = (self.nsamples.reshape(-1) == 0).to(H.device)
        if cold.any():
            eye = torch.eye(H.shape[-1], device=H.device, dtype=H.dtype)
            H[cold] = eye
            G[cold] = eye
            logger.warning(
                f"{int(cold.sum())} of {cold.numel()} experts received no calibration tokens; "
                "quantizing them with round-to-nearest instead of zeroing their weights."
            )

        H_diag = torch.diagonal(H, dim1=-2, dim2=-1)
        dead = H_diag == 0
        H_diag[dead] = 1
        W.masked_fill_(dead.unsqueeze(1), 0)

        # Experts are solved independently, so the batched solve can run over chunks of experts to bound the
        # per-chunk solver workspace (Hinv / Cholesky / error-propagation matrices). Full calibration H and G
        # stay allocated until the loop finishes — chunking does not shrink those [E, cols, cols] tensors.
        # Only static per-group scales are chunked: the other schemes keep their scales on the shared
        # `self.quantizer`, which a later chunk would overwrite.
        num_experts = W.shape[0]
        chunk_size = num_experts
        if QUARK_QRONOS_EXPERT_CHUNK > 0:
            if per_group and static_groups:
                chunk_size = min(QUARK_QRONOS_EXPERT_CHUNK, num_experts)
            else:
                logger.warning(
                    f"QUARK_QRONOS_EXPERT_CHUNK={QUARK_QRONOS_EXPERT_CHUNK} is set but ignored: chunking only "
                    f"applies when group_size > 0 and static_groups=True (got group_size={group_size}, "
                    f"static_groups={static_groups}). Solving all {num_experts} experts in one batch."
                )

        Q_chunks, scale_chunks, zero_chunks = [], [], []
        for start in range(0, num_experts, chunk_size):
            experts = slice(start, start + chunk_size)
            Q_chunk, scale_chunk, zero_chunk = self._quantize_experts(
                W[experts], H[experts], G[experts], blocksize, alpha, beta, group_size, actorder, static_groups
            )
            Q_chunks.append(Q_chunk)
            scale_chunks.append(scale_chunk)
            zero_chunks.append(zero_chunk)
        del H, G

        if len(Q_chunks) == 1:
            Q, scale, zero = Q_chunks[0], scale_chunks[0], zero_chunks[0]
        else:
            # Per-group scales are [experts * rows] in expert-major order, so chunks concatenate along dim 0.
            Q = torch.cat(Q_chunks)
            scale = [torch.cat(group_scales) for group_scales in zip(*scale_chunks, strict=True)]
            zero = [torch.cat(group_zeros) for group_zeros in zip(*zero_chunks, strict=True)]

        if torch.cuda.is_available():
            torch.cuda.synchronize(Q.device)

        logger.info(f"duration: {(time.time() - tick)}")

        if not batched:
            Q = Q.squeeze(0)
        self._set_weight(Q, orig_dtype)
        self._update_layer_quantizer(scale, zero, group_size)

    def _quantize_experts(
        self,
        W: torch.Tensor,
        H: torch.Tensor,
        G: torch.Tensor,
        blocksize: int,
        alpha: float,
        beta: float,
        group_size: int,
        actorder: bool,
        static_groups: bool,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Run Qronos on a batch of experts ([E, rows, cols] W, [E, cols, cols] H and G); return Q, scales, zeros."""
        per_group = group_size is not None and group_size > 0

        quantizers, scale, zero = self._setup_quantizers(W, group_size, static_groups)
        W, H, perm, invperm = self._apply_activation_order(W, H, actorder)

        if actorder:
            # Symmetric per-expert permutation G = P G Pᵀ (perm is [E, cols]).
            assert perm is not None
            cols = perm.shape[-1]
            G = torch.gather(G, -2, perm.unsqueeze(-1).expand(-1, -1, cols))
            G = torch.gather(G, -1, perm.unsqueeze(-2).expand(-1, cols, -1))

        qronos_inner_kwargs = {
            "H": H,
            "G": G,
            "W": W,
            "perm": perm,
            "quantizers": quantizers,
            "actorder": actorder,
            "group_size": group_size,
            "columns": self.columns,
            "blocksize": blocksize,
            "static_groups": static_groups,
            "alpha": alpha,
            "beta": beta,
        }

        Q, _, rebuilt_scale, rebuilt_zero = self.qronos_inner(**qronos_inner_kwargs)

        if actorder:
            assert invperm is not None
            Q = torch.gather(Q, -1, invperm.unsqueeze(1).expand_as(Q))

        if per_group and not static_groups:
            assert rebuilt_scale is not None and rebuilt_zero is not None
            scale = rebuilt_scale
            zero = rebuilt_zero

        return Q, scale, zero

    def qronos_inner(
        self,
        H: torch.Tensor,
        G: torch.Tensor,
        W: torch.Tensor,
        perm: torch.Tensor | None,
        quantizers: list[ScaledFakeQuantize],
        actorder: bool,
        group_size: int,
        columns: int,
        blocksize: int,
        static_groups: bool,
        alpha: float,
        beta: float,
    ) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor] | None, list[torch.Tensor] | None]:
        Hinv = H.clone()
        damp = (alpha * self.power_iteration(H, 30).double()).to(H.dtype).to(W.device)  # [E]
        diag = torch.arange(columns, device=W.device)
        Hinv[:, diag, diag] += damp[:, None]
        Hinv, error = safe_cholesky(Hinv)
        if Hinv is None:
            assert error is not None
            raise error
        Hinv, error = safe_cholesky_inverse(Hinv)
        if Hinv is None:
            assert error is not None
            raise error

        inputs = {
            "H": H,
            "Hinv": Hinv,
            "G": G,
            "W": W,
            "perm": perm,
            "quantizers": quantizers,
            "actorder": actorder,
            "group_size": group_size,
            "columns": columns,
            "blocksize": blocksize,
            "static_groups": static_groups,
            "alpha_damp": damp,
            "beta": beta,
        }

        Q, Losses, scale, zero_point = self.qronos_inner_eager(self, **inputs)  # type: ignore[arg-type]

        return Q, Losses, scale, zero_point

    @staticmethod
    def qronos_inner_eager(
        self: Qronos,
        H: torch.Tensor,
        Hinv: torch.Tensor,
        G: torch.Tensor,
        W: torch.Tensor,
        perm: torch.Tensor | None,
        quantizers: list[ScaledFakeQuantize],
        actorder: bool,
        group_size: int,
        columns: int,
        blocksize: int,
        static_groups: bool,
        alpha_damp: float,
        beta: float,
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        device = W.device
        columns = W.shape[-1]
        Q = torch.zeros_like(W)

        per_group = group_size is not None and group_size > 0
        if per_group and not static_groups:
            scales = zero_points = None
        elif per_group:
            scales = torch.cat([q.scale.view(-1, 1) for q in quantizers], dim=1)
            zero_points = torch.cat([q.zero_point.view(-1, 1) for q in quantizers], dim=1)
        else:
            scales = quantizers[0].scale
            zero_points = quantizers[0].zero_point

        # Carry out Qronos update rule - we want to find argmin_q ( 1/2 * || X * w - tilde{X} * q ||^2 )
        # This is approximately solved in two sequential steps instead since it is NP hard optimisation.
        # 1) calculate q_1 = QuantScheme( (G_{1,>=1} * w - H_{1, >=2} * w^{0}_{>=2}) /  H_{1,1} )
        # 2) update w^{1}_{>=2} = (H_{>=2, >=2})^-1 * (G_{>=2,>=1} * w - H_{>=2, 1} * q_1)
        # Everything below is batched over the leading expert axis E (E=1 for a plain linear).

        quantizer = quantizers[0]

        # Extract 1/H_{1,1} [E] and H_{1, >=2} [E, cols] (with the diagonal entry zeroed).
        h00 = H[:, 0, 0]  # [E]
        Dhi_0 = torch.where(h00 == 0, torch.zeros_like(h00), 1.0 / h00)  # [E]
        H_0 = H[:, 0, :].clone()  # [E, cols]
        H_0[:, 0] = 0

        # Qronos 1): q_arg = (G_{1,>=1} * w - H_{1, >=2} * w^{0}_{>=2}) / H_{1,1}, per expert -> [E, rows]
        Gw = torch.bmm(W, (G[:, :, 0] * Dhi_0[:, None]).unsqueeze(-1)).squeeze(-1)
        Hv = torch.bmm(W, (H_0 * Dhi_0[:, None]).unsqueeze(-1)).squeeze(-1)
        q_arg = Gw - Hv

        scale: list[torch.Tensor] = []
        zero: list[torch.Tensor] = []
        now_idx = 1
        quantizer, col_scale, col_zero, now_idx = get_column_quantizer(
            group_size, static_groups, actorder, perm, W, scales, zero_points, quantizers, 0, now_idx, scale, zero
        )
        q_0 = quantizer.fake_quantize_with_qparams(q_arg.reshape(-1, 1), scale=col_scale, zero_point=col_zero).reshape(
            q_arg.shape
        )
        Q[:, :, 0] = q_0

        del H_0, Dhi_0

        # Sherman-Morrison-Woodbury update for the inverse Hessian after first col, batched.
        A = Hinv[:, 1:, 1:]
        c = Hinv[:, 0, 0]  # [E]
        b = Hinv[:, 1:, [0]]  # [E, cols-1, 1]
        A -= torch.bmm(b, b.transpose(-2, -1)) / c[:, None, None]

        Hinv = A  # (H_{>=2, >=2})^-1
        del A, b, c

        # Qronos 2): w_{>=2} = (H_{>=2,>=2})^-1 * (G_{>=2,>=1} * w - H_{>=2,1} * q_1)
        eye = torch.eye(columns, device=device)
        G_damp = G + alpha_damp[:, None, None] * eye

        Gw = torch.bmm(W, G_damp[:, :, 1:] @ Hinv)  # [E, rows, cols-1]
        Hq = torch.bmm(q_0.unsqueeze(-1), H[:, :1, 1:] @ Hinv)  # [E, rows, cols-1]

        W[:, :, 1:] = Gw - Hq

        del G, H, G_damp

        Losses = torch.zeros_like(W)

        # re-calculate cholesky decomposition using a fairly large constant beta for stabilisation
        # gives us the updated L matrix for GPTQ algo (H^-1 = LL^T), 1 dim smaller than original H_inv
        L, error = safe_cholesky(Hinv * beta, upper=True)
        if L is None:
            assert error is not None
            raise error
        L = L / math.sqrt(beta)
        del Hinv

        # GPTQ loop to calculate Q[:, :, 1:] using the error-diffused W[:, :, 1:]
        for i1 in range(1, columns, blocksize):
            i2 = min(i1 + blocksize, columns)
            count = i2 - i1

            W1 = W[:, :, i1:i2]
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)

            # index with -1 because of the Sherman-Morrison-Woodbury update
            Hinv1 = L[:, i1 - 1 : i2 - 1, i1 - 1 : i2 - 1]

            for i in range(count):
                w = W1[:, :, i]
                d = Hinv1[:, i, i]  # [E]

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
                    scale,
                    zero,
                )

                q = quantizer.fake_quantize_with_qparams(
                    w.reshape(-1, 1), scale=col_scale, zero_point=col_zero
                ).reshape(w.shape)

                Q1[:, :, i] = q
                Losses1[:, :, i] = (w - q) ** 2 / d.unsqueeze(-1) ** 2

                err1 = (w - q) / d.unsqueeze(-1)
                W1[:, :, i:] -= err1.unsqueeze(-1).matmul(Hinv1[:, i, i:].unsqueeze(1))

                Err1[:, :, i] = err1

            Q[:, :, i1:i2] = Q1
            Losses[:, :, i1:i2] = Losses1 / 2

            W[:, :, i2:] -= Err1.matmul(L[:, i1 - 1 : i2 - 1, i2 - 1 :])

        return Q, Losses, scale, zero

    @staticmethod
    def power_iteration(H: torch.Tensor, num_iterations: int, eps: float = 1e-12) -> torch.Tensor:
        """
        Per-expert power iteration for the largest eigenvalue of each Hessian in a batch.
        Used to determine an 'optimal' dampening factor. H is [E, cols, cols]; returns [E].
        """
        # NOTE: this implementation doesn't necessitate convergence to the dominant eigenvector but should be a good approximation nonetheless.
        # This computation is done on CPU for better deterministic results
        # Please check issue #3832 for more details
        torch_default_device = torch.tensor([0]).device
        b_k_device = CPU if torch_default_device == CPU else H.device
        b_k = torch.ones(H.shape[0], H.shape[-1], device=b_k_device)  # [E, cols]
        c_k = H.amax(dim=(-2, -1)).abs().to(b_k_device)  # [E] per-expert absmax
        H_k = H.to(b_k_device) / c_k[:, None, None]  # [E, cols, cols]
        for _ in range(num_iterations):
            b_k1 = torch.bmm(H_k, b_k.unsqueeze(-1)).squeeze(-1)  # [E, cols]
            b_k1_norm = torch.norm(b_k1, dim=-1, keepdim=True)  # [E, 1]
            b_k = b_k1 / (b_k1_norm + eps)

        # λ_max ~= b_k^T · (H · b_k) when b_k is normalised (Rayleigh quotient, ||b_k||=1)
        Hb = torch.bmm(H_k, b_k.unsqueeze(-1)).squeeze(-1)  # [E, cols]
        max_eigenval = torch.stack([torch.dot(b_k[e], Hb[e]) for e in range(b_k.shape[0])]) * c_k  # [E]
        return max_eigenval

    def free(self) -> None:
        self.H = None
        self.G = None
        self.q_inputs = {}
        clear_memory()


class QronosProcessor(BaseHessianProcessor):
    def __init__(
        self, model: nn.Module, quant_algo_config: QronosConfig, data_loader: DataLoader[torch.Tensor]
    ) -> None:
        super().__init__(model, quant_algo_config, data_loader)
        self.alpha = quant_algo_config.alpha
        self.beta = quant_algo_config.beta
        self._use_original_weight = True

    def _get_algorithm_instance(self, layer: nn.Module) -> Qronos:
        return Qronos(layer)

    def _quantize_layer(self, algo_instance: Qronos, layer: nn.Module, group_size: int) -> None:
        algo_instance.quantize(self.block_size, self.alpha, self.beta, group_size, self.act_order, self.static_groups)

    def _collect_statistics(
        self,
        layer: nn.Module,
        grouped_inner_layers: dict[str, nn.Module],
        algo_instances: dict[str, Qronos],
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

        with hessian_collect_forward_context(layer, grouped_inner_layers):
            for batch_idx in tqdm(range(num_batches), desc="Collecting Qronos statistics"):
                replay[0] = False
                batch_input = [layer_inputs[batch_idx]]
                orig_batch_input = [orig_layer_inputs[batch_idx]]

                def add_batch_quantized_hook(
                    name: str,
                ) -> Callable[[nn.Module, tuple[torch.Tensor, ...], torch.Tensor], None]:
                    def hook(module: nn.Module, input: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                        expert_idx = input[1] if len(input) > 1 else None
                        x = quantize_statistics_input(module, input[0].data, expert_idx)
                        algo_instances[name].add_batch_quantized(x, output.data, name, expert_idx)

                    return hook  # noqa: B023 — hook is local, not a captured loop variable

                def add_batch_nonquantized_hook(
                    name: str,
                ) -> Callable[[nn.Module, tuple[torch.Tensor, ...], torch.Tensor], None]:
                    def hook(module: nn.Module, input: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                        expert_idx = input[1] if len(input) > 1 else None
                        algo_instances[name].add_batch_nonquantized(input[0].data, output.data, name, expert_idx)

                    return hook  # noqa: B023 — hook is local, not a captured loop variable

                hook_handles_H = []
                for name in grouped_inner_layers:
                    hook_handles_H.append(
                        grouped_inner_layers[name].register_forward_hook(add_batch_quantized_hook(name))
                    )

                with dynamic_input_fake_quant(layer):
                    block_forward(
                        layer, self.module_kwargs, 1, current_layer_device, batch_input, [], cache_examples_on_gpu=True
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
                    block_forward(
                        layer,
                        self.module_kwargs,
                        1,
                        current_layer_device,
                        orig_batch_input,
                        [],
                        cache_examples_on_gpu=True,
                    )

                for hook in hook_handles_G:
                    hook.remove()

        for hook in gate_handles:
            hook.remove()
