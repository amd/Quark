#
# Modifications copyright(c) 2024 Advanced Micro Devices,Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Copyright (c) 2023 潘其威(William)
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import dataclasses
import os
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

if TYPE_CHECKING:
    from quark.torch.quantization.config.config import GPTQConfig

from quark.common.utils.log import ScreenLogger
from quark.torch.algorithm.blockwise_tuning.blockwise_utils import block_forward
from quark.torch.algorithm.common import (
    BaseHessianAlgorithm,
    BaseHessianProcessor,
    get_column_quantizer,
    hessian_collect_forward_context,
    is_batched_moe_expert_ids,
    safe_cholesky,
    safe_cholesky_inverse,
)
from quark.torch.algorithm.utils.module import (
    DEQUANTIZED_WEIGHT_RELEASE_DTYPE,
    dequantize_prequantized_quantlinear_weight,
    get_device,
    release_dequantized_quantlinear_weight,
)
from quark.torch.algorithm.utils.utils import clear_memory
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format
from quark.torch.quantization.config.type import Dtype, ZeroPointType
from quark.torch.quantization.observer.imatrix_observer import PerGroupWeightedObserver, weighted_search_supports
from quark.torch.quantization.observer.observer import GgufObserver
from quark.torch.quantization.tensor_quantize import NonScaledFakeQuantize, ScaledFakeQuantize, gguf_weight_quantizer
from quark.torch.utils import QUARK_DISABLE_CUDA_GRAPH, QUARK_GPTQ_DEBUG
from quark.torch.utils.accelerate_helper import update_offload_parameter

logger = ScreenLogger(__name__)

__all__ = ["GptqProcessor"]

CPU = torch.device("cpu")
CUDA = torch.device("cuda")
META = torch.device("meta")

DEFAULT_COLUMNS_PER_GRAPH = 2048
FALLBACK_COLUMNS_PER_GRAPH = [1024, 512, 256, 128, 64]


def _compute_hinv_cholesky_factor(
    H: torch.Tensor,
    damp: torch.Tensor,
    layer_name: str | None = None,
    *,
    fallback_to_identity: bool = True,
) -> torch.Tensor:
    H_diag = torch.diagonal(H, dim1=-2, dim2=-1)
    H_diag += damp.unsqueeze(-1)
    layer_context = f" for layer {layer_name}" if layer_name else ""

    try:
        H = torch.linalg.cholesky(H)
        # TODO (jonahbernard): I worry this will fire every single time for some layers due to cold experts
    except torch.cuda.OutOfMemoryError:
        raise
    except torch.linalg.LinAlgError:
        matrix_scale = torch.mean(H_diag.abs(), dim=-1)
        extra_damp = torch.maximum(abs(damp), matrix_scale * 1e-6)
        extra_damp = torch.clamp(extra_damp, min=torch.finfo(H.dtype).eps)
        eye = torch.eye(H.shape[-1], device=H.device, dtype=H.dtype)

        for attempt in range(5):
            try:
                logger.warning(
                    f"GPTQ Hessian is not positive-definite{layer_context} after standard damping; "
                    f"retrying Cholesky with extra diagonal regularization "
                    f"(max {extra_damp.max().item():.3e})."
                )
                H = torch.linalg.cholesky(H + extra_damp[..., None, None] * eye)
                break
            except torch.cuda.OutOfMemoryError:
                raise
            except torch.linalg.LinAlgError as retry_error:
                if attempt == 4:
                    if not fallback_to_identity:
                        raise
                    logger.warning(
                        f"GPTQ Hessian Cholesky failed{layer_context} after five damping retries; "
                        f"using an identity inverse-Hessian fallback. Error: {retry_error}"
                    )
                    return eye.expand_as(H)
                extra_damp = extra_damp * 10

    Hinv, error = safe_cholesky_inverse(H)
    if Hinv is not None:
        H = Hinv
        Hinv, error = safe_cholesky(H, upper=True)
    if Hinv is not None:
        return Hinv

    if not fallback_to_identity:
        assert error is not None
        raise error

    logger.warning(
        f"GPTQ Hessian factorization failed{layer_context}; using an identity inverse-Hessian fallback. Error: {error}"
    )
    return torch.eye(H.shape[-1], device=H.device, dtype=H.dtype).expand_as(H)


def record_graphs(kwargs: dict[str, Any], columns: int, device: torch.device) -> list[torch.cuda.CUDAGraph]:
    subgraphs = []

    for name, inp in kwargs.items():
        if isinstance(inp, torch.Tensor):
            if name != "Hinv":
                assert inp.is_contiguous()

            # As the `kwargs[name]` graph input pointer will be overriden with `copy_` operations, it needs not to be a pointer to the first tensors when the graph is recorded, but an other standalone buffer in memory.
            kwargs[name] = inp.clone()

    # Unfortunately, the inner GPTQ loop can be quite large and there is a bug in ROCm
    # when recording large HIP Graphs, whereas captures succeeds on Nvidia devices.
    # Reference: https://github.com/pytorch/pytorch/issues/155720
    # As a workaround, we split the outer GPTQ loop (iterating `block_size` by `block_size` over all `columns`) in several HIP Graphs.
    # Unfortunately, we can not record a single graph and use a different `columns_start_idx` integer input, as dynamically indexing into different input memory
    # locations is forbidden with CUDA/HIP Graphs.
    kwargs["columns_start_idx"] = 0

    for _ in range(columns // kwargs["columns_per_graph"]):
        g = torch.cuda.CUDAGraph()  # type: ignore[no-untyped-call]

        # Warmup before capture
        s = torch.cuda.Stream(device)  # type: ignore[no-untyped-call]
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            for _ in range(3):
                fasterquant_inner_graph(**kwargs)
        torch.cuda.current_stream(device).wait_stream(s)

        # Captures the graph
        # To allow capture, automatically sets a side stream as the current stream in the context
        with torch.cuda.graph(g, stream=s):
            fasterquant_inner_graph(**kwargs)

        subgraphs.append(g)

        kwargs["columns_start_idx"] += kwargs["columns_per_graph"]

    return subgraphs


def replay_fasterquant_inner_graphs(subgraphs: list[torch.cuda.CUDAGraph], inputs: dict[str, Any]) -> torch.Tensor:
    inputs["columns_start_idx"] = 0

    for subgraph in subgraphs:
        logger.debug(f"replaying subgraph with columns_per_graph={inputs['columns_per_graph']}")

        subgraph.replay()  # type: ignore[no-untyped-call]

        inputs["columns_start_idx"] += inputs["columns_per_graph"]

    # We clone here as the same `inputs["Q"]` memory will be used for all layers, and updated.
    return inputs["Q"].clone()  # type: ignore[no-any-return]


def fasterquant_inner_graph(
    Hinv: torch.Tensor,
    W: torch.Tensor,
    perm: torch.Tensor | None,
    quantizer: ScaledFakeQuantize,
    scales: torch.Tensor,
    zero_points: torch.Tensor,
    actorder: bool,
    group_size: int,
    blocksize: int,
    columns_start_idx: int,
    Q: torch.Tensor,
    columns_per_graph: int,
) -> None:
    Q1 = torch.zeros_like(W[..., :blocksize])
    Err1 = torch.zeros_like(W[..., :blocksize])

    for i1 in range(columns_start_idx, columns_start_idx + columns_per_graph, blocksize):
        i2 = i1 + blocksize

        count = i2 - i1

        W1 = W[..., i1:i2]

        Hinv1 = Hinv[:, i1:i2, i1:i2]

        for i in range(count):
            w = W1[..., i]
            d = Hinv1[:, i, i]

            if group_size is not None and group_size > 0:
                col = i1 + i
                # scales/zero_points are folded to [num_experts*rows, n_groups]; the group index is
                # per-expert. View them back to [num_experts, rows, n_groups] (free reshape) so the expert
                # index broadcasts over rows with expand (no allocation), then flatten.
                num_experts, rows = W.shape[0], W.shape[1]
                n_groups = scales.shape[-1]
                if actorder:
                    # Refer to https://github.com/pytorch/pytorch/issues/155682.
                    # CUDA Graph capture does not accept dynamic indexing, but accepts
                    # dynamic slicing.
                    group_indices = perm[:, col : col + 1] // group_size  # type: ignore[index]
                    group_indices = group_indices.unsqueeze(-1).expand(num_experts, rows, 1)
                    scale = torch.gather(scales.view(num_experts, rows, n_groups), dim=-1, index=group_indices).reshape(
                        -1
                    )
                    zero_point = torch.gather(
                        zero_points.view(num_experts, rows, n_groups), dim=-1, index=group_indices
                    ).reshape(-1)
                else:
                    scale = scales[:, col // group_size]
                    zero_point = zero_points[:, col // group_size]
            else:
                scale = scales
                zero_point = zero_points

            q = quantizer.fake_quantize_with_qparams(w.reshape(-1, 1), scale=scale, zero_point=zero_point)
            q = q.reshape(w.shape)

            Q1[..., i] = q

            err1 = (w - q) / d.unsqueeze(-1)
            W1[..., i:] -= err1.unsqueeze(-1).matmul(Hinv1[:, i, i:].unsqueeze(1))

            Err1[..., i] = err1

        Q[..., i1:i2] = Q1
        W[..., i2:] -= Err1.matmul(Hinv[:, i1:i2, i2:])


def fasterquant_inner(
    graphs: dict[str, tuple[list[torch.cuda.CUDAGraph], dict[str, Any]]],
    Hinv: torch.Tensor,
    W: torch.Tensor,
    perm: torch.Tensor | None,
    quantizers: list[ScaledFakeQuantize],
    scales: torch.Tensor | None,
    zero_points: torch.Tensor | None,
    actorder: bool,
    group_size: int,
    columns: int,
    blocksize: int,
    static_groups: bool,
    use_cuda_graphs: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, list[torch.Tensor] | None, list[torch.Tensor] | None]:
    device = W.device

    inputs = {
        "Hinv": Hinv,
        "W": W,
        "Q": torch.zeros_like(W),
        "perm": perm,
        "actorder": actorder,
        "blocksize": blocksize,
        "group_size": group_size,
    }

    columns_per_graph = 0
    graph_supports_problem_size = True
    if use_cuda_graphs:
        if columns % DEFAULT_COLUMNS_PER_GRAPH == 0:
            columns_per_graph = DEFAULT_COLUMNS_PER_GRAPH
        else:
            if columns < DEFAULT_COLUMNS_PER_GRAPH:
                columns_per_graph = columns
            else:
                for possible_columns_per_graph in FALLBACK_COLUMNS_PER_GRAPH:
                    if columns % possible_columns_per_graph == 0:
                        columns_per_graph = possible_columns_per_graph
                        break
                else:
                    graph_supports_problem_size = False

        graph_supports_problem_size = graph_supports_problem_size and (columns_per_graph % inputs["blocksize"] == 0)

        if not graph_supports_problem_size:
            logger.info(
                f"In GPTQ algorithm, block_size={inputs['blocksize']} is not supported with the CUDA Graph captured for GPTQ algo using columns_per_graph={columns_per_graph}. Disabling CUDA Graph for the weight quantization of W={W.shape}. You can silence this warning with the environment variable `QUARK_DISABLE_CUDA_GRAPH=1`."
            )

    if not use_cuda_graphs or not graph_supports_problem_size:
        inputs["columns"] = columns

        Q, Losses, scale, zero_point = fasterquant_inner_eager(
            **inputs,  # type: ignore[arg-type]
            quantizers=quantizers,
            scales=scales,
            zero_points=zero_points,
            static_groups=static_groups,
        )
    else:
        perm_marker = str(perm.shape) if actorder else "None"  # type: ignore[union-attr]
        # In case we use multiple GPUs, we need to record one graph per GPU as the input
        # need to be static, and we better avoid device <-> device communication.
        graph_spec = (
            str(Hinv.device)
            + str(Hinv.shape)
            + str(Hinv.dtype)
            + str(W.shape)
            + str(W.dtype)
            + perm_marker
            + str(len(quantizers))
            + str(actorder)
            + str(group_size)
            + str(columns)
            + str(blocksize)
        )

        inputs["scales"] = scales
        inputs["zero_points"] = zero_points
        inputs["quantizer"] = quantizers[0]  # type: ignore[assignment]
        inputs["columns_start_idx"] = 0
        inputs["columns_per_graph"] = columns_per_graph

        for tensor in [Hinv, scales, zero_points]:
            if tensor is not None:
                assert tensor.device == device
        if actorder:
            assert perm.device == device  # type: ignore[union-attr]

        if graph_spec not in graphs:
            # See the comment below about `record_graph` for the reason to clone the inputs here.
            ref_inputs = {name: inp.clone() if isinstance(inp, torch.Tensor) else inp for name, inp in inputs.items()}

            logger.debug(f"recording graph with columns_per_graph={columns_per_graph}")
            subgraphs = record_graphs(inputs, columns=columns, device=W.device)

            graphs[graph_spec] = subgraphs, inputs
        else:
            ref_inputs = inputs

        # We always replay the graph, even in case we went through the `record_graph` step.
        # The reason is that the `record_graph` step has a warmup that modifies in-place
        # the inputs.
        subgraphs, graph_inputs = graphs[graph_spec]

        for name, val in ref_inputs.items():
            if isinstance(val, torch.Tensor):
                if name != "Hinv":
                    assert val.is_contiguous()
                    assert graph_inputs[name].is_contiguous()
                assert graph_inputs[name].device == val.device

                graph_inputs[name].copy_(val)
            elif name == "columns_start_idx":
                pass
            elif not isinstance(val, ScaledFakeQuantize):
                assert graph_inputs[name] == val

        Q = replay_fasterquant_inner_graphs(subgraphs, graph_inputs)

        Losses = None

        scale = None
        zero_point = None

    return Q, Losses, scale, zero_point


def fasterquant_inner_eager(
    Hinv: torch.Tensor,
    W: torch.Tensor,
    Q: torch.Tensor,
    perm: torch.Tensor | None,
    quantizers: list[ScaledFakeQuantize],
    scales: torch.Tensor | None,
    zero_points: torch.Tensor | None,
    actorder: bool,
    group_size: int,
    columns: int,
    blocksize: int,
    static_groups: bool,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
    Losses = torch.zeros_like(W)
    Q1 = torch.zeros_like(W[..., :blocksize])
    Err1 = torch.zeros_like(W[..., :blocksize])
    Losses1 = torch.zeros_like(W[..., :blocksize])

    scale: list[torch.Tensor] = []
    zero: list[torch.Tensor] = []
    now_idx = 1

    num_blocks = (columns + blocksize - 1) // blocksize
    for i1 in tqdm(range(0, columns, blocksize), desc="GPTQ quantizing columns", total=num_blocks):
        i2 = min(i1 + blocksize, columns)
        count = i2 - i1

        W1 = W[..., i1:i2]

        if i1 + blocksize > columns:
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Losses1 = torch.zeros_like(W1)

        Hinv1 = Hinv[:, i1:i2, i1:i2]

        for i in range(count):
            w = W1[..., i]
            d = Hinv1[:, i, i]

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

            q = quantizer.fake_quantize_with_qparams(w.reshape(-1, 1), scale=col_scale, zero_point=col_zero)
            q = q.reshape(w.shape)

            Q1[..., i] = q

            Losses1[..., i] = (w - q) ** 2 / d.unsqueeze(-1) ** 2

            err1 = (w - q) / d.unsqueeze(-1)
            W1[..., i:] -= err1.unsqueeze(-1).matmul(Hinv1[:, i, i:].unsqueeze(1))

            Err1[..., i] = err1

        Q[..., i1:i2] = Q1

        Losses[..., i1:i2] = Losses1 / 2

        W[..., i2:] -= Err1.matmul(Hinv[:, i1:i2, i2:])

    return Q, Losses, scale, zero


def gguf_encoder_weighted(dtype: Dtype, importance_weighting: bool | None, layer_name: str) -> bool:
    """Whether GPTQ weights the encoder of a GGUF layer by diag(H).

    Q4_0, Q4_1, Q5_0 and Q5_1 use whole-row statistics only when weighted, so GPTQ encodes them unweighted.
    """
    if dtype == Dtype.gguf_q2_0_imatrix:
        raise ValueError(
            f"GPTQ does not support {dtype.value} for layer '{layer_name}': its encoder uses whole-row statistics "
            "even without an importance matrix, so blockwise encoding cannot be replayed."
        )
    gguf_format = get_gguf_format(dtype.value.removeprefix("gguf_"))
    if importance_weighting is False and gguf_format.requires_importance:
        raise ValueError(
            f"Layer '{layer_name}' uses {dtype.value}, which needs an importance matrix: GPTQ gives it one, "
            "diag(H), unless `importance_weighting=False`."
        )
    if importance_weighting and gguf_format.importance_uses_row_statistics:
        raise ValueError(
            f"`importance_weighting=True` cannot weight {dtype.value} ('{layer_name}'), whose weighting uses "
            "statistics of the whole row; leave it unset."
        )
    return importance_weighting is not False and not gguf_format.importance_uses_row_statistics


class GPTQ(BaseHessianAlgorithm):
    def __init__(self, layer: nn.Module, layer_name: str | None = None) -> None:
        """Initialize GPTQ for a layer with optional diagnostic context."""
        super().__init__(layer)
        self.layer_name = layer_name

    def add_batch_quantized(
        self, inp: torch.Tensor, out: torch.Tensor, name: str, expert_idx: torch.Tensor | None = None
    ) -> None:
        assert self.H is not None
        if QUARK_GPTQ_DEBUG:
            self.inp1 = inp
            self.out1 = out
        if is_batched_moe_expert_ids(inp, expert_idx):
            self._add_batch_quantized_experts(inp, expert_idx)
            return
        if len(inp.shape) == 2:
            inp = inp.unsqueeze(0)
        tmp = inp.shape[0]
        if (
            isinstance(self.layer, nn.Linear)
            or "transformers.pytorch_utils.Conv1D" in str(self.layer.__class__)
            or expert_idx is not None
        ):
            if len(inp.shape) == 3:
                inp = inp.reshape((-1, inp.shape[-1]))
            inp = inp.t()
        if isinstance(self.layer, nn.Conv2d):
            assert not isinstance(self.layer.padding, str)
            unfold = nn.Unfold(
                self.layer.kernel_size,
                dilation=self.layer.dilation,
                padding=self.layer.padding,
                stride=self.layer.stride,
            )
            inp = unfold(inp)
            inp = inp.permute([1, 0, 2])
            inp = inp.flatten(1)
        idx = () if expert_idx is None else int(expert_idx)
        self.H[idx] *= self.nsamples[idx] / (self.nsamples[idx] + tmp)
        self.nsamples[idx] += tmp
        inp = torch.sqrt(2 / self.nsamples[idx]) * inp.float()
        self.H[idx] += inp.matmul(inp.t())

    def _add_batch_quantized_experts(self, inp: torch.Tensor, expert_ids: torch.Tensor) -> None:
        """``H[e] += (2/n_e) X_e X_e^T`` for every active expert, updating ``H`` in place.

        Matches the scalar-``expert_idx`` path operation for operation: ``tmp`` is 1 per
        expert per forward (batch dim after unsqueeze), not the token count, and the
        input is scaled by ``sqrt(2/n_e)`` before the Gram product. Tokens are sorted by
        expert once and each ``H[e]`` is updated through a view, so the extra memory is
        one reordered copy of ``inp`` plus one ``[T_e, K]`` slice, independent of the
        number of active experts and of how skewed the routing is.
        """
        assert self.H is not None
        unique, counts = torch.unique(expert_ids, sorted=True, return_counts=True)
        if unique.numel() == 0:
            return
        order = torch.argsort(expert_ids, stable=True)
        grouped = inp.index_select(0, order.to(device=inp.device))
        for e, x_e in zip(unique.tolist(), torch.split(grouped, counts.tolist()), strict=True):
            self.H[e] *= self.nsamples[e] / (self.nsamples[e] + 1)
            self.nsamples[e] += 1
            x_e = torch.sqrt(2 / self.nsamples[e]) * x_e.float()
            self.H[e].addmm_(x_e.t(), x_e)

    def add_batch_nonquantized(self, inp: torch.Tensor, out: torch.Tensor, name: str) -> None:
        raise ValueError("We don't need it for GPTQ")

    def quantize(
        self,
        blocksize: int,
        percdamp: float,
        group_size: int,
        actorder: bool,
        static_groups: bool,
        use_cuda_graphs: bool,
        graphs: dict[str, tuple[list[torch.cuda.CUDAGraph], dict[str, Any]]],
        importance_weighting: bool | None = None,
    ) -> None:
        assert self.H is not None

        per_group = group_size is not None and group_size > 0

        if get_device(self.layer) == META:  # get from cpu dict
            W = self.layer._hf_hook.weights_map["weight"].data.to(
                self.layer._hf_hook.execution_device
            )  # Need to be cleaned up.
        else:
            W = self.layer.weight.data.clone()
        orig_dtype = W.dtype
        if isinstance(self.layer, nn.Conv2d):
            W = W.flatten(1)
        if "transformers.pytorch_utils.Conv1D" in str(self.layer.__class__):
            W = W.t()
        W = W.float()

        tick = time.time()

        H = self.H
        del self.H

        batched = W.dim() == 3
        if not batched:
            W = W.unsqueeze(0)
            H = H.unsqueeze(0)

        # An expert no calibration token was routed to has an all-zero H, which would mark every column dead and zero
        # its whole weight. Identity H reduces GPTQ to round-to-nearest for it instead.
        cold = (self.nsamples.reshape(-1) == 0).to(H.device)
        if cold.any():
            eye = torch.eye(H.shape[-1], device=H.device, dtype=H.dtype)
            H[cold] = eye
            logger.warning(
                f"{int(cold.sum())} of {cold.numel()} experts received no calibration tokens; "
                "quantizing them with round-to-nearest instead of zeroing their weights."
            )

        H_diag = torch.diagonal(H, dim1=-2, dim2=-1)
        dead = H_diag == 0
        # diag(H) is the importance matrix (imatrix) of the layer input. Taken before the dead channels are set to 1, so
        # a channel that never sees an input keeps importance 0, as in llama.cpp.
        importance = H_diag.clone()
        H_diag[dead] = 1
        W.masked_fill_(dead.unsqueeze(1), 0)

        if (gguf_quantizer := gguf_weight_quantizer(self.layer)) is not None:
            # A GGUF block covers consecutive input channels, so `desc_act` is not applied.
            assert not batched and isinstance(self.layer, nn.Linear)
            weighted = gguf_encoder_weighted(gguf_quantizer.dtype, importance_weighting, self.layer_name)
            U = _compute_hinv_cholesky_factor(H, percdamp * torch.mean(H_diag, dim=-1), self.layer_name)[0]
            self._quantize_gguf(W[0], U, gguf_quantizer, orig_dtype, importance[0] if weighted else None)
            logger.info(f"duration: {(time.time() - tick)}")
            return

        quantizers, scale, zero = self._setup_quantizers(
            W,
            group_size,
            static_groups,
        )
        if importance_weighting and static_groups:
            if (reason := self.weighted_scales_skip_reason(group_size)) is None:
                self._weight_static_group_scales(W, importance[0], scale, zero)
            else:
                logger.warning(
                    f"`importance_weighting=True` keeps min/max group scales where {reason}.", allow_duplicate=False
                )
        W, H, perm, invperm = self._apply_activation_order(W, H, actorder)

        damp = percdamp * torch.mean(H_diag, dim=-1)
        H = _compute_hinv_cholesky_factor(H, damp, self.layer_name)

        # TODO: H is not contiguous here as `torch.linalg.cholesky` produces non-contiguous outputs. We might want to fix this in the future, but GPTQ algo somehow yields very slightly different outputs/losses when using contiguous `Hinv` vs non-contiguous `Hinv`. This would need further investigation.
        Hinv = H

        fasterquant_inner_kwargs = {
            "graphs": graphs,
            "Hinv": Hinv,
            "W": W,
            "perm": perm,
            "quantizers": quantizers,
            "actorder": actorder,
            "group_size": group_size,
            "columns": self.columns,
            "blocksize": blocksize,
            "static_groups": static_groups,
            "use_cuda_graphs": use_cuda_graphs,
        }

        if per_group and not static_groups:
            Q, Losses, scale, zero = fasterquant_inner(  # type: ignore[assignment]
                **fasterquant_inner_kwargs, scales=None, zero_points=None
            )
        else:
            if per_group:
                scales = torch.cat([s.view(-1, 1) for s in scale], dim=1)
                zero_points = torch.cat([z.view(-1, 1) for z in zero], dim=1)
            else:
                scales = scale[0]
                zero_points = zero[0]

            Q, Losses, _, _ = fasterquant_inner(**fasterquant_inner_kwargs, scales=scales, zero_points=zero_points)

        if torch.cuda.is_available():
            torch.cuda.synchronize(Q.device)

        logger.info(f"duration: {(time.time() - tick)}")

        if QUARK_DISABLE_CUDA_GRAPH:
            logger.info(f"avg loss: {torch.sum(Losses).item() / self.nsamples}")  # type: ignore[arg-type]

        if static_groups and actorder and perm is not None and invperm is not None:
            idx = invperm.unsqueeze(1).expand(-1, Q.shape[1], -1)
            Q = torch.gather(Q, dim=2, index=idx)

        if "transformers.pytorch_utils.Conv1D" in str(self.layer.__class__):
            Q = Q.t()

        self._set_weight(Q, orig_dtype)
        self._update_layer_quantizer(scale, zero, group_size)

    def weighted_scales_skip_reason(self, group_size: int | None) -> str | None:
        """Why ``importance_weighting=True`` cannot choose this layer's group scales, or ``None`` if it can."""
        if group_size is None or group_size <= 0:
            return "the weight is not quantized per group"
        if self.layer.weight.dim() == 3:
            return "the experts are fused into one weight"
        if self.columns % group_size:
            return f"the {self.columns} input channels are not a multiple of the group size {group_size}"
        if not weighted_search_supports(self.original_qspec.dtype, group_size):
            return f"the weight is {self.original_qspec.dtype.value}: the search covers int2, int4 and int8 only"
        return None

    def _weight_static_group_scales(
        self, W: torch.Tensor, importance: torch.Tensor, scale: list[torch.Tensor], zero: list[torch.Tensor]
    ) -> None:
        """Choose the static group scales with the importance-weighted search of ``imatrix_apply``
        (:class:`PerGroupWeightedObserver`) instead of min/max, at integer zero points as GPTQ stores them."""
        qspec = dataclasses.replace(self.original_qspec, zero_point_type=ZeroPointType.int32)
        observer = PerGroupWeightedObserver(qspec, W.device)
        observer.importance = importance
        observer(W[0])
        group_scale, group_zero = observer.calculate_qparams(observer.min_val, observer.max_val)
        for k in range(len(scale)):
            scale[k] = group_scale[:, k].reshape(scale[k].shape).to(scale[k].dtype)
            zero[k] = group_zero[:, k].reshape(zero[k].shape).to(zero[k].dtype)

    def _quantize_gguf(
        self,
        W: torch.Tensor,
        U: torch.Tensor,
        quantizer: NonScaledFakeQuantize,
        orig_dtype: torch.dtype,
        importance: torch.Tensor | None,
    ) -> None:
        """GPTQ one GGUF block of input channels at a time: each block of ``W`` (rows, columns) is encoded, weighted by
        ``importance`` unless it is ``None``, and its error goes to the later columns through ``U``, the upper Cholesky
        factor of ``H^-1``, as GPTQ does for one column.

        GGUF encoding is not idempotent, so the weights that were encoded are kept in ``_gptq_gguf_weight``, and
        :meth:`GptqProcessor._finish_layer` restores them once the layer's outputs are computed with the decoded blocks.
        """
        assert isinstance(quantizer.observer, GgufObserver) and quantizer.group_size is not None
        block = quantizer.group_size
        # A weight dequantized from a pre-quantized source is released to a smaller dtype after GPTQ: kept in that dtype.
        prequantized = getattr(self.layer, "_gptq_dequantized_from_prequantized", False)
        store_dtype = DEQUANTIZED_WEIGHT_RELEASE_DTYPE if prequantized else orig_dtype
        Q = torch.empty_like(W)
        for i1 in range(0, self.columns, block):
            i2 = i1 + block
            Q1 = quantizer.fake_quantize(
                W[:, i1:i2].to(store_dtype), None if importance is None else importance[i1:i2]
            ).float()
            Q[:, i1:i2] = Q1
            if i2 < self.columns:
                Err1 = torch.linalg.solve_triangular(U[i1:i2, i1:i2], W[:, i1:i2] - Q1, upper=True, left=False)
                W[:, i2:] -= Err1.matmul(U[i1:i2, i2:])
        quantizer.observer.importance = importance
        self._set_weight(Q, orig_dtype)
        # Later blocks only update later columns, so W holds the weights that were encoded; on the CPU until the layer
        # is done, so that the device does not hold the layer's weights twice.
        self.layer.register_buffer("_gptq_gguf_weight", W.to(CPU, store_dtype), persistent=False)

    def free(self) -> None:
        self.H = None
        clear_memory()


class GptqProcessor(BaseHessianProcessor):
    def __init__(
        self,
        model: nn.Module,
        quant_algo_config: GPTQConfig,
        data_loader: DataLoader[torch.Tensor],
    ) -> None:
        # Read by `_check_layers`, which the base class calls before it caches the calibration inputs.
        self.importance_weighting = quant_algo_config.importance_weighting
        super().__init__(model, quant_algo_config, data_loader)
        self.damp_percent = quant_algo_config.damp_percent
        self._layer_names = {id(layer): name for name, layer in model.named_modules()}
        if self.use_cuda_graphs:
            logger.info("Using CUDA Graph for GPTQ column by column quantization.")

            # TODO: Remove when ROCm 7.2 support is dropped.
            # Workaround for segfaults: https://github.com/ROCm/rocm-systems/issues/5071
            # The patch https://github.com/ROCm/rocm-systems/pull/4066 is part of ROCm 7.14.
            if (
                torch.version.hip is not None
                and torch.version.hip.startswith("7.2")
                and os.environ.get("HSA_TOOLS_DISABLE_REGISTER", "0") == "0"
            ):
                logger.warning(
                    "GPTQ using ROCm 7.2 HIP Graph replay is known to have instabilities (segmentation faults, reference: https://github.com/ROCm/rocm-systems/issues/5071). In case of issues, please consider using `HSA_TOOLS_DISABLE_REGISTER=1` as a workaround, or consider updating to ROCm 7.14."
                )

        elif QUARK_DISABLE_CUDA_GRAPH:
            logger.info(
                f"CUDA Graph are not used for GPTQ column by column quantization as the environment variable QUARK_DISABLE_CUDA_GRAPH is {QUARK_DISABLE_CUDA_GRAPH}."
            )
        elif not self.static_groups:
            logger.info(
                "CUDA Graph are not used for GPTQ column by column quantization as `static_groups=False` is not supported in the CUDA Graph implementation."
            )
        elif not self._use_cuda:
            logger.info(
                "CUDA Graph are not used for GPTQ column by column quantization as the algorithm is running on CPU."
            )

    def _check_layers(self) -> None:
        """Reject the GGUF layers GPTQ cannot quantize before the calibration inputs are cached, with the layer name."""
        selected = {id(module) for _, module in self._selected_modules()}
        # Every GGUF layer, also outside the decoder layers: GPTQ gives an importance matrix only to those it selects.
        for layer_name, module in self.model.named_modules():
            if (quantizer := gguf_weight_quantizer(module)) is None:
                continue
            if id(module) in selected:
                gguf_encoder_weighted(quantizer.dtype, self.importance_weighting, layer_name)
            elif get_gguf_format(quantizer.dtype.value.removeprefix("gguf_")).requires_importance:
                raise ValueError(
                    f"Layer '{layer_name}' uses {quantizer.dtype.value}, which needs an importance matrix, but GPTQ "
                    f"gives one only to the layers of `{self.model_decoder_layers}` that `inside_layer_modules` "
                    "selects: select it, or give it another format through `layer_quant_config`."
                )

    def _finish_layer(self, layer: nn.Module) -> None:
        # The layer's GGUF linears computed with their decoded blocks while the next layer's inputs were computed. Give
        # them back the float weight their quantizer encodes into exactly those blocks (see `GPTQ._quantize_gguf`).
        for module in layer.modules():
            kept = getattr(module, "_gptq_gguf_weight", None)
            if kept is not None:
                delattr(module, "_gptq_gguf_weight")
                update_offload_parameter(module, "weight", kept)

    def _get_algorithm_instance(self, layer: nn.Module) -> GPTQ:
        self._dequantize_prequantized_weight_for_gptq(layer)
        return GPTQ(layer, self._layer_names.get(id(layer), layer.__class__.__name__))

    @staticmethod
    @torch.no_grad()
    def _dequantize_prequantized_weight_for_gptq(layer: nn.Module) -> None:
        """Temporarily dequantize a pre-quantized QuantLinear weight for GPTQ."""
        if dequantize_prequantized_quantlinear_weight(layer, marker_attr="_gptq_dequantized_from_prequantized"):
            logger.info("Dequantized pre-quantized QuantLinear weight to fp32 for GPTQ: %s", layer.__class__.__name__)

    @staticmethod
    @torch.no_grad()
    def _release_dequantized_prequantized_weight_for_gptq(layer: nn.Module) -> None:
        """Release temporary fp32 storage by casting the weight to bf16 after GPTQ."""
        if release_dequantized_quantlinear_weight(layer, marker_attr="_gptq_dequantized_from_prequantized"):
            logger.info(
                "Released GPTQ fp32 dequantized weight to bf16 after quantization: %s", layer.__class__.__name__
            )

    def _quantize_layer(self, algo_instance: GPTQ, layer: nn.Module, group_size: int) -> None:
        algo_instance.quantize(
            self.block_size,
            self.damp_percent,
            group_size,
            self.act_order,
            self.static_groups,
            self.use_cuda_graphs,
            self.graphs,
            self.importance_weighting,
        )
        self._release_dequantized_prequantized_weight_for_gptq(layer)

    def _collect_statistics(
        self,
        layer: nn.Module,
        grouped_inner_layers: dict[str, nn.Module],
        algo_instances: dict[str, GPTQ],
        layer_inputs: list[torch.Tensor],
        orig_layer_inputs: list[torch.Tensor],
        num_batches: int,
        current_layer_device: torch.device,
    ) -> None:
        def add_batch_quantized_hook(name: str) -> Callable[[nn.Module, tuple[torch.Tensor, ...], torch.Tensor], None]:
            def hook(module: nn.Module, input: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
                expert_idx = input[1] if len(input) > 1 else None  # TODO (jonahbernard): clarify this assumption holds
                algo_instances[name].add_batch_quantized(input[0].data, output.data, name, expert_idx)

            return hook

        hook_handles = []
        for name in grouped_inner_layers:
            hook = grouped_inner_layers[name].register_forward_hook(add_batch_quantized_hook(name))
            hook_handles.append(hook)

        with hessian_collect_forward_context(layer, grouped_inner_layers):
            block_forward(
                layer,
                self.module_kwargs,
                num_batches,
                current_layer_device,
                layer_inputs,
                [],
                cache_examples_on_gpu=True,
            )

        for hook in hook_handles:
            hook.remove()
