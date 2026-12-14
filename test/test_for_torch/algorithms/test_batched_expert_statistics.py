#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import torch

from quark.torch.algorithm.gptaq.gptaq import Gptaq
from quark.torch.algorithm.gptq.gptq import GPTQ
from quark.torch.algorithm.qronos.qronos import Qronos
from quark.torch.quantization.config.config import QLayerConfig, Uint4PerChannelSpec
from quark.torch.quantization.nn.modules.quantize_fused_experts import QuantBatchedExpertLinear


def _make_layer(num_experts: int, rows: int, columns: int) -> QuantBatchedExpertLinear:
    weight_spec = Uint4PerChannelSpec(
        ch_axis=0,
        symmetric=False,
        scale_type="float",
        is_dynamic=False,
    ).to_quantization_spec()
    config = QLayerConfig(weight=weight_spec)
    return QuantBatchedExpertLinear(
        num_experts,
        rows,
        columns,
        torch.device("cpu"),
        config,
        dtype=torch.float32,
    )


def _ragged_inputs(num_experts: int, columns: int) -> tuple[list[list[torch.Tensor]], list[list[torch.Tensor]]]:
    generator = torch.Generator().manual_seed(17)
    token_counts = ((2, 7), (5, 3), (4, 9))
    quantized_inputs = [
        [torch.randn(token_count, columns, generator=generator) for token_count in token_counts[expert]]
        for expert in range(num_experts)
    ]
    original_inputs = [
        [batch + 0.05 * torch.randn(batch.shape, generator=generator) for batch in expert_batches]
        for expert_batches in quantized_inputs
    ]
    return quantized_inputs, original_inputs


def _main_hessian(expert_batches: list[torch.Tensor], factor: float) -> torch.Tensor:
    return factor * sum(batch.t() @ batch for batch in expert_batches) / len(expert_batches)


def test_batched_gptq_ragged_statistics_match_main_per_expert() -> None:
    num_experts, rows, columns = 3, 4, 8
    quantized_inputs, _ = _ragged_inputs(num_experts, columns)
    gptq = GPTQ(_make_layer(num_experts, rows, columns))

    for expert, expert_batches in enumerate(quantized_inputs):
        for batch in expert_batches:
            gptq.add_batch_quantized(batch, torch.empty(batch.shape[0], rows), "weight", torch.tensor(expert))

    assert gptq.H is not None
    torch.testing.assert_close(gptq.nsamples, torch.full((num_experts,), 2.0, dtype=torch.float64))
    for expert, expert_batches in enumerate(quantized_inputs):
        torch.testing.assert_close(gptq.H[expert], _main_hessian(expert_batches, factor=2.0))


def test_batched_gptaq_ragged_statistics_match_main_per_expert() -> None:
    num_experts, rows, columns = 3, 4, 8
    quantized_inputs, original_inputs = _ragged_inputs(num_experts, columns)
    gptaq = Gptaq(_make_layer(num_experts, rows, columns))

    for expert, (quantized_batches, original_batches) in enumerate(zip(quantized_inputs, original_inputs, strict=True)):
        for quantized_batch, original_batch in zip(quantized_batches, original_batches, strict=True):
            output = torch.empty(quantized_batch.shape[0], rows)
            expert_idx = torch.tensor(expert)
            gptaq.add_batch_quantized(quantized_batch, output, "weight", expert_idx)
            gptaq.add_batch_nonquantized(original_batch, output, "weight", expert_idx)

    assert gptaq.H is not None
    assert gptaq.delta_X_Xt is not None
    torch.testing.assert_close(gptaq.nsamples, torch.full((num_experts,), 2.0, dtype=torch.float64))
    for expert, (quantized_batches, original_batches) in enumerate(zip(quantized_inputs, original_inputs, strict=True)):
        torch.testing.assert_close(gptaq.H[expert], _main_hessian(quantized_batches, factor=2.0))
        expected_delta = (
            2.0
            * sum(
                (original_batch - quantized_batch).t() @ quantized_batch
                for quantized_batch, original_batch in zip(quantized_batches, original_batches, strict=True)
            )
            / len(quantized_batches)
        )
        torch.testing.assert_close(gptaq.delta_X_Xt[expert], expected_delta)


def test_batched_qronos_ragged_statistics_match_main_per_expert() -> None:
    num_experts, rows, columns = 3, 4, 8
    quantized_inputs, original_inputs = _ragged_inputs(num_experts, columns)
    qronos = Qronos(_make_layer(num_experts, rows, columns))

    for expert, (quantized_batches, original_batches) in enumerate(zip(quantized_inputs, original_inputs, strict=True)):
        for quantized_batch, original_batch in zip(quantized_batches, original_batches, strict=True):
            output = torch.empty(quantized_batch.shape[0], rows)
            expert_idx = torch.tensor(expert)
            qronos.add_batch_quantized(quantized_batch, output, "weight", expert_idx)
            qronos.add_batch_nonquantized(original_batch, output, "weight", expert_idx)

    assert qronos.H is not None
    assert qronos.G is not None
    torch.testing.assert_close(qronos.nsamples, torch.full((num_experts,), 2.0, dtype=torch.float64))
    for expert, (quantized_batches, original_batches) in enumerate(zip(quantized_inputs, original_inputs, strict=True)):
        torch.testing.assert_close(qronos.H[expert], _main_hessian(quantized_batches, factor=1.0))
        expected_g = sum(
            original_batch.t() @ quantized_batch
            for quantized_batch, original_batch in zip(quantized_batches, original_batches, strict=True)
        ) / len(quantized_batches)
        torch.testing.assert_close(qronos.G[expert], expected_g)
