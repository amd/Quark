#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""GPTAQ and Qronos collect the statistics of the quantized path from activation-quantized inputs.

Quark disables all fake quantizers while an algorithm runs. The quantized path has to run with the dynamic input quantizers
enabled, so that the statistics (``H``, and ``ΔXXᵀ`` or ``G``) are built from what the weights see at inference, while the
full-precision path stays without activation quantization.
"""

from __future__ import annotations

import pytest
import torch

from quark.common.utils.testing_utils import skip_if_no_gpu
from quark.torch import LLMTemplate, ModelQuantizer
from quark.torch.algorithm import common as algorithm_common
from quark.torch.algorithm.gptaq.gptaq import Gptaq
from quark.torch.algorithm.qronos.qronos import Qronos

transformers = pytest.importorskip("transformers")

ALGORITHMS = {"gptaq": Gptaq, "qronos": Qronos}


def _statistics_inputs(algorithm: str, scheme: str) -> tuple[list[bool], list[bool]]:
    """Quantize a tiny Llama; return, for the quantized and the full-precision path, whether each statistics input is activation-quantized."""
    algo_class = ALGORITHMS[algorithm]
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = transformers.LlamaForCausalLM(config).to(torch.bfloat16).cuda().eval()
    calibration = [torch.randint(0, 128, (1, 16)).cuda() for _ in range(2)]
    quant_config = LLMTemplate.get("llama").get_config(scheme=scheme, algorithm=[algorithm], exclude_layers=["lm_head"])

    quantized_path: list[bool] = []
    full_precision_path: list[bool] = []
    original_quantized = algo_class.add_batch_quantized
    original_non_quantized = algo_class.add_batch_nonquantized

    def is_activation_quantized(algo: object, x: torch.Tensor) -> bool:
        input_quantizer = algo.layer._input_quantizer  # type: ignore[attr-defined]
        if input_quantizer is None:
            return False
        x = x.detach().reshape(-1, x.shape[-1])
        with torch.no_grad():
            # MXFP4 quantize-dequantize is idempotent: an activation-quantized tensor is a fixed point of it.
            return bool(
                torch.equal(input_quantizer.fake_quantize_func(x, **input_quantizer.fake_quantize_func_kwargs), x)
            )

    def spy_quantized(self: object, inp: torch.Tensor, *args: object, **kwargs: object) -> object:
        quantized_path.append(is_activation_quantized(self, inp))
        return original_quantized(self, inp, *args, **kwargs)  # type: ignore[arg-type]

    def spy_non_quantized(self: object, inp: torch.Tensor, *args: object, **kwargs: object) -> object:
        full_precision_path.append(is_activation_quantized(self, inp))
        return original_non_quantized(self, inp, *args, **kwargs)  # type: ignore[arg-type]

    algo_class.add_batch_quantized = spy_quantized  # type: ignore[method-assign]
    algo_class.add_batch_nonquantized = spy_non_quantized  # type: ignore[method-assign]
    try:
        quantized_model = ModelQuantizer(quant_config).quantize_model(model, calibration)
    finally:
        algo_class.add_batch_quantized = original_quantized  # type: ignore[method-assign]
        algo_class.add_batch_nonquantized = original_non_quantized  # type: ignore[method-assign]

    # The input quantizers are back to the state of an inference model once quantization is done.
    for name, module in quantized_model.named_modules():
        if name.endswith("_input_quantizer") and getattr(module, "is_dynamic", False):
            assert module.fake_quant_enabled
    return quantized_path, full_precision_path


@skip_if_no_gpu
@pytest.mark.parametrize("algorithm", ["gptaq", "qronos"])
def test_quantized_path_statistics_are_activation_quantized(algorithm: str) -> None:
    quantized_path, full_precision_path = _statistics_inputs(algorithm, "mxfp4")
    assert quantized_path
    assert all(quantized_path)
    assert full_precision_path
    assert not any(full_precision_path)


@skip_if_no_gpu
@pytest.mark.parametrize("algorithm", ["gptaq", "qronos"])
def test_weight_only_statistics_are_unchanged(algorithm: str) -> None:
    quantized_path, full_precision_path = _statistics_inputs(algorithm, "int4_wo_128")
    assert quantized_path
    assert not any(quantized_path)
    assert not any(full_precision_path)


def _propagation_forwards(algorithm: str) -> list[bool]:
    """Quantize a 2-layer tiny Llama; return whether the dynamic input quantizers are enabled in each propagation forward.

    The outputs of the quantized path of a layer are the inputs of the next one: ``apply()`` runs them in ``block_forward``
    calls of its own, one for the quantized path and, for algorithms with a full-precision path, one for the original path.
    """
    torch.manual_seed(0)
    config = transformers.LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = transformers.LlamaForCausalLM(config).to(torch.bfloat16).cuda().eval()
    calibration = [torch.randint(0, 128, (1, 16)).cuda() for _ in range(2)]
    quant_config = LLMTemplate.get("llama").get_config(
        scheme="mxfp4", algorithm=[algorithm], exclude_layers=["lm_head"]
    )

    states: list[bool] = []
    original_block_forward = algorithm_common.block_forward

    def spy(layer: torch.nn.Module, *args: object, **kwargs: object) -> object:
        quantizers = [
            m
            for name, m in layer.named_modules()
            if name.endswith("_input_quantizer") and getattr(m, "is_dynamic", False)
        ]
        assert quantizers
        enabled = {bool(m.fake_quant_enabled) for m in quantizers}
        assert len(enabled) == 1
        states.append(enabled.pop())
        return original_block_forward(layer, *args, **kwargs)  # type: ignore[arg-type]

    algorithm_common.block_forward = spy  # type: ignore[assignment]
    try:
        ModelQuantizer(quant_config).quantize_model(model, calibration)
    finally:
        algorithm_common.block_forward = original_block_forward  # type: ignore[assignment]
    return states


@skip_if_no_gpu
@pytest.mark.parametrize("algorithm", ["gptaq", "qronos"])
def test_quantized_path_outputs_carry_the_activation_quantization(algorithm: str) -> None:
    # Per layer: the quantized-path propagation runs with the input quantizers on, the original-path one with them off.
    assert _propagation_forwards(algorithm) == [True, False, True, False]


@skip_if_no_gpu
def test_gptq_propagation_is_unchanged() -> None:
    assert _propagation_forwards("gptq") == [False, False]


def _batched_experts_with_mxfp4_inputs(num_experts: int = 3) -> torch.nn.Module:
    from quark.torch.quantization import QLayerConfig
    from quark.torch.quantization.nn.modules.quantize_fused_experts import QuantBatchedExpertLinear

    template = LLMTemplate.get("llama").get_config(scheme="mxfp4", exclude_layers=["lm_head"])
    layer_config = template.global_quant_config
    device = torch.device("cuda")
    layer = QuantBatchedExpertLinear(
        num_experts, 64, 64, device, QLayerConfig(weight=layer_config.weight, input_tensors=layer_config.input_tensors)
    ).to(device)
    return layer


@skip_if_no_gpu
def test_batched_experts_statistics_are_activation_quantized() -> None:
    """Per-expert input quantizers of a batched experts module apply to both hook call kinds (one expert, per-row ids)."""
    torch.manual_seed(0)
    layer = _batched_experts_with_mxfp4_inputs()
    quantizers = list(layer._input_quantizers)
    assert layer._input_quantizer is None and quantizers

    x = torch.randn(12, 64, device="cuda")
    ids = torch.arange(12, device="cuda") % 3

    # The quantizers are off, as while an algorithm runs; the context enables the per-expert ones.
    for q in quantizers:
        q.disable_fake_quant()
    with algorithm_common.dynamic_input_fake_quant(layer):
        assert all(q.fake_quant_enabled for q in quantizers)
        expected = layer._apply_input_quantizers(x, ids)
    assert not any(q.fake_quant_enabled for q in quantizers)
    assert not torch.equal(expected, x)

    # The statistics see what the weights see: per-row expert ids and one call per expert both quantize.
    for q in quantizers:
        q.enable_fake_quant()
    assert torch.equal(algorithm_common.quantize_statistics_input(layer, x, ids), expected)
    for e in range(3):
        assert torch.equal(
            algorithm_common.quantize_statistics_input(layer, x[ids == e], torch.tensor(e, device="cuda")),
            expected[ids == e],
        )
