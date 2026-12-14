#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import copy
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from quark.common.utils.import_utils import is_accelerate_available, is_transformers_version_higher_or_equal
from quark.common.utils.testing_utils import skip_if_no_gpu, slow_test, torch_device
from quark.torch import ModelQuantizer
from quark.torch.algorithm.common import (
    BaseHessianAlgorithm,
    get_column_quantizer,
    hessian_collect_forward_context,
    iter_expert_token_groups,
)
from quark.torch.algorithm.gptq.gptq import GPTQ
from quark.torch.quantization.config.config import (
    GPTQConfig,
    OCP_MXFP4Spec,
    QConfig,
    QLayerConfig,
    Uint4PerChannelSpec,
    Uint4PerTensorSpec,
    Uint8PerTensorSpec,
)
from quark.torch.quantization.config.type import QSchemeType
from quark.torch.quantization.model_transformation import _assert_no_fused_expert_subtarget
from quark.torch.quantization.nn.modules.quantize_fused_experts import (
    _FUSED_EXPERT_ATTRS,
    QuantBatchedExpertLinear,
    QuantFusedExperts,
    skip_fused_experts_compute,
)
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase

if is_accelerate_available():
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module


def _uint4_per_channel_spec():
    return Uint4PerChannelSpec(ch_axis=0, symmetric=False, scale_type="float", is_dynamic=False).to_quantization_spec()


def _uint4_per_tensor_spec():
    return Uint4PerTensorSpec(symmetric=False, scale_type="float", is_dynamic=False).to_quantization_spec()


def _uint8_per_tensor_dynamic_spec():
    return Uint8PerTensorSpec(symmetric=False, scale_type="float", is_dynamic=True).to_quantization_spec()


# The fused block computes gate and up in one wider GEMM and accumulates the routed sum in
# float32, where the unfused path uses two GEMMs and accumulates in the activation dtype.
# Both differences land at dtype epsilon relative to the output; a routing, gate/up split or
# per-expert scale bug would instead be O(1) relative.
_ROUTED_OUTPUT_RTOL = {torch.float32: 1e-6, torch.float16: 5e-3, torch.bfloat16: 4e-2}
_TINY_DEEPSEEK_V4_MODEL = "tiny-random/deepseek-v4-bf16"
_TINY_DEEPSEEK_V4_REVISION = "5fd2a9847381726eddd44124bce01201d7ad2e6b"

requires_quark_experts = pytest.mark.skipif(
    not is_transformers_version_higher_or_equal("5.0.0"),
    reason="QuantFusedExperts.to_quark_experts() needs QuarkExperts, which requires transformers>=5.0",
)


def _fused_experts_with_routing(
    quant_config: QLayerConfig,
    dtype: torch.dtype,
    top_k: int,
    num_tokens: int = 64,
    E: int = 8,
    hidden: int = 64,
    inter: int = 128,
    seed: int = 0,
):
    """A populated fused MoE block plus one batch of routed inputs for it."""
    generator = torch.Generator().manual_seed(seed)
    fused = QuantFusedExperts(
        E, hidden, inter, torch.device("cpu"), quant_config, dtype=dtype, act_fn=nn.functional.silu, bias=False
    )
    fused.gate_up_proj.weight.data.copy_(torch.randn(E, 2 * inter, hidden, generator=generator).to(dtype))
    fused.down_proj.weight.data.copy_(torch.randn(E, hidden, inter, generator=generator).to(dtype))

    hidden_states = torch.randn(num_tokens, hidden, generator=generator).to(dtype)
    top_k_index = torch.stack([torch.randperm(E, generator=generator)[:top_k] for _ in range(num_tokens)])
    weights = torch.rand(num_tokens, top_k, generator=generator)
    return fused, hidden_states, top_k_index, (weights / weights.sum(-1, keepdim=True)).to(dtype)


@requires_quark_experts
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("top_k", [1, 4])
@pytest.mark.parametrize("quantizers", ["weight_only", "weight_and_activations"])
def test_fused_forward_matches_the_unfused_experts_it_splits_into(dtype, top_k, quantizers):
    # The point of the fused path is to be a faster spelling of the unfused one, so its
    # routed output has to agree with the per-expert modules it splits into.
    weight = _uint4_per_channel_spec()
    if quantizers == "weight_only":
        config = QLayerConfig(weight=weight)
    else:
        act = _uint8_per_tensor_dynamic_spec()
        config = QLayerConfig(input_tensors=act, output_tensors=act, weight=weight)

    fused, hidden_states, top_k_index, top_k_weights = _fused_experts_with_routing(config, dtype, top_k)

    # Run fused first so the weight observers populate the scales that the split children copy.
    fused_out = fused(hidden_states, top_k_index, top_k_weights)
    unfused_out = fused.to_quark_experts()(hidden_states, top_k_index, top_k_weights)

    assert fused_out.shape == hidden_states.shape
    assert fused_out.dtype == hidden_states.dtype
    tolerance = _ROUTED_OUTPUT_RTOL[dtype] * unfused_out.float().abs().max()
    assert (fused_out.float() - unfused_out.float()).abs().max() <= tolerance


@pytest.mark.parametrize("weight_spec", [_uint4_per_channel_spec, _uint4_per_tensor_spec])
def test_batched_expert_linear_forward_uses_the_requested_experts_slice(weight_spec):
    # A wrong index or a mis-broadcast per-expert scale would silently quantize each expert
    # against another expert's weights.
    E, out, in_features = 4, 8, 6
    generator = torch.Generator().manual_seed(0)
    lin = QuantBatchedExpertLinear(
        E, out, in_features, torch.device("cpu"), QLayerConfig(weight=weight_spec()), dtype=torch.float32
    )
    lin.weight.data.copy_(torch.randn(E, out, in_features, generator=generator))
    x = torch.randn(3, in_features, generator=generator)

    quantized = lin.get_quant_weight(lin.weight)

    for expert in range(E):
        expected = nn.functional.linear(x, quantized[expert])
        assert torch.equal(lin(x, torch.tensor(expert)), expected)


@requires_quark_experts
def test_to_quark_experts_splits_fused_weights_per_expert():
    E, hidden, inter = 3, 8, 4
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    fe = QuantFusedExperts(
        E, hidden, inter, torch.device("cpu"), cfg, dtype=torch.float32, act_fn=nn.functional.silu, bias=False
    )
    fe.gate_up_proj.weight.data.copy_(torch.randn(E, 2 * inter, hidden))
    fe.down_proj.weight.data.copy_(torch.randn(E, hidden, inter))
    # Populate per-expert weight scales the way the GPTQ apply loop would.
    fe.gate_up_proj.get_quant_weight(fe.gate_up_proj.weight)
    fe.down_proj.get_quant_weight(fe.down_proj.weight)

    experts = fe.to_quark_experts()

    assert type(experts).__name__ == "QuarkExperts"
    assert experts.num_experts == E
    assert experts.has_gate is True
    assert experts.is_transposed is False
    assert experts._custom_apply_gate is None

    gate_up = fe.gate_up_proj.weight.data
    for e in range(E):
        expert = getattr(experts, str(e))
        # gate_up_proj is [gate | up] stacked on the output dim; the split must land on the right expert and half.
        assert torch.equal(expert.gate_proj.weight.data, gate_up[e][:inter])
        assert torch.equal(expert.up_proj.weight.data, gate_up[e][inter:])
        assert torch.equal(expert.down_proj.weight.data, fe.down_proj.weight.data[e])


@pytest.mark.parametrize(
    "pattern",
    [
        "model.layers.0.mlp.experts.3.gate_proj",
        "model.layers.0.mlp.experts.gate_up_proj",
        "*.experts.*.gate_proj",
        "*.experts.*.down_proj",
        "*.mlp.experts.*",
    ],
)
def test_assert_no_fused_expert_subtarget_rejects_expert_and_subproj_targets(pattern: str):
    with pytest.raises(NotImplementedError, match="fused"):
        _assert_no_fused_expert_subtarget([pattern], "model.layers.0.mlp.experts", "weight")


def test_assert_no_fused_expert_subtarget_allows_whole_block_and_other_blocks():
    block = "model.layers.0.mlp.experts"
    # Whole-block target, a different layer's expert, and an unrelated module must all pass untouched.
    _assert_no_fused_expert_subtarget(
        ["*.experts", "model.layers.9.mlp.experts.3.gate_proj", "model.layers.0.self_attn.q_proj"],
        block,
        "weight",
    )


def test_get_column_quantizer_static_groups_gathers_precomputed_scale_for_column():
    E, rows, cols, group_size = 2, 3, 8, 4
    n_groups = cols // group_size
    # Static scales are stored folded to [E*rows, n_groups], as the GPTQ caller passes them.
    scales = torch.arange(E * rows * n_groups, dtype=torch.float32).reshape(E * rows, n_groups)
    zeros = torch.zeros(E * rows, n_groups)
    quantizer = FakeQuantizeBase.get_fake_quantize(_uint4_per_channel_spec(), torch.device("cpu"))

    col = 5  # falls in group 1
    _, col_scale, col_zero, now_idx = get_column_quantizer(
        group_size, True, False, None, torch.randn(E, rows, cols), scales, zeros, [quantizer], col, 1, [], []
    )

    expected = scales.view(E, rows, n_groups)[..., col // group_size].reshape(-1)
    assert torch.equal(col_scale, expected)
    assert col_scale.shape == (E * rows,)
    assert now_idx == 1  # static path never advances the running group index


def test_get_column_quantizer_dynamic_groups_observes_once_per_group_and_appends_scale():
    E, rows, cols, group_size = 1, 4, 8, 4
    quantizer = FakeQuantizeBase.get_fake_quantize(_uint4_per_channel_spec(), torch.device("cpu"))
    W = torch.randn(E, rows, cols)
    scale: list[torch.Tensor] = []
    zero: list[torch.Tensor] = []

    now_idx = 1
    per_col_scale = []
    for col in range(cols):
        _, col_scale, _, now_idx = get_column_quantizer(
            group_size, False, False, None, W, None, None, [quantizer], col, now_idx, scale, zero
        )
        per_col_scale.append(col_scale.clone())

    # Two groups of width 4 -> exactly two observe/append events, and now_idx bumps once per group boundary crossed.
    assert len(scale) == cols // group_size
    assert now_idx == 3
    # A fresh observation happens at each group start; the scale is constant within a group.
    assert torch.equal(per_col_scale[0], per_col_scale[3])
    assert torch.equal(per_col_scale[4], per_col_scale[7])
    assert not torch.equal(per_col_scale[0], per_col_scale[4])


def test_get_column_quantizer_actorder_uses_permuted_column_for_group_lookup():
    E, rows, cols, group_size = 2, 3, 8, 4
    n_groups = cols // group_size
    # Folded [E*rows, n_groups] layout, matching the GPTQ caller.
    scales = torch.arange(E * rows * n_groups, dtype=torch.float32).reshape(E * rows, n_groups)
    zeros = torch.zeros(E * rows, n_groups)
    scales_3d = scales.view(E, rows, n_groups)
    quantizer = FakeQuantizeBase.get_fake_quantize(_uint4_per_channel_spec(), torch.device("cpu"))
    # Expert 1's permutation is reversed, so the same physical column maps to a different group than expert 0.
    perm = torch.stack([torch.arange(cols), torch.arange(cols).flip(0)])

    col = 1
    _, col_scale, _, _ = get_column_quantizer(
        group_size, True, True, perm, torch.randn(E, rows, cols), scales, zeros, [quantizer], col, 1, [], []
    )

    got = col_scale.view(E, rows)
    assert torch.equal(got[0], scales_3d[0, :, perm[0, col] // group_size])
    assert torch.equal(got[1], scales_3d[1, :, perm[1, col] // group_size])


def test_per_tensor_weight_qspec_is_rewritten_to_per_expert_channel():
    E, out, in_features = 3, 8, 5
    cfg = QLayerConfig(weight=_uint4_per_tensor_spec())
    lin = QuantBatchedExpertLinear(
        E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32, num_sub_projections=2, bias=True
    )

    # A per-tensor request must be rewritten to per-channel so each expert gets its own scale.
    assert lin._weight_qspec.qscheme == QSchemeType.per_channel
    assert lin._weight_quantizer._per_expert_tensor is True
    assert lin._weight_quantizer._num_sub_projections == 2
    assert lin.bias.shape == (E, out)


def test_get_quant_weight_per_tensor_gives_one_scale_per_expert_subprojection():
    E, out, in_features, n_sub = 3, 8, 5, 2
    cfg = QLayerConfig(weight=_uint4_per_tensor_spec())
    lin = QuantBatchedExpertLinear(
        E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32, num_sub_projections=n_sub
    )
    lin.weight.data.copy_(torch.randn(E, out, in_features))

    q = lin.get_quant_weight(lin.weight)

    assert q.shape == (E, out, in_features)
    # One observed scale per (expert, sub-projection), broadcast back over the output rows.
    q_ = lin._weight_quantizer
    assert q_.scale.numel() == E * out
    sub_out = out // n_sub
    scale_blocks = q_.scale.reshape(E * n_sub, sub_out)
    assert torch.equal(scale_blocks, scale_blocks[:, :1].expand_as(scale_blocks))
    # A per-tensor block must round to a single quantization step, not a per-row grid.
    assert not torch.equal(q, lin.weight)


def test_to_quant_linears_per_tensor_splits_into_scalar_scaled_children():
    E, out, in_features, n_sub = 3, 8, 5, 2
    cfg = QLayerConfig(weight=_uint4_per_tensor_spec())
    lin = QuantBatchedExpertLinear(
        E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32, num_sub_projections=n_sub
    )
    lin.weight.data.copy_(torch.randn(E, out, in_features))
    lin.get_quant_weight(lin.weight)

    children = lin.to_quant_linears(child_names=["gate_proj", "up_proj"])

    sub_out = out // n_sub
    assert len(children) == E * n_sub
    for e in range(E):
        for s in range(n_sub):
            child = children[e * n_sub + s]
            assert child._weight_qspec.qscheme == QSchemeType.per_tensor
            assert child._weight_quantizer.scale.numel() == 1
            assert torch.equal(child.weight.data, lin.weight.data[e][s * sub_out : (s + 1) * sub_out])


def test_from_float_rejects_gpt_oss_experts():
    E, hidden, inter = 2, 6, 3
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())

    class GptOssExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.randn(E, 2 * inter, hidden)
            self.down_proj = torch.randn(E, hidden, inter)
            self.act_fn = nn.functional.silu

    with pytest.raises(NotImplementedError, match="gpt_oss"):
        QuantFusedExperts.from_float(GptOssExperts(), cfg)


def test_from_float_rejects_transposed_experts():
    E, hidden, inter = 2, 6, 3
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())

    class OpenAIPrivacyFilterExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.is_transposed = True
            self.gate_up_proj = torch.randn(E, hidden, 2 * inter)
            self.down_proj = torch.randn(E, inter, hidden)
            self.limit = 7.0
            self.alpha = 1.702

        def _apply_gate(self, gate_up):
            gate, up = gate_up.chunk(2, dim=-1)
            return gate.clamp(max=self.limit) * up

    with pytest.raises(NotImplementedError, match="transposed"):
        QuantFusedExperts.from_float(OpenAIPrivacyFilterExperts(), cfg)


def test_from_float_requires_act_fn_without_custom_gate():
    E, hidden, inter = 2, 6, 3
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())

    class NoGateExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.randn(E, 2 * inter, hidden)
            self.down_proj = torch.randn(E, hidden, inter)

    module = NoGateExperts()
    with pytest.raises(RuntimeError, match="act_fn"):
        QuantFusedExperts.from_float(module, cfg)
    assert hasattr(module, "gate_up_proj")


@requires_quark_experts
def test_transformers_custom_gate_semantics_survive_fused_and_split_conversion():
    E, hidden, inter = 3, 8, 5
    limit = 0.25
    generator = torch.Generator().manual_seed(0)

    class CustomGateExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(3 * torch.randn(E, 2 * inter, hidden, generator=generator))
            self.down_proj = nn.Parameter(torch.randn(E, hidden, inter, generator=generator))
            self.act_fn = nn.functional.silu
            self.limit = limit
            self.alpha = 1.7

        def _apply_gate(self, gate_up):
            gate, up = gate_up.chunk(2, dim=-1)
            gate = gate.clamp(max=self.limit)
            up = up.clamp(min=-self.limit, max=self.limit)
            return gate * torch.sigmoid(gate * self.alpha) * (up + 1)

        def forward(self, hidden_states, top_k_index, top_k_weights):
            out = torch.zeros_like(hidden_states)
            expert_mask = nn.functional.one_hot(top_k_index, num_classes=E).permute(2, 1, 0)
            for expert_idx in range(E):
                top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
                gate_up = nn.functional.linear(hidden_states[token_idx], self.gate_up_proj[expert_idx])
                current = self._apply_gate(gate_up)
                current = nn.functional.linear(current, self.down_proj[expert_idx])
                out.index_add_(0, token_idx, current * top_k_weights[token_idx, top_k_pos, None])
            return out

    hidden_states = torch.randn(16, hidden, generator=generator)
    top_k_index = torch.stack([torch.randperm(E, generator=generator)[:2] for _ in range(16)])
    top_k_weights = torch.rand(16, 2, generator=generator)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)

    source = CustomGateExperts()
    with torch.no_grad():
        expected = source(hidden_states, top_k_index, top_k_weights)
    source_ref = weakref.ref(source)
    fused = QuantFusedExperts.from_float(source, QLayerConfig(weight=_uint4_per_channel_spec()))
    fused.gate_up_proj._weight_quantizer.enable_fake_quant(False)
    fused.down_proj._weight_quantizer.enable_fake_quant(False)
    del source
    gc.collect()

    assert fused._custom_apply_gate is not None
    source_shell = source_ref()
    assert source_shell is fused._custom_apply_gate.__self__
    assert fused._custom_apply_gate.__func__ is CustomGateExperts._apply_gate
    assert source_shell.limit == limit
    assert source_shell.alpha == 1.7
    assert not hasattr(source_shell, "gate_up_proj")
    assert not hasattr(source_shell, "down_proj")
    fused_output = fused(hidden_states, top_k_index, top_k_weights)
    torch.testing.assert_close(fused_output, expected)

    split = fused.to_quark_experts()
    assert split._custom_apply_gate is fused._custom_apply_gate
    fused_ref = weakref.ref(fused)
    del fused
    gc.collect()
    assert fused_ref() is None
    torch.testing.assert_close(split(hidden_states, top_k_index, top_k_weights), expected)


def _routed_expert_forward(module, hidden_states, top_k_index, top_k_weights):
    num_experts = module.gate_up_proj.shape[0]
    out = torch.zeros_like(hidden_states)
    expert_mask = nn.functional.one_hot(top_k_index, num_classes=num_experts).permute(2, 1, 0)
    for expert_idx in range(num_experts):
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        gate_up = nn.functional.linear(hidden_states[token_idx], module.gate_up_proj[expert_idx])
        current = module._apply_gate(gate_up)
        current = nn.functional.linear(current, module.down_proj[expert_idx])
        out.index_add_(0, token_idx, current * top_k_weights[token_idx, top_k_pos, None])
    return out


@requires_quark_experts
def test_decorator_default_apply_gate_stays_on_the_builtin_path():
    from transformers.integrations.moe import _default_apply_gate as hf_default_apply_gate

    from quark.torch.utils.llm.module_replacement.quark_experts import QuarkExperts

    E, hidden, inter = 3, 8, 5
    generator = torch.Generator().manual_seed(0)
    gate_up = torch.randn(E, 2 * inter, hidden, generator=generator)
    down = torch.randn(E, hidden, inter, generator=generator)

    class DefaultGateExperts(nn.Module):
        # Same assignment `@use_experts_implementation` makes for Qwen3 / Gemma4 / MiniMax.
        _apply_gate = hf_default_apply_gate

        def __init__(self, gate_up_weight, down_weight):
            super().__init__()
            self.num_experts = E
            self.gate_up_proj = nn.Parameter(gate_up_weight)
            self.down_proj = nn.Parameter(down_weight)
            self.act_fn = nn.functional.silu

    hidden_states = torch.randn(16, hidden, generator=generator)
    top_k_index = torch.stack([torch.randperm(E, generator=generator)[:2] for _ in range(16)])
    top_k_weights = torch.rand(16, 2, generator=generator)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)

    source = DefaultGateExperts(gate_up.clone(), down.clone())
    with torch.no_grad():
        expected = _routed_expert_forward(source, hidden_states, top_k_index, top_k_weights)

    unfused = QuarkExperts(DefaultGateExperts(gate_up.clone(), down.clone()))
    assert unfused._custom_apply_gate is None
    torch.testing.assert_close(unfused(hidden_states, top_k_index, top_k_weights), expected)

    fused = QuantFusedExperts.from_float(source, QLayerConfig(weight=_uint4_per_channel_spec()))
    fused.gate_up_proj._weight_quantizer.enable_fake_quant(False)
    fused.down_proj._weight_quantizer.enable_fake_quant(False)
    assert fused._custom_apply_gate is None
    assert fused.act_fn is nn.functional.silu
    torch.testing.assert_close(fused(hidden_states, top_k_index, top_k_weights), expected)

    split = fused.to_quark_experts()
    assert split._custom_apply_gate is None
    torch.testing.assert_close(split(hidden_states, top_k_index, top_k_weights), expected)


@requires_quark_experts
def test_custom_gate_without_act_fn_survives_fused_and_split_conversion():
    from quark.torch.utils.llm.module_replacement.quark_experts import QuarkExperts

    E, hidden, inter = 3, 8, 5
    limit = 0.5
    alpha = 1.7
    generator = torch.Generator().manual_seed(1)
    gate_up = torch.randn(E, 2 * inter, hidden, generator=generator)
    down = torch.randn(E, hidden, inter, generator=generator)

    class MiniMaxLikeExperts(nn.Module):
        """Concatenated gate/up with a clamp + sigmoid SwiGLU and no ``act_fn``, like MiniMax-M3-VL."""

        def __init__(self, gate_up_weight, down_weight):
            super().__init__()
            self.num_experts = E
            self.gate_up_proj = nn.Parameter(gate_up_weight)
            self.down_proj = nn.Parameter(down_weight)
            self.swiglu_limit = limit
            self.swiglu_alpha = alpha

        def _apply_gate(self, gate_up_out):
            gate, up = gate_up_out.chunk(2, dim=-1)
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
            return (up + 1.0) * (gate * torch.sigmoid(gate * self.swiglu_alpha))

    hidden_states = torch.randn(16, hidden, generator=generator)
    top_k_index = torch.stack([torch.randperm(E, generator=generator)[:2] for _ in range(16)])
    top_k_weights = torch.rand(16, 2, generator=generator)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)

    source = MiniMaxLikeExperts(gate_up.clone(), down.clone())
    with torch.no_grad():
        expected = _routed_expert_forward(source, hidden_states, top_k_index, top_k_weights)

    unfused = QuarkExperts(MiniMaxLikeExperts(gate_up.clone(), down.clone()))
    assert unfused.act_fn is None
    assert unfused._custom_apply_gate is not None
    assert unfused._custom_apply_gate.__func__ is MiniMaxLikeExperts._apply_gate
    torch.testing.assert_close(unfused(hidden_states, top_k_index, top_k_weights), expected)

    fused = QuantFusedExperts.from_float(source, QLayerConfig(weight=_uint4_per_channel_spec()))
    fused.gate_up_proj._weight_quantizer.enable_fake_quant(False)
    fused.down_proj._weight_quantizer.enable_fake_quant(False)
    assert fused.act_fn is None
    assert fused._custom_apply_gate is not None
    assert fused._custom_apply_gate.__func__ is MiniMaxLikeExperts._apply_gate
    assert fused._custom_apply_gate.__self__.swiglu_limit == limit
    torch.testing.assert_close(fused(hidden_states, top_k_index, top_k_weights), expected)

    split = fused.to_quark_experts()
    assert split._custom_apply_gate is fused._custom_apply_gate
    torch.testing.assert_close(split(hidden_states, top_k_index, top_k_weights), expected)


@requires_quark_experts
def test_post_expert_norm_survives_fused_and_split_conversion():
    E, hidden, inter = 3, 8, 5
    generator = torch.Generator().manual_seed(2)
    gate_up = torch.randn(E, 2 * inter, hidden, generator=generator)
    down = torch.randn(E, hidden, inter, generator=generator)

    class PostNormExperts(nn.Module):
        """Normalizes each expert output before the routing weight, like MuseSpark (transformers >= 5.21)."""

        def __init__(self, gate_up_weight, down_weight):
            super().__init__()
            self.num_experts = E
            self.gate_up_proj = nn.Parameter(gate_up_weight)
            self.down_proj = nn.Parameter(down_weight)
            self.act_fn = nn.functional.silu
            self.post_expert_norm = nn.RMSNorm(hidden)
            with torch.no_grad():
                self.post_expert_norm.weight.copy_(torch.rand(hidden, generator=generator) + 0.5)

    hidden_states = torch.randn(16, hidden, generator=generator)
    top_k_index = torch.stack([torch.randperm(E, generator=generator)[:2] for _ in range(16)])
    top_k_weights = torch.rand(16, 2, generator=generator)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)

    source = PostNormExperts(gate_up.clone(), down.clone())
    expected = torch.zeros_like(hidden_states)
    with torch.no_grad():
        expert_mask = nn.functional.one_hot(top_k_index, num_classes=E).permute(2, 1, 0)
        for expert_idx in range(E):
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            gate, up = nn.functional.linear(hidden_states[token_idx], gate_up[expert_idx]).chunk(2, dim=-1)
            current = nn.functional.linear(nn.functional.silu(gate) * up, down[expert_idx])
            current = source.post_expert_norm(current)
            expected.index_add_(0, token_idx, current * top_k_weights[token_idx, top_k_pos, None])

    fused = QuantFusedExperts.from_float(source, QLayerConfig(weight=_uint4_per_channel_spec()))
    fused.gate_up_proj._weight_quantizer.enable_fake_quant(False)
    fused.down_proj._weight_quantizer.enable_fake_quant(False)
    assert fused.post_expert_norm is source.post_expert_norm
    with torch.no_grad():
        torch.testing.assert_close(fused(hidden_states, top_k_index, top_k_weights), expected)

        split = fused.to_quark_experts()
        assert split.post_expert_norm is source.post_expert_norm
        torch.testing.assert_close(split(hidden_states, top_k_index, top_k_weights), expected)


@slow_test
def test_tiny_deepseek_v4_real_experts_match_fused_and_split_conversion():
    if not is_transformers_version_higher_or_equal("5.8.0"):
        pytest.skip("DeepSeek V4 requires transformers 5.8 or newer.")

    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        _TINY_DEEPSEEK_V4_MODEL,
        revision=_TINY_DEEPSEEK_V4_REVISION,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    ).eval()
    source = model.model.layers[0].mlp.experts
    generator = torch.Generator().manual_seed(0)
    hidden_states = torch.randn(12, source.gate_up_proj.shape[-1], dtype=torch.bfloat16, generator=generator)
    top_k_index = torch.stack(
        [torch.randperm(source.num_experts, generator=generator)[:6] for _ in range(hidden_states.shape[0])]
    )
    top_k_weights = torch.rand(hidden_states.shape[0], 6, dtype=torch.bfloat16, generator=generator)
    top_k_weights /= top_k_weights.sum(dim=-1, keepdim=True)

    with torch.no_grad():
        expected = source(hidden_states, top_k_index, top_k_weights)

    fused = QuantFusedExperts.from_float(source, QLayerConfig(weight=_uint4_per_channel_spec()))
    fused.gate_up_proj._weight_quantizer.enable_fake_quant(False)
    fused.down_proj._weight_quantizer.enable_fake_quant(False)

    with torch.no_grad():
        fused_output = fused(hidden_states, top_k_index, top_k_weights)
        split = fused.to_quark_experts()
        split_output = split(hidden_states, top_k_index, top_k_weights)

    torch.testing.assert_close(fused_output, expected, rtol=4e-2, atol=1e-2)
    torch.testing.assert_close(split_output, expected, rtol=4e-2, atol=1e-2)


@slow_test
@skip_if_no_gpu
def test_tiny_deepseek_v4_fused_gptq_end_to_end():
    if not is_transformers_version_higher_or_equal("5.8.0"):
        pytest.skip("DeepSeek V4 requires transformers 5.8 or newer.")

    from transformers import AutoModelForCausalLM

    device = torch_device
    model = (
        AutoModelForCausalLM.from_pretrained(
            _TINY_DEEPSEEK_V4_MODEL,
            revision=_TINY_DEEPSEEK_V4_REVISION,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        .to(device=device, dtype=torch.bfloat16)
        .eval()
    )
    input_ids = torch.tensor([[0, 1, 2, 3]], device=device)
    dataloader = DataLoader(input_ids)
    algo_config = GPTQConfig(
        block_size=8,
        inside_layer_modules=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        model_decoder_layers="model.layers",
    )
    quant_config = QConfig(
        global_quant_config=QLayerConfig(weight=_uint4_per_channel_spec()),
        algo_config=[algo_config],
    )

    quantized = ModelQuantizer(quant_config).quantize_model(model, dataloader)
    with torch.no_grad():
        output = quantized(input_ids, use_cache=False).logits

    assert not any(isinstance(module, QuantFusedExperts) for module in quantized.modules())
    assert sum(getattr(module, "_custom_apply_gate", None) is not None for module in quantized.modules()) == 7
    assert output.shape == (1, 4, quantized.config.vocab_size)
    assert torch.isfinite(output).all()


@slow_test
@skip_if_no_gpu
def test_tiny_minimax_m3_vl_fused_gptq_end_to_end(monkeypatch):
    modeling = pytest.importorskip("transformers.models.minimax_m3_vl.modeling_minimax_m3_vl")
    configuration = pytest.importorskip("transformers.models.minimax_m3_vl.configuration_minimax_m3_vl")

    torch.manual_seed(0)
    text_config = configuration.MiniMaxM3VLTextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        rotary_dim=8,
        num_experts_per_tok=2,
        num_local_experts=4,
        dense_intermediate_size=64,
        shared_intermediate_size=32,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    vision_config = configuration.MiniMaxM3VLVisionConfig(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2
    )
    config = configuration.MiniMaxM3VLConfig(
        text_config=text_config,
        vision_config=vision_config,
        image_token_index=126,
        video_token_index=127,
        projector_hidden_size=64,
    )
    device = torch_device
    model = modeling.MiniMaxM3SparseForConditionalGeneration(config).to(device=device, dtype=torch.bfloat16).eval()
    source_experts = [module for module in model.modules() if isinstance(module, modeling.MiniMaxM3VLExperts)]
    assert len(source_experts) == 2
    assert not any(hasattr(module, "act_fn") for module in source_experts)

    fused_conversions = []
    original_from_float = QuantFusedExperts.from_float.__func__

    def recording_from_float(cls, module, config, down_proj_config=None):
        fused = original_from_float(cls, module, config, down_proj_config)
        fused_conversions.append(fused)
        return fused

    monkeypatch.setattr(QuantFusedExperts, "from_float", classmethod(recording_from_float))

    input_ids = torch.tensor([[3, 4, 5, 6, 7, 8]], device=device)
    algo_config = GPTQConfig(
        block_size=8,
        inside_layer_modules=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        model_decoder_layers="model.language_model.layers",
    )
    quant_config = QConfig(
        global_quant_config=QLayerConfig(weight=_uint4_per_channel_spec()),
        algo_config=[algo_config],
    )

    quantized = ModelQuantizer(quant_config).quantize_model(model, DataLoader(input_ids))
    with torch.no_grad():
        output = quantized(input_ids, use_cache=False).logits

    assert len(fused_conversions) == 2
    assert all(fused.act_fn is None for fused in fused_conversions)
    assert all(
        fused._custom_apply_gate.__func__ is modeling.MiniMaxM3VLExperts._apply_gate for fused in fused_conversions
    )
    assert not any(isinstance(module, QuantFusedExperts) for module in quantized.modules())
    assert sum(getattr(module, "_custom_apply_gate", None) is not None for module in quantized.modules()) == 2
    assert output.shape == (1, 6, config.text_config.vocab_size)
    assert torch.isfinite(output).all()


def test_from_float_rejects_experts_without_gate_up_projection():
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())

    class NemotronHExperts(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = torch.randn(2, 6, 3)
            self.act_fn = nn.functional.silu

    with pytest.raises(NotImplementedError, match=r"NemotronHExperts.*gate_up_proj"):
        QuantFusedExperts.from_float(NemotronHExperts(), cfg)


def test_from_float_copies_materialized_weights():
    E, hidden, inter = 2, 6, 3
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())

    class Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.randn(E, 2 * inter, hidden)
            self.down_proj = torch.randn(E, hidden, inter)
            self.gate_up_proj_bias = torch.randn(E, 2 * inter)
            self.down_proj_bias = torch.randn(E, hidden)
            self.act_fn = nn.functional.silu

    module = Experts()
    gate_up = module.gate_up_proj.clone()
    down = module.down_proj.clone()
    gate_up_bias = module.gate_up_proj_bias.clone()
    down_bias = module.down_proj_bias.clone()
    fe = QuantFusedExperts.from_float(module, cfg)

    assert fe.num_experts == E
    assert fe.intermediate_dim == inter
    assert fe.hidden_dim == hidden
    assert fe.act_fn is module.act_fn
    assert torch.equal(fe.gate_up_proj.weight.data, gate_up)
    assert torch.equal(fe.down_proj.weight.data, down)
    assert torch.equal(fe.gate_up_proj.bias.data, gate_up_bias)
    assert torch.equal(fe.down_proj.bias.data, down_bias)
    assert not any(hasattr(module, name) for name in _FUSED_EXPERT_ATTRS)


def test_setup_quantizers_per_expert_tensor_expands_scale_over_rows():
    E, out, in_features, n_sub = 3, 8, 5, 2
    cfg = QLayerConfig(weight=_uint4_per_tensor_spec())
    lin = QuantBatchedExpertLinear(
        E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32, num_sub_projections=n_sub
    )
    lin.weight.data.copy_(torch.randn(E, out, in_features))

    algo = BaseHessianAlgorithm(lin)
    _, scale, zero = algo._setup_quantizers(lin.weight.data.float(), group_size=0, static_groups=False)

    # Per-channel scheme -> a single quantizer whose scale/zero were repeat_interleaved to E*out.
    assert len(scale) == 1
    assert scale[0].numel() == E * out
    assert zero[0].numel() == E * out
    sub_out = out // n_sub
    scale_blocks = scale[0].reshape(E * n_sub, sub_out)
    assert torch.equal(scale_blocks, scale_blocks[:, :1].expand_as(scale_blocks))


@requires_quark_experts
def test_offloaded_fused_experts_from_float_and_split():
    pytest.importorskip("accelerate")
    from accelerate.hooks import AlignDevicesHook
    from accelerate.utils import OffloadedWeightsLoader, PrefixedDataset

    E, hidden, inter = 2, 6, 3
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    gate_up = torch.randn(E, 2 * inter, hidden)
    down = torch.randn(E, hidden, inter)
    gate_up_bias = torch.randn(E, 2 * inter)
    down_bias = torch.randn(E, hidden)

    dataset = OffloadedWeightsLoader(
        state_dict={
            "experts.gate_up_proj": gate_up,
            "experts.down_proj": down,
            "experts.gate_up_proj_bias": gate_up_bias,
            "experts.down_proj_bias": down_bias,
        }
    )

    class DeepseekV4Experts(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = nn.Parameter(gate_up.clone().to("meta"))
            self.down_proj = nn.Parameter(down.clone().to("meta"))
            self.gate_up_proj_bias = nn.Parameter(gate_up_bias.clone().to("meta"))
            self.down_proj_bias = nn.Parameter(down_bias.clone().to("meta"))
            self.act_fn = nn.functional.silu
            self.limit = 0.5

        def _apply_gate(self, gate_up):
            gate, up = gate_up.chunk(2, dim=-1)
            return self.act_fn(gate.clamp(max=self.limit)) * up.clamp(min=-self.limit, max=self.limit)

    module = DeepseekV4Experts()
    module._hf_hook = AlignDevicesHook(
        execution_device=torch.device("cpu"), offload=True, weights_map=PrefixedDataset(dataset, "experts.")
    )

    fe = QuantFusedExperts.from_float(module, cfg)

    # Weights/biases stay on meta; the fused tensors are re-keyed under each projection's own prefix.
    assert fe.gate_up_proj.weight.is_meta
    assert fe.gate_up_proj.bias is not None
    assert dataset.state_dict["experts.gate_up_proj.weight"].shape == (E, 2 * inter, hidden)
    assert dataset.state_dict["experts.down_proj.weight"].shape == (E, hidden, inter)
    assert torch.equal(dataset.state_dict["experts.gate_up_proj.bias"], gate_up_bias)
    assert "experts.gate_up_proj_bias" not in dataset.state_dict

    # Emulate the post-apply quantizer state (real per-row scales the GPTQ loop would have produced).
    for proj, out in ((fe.gate_up_proj, 2 * inter), (fe.down_proj, hidden)):
        q = proj._weight_quantizer
        q.scale = torch.ones(E * out)
        q.zero_point = torch.zeros(E * out)
        q.frozen_params = False

    experts = fe.to_quark_experts()

    # Per-expert weight and bias slices must be written back to the offload dataset (not kept in
    # RAM), the parent fused keys removed, and each child must carry its own offload hook.
    assert fe._custom_apply_gate is not None
    assert fe._custom_apply_gate.__self__.limit == 0.5
    assert not hasattr(fe._custom_apply_gate.__self__, "_hf_hook")
    assert not hasattr(fe._custom_apply_gate.__self__, "gate_up_proj")
    assert not hasattr(fe._custom_apply_gate.__self__, "down_proj")
    assert experts._custom_apply_gate is fe._custom_apply_gate
    assert "experts.gate_up_proj.weight" not in dataset.state_dict
    assert "experts.gate_up_proj.bias" not in dataset.state_dict
    assert torch.equal(dataset.state_dict["experts.0.gate_proj.weight"], gate_up[0][:inter])
    assert torch.equal(dataset.state_dict["experts.0.up_proj.weight"], gate_up[0][inter:])
    assert torch.equal(dataset.state_dict["experts.1.down_proj.weight"], down[1])
    assert torch.equal(dataset.state_dict["experts.0.gate_proj.bias"], gate_up_bias[0][:inter])
    assert torch.equal(dataset.state_dict["experts.1.down_proj.bias"], down_bias[1])
    assert hasattr(getattr(experts, "0").gate_proj, "_hf_hook")


def test_get_quant_weight_frozen_and_fake_quant_disabled_return_input_unchanged():
    E, out, in_features = 3, 8, 5
    cfg = QLayerConfig(weight=_uint4_per_tensor_spec())

    frozen = QuantBatchedExpertLinear(E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32)
    frozen.weight.data.copy_(torch.randn(E, out, in_features))
    frozen._weight_quantizer.frozen_params = True
    assert frozen.get_quant_weight(frozen.weight) is frozen.weight

    disabled = QuantBatchedExpertLinear(E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32)
    disabled.weight.data.copy_(torch.randn(E, out, in_features))
    disabled._weight_quantizer.frozen_params = False
    disabled._weight_quantizer.enable_fake_quant(False)
    assert disabled.get_quant_weight(disabled.weight) is disabled.weight


def test_to_quant_linears_dynamic_weight_split_with_bias():
    E, out, in_features, n_sub = 3, 8, 5, 2
    dyn_spec = Uint4PerChannelSpec(
        ch_axis=0, symmetric=False, scale_type="float", is_dynamic=True
    ).to_quantization_spec()
    cfg = QLayerConfig(weight=dyn_spec)
    lin = QuantBatchedExpertLinear(
        E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32, num_sub_projections=n_sub, bias=True
    )
    lin.weight.data.copy_(torch.randn(E, out, in_features))
    lin.bias.data.copy_(torch.randn(E, out))

    children = lin.to_quant_linears(split_subprojections=True, child_names=["gate_proj", "up_proj"])

    sub_out = out // n_sub
    assert len(children) == E * n_sub
    for e in range(E):
        for s in range(n_sub):
            child = children[e * n_sub + s]
            # Dynamic weight quant carries no precomputed scale, and bias/weight slices must line up.
            assert child._weight_quantizer.is_dynamic is True
            assert child.bias is not None
            assert torch.equal(child.weight.data, lin.weight.data[e][s * sub_out : (s + 1) * sub_out])
            assert torch.equal(child.bias.data, lin.bias.data[e][s * sub_out : (s + 1) * sub_out])


def _forward_per_expert_grouped_reference(
    lin: QuantBatchedExpertLinear, x: torch.Tensor, expert_ids: torch.Tensor
) -> torch.Tensor:
    """Reference using ``forward(x[mask], expert_idx)`` grouped by expert (MoE routing shape)."""
    out_features = lin.out_features
    result = torch.empty(x.shape[0], out_features, dtype=x.dtype, device=x.device)
    for e in torch.unique(expert_ids, sorted=True):
        mask = expert_ids == e
        result[mask] = lin.forward(x[mask], e)
    return result


_GEMM_RTOL = 1e-5
_GEMM_ATOL = 1e-6
_MOE_FWD_ATOL = 2e-5


@pytest.mark.parametrize("n_sub", [1, 2])
@pytest.mark.parametrize("with_bias", [False, True])
def test_forward_batched_matches_per_expert_forward(n_sub: int, with_bias: bool):
    E, out, in_features = 8, 12, 7
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    generator = torch.Generator().manual_seed(0)
    lin = QuantBatchedExpertLinear(
        E,
        out,
        in_features,
        torch.device(torch_device),
        cfg,
        dtype=torch.float32,
        num_sub_projections=n_sub,
        bias=with_bias,
    )
    lin.weight.data.copy_(torch.randn(E, out, in_features, generator=generator))
    if with_bias:
        lin.bias.data.copy_(torch.randn(E, out, generator=generator))

    n_tokens = 64
    x = torch.randn(n_tokens, in_features, generator=generator).to(torch_device)
    expert_ids = torch.randint(0, E, (n_tokens,), generator=generator).to(torch_device)

    ref = _forward_per_expert_grouped_reference(lin, x, expert_ids)
    got = lin.forward_batched(x, expert_ids)
    assert torch.allclose(ref, got, rtol=_GEMM_RTOL, atol=_GEMM_ATOL)


@pytest.mark.parametrize("n_sub", [1, 2])
def test_forward_batched_matches_per_expert_with_fake_quant(n_sub: int):
    E, out, in_features = 4, 8, 5
    cfg = QLayerConfig(weight=_uint4_per_tensor_spec())
    generator = torch.Generator().manual_seed(1)
    lin = QuantBatchedExpertLinear(
        E, out, in_features, torch.device(torch_device), cfg, dtype=torch.float32, num_sub_projections=n_sub
    )
    lin.weight.data.copy_(torch.randn(E, out, in_features, generator=generator))
    lin.get_quant_weight(lin.weight)

    x = torch.randn(32, in_features, generator=generator).to(torch_device)
    expert_ids = torch.randint(0, E, (32,), generator=generator).to(torch_device)

    ref = _forward_per_expert_grouped_reference(lin, x, expert_ids)
    got = lin.forward_batched(x, expert_ids)
    assert torch.allclose(ref, got, rtol=_GEMM_RTOL, atol=_GEMM_ATOL)


def test_forward_batched_with_io_quantizers_matches_per_expert():
    E, out, in_features, n_sub = 4, 8, 5, 2
    io = Uint8PerTensorSpec(symmetric=False, scale_type="float", is_dynamic=True).to_quantization_spec()
    cfg = QLayerConfig(input_tensors=io, output_tensors=io, weight=_uint4_per_channel_spec())
    generator = torch.Generator().manual_seed(2)
    lin = QuantBatchedExpertLinear(
        E, out, in_features, torch.device(torch_device), cfg, dtype=torch.float32, num_sub_projections=n_sub
    )
    lin.weight.data.copy_(torch.randn(E, out, in_features, generator=generator))
    lin.get_quant_weight(lin.weight)

    x = torch.randn(24, in_features, generator=generator).to(torch_device)
    expert_ids = torch.randint(0, E, (24,), generator=generator).to(torch_device)

    ref = _forward_per_expert_grouped_reference(lin, x, expert_ids)
    got = lin.forward_batched(x, expert_ids)
    assert torch.allclose(ref, got, rtol=_GEMM_RTOL, atol=_GEMM_ATOL)


def test_forward_batched_rejects_shape_mismatch():
    E, out, in_features = 2, 4, 3
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    lin = QuantBatchedExpertLinear(E, out, in_features, torch.device(torch_device), cfg, dtype=torch.float32)
    x = torch.randn(5, in_features, device=torch_device)
    with pytest.raises(ValueError, match="expert_ids"):
        lin.forward_batched(x, torch.tensor([0, 1], device=torch_device))


def test_forward_batched_fake_quant_only_active_experts():
    E, out, in_features = 8, 6, 5
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    lin = QuantBatchedExpertLinear(E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32)
    lin.weight.data.copy_(torch.randn(E, out, in_features))
    lin.get_quant_weight(lin.weight)
    lin._weight_quantizer.enable_observer(False)

    seen_rows: list[int] = []
    orig = lin._weight_quantizer.fake_quantize_with_qparams

    def _spy(X, scale, zero_point):
        seen_rows.append(int(X.shape[0]))
        return orig(X, scale=scale, zero_point=zero_point)

    lin._weight_quantizer.fake_quantize_with_qparams = _spy  # type: ignore[method-assign]

    x = torch.randn(16, in_features)
    expert_ids = torch.tensor([1, 1, 4, 4, 4, 1, 7, 7, 1, 4, 7, 1, 4, 7, 1, 4])
    unique = int(torch.unique(expert_ids).numel())
    got = lin.forward_batched(x, expert_ids)
    ref = _forward_per_expert_grouped_reference(lin, x, expert_ids)

    assert unique * out in seen_rows
    assert E * out not in seen_rows
    assert torch.allclose(ref, got, rtol=_GEMM_RTOL, atol=_GEMM_ATOL)


def test_get_quant_weight_unique_experts_matches_full_index():
    E, out, in_features = 6, 8, 5
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    lin = QuantBatchedExpertLinear(E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32)
    lin.weight.data.copy_(torch.randn(E, out, in_features))
    lin.get_quant_weight(lin.weight)
    lin._weight_quantizer.enable_observer(False)

    unique = torch.tensor([0, 2, 5])
    got = lin._get_quant_weight_unique_experts(unique)
    ref = lin.get_quant_weight(lin.weight)[unique]
    assert torch.allclose(got, ref, rtol=_GEMM_RTOL, atol=_GEMM_ATOL)


def test_observer_only_unique_experts_updates_scale_from_the_full_weight():
    """Observer on and fake quant off still observes every expert.

    Returning the raw active rows used to skip the observer, so scale stayed at
    its initial value. The full ``get_quant_weight`` path observes all experts and,
    with fake quant disabled, returns the original weight.
    """
    E, out, in_features = 4, 8, 5
    cfg = QLayerConfig(weight=_uint4_per_tensor_spec())
    generator = torch.Generator().manual_seed(0)
    weight = torch.randn(E, out, in_features, generator=generator)

    def make_linear() -> QuantBatchedExpertLinear:
        module = QuantBatchedExpertLinear(E, out, in_features, torch.device(torch_device), cfg, dtype=torch.float32)
        module.weight.data.copy_(weight)
        module._weight_quantizer.enable_fake_quant(False)
        module._weight_quantizer.enable_observer(True)
        return module

    lin = make_linear()
    scale_before = lin._weight_quantizer.scale.detach().clone()
    unique = torch.tensor([1, 3], device=torch_device)
    got = lin._get_quant_weight_unique_experts(unique)

    ref = make_linear()
    expected = ref.get_quant_weight(ref.weight)[unique]

    assert scale_before.numel() == 1
    assert lin._weight_quantizer.scale.numel() == E * out
    torch.testing.assert_close(lin._weight_quantizer.scale, ref._weight_quantizer.scale)
    torch.testing.assert_close(lin._weight_quantizer.zero_point, ref._weight_quantizer.zero_point)
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(got, lin.weight.data[unique])


def test_batched_linear_groups_tokens_without_repeating_expert_weights(monkeypatch):
    E, out, in_features = 8, 6, 5
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    lin = QuantBatchedExpertLinear(E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32)
    lin.weight.data.copy_(torch.randn(E, out, in_features))
    lin._weight_quantizer.enable_fake_quant(False)

    x = torch.randn(16, in_features)
    expert_ids = torch.tensor([1, 1, 4, 4, 4, 1, 7, 7, 1, 4, 7, 1, 4, 7, 1, 4])
    unique = torch.unique(expert_ids)
    seen: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    orig_bmm = torch.bmm

    def _spy_bmm(a, b):
        seen.append((tuple(a.shape), tuple(b.shape)))
        return orig_bmm(a, b)

    monkeypatch.setattr(torch, "bmm", _spy_bmm)
    got = lin.forward_batched(x, expert_ids)
    ref = _forward_per_expert_grouped_reference(lin, x, expert_ids)

    assert seen == [((len(unique), 6, in_features), (len(unique), in_features, out))]
    assert torch.allclose(ref, got, rtol=_GEMM_RTOL, atol=_GEMM_ATOL)


def test_forward_batched_mxfp4_fake_quant_only_active_experts():
    E, out, in_features = 8, 32, 32
    cfg = QLayerConfig(weight=OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec())
    lin = QuantBatchedExpertLinear(E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32)
    lin.weight.data.copy_(torch.randn(E, out, in_features))
    lin.get_quant_weight(lin.weight)
    lin._weight_quantizer.enable_observer(False)

    seen_rows: list[int] = []
    orig = lin._weight_quantizer.fake_quantize_with_qparams

    def _spy(X, scale, zero_point):
        seen_rows.append(int(X.shape[0]))
        return orig(X, scale=scale, zero_point=zero_point)

    lin._weight_quantizer.fake_quantize_with_qparams = _spy  # type: ignore[method-assign]

    x = torch.randn(12, in_features)
    expert_ids = torch.tensor([0, 0, 3, 3, 3, 0, 5, 5, 0, 3, 5, 0])
    unique = int(torch.unique(expert_ids).numel())
    got = lin.forward_batched(x, expert_ids)
    ref = _forward_per_expert_grouped_reference(lin, x, expert_ids)

    assert unique * out in seen_rows
    assert E * out not in seen_rows
    assert torch.allclose(ref, got, rtol=1e-4, atol=1e-4)


def test_split_copies_input_and_output_quantizers_to_children():
    E, out, in_features, n_sub = 2, 8, 5, 2
    io = Uint8PerTensorSpec(symmetric=False, scale_type="float", is_dynamic=True).to_quantization_spec()
    cfg = QLayerConfig(input_tensors=io, output_tensors=io, weight=_uint4_per_channel_spec())
    lin = QuantBatchedExpertLinear(
        E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32, num_sub_projections=n_sub
    )
    lin.weight.data.copy_(torch.randn(E, out, in_features))
    lin.get_quant_weight(lin.weight)
    assert len(lin._input_quantizers) == E
    assert len(lin._output_quantizers) == E * n_sub

    children = lin.to_quant_linears(split_subprojections=True, child_names=["gate_proj", "up_proj"])

    # Each split child inherits its expert's input quantizer and its per-sub-projection output quantizer.
    assert len(children) == E * n_sub
    for child in children:
        assert child._input_quantizer is not None
        assert child._output_quantizer is not None


def _quant_fused_experts_forward_per_expert_loop(
    fe: QuantFusedExperts,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Pre-#6214 per-expert loop reference for ``QuantFusedExperts.forward``."""
    num_tokens = hidden_states.shape[0]
    hidden_dim = hidden_states.shape[-1]
    final_hidden_states = torch.zeros(
        num_tokens, top_k_index.shape[-1], hidden_dim, dtype=torch.float32, device=hidden_states.device
    )
    with torch.no_grad():
        expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=fe.num_experts + 1)
        expert_mask = expert_mask[..., : fe.num_experts]
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
    for expert_idx in expert_hit:
        expert_idx = expert_idx[0]
        top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
        current_state = hidden_states[token_idx]
        gate, up = fe.gate_up_proj(current_state, expert_idx).chunk(2, dim=-1)
        current_hidden_states = fe.act_fn(gate) * up
        current_hidden_states = fe.down_proj(current_hidden_states, expert_idx)
        current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
        final_hidden_states[token_idx, top_k_pos] = current_hidden_states.float()
    return final_hidden_states.sum(dim=1).to(hidden_states.dtype)


def test_quant_fused_experts_forward_matches_per_expert_loop():
    E, hidden, inter, num_tokens, top_k = 8, 16, 6, 32, 2
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    fe = QuantFusedExperts(
        E, hidden, inter, torch.device("cpu"), cfg, dtype=torch.float32, act_fn=nn.functional.silu, bias=False
    )
    fe.gate_up_proj.weight.data.copy_(torch.randn(E, 2 * inter, hidden))
    fe.down_proj.weight.data.copy_(torch.randn(E, hidden, inter))

    torch.manual_seed(7)
    hidden_states = torch.randn(num_tokens, hidden)
    top_k_index = torch.randint(0, E, (num_tokens, top_k))
    top_k_weights = torch.rand(num_tokens, top_k)

    ref = _quant_fused_experts_forward_per_expert_loop(copy.deepcopy(fe), hidden_states, top_k_index, top_k_weights)
    got = fe(hidden_states, top_k_index, top_k_weights)
    assert torch.allclose(ref, got, rtol=_GEMM_RTOL, atol=_MOE_FWD_ATOL)


def test_quant_fused_experts_forward_batched_fires_hooks_per_expert():
    E, hidden, inter, num_tokens, top_k = 4, 8, 4, 16, 2
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    fe = QuantFusedExperts(
        E, hidden, inter, torch.device("cpu"), cfg, dtype=torch.float32, act_fn=nn.functional.silu, bias=False
    )
    fe.gate_up_proj.weight.data.copy_(torch.randn(E, 2 * inter, hidden))
    fe.down_proj.weight.data.copy_(torch.randn(E, hidden, inter))

    torch.manual_seed(8)
    hidden_states = torch.randn(num_tokens, hidden)
    top_k_index = torch.randint(0, E, (num_tokens, top_k))
    top_k_weights = torch.rand(num_tokens, top_k)

    seen: dict[str, set[int]] = {"gate_up_proj": set(), "down_proj": set()}

    def make_hook(name: str):
        def hook(_module: nn.Module, input: tuple[torch.Tensor, ...], _output: torch.Tensor) -> None:
            assert len(input) == 2
            seen[name].update(int(e) for e in input[1].reshape(-1).unique().tolist())

        return hook

    gate_handle = fe.gate_up_proj.register_forward_hook(make_hook("gate_up_proj"))
    down_handle = fe.down_proj.register_forward_hook(make_hook("down_proj"))
    try:
        fe(hidden_states, top_k_index, top_k_weights)
    finally:
        gate_handle.remove()
        down_handle.remove()

    with torch.no_grad():
        expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=E + 1)[..., :E].permute(2, 1, 0)
        expected = set(torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).flatten().tolist())

    assert seen["gate_up_proj"] == expected
    assert seen["down_proj"] == expected


def test_gptq_add_batch_quantized_experts_matches_per_expert_scalar_path():
    """Grouped ``bmm`` Hessian must match the historic per-expert ``tmp=1`` updates."""
    E, out_f, in_f = 6, 8, 5
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    lin = QuantBatchedExpertLinear(E, out_f, in_f, torch.device("cpu"), cfg, dtype=torch.float32, bias=False)
    lin.weight.data.copy_(torch.randn(E, out_f, in_f))

    torch.manual_seed(11)
    batches = []
    for _ in range(2):
        n = 24
        x = torch.randn(n, in_f)
        ids = torch.randint(0, E, (n,))
        y = torch.randn(n, out_f)
        batches.append((x, y, ids))

    grouped = GPTQ(lin)
    scalar = GPTQ(copy.deepcopy(lin))
    dummy_out_name = "experts.down_proj"
    for x, y, ids in batches:
        grouped.add_batch_quantized(x, y, dummy_out_name, ids)
        for e in ids.unique().tolist():
            mask = ids == int(e)
            scalar.add_batch_quantized(x[mask], y[mask], dummy_out_name, ids.new_tensor(int(e)))

    assert torch.equal(grouped.nsamples, scalar.nsamples)
    assert torch.allclose(grouped.H, scalar.H, rtol=1e-5, atol=1e-5)
    # Inactive experts stay at n=0; at least two experts were hit across batches.
    assert int((grouped.nsamples > 0).sum()) >= 2


def test_gptq_add_batch_quantized_experts_is_bit_exact_under_skewed_routing():
    """The grouped update follows the scalar path's op order, so skewed routing is bit-exact."""
    E, out_f, in_f = 8, 8, 16
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    device = torch.device(torch_device)
    lin = QuantBatchedExpertLinear(E, out_f, in_f, device, cfg, dtype=torch.float32, bias=False)
    generator = torch.Generator().manual_seed(11)
    lin.weight.data.copy_(torch.randn(E, out_f, in_f, generator=generator).to(device))

    grouped = GPTQ(lin)
    scalar = GPTQ(copy.deepcopy(lin))
    dummy_out_name = "experts.down_proj"
    for _ in range(3):
        n = 64
        x = torch.randn(n, in_f, generator=generator).to(device)
        y = torch.randn(n, out_f, generator=generator).to(device)
        ids = torch.randint(0, E, (n,), generator=generator)
        ids[: n // 2] = 0  # one hot expert, several cold or absent ones
        ids = ids.to(device)
        h_before = grouped.H.clone()
        grouped.add_batch_quantized(x, y, dummy_out_name, ids)
        for e in ids.unique().tolist():
            mask = ids == int(e)
            scalar.add_batch_quantized(x[mask], y[mask], dummy_out_name, ids.new_tensor(int(e)))
        inactive = [e for e in range(E) if e not in set(ids.tolist())]
        for e in inactive:
            assert torch.equal(grouped.H[e], h_before[e])

    assert torch.equal(grouped.nsamples, scalar.nsamples)
    assert torch.equal(grouped.H, scalar.H)


def test_gptq_add_batch_quantized_experts_empty_ids_is_noop():
    E, out_f, in_f = 3, 4, 5
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    device = torch.device(torch_device)
    lin = QuantBatchedExpertLinear(E, out_f, in_f, device, cfg, dtype=torch.float32, bias=False)
    gptq = GPTQ(lin)
    gptq.add_batch_quantized(
        torch.empty(0, in_f, device=device),
        torch.empty(0, out_f, device=device),
        "experts.down_proj",
        torch.empty(0, dtype=torch.long, device=device),
    )
    assert float(gptq.nsamples.sum()) == 0.0
    assert float(gptq.H.abs().sum()) == 0.0


def test_skip_fused_experts_compute_returns_zeros_and_restores():
    E, hidden, inter, num_tokens, top_k = 4, 8, 4, 16, 2
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    fe = QuantFusedExperts(
        E, hidden, inter, torch.device("cpu"), cfg, dtype=torch.float32, act_fn=nn.functional.silu, bias=False
    )
    fe.gate_up_proj.weight.data.copy_(torch.randn(E, 2 * inter, hidden))
    fe.down_proj.weight.data.copy_(torch.randn(E, hidden, inter))
    called = {"n": 0}
    orig = fe.gate_up_proj.forward_batched

    def spy(x, expert_ids):
        called["n"] += 1
        return orig(x, expert_ids)

    fe.gate_up_proj.forward_batched = spy  # type: ignore[method-assign]

    torch.manual_seed(3)
    hidden_states = torch.randn(num_tokens, hidden)
    top_k_index = torch.randint(0, E, (num_tokens, top_k))
    top_k_weights = torch.rand(num_tokens, top_k)

    wrapper = fe
    with skip_fused_experts_compute(wrapper):
        skipped = fe(hidden_states, top_k_index, top_k_weights)
    assert torch.equal(skipped, torch.zeros_like(hidden_states))
    assert called["n"] == 0
    assert fe._skip_compute is False

    ran = fe(hidden_states, top_k_index, top_k_weights)
    assert called["n"] > 0
    assert not torch.equal(ran, torch.zeros_like(hidden_states))


def test_hessian_collect_forward_context_skips_only_non_expert_groups():
    E, hidden, inter = 2, 4, 4
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    fe = QuantFusedExperts(
        E, hidden, inter, torch.device("cpu"), cfg, dtype=torch.float32, act_fn=nn.functional.silu, bias=False
    )
    layer = nn.Module()
    layer.add_module("experts", fe)

    with hessian_collect_forward_context(layer, {"self_attn.q_proj": nn.Linear(4, 4)}):
        assert fe._skip_compute is True
    assert fe._skip_compute is False

    with hessian_collect_forward_context(layer, {"mlp.experts.gate_up_proj": fe.gate_up_proj}):
        assert fe._skip_compute is False


def test_forward_batched_offload_hook_materializes_and_restores_meta_weights(monkeypatch: pytest.MonkeyPatch):
    """``forward_batched`` bypasses the ``forward`` wrapper accelerate installs.

    The hook has to load meta weights for the GEMM and put them back afterward, including
    when the GEMM raises.
    """
    pytest.importorskip("accelerate")

    torch.manual_seed(0)
    num_experts, out_features, in_features = 3, 4, 5
    layer = QuantBatchedExpertLinear(
        num_experts,
        out_features,
        in_features,
        torch.device("cpu"),
        QLayerConfig(weight=_uint4_per_channel_spec()),
        dtype=torch.float32,
        bias=True,
    )
    layer.weight.data.normal_()
    layer.bias.data.normal_()
    layer._weight_quantizer.disable_observer()
    layer._weight_quantizer.disable_fake_quant()

    x = torch.randn(6, in_features)
    expert_ids = torch.tensor([0, 2, 2, 1, 0, 1])
    expected = layer.forward_batched(x, expert_ids).clone()

    add_hook_to_module(layer, AlignDevicesHook(execution_device=torch.device("cpu"), offload=True))
    assert layer.weight.device.type == "meta"
    assert layer.bias.device.type == "meta"

    actual = layer.forward_batched(x, expert_ids)

    assert layer.weight.device.type == "meta"
    assert layer.bias.device.type == "meta"
    torch.testing.assert_close(actual, expected)

    def fail_linear(x: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
        del x, expert_ids
        raise RuntimeError("gemm failed")

    monkeypatch.setattr(layer, "_batched_linear", fail_linear)
    with pytest.raises(RuntimeError, match="gemm failed"):
        layer.forward_batched(x, expert_ids)
    assert layer.weight.device.type == "meta"
    assert layer.bias.device.type == "meta"


def test_forward_batched_hooks_accept_kwargs_and_replace_output():
    """``forward_batched`` is not ``forward``, so hooks are dispatched by hand.

    A ``with_kwargs=True`` hook takes ``(module, args, kwargs, output)``. A returned
    tensor replaces the GEMM output, matching ``nn.Module.__call__``.
    """
    E, out, in_features = 4, 6, 5
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    generator = torch.Generator().manual_seed(0)
    lin = QuantBatchedExpertLinear(E, out, in_features, torch.device(torch_device), cfg, dtype=torch.float32)
    lin.weight.data.copy_(torch.randn(E, out, in_features, generator=generator))
    lin._weight_quantizer.disable_observer()
    lin._weight_quantizer.disable_fake_quant()

    x = torch.randn(8, in_features, generator=generator).to(torch_device)
    expert_ids = torch.randint(0, E, (8,), generator=generator).to(torch_device)
    expected = lin.forward_batched(x, expert_ids).clone()

    seen: dict[str, object] = {}

    def kwargs_hook(
        module: nn.Module,
        args: tuple[torch.Tensor, ...],
        kwargs: dict[str, object],
        output: torch.Tensor,
    ) -> None:
        del module, output
        seen["n_args"] = len(args)
        seen["kwargs"] = kwargs
        seen["expert_ids"] = args[1].clone()

    def replace_hook(module: nn.Module, args: tuple[torch.Tensor, ...], output: torch.Tensor) -> torch.Tensor:
        del module, args
        return output + 1

    kwargs_handle = lin.register_forward_hook(kwargs_hook, with_kwargs=True)
    replace_handle = lin.register_forward_hook(replace_hook)
    try:
        got = lin.forward_batched(x, expert_ids)
    finally:
        kwargs_handle.remove()
        replace_handle.remove()

    assert seen["n_args"] == 2
    assert seen["kwargs"] == {}
    assert torch.equal(seen["expert_ids"], expert_ids)
    torch.testing.assert_close(got, expected + 1)


def test_iter_expert_token_groups_passes_unbatched_inputs_through():
    inp, out = torch.randn(3, 4), torch.randn(3, 5)
    for expert_idx in (None, torch.tensor(2)):
        [(got_inp, got_out, got_idx)] = iter_expert_token_groups(inp, out, expert_idx)
        assert got_inp is inp
        assert got_out is out
        assert got_idx is expert_idx


def test_iter_expert_token_groups_splits_batched_ids_by_expert():
    inp = torch.arange(10.0).reshape(5, 2)
    ids = torch.tensor([2, 0, 2, 1, 0])

    groups = iter_expert_token_groups(inp, None, ids)

    assert [int(e) for _, _, e in groups] == [0, 1, 2]
    assert all(out is None for _, out, _ in groups)
    assert [x.tolist() for x, _, _ in groups] == [[[2.0, 3.0], [8.0, 9.0]], [[6.0, 7.0]], [[0.0, 1.0], [4.0, 5.0]]]


def test_slice_qparams_for_experts_handles_each_buffer_layout():
    E, out = 4, 3
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    lin = QuantBatchedExpertLinear(E, out, 5, torch.device("cpu"), cfg, dtype=torch.float32)
    unique = torch.tensor([1, 3])

    def sliced(scale, zero_point):
        return lin._slice_qparams_for_experts(SimpleNamespace(scale=scale, zero_point=zero_point), unique, out)

    # Dynamic quantizers keep no qparams, so there is nothing to slice.
    assert sliced(None, None) is None

    # A single scale is shared by every expert and is returned as is.
    for scale in (torch.tensor(0.5), torch.tensor([0.5])):
        zero_point = torch.tensor(1.0)
        got_scale, got_zero_point = sliced(scale, zero_point)
        assert got_scale is scale
        assert got_zero_point is zero_point

    # One qparam per output row of every expert: [E * out].
    scale = torch.arange(E * out, dtype=torch.float32)
    got_scale, got_zero_point = sliced(scale, scale + 100)
    rows = torch.tensor([3, 4, 5, 9, 10, 11])
    assert torch.equal(got_scale, scale[rows])
    assert torch.equal(got_zero_point, scale[rows] + 100)

    # One qparam row per expert: [E, ...].
    scale = torch.arange(E * 2, dtype=torch.float32).reshape(E, 2)
    got_scale, got_zero_point = sliced(scale, scale + 100)
    assert torch.equal(got_scale, scale[unique])
    assert torch.equal(got_zero_point, scale[unique] + 100)
    # A zero point that is not laid out per expert is left alone.
    shared_zero_point = torch.tensor(7.0)
    got_scale, got_zero_point = sliced(scale, shared_zero_point)
    assert torch.equal(got_scale, scale[unique])
    assert got_zero_point is shared_zero_point
    assert sliced(scale, None)[1] is None

    # Any other layout cannot be sliced per expert.
    assert sliced(torch.arange(5.0), None) is None


def test_get_quant_weight_unique_experts_returns_raw_rows_when_frozen():
    E, out, in_features = 5, 8, 6
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    lin = QuantBatchedExpertLinear(E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32)
    lin.weight.data.copy_(torch.randn(E, out, in_features))
    lin._weight_quantizer.frozen_params = True
    unique = torch.tensor([0, 3])

    assert torch.equal(lin._get_quant_weight_unique_experts(unique), lin.weight[unique])


def test_get_quant_weight_unique_experts_per_expert_tensor_slices_expert_scales():
    E, out, in_features, n_sub = 5, 8, 6, 2
    cfg = QLayerConfig(weight=_uint4_per_tensor_spec())
    lin = QuantBatchedExpertLinear(
        E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32, num_sub_projections=n_sub
    )
    lin.weight.data.copy_(torch.randn(E, out, in_features))
    lin.get_quant_weight(lin.weight)
    lin._weight_quantizer.enable_observer(False)
    unique = torch.tensor([0, 3, 4])

    got = lin._get_quant_weight_unique_experts(unique)

    torch.testing.assert_close(got, lin.get_quant_weight(lin.weight)[unique])
    assert not torch.equal(got, lin.weight[unique])


def test_get_quant_weight_unique_experts_falls_back_to_the_full_weight_for_unsliceable_qparams(monkeypatch):
    E, out, in_features = 5, 8, 6
    cfg = QLayerConfig(weight=_uint4_per_tensor_spec())
    lin = QuantBatchedExpertLinear(E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32)
    lin.weight.data.copy_(torch.randn(E, out, in_features))
    lin.get_quant_weight(lin.weight)
    lin._weight_quantizer.enable_observer(False)
    full = torch.arange(E * out * in_features, dtype=torch.float32).reshape(E, out, in_features)
    monkeypatch.setattr(lin, "_slice_qparams_for_experts", lambda *args, **kwargs: None)
    monkeypatch.setattr(lin, "get_quant_weight", lambda x: full)
    unique = torch.tensor([1, 4])

    assert torch.equal(lin._get_quant_weight_unique_experts(unique), full[unique])


def test_get_quant_weight_unique_experts_dynamic_weight_quantizes_the_subset():
    E, out, in_features = 5, 8, 6
    spec = Uint4PerChannelSpec(ch_axis=0, symmetric=False, scale_type="float", is_dynamic=True).to_quantization_spec()
    lin = QuantBatchedExpertLinear(
        E, out, in_features, torch.device("cpu"), QLayerConfig(weight=spec), dtype=torch.float32
    )
    lin.weight.data.copy_(torch.randn(E, out, in_features))
    unique = torch.tensor([0, 2])

    got = lin._get_quant_weight_unique_experts(unique)

    # A dynamic quantizer derives its qparams from the tensor it is given, so the subset is exact.
    torch.testing.assert_close(got, lin.get_quant_weight(lin.weight)[unique])
    assert not torch.equal(got, lin.weight[unique])


def test_batched_expert_linear_casts_the_weight_to_the_activation_dtype():
    E, out, in_features = 4, 6, 5
    cfg = QLayerConfig(weight=_uint4_per_channel_spec())
    lin = QuantBatchedExpertLinear(E, out, in_features, torch.device("cpu"), cfg, dtype=torch.float32)
    lin.weight.data.copy_(torch.randn(E, out, in_features))
    lin._weight_quantizer.enable_fake_quant(False)
    x = torch.randn(7, in_features).to(torch.bfloat16)
    expert_ids = torch.tensor([0, 2, 2, 3, 0, 3, 2])

    got_batched = lin.forward_batched(x, expert_ids)
    got_single = lin.forward(x[:3], torch.tensor(2))

    assert got_batched.dtype == torch.bfloat16
    assert got_single.dtype == torch.bfloat16
    expected = torch.stack([x[i].float() @ lin.weight[int(e)].t() for i, e in enumerate(expert_ids)])
    torch.testing.assert_close(got_batched.float(), expected, rtol=5e-2, atol=5e-2)
    torch.testing.assert_close(got_single.float(), x[:3].float() @ lin.weight[2].t(), rtol=5e-2, atol=5e-2)


def test_quant_fused_experts_forward_without_valid_routes_returns_zeros():
    config = QLayerConfig(weight=_uint4_per_channel_spec())
    fused, hidden_states, top_k_index, top_k_weights = _fused_experts_with_routing(
        config, torch.bfloat16, top_k=2, num_tokens=8
    )
    # ``num_experts`` is the sentinel for a dropped route: no expert is active for any token.
    top_k_index = torch.full_like(top_k_index, fused.num_experts)

    out = fused(hidden_states, top_k_index, top_k_weights)

    assert out.shape == hidden_states.shape
    assert out.dtype == hidden_states.dtype
    assert not out.any()
