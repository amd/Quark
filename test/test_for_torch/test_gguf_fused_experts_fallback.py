#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""llama.cpp fallback formats for GGUF layers whose input width is not a multiple of the block size."""

from dataclasses import replace
from typing import Any

import pytest
import torch
import torch.nn as nn

from quark.common.utils.import_utils import is_transformers_version_higher_or_equal
from quark.torch import ModelQuantizer
from quark.torch.export.json_export.builder.native_model_info_builder import NativeModelInfoBuilder
from quark.torch.kernel.hw_emulation.gguf_formats import get_gguf_format
from quark.torch.quantization import GgufSpec, QConfig, QLayerConfig, model_transformation
from quark.torch.quantization.config.algo_configs import GPTQ_MAP
from quark.torch.quantization.config.type import Dtype
from quark.torch.quantization.model_transformation import (
    LAYER_TO_QUANT_LAYER_MAP,
    _assert_no_fused_expert_subtarget,
    _fall_back_to_compatible_gguf_format,
    _resolve_gguf_fallback_configs,
)
from quark.torch.quantization.nn.modules.quantize_fused_experts import QuantFusedExperts

requires_quark_experts = pytest.mark.skipif(
    not is_transformers_version_higher_or_equal("5.0.0"),
    reason="Splitting fused experts needs QuarkExperts, which requires transformers>=5.0",
)

NUM_EXPERTS = 2
# The input width of gate_up_proj is a multiple of 256 (the block size of Q4_K), the one of down_proj only of 32.
HIDDEN_SIZE = 256
INTERMEDIATE_SIZE = 64


def _gguf_layer_config(dtype: Dtype) -> QLayerConfig:
    return QLayerConfig(weight=GgufSpec(dtype=dtype).to_quantization_spec())


class _TinyExperts(nn.Module):
    """Fused experts with the parameter layout of the transformers experts modules."""

    def __init__(self) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.randn(NUM_EXPERTS, 2 * INTERMEDIATE_SIZE, HIDDEN_SIZE))
        self.down_proj = nn.Parameter(torch.randn(NUM_EXPERTS, HIDDEN_SIZE, INTERMEDIATE_SIZE))
        self.act_fn = nn.functional.silu


class _TinyMixtureOfExperts(nn.Module):
    """One routed block, one shared down projection and one embedding, all narrower than 256 where it matters."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(4, INTERMEDIATE_SIZE)
        self.experts = _TinyExperts()
        self.shared_down = nn.Linear(INTERMEDIATE_SIZE, HIDDEN_SIZE, bias=False)

    @property
    def device(self) -> torch.device:
        return self.shared_down.weight.device


@pytest.fixture
def fused_experts_registered(monkeypatch: pytest.MonkeyPatch) -> None:
    """Treat ``_TinyExperts`` like a transformers experts class, whatever the transformers version."""
    monkeypatch.setitem(LAYER_TO_QUANT_LAYER_MAP, _TinyExperts, QuantFusedExperts)


def _quantize(config: QConfig) -> nn.Module:
    # Seed the tiny model without leaving the global RNG seeded for the tests that follow (CPU and accelerators).
    devices = range(torch.cuda.device_count()) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(0)
        model = _TinyMixtureOfExperts()
    return ModelQuantizer(config).quantize_model(model)


def _weight_dtype(module: nn.Module) -> Dtype:
    return module._weight_quantizer.dtype


@pytest.mark.parametrize(
    ("dtype", "num_columns", "expected_dtype"),
    [
        (Dtype.gguf_q4_k, 640, Dtype.gguf_q5_0),
        (Dtype.gguf_iq4_xs, 640, Dtype.gguf_iq4_nl),
        (Dtype.gguf_iq2_xxs, 640, Dtype.gguf_iq4_nl),
        (Dtype.gguf_iq2_xs, 640, Dtype.gguf_iq4_nl),
        (Dtype.gguf_iq2_s, 640, Dtype.gguf_iq4_nl),
        (Dtype.gguf_q4_k, 1024, Dtype.gguf_q4_k),
        (Dtype.gguf_q4_0, 640, Dtype.gguf_q4_0),
    ],
)
def test_fallback_format_follows_llama_cpp(dtype: Dtype, num_columns: int, expected_dtype: Dtype) -> None:
    """
    Verify the format picked for a width that is, or is not, a multiple of the block size.

    :param Dtype dtype: Requested format.
    :param int num_columns: Input width of the layer.
    :param Dtype expected_dtype: Format that ``llama-quantize`` stores the tensor in.
    """
    layer_config = _gguf_layer_config(dtype)
    fallback_config = _fall_back_to_compatible_gguf_format("layer", num_columns, layer_config)
    assert fallback_config.weight.dtype == expected_dtype
    if expected_dtype == dtype:
        assert fallback_config is layer_config
    else:
        # The caller's config is shared with other layers, so it must not be modified.
        assert layer_config.weight.dtype == dtype
        assert fallback_config.weight.group_size == expected_dtype.to_block_size()


def test_fallback_keeps_config_without_fitting_format() -> None:
    """A width that no fallback divides is left to the quantization check, which names the layer."""
    layer_config = _gguf_layer_config(Dtype.gguf_q4_k)
    assert _fall_back_to_compatible_gguf_format("layer", 300, layer_config) is layer_config


def test_fallback_keeps_config_of_other_formats() -> None:
    """Layers without a GGUF weight format are not touched."""
    layer_config = QLayerConfig()
    assert _fall_back_to_compatible_gguf_format("layer", 640, layer_config) is layer_config


def test_linear_and_embedding_fall_back_like_llama_cpp() -> None:
    """A Linear and an Embedding whose width is a multiple of 32 only are stored as Q5_0 instead of failing."""
    config = QConfig(
        global_quant_config=_gguf_layer_config(Dtype.gguf_q4_k),
        layer_quant_config={"embed": _gguf_layer_config(Dtype.gguf_q4_k)},
        exclude=["experts*"],
    )
    quantized = _quantize(config)
    assert _weight_dtype(quantized.shared_down) == Dtype.gguf_q5_0
    assert _weight_dtype(quantized.embed) == Dtype.gguf_q5_0


@requires_quark_experts
@pytest.mark.usefixtures("fused_experts_registered")
def test_fused_experts_projections_get_separate_formats() -> None:
    """gate_up_proj keeps Q4_K while down_proj (64 inputs) falls back to Q5_0, as in llama.cpp."""
    config = QConfig(global_quant_config=_gguf_layer_config(Dtype.gguf_q4_k), exclude=["embed"])
    quantized = _quantize(config)
    for expert_index in range(NUM_EXPERTS):
        expert = quantized.experts.get_submodule(str(expert_index))
        assert _weight_dtype(expert.gate_proj) == Dtype.gguf_q4_k
        assert _weight_dtype(expert.up_proj) == Dtype.gguf_q4_k
        assert _weight_dtype(expert.down_proj) == Dtype.gguf_q5_0


@requires_quark_experts
@pytest.mark.usefixtures("fused_experts_registered")
def test_packed_experts_of_the_gptq_family_are_refused_for_gguf() -> None:
    """
    The fused experts of a ``transformers`` 5 checkpoint are quantized to GGUF formats (above), but the experts that
    the GPTQ family keeps packed are refused, as the error message says.
    """
    config = QConfig(
        global_quant_config=_gguf_layer_config(Dtype.gguf_q4_k),
        exclude=["embed"],
        algo_config=[replace(GPTQ_MAP["gemma4"], inside_layer_modules=["experts.gate_up_proj", "experts.down_proj"])],
    )
    with pytest.raises(ValueError, match="QUARK_UNFUSED_MOE_ALGO"):
        _quantize(config)


@pytest.mark.parametrize("pattern", ["*.experts.*.down_proj", "*.experts.3.gate_proj", "*.experts.gate_proj"])
def test_per_expert_and_split_targets_stay_rejected(pattern: str) -> None:
    """
    Verify that single experts and the split ``gate_proj`` / ``up_proj`` are still rejected.

    :param str pattern: Pattern that cannot be honored on the fused path.
    """
    with pytest.raises(NotImplementedError, match="fused"):
        _assert_no_fused_expert_subtarget([pattern], "model.layers.0.mlp.experts", "layer_quant_config")


class _FakePrequantizedLinear(nn.Module):
    """Stand-in for ``FP8Linear``: a linear layer whose ``weight`` is stored packed, only ``in_features`` is logical."""

    def __init__(self, in_features: int) -> None:
        super().__init__()
        self.in_features = in_features
        self.weight = nn.Parameter(torch.zeros(2, in_features // 2), requires_grad=False)


def test_prequantized_linear_falls_back_from_its_logical_width(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    A pre-quantized layer is replaced with the config of ``module_configs``, so the fallback must already be there.
    The logical width (``in_features``, 640) decides, not the width of the packed weight.
    """
    monkeypatch.setattr(model_transformation, "is_prequantized_linear", lambda module: True)
    module = _FakePrequantizedLinear(640)
    layer_config = _gguf_layer_config(Dtype.gguf_q4_k)
    module_configs = {"proj": layer_config}
    _resolve_gguf_fallback_configs({"proj": module}, module_configs)
    assert module_configs["proj"].weight.dtype == Dtype.gguf_q5_0
    assert layer_config.weight.dtype == Dtype.gguf_q4_k


def test_modules_without_a_logical_width_keep_their_config() -> None:
    """Layers that are neither linear nor embedding (here a convolution) are left as configured."""
    layer_config = _gguf_layer_config(Dtype.gguf_q4_k)
    module_configs = {"conv": layer_config}
    _resolve_gguf_fallback_configs({"conv": nn.Conv1d(1, 1, 3)}, module_configs)
    assert module_configs["conv"] is layer_config


@pytest.mark.parametrize("dtype", [Dtype.gguf_iq2_xxs, Dtype.gguf_iq2_xs])
def test_embedding_falls_back_before_the_importance_matrix_check(dtype: Dtype) -> None:
    """
    A 640-wide embedding cannot hold IQ2 blocks (256), so it falls back to IQ4_NL, which needs no importance matrix,
    instead of being rejected for the IQ2 format. A 256-wide one keeps the IQ2 format and is rejected.

    :param Dtype dtype: The IQ2 format that needs an importance matrix.
    """
    # Embeddings are only quantized when a layer config names them.
    config = QConfig(global_quant_config=QLayerConfig(), layer_quant_config={"embed": _gguf_layer_config(dtype)})

    class _Wrapper(nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.embed = nn.Embedding(4, width)

    quantized = ModelQuantizer(config).quantize_model(_Wrapper(640))
    assert _weight_dtype(quantized.embed) == Dtype.gguf_iq4_nl

    with pytest.raises(NotImplementedError, match="needs an importance matrix"):
        ModelQuantizer(config).quantize_model(_Wrapper(256))


def _split_with_importance(
    importance_by_projection: dict[str, torch.Tensor],
) -> tuple[nn.Module, dict[str, torch.Tensor]]:
    """
    Quantize the tiny experts to IQ2_XXS (which cannot encode without an importance vector) and split them, with the
    importance attached to the fused quantizers right before the split. No algorithm does that for fused experts yet
    (``imatrix_apply`` refuses them and GPTQ does not encode them to GGUF), so the test attaches it as one would.

    :return: The quantized model and the float weights of the fused projections before the split.
    """
    original_weights: dict[str, torch.Tensor] = {}
    original_apply_advanced_quant_algo = ModelQuantizer._apply_advanced_quant_algo

    def attach_importance(self: ModelQuantizer, model: nn.Module, *arguments: Any) -> nn.Module:
        # At the step where an algorithm would set it: after the algorithms, and before the calibration step checks
        # that every layer that needs an importance vector has one, then the fused experts are split.
        model = original_apply_advanced_quant_algo(self, model, *arguments)
        for experts in model.modules():
            if isinstance(experts, QuantFusedExperts):
                for name in ("gate_up_proj", "down_proj"):
                    projection = getattr(experts, name)
                    original_weights[name] = projection.weight.detach().clone()
                    projection._weight_quantizer.observer.importance = importance_by_projection[name]
        return model

    config = QConfig(global_quant_config=_gguf_layer_config(Dtype.gguf_iq2_xxs), exclude=["embed", "shared_down"])
    # The patch is undone on exit, so that no other test sees the wrapper.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ModelQuantizer, "_apply_advanced_quant_algo", attach_importance)
        return _quantize(config), original_weights


@requires_quark_experts
@pytest.mark.usefixtures("fused_experts_registered")
@pytest.mark.parametrize("attach_per_expert", [False, True], ids=["shared-imatrix", "per-expert-importance"])
def test_split_gives_each_expert_its_importance(attach_per_expert: bool) -> None:
    """
    Regression test: splitting fused experts used to copy the scale and flags only, so the GGUF observers of the
    sub-quantizers lost the importance vector and IQ2_XXS could not encode (other formats quantized unweighted).
    Each sub-quantizer must hold the vector of its own expert, gate and up the same columns, and the blocks encoded
    from it must equal the encode of that expert's weight with that vector.

    :param bool attach_per_expert: Attach ``(num_experts, K)`` vectors instead of one shared ``(K,)`` vector.
    """
    widths = {"gate_up_proj": HIDDEN_SIZE, "down_proj": INTERMEDIATE_SIZE}
    # Seeded locally, and the global RNG is left as found (CPU and accelerators).
    devices = range(torch.cuda.device_count()) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(1)
        shape_prefix = (NUM_EXPERTS,) if attach_per_expert else ()
        importance_by_projection = {name: torch.rand(*shape_prefix, width) + 0.1 for name, width in widths.items()}
    quantized, original_weights = _split_with_importance(importance_by_projection)

    def expected_importance(name: str, expert_index: int) -> torch.Tensor:
        importance = importance_by_projection[name]
        return importance[expert_index] if attach_per_expert else importance

    def expected_blocks(child: nn.Module, weight: torch.Tensor, importance: torch.Tensor) -> torch.Tensor:
        gguf_format = get_gguf_format(child._weight_quantizer.dtype.value.removeprefix("gguf_"))
        return gguf_format.quantize(weight.to(torch.float32), importance.to(weight.device))

    intermediate = INTERMEDIATE_SIZE
    for expert_index in range(NUM_EXPERTS):
        expert = quantized.experts.get_submodule(str(expert_index))
        gate_up_weight = original_weights["gate_up_proj"][expert_index]
        children: list[tuple[nn.Module, str, torch.Tensor]] = [
            (expert.gate_proj, "gate_up_proj", gate_up_weight[:intermediate]),
            (expert.up_proj, "gate_up_proj", gate_up_weight[intermediate:]),
            (expert.down_proj, "down_proj", original_weights["down_proj"][expert_index]),
        ]
        for child, name, weight in children:
            importance = expected_importance(name, expert_index)
            assert torch.equal(child._weight_quantizer.observer.importance.cpu(), importance.cpu())
            assert torch.equal(
                NativeModelInfoBuilder.to_gguf_blocks(child).cpu(), expected_blocks(child, weight, importance).cpu()
            )
