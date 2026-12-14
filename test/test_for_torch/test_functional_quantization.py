#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
import copy
import json
from collections.abc import Callable

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.data import DataLoader
from transformers import PretrainedConfig, PreTrainedModel

import quark.torch.quantization.api as quantization_api
import quark.torch.quantization.model_transformation as model_transformation
import quark.torch.quantization.nn.functional as functional_quantization
import quark.torch.quantization.tensor_quantize as tensor_quantize
import quark.torch.utils.llm.model_preparation as model_preparation
from quark.common.utils.import_utils import export_for_training
from quark.common.utils.testing_utils import skip_if_no_gpu, torch_device
from quark.torch import LLMTemplate, ModelQuantizer, export_safetensors
from quark.torch.export.utils import _checkpoint_names_to_module_names, _import_conversions
from quark.torch.quantization.config.config import (
    Int8PerChannelSpec,
    Int8PerGroupSpec,
    Int8PerTensorSpec,
    QConfig,
    QLayerConfig,
)
from quark.torch.quantization.config.type import QuantFlow, QuantizationMode
from quark.torch.quantization.nn.functional import FunctionalLinearTarget, FunctionalParameterTarget
from quark.torch.quantization.nn.modules.mixin import QuantMixin
from quark.torch.quantization.tensor_quantize import SequentialQuantize


@pytest.fixture(autouse=True)
def enable_functional_quantization(monkeypatch):
    """Enable the experimental integration for functional-quantization tests."""
    monkeypatch.setattr(quantization_api, "QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", True)


@pytest.fixture(autouse=True)
def disable_torch_compile(monkeypatch):
    """Keep tiny correctness tests from paying torch.compile startup costs."""
    monkeypatch.setenv("QUARK_DISABLE_COMPILE", "1")
    monkeypatch.setattr(tensor_quantize, "QUARK_DISABLE_COMPILE", True)


class ParameterLinear(nn.Module):
    """A linear operation whose two-dimensional weight is an ``nn.Parameter``."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.excluded_weight = nn.Parameter(torch.empty(out_features, in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight) + F.linear(x, self.excluded_weight)


class FXGraphModeCalibrationModel(nn.Module):
    """An FX-quantizable module with a direct parameter name override."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.direct_parameter = nn.Parameter(torch.ones(features))
        self.linear = nn.Linear(features, features, bias=False)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.linear(x) + self.direct_parameter)


def _quant_config_for_scheme(quant_scheme: str) -> QConfig:
    if quant_scheme in ("mxfp4", "nvfp4"):
        quant_config = LLMTemplate.get("llama").get_config(quant_scheme)
        quant_config.exclude.append("dtype_anchor")
        return quant_config
    if quant_scheme == "int8_per_group":
        weight_spec = Int8PerGroupSpec(ch_axis=-1, group_size=32, is_dynamic=False).to_quantization_spec()
        input_spec = Int8PerTensorSpec(is_dynamic=False).to_quantization_spec()
        return QConfig(
            global_quant_config=QLayerConfig(weight=weight_spec, input_tensors=input_spec),
            exclude=["dtype_anchor"],
        )
    if quant_scheme == "int8_per_tensor_weight_only":
        return QConfig(
            global_quant_config=QLayerConfig(weight=Int8PerTensorSpec(is_dynamic=False).to_quantization_spec()),
            exclude=["dtype_anchor"],
        )
    if quant_scheme == "int8_per_channel_weight_only":
        return QConfig(
            global_quant_config=QLayerConfig(
                weight=Int8PerChannelSpec(ch_axis=0, is_dynamic=False).to_quantization_spec()
            ),
            exclude=["dtype_anchor"],
        )
    raise ValueError(f"Unknown test quantization scheme {quant_scheme!r}.")


def _functional_input_quantizer(
    targets: nn.ModuleDict,
    parameter_name: str,
    selector: tuple[int | None, ...],
    occurrence: int,
) -> nn.Module:
    parameter_target = targets[f"parameter__{parameter_name.replace('.', '__')}"]
    assert isinstance(parameter_target, FunctionalParameterTarget)
    key = parameter_target._input_quantizer_key(selector, occurrence)
    return parameter_target.input_quantizers[key]


def _functional_static_input_scale(input_quantizer: nn.Module) -> torch.Tensor:
    quantizer = input_quantizer[1] if isinstance(input_quantizer, SequentialQuantize) else input_quantizer
    scale = quantizer.scale
    assert isinstance(scale, torch.Tensor)
    return scale


MOE_TEST_MODELS = [
    pytest.param(
        "amd-quark/tiny-random-qwen3_moe",
        id="qwen3_moe",
    ),
    pytest.param(
        "optimum-intel-internal-testing/tiny-mixtral",
        id="mixtral",
    ),
]


@pytest.fixture(scope="module")
def moe_base_model_factory() -> Callable[[str], nn.Module]:
    """
    Load each pristine MoE checkpoint once and keep it on CPU.

    This avoids overhead re-loading models multiple times.
    """
    from transformers import AutoModelForCausalLM

    models: dict[str, nn.Module] = {}

    def get(model_id: str) -> nn.Module:
        if model_id not in models:
            models[model_id] = AutoModelForCausalLM.from_pretrained(
                model_id,
                attn_implementation="eager",
                trust_remote_code=True,
            ).eval()
        return models[model_id]

    return get


# Keep the comparison focused on the rank-3 expert parameters. These models
# also contain raw router, norm, vision, and attention parameters that the
# legacy module path either leaves untouched or names differently on export.
MOE_NON_EXPERT_EXCLUDES = [
    "lm_head",
    "model.visual.*",
    "vision_model.*",
    "*.class_embedding",
    "*.positional_embedding_vlm",
    "*.layernorm_pre.*",
    "*.layernorm_post.*",
    "*mlp.gate.weight",
    "*.router.weight",
    "*shared_expert_gate*",
    "*.input_layernorm.weight",
    "*.post_attention_layernorm.weight",
    "*.q_norm.weight",
    "*.k_norm.weight",
    "*.norm.weight",
    "*.linear_attn.*",
    "*.self_attn.*",
    "*.shared_expert.*",
]


class DerivedParameterLinear(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(features, features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        derived_weight = F.relu(self.weight)
        return F.linear(x, derived_weight)


class DynamicallySelectedParameterLinear(nn.Module):
    """A functional-linear slot whose base parameter changes by branch."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.weight_a = nn.Parameter(torch.randn(features, features))
        self.weight_b = nn.Parameter(torch.randn(features, features))

    def forward(self, x: torch.Tensor, use_second: bool) -> torch.Tensor:
        weight = self.weight_b if use_second else self.weight_a
        return F.linear(x, weight)


@pytest.mark.parametrize(
    ("parameter_shape", "index", "expected_selector"),
    [
        ((4, 8), (), ()),
        ((4, 8, 16), (2,), (2, None, None)),
        ((4, 8, 16), (slice(None), 3, slice(None)), (None, 3, None)),
        ((2, 4, 8, 16), (1, slice(None), 2, slice(None)), (1, None, 2, None)),
    ],
)
def test_functional_parameter_view_selector(parameter_shape, index, expected_selector) -> None:
    parameter = nn.Parameter(torch.empty(parameter_shape))
    view = parameter if not index else parameter[index]

    assert FunctionalLinearTarget.get_parameter_name({id(parameter): "weight"}, view) == "weight"
    assert FunctionalLinearTarget.get_parameter_selector(view) == expected_selector


@pytest.mark.parametrize(
    ("view_kind", "error_message"),
    [
        (
            "transpose",
            "Functional parameter quantization supports only views created by integer parameter indexing.",
        ),
        (
            "non_contiguous_base",
            "Functional parameter quantization requires a contiguous base parameter.",
        ),
        (
            "partial_slice",
            "Functional parameter quantization supports only unambiguous full-axis integer indexing views.",
        ),
    ],
)
def test_functional_parameter_view_selector_rejects_unsupported_view(view_kind, error_message) -> None:
    parameter = nn.Parameter(torch.empty(4, 8, 16))
    if view_kind == "transpose":
        parameter = nn.Parameter(torch.empty(4, 8))
        view = parameter.T
    elif view_kind == "non_contiguous_base":
        parameter = nn.Parameter(torch.empty(4, 8, 16).transpose(0, 1))
        view = parameter[0]
    elif view_kind == "partial_slice":
        view = parameter[0, :, ::2]
    with pytest.raises(NotImplementedError, match=error_message):
        FunctionalLinearTarget.get_parameter_selector(view)


class ModuleLinear(nn.Module):
    """The module equivalent of :class:`ParameterLinear`."""

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.excluded_linear = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x) + self.excluded_linear(x)


class NativeModuleParameterOwners(nn.Module):
    """Native torch modules must stay out of functional parameter targeting."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(features, features)
        self.linear = nn.Linear(features, features, bias=False)
        self.norm = nn.LayerNorm(features)
        self.functional_projection = FunctionalProjection(features)


@pytest.mark.parametrize(
    "quant_scheme",
    [
        "mxfp4",
        "nvfp4",
        "int8_per_group",
        "int8_per_tensor_weight_only",
        "int8_per_channel_weight_only",
    ],
)
def test_quantize_functional_2d_parameter_linear(quant_scheme: str, monkeypatch) -> None:
    """Exercise the intended functional-quantization entry point.

    This is intentionally a minimal draft. Once functional quantization is
    registered by ``ModelQuantizer``, compare the functional input/weight (and
    configured output) observers with ``quantized_module.linear`` here.
    """
    in_features = out_features = 32  # MXFP4's group size is 32.
    x = torch.randn(2, in_features)

    functional_model = ParameterLinear(in_features, out_features).eval()
    module_model = ModuleLinear(in_features, out_features).eval()
    with torch.no_grad():
        functional_model.weight.copy_(module_model.linear.weight)
        functional_model.excluded_weight.copy_(module_model.excluded_linear.weight)

    quant_config = _quant_config_for_scheme(quant_scheme)
    functional_quant_config = copy.deepcopy(quant_config)
    functional_quant_config.exclude.append("*excluded_weight")
    module_quant_config = copy.deepcopy(quant_config)
    module_quant_config.exclude.append("excluded_linear")
    calibration_data = DataLoader([{"x": x}], batch_size=None) if quant_scheme in ("nvfp4", "int8_per_group") else None
    messages = []
    exclusion_messages = []
    monkeypatch.setattr(functional_quantization.logger, "info", messages.append)
    monkeypatch.setattr(model_transformation.logger, "info", exclusion_messages.append)
    quantized_functional = ModelQuantizer(functional_quant_config).quantize_model(functional_model, calibration_data)
    quantized_module = ModelQuantizer(module_quant_config).quantize_model(module_model, calibration_data)

    assert "parameter__excluded_weight" not in quantized_functional.functional_quantization_targets
    assert not isinstance(quantized_module.excluded_linear, QuantMixin)

    # nn.Parameter are part of the exclusion summary table.
    for exclude_pattern in ("*excluded_weight", "excluded_linear"):
        summary = next(
            message
            for message in exclusion_messages
            if "Module and nn.Parameter exclusion from quantization summary:" in message and exclude_pattern in message
        )
        row = next(line for line in summary.splitlines() if exclude_pattern in line)
        assert row.split("|")[-2].strip() == "1"

    # nn.Parameter target summary table.
    summary = next(message for message in messages if "Functional parameter target attachment summary:" in message)
    assert "Parameter name suffix" in summary
    assert "Number attached" in summary
    row = next(line for line in summary.splitlines() if "weight" in line)
    assert row.split("|")[2].strip() == "1"
    assert "excluded_weight" not in summary

    functional_output = quantized_functional(x)
    module_output = quantized_module(x)
    assert functional_output.shape == module_output.shape == (2, out_features)
    assert torch.equal(functional_output, module_output)


def test_global_config_registers_functional_parameter_without_a_layer_override() -> None:
    features = 32
    model = DerivedParameterLinear(features).eval()
    original_weight = model.weight.detach().clone()
    quantized = ModelQuantizer(LLMTemplate.get("llama").get_config("mxfp4")).quantize_model(model)

    output = quantized(torch.randn(2, features))

    assert output.shape == (2, features)
    assert torch.equal(quantized.weight, original_weight)
    targets = quantized.functional_quantization_targets
    assert "parameter__weight" in targets
    # Expressions of a parameter are not supported functional-linear weights,
    # so no call-site target is installed by the dispatcher.
    assert "root_linear_0" not in targets


def test_functional_parameter_targets_skip_native_torch_module_parameters() -> None:
    model = NativeModuleParameterOwners(features=32)
    functional_quantization.prepare_functional_quantization(
        model,
        QConfig(global_quant_config=QLayerConfig()),
    )

    assert set(model.functional_quantization_targets) == {"parameter__functional_projection__gate_up_proj"}


def test_functional_parameter_expression_accepts_explicit_layer_config() -> None:
    features = 32
    model = DerivedParameterLinear(features).eval()
    quant_config = LLMTemplate.get("llama").get_config("mxfp4")
    quant_config.global_quant_config.input_tensors.is_dynamic = False
    quant_config.layer_quant_config = {"weight": copy.deepcopy(quant_config.global_quant_config)}
    calibration_data = DataLoader([torch.randn(2, features)])

    quantized = ModelQuantizer(quant_config).quantize_model(model, calibration_data)

    targets = quantized.functional_quantization_targets
    assert targets["parameter__weight"].weight_quantizer is not None
    # Expressions of a parameter are not supported functional-linear weights,
    # but their direct raw parameter target still honors layer_quant_config.
    assert "root_linear_0" not in targets


def test_functional_parameter_accepts_different_base_parameter_at_same_call_slot() -> None:
    features = 4
    model = DynamicallySelectedParameterLinear(features).eval()
    functional_quantization.prepare_functional_quantization(
        model,
        QConfig(global_quant_config=QLayerConfig()),
    )
    inputs = torch.randn(2, features)

    first_output = model(inputs, use_second=False)
    second_output = model(inputs, use_second=True)

    assert torch.equal(first_output, F.linear(inputs, model.weight_a))
    assert torch.equal(second_output, F.linear(inputs, model.weight_b))
    targets = model.functional_quantization_targets
    assert "root_linear_0" in targets
    assert "root_linear_1" not in targets


def test_fx_graph_mode_calibration_accepts_raw_parameter_layer_config() -> None:
    """FX calibration accepts a layer override for a direct raw parameter."""
    features = 32
    quant_config = _quant_config_for_scheme("int8_per_group")
    quant_config.quant_mode = QuantizationMode.fx_graph_mode
    quant_config.layer_quant_config = {
        "*direct_parameter": copy.deepcopy(quant_config.global_quant_config),
    }
    calibration_data = DataLoader([torch.randn(2, features)])

    model = export_for_training(FXGraphModeCalibrationModel(features).eval(), (torch.randn(2, features),)).module()
    quantized = ModelQuantizer(quant_config).quantize_model(model, calibration_data)

    assert not hasattr(quantized, "functional_quantization_targets")
    assert quantized(torch.randn(2, features)).shape == (2, features)


class MoeLinear(nn.Module):
    """Routed functional linear operations using views of a 3D parameter."""

    def __init__(self, experts: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(experts, out_features, in_features))

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor) -> torch.Tensor:
        final = torch.zeros_like(x)
        expert_mask = F.one_hot(top_k_index, num_classes=self.weight.shape[0]).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current = x[token_idx]
            current = F.linear(current, self.weight[expert_idx])
            final.index_add_(0, token_idx, current)
        return final


@pytest.mark.parametrize("parameter_ndim", [2, 3])
def test_per_block_rejects_functional_parameter_targets_before_algorithms(parameter_ndim, monkeypatch) -> None:
    """Reject unsupported target streaming before algorithms or calibration mutate state."""
    features = 32
    model = (
        ParameterLinear(features, features)
        if parameter_ndim == 2
        else MoeLinear(experts=2, in_features=features, out_features=features)
    ).eval()
    quant_config = _quant_config_for_scheme("int8_per_group")
    quant_config.quant_flow = QuantFlow.per_block
    quantizer = ModelQuantizer(quant_config)

    def unexpected_algorithm_call(*args, **kwargs):
        pytest.fail("Per-block functional targets must be rejected before advanced algorithms.")

    monkeypatch.setattr(quantizer, "_apply_advanced_quant_algo", unexpected_algorithm_call)

    with pytest.raises(NotImplementedError, match="per_block does not support experimental functional parameter"):
        quantizer.quantize_model(model)

    targets = model.functional_quantization_targets
    assert isinstance(targets["parameter__weight"], FunctionalParameterTarget)
    assert quantizer._per_block_loader is None
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())


def test_per_block_allows_module_targets_with_functional_quantization_enabled(monkeypatch) -> None:
    """The experimental feature flag alone must not reject ordinary quantized modules."""
    quant_config = _quant_config_for_scheme("int8_per_group")
    quant_config.quant_flow = QuantFlow.per_block
    quantizer = ModelQuantizer(quant_config)

    def reached_algorithms(model, dataloader):
        assert not any(isinstance(module, FunctionalParameterTarget) for module in model.modules())
        assert isinstance(model.linear, QuantMixin)
        raise RuntimeError("Reached advanced algorithms without functional parameter targets.")

    monkeypatch.setattr(quantizer, "_apply_advanced_quant_algo", reached_algorithms)

    with pytest.raises(RuntimeError, match="Reached advanced algorithms without functional parameter targets"):
        quantizer.quantize_model(ModuleLinear(32, 32).eval())


class ModuleMoeLinear(nn.Module):
    """The module equivalent of :class:`MoeLinear`."""

    def __init__(self, experts: int, in_features: int, out_features: int) -> None:
        super().__init__()
        self.experts = nn.ModuleList([nn.Linear(in_features, out_features, bias=False) for _ in range(experts)])

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor) -> torch.Tensor:
        final = torch.zeros_like(x)
        expert_mask = F.one_hot(top_k_index, num_classes=len(self.experts)).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current = self.experts[expert_idx](x[token_idx])
            final.index_add_(0, token_idx, current)
        return final


class FunctionalMoeMlp(nn.Module):
    """Give a fused functional expert parameter its production-style name."""

    def __init__(self, experts: int, features: int) -> None:
        super().__init__()
        self.experts = MoeLinear(experts, features, features)

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor) -> torch.Tensor:
        return self.experts(x, top_k_index)


class ModuleMoeExpert(nn.Module):
    def __init__(self, features: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(features, features, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate_proj(x)


class ModuleMoeMlp(nn.Module):
    """The per-expert module counterpart of :class:`FunctionalMoeMlp`."""

    def __init__(self, experts: int, features: int) -> None:
        super().__init__()
        self.experts = nn.ModuleList([ModuleMoeExpert(features) for _ in range(experts)])

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor) -> torch.Tensor:
        final = torch.zeros_like(x)
        expert_mask = F.one_hot(top_k_index, num_classes=len(self.experts)).permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current = self.experts[expert_idx](x[token_idx])
            final.index_add_(0, token_idx, current)
        return final


class NestedMoeModel(nn.Module):
    """Wrap an MoE MLP under the naming convention used by synchronization."""

    def __init__(self, mlp: nn.Module) -> None:
        super().__init__()
        layer = nn.Module()
        layer.mlp = mlp
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([layer])

    def forward(self, x: torch.Tensor, top_k_index: torch.Tensor) -> torch.Tensor:
        return self.model.layers[0].mlp(x, top_k_index)


class DynamicallyIndexedParameterLinear(PreTrainedModel):
    """Functional linears whose expert traversal order changes between forwards."""

    config_class = PretrainedConfig

    def __init__(self, experts: int, features: int) -> None:
        super().__init__(PretrainedConfig())
        self.dtype_anchor = nn.Linear(features, features, bias=False)
        self.weight = nn.Parameter(torch.empty(experts, features, features))

    def forward(self, x: torch.Tensor, indexes: torch.Tensor) -> torch.Tensor:
        output = torch.zeros_like(x)
        for index in indexes:
            # Give every expert a distinct activation range so that sharing an
            # observer by runtime invocation position changes its qparams.
            expert_input = x * (index.to(x.dtype) + 1)
            output = output + F.linear(expert_input, self.weight[index])
        return output


class DynamicallyIndexedModuleLinear(PreTrainedModel):
    """Module equivalent of :class:`DynamicallyIndexedParameterLinear`."""

    config_class = PretrainedConfig

    def __init__(self, experts: int, features: int) -> None:
        super().__init__(PretrainedConfig())
        self.dtype_anchor = nn.Linear(features, features, bias=False)
        self.experts = nn.ModuleList([nn.Linear(features, features, bias=False) for _ in range(experts)])

    def forward(self, x: torch.Tensor, indexes: torch.Tensor) -> torch.Tensor:
        output = torch.zeros_like(x)
        for index in indexes:
            expert_input = x * (index.to(x.dtype) + 1)
            output = output + self.experts[index](expert_input)
        return output


class ParallelFunctionalParameterLinear(nn.Module):
    """Parallel functional parameters whose scale observers should be shared."""

    def __init__(self, experts: int, features: int) -> None:
        super().__init__()
        self.gate_proj = nn.Parameter(torch.randn(experts, features, features))
        self.up_proj = nn.Parameter(torch.randn(experts, features, features))

    def forward(self, x: torch.Tensor, expert_index: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.gate_proj[expert_index]) + F.linear(x, self.up_proj[expert_index])


@pytest.mark.parametrize(
    "quant_scheme",
    [
        "mxfp4",
        "nvfp4",
        "int8_per_group",
        "int8_per_tensor_weight_only",
        "int8_per_channel_weight_only",
    ],
)
def test_quantize_functional_parameter_3d_linear(quant_scheme: str) -> None:
    in_features = out_features = 32  # MXFP4's group size is 32.
    experts = 4
    x = torch.randn(2, in_features)
    top_k_index = torch.tensor([[0, 1], [2, 3]])

    functional_model = MoeLinear(experts, in_features, out_features).eval()
    module_model = ModuleMoeLinear(experts, in_features, out_features).eval()
    with torch.no_grad():
        for expert, linear in enumerate(module_model.experts):
            functional_model.weight[expert].copy_(linear.weight)

    quant_config = _quant_config_for_scheme(quant_scheme)
    calibration_data = (
        DataLoader([{"x": x, "top_k_index": top_k_index}], batch_size=None)
        if quant_scheme in ("nvfp4", "int8_per_group")
        else None
    )
    quantized_functional = ModelQuantizer(copy.deepcopy(quant_config)).quantize_model(
        functional_model, calibration_data
    )
    quantized_module = ModelQuantizer(quant_config).quantize_model(module_model, calibration_data)

    functional_output = quantized_functional(x, top_k_index)
    module_output = quantized_module(x, top_k_index)
    assert functional_output.shape == module_output.shape == (2, out_features)
    assert torch.equal(functional_output, module_output)


@pytest.mark.parametrize("model_id", MOE_TEST_MODELS)
@pytest.mark.parametrize(
    "quant_scheme",
    [
        "mxfp4",
        "nvfp4",
        "int8_per_group",
        "int8_per_tensor_weight_only",
        "int8_per_channel_weight_only",
    ],
)
@skip_if_no_gpu
def test_moe_functional_quantization_export_matches_legacy(
    model_id: str, quant_scheme: str, monkeypatch, tmp_path, moe_base_model_factory
) -> None:
    """The functional and legacy MoE paths must produce identical exports.

    The feature flag deliberately changes MoE preparation: enabled keeps the
    Hugging Face rank-3 expert parameters, while disabled replaces them with
    per-expert modules.  Exercise both complete flows from identical weights.
    """
    base_model = moe_base_model_factory(model_id)
    functional_model = copy.deepcopy(base_model).to(torch_device)
    legacy_model = copy.deepcopy(base_model).to(torch_device)

    vocab_size = (
        functional_model.config.text_config.vocab_size if "llama4" in model_id else functional_model.config.vocab_size
    )
    input_ids = torch.arange(64, device=torch_device).remainder(vocab_size).reshape(1, -1)
    quant_config = _quant_config_for_scheme(quant_scheme)
    quant_config.exclude.extend(MOE_NON_EXPERT_EXCLUDES)
    calibration_data = None
    if quant_scheme in ("nvfp4", "int8_per_group"):
        calibration_samples = [{"input_ids": input_ids}]
        if "mixtral" in model_id:
            generator = torch.Generator().manual_seed(0)
            calibration_samples = [
                {
                    "input_ids": torch.randint(
                        vocab_size,
                        (1, 8),
                        generator=generator,
                    ).to(torch_device)
                }
                for _ in range(4)
            ]
        calibration_data = DataLoader(calibration_samples, batch_size=None)

    # The quantization API, model transformation, and preprocessing modules
    # import the flag independently, so set every copy for each half.
    monkeypatch.setattr(quantization_api, "QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", True)
    monkeypatch.setattr(model_transformation, "QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", True)
    monkeypatch.setattr(model_preparation, "QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", True)
    model_preparation.preprocess_for_quantization(functional_model)
    functional_quant_config = copy.deepcopy(quant_config)
    functional_quantizer = ModelQuantizer(functional_quant_config)
    functional_model = functional_quantizer.quantize_model(functional_model, calibration_data)

    monkeypatch.setattr(quantization_api, "QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", False)
    monkeypatch.setattr(model_transformation, "QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", False)
    monkeypatch.setattr(model_preparation, "QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", False)
    model_preparation.preprocess_for_quantization(legacy_model)
    legacy_quant_config = copy.deepcopy(quant_config)
    # A per-tensor scale over a fused `gate_up_proj` expert covers gate and up together, so the
    # split legacy modules must share one. Models whose experts are already separate `nn.Linear`s
    # (e.g. Qwen3-MoE on transformers 4.x) quantize gate and up independently on both paths.
    has_fused_gate_up = any(name.endswith(".experts.gate_up_proj") for name, _ in base_model.named_parameters())
    if quant_scheme == "int8_per_tensor_weight_only" and has_fused_gate_up:
        legacy_quant_config.shared_scale_groups = [["gate_proj", "up_proj"]]
    legacy_quantizer = ModelQuantizer(legacy_quant_config)
    legacy_model = legacy_quantizer.quantize_model(legacy_model, calibration_data)

    def model_output(model: nn.Module) -> torch.Tensor:
        with torch.no_grad():
            return model(input_ids).logits

    # Running the quantized models records functional expert call sites before
    # freezing. Keep the output for each flag's path as its strict reference
    # across freeze and export.
    functional_output = model_output(functional_model)
    legacy_output = model_output(legacy_model)

    monkeypatch.setattr(quantization_api, "QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", True)
    functional_model = functional_quantizer.freeze(functional_model)
    monkeypatch.setattr(quantization_api, "QUARK_ENABLE_FUNCTIONAL_QUANTIZATION", False)
    legacy_model = legacy_quantizer.freeze(legacy_model)
    assert torch.equal(model_output(functional_model), functional_output)
    assert torch.equal(model_output(legacy_model), legacy_output)

    functional_dir = tmp_path / "functional"
    legacy_dir = tmp_path / "legacy"
    export_safetensors(
        model=functional_model,
        output_dir=functional_dir,
        custom_mode="quark",
        weight_format="real_quantized",
        pack_method="reorder",
    )
    export_safetensors(
        model=legacy_model,
        output_dir=legacy_dir,
        custom_mode="quark",
        weight_format="real_quantized",
        pack_method="reorder",
    )
    assert torch.equal(model_output(functional_model), functional_output)
    assert torch.equal(model_output(legacy_model), legacy_output)

    def exported_tensors(directory) -> dict[str, torch.Tensor]:
        tensors: dict[str, torch.Tensor] = {}
        for path in sorted(directory.glob("*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as checkpoint:
                for name in checkpoint.keys():  # noqa: SIM118 (safe_open is not iterable)
                    assert name not in tensors, f"Duplicate exported tensor {name!r}."
                    tensors[name] = checkpoint.get_tensor(name)
        return tensors

    functional_tensors = exported_tensors(functional_dir)
    # The legacy export writes the checkpoint names (``block_sparse_moe.experts.{i}.w1``); the functional
    # one keeps module names, so the legacy tensors are compared under the names import gives them.
    base_names = {name for name, _ in base_model.named_modules() if name} | set(base_model.state_dict())
    legacy_tensors = _checkpoint_names_to_module_names(
        exported_tensors(legacy_dir), _import_conversions(base_model), base_names
    )

    def assert_exported_tensor_equal(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
        # Transformers evaluates a fused Mixtral expert projection as one GEMM:
        #
        #   gate, up = F.linear(current_state, gate_up_proj[expert_idx]).chunk(2, dim=-1)
        #
        # Quark's legacy expert replacement evaluates the same weights as two GEMMs:
        #
        #   gate = expert_module.gate_proj(current_state)
        #   up = expert_module.up_proj(current_state)
        #
        # These are mathematically equivalent, but GPU GEMMs with different output
        # shapes are not guaranteed to be bit-exact. Small rounding differences in
        # gate and up propagate through SiLU(gate) * up, which is the input observed
        # by the down_proj quantizer during calibration. Split the fused projection
        # here so both paths execute the same GEMM shapes and export identical qparams.

        # Exact fix to avoid the `torch.allclose`:
        # if parameter_name.endswith(".mlp.experts.gate_up_proj") and bias is None:
        #     gate_weight, up_weight = quantized_weight.chunk(2, dim=0)
        #     return torch.cat(
        #         (
        #             functional_target(quantized_input, gate_weight, None),
        #             functional_target(quantized_input, up_weight, None),
        #         ),
        #         dim=-1,
        #     )
        if name.endswith((".input_scale", ".input_scale_2")):
            assert torch.allclose(actual, expected, atol=1e-7), name
        else:
            assert torch.equal(actual, expected), name

    for name in functional_tensors.keys() & legacy_tensors.keys():
        assert_exported_tensor_equal(name, functional_tensors.pop(name), legacy_tensors.pop(name))

    def pop_legacy_tensor(name: str, expected: torch.Tensor) -> None:
        actual = legacy_tensors.pop(name, None)
        assert actual is not None, f"Missing legacy tensor {name!r}."
        assert_exported_tensor_equal(name, actual, expected)

    for name, tensor in list(functional_tensors.items()):
        if ".experts.gate_up_proj." in name:
            prefix, suffix = name.split(".experts.gate_up_proj.", maxsplit=1)
            for expert_index, expert_tensor in enumerate(tensor.unbind(0)):
                gate_name = f"{prefix}.experts.{expert_index}.gate_proj.{suffix}"
                up_name = f"{prefix}.experts.{expert_index}.up_proj.{suffix}"
                if expert_tensor.ndim == 0 or suffix.startswith("input_"):
                    pop_legacy_tensor(gate_name, expert_tensor)
                    pop_legacy_tensor(up_name, expert_tensor)
                else:
                    legacy_gate = legacy_tensors.get(gate_name)
                    assert legacy_gate is not None, f"Missing legacy tensor {gate_name!r}."
                    split_axes = [
                        axis
                        for axis in range(expert_tensor.ndim)
                        if expert_tensor.shape[axis] == 2 * legacy_gate.shape[axis]
                        and all(
                            expert_tensor.shape[other_axis] == legacy_gate.shape[other_axis]
                            for other_axis in range(expert_tensor.ndim)
                            if other_axis != axis
                        )
                    ]
                    assert len(split_axes) == 1, f"Unable to identify fused gate/up axis for {name!r}."
                    gate, up = expert_tensor.chunk(2, dim=split_axes[0])
                    pop_legacy_tensor(gate_name, gate)
                    pop_legacy_tensor(up_name, up)
            del functional_tensors[name]
            continue

        if ".experts." in name and ".gate_up_proj." in name:
            gate_name = name.replace(".gate_up_proj.", ".gate_proj.")
            up_name = name.replace(".gate_up_proj.", ".up_proj.")
            if tensor.ndim == 0 or ".input_" in name:
                pop_legacy_tensor(gate_name, tensor)
                pop_legacy_tensor(up_name, tensor)
            else:
                legacy_gate = legacy_tensors.get(gate_name)
                assert legacy_gate is not None, f"Missing legacy tensor {gate_name!r}."
                split_axes = [
                    axis
                    for axis in range(tensor.ndim)
                    if tensor.shape[axis] == 2 * legacy_gate.shape[axis]
                    and all(
                        tensor.shape[other_axis] == legacy_gate.shape[other_axis]
                        for other_axis in range(tensor.ndim)
                        if other_axis != axis
                    )
                ]
                assert len(split_axes) == 1, f"Unable to identify fused gate/up axis for {name!r}."
                gate, up = tensor.chunk(2, dim=split_axes[0])
                pop_legacy_tensor(gate_name, gate)
                pop_legacy_tensor(up_name, up)
            del functional_tensors[name]
            continue

        if ".experts.down_proj." in name:
            prefix, suffix = name.split(".experts.down_proj.", maxsplit=1)
            for expert_index, expert_tensor in enumerate(tensor.unbind(0)):
                pop_legacy_tensor(f"{prefix}.experts.{expert_index}.down_proj.{suffix}", expert_tensor)
            del functional_tensors[name]

    assert not functional_tensors
    assert not legacy_tensors, f"Unmatched legacy tensors: {sorted(legacy_tensors)}"


def test_functional_parameter_shared_scale_groups() -> None:
    """Reject shared-scale groups containing functional parameters until supported."""
    features = 32
    model = ParallelFunctionalParameterLinear(experts=2, features=features).eval()
    quant_config = _quant_config_for_scheme("nvfp4")
    quant_config.shared_scale_groups = [["gate_proj", "up_proj"]]
    calibration_data = DataLoader(
        [{"x": torch.randn(2, features), "expert_index": torch.tensor(0)}],
        batch_size=None,
    )

    with pytest.raises(
        NotImplementedError,
        match="shared_scale_groups does not yet support functional nn.Parameter targets",
    ):
        ModelQuantizer(quant_config).quantize_model(model, calibration_data)


def test_fused_functional_parameter_does_not_match_up_proj_shared_scale_suffix() -> None:
    targets = nn.ModuleDict(
        {
            "parameter__layers__0__experts__gate_up_proj": nn.Identity(),
            "parameter__layers__1__experts__gate_up_proj": nn.Identity(),
        }
    )

    mapping = model_transformation.build_shared_layer_mapping(
        targets,
        [["gate_proj", "up_proj"]],
    )

    assert mapping == {}


def test_calibration_dynamic_indexing_correctness(tmp_path) -> None:
    """Activation calibration must follow the expert selector, not its runtime position."""
    features = 32
    experts = 4
    x = torch.linspace(-1.3, 1.7, 2 * features).reshape(2, features)

    functional_model = DynamicallyIndexedParameterLinear(experts, features).eval()
    module_model = DynamicallyIndexedModuleLinear(experts, features).eval()
    with torch.no_grad():
        for expert_index, linear in enumerate(module_model.experts):
            functional_model.weight[expert_index].copy_(linear.weight)

    calibration_samples = [
        {"x": x, "indexes": torch.tensor([0, 1, 2, 3])},
        {"x": x, "indexes": torch.tensor([2, 1, 3, 0])},
    ]
    quant_config = _quant_config_for_scheme("int8_per_group")
    functional_quantizer = ModelQuantizer(copy.deepcopy(quant_config))
    module_quantizer = ModelQuantizer(quant_config)
    quantized_functional = functional_quantizer.quantize_model(
        functional_model,
        DataLoader(calibration_samples, batch_size=None),
    )
    quantized_module = module_quantizer.quantize_model(
        module_model,
        DataLoader(calibration_samples, batch_size=None),
    )

    inference_indexes = torch.tensor([0, 1, 2, 3])
    functional_output = quantized_functional(x, inference_indexes)
    module_output = quantized_module(x, inference_indexes)

    assert torch.equal(functional_output, module_output)

    quantized_functional = functional_quantizer.freeze(quantized_functional)
    quantized_module = module_quantizer.freeze(quantized_module)
    functional_dir = tmp_path / "functional"
    module_dir = tmp_path / "module"
    export_safetensors(
        model=quantized_functional,
        output_dir=functional_dir,
        custom_mode="quark",
        weight_format="real_quantized",
        pack_method="reorder",
    )
    export_safetensors(
        model=quantized_module,
        output_dir=module_dir,
        custom_mode="quark",
        weight_format="real_quantized",
        pack_method="reorder",
    )

    with (
        safe_open(functional_dir / "model.safetensors", framework="pt", device="cpu") as functional_file,
        safe_open(module_dir / "model.safetensors", framework="pt", device="cpu") as module_file,
    ):
        for expert_index in range(experts):
            assert torch.equal(
                functional_file.get_tensor(f"weight.{expert_index}.input_scale"),
                module_file.get_tensor(f"experts.{expert_index}.input_scale"),
            )
            assert torch.equal(
                functional_file.get_tensor(f"weight.{expert_index}.input_zero_point"),
                module_file.get_tensor(f"experts.{expert_index}.input_zero_point"),
            )


def test_complete_calibration() -> None:
    """Static calibration registers only the functional call positions it executes."""
    features = 256
    model_config = FunctionalExportConfig(hidden_size=features, num_experts=4, parameter_ndim=3)
    functional_model = FunctionalExportModel(model_config).eval()
    module_model = ModuleExportModel(model_config).eval()
    with torch.no_grad():
        for expert_idx, expert in enumerate(module_model.experts):
            expert.gate_up_proj.weight.copy_(functional_model.gate_up_proj[expert_idx])

    calibration_inputs = torch.randn(3, features)
    # The calibration forward executes experts 0, 1, and 2 only; expert 3 is
    # deliberately absent.
    calibration_indices = torch.tensor([0, 1, 2])
    calibration_data = DataLoader(
        [{"x": calibration_inputs, "expert_indices": calibration_indices}],
        batch_size=None,
    )

    quant_config = _quant_config_for_scheme("int8_per_group")
    functional_quantizer = ModelQuantizer(copy.deepcopy(quant_config))
    module_quantizer = ModelQuantizer(quant_config)
    quantized_functional = functional_quantizer.quantize_model(
        functional_model,
        calibration_data,
    )
    quantized_module = module_quantizer.quantize_model(module_model, calibration_data)

    targets = quantized_functional.functional_quantization_targets
    assert {key for key in targets if key.startswith("root_linear_")} == {
        "root_linear_0",
        "root_linear_1",
        "root_linear_2",
    }
    assert "root_linear_3" not in targets

    with pytest.raises(
        NotImplementedError,
        match=r"observed 3 of 4 selectors across indexed axes \(0,\)",
    ):
        functional_quantizer.freeze(quantized_functional)

    # Module-based quantization retains its existing behavior: the unvisited
    # expert can be frozen/exported with default activation qparams.
    _ = module_quantizer.freeze(quantized_module)


def test_freeze_rejects_new_static_functional_input_quantizer() -> None:
    """Freeze rejects selector occurrences that were not statically calibrated."""
    features = 32
    experts = 4
    model_config = FunctionalExportConfig(hidden_size=features, num_experts=experts, parameter_ndim=3)
    calibration_input = torch.randn(2, features)
    calibration_data = DataLoader(
        [{"x": calibration_input, "expert_indices": torch.tensor([expert_index])} for expert_index in range(experts)],
        batch_size=None,
    )
    quantizer = ModelQuantizer(_quant_config_for_scheme("int8_per_group"))
    model = quantizer.quantize_model(FunctionalExportModel(model_config).eval(), calibration_data)
    model = quantizer.freeze(model)

    parameter_target = model.functional_quantization_targets["parameter__gate_up_proj"]
    missing_key = parameter_target._input_quantizer_key((0, None, None), 1)
    assert missing_key not in parameter_target.input_quantizers

    with pytest.raises(
        RuntimeError,
        match=r"Cannot create a static functional input quantizer after model freeze.*occurrence 1",
    ):
        model(calibration_input, torch.tensor([0, 0]))

    assert missing_key not in parameter_target.input_quantizers


def test_incomplete_functional_moe_calibration_uses_synchronized_amax() -> None:
    """Explicit MoE synchronization initializes an unvisited functional expert."""
    features = 32
    experts = 4
    functional_model = NestedMoeModel(FunctionalMoeMlp(experts, features)).eval()
    module_model = NestedMoeModel(ModuleMoeMlp(experts, features)).eval()
    functional_weight = functional_model.model.layers[0].mlp.experts.weight
    with torch.no_grad():
        for expert_index, expert in enumerate(module_model.model.layers[0].mlp.experts):
            functional_weight[expert_index].copy_(expert.gate_proj.weight)

    calibration_inputs = torch.linspace(-3.0, 3.0, 3 * features).reshape(3, features)
    calibration_indices = torch.tensor([[0], [1], [2]])
    calibration_data = DataLoader(
        [{"x": calibration_inputs, "top_k_index": calibration_indices}],
        batch_size=None,
    )
    quant_config = _quant_config_for_scheme("int8_per_group")
    quant_config.sync_moe_expert_input_amax = True
    functional_quantizer = ModelQuantizer(copy.deepcopy(quant_config))
    module_quantizer = ModelQuantizer(quant_config)

    quantized_functional = functional_quantizer.quantize_model(functional_model, calibration_data)
    quantized_module = module_quantizer.quantize_model(module_model, calibration_data)

    parameter_target = quantized_functional.functional_quantization_targets[
        "parameter__model__layers__0__mlp__experts__weight"
    ]
    assert isinstance(parameter_target, FunctionalParameterTarget)
    expected_selectors = {(expert_index, None, None) for expert_index in range(experts)}
    assert {
        parameter_target.input_quantizer_identities[key][0] for key in parameter_target.calibrated_input_quantizer_keys
    } == expected_selectors

    for expert_index in range(experts):
        selector = (expert_index, None, None)
        functional_scale = _functional_static_input_scale(
            _functional_input_quantizer(
                quantized_functional.functional_quantization_targets,
                "model.layers.0.mlp.experts.weight",
                selector,
                0,
            )
        )
        module_scale = quantized_module.model.layers[0].mlp.experts[expert_index].gate_proj._input_quantizer.scale
        assert torch.equal(functional_scale, module_scale)

    # In particular, expert 3 was absent from calibration but inherits the
    # same synchronized qparams and no longer fails functional coverage.
    quantized_functional = functional_quantizer.freeze(quantized_functional)
    quantized_module = module_quantizer.freeze(quantized_module)
    inference_inputs = torch.randn(experts, features)
    all_expert_indices = torch.arange(experts).reshape(experts, 1)
    assert torch.equal(
        quantized_functional(inference_inputs, all_expert_indices),
        quantized_module(inference_inputs, all_expert_indices),
    )


def test_functional_parameter_3d_linear_uses_current_expert_selector() -> None:
    """A routed MoE must not bind an ``F.linear`` target to a prior expert index.

    The first forward establishes targets for experts 0 and 3. The second
    forward executes the same two runtime call positions but routes to experts
    1 and 2. Each invocation must resolve its current selector rather than
    reuse the selector captured when the target was first created.
    """
    features = 4
    model = MoeLinear(experts=4, in_features=features, out_features=features).eval()
    with torch.no_grad():
        for expert_idx in range(4):
            model.weight[expert_idx].fill_(expert_idx + 1)

    # Empty tensor specs keep this focused on dispatch/selector correctness
    # rather than on a particular quantization scheme's numerical behavior.
    functional_quantization.prepare_functional_quantization(
        model,
        QConfig(global_quant_config=QLayerConfig()),
    )

    hidden_states = torch.ones(2, features)
    first_routing = torch.tensor([[0], [3]])
    _ = model(hidden_states, first_routing)

    # ``expert_hit`` is sorted, so the two runtime call positions now process
    # expert 1 then expert 2, rather than the previously cached 0 then 3.
    second_routing = torch.tensor([[2], [1]])
    output = model(hidden_states, second_routing)
    expected = torch.stack(
        (
            F.linear(hidden_states[0], model.weight[2]),
            F.linear(hidden_states[1], model.weight[1]),
        )
    )

    assert torch.equal(output, expected)


class FunctionalProjection(nn.Module):
    """A named parameter consumed by a functional linear operation."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Parameter(torch.empty(features, features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.gate_up_proj)


class ModuleExample(nn.Module):
    """Nested functional parameters covering global, named, and excluded configs."""

    def __init__(self, features: int) -> None:
        super().__init__()
        self.global_block = FunctionalProjection(features)
        self.override_block = FunctionalProjection(features)
        self.excluded_block = FunctionalProjection(features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.global_block(x) + self.override_block(x) + self.excluded_block(x)


def test_functional_quantization_config_resolution() -> None:
    features = 32  # MXFP4's group size is 32.
    quant_config = LLMTemplate.get("llama").get_config("mxfp4")
    override_config = copy.deepcopy(quant_config.global_quant_config)
    override_config.weight = None
    quant_config.layer_quant_config = {"override_block.gate_up_proj": override_config}
    quant_config.exclude = ["*excluded_block.gate_up_proj"]

    calibration_data = DataLoader([torch.randn(2, features)])
    quantized = ModelQuantizer(quant_config).quantize_model(ModuleExample(features).eval(), calibration_data)
    output = quantized(torch.randn(2, features))
    targets = quantized.functional_quantization_targets

    assert output.shape == (2, features)
    assert _functional_input_quantizer(targets, "global_block.gate_up_proj", (), 0) is not None
    assert targets["override_block_linear_0"].weight_quantizer is None
    assert "excluded_block_linear_0" not in targets
    assert "parameter__excluded_block__gate_up_proj" not in targets


class FunctionalExportConfig(PretrainedConfig):
    model_type = "functional-quantization-test"

    def __init__(
        self,
        hidden_size: int = 32,
        num_experts: int = 4,
        parameter_ndim: int = 2,
        **kwargs: object,
    ) -> None:
        super().__init__(**kwargs)
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.parameter_ndim = parameter_ndim


class FunctionalExportModel(PreTrainedModel):
    config_class = FunctionalExportConfig

    def __init__(self, config: FunctionalExportConfig) -> None:
        super().__init__(config)
        # dtype_anchor used by PreTrainedModel.dtype used in export in save_pretrained.
        self.dtype_anchor = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        nn.init.zeros_(self.dtype_anchor.weight)
        if config.parameter_ndim == 2:
            parameter_shape = (config.hidden_size, config.hidden_size)
        elif config.parameter_ndim == 3:
            parameter_shape = (config.num_experts, config.hidden_size, config.hidden_size)
        elif config.parameter_ndim == 4:
            parameter_shape = (2, 2, config.hidden_size, config.hidden_size)
        else:
            raise ValueError(f"Unsupported functional parameter rank: {config.parameter_ndim}")
        self.gate_up_proj = nn.Parameter(torch.randn(parameter_shape))

    def forward(self, x: torch.Tensor, expert_indices: torch.Tensor | None = None) -> torch.Tensor:
        if expert_indices is not None:
            output = torch.zeros_like(x)
            for expert_idx in expert_indices:
                output = output + F.linear(x, self.gate_up_proj[expert_idx])
            return output
        return F.linear(x, self.gate_up_proj)


class SharedFunctionalExportModel(PreTrainedModel):
    """One parameter used by two independently calibrated ``F.linear`` call sites."""

    config_class = FunctionalExportConfig

    def __init__(self, config: FunctionalExportConfig) -> None:
        super().__init__(config)
        self.dtype_anchor = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        nn.init.zeros_(self.dtype_anchor.weight)
        self.gate_up_proj = nn.Parameter(torch.randn(config.hidden_size, config.hidden_size))
        self.bias = nn.Parameter(torch.randn(config.hidden_size))

    def forward(self, first_input: torch.Tensor, second_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            F.linear(first_input, self.gate_up_proj, self.bias),
            F.linear(second_input, self.gate_up_proj, self.bias),
        )


class RepeatedSelectorFunctionalExportModel(FunctionalExportModel):
    """A parameter with two independently calibrated functional call sites."""

    def forward(self, x: torch.Tensor, reverse_order: bool = False) -> torch.Tensor:
        if self.config.parameter_ndim == 2:
            return F.linear(x * 0.1, self.gate_up_proj) + F.linear(x * 10.0, self.gate_up_proj)
        output = torch.zeros_like(x)
        indices = range(self.config.num_experts)
        if reverse_order:
            indices = reversed(indices)
        for index in indices:
            output = output + F.linear(x * 0.1, self.gate_up_proj[index])
        indices = reversed(range(self.config.num_experts))
        if reverse_order:
            indices = range(self.config.num_experts)
        for index in indices:
            output = output + F.linear(x * 10.0, self.gate_up_proj[index])
        return output


class RepeatedSelectorModuleExportModel(PreTrainedModel):
    """``nn.Linear`` counterpart of the rank-3 repeated-selector functional model."""

    config_class = FunctionalExportConfig

    def __init__(self, config: FunctionalExportConfig) -> None:
        super().__init__(config)
        self.dtype_anchor = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        nn.init.zeros_(self.dtype_anchor.weight)
        self.first = nn.ModuleList(
            [nn.Linear(config.hidden_size, config.hidden_size, bias=False) for _ in range(config.num_experts)]
        )
        self.second = nn.ModuleList(
            [nn.Linear(config.hidden_size, config.hidden_size, bias=False) for _ in range(config.num_experts)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = torch.zeros_like(x)
        for index in range(self.config.num_experts):
            output = output + self.first[index](x * 0.1)
        for index in reversed(range(self.config.num_experts)):
            output = output + self.second[index](x * 10.0)
        return output


class ModuleExpert(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.gate_up_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.gate_up_proj(x)


class ModuleExportModel(PreTrainedModel):
    config_class = FunctionalExportConfig

    def __init__(self, config: FunctionalExportConfig) -> None:
        super().__init__(config)
        self.dtype_anchor = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        nn.init.zeros_(self.dtype_anchor.weight)
        if config.parameter_ndim == 2:
            self.gate_up_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        elif config.parameter_ndim == 3:
            self.gate_up_proj = nn.Identity()
            self.experts = nn.ModuleList([ModuleExpert(config.hidden_size) for _ in range(config.num_experts)])
        else:
            raise ValueError(f"Unsupported module export parameter rank: {config.parameter_ndim}")

    def forward(self, x: torch.Tensor, expert_indices: torch.Tensor | None = None) -> torch.Tensor:
        if expert_indices is not None:
            output = torch.zeros_like(x)
            for expert_idx in expert_indices:
                output = output + self.experts[expert_idx](x)
            return output
        return self.gate_up_proj(x)


@pytest.mark.parametrize("parameter_ndim", [2, 3])
@pytest.mark.parametrize(
    "quant_scheme",
    [
        "mxfp4",
        "nvfp4",
        "int8_per_group",
        "int8_per_tensor_weight_only",
        "int8_per_channel_weight_only",
    ],
)
def test_functional_parameter_quantization_export(tmp_path, parameter_ndim: int, quant_scheme: str) -> None:
    config = FunctionalExportConfig(parameter_ndim=parameter_ndim)
    functional_model = FunctionalExportModel(config).eval()
    module_model = ModuleExportModel(config).eval()
    with torch.no_grad():
        if parameter_ndim == 2:
            module_model.gate_up_proj.weight.copy_(functional_model.gate_up_proj)
        else:
            for expert_idx, expert in enumerate(module_model.experts):
                expert.gate_up_proj.weight.copy_(functional_model.gate_up_proj[expert_idx])

    inputs = torch.randn(2, config.hidden_size)
    expert_indices = torch.tensor([2, 0, 3, 1]) if parameter_ndim == 3 else None
    quant_config = _quant_config_for_scheme(quant_scheme)
    calibration_data = (
        DataLoader([{"x": inputs, "expert_indices": expert_indices}], batch_size=None)
        if quant_scheme in ("nvfp4", "int8_per_group")
        else None
    )
    functional_quantizer = ModelQuantizer(copy.deepcopy(quant_config))
    module_quantizer = ModelQuantizer(quant_config)

    functional_model = functional_quantizer.quantize_model(functional_model, calibration_data)
    module_model = module_quantizer.quantize_model(module_model, calibration_data)
    if parameter_ndim == 3:
        parameter_target = functional_model.functional_quantization_targets["parameter__gate_up_proj"]
        assert isinstance(parameter_target, FunctionalParameterTarget)
        assert set(parameter_target.weight_quantizer_identities.values()) == {
            (index, None, None) for index in range(config.num_experts)
        }

    functional_model = functional_quantizer.freeze(functional_model)
    module_model = module_quantizer.freeze(module_model)

    functional_dir = tmp_path / "functional"
    module_dir = tmp_path / "module"
    export_safetensors(
        model=functional_model,
        output_dir=functional_dir,
        custom_mode="quark",
        weight_format="real_quantized",
        pack_method="reorder",
    )
    export_safetensors(
        model=module_model,
        output_dir=module_dir,
        custom_mode="quark",
        weight_format="real_quantized",
        pack_method="reorder",
    )
    with (
        safe_open(functional_dir / "model.safetensors", framework="pt", device="cpu") as functional_file,
        safe_open(module_dir / "model.safetensors", framework="pt", device="cpu") as module_file,
    ):
        functional_tensor_names = set(functional_file.keys())
        if parameter_ndim == 2:
            assert functional_tensor_names == set(module_file.keys())
            for tensor_name in functional_tensor_names:
                functional_tensor = functional_file.get_tensor(tensor_name)
                module_tensor = module_file.get_tensor(tensor_name)
                assert torch.equal(functional_tensor, module_tensor)
        else:
            for expert_idx in range(config.num_experts):
                functional_prefix = f"gate_up_proj.{expert_idx}"
                module_prefix = f"experts.{expert_idx}.gate_up_proj"
                assert torch.equal(
                    functional_file.get_tensor(f"{functional_prefix}.weight"),
                    module_file.get_tensor(f"{module_prefix}.weight"),
                )
                assert torch.equal(
                    functional_file.get_tensor(f"{functional_prefix}.weight_scale"),
                    module_file.get_tensor(f"{module_prefix}.weight_scale"),
                )
                if quant_scheme == "nvfp4":
                    assert torch.equal(
                        functional_file.get_tensor(f"{functional_prefix}.weight_scale_2"),
                        module_file.get_tensor(f"{module_prefix}.weight_scale_2"),
                    )
                    assert torch.equal(
                        functional_file.get_tensor(f"{functional_prefix}.input_scale_2"),
                        module_file.get_tensor(f"{module_prefix}.input_scale_2"),
                    )
                if quant_scheme == "int8_per_group":
                    assert torch.equal(
                        functional_file.get_tensor(f"{functional_prefix}.input_scale"),
                        module_file.get_tensor(f"{module_prefix}.input_scale"),
                    )
                    assert torch.equal(
                        functional_file.get_tensor(f"{functional_prefix}.input_zero_point"),
                        module_file.get_tensor(f"{module_prefix}.input_zero_point"),
                    )

    frozen_weight_quantizer_calls = 0

    def record_frozen_weight_quantizer_call(*args) -> None:
        nonlocal frozen_weight_quantizer_calls
        frozen_weight_quantizer_calls += 1

    handles = []
    if parameter_ndim == 3:
        parameter_target = functional_model.functional_quantization_targets["parameter__gate_up_proj"]
        assert isinstance(parameter_target, FunctionalParameterTarget)
        if not isinstance(parameter_target.weight_qspec, list):
            handles = [
                quantizer.register_forward_hook(record_frozen_weight_quantizer_call)
                for quantizer in parameter_target.selector_weight_quantizers.values()
            ]

    functional_output = functional_model(inputs, expert_indices)
    module_output = module_model(inputs, expert_indices)
    for handle in handles:
        handle.remove()

    assert functional_output.shape == module_output.shape == inputs.shape
    assert torch.equal(functional_output, module_output)
    assert frozen_weight_quantizer_calls == 0

    # NOTE: import not yet supported / implemented.


def test_functional_parameter_exclusion_is_preserved_in_exported_config(tmp_path) -> None:
    """An excluded functional parameter remains excluded in the exported config."""
    config = FunctionalExportConfig()
    quant_config = _quant_config_for_scheme("int8_per_tensor_weight_only")
    quant_config.exclude.append("gate_up_proj")

    quantizer = ModelQuantizer(quant_config)
    model = quantizer.quantize_model(FunctionalExportModel(config).eval())
    assert "parameter__gate_up_proj" not in model.functional_quantization_targets

    model = quantizer.freeze(model)
    export_safetensors(
        model=model,
        output_dir=tmp_path,
        custom_mode="quark",
        weight_format="real_quantized",
        pack_method="reorder",
    )

    with open(tmp_path / "config.json") as config_file:
        exported_config = json.load(config_file)
    assert "gate_up_proj" in exported_config["quantization_config"]["exclude"]


def test_functional_activation_only_static_input_quantization_and_export(tmp_path) -> None:
    """Activation-only functional quantization freezes and exports static input qparams."""
    config = FunctionalExportConfig()
    inputs = torch.randn(2, config.hidden_size)
    quant_config = QConfig(
        global_quant_config=QLayerConfig(
            weight=None,
            input_tensors=Int8PerTensorSpec(is_dynamic=False).to_quantization_spec(),
        ),
        exclude=["dtype_anchor"],
    )

    quantizer = ModelQuantizer(quant_config)
    model = quantizer.quantize_model(
        FunctionalExportModel(config).eval(),
        DataLoader([{"x": inputs}], batch_size=None),
    )
    targets = model.functional_quantization_targets
    parameter_target = targets["parameter__gate_up_proj"]
    assert isinstance(parameter_target, FunctionalParameterTarget)
    assert parameter_target.weight_quantizer is None
    input_quantizer = _functional_input_quantizer(targets, "gate_up_proj", (), 0)
    assert not input_quantizer.quant_spec.is_dynamic
    input_scale = _functional_static_input_scale(input_quantizer)
    input_zero_point = input_quantizer.zero_point
    original_weight = model.gate_up_proj.detach().clone()

    model = quantizer.freeze(model)
    assert model(inputs).shape == inputs.shape
    export_safetensors(
        model=model,
        output_dir=tmp_path,
        custom_mode="quark",
        weight_format="real_quantized",
        pack_method="reorder",
    )

    with safe_open(tmp_path / "model.safetensors", framework="pt", device="cpu") as exported_file:
        assert torch.equal(exported_file.get_tensor("gate_up_proj.weight"), original_weight)
        assert torch.equal(exported_file.get_tensor("gate_up_proj.input_scale"), input_scale)
        assert torch.equal(exported_file.get_tensor("gate_up_proj.input_zero_point"), input_zero_point)


@pytest.mark.parametrize("quant_scheme", ["nvfp4", "int8_per_group"])
def test_functional_parameter_multiple_calls_export_independent_input_scales(tmp_path, quant_scheme: str) -> None:
    config = FunctionalExportConfig()
    model = SharedFunctionalExportModel(config).eval()
    original_bias = model.bias.detach().clone()
    first_input = torch.linspace(-0.1, 0.1, 2 * config.hidden_size).reshape(2, config.hidden_size)
    second_input = torch.linspace(-10.0, 10.0, 2 * config.hidden_size).reshape(2, config.hidden_size)
    quant_config = _quant_config_for_scheme(quant_scheme)
    calibration_data = DataLoader(
        [{"first_input": first_input, "second_input": second_input}],
        batch_size=None,
    )

    quantizer = ModelQuantizer(quant_config)
    model = quantizer.quantize_model(model, calibration_data)
    targets = model.functional_quantization_targets
    assert "parameter__bias" not in targets
    first_input_quantizer = _functional_input_quantizer(targets, "gate_up_proj", (), 0)
    second_input_quantizer = _functional_input_quantizer(targets, "gate_up_proj", (), 1)
    first_input_scale = _functional_static_input_scale(first_input_quantizer)
    second_input_scale = _functional_static_input_scale(second_input_quantizer)
    assert not torch.equal(first_input_scale, second_input_scale)

    model = quantizer.freeze(model)
    export_safetensors(
        model=model,
        output_dir=tmp_path,
        custom_mode="quark",
        weight_format="real_quantized",
        pack_method="reorder",
    )

    with safe_open(tmp_path / "model.safetensors", framework="pt", device="cpu") as exported_file:
        stage_suffix = "_2" if quant_scheme == "nvfp4" else ""
        assert torch.equal(exported_file.get_tensor(f"gate_up_proj.input_scale_0{stage_suffix}"), first_input_scale)
        assert torch.equal(exported_file.get_tensor(f"gate_up_proj.input_scale_1{stage_suffix}"), second_input_scale)
        assert "bias" in exported_file.keys()  # noqa: SIM118 (safe_open is not iterable)
        assert "bias.weight" not in exported_file.keys()  # noqa: SIM118 (safe_open is not iterable)
        assert torch.equal(exported_file.get_tensor("bias"), original_bias)


@pytest.mark.parametrize("parameter_ndim", [2, 3])
@pytest.mark.parametrize("quant_scheme", ["nvfp4", "int8_per_group"])
def test_functional_export_multiple_call_sites(tmp_path, parameter_ndim: int, quant_scheme: str) -> None:
    config = FunctionalExportConfig(parameter_ndim=parameter_ndim)
    model = RepeatedSelectorFunctionalExportModel(config).eval()
    inputs = torch.randn(2, config.hidden_size)
    calibration_data = DataLoader([{"x": inputs}], batch_size=None)

    quantizer = ModelQuantizer(_quant_config_for_scheme(quant_scheme))
    model = quantizer.quantize_model(model, calibration_data)
    targets = model.functional_quantization_targets

    if parameter_ndim == 3:
        assert len(targets) == 9
        assert "parameter__gate_up_proj" in targets
        for i in range(8):
            assert f"root_linear_{i}" in targets

        parameter_target = targets["parameter__gate_up_proj"]
        assert isinstance(parameter_target, FunctionalParameterTarget)
        assert len(parameter_target.input_quantizers) == 2 * config.num_experts

        # The same selector is reached at different runtime positions on the
        # second forward. It must reuse the two per-selector call-site input
        # quantizers created during calibration.
        _ = model(inputs, reverse_order=True)
        assert len(parameter_target.input_quantizers) == 2 * config.num_experts
    else:
        assert len(targets) == 3
        assert "parameter__gate_up_proj" in targets
        for i in range(2):
            assert f"root_linear_{i}" in targets

    first_input_quantizer = _functional_input_quantizer(
        targets, "gate_up_proj", (0, None, None) if parameter_ndim == 3 else (), 0
    )
    second_input_quantizer = _functional_input_quantizer(
        targets, "gate_up_proj", (0, None, None) if parameter_ndim == 3 else (), 1
    )
    first_calibrated_scale = _functional_static_input_scale(first_input_quantizer)
    second_calibrated_scale = _functional_static_input_scale(second_input_quantizer)

    model = quantizer.freeze(model)
    module_model = None
    module_dir = tmp_path / "module"
    if parameter_ndim == 3:
        module_model = RepeatedSelectorModuleExportModel(config).eval()
        with torch.no_grad():
            for index in range(config.num_experts):
                module_model.first[index].weight.copy_(model.gate_up_proj[index])
                module_model.second[index].weight.copy_(model.gate_up_proj[index])
        module_quantizer = ModelQuantizer(_quant_config_for_scheme(quant_scheme))
        module_model = module_quantizer.quantize_model(module_model, calibration_data)
        module_model = module_quantizer.freeze(module_model)

    export_safetensors(
        model=model,
        output_dir=tmp_path,
        custom_mode="quark",
        weight_format="real_quantized",
        pack_method="reorder",
    )
    if module_model is not None:
        export_safetensors(
            model=module_model,
            output_dir=module_dir,
            custom_mode="quark",
            weight_format="real_quantized",
            pack_method="reorder",
        )

    with safe_open(tmp_path / "model.safetensors", framework="pt", device="cpu") as exported_file:
        exported_keys = set(exported_file.keys())
        stage_suffix = "_2" if quant_scheme == "nvfp4" else ""
        if parameter_ndim == 3:
            for index in range(config.num_experts):
                selector = (index, None, None)
                first_input_scale = exported_file.get_tensor(f"gate_up_proj.{index}.input_scale_0{stage_suffix}")
                second_input_scale = exported_file.get_tensor(f"gate_up_proj.{index}.input_scale_1{stage_suffix}")
                assert torch.equal(
                    first_input_scale,
                    _functional_static_input_scale(_functional_input_quantizer(targets, "gate_up_proj", selector, 0)),
                )
                assert torch.equal(
                    second_input_scale,
                    _functional_static_input_scale(_functional_input_quantizer(targets, "gate_up_proj", selector, 1)),
                )
                if quant_scheme == "int8_per_group":
                    assert f"gate_up_proj.{index}.input_zero_point_0" in exported_keys
                    assert f"gate_up_proj.{index}.input_zero_point_1" in exported_keys
        else:
            first_input_scale = exported_file.get_tensor(f"gate_up_proj.input_scale_0{stage_suffix}")
            second_input_scale = exported_file.get_tensor(f"gate_up_proj.input_scale_1{stage_suffix}")
            assert torch.equal(first_input_scale, first_calibrated_scale)
            assert torch.equal(second_input_scale, second_calibrated_scale)
        if quant_scheme == "int8_per_group":
            if parameter_ndim == 2:
                assert "gate_up_proj.input_zero_point_0" in exported_keys
                assert "gate_up_proj.input_zero_point_1" in exported_keys

    if parameter_ndim == 3:
        with (
            safe_open(tmp_path / "model.safetensors", framework="pt", device="cpu") as exported_file,
            safe_open(module_dir / "model.safetensors", framework="pt", device="cpu") as module_file,
        ):
            for index in range(config.num_experts):
                assert torch.equal(
                    exported_file.get_tensor(f"gate_up_proj.{index}.input_scale_0{stage_suffix}"),
                    module_file.get_tensor(f"first.{index}.input_scale{stage_suffix}"),
                )
                assert torch.equal(
                    exported_file.get_tensor(f"gate_up_proj.{index}.input_scale_1{stage_suffix}"),
                    module_file.get_tensor(f"second.{index}.input_scale{stage_suffix}"),
                )


def test_functional_parameter_export_rejects_rank_greater_than_three(tmp_path) -> None:
    class Rank4FunctionalExportModel(FunctionalExportModel):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return F.linear(x, self.gate_up_proj[0, 0])

    config = FunctionalExportConfig(parameter_ndim=4)
    model = Rank4FunctionalExportModel(config).eval()
    quant_config = _quant_config_for_scheme("mxfp4")

    quantizer = ModelQuantizer(quant_config)
    model = quantizer.quantize_model(model)
    with pytest.raises(NotImplementedError, match="supports only 2-D and 3-D parameters"):
        model(torch.randn(2, config.hidden_size))
