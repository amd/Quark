#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import json
from unittest.mock import Mock

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader

from quark.common.algorithm import Backend
from quark.torch import LLMTemplate, ModelQuantizer
from quark.torch.algorithm.api import apply_advanced_quant_algo
from quark.torch.algorithm.gptq.gptq import GPTQ
from quark.torch.algorithm.local_hessian import FP4LocalHessianCalibrator, LocalHessianProcessor
from quark.torch.algorithm.local_hessian.local_hessian import (
    _accumulate_local_hessian,
    _block_quadratic_form,
    _BlockwiseLocalHessianAlgorithm,
    _e4m3_positive_finite_values,
    _get_target_weight,
)
from quark.torch.algorithm.registry import ALGORITHM_REGISTRY
from quark.torch.quantization.config.config import (
    FP8E4M3PerTensorSpec,
    GPTQConfig,
    LocalHessianConfig,
    OCP_MXFP4Spec,
    QLayerConfig,
    load_quant_algo_config_from_file,
)
from quark.torch.quantization.config.template import FP4Block16ScaleE4M3Scheme
from quark.torch.quantization.nn.functional import FunctionalParameterTarget
from quark.torch.quantization.nn.modules.mixin import QuantMixin
from quark.torch.quantization.nn.modules.quantize_linear import QuantLinear
from quark.torch.utils.numerics import to_e8m0_uint8


def _calibrated_linear() -> QuantLinear:
    linear = QuantLinear(
        16,
        1,
        torch.device("cpu"),
        bias=False,
        quant_config=FP4Block16ScaleE4M3Scheme().config,
    ).eval()
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0] + [0.0] * 14 + [6.0]]))

    quantizer = linear.weight_quantizer
    assert quantizer is not None
    quantizer.enable_observer()
    quantizer.disable_fake_quant()
    linear.get_quant_weight(linear.weight)
    quantizer.enable_observer(False)
    return linear


def _calibrated_mxfp4_linear() -> QuantLinear:
    linear = QuantLinear(
        32,
        1,
        torch.device("cpu"),
        bias=False,
        quant_config=QLayerConfig(
            weight=OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec(),
        ),
    ).eval()
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([[1.0] + [0.0] * 30 + [6.0]]))

    quantizer = linear.weight_quantizer
    assert quantizer is not None
    quantizer.enable_observer()
    quantizer.disable_fake_quant()
    linear.get_quant_weight(linear.weight)
    quantizer.enable_observer(False)
    return linear


class _BlockwiseBody(nn.Module):
    def __init__(self, layer: nn.Module) -> None:
        super().__init__()
        self.layers = nn.ModuleList([layer])

    def forward(self, inputs):
        for layer in self.layers:
            inputs = layer(inputs)
        return inputs


class _BlockwiseModel(nn.Module):
    def __init__(self, layer: nn.Module) -> None:
        super().__init__()
        self.device = torch.device("cpu")
        self.model = _BlockwiseBody(layer)

    def forward(self, inputs, **_kwargs):
        return self.model(inputs)


def test_local_hessian_config_and_file_loading(tmp_path):
    config = LocalHessianConfig()
    assert config.name == "local_hessian"
    assert config.hess_block is None
    assert config.block_size is None

    config_file = tmp_path / "local_hessian.json"
    config_file.write_text(json.dumps({"name": "local_hessian", "hess_block": 16, "debug": True}))
    loaded = load_quant_algo_config_from_file(str(config_file))
    assert loaded == LocalHessianConfig(hess_block=16, debug=True)
    assert loaded.block_size == 16

    with pytest.raises(ValueError, match="None, 16, or 32"):
        LocalHessianConfig(hess_block=64)


def test_local_hessian_is_registered():
    assert ALGORITHM_REGISTRY.get(Backend.TORCH, "local_hessian") is LocalHessianProcessor
    assert LocalHessianProcessor.config_class is LocalHessianConfig
    assert "*" not in LocalHessianProcessor.presets
    assert LocalHessianProcessor.presets["llama"].model_decoder_layers == "model.layers"


def test_local_hessian_is_available_from_llm_template():
    for scheme in ("nvfp4", "mxfp4"):
        config = LLMTemplate.get("llama").get_config(scheme, algorithm="local_hessian")
        assert config.algo_config == [LocalHessianProcessor.presets["llama"]]

    combined = LLMTemplate.get("llama").get_config("mxfp4", algorithm=["local_hessian", "gptq"])
    assert isinstance(combined.algo_config[0], LocalHessianConfig)
    assert isinstance(combined.algo_config[1], GPTQConfig)


def test_e4m3_scale_candidate_set():
    candidates = _e4m3_positive_finite_values(torch.device("cpu"))
    assert candidates.numel() == 126
    assert candidates.min() > 0
    assert candidates.max() == 448


def test_block_quadratic_form_matches_reference_einsum():
    residual = torch.randn(5, 3, 4)
    hessian = torch.randn(3, 4, 4)
    reference = torch.einsum("cnb,nbd,cnd->cn", residual, hessian, residual)

    actual = _block_quadratic_form(residual, hessian)

    torch.testing.assert_close(actual, reference)


def test_local_hessian_selects_output_aware_scale(monkeypatch):
    monkeypatch.setattr("quark.torch.quantization.tensor_quantize.QUARK_DISABLE_COMPILE", True)
    linear = _calibrated_linear()
    quantizer = linear.weight_quantizer
    assert quantizer is not None
    initial_amax = quantizer[0].observer.amax.clone()

    calibrator = FP4LocalHessianCalibrator(linear, LocalHessianConfig())
    target = calibrator.targets[0]
    # Only the first input coordinate is active. The weight-6 outlier on the last
    # coordinate therefore does not affect layer output on this calibration set.
    _accumulate_local_hessian(target, torch.tensor([[1.0] + [0.0] * 15]))
    assert calibrator._search_target(target)

    assert torch.equal(initial_amax, torch.tensor([[6.0]]))
    assert torch.equal(quantizer[0].observer.amax, torch.tensor([[1.5]]))
    assert torch.equal(quantizer[0].scale, torch.tensor([[0.25]]))
    assert quantizer._has_local_hessian_scales


def test_local_hessian_selects_output_aware_mxfp4_scale(monkeypatch):
    monkeypatch.setattr("quark.torch.quantization.tensor_quantize.QUARK_DISABLE_COMPILE", True)
    linear = _calibrated_mxfp4_linear()
    quantizer = linear.weight_quantizer
    assert quantizer is not None
    initial_scale = quantizer.scale.clone()
    candidate_scales = []
    fake_quantize_with_qparams = quantizer.fake_quantize_with_qparams

    def capture_candidate(weight, scale, zero_point):
        candidate_scales.append(scale.clone())
        return fake_quantize_with_qparams(weight, scale=scale, zero_point=zero_point)

    monkeypatch.setattr(quantizer, "fake_quantize_with_qparams", capture_candidate)

    calibrator = FP4LocalHessianCalibrator(linear, LocalHessianConfig())
    target = calibrator.targets[0]
    _accumulate_local_hessian(target, torch.tensor([[1.0] + [0.0] * 31]))
    assert calibrator._search_target(target)

    assert torch.equal(initial_scale, torch.tensor([[1.0]]))
    assert [scale.item() for scale in candidate_scales] == [0.5, 1.0, 2.0]
    assert torch.equal(quantizer.observer.amax, torch.tensor([[3.0]]))
    assert torch.equal(quantizer.scale, torch.tensor([[0.5]]))
    assert quantizer._has_local_hessian_scales


@pytest.mark.parametrize(
    ("linear_factory", "block_size"),
    [
        (_calibrated_mxfp4_linear, 32),
        (_calibrated_linear, 16),
    ],
)
def test_local_hessian_nonfinite_loss_keeps_default_scale(linear_factory, block_size):
    linear = linear_factory()
    calibrator = FP4LocalHessianCalibrator(linear, LocalHessianConfig())
    target = calibrator.targets[0]
    default_scale = target.tensor_quantizer.scale.clone()
    target.hessian = torch.full((1, block_size, block_size), float("inf"))
    target.num_samples = 1

    assert calibrator._search_target(target)

    assert torch.equal(target.tensor_quantizer.scale, default_scale)
    assert torch.isfinite(target.tensor_quantizer.scale).all()
    assert torch.all(target.tensor_quantizer.scale > 0)


def test_local_hessian_mxfp4_quantize_model_integration(monkeypatch):
    monkeypatch.setattr("quark.torch.quantization.tensor_quantize.QUARK_DISABLE_COMPILE", True)
    model = _BlockwiseModel(nn.Linear(32, 1, bias=False)).eval()
    with torch.no_grad():
        model.model.layers[0].weight.copy_(torch.tensor([[1.0] + [0.0] * 30 + [6.0]]))

    config = LLMTemplate.get("llama").get_config("mxfp4", algorithm="local_hessian")
    calibration_data = DataLoader([torch.tensor([[1.0] + [0.0] * 31])], batch_size=None)
    model_quantizer = ModelQuantizer(config)
    quantized_model = model_quantizer.quantize_model(model, calibration_data)
    quantizer = quantized_model.model.layers[0].weight_quantizer

    assert quantizer.observer.amax.item() == 3.0
    assert quantizer.scale.item() == 0.5
    assert to_e8m0_uint8(quantizer.scale).item() == 126

    frozen_model = model_quantizer.freeze(quantized_model)
    assert frozen_model.model.layers[0].weight_quantizer.scale.item() == 0.5


def test_local_hessian_nvfp4_quantize_model_integration(monkeypatch):
    monkeypatch.setattr("quark.torch.quantization.tensor_quantize.QUARK_DISABLE_COMPILE", True)
    model = _BlockwiseModel(nn.Linear(16, 1, bias=False)).eval()
    with torch.no_grad():
        model.model.layers[0].weight.copy_(torch.tensor([[1.0] + [0.0] * 14 + [6.0]]))

    forward_count = 0

    def count_forward(_module, _args, _output):
        nonlocal forward_count
        forward_count += 1

    handle = model.register_forward_hook(count_forward)
    config = LLMTemplate.get("llama").get_config("nvfp4", algorithm="local_hessian")
    calibration_data = DataLoader([torch.tensor([[1.0] + [0.0] * 15])], batch_size=None)
    quantized_model = ModelQuantizer(config).quantize_model(model, calibration_data)
    handle.remove()
    quantizer = quantized_model.model.layers[0].weight_quantizer

    # BaseHessianProcessor caches the model input once, then processes decoder layers directly.
    assert forward_count == 1
    assert quantizer[0]._quantized_block_scale.item() == 112.0
    assert quantizer[0].scale.item() == 0.25


@pytest.mark.parametrize(
    ("linear_factory", "width", "expected_scale"),
    [
        (_calibrated_mxfp4_linear, 32, 0.5),
        (_calibrated_linear, 16, 0.25),
    ],
)
def test_local_hessian_uses_blockwise_processor(monkeypatch, linear_factory, width, expected_scale):
    monkeypatch.setattr("quark.torch.quantization.tensor_quantize.QUARK_DISABLE_COMPILE", True)

    model = _BlockwiseModel(linear_factory()).eval()
    calibration_data = DataLoader([torch.tensor([[1.0] + [0.0] * (width - 1)])], batch_size=None)
    processor = LocalHessianProcessor(
        model,
        LocalHessianConfig(model_decoder_layers="model.layers"),
        calibration_data,
    )

    processor.apply()

    quantizer = model.model.layers[0].weight_quantizer
    scale = quantizer[0].scale if width == 16 else quantizer.scale
    assert scale.item() == expected_scale


@pytest.mark.parametrize("decoder_path", [None, "model.missing_layers"])
def test_local_hessian_requires_valid_decoder_path(decoder_path):
    model = _BlockwiseModel(_calibrated_mxfp4_linear()).eval()
    calibration_data = DataLoader([torch.zeros(1, 32)], batch_size=None)

    with pytest.raises(ValueError, match="model_decoder_layers"):
        LocalHessianProcessor(
            model,
            LocalHessianConfig(model_decoder_layers=decoder_path),
            calibration_data,
        )


def test_local_hessian_blockwise_skips_non_fp4_linear(monkeypatch):
    monkeypatch.setattr("quark.torch.quantization.tensor_quantize.QUARK_DISABLE_COMPILE", True)

    class _MixedPrecisionLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fp4 = _calibrated_mxfp4_linear()
            self.fp8 = QuantLinear(
                32,
                1,
                torch.device("cpu"),
                bias=False,
                quant_config=QLayerConfig(
                    weight=FP8E4M3PerTensorSpec(is_dynamic=False).to_quantization_spec(),
                ),
            ).eval()
            # QuantLinear.reset_parameters() is a no-op, so the weight is uninitialized memory
            # that may hold NaN. Give it a deterministic value.
            with torch.no_grad():
                self.fp8.weight.zero_()
            self.fp8.weight_quantizer.disable_fake_quant()
            self.fp8.weight_quantizer.enable_observer(False)

        def forward(self, inputs):
            return self.fp4(inputs) + self.fp8(inputs)

    model = _BlockwiseModel(_MixedPrecisionLayer()).eval()
    fp8_scale = model.model.layers[0].fp8.weight_quantizer.scale.clone()
    calibration_data = DataLoader([torch.tensor([[1.0] + [0.0] * 31])], batch_size=None)
    processor = LocalHessianProcessor(
        model,
        LocalHessianConfig(model_decoder_layers="model.layers"),
        calibration_data,
    )

    processor.apply()

    assert model.model.layers[0].fp4.weight_quantizer.scale.item() == 0.5
    assert torch.equal(model.model.layers[0].fp8.weight_quantizer.scale, fp8_scale)
    assert processor._num_blockwise_updates == 1


def test_gptq_preserves_algorithm_fixed_mxfp4_scales(monkeypatch):
    monkeypatch.setattr("quark.torch.quantization.tensor_quantize.QUARK_DISABLE_COMPILE", True)
    monkeypatch.setattr(
        "quark.torch.algorithm.gptq.gptq._compute_hinv_cholesky_factor",
        lambda hessian, damp, layer_name=None: torch.eye(hessian.shape[-1]).expand_as(hessian).clone(),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    linear = _calibrated_mxfp4_linear()
    algorithm = GPTQ(linear)
    algorithm.H = torch.zeros(32, 32)
    algorithm.H[0, 0] = 1
    algorithm.nsamples.fill_(1)
    quantizer = linear.weight_quantizer
    quantizer.scale.fill_(0.5)
    quantizer.observer.amax.fill_(3.0)
    quantizer._has_local_hessian_scales = True
    observe = Mock(side_effect=AssertionError("GPTQ must not recompute fixed Local-Hessian scales."))
    algorithm.quantizer.observe = observe

    algorithm.quantize(
        blocksize=32,
        percdamp=0.01,
        group_size=32,
        actorder=False,
        static_groups=True,
        use_cuda_graphs=False,
        graphs={},
    )

    assert not observe.called
    assert quantizer.scale.item() == 0.5
    assert quantizer.observer.amax.item() == 3.0


def test_local_hessian_gptq_integration_preserves_mxfp4_scales(monkeypatch):
    monkeypatch.setattr("quark.torch.quantization.tensor_quantize.QUARK_DISABLE_COMPILE", True)
    monkeypatch.setattr(
        "quark.torch.algorithm.gptq.gptq._compute_hinv_cholesky_factor",
        lambda hessian, damp, layer_name=None: torch.eye(hessian.shape[-1]).expand_as(hessian).clone(),
    )
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)

    model = _BlockwiseModel(_calibrated_mxfp4_linear()).eval()
    calibration_data = DataLoader([torch.tensor([[1.0] + [0.0] * 31])], batch_size=None)
    config = LLMTemplate.get("llama").get_config("mxfp4")
    config.algo_config = [
        LocalHessianConfig(model_decoder_layers="model.layers"),
        GPTQConfig(block_size=32, desc_act=False, inside_layer_modules=[""], model_decoder_layers="model.layers"),
    ]

    apply_advanced_quant_algo(model, config, is_accelerate=False, dataloader=calibration_data)

    quantizer = model.model.layers[0].weight_quantizer
    assert quantizer.scale.item() == 0.5
    assert quantizer.observer.amax.item() == 3.0


def test_local_hessian_gptq_composition_runs_sequentially(monkeypatch):
    captured = {"configs": [], "processor_names": []}

    class _Processor:
        def __init__(self, model, algo_config, dataloader):
            captured["configs"].append(algo_config)
            captured["processor_names"].append(algo_config.name)

        def apply(self):
            pass

    def get_processor(name):
        return _Processor

    monkeypatch.setattr("quark.torch.algorithm.api.get_processor", get_processor)
    monkeypatch.setattr("quark.torch.algorithm.api.get_device_map", lambda model, is_accelerate: {})
    monkeypatch.setattr("quark.torch.algorithm.api.set_device_map", lambda model, device_map: model)

    config = LLMTemplate.get("llama").get_config("mxfp4")
    config.algo_config = [LocalHessianConfig(), GPTQConfig()]
    model = nn.Linear(32, 32)
    apply_advanced_quant_algo(model, config, is_accelerate=False, dataloader=[])

    assert isinstance(captured["configs"][0], LocalHessianConfig)
    assert isinstance(captured["configs"][1], GPTQConfig)
    assert captured["processor_names"] == ["local_hessian", "gptq"]


@pytest.mark.parametrize(
    "algo_configs",
    [
        [GPTQConfig(), LocalHessianConfig()],
        [LocalHessianConfig(), GPTQConfig(static_groups=False, desc_act=False)],
    ],
)
def test_local_hessian_rejects_unsupported_algorithm_composition(algo_configs):
    config = LLMTemplate.get("llama").get_config("mxfp4")
    config.algo_config = algo_configs
    with pytest.raises(ValueError, match="Local-Hessian"):
        apply_advanced_quant_algo(nn.Linear(32, 32), config, is_accelerate=False)


def test_local_hessian_rejects_debug_with_gptq():
    config = LLMTemplate.get("llama").get_config("mxfp4")
    config.algo_config = [LocalHessianConfig(debug=True), GPTQConfig()]
    with pytest.raises(ValueError, match="debug=False"):
        apply_advanced_quant_algo(nn.Linear(32, 32), config, is_accelerate=False)


def test_local_hessian_rejects_nvfp4_with_gptq():
    config = LLMTemplate.get("llama").get_config("nvfp4")
    config.algo_config = [LocalHessianConfig(), GPTQConfig()]
    with pytest.raises(ValueError, match="does not support NVFP4"):
        apply_advanced_quant_algo(nn.Linear(32, 32), config, is_accelerate=False)


def test_local_hessian_rejects_nvfp4_layer_override_with_gptq():
    config = LLMTemplate.get("llama").get_config("mxfp4")
    nvfp4 = LLMTemplate.get("llama").get_config("nvfp4")
    config.layer_quant_config = {"model.layers.0.self_attn.q_proj": nvfp4.global_quant_config}
    config.algo_config = [LocalHessianConfig(), GPTQConfig()]
    with pytest.raises(ValueError, match="does not support NVFP4"):
        apply_advanced_quant_algo(nn.Linear(32, 32), config, is_accelerate=False)


def test_local_hessian_allows_standalone_nvfp4_composition():
    config = LLMTemplate.get("llama").get_config("nvfp4")
    LocalHessianConfig().validate_composition([LocalHessianConfig()], 0, config)


def test_accumulate_local_hessian_ignores_a_bad_width_and_adds_a_second_batch():
    linear = _calibrated_mxfp4_linear()
    target = FP4LocalHessianCalibrator(linear, LocalHessianConfig()).targets[0]

    _accumulate_local_hessian(target, torch.zeros(1, 8))
    assert target.hessian is None
    assert target.num_samples == 0

    sample = torch.ones(1, 32)
    _accumulate_local_hessian(target, sample)
    first = target.hessian.clone()
    _accumulate_local_hessian(target, sample)

    assert target.num_samples == 2
    torch.testing.assert_close(target.hessian, first * 2)


def test_search_keeps_max_scales_when_calibration_cannot_be_used():
    linear = _calibrated_mxfp4_linear()
    calibrator = FP4LocalHessianCalibrator(linear, LocalHessianConfig())
    target = calibrator.targets[0]
    default_scale = target.tensor_quantizer.scale.clone()

    assert calibrator._search_target(target) is False

    target.hessian = torch.eye(target.block_size).unsqueeze(0)
    target.num_samples = 1
    target.weight = torch.zeros(1, target.block_size - 2)
    assert calibrator._search_target(target) is False

    target.weight = torch.zeros(1, target.block_size)
    target.tensor_quantizer.observer.amax = torch.zeros(2, 1)
    assert calibrator._search_target(target) is False
    torch.testing.assert_close(target.tensor_quantizer.scale, default_scale)


def test_nvfp4_search_error_keeps_max_scales(monkeypatch):
    linear = _calibrated_linear()
    calibrator = FP4LocalHessianCalibrator(linear, LocalHessianConfig())
    target = calibrator.targets[0]
    default_scale = target.tensor_quantizer.scale.clone()
    _accumulate_local_hessian(target, torch.ones(1, 16))

    def fail_search(*_args, **_kwargs):
        raise ValueError("no finite scale")

    monkeypatch.setattr(
        "quark.torch.algorithm.local_hessian.local_hessian.search_nvfp4_local_hessian_scales",
        fail_search,
    )

    assert calibrator._search_target(target) is False
    torch.testing.assert_close(target.tensor_quantizer.scale, default_scale)


def test_get_target_weight_reads_a_meta_parameter_through_the_hf_hook():
    linear = _calibrated_mxfp4_linear()
    target = FP4LocalHessianCalibrator(linear, LocalHessianConfig()).targets[0]
    stored = torch.arange(32, dtype=torch.float32).view(1, 32)
    target.weight = torch.empty_like(stored, device="meta")
    target.module._hf_hook = Mock(
        weights_map={"weight": Mock(data=stored)},
        execution_device=torch.device("cpu"),
    )

    loaded = _get_target_weight(target)

    torch.testing.assert_close(loaded, stored)


def test_find_targets_rejects_unsupported_modules():
    quantizer = _calibrated_mxfp4_linear().weight_quantizer

    class _Plain(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self._weight_quantizer = quantizer
            self.weight = nn.Parameter(torch.zeros(1, 32))

    plain = nn.Module()
    plain.linear = _Plain()
    with pytest.raises(ValueError, match="no eligible"):
        FP4LocalHessianCalibrator(plain, LocalHessianConfig())

    class _Batched(QuantMixin):
        def __init__(self) -> None:
            super().__init__()
            self._weight_quantizer = quantizer
            self.weight = nn.Parameter(torch.zeros(2, 1, 32))

    batched = nn.Module()
    batched.experts = _Batched()
    with pytest.raises(NotImplementedError, match="fused/batched"):
        FP4LocalHessianCalibrator(batched, LocalHessianConfig())

    functional = nn.Module()
    functional.weight = FunctionalParameterTarget(
        QLayerConfig(weight=OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec()),
        nn.Parameter(torch.zeros(2, 1, 32)),
        "weight",
    )
    with pytest.raises(NotImplementedError, match="functional parameter"):
        FP4LocalHessianCalibrator(functional, LocalHessianConfig())


def test_add_batch_is_a_noop_without_a_target():
    algorithm = _BlockwiseLocalHessianAlgorithm(nn.Linear(4, 2, bias=False), LocalHessianConfig())

    algorithm.add_batch(torch.zeros(1, 4), "linear")

    assert algorithm.target is None
    assert algorithm.quantize() is False


def test_debug_records_the_blockwise_targets(monkeypatch):
    monkeypatch.setattr("quark.torch.quantization.tensor_quantize.QUARK_DISABLE_COMPILE", True)
    model = _BlockwiseModel(_calibrated_mxfp4_linear()).eval()
    calibration_data = DataLoader([torch.tensor([[1.0] + [0.0] * 31])], batch_size=None)
    processor = LocalHessianProcessor(
        model,
        LocalHessianConfig(model_decoder_layers="model.layers", debug=True),
        calibration_data,
    )

    processor.apply()

    assert len(model._local_hessian_targets) == 1
    assert model._local_hessian_targets[0].format == "mxfp4"
