# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from quark.torch.quantization import OCP_MXFP4Spec
from quark.torch.quantization.config.config import OCP_MXFP4DiffsSpec
from quark.torch.quantization.observer.observer import PerBlockMXObserver
from quark.torch.quantization.tensor_quantize import StaticScaledFakeQuantize
from quark.torch.quantization.utils import reshape_to_blocks


class TemporaryAllocationBudget(TorchDispatchMode):
    """Model the failed large allocation without requiring a near-full GPU."""

    def __init__(self, source: torch.Tensor, budget_bytes: int):
        super().__init__()
        self.source_storage = source.untyped_storage().data_ptr()
        self.budget_bytes = budget_bytes

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        tensors = result if isinstance(result, tuple) else (result,)
        for tensor in tensors:
            if isinstance(tensor, torch.Tensor):
                storage = tensor.untyped_storage()
                if storage.data_ptr() != self.source_storage and storage.nbytes() > self.budget_bytes:
                    raise RuntimeError("observer exceeded temporary allocation budget")
        return result


def test_mx_observer_respects_temporary_allocation_budget():
    source = torch.randn(4, 16, 64)
    observer = PerBlockMXObserver(OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec())
    expected = reshape_to_blocks(source, 32, -1).abs().amax(dim=-1)
    with TemporaryAllocationBudget(source, source.numel() * source.element_size() // 2):
        assert observer(source) is source
    torch.testing.assert_close(observer.amax, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("axis", [0, 1, -1])
@pytest.mark.parametrize("dynamic", [False, True])
def test_mx_observer_reduction_preserves_qparams(dtype, axis, dynamic):
    spec = OCP_MXFP4Spec(ch_axis=axis, is_dynamic=dynamic).to_quantization_spec()
    actual = PerBlockMXObserver(spec)
    reference = PerBlockMXObserver(spec)
    for seed in (1, 2):
        source = torch.randn(3, 5, 65, generator=torch.Generator().manual_seed(seed)).to(dtype)
        source.flatten()[0] = -0.0
        maximum = reshape_to_blocks(source, 32, axis).abs().amax(dim=-1)
        reference.amax = maximum if dynamic else torch.maximum(reference.amax, maximum)
        assert actual(source) is source
        torch.testing.assert_close(actual.amax, reference.amax, rtol=0, atol=0)
        for result, expected in zip(actual.calculate_qparams(), reference.calculate_qparams(), strict=True):
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_mx_observer_reduction_preserves_nonfinite_values_and_positive_zero():
    source = torch.zeros(3, 32)
    source[0] = -0.0
    source[1, 0] = -torch.inf
    source[2, 0] = torch.nan
    observer = PerBlockMXObserver(OCP_MXFP4Spec(ch_axis=-1, is_dynamic=True).to_quantization_spec())
    observer(source)
    expected = source.reshape(3, 1, 32).abs().amax(dim=-1)
    torch.testing.assert_close(observer.amax, expected, rtol=0, atol=0, equal_nan=True)
    assert not torch.signbit(observer.amax[0]).any()


@pytest.fixture
def moe_calibration_module(monkeypatch):
    pytest.importorskip("vllm")
    from quark.experimental.torch.plugin import vllm_plugin

    if not hasattr(vllm_plugin, "QuantVLLMFusedMoE"):
        pytest.skip("vLLM quantization adapters unavailable")

    class CalibrationMoE(torch.nn.Module):
        def __init__(self, check_lifetime=False):
            super().__init__()
            self._source_matches_target = False
            self._source_mxfp4_weight_identity = False
            self._source_weight_matches_target = False
            self.check_lifetime = check_lifetime
            self.results = []
            self._weight_holder = torch.nn.Module()
            for name in ("w13_weight", "w2_weight"):
                self._weight_holder.register_buffer(name, torch.linspace(-3, 4, 128).reshape(2, 64).bfloat16())
            spec = OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec()
            self.q13 = StaticScaledFakeQuantize(spec, device=torch.device("cpu"))
            self.q2 = StaticScaledFakeQuantize(spec, device=torch.device("cpu"))
            self.q13.disable_fake_quant()
            self.q2.disable_fake_quant()

        def _init_moe_quantizers(self):
            pass

        def _get_moe_quantizers(self):
            return None, None, self.q13, self.q2

        def get_quant_weight(self, weight):
            if self.check_lifetime and self.results:
                assert self.results[-1]() is None, "previous dequantized weight is still retained"
            quantizer = self.q13 if weight is self._weight_holder.w13_weight else self.q2
            # Like the FP8 inverse adapter, this returns a separately allocated FP32 tensor.
            result = quantizer(weight.float())
            self.results.append(weakref.ref(result))
            return result

    monkeypatch.setattr(vllm_plugin, "QuantVLLMFusedMoE", CalibrationMoE)
    return vllm_plugin, CalibrationMoE


def test_moe_calibration_releases_previous_dequantized_weight(moe_calibration_module):
    plugin, module_type = moe_calibration_module
    module = module_type(check_lifetime=True)
    plugin.calibrate_moe_weight_params(module)
    assert all(reference() is None for reference in module.results)


def test_moe_calibration_releases_mx_statistics_but_preserves_quantization(moe_calibration_module):
    plugin, module_type = moe_calibration_module
    module = module_type()
    spec = OCP_MXFP4Spec(ch_axis=-1, is_dynamic=False).to_quantization_spec()
    reference = StaticScaledFakeQuantize(spec, device=torch.device("cpu"))
    reference.disable_fake_quant()
    weight = module._weight_holder.w13_weight.float()
    reference(weight)
    reference.disable_observer()
    reference.enable_fake_quant()

    plugin.calibrate_moe_weight_params(module)

    for quantizer in (module.q13, module.q2):
        assert not quantizer.is_observer_enabled
        assert quantizer.observer.amax.numel() == 1
        torch.testing.assert_close(quantizer.scale, reference.scale, rtol=0, atol=0)
        torch.testing.assert_close(quantizer.zero_point, reference.zero_point, rtol=0, atol=0)
        quantizer.enable_fake_quant()
        torch.testing.assert_close(quantizer(weight), reference(weight), rtol=0, atol=0)


def test_diffs_reset_releases_caches_and_preserves_quantization():
    quantizer = StaticScaledFakeQuantize(OCP_MXFP4DiffsSpec(ch_axis=-1).to_quantization_spec())
    weight = torch.linspace(-3, 4, 128).reshape(2, 64)
    quantizer(weight)
    quantizer.disable_observer()
    expected = quantizer(weight)
    caches = [weakref.ref(getattr(quantizer.observer, name)) for name in ("last_x", "scale", "zero_point")]

    quantizer.observer.reset_state()

    assert all(reference() is None for reference in caches)
    torch.testing.assert_close(quantizer(weight), expected, rtol=0, atol=0)
    quantizer.observer.reset_state()
    quantizer.enable_observer()
    torch.testing.assert_close(quantizer(weight), expected, rtol=0, atol=0)
