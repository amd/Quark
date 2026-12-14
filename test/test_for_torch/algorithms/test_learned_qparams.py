#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Learned quantization parameters in the standard quantizer (``StaticScaledFakeQuantize`` with a
``LearnedQParamsObserver`` and ``QTensorConfig(qat_spec=QATSpec(...))``): LSQ vs a verbatim copy
of the previous ``LSQQuantize``, learned affine at initialization vs PTQ, gradients, eval forward vs frozen forward,
and training with a plain HF ``Trainer``.

GPU tests (the core per-group kernels have no CPU implementation for some paths).
"""

from __future__ import annotations

import dataclasses
import tempfile

import pytest
import torch
from torch.autograd import Function

import quark.torch.quantization.tensor_quantize as tensor_quantize
from quark.common.utils.testing_utils import require_torch_cuda
from quark.torch.kernel import lsq_quantize
from quark.torch.kernel.hw_emulation.extensions import kernel_ext
from quark.torch.kernel.hw_emulation.hw_emulation_interface import fake_quantize_int_per_channel_affine
from quark.torch.quantization.config.config import QATSpec, QLayerConfig, QTensorConfig, TQTSpec
from quark.torch.quantization.config.type import (
    Dtype,
    QSchemeType,
    RoundType,
    ScaleType,
    TQTThresholdInitMeth,
    ZeroPointType,
)
from quark.torch.quantization.observer import (
    LearnedAffineObserver,
    LearnedQParamsObserver,
    LSQObserver,
    PerChannelMinMaxObserver,
    PerGroupMinMaxObserver,
    PerTensorMinMaxObserver,
    get_learnable_qparams,
)
from quark.torch.quantization.tensor_quantize import FakeQuantizeBase
from quark.torch.quantization.utils import clamp_inclusive_grad

DEV = "cuda"
GROUP_SIZE = 32


def _per_group_spec(
    dtype: Dtype = Dtype.uint2,
    qat_spec: QATSpec | None = None,
    zero_point_type: ZeroPointType = ZeroPointType.float32,
    ch_axis: int = 1,
    group_size: int = GROUP_SIZE,
    observer_cls: type = PerGroupMinMaxObserver,
) -> QTensorConfig:
    return QTensorConfig(
        dtype=dtype,
        qscheme=QSchemeType.per_group,
        ch_axis=ch_axis,
        group_size=group_size,
        symmetric=False,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        zero_point_type=zero_point_type,
        is_dynamic=False,
        observer_cls=observer_cls,
        qat_spec=qat_spec,
    )


def _calibrated_quantizer(spec: QTensorConfig, weight: torch.Tensor):
    """Standalone quantizer, calibrated on ``weight`` as in ``ModelQuantizer.quantize_model``."""
    quantizer = FakeQuantizeBase.get_fake_quantize(spec, device=weight.device)
    with torch.no_grad():
        quantizer(weight)
    quantizer.disable_observer()
    return quantizer


def _leaf(t: torch.Tensor) -> torch.Tensor:
    return t.detach().clone().requires_grad_(True)


# ---------------------------------------------------------------------------------------------------------------------
# LSQ: the kernel is the previous LSQQuantize, extended (per group, zero point gradient).
# ---------------------------------------------------------------------------------------------------------------------
class _PreviousLSQQuantize(Function):
    """Verbatim copy of ``quark.torch.kernel.LSQQuantize`` before the learned quantization parameters."""

    @staticmethod
    def forward(ctx, x, scale, zero_point, grad_factor, quant_min, quant_max, ch_axis=None, rounding_key=8):
        ctx.save_for_backward(x, scale, zero_point)
        ctx.others = quant_min, quant_max, ch_axis, grad_factor

        if ch_axis is not None:
            # Per channel
            result = fake_quantize_int_per_channel_affine(
                x, scale, zero_point, ch_axis, quant_min, quant_max, rounding_key
            )
        else:
            result = kernel_ext.fake_quantize_per_tensor_affine(
                x, scale, zero_point, quant_min, quant_max, rounding_key
            )
        return result

    @staticmethod
    def backward(ctx, grad_output):
        x, scale, zero_point = ctx.saved_tensors
        quant_min, quant_max, ch_axis, grad_factor = ctx.others

        if ch_axis is not None:
            scaled_x = x.transpose(ch_axis, -1) / scale + zero_point
            scaled_x = scaled_x.transpose(ch_axis, -1)
            dims = [i for i in range(x.dim()) if i != ch_axis]
        else:
            scaled_x = x / scale + zero_point
            dims = list(range(x.dim()))

        rounded_scaled_x = torch.round(scaled_x)
        is_lt_min = (rounded_scaled_x < quant_min).float()
        is_gt_max = (rounded_scaled_x > quant_max).float()
        is_ge_min_and_le_max = torch.ones(is_lt_min.shape, device=is_lt_min.device) - is_lt_min - is_gt_max

        grad_x = is_ge_min_and_le_max * grad_output
        grad_scale = (
            (is_lt_min * quant_min + is_gt_max * quant_max + is_ge_min_and_le_max * (rounded_scaled_x - scaled_x))
            * grad_output
            * grad_factor
        )
        if dims:
            grad_scale = grad_scale.sum(dims).unsqueeze(0)
        return grad_x, grad_scale, None, None, None, None, None, None


def _lsq_spec(qscheme: QSchemeType) -> QTensorConfig:
    return QTensorConfig(
        dtype=Dtype.int8,
        qscheme=qscheme,
        ch_axis=1 if qscheme == QSchemeType.per_channel else None,
        observer_cls=LSQObserver,
        symmetric=True,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )


@require_torch_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("qscheme", [QSchemeType.per_tensor, QSchemeType.per_channel])
def test_lsq_matches_previous_kernel(dtype, qscheme):
    """The LSQ quantizer gives the same output and gradients (input and scale) as with the previous kernel."""
    torch.manual_seed(14)
    x = torch.randn(2, 8, 16, 16, device=DEV, dtype=dtype) * 3
    quantizer = FakeQuantizeBase.get_fake_quantize(_lsq_spec(qscheme), device=x.device)
    observer = quantizer.observer
    x_current, x_previous = _leaf(x), _leaf(x)
    out_current = quantizer(x_current)  # initializes the scale, then quantizes
    scale = _leaf(observer.scale.data)
    args = (scale.clamp_min(observer.eps), observer.zero_point, 1.0 / (x.numel() * observer.quant_max) ** 0.5,
            observer.quant_min, observer.quant_max, quantizer.ch_axis, quantizer.round_method)  # fmt: skip
    if dtype == torch.bfloat16 and qscheme == QSchemeType.per_tensor:
        # The previous kernel called `kernel_ext` directly, which has no bf16 support; the standard per-tensor function
        # now used upcasts to fp32 as for PTQ.
        with pytest.raises(RuntimeError, match="Unsupported input data type"):
            _PreviousLSQQuantize.apply(x_previous, *args)
        return
    out_previous = _PreviousLSQQuantize.apply(x_previous, *args)
    grad_output = torch.randn_like(out_current)
    out_current.backward(grad_output)
    out_previous.backward(grad_output)
    assert torch.equal(out_current, out_previous)
    assert torch.equal(x_current.grad, x_previous.grad)
    assert torch.equal(observer.scale.grad, scale.grad)


@require_torch_cuda
@pytest.mark.parametrize("legacy", [False, True], ids=["empty", "legacy"])
def test_lsq_checkpoint_before_initialization(legacy):
    """Saved before the first training forward, with empty quantization parameters or the legacy placeholders
    ``scale=[1.0]``, ``zero_point=[0]``: the loaded LSQ observer is not locked, and the next training batch initializes
    one scale per channel."""
    torch.manual_seed(12)
    spec = _lsq_spec(QSchemeType.per_channel)
    x = torch.randn(2, 8, 16, 16, device=DEV) * 0.01
    state_dict = FakeQuantizeBase.get_fake_quantize(spec, device=DEV).state_dict()
    assert state_dict["observer.scale"].numel() == 0 and state_dict["observer.zero_point"].numel() == 0
    if legacy:
        state_dict["observer.scale"] = torch.tensor([1.0], device=DEV)
        state_dict["observer.zero_point"] = torch.tensor([0], dtype=torch.int, device=DEV)
    loaded = FakeQuantizeBase.get_fake_quantize(spec, device=DEV)
    loaded.load_state_dict(state_dict)
    assert not loaded.observer.locked and not loaded.observer.initialized
    out = loaded(x)
    assert loaded.observer.scale.shape == (8,)
    assert torch.equal(out, FakeQuantizeBase.get_fake_quantize(spec, device=DEV)(x)) and out.count_nonzero() > 0


@require_torch_cuda
def test_lsq_checkpoint_keeps_trained_scale():
    """Per channel: the optimizer trains the scale initialized by the first training batch, and saved after training,
    the scale is loaded and locked: the next training forward does not re-initialize it."""
    torch.manual_seed(13)
    spec = _lsq_spec(QSchemeType.per_channel)
    x = torch.randn(2, 8, 16, 16, device=DEV)
    saved = FakeQuantizeBase.get_fake_quantize(spec, device=DEV)
    saved(x)  # initializes the scale
    optimizer = torch.optim.SGD(get_learnable_qparams(saved), lr=1e-2)
    initial_scale = saved.observer.scale.detach().clone()
    saved(x).pow(2).sum().backward()
    optimizer.step()
    trained_scale = saved.observer.scale.detach().clone()
    assert not torch.equal(trained_scale, initial_scale)
    loaded = FakeQuantizeBase.get_fake_quantize(spec, device=DEV)
    loaded.load_state_dict(saved.state_dict())
    assert loaded.observer.locked and loaded.observer.initialized
    loaded(5 * x)
    assert torch.equal(loaded.observer.scale, trained_scale)


@require_torch_cuda
@pytest.mark.parametrize("qscheme", [QSchemeType.per_tensor, QSchemeType.per_channel])
def test_lsq_initialized_once(qscheme):
    """The LSQ scale is initialized by the first training batch only: an eval forward before it uses the scale of its
    input without keeping it, and the next training batches do not re-initialize the scale."""
    torch.manual_seed(18)
    quantizer = FakeQuantizeBase.get_fake_quantize(_lsq_spec(qscheme), device=DEV)
    x = torch.randn(2, 8, 16, 16, device=DEV)
    quantizer.eval()
    with torch.no_grad():
        eval_out = quantizer(x)
    assert not quantizer.observer.initialized and eval_out.count_nonzero() > 0
    quantizer.train()
    quantizer(x)
    initial_scale = quantizer.observer.scale.detach().clone()
    quantizer(5 * x)
    assert torch.equal(quantizer.observer.scale, initial_scale)
    assert torch.equal(quantizer(x), eval_out)


# ---------------------------------------------------------------------------------------------------------------------
# Learned affine: at initialization, the PTQ quantizer.
# ---------------------------------------------------------------------------------------------------------------------
_PTQ_OBSERVERS = {
    QSchemeType.per_tensor: PerTensorMinMaxObserver,
    QSchemeType.per_channel: PerChannelMinMaxObserver,
    QSchemeType.per_group: PerGroupMinMaxObserver,
}


def _affine_spec(qscheme: QSchemeType, dtype: Dtype, qat_spec: QATSpec | None) -> QTensorConfig:
    return QTensorConfig(
        dtype=dtype,
        qscheme=qscheme,
        ch_axis=None if qscheme == QSchemeType.per_tensor else 0 if qscheme == QSchemeType.per_channel else 1,
        group_size=GROUP_SIZE if qscheme == QSchemeType.per_group else None,
        symmetric=dtype == Dtype.int8,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
        observer_cls=_PTQ_OBSERVERS[qscheme] if qat_spec is None else LearnedAffineObserver,
        qat_spec=qat_spec,
    )


@require_torch_cuda
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("dtype", [Dtype.uint4, Dtype.int8])
@pytest.mark.parametrize("qscheme", [QSchemeType.per_tensor, QSchemeType.per_channel, QSchemeType.per_group])
@pytest.mark.parametrize(
    "qat_spec",
    [
        QATSpec(),
        QATSpec(learn_scale=True, scale_parametrization="linear"),
        QATSpec(learn_scale=True, scale_parametrization="linear", learn_zero_point=True),
    ],
    ids=["fixed", "scale", "scale_zp"],
)
def test_learned_affine_init_matches_ptq(monkeypatch, compiled, dtype, qscheme, qat_spec):
    """Before training, a ``LearnedAffineObserver`` quantizer is the PTQ quantizer: same scale, zero point and output.
    The PTQ quantizer runs the compiled (default) or the eager kernel."""
    monkeypatch.setattr(tensor_quantize, "QUARK_DISABLE_COMPILE", not compiled)
    torch.manual_seed(7)
    for weight_dtype in (torch.float32, torch.bfloat16):
        weight = torch.randn(64, 128, device=DEV, dtype=weight_dtype)
        ptq = _calibrated_quantizer(_affine_spec(qscheme, dtype, None), weight)
        learned = _calibrated_quantizer(_affine_spec(qscheme, dtype, qat_spec), weight)
        assert torch.equal(ptq.scale, learned.scale) and torch.equal(ptq.zero_point, learned.zero_point)
        assert torch.equal(ptq(weight), learned(weight))


def _calibrated_on_batches(spec: QTensorConfig, batches: list[torch.Tensor]):
    """Standalone quantizer, calibrated on several activation batches as in ``ModelQuantizer._do_calibration``."""
    quantizer = FakeQuantizeBase.get_fake_quantize(spec, device=DEV)
    quantizer.disable_fake_quant()
    with torch.no_grad():
        for x in batches:
            quantizer(x)
    quantizer.disable_observer()
    quantizer.enable_fake_quant()
    return quantizer


@require_torch_cuda
@pytest.mark.parametrize("qscheme", [QSchemeType.per_tensor, QSchemeType.per_channel, QSchemeType.per_group])
def test_learned_affine_calibrates_on_all_batches(qscheme):
    """Activations: the learned affine quantizer is calibrated on all the batches as PTQ (running min / max), not
    only on the first one. An empty batch is skipped."""
    torch.manual_seed(8)
    batches = [torch.randn(64, 128, device=DEV), 5 * torch.randn(64, 128, device=DEV)]
    qat_spec = QATSpec(learn_scale=True, scale_parametrization="linear", learn_zero_point=True)
    ptq = _calibrated_on_batches(_affine_spec(qscheme, Dtype.uint4, None), batches)
    learned = _calibrated_on_batches(
        _affine_spec(qscheme, Dtype.uint4, qat_spec), [torch.empty(0, 128, device=DEV), *batches]
    )
    assert torch.equal(ptq.scale, learned.scale) and torch.equal(ptq.zero_point, learned.zero_point)
    assert torch.equal(ptq(batches[1]), learned(batches[1]))


@require_torch_cuda
def test_learned_affine_locked_by_training():
    """The first training (grad enabled) forward locks the calibration: later observed tensors do not change the
    learned quantization parameters, even with the observer enabled."""
    torch.manual_seed(9)
    qat_spec = QATSpec(learn_scale=True, scale_parametrization="linear", learn_zero_point=True)
    quantizer = _calibrated_on_batches(
        _affine_spec(QSchemeType.per_tensor, Dtype.uint4, qat_spec), [torch.randn(64, 128, device=DEV)]
    )
    observer = quantizer.observer
    scale, zero_point = observer.scale_param.detach().clone(), observer.zero_point_param.detach().clone()
    quantizer.enable_observer()
    larger = 5 * torch.randn(64, 128, device=DEV)
    quantizer(larger)
    assert observer.locked and observer.minmax_observer is None
    with torch.no_grad():
        quantizer(larger)
    assert torch.equal(observer.scale_param, scale) and torch.equal(observer.zero_point_param, zero_point)


_QAT_SPECS = [
    QATSpec(),
    QATSpec(learn_scale=True),
    QATSpec(learn_scale=True, scale_parametrization="linear", learn_zero_point=True),
]
_QAT_SPEC_IDS = ["fixed", "scale", "scale_zp"]


def _qparams(observer: LearnedAffineObserver) -> tuple[torch.Tensor, torch.Tensor]:
    return getattr(observer, observer._scale_name).detach().clone(), observer.zero_point_param.detach().clone()


@require_torch_cuda
@pytest.mark.parametrize("qat_spec", _QAT_SPECS, ids=_QAT_SPEC_IDS)
def test_learned_affine_checkpoint_keeps_qparams(qat_spec):
    """Saved after calibration, the quantization parameters (trained parameters or fixed buffers) are loaded and
    locked: neither the next tensors (eval, observer enabled) nor a training forward recalibrate them."""
    torch.manual_seed(10)
    spec = _affine_spec(QSchemeType.per_group, Dtype.uint4, qat_spec)
    batch = torch.randn(64, 128, device=DEV)
    saved = _calibrated_on_batches(spec, [batch])
    loaded = FakeQuantizeBase.get_fake_quantize(spec, device=DEV)
    loaded.load_state_dict(saved.state_dict())
    assert loaded.observer.locked and loaded.observer.initialized
    qparams = _qparams(saved.observer)
    larger = 5 * torch.randn(64, 128, device=DEV)
    with torch.no_grad():
        loaded(larger)
    loaded(larger)
    assert all(torch.equal(a, b) for a, b in zip(_qparams(loaded.observer), qparams, strict=True))
    with torch.no_grad():
        assert torch.equal(loaded(batch), saved(batch))


@require_torch_cuda
@pytest.mark.parametrize("qat_spec", _QAT_SPECS, ids=_QAT_SPEC_IDS)
def test_learned_affine_checkpoint_before_calibration(qat_spec):
    """Saved before calibration, the quantization parameters are empty: the loaded observer is calibrated as a new
    one."""
    torch.manual_seed(11)
    spec = _affine_spec(QSchemeType.per_group, Dtype.uint4, qat_spec)
    loaded = FakeQuantizeBase.get_fake_quantize(spec, device=DEV)
    loaded.load_state_dict(FakeQuantizeBase.get_fake_quantize(spec, device=DEV).state_dict())
    assert not loaded.observer.locked and not loaded.observer.initialized
    batches = [torch.randn(64, 128, device=DEV), 5 * torch.randn(64, 128, device=DEV)]
    loaded.disable_fake_quant()
    with torch.no_grad():
        for x in batches:
            loaded(x)
    reference = _calibrated_on_batches(spec, batches)
    assert all(torch.equal(a, b) for a, b in zip(_qparams(loaded.observer), _qparams(reference.observer), strict=True))


@require_torch_cuda
def test_learned_affine_not_locked_before_initialization():
    """A training (grad enabled) forward on an empty tensor does not lock an uninitialized observer: the next tensor
    initializes it, as the calibration would."""
    torch.manual_seed(17)
    spec = _affine_spec(QSchemeType.per_channel, Dtype.int8, QATSpec(learn_scale=True))
    quantizer = FakeQuantizeBase.get_fake_quantize(spec, device=DEV)
    quantizer.disable_observer()
    quantizer.observer._ensure_initialized(torch.empty(0, 128, device=DEV))
    assert not quantizer.observer.locked and not quantizer.observer.initialized
    weight = torch.randn(64, 128, device=DEV)
    quantizer(weight)
    assert quantizer.observer.locked
    reference = _calibrated_quantizer(spec, weight)
    assert all(
        torch.equal(a, b) for a, b in zip(_qparams(quantizer.observer), _qparams(reference.observer), strict=True)
    )


def test_clamp_inclusive_grad():
    """The values on the bounds keep a gradient of 1, as the clip mask of the kernels, whatever the gradient of
    ``torch.clamp`` there (0 from torch 2.14); the forward is ``torch.clamp``."""
    x = torch.tensor([-1.0, 0.0, 0.5, 15.0, 16.0, float("nan")], requires_grad=True)
    out = clamp_inclusive_grad(x, 0, 15)
    out.backward(torch.ones_like(out))
    torch.testing.assert_close(out, x.detach().clamp(0, 15), equal_nan=True)
    assert torch.equal(x.grad, torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0, 0.0]))


@require_torch_cuda
def test_learned_affine_gradients():
    """Per group, learned scale and zero point: the gradients of the extended LSQ kernel (``grad_factor=1``) against
    autograd through the same formula with STE rounding."""
    torch.manual_seed(15)
    weight = torch.randn(64, 128, device=DEV)
    qat_spec = QATSpec(learn_scale=True, scale_parametrization="linear", learn_zero_point=True)
    quantizer = _calibrated_quantizer(_affine_spec(QSchemeType.per_group, Dtype.uint4, qat_spec), weight)
    observer = quantizer.observer
    with torch.no_grad():
        observer.scale_param.mul_(0.8)  # clip some values
    weight_kernel, weight_autograd = _leaf(weight), _leaf(weight)
    scale, zero_point = _leaf(observer.scale_param.data), _leaf(observer.zero_point_param.data)
    out_kernel = quantizer(weight_kernel)

    def ste(t: torch.Tensor) -> torch.Tensor:
        return (t.round() - t).detach() + t

    groups = weight_autograd.reshape(64, -1, GROUP_SIZE)
    group_scale, group_zero_point = scale.unsqueeze(-1), ste(zero_point).unsqueeze(-1)
    codes = clamp_inclusive_grad(ste(groups / group_scale) + group_zero_point, observer.quant_min, observer.quant_max)
    out_autograd = ((codes - group_zero_point) * group_scale).reshape(64, 128)
    grad_output = torch.randn_like(out_kernel)
    out_kernel.backward(grad_output)
    out_autograd.backward(grad_output)
    torch.testing.assert_close(out_kernel, out_autograd, rtol=0, atol=1e-6)
    # Kernel: the clip mask times the output gradient. Autograd: (g * s) / s, exact up to fp32 rounding.
    in_range = (codes == (ste(groups / group_scale) + group_zero_point)).reshape(64, 128)
    assert torch.equal(weight_kernel.grad, grad_output * in_range)
    torch.testing.assert_close(weight_kernel.grad, weight_autograd.grad, rtol=1e-6, atol=0)
    # LSQ gradient (round(x/s) - x/s in range) is the STE gradient of the formula: same terms summed over a group of
    # 32 in another order and form (fp32 rounding, with cancellation for groups whose gradient is close to 0).
    torch.testing.assert_close(observer.scale_param.grad, scale.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(observer.zero_point_param.grad, zero_point.grad, rtol=1e-5, atol=1e-5)


def _lsq_two_channels(zero_point: list[float], integer_zero_point: bool):
    x = _leaf(torch.tensor([[2.6], [2.5]], device=DEV))
    scale = _leaf(torch.ones(2, device=DEV))
    zero_point = _leaf(torch.tensor(zero_point, device=DEV))
    rounding = RoundType.half_even.value
    out = lsq_quantize(x, scale, zero_point, 1.0, 0, 3, Dtype.uint2.value, 0, rounding, None, integer_zero_point)
    out.backward(torch.ones_like(out))
    return out, x.grad, scale.grad, zero_point.grad


@require_torch_cuda
def test_lsq_backward_follows_forward_code():
    """The clip mask and the gradients follow the forward code: ``round(x / s + zp)`` for a float zero point,
    ``round(x / s) + zp`` for an integer (learned) one. Float, channel 0, fractional zero point: 2.6 + 0.25 rounds to 3,
    in range (3 + 0.25 would be clipped). Channel 1, half-even tie with an odd zero point: 2.5 + 1 rounds to 4, clipped
    as a float zero point, while the integer code 2 + 1 is in range."""
    out, x_grad, scale_grad, zero_point_grad = _lsq_two_channels([0.25, 1.0], integer_zero_point=False)
    assert torch.equal(out, torch.tensor([[2.75], [2.0]], device=DEV))
    assert torch.equal(x_grad, torch.tensor([[1.0], [0.0]], device=DEV))
    two_point_six = torch.tensor(2.6, device=DEV)
    # (round(x/s + zp) - zp) - x/s, quant_max - zp
    assert torch.equal(scale_grad, torch.stack([2.75 - two_point_six, torch.tensor(2.0, device=DEV)]))
    assert torch.equal(zero_point_grad, torch.tensor([0.0, -1.0], device=DEV))

    out, x_grad, scale_grad, zero_point_grad = _lsq_two_channels([0.0, 1.0], integer_zero_point=True)
    assert torch.equal(out, torch.tensor([[3.0], [2.0]], device=DEV))
    assert torch.equal(x_grad, torch.tensor([[1.0], [1.0]], device=DEV))
    # round(x/s) - x/s
    assert torch.equal(scale_grad, torch.stack([3.0 - two_point_six, torch.tensor(-0.5, device=DEV)]))
    assert torch.equal(zero_point_grad, torch.tensor([0.0, 0.0], device=DEV))


@require_torch_cuda
@pytest.mark.parametrize(
    "spec",
    [
        _affine_spec(QSchemeType.per_tensor, Dtype.uint4, QATSpec(learn_scale=True, learn_zero_point=True)),
        _affine_spec(QSchemeType.per_channel, Dtype.int8, QATSpec(learn_scale=True)),
        _affine_spec(QSchemeType.per_group, Dtype.uint4, QATSpec(learn_scale=True, learn_zero_point=True)),
    ],
    ids=["tensor", "channel", "group"],
)
def test_eval_forward_matches_frozen(spec):
    """After training steps, the eval forward of a learned affine quantizer is the frozen quantizer (standard kernel)."""
    torch.manual_seed(16)
    weight = torch.randn(64, 128, device=DEV)
    quantizer = _calibrated_quantizer(spec, weight)
    optimizer = torch.optim.SGD(get_learnable_qparams(quantizer), lr=1e-2)
    for _ in range(2):
        optimizer.zero_grad()
        (quantizer(weight) - weight).pow(2).sum().backward()
        optimizer.step()
    quantizer.eval()
    with torch.no_grad():
        out = quantizer(weight)
        frozen = quantizer.to_frozen_module(frozen_params=False)
        assert torch.equal(frozen(weight), out)


@require_torch_cuda
def test_standard_quantizer_class():
    """Learned qparams live in the observer of the standard static quantizer: PTQ quantizers are unchanged."""
    from quark.torch.quantization.tensor_quantize import FrozenScaledFakeQuantize, StaticScaledFakeQuantize

    torch.manual_seed(7)
    weight = torch.randn(64, 128, device=DEV)
    learned = _affine_spec(QSchemeType.per_group, Dtype.uint4, QATSpec(learn_scale=True))
    quantizer = _calibrated_quantizer(learned, weight)
    assert type(quantizer) is StaticScaledFakeQuantize
    assert {name for name, _ in quantizer.named_parameters()} == {"observer.log_scale"}
    assert get_learnable_qparams(quantizer) == [quantizer.observer.log_scale]

    ptq = _calibrated_quantizer(_per_group_spec(Dtype.uint4, None, ZeroPointType.int32), weight)
    assert type(ptq) is StaticScaledFakeQuantize and not isinstance(ptq.observer, LearnedQParamsObserver)
    assert list(ptq.parameters()) == [] and get_learnable_qparams(ptq) == []

    frozen = quantizer.to_frozen_module(frozen_params=False)
    assert isinstance(frozen, FrozenScaledFakeQuantize) and frozen.quant_spec.qat_spec is None

    # Validated in the config: the options need a learned observer.
    with pytest.raises(ValueError, match="require a learned observer_cls"):
        _per_group_spec(qat_spec=QATSpec(learn_scale=True))
    # Validated in the observer.
    with pytest.raises(ValueError, match="is_dynamic=False"):
        FakeQuantizeBase.get_fake_quantize(dataclasses.replace(learned, is_dynamic=True))
    with pytest.raises(ValueError, match="integer dtypes"):
        FakeQuantizeBase.get_fake_quantize(dataclasses.replace(learned, dtype=Dtype.fp8_e4m3))
    with pytest.raises(ValueError, match="learned float zero points are not supported"):
        FakeQuantizeBase.get_fake_quantize(
            dataclasses.replace(
                learned,
                zero_point_type=ZeroPointType.float32,
                qat_spec=QATSpec(learn_scale=True, learn_zero_point=True),
            )
        )
    with pytest.raises(ValueError, match="does not support QATSpec options"):
        FakeQuantizeBase.get_fake_quantize(
            dataclasses.replace(_lsq_spec(QSchemeType.per_tensor), qat_spec=QATSpec(learn_scale=True))
        )


@pytest.mark.parametrize(
    "qat_spec",
    [
        QATSpec(learn_scale=True, scale_parametrization="linear", learn_zero_point=True),
        TQTSpec(threshold_init_meth=TQTThresholdInitMeth._3SD),
    ],
    ids=["learned", "tqt"],
)
def test_qat_spec_serialization(qat_spec):
    """``QTensorConfig.to_dict`` / ``from_dict`` keep the ``QATSpec`` (and its subclass); without it the dictionary is
    unchanged."""
    spec = _affine_spec(QSchemeType.per_group, Dtype.uint4, qat_spec)
    restored = QTensorConfig.from_dict(spec.to_dict())
    assert type(restored.qat_spec) is type(qat_spec) and restored.qat_spec == qat_spec
    assert "qat_spec" not in _affine_spec(QSchemeType.per_group, Dtype.uint4, None).to_dict()


@require_torch_cuda
def test_config_and_checkpoint_round_trip():
    """A quantizer built from the serialized configuration loads the checkpoint of the trained one (same learned
    parameters, ``log_scale``) and gives the same output."""
    torch.manual_seed(17)
    spec = _affine_spec(QSchemeType.per_group, Dtype.uint4, QATSpec(learn_scale=True, learn_zero_point=True))
    weight = torch.randn(64, 128, device=DEV)
    trained = _calibrated_quantizer(spec, weight)
    optimizer = torch.optim.SGD(get_learnable_qparams(trained), lr=1e-2)
    for _ in range(2):
        optimizer.zero_grad()
        (trained(weight) - weight).pow(2).sum().backward()
        optimizer.step()
    restored = FakeQuantizeBase.get_fake_quantize(QTensorConfig.from_dict(spec.to_dict()), device=DEV)
    restored.load_state_dict(trained.state_dict())
    assert {name for name, _ in restored.named_parameters()} == {"observer.log_scale", "observer.zero_point_param"}
    with torch.no_grad():
        assert torch.equal(restored(weight), trained(weight))


# =====================================================================================================================
# Training with a plain HF Trainer
# =====================================================================================================================
def _tiny_llama():
    from transformers import LlamaConfig, LlamaForCausalLM

    llama_config = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(12)
    return llama_config, LlamaForCausalLM(llama_config).to(DEV, torch.bfloat16)


def _qconfig():
    from quark.torch.quantization.config.config import QConfig

    return QConfig(
        global_quant_config=QLayerConfig(
            weight=_affine_spec(QSchemeType.per_group, Dtype.uint4, QATSpec(learn_scale=True))
        ),
        exclude=["*lm_head*", "*embed_tokens*"],
    )


@require_torch_cuda
def test_trainer_learned_scale():
    """Learned scale trained with a plain HF ``Trainer`` (as in ``test_rotation.py``). As in
    ``train_rotation.py``, the optimizer (with its own learning rate for the quantization parameters) is built by the
    user from ``get_learnable_qparams`` and passed as ``optimizers=(optimizer, None)``. The frozen model is then
    exported and imported back with the trained scales."""
    import datasets
    from transformers import LlamaForCausalLM, Trainer, TrainingArguments, default_data_collator

    from quark.torch import ModelQuantizer, export_safetensors, import_model_from_safetensors

    llama_config, model = _tiny_llama()
    model = model.float()
    model_quantizer = ModelQuantizer(_qconfig())
    model = model_quantizer.quantize_model(model)

    qparams = get_learnable_qparams(model)
    qparam_ids = {id(p) for p in qparams}
    weights = [param for param in model.parameters() if param.requires_grad and id(param) not in qparam_ids]
    assert sorted(name for name, param in model.named_parameters() if id(param) in qparam_ids) == sorted(
        name for name, _ in model.named_parameters() if name.endswith(".log_scale")
    )
    assert len(qparams) > 0
    optimizer = torch.optim.AdamW([{"params": weights, "lr": 1e-4}, {"params": qparams, "lr": 1e-2}], weight_decay=0.0)
    qparams_init = [p.detach().clone() for p in qparams]

    torch.manual_seed(0)
    ids = torch.randint(0, 256, (4, 32))
    train_data = datasets.Dataset.from_dict({"input_ids": ids, "labels": ids.clone()})
    with torch.no_grad():
        notrain_loss = model(ids.to(DEV), labels=ids.to(DEV)).loss.item()

    with tempfile.TemporaryDirectory() as tmpdir:
        args = TrainingArguments(
            output_dir=tmpdir, per_device_train_batch_size=4, max_steps=20, save_strategy="no", report_to=[]
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=train_data,
            data_collator=default_data_collator,
            optimizers=(optimizer, None),
        )
        trainer.train()

    assert all(not torch.equal(param, param_init) for param, param_init in zip(qparams, qparams_init, strict=True))
    model.eval()
    with torch.no_grad():
        train_loss = model(ids.to(DEV), labels=ids.to(DEV)).loss.item()
        assert train_loss < notrain_loss

        model = model_quantizer.freeze(model)
        frozen_loss = model(ids.to(DEV), labels=ids.to(DEV)).loss.item()
    assert frozen_loss == train_loss

    with tempfile.TemporaryDirectory() as tmpdir:
        export_safetensors(model, tmpdir)
        imported = import_model_from_safetensors(LlamaForCausalLM(llama_config), tmpdir).to(DEV)
    imported.eval()
    with torch.no_grad():
        for name, module in model.named_modules():
            if getattr(module, "_weight_quantizer", None) is not None:
                imported_module = imported.get_submodule(name)
                torch.testing.assert_close(
                    imported_module._get_qweight(imported_module.weight), module._weight_quantizer(module.weight)
                )
        imported_loss = imported(ids.to(DEV), labels=ids.to(DEV)).loss.item()
    torch.testing.assert_close(imported_loss, frozen_loss)
