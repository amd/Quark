#
# Copyright (C) 2023, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark's fake-quantize kernels and their Dynamo set-up in ``quark.torch.kernel``, called directly.

The fake-quantize modules built on them are tested in ``test_for_torch/test_tensor_quantize.py``.
"""

import quark.torch.kernel  # noqa

import pytest
import torch
from torch import ops
from torch._inductor import config as inductor_config

from quark.common.utils.import_utils import is_triton_available
from quark.common.utils.testing_utils import PatchEverywhere, torch_device
from quark.torch.kernel import dequant_fp8_e4m3, dequant_fp8_e5m2, quant_fp8_e4m3, quant_fp8_e5m2
from quark.torch.kernel.hw_emulation import hw_emulation_interface
from quark.torch.quantization.config.type import RoundType
from quark.torch.utils import QUARK_TORCH_COMPILE_MODE

# Any values in [0, 1) do: the FP8 round trip is checked against its own QDQ op and a loose L1 bound.
input_tensor = torch.rand(10, 10, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize(
    "zero_point, dtype",
    [(9, torch.int32), (9.0, torch.float32), (2.3, torch.float32)],
)
def test_fake_quantize_per_channel_affine_matches_torch_zero_point_dtype(zero_point, dtype):
    """Regression: the rounding order must follow the zero point dtype, as in `torch.fake_quantize_per_channel_affine`."""
    inputs = torch.tensor([[4.5, 5.5, 6.5, 3.5, 0.3, 1.7]], device=torch_device)
    scale = torch.ones(6, device=torch_device)
    zp = torch.full((6,), zero_point, dtype=dtype, device=torch_device)

    expected = torch.fake_quantize_per_channel_affine(inputs, scale, zp, 1, 0, 31)  # type: ignore[attr-defined]
    actual = hw_emulation_interface.fake_quantize_per_channel_affine(inputs, scale, zp, 1, 0, 31)
    assert torch.equal(actual, expected), f"{actual.tolist()} != {expected.tolist()}"

    # `QUARK_AWQ_MEMORY_OPTIMIZATION` takes a different code path and must give the same result.
    with PatchEverywhere("QUARK_AWQ_MEMORY_OPTIMIZATION", True):
        guarded = hw_emulation_interface.fake_quantize_per_channel_affine(inputs, scale, zp, 1, 0, 31)
    assert torch.equal(guarded, expected), f"{guarded.tolist()} != {expected.tolist()}"


def test_clipped_ste_per_channel_float_zero_point_follows_forward():
    """Regression: the clipped-STE mask adds a float zero point before rounding, as the per-channel forward does:
    round(12.9 + 2.3) = 15 and round(-2.6 + 2.3) = 0 are in [0, 15] (round-then-add would clip both)."""
    x = torch.tensor([[12.9, -2.6, 5.0]], device=torch_device, requires_grad=True)
    scale = torch.ones(1, device=torch_device)
    zero_point = torch.full((1,), 2.3, device=torch_device)
    out = quark.torch.kernel.scaled_fake_quantize(
        "uint4", x, scale, zero_point, 0, 1, 0, 15, RoundType.half_even.value, "per_channel", "None", True
    )
    out.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


@pytest.mark.skipif(
    not hasattr(inductor_config, "unsafe_marked_cacheable_functions"), reason="Requires PyTorch >= 2.8."
)
@pytest.mark.skipif(
    torch.device(torch_device).type != "cpu" and not is_triton_available(),
    reason="torch.compile on a GPU needs Triton (absent on Windows)",
)
def test_compiled_fake_quantize_ignores_cache_of_old_rounding(tmp_path, monkeypatch):
    """Regression: a TorchInductor cache warmed by the previous version, which rounded before adding a float zero
    point, must not be served: uint2, scale 0.1 and zero point 1.5 give 0 -> (round(0 + 1.5) - 1.5) * 0.1 = 0.05."""
    from torch._inductor.runtime.cache_dir_utils import temporary_cache_dir  # PyTorch >= 2.8

    def round_then_add(inputs, scale, zero_point, axis, quant_min, quant_max):
        q = torch.clamp(torch.round(inputs / scale[:, None]) + zero_point[:, None], quant_min, quant_max)
        return (q - zero_point[:, None]) * scale[:, None]

    x = torch.zeros(4, 1, device=torch_device)
    scale = torch.full((4,), 0.1, device=torch_device)
    zero_point = torch.full((4,), 1.5, device=torch_device)
    args = ("uint2", x, scale, zero_point, 0, 1, 0, 3, RoundType.half_even.value, "per_channel", "None")

    with temporary_cache_dir(str(tmp_path)):
        torch._dynamo.reset()
        with monkeypatch.context() as m:
            m.setattr(hw_emulation_interface, "fake_quantize_per_channel_affine", round_then_add)
            # `scaled_fake_quantize_compiled` as defined by the previous version.
            old_compiled = torch.compile(
                quark.torch.kernel.scaled_fake_quantize, mode=QUARK_TORCH_COMPILE_MODE, fullgraph=True
            )
            assert torch.equal(old_compiled(*args), torch.zeros_like(x))
        torch._dynamo.reset()
        out = quark.torch.kernel.scaled_fake_quantize_compiled(*args)
        torch._dynamo.reset()
    torch.testing.assert_close(out, torch.full_like(x, 0.05))


def test_fake_quantize_per_channel_affine_guard_fake_tensor():
    from torch._subclasses.fake_tensor import FakeTensorMode  # type: ignore[reportMissingImports]

    with FakeTensorMode():
        fake_input = torch.empty(2, 3)
        fake_scale = torch.ones(3)
        fake_zero_point = torch.zeros(3, dtype=torch.int32)
        output = torch.ops.torch_guard.fake_quantize_per_channel_affine_guard(
            fake_input, fake_scale, fake_zero_point, 1, -128, 127
        )

    assert output.shape == fake_input.shape
    assert output.device == fake_input.device


@pytest.mark.parametrize(
    "quant_func,dequant_func,qdq_op,scale",
    [
        (quant_fp8_e4m3, dequant_fp8_e4m3, ops.quark.quant_dequant_fp8_e4m3, None),
        (quant_fp8_e4m3, dequant_fp8_e4m3, ops.quark.quant_dequant_fp8_e4m3, 1.0),
        (quant_fp8_e5m2, dequant_fp8_e5m2, ops.quark.quant_dequant_fp8_e5m2, None),
        (quant_fp8_e5m2, dequant_fp8_e5m2, ops.quark.quant_dequant_fp8_e5m2, 1.0),
    ],
)
def test_fp8_qdq_functions(quant_func, dequant_func, qdq_op, scale):
    w = torch.nn.Parameter(input_tensor, requires_grad=True)
    wq = quant_func(w, scale)
    wr = dequant_func(wq, scale)
    loss = torch.nn.functional.l1_loss(wr, input_tensor.to(torch.float16))
    assert loss < 0.05
    loss.backward()
    assert w.grad is not None
    wd = qdq_op(input_tensor).to(torch.float16)
    assert torch.all(torch.isclose(wd, wr))


def test_raise_dynamo_recompilation_limits_lifts_pytorch_defaults():
    """Every limit still sitting at its PyTorch default is raised to the target."""
    defaults = hw_emulation_interface.TORCH_DEFAULT_LIMITS
    assert defaults, "expected torch>=2.5 to expose Dynamo recompilation limits"

    with torch._dynamo.config.patch(**defaults):
        hw_emulation_interface.raise_dynamo_recompilation_limits(target_limit=4096)

        for name in defaults:
            assert getattr(torch._dynamo.config, name) == 4096


def test_raise_dynamo_recompilation_limits_reports_but_keeps_a_too_small_user_limit(monkeypatch):
    """A limit the user chose is never overridden, only reported when it is below what
    `scaled_fake_quantize` needs."""
    defaults = hw_emulation_interface.TORCH_DEFAULT_LIMITS
    warnings = []
    monkeypatch.setattr(hw_emulation_interface.logger, "warning", lambda message, *a, **kw: warnings.append(message))

    with torch._dynamo.config.patch(**dict.fromkeys(defaults, 3)):
        hw_emulation_interface.raise_dynamo_recompilation_limits(target_limit=4096)

        for name in defaults:
            assert getattr(torch._dynamo.config, name) == 3

    assert len(warnings) == len(defaults)
    for name in defaults:
        assert any(f"{name}=3" in warning for warning in warnings)


def test_raise_dynamo_recompilation_limits_leaves_a_generous_user_limit_alone(monkeypatch):
    """A user limit already above the target is neither lowered nor warned about."""
    defaults = hw_emulation_interface.TORCH_DEFAULT_LIMITS
    warnings = []
    monkeypatch.setattr(hw_emulation_interface.logger, "warning", lambda message, *a, **kw: warnings.append(message))

    with torch._dynamo.config.patch(**dict.fromkeys(defaults, 9999)):
        hw_emulation_interface.raise_dynamo_recompilation_limits(target_limit=4096)

        for name in defaults:
            assert getattr(torch._dynamo.config, name) == 9999

    assert warnings == []
