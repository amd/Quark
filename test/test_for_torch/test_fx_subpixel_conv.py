#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Optional subpixel conversion and PyTorch preparation semantics."""

import copy
import functools

import pytest
import torch
from torch.nn import functional as F

from quark.common.utils.import_utils import export_for_training
from quark.common.utils.testing_utils import torch_device
from quark.torch import ModelQuantizer
from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig
from quark.torch.quantization.config.type import Dtype, QSchemeType, QuantizationMode, RoundType, ScaleType
from quark.torch.quantization.graph.optimization.pre_quant.subpixel_conv import ConvertUpsampleConvToSubpixelConv
from quark.torch.quantization.graph.optimization.utils import get_quantizer_powof2_scale_pos, is_quantizer_node
from quark.torch.quantization.graph.processor.processor import freeze_model, prepare_quant_model
from quark.torch.quantization.nn.modules.quantize_conv import QuantConv2d
from quark.torch.quantization.nn.modules.quantize_conv_bn_fused import QuantizedConvBatchNorm2d
from quark.torch.quantization.observer.observer import PerTensorMinMaxObserver, PerTensorPowOf2MinMaxObserver
from quark.torch.quantization.tensor_quantize import ScaledFakeQuantize


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(4)
    yield
    torch.set_num_threads(previous)


class UpConv(torch.nn.Module):
    def __init__(
        self,
        mode="zeros",
        groups=1,
        bias=True,
        dtype=torch.float32,
        frozen=False,
        scale=2,
        stride=1,
        kernel=3,
        dilation=1,
        fill=0,
        size=None,
    ):
        super().__init__()
        self.conv = torch.nn.Conv2d(
            4,
            8,
            kernel,
            padding=kernel // 2 if mode == "zeros" else 0,
            groups=groups,
            bias=bias,
            dtype=dtype,
            stride=stride,
            dilation=dilation,
        )
        self.conv.requires_grad_(not frozen)
        self.mode, self.scale, self.fill, self.size = mode, scale, fill, size

    def forward(self, x):
        x = F.interpolate(x, size=self.size, scale_factor=None if self.size else self.scale, mode="nearest")
        if self.mode != "zeros":
            x = F.pad(x, (1, 1, 1, 1), mode=self.mode, value=self.fill if self.mode == "constant" else None)
        return self.conv(x)


def export(model, example=None, **kwargs):
    if example is None:
        example = torch.randn(1, 4, 5, 7, dtype=next(model.parameters()).dtype)
    return export_for_training(model.eval(), (example,), **kwargs).module(), example


def ops(model, op):
    return [n for n in model.graph.nodes if n.op == "call_function" and n.target == op]


def config(enabled=False, quantized=False, observer=PerTensorMinMaxObserver):
    spec = QTensorConfig(
        dtype=Dtype.int8,
        qscheme=QSchemeType.per_tensor,
        observer_cls=observer,
        symmetric=True,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    bias = spec if observer is PerTensorPowOf2MinMaxObserver else None
    layer = (
        QLayerConfig(input_tensors=spec, output_tensors=spec, weight=spec, bias=bias) if quantized else QLayerConfig()
    )
    return QConfig(global_quant_config=layer, quant_mode=QuantizationMode.fx_graph_mode, enable_subpixel_conv=enabled)


@pytest.mark.parametrize("mode", ["zeros", "constant", "replicate"])
@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("bias", [True, False])
def test_float_conversion(mode, groups, bias):
    graph, x = export(UpConv(mode, groups, bias))
    original = copy.deepcopy(graph)
    rng = torch.get_rng_state().clone()
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert torch.equal(rng, torch.get_rng_state())
    assert len(ops(graph, torch.ops.aten.pixel_shuffle.default)) == 1
    assert not ops(graph, torch.ops.aten.upsample_nearest2d.vec)
    torch.testing.assert_close(graph(x), original(x), atol=2e-6, rtol=2e-5)
    assert graph(x).is_contiguous()
    conv = ops(graph, torch.ops.aten.conv2d.default)[0]
    assert conv.args[6] == groups
    assert tuple(conv.meta["val"].shape) == (1, 32, 6, 8)
    graph.graph.lint()
    state = str(graph.graph)
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert str(graph.graph) == state


@pytest.mark.parametrize("dtype,tolerance", [(torch.float64, 1e-12), (torch.float16, 3e-3), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize("frozen", [True, False])
def test_dtype_device_and_trainability(dtype, tolerance, frozen):
    graph, x = export(UpConv(dtype=dtype, frozen=frozen))
    reference = graph(x)
    ConvertUpsampleConvToSubpixelConv()(graph)
    new_parameters = [p for n, p in graph.named_parameters() if n.startswith("_subpixel_")]
    assert new_parameters
    assert all(p.dtype == dtype and p.device == x.device and p.requires_grad == (not frozen) for p in new_parameters)
    torch.testing.assert_close(graph(x), reference, atol=tolerance, rtol=tolerance)


def test_output_view_and_branches_keep_dense_layout():
    class Model(UpConv):
        def forward(self, x):
            y = super().forward(x)
            return y.view(-1), y + 1

    graph, x = export(Model())
    expected = graph(x)
    ConvertUpsampleConvToSubpixelConv()(graph)
    for actual, reference in zip(graph(x), expected, strict=True):
        torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"scale": 3},
        {"size": (9, 14)},
        {"stride": 2},
        {"kernel": 5},
        {"dilation": 2},
        {"mode": "reflect"},
        {"mode": "constant", "fill": 1},
    ],
)
def test_unsupported_patterns_unchanged(kwargs):
    graph, _ = export(UpConv(**kwargs))
    before = str(graph.graph)
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert str(graph.graph) == before


@pytest.mark.parametrize("branch", ["resize", "pad", "weight", "bias"])
def test_reused_values_are_not_reparameterized(branch):
    class Model(UpConv):
        def forward(self, x):
            up = F.interpolate(x, scale_factor=2, mode="nearest")
            padded = F.pad(up, (1, 1, 1, 1), mode="replicate")
            y = self.conv(padded)
            extra = {"resize": up, "pad": padded, "weight": self.conv.weight, "bias": self.conv.bias}[branch]
            return y, extra

    graph, _ = export(Model(mode="replicate"))
    before = str(graph.graph)
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert str(graph.graph) == before


def test_aliased_parameter_storage_is_not_split():
    class Model(UpConv):
        def __init__(self):
            super().__init__()
            self.alias = torch.nn.Parameter(self.conv.weight.detach())

        def forward(self, x):
            return super().forward(x), self.alias * 2

    graph, _ = export(Model())
    before = str(graph.graph)
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert str(graph.graph) == before


@pytest.mark.parametrize("pattern", ["conv", "con*"])
def test_excluded_modules_are_not_converted(pattern):
    graph, _ = export(UpConv())
    before = str(graph.graph)
    ConvertUpsampleConvToSubpixelConv([pattern])(graph)
    assert str(graph.graph) == before


def test_skip_quant_scope_is_preserved():
    graph, _ = export(UpConv())
    ops(graph, torch.ops.aten.conv2d.default)[0].meta["skip_quant"] = True
    before = str(graph.graph)
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert str(graph.graph) == before


def test_dynamic_shapes_are_not_specialized():
    model = UpConv()
    graph, _ = export(model, dynamic_shapes=({2: torch.export.Dim("height", min=2, max=16)},))
    before = str(graph.graph)
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert str(graph.graph) == before


@pytest.mark.parametrize("parameter_name", ["weight", "bias"])
def test_mutable_buffer_weights_or_bias_are_not_frozen(parameter_name):
    model = UpConv()
    value = getattr(model.conv, parameter_name).detach().clone()
    delattr(model.conv, parameter_name)
    model.conv.register_buffer(parameter_name, value)
    graph, x = export(model)
    before = str(graph.graph)
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert str(graph.graph) == before
    with torch.no_grad():
        getattr(model.conv, parameter_name).add_(0.1)
    torch.testing.assert_close(graph(x), model(x))


def test_explicit_two_pixel_padding_is_not_converted():
    class Model(UpConv):
        def forward(self, x):
            return self.conv(F.pad(F.interpolate(x, scale_factor=2, mode="nearest"), (2, 2, 2, 2), mode="replicate"))

    graph, x = export(Model(mode="replicate"))
    reference = graph(x)
    before = str(graph.graph)
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert str(graph.graph) == before
    torch.testing.assert_close(graph(x), reference)


@pytest.mark.parametrize("metadata", ["missing", "pad_missing", "channels", "output_shape", "output_layout"])
def test_missing_or_stale_export_metadata_is_not_trusted(metadata):
    graph, x = export(UpConv(mode="replicate" if metadata == "pad_missing" else "zeros"))
    conv = ops(graph, torch.ops.aten.conv2d.default)[0]
    resize = ops(graph, torch.ops.aten.upsample_nearest2d.vec)[0]
    if metadata == "missing":
        resize.args[0].meta.pop("val")
    elif metadata == "pad_missing":
        ops(graph, torch.ops.aten.pad.default)[0].meta.pop("val")
    elif metadata == "channels":
        resize.args[0].meta["val"] = resize.args[0].meta["val"].new_empty((1, 5, 5, 7))
    elif metadata == "output_shape":
        conv.meta["val"] = conv.meta["val"].new_empty((1, 8, 9, 14))
    else:
        conv.meta["val"] = conv.meta["val"].transpose(-1, -2).contiguous().transpose(-1, -2)
    reference = graph(x)
    before = str(graph.graph)
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert str(graph.graph) == before
    torch.testing.assert_close(graph(x), reference)


@pytest.mark.parametrize("bad_value", [float("inf"), float("nan"), 60000])
def test_nonfinite_or_overflowing_weights_are_skipped(bad_value):
    model = UpConv(dtype=torch.float16)
    with torch.no_grad():
        model.conv.weight.fill_(bad_value)
    graph, _ = export(model)
    before = str(graph.graph)
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert str(graph.graph) == before


@pytest.mark.parametrize("kind", ["default", "vec_size", "replication_pad", "constant_pad", "kwargs"])
def test_aten_overloads(kind):
    mode = "replicate" if kind == "replication_pad" else "constant" if kind == "constant_pad" else "zeros"
    graph, x = export(UpConv(mode=mode))
    resize = ops(graph, torch.ops.aten.upsample_nearest2d.vec)[0]
    if kind == "default":
        resize.target = torch.ops.aten.upsample_nearest2d.default
        resize.args = (resize.args[0], [10, 14])
    elif kind == "vec_size":
        resize.args = (resize.args[0], [10, 14], None)
    elif kind == "kwargs":
        value = resize.args[0]
        resize.args = ()
        resize.kwargs = {"input": value, "output_size": None, "scale_factors": [2.0, 2.0]}
    elif kind in ("replication_pad", "constant_pad"):
        pad = ops(graph, torch.ops.aten.pad.default)[0]
        pad.target = (
            torch.ops.aten.replication_pad2d.default
            if kind == "replication_pad"
            else torch.ops.aten.constant_pad_nd.default
        )
        pad.args = (pad.args[0], pad.args[1])
    graph.recompile()
    reference = graph(x)
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert ops(graph, torch.ops.aten.pixel_shuffle.default)
    torch.testing.assert_close(graph(x), reference)


def test_parameter_names_do_not_collide():
    graph, x = export(UpConv())
    graph.register_parameter("_subpixel_conv2d_weight", torch.nn.Parameter(torch.ones(1)))
    reference = graph(x)
    ConvertUpsampleConvToSubpixelConv()(graph)
    assert hasattr(graph, "_subpixel_conv2d_weight_1")
    torch.testing.assert_close(graph(x), reference)


def test_default_disabled_and_config_round_trip():
    cfg = config()
    assert cfg.enable_subpixel_conv is False
    assert "enable_subpixel_conv" not in cfg.to_dict()
    assert QConfig.from_dict(cfg.to_dict()).enable_subpixel_conv is False
    enabled = config(True)
    assert QConfig.from_dict(enabled.to_dict()).enable_subpixel_conv is True
    graph, x = export(UpConv())
    expected = graph(x)
    prepared = prepare_quant_model(graph, cfg)
    assert not ops(prepared, torch.ops.aten.pixel_shuffle.default)
    assert any(isinstance(m, QuantConv2d) and m.kernel_size == (3, 3) for m in prepared.modules())
    torch.testing.assert_close(prepared(x), expected)


def test_invalid_config_is_rejected():
    with pytest.raises(ValueError, match="fx_graph_mode"):
        QConfig(global_quant_config=QLayerConfig(), enable_subpixel_conv=True)
    with pytest.raises(TypeError, match="bool"):
        QConfig(global_quant_config=QLayerConfig(), enable_subpixel_conv="false")


def test_preparation_preserves_frozen_parameters_and_original_model():
    model = UpConv(frozen=True)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    graph, x = export(model)
    prepared = prepare_quant_model(graph, config(True))
    conv = next(m for m in prepared.modules() if isinstance(m, QuantConv2d))
    assert not conv.weight.requires_grad and not conv.bias.requires_grad
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name])
    torch.testing.assert_close(prepared(x), model(x), atol=2e-6, rtol=2e-5)


def test_channels_last_output_layout():
    model = UpConv().to(memory_format=torch.channels_last)
    x = torch.rand(1, 4, 5, 7).to(memory_format=torch.channels_last)
    graph, x = export(model, x)
    expected = graph(x)
    ConvertUpsampleConvToSubpixelConv()(graph)
    actual = graph(x)
    assert actual.is_contiguous(memory_format=torch.channels_last)
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(torch.device(torch_device).type != "cuda", reason="requires CUDA or ROCm")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_gpu_conversion_preserves_device(dtype):
    graph, x = export(
        UpConv(mode="replicate", groups=4, dtype=dtype).to(torch_device),
        torch.rand(1, 4, 5, 7, dtype=dtype, device=torch_device),
    )
    expected = graph(x)
    ConvertUpsampleConvToSubpixelConv()(graph)
    actual = graph(x)
    assert actual.device == x.device and actual.dtype == dtype
    assert all(p.device == x.device for p in graph.parameters())
    torch.testing.assert_close(
        actual, expected, atol=2e-3 if dtype == torch.float16 else 1e-6, rtol=2e-3 if dtype == torch.float16 else 1e-5
    )


@pytest.mark.parametrize("legacy", [False, True])
def test_both_fx_preparation_entrypoints(legacy):
    graph, x = export(UpConv(mode="replicate", groups=4))
    reference = graph(x)
    cfg = config(True)
    if legacy:
        # The legacy API imports ORT's ONNXModel at module scope.
        pytest.importorskip("onnxruntime")
        from quark.torch.quantization.graph.graph_modelquantizer import FxGraphQuantizer

        prepared = FxGraphQuantizer(cfg)._prepare_quantizable_model(graph, (x,))
    else:
        prepared = prepare_quant_model(graph, cfg)
    assert len(ops(prepared, torch.ops.aten.pixel_shuffle.default)) == 1
    conv = next(m for m in prepared.modules() if isinstance(m, QuantConv2d))
    assert conv.kernel_size == (2, 2) and conv.groups == 4 and conv.out_channels == 32
    torch.testing.assert_close(prepared(x), reference, atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize(
    "mode,groups,bias", [("zeros", 1, False), ("zeros", 4, True), ("replicate", 1, True), ("replicate", 4, False)]
)
def test_subpixel_preserves_following_batchnorm_fusion_and_training(mode, groups, bias):
    class UpConvBatchNorm(UpConv):
        def __init__(self):
            super().__init__(mode=mode, groups=groups, bias=bias)
            self.bn = torch.nn.BatchNorm2d(8)
            with torch.no_grad():
                self.bn.weight.copy_(torch.linspace(0.5, 1.5, 8))
                self.bn.bias.copy_(torch.linspace(-0.2, 0.2, 8))
                self.bn.running_mean.copy_(torch.linspace(-0.4, 0.4, 8))
                self.bn.running_var.copy_(torch.linspace(0.5, 1.5, 8))

        def forward(self, x):
            return self.bn(super().forward(x))

    graph, x = export(UpConvBatchNorm())
    reference = graph(x).detach()
    for enabled in (False, True):
        prepared = prepare_quant_model(copy.deepcopy(graph), config(enabled))
        fused_modules = [module for module in prepared.modules() if isinstance(module, QuantizedConvBatchNorm2d)]
        assert len(fused_modules) == 1
        assert not ops(prepared, torch.ops.aten.pixel_shuffle.default)
        fused = fused_modules[0]
        assert fused.kernel_size == (3, 3) and fused.out_channels == 8 and fused.groups == groups
        fused.eval()
        torch.testing.assert_close(prepared(x), reference, atol=2e-6, rtol=2e-5)

        fused.train()
        fused.update_bn_stats()
        running_mean = fused.bn.running_mean.clone()
        prepared(x).square().mean().backward()
        assert fused.weight.grad is not None and torch.isfinite(fused.weight.grad).all()
        assert fused.bn.weight.grad is not None and torch.isfinite(fused.bn.weight.grad).all()
        assert not torch.equal(fused.bn.running_mean, running_mean)

        fused.eval()
        reference_before_freeze = prepared(x).detach()
        frozen = freeze_model(prepared)
        assert fused.conv_bn_fused
        torch.testing.assert_close(frozen(x), reference_before_freeze, atol=2e-6, rtol=2e-5)


class UpConvAct(UpConv):
    def __init__(self, act, consumer=None, **kwargs):
        super().__init__(**kwargs)
        self.act = act
        self.consumer = consumer
        self.post = torch.nn.Conv2d(8, 3, 3, padding=1)

    def forward(self, x):
        y = super().forward(x)
        if self.act is not None:
            y = self.act(y)
        if self.consumer == "conv":
            return self.post(y)
        if self.consumer == "add":
            return y + y.sin()
        if self.consumer == "cat":
            return torch.cat([y, F.interpolate(x, scale_factor=2, mode="nearest")], dim=1)
        return y


@pytest.mark.parametrize(
    "act",
    [
        torch.nn.ReLU(),
        torch.nn.ReLU(inplace=True),
        torch.nn.ReLU6(),
        torch.nn.Hardtanh(-1.0, 2.0),
        torch.nn.LeakyReLU(0.1),
        torch.nn.Hardsigmoid(),
        torch.nn.Hardswish(),
        torch.nn.SiLU(),
        torch.nn.Sigmoid(),
        torch.nn.GELU(),
    ],
)
@pytest.mark.parametrize("mode", ["zeros", "replicate"])
def test_activation_stays_after_conv(act, mode):
    graph, x = export(UpConvAct(act, mode=mode))
    reference = graph(x)
    ConvertUpsampleConvToSubpixelConv()(graph)
    conv = ops(graph, torch.ops.aten.conv2d.default)[0]
    (user,) = conv.users
    assert user.target != torch.ops.aten.pixel_shuffle.default
    assert tuple(user.meta["val"].shape) == (1, 32, 6, 8)
    (shuffle,) = ops(graph, torch.ops.aten.pixel_shuffle.default)
    assert shuffle.args[0] is user
    graph.graph.lint()
    torch.testing.assert_close(graph(x), reference, atol=2e-6, rtol=2e-5)


class SharedConvOutput(UpConv):
    def forward(self, x):
        y = super().forward(x)
        return F.relu(y) + y * 0.5


@pytest.mark.parametrize("model", [UpConvAct(torch.nn.PReLU(8)), SharedConvOutput()])
def test_activation_is_not_moved(model):
    graph, x = export(model)
    reference = graph(x)
    ConvertUpsampleConvToSubpixelConv()(graph)
    conv = ops(graph, torch.ops.aten.conv2d.default)[0]
    assert [u.target for u in conv.users] == [torch.ops.aten.pixel_shuffle.default]
    graph.graph.lint()
    torch.testing.assert_close(graph(x), reference, atol=2e-6, rtol=2e-5)


def activation_scales(model):
    modules = [model.get_submodule(n.target) for n in model.graph.nodes if n.op == "call_module"]
    return sorted(m.scale.item() for m in modules if isinstance(m, ScaledFakeQuantize))


@pytest.mark.parametrize("act", [torch.nn.ReLU(), None])
@pytest.mark.parametrize("consumer", [None, "conv", "add", "cat"])
def test_quantizers_match_baseline(act, consumer):
    torch.manual_seed(0)
    graph, x = export(UpConvAct(act, consumer))
    baseline = ModelQuantizer(config(False, quantized=True)).quantize_model(copy.deepcopy(graph), [x])
    converted = ModelQuantizer(config(True, quantized=True)).quantize_model(graph, [x])
    assert ops(converted, torch.ops.aten.pixel_shuffle.default)
    if act is not None:
        conv = next(n for n in converted.graph.nodes if n.op == "call_module" and "conv" in str(n.target).lower())
        (user,) = conv.users
        assert user.target in (torch.ops.aten.relu.default, torch.ops.aten.relu_.default)
    # Shuffle and crop take the conv (+ activation) output quantizer, which calibrates on the
    # cropped tensor, so the activation quantizers and their scales match the model without the rewrite.
    torch.testing.assert_close(activation_scales(converted), activation_scales(baseline))


def pow2_conv_report(model):
    """Shift cut/bias of the first conv and the ops left by the pow2 post-quant passes."""
    conv = next(
        n for n in model.graph.nodes if n.op == "call_module" and isinstance(model.get_submodule(n.target), QuantConv2d)
    )
    module = model.get_submodule(conv.target)
    output = conv
    while not is_quantizer_node(model, output):
        (output,) = output.users
    ipos, wpos, bpos, opos = (
        get_quantizer_powof2_scale_pos(q)
        for q in (
            model.get_submodule(conv.args[0].target),
            module._weight_quantizer,
            module._bias_quantizer,
            model.get_submodule(output.target),
        )
    )
    targets = [n.target for n in model.graph.nodes if n.op == "call_function"]
    return {
        "shift_cut": wpos + ipos - opos,
        "shift_bias": wpos + ipos - bpos,
        "clamp": sum(t in (torch.ops.aten.clamp.default, torch.ops.aten.clip.default) for t in targets),
        "relu": sum(t in (torch.ops.aten.relu.default, torch.ops.aten.relu_.default) for t in targets),
        "hardsigmoid_dpu_mul": sum(
            n.target == torch.ops.aten.mul.Tensor and n.args[1] == (2731.0 / 16384.0) / (1.0 / 6.0)
            for n in model.graph.nodes
        ),
    }


@pytest.mark.parametrize(
    "act",
    [
        None,
        torch.nn.ReLU(),
        functools.partial(torch.clamp, min=0.0, max=6.0),
        torch.nn.Hardsigmoid(),
        torch.nn.Hardswish(),
        torch.nn.SiLU(),
    ],
)
def test_pow2_post_quant_passes_look_through_tail(act):
    # Tiny weights and a large bias give a shift cut above 16 and a shift bias above 15, which
    # the pow2 passes must clamp. They find the output quantizer at the end of the subpixel tail.
    torch.manual_seed(0)
    model = UpConvAct(act, consumer="conv")
    with torch.no_grad():
        model.conv.weight.mul_(1e-4)
        model.conv.bias.fill_(3.0)
    graph, x = export(model)
    reports = []
    for enabled in (False, True):
        quantizer = ModelQuantizer(config(enabled, quantized=True, observer=PerTensorPowOf2MinMaxObserver))
        quantized = quantizer.quantize_model(copy.deepcopy(graph), [x])
        frozen = quantizer.freeze(quantized.eval())
        assert bool(ops(frozen, torch.ops.aten.pixel_shuffle.default)) == enabled
        reports.append(pow2_conv_report(frozen))
    assert reports[1] == reports[0]
    assert reports[1]["shift_cut"] == 16 and reports[1]["shift_bias"] == 15
    assert reports[1]["clamp"] == 0
    if isinstance(act, torch.nn.Hardsigmoid):
        assert reports[1]["hardsigmoid_dpu_mul"] == 1


@pytest.mark.parametrize("act", [None, torch.nn.ReLU()])
def test_layer_output_override_follows_tail(act):
    # A layer_quant_config output override of the conv (or activation) applies to its output
    # quantizer, which sits at the end of the subpixel tail.
    graph, x = export(UpConvAct(act, consumer="conv"))
    name = "conv" if act is None else next(n.name for n in graph.graph.nodes if n.target == torch.ops.aten.relu.default)
    override = QTensorConfig(
        dtype=Dtype.uint8,
        qscheme=QSchemeType.per_tensor,
        observer_cls=PerTensorMinMaxObserver,
        symmetric=False,
        scale_type=ScaleType.float,
        round_method=RoundType.half_even,
        is_dynamic=False,
    )
    for enabled in (False, True):
        quant_config = config(enabled, quantized=True)
        quant_config.layer_quant_config = {name: QLayerConfig(output_tensors=override)}
        quantized = ModelQuantizer(quant_config).quantize_model(copy.deepcopy(graph), [x])
        assert bool(ops(quantized, torch.ops.aten.pixel_shuffle.default)) == enabled
        output = next(n for n in quantized.graph.nodes if n.name == name or n.meta.get("org_module_name") == name)
        while not is_quantizer_node(quantized, output):
            (output,) = output.users
        assert quantized.get_submodule(output.target).dtype == Dtype.uint8
