#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Optional subpixel reparameterization of unquantized ATen FX graphs."""

import copy
from collections import Counter
from fnmatch import fnmatch
from typing import Any

import torch
from torch.fx import GraphModule, Node

from quark.common.utils.log import ScreenLogger
from quark.torch.quantization.graph.optimization.opt_pass_manager import OptPassBase
from quark.torch.quantization.graph.optimization.utils import get_node_original_module_name
from quark.torch.quantization.graph.torch_utils import CLIP_OPS, is_batchnorm_node

logger = ScreenLogger(__name__)
_NEAREST = {torch.ops.aten.upsample_nearest2d.default, torch.ops.aten.upsample_nearest2d.vec}
_PADS = {torch.ops.aten.pad.default, torch.ops.aten.replication_pad2d.default, torch.ops.aten.constant_pad_nd.default}
# Elementwise activations commute with pixel shuffle and crop, so they can stay directly after the
# convolution and keep a conv + activation pattern the annotator handles. PReLU (per-channel slope) and
# softmax are excluded.
_POINTWISE_ACTS = {
    *CLIP_OPS,
    torch.ops.aten.relu.default,
    torch.ops.aten.relu_.default,
    torch.ops.aten.relu6.default,
    torch.ops.aten.relu6_.default,
    torch.ops.aten.hardtanh.default,
    torch.ops.aten.hardtanh_.default,
    torch.ops.aten.leaky_relu.default,
    torch.ops.aten.leaky_relu_.default,
    torch.ops.aten.sigmoid.default,
    torch.ops.aten.sigmoid_.default,
    torch.ops.aten.hardsigmoid.default,
    torch.ops.aten.hardsigmoid_.default,
    torch.ops.aten.hardswish.default,
    torch.ops.aten.hardswish_.default,
    torch.ops.aten.silu.default,
    torch.ops.aten.silu_.default,
    torch.ops.aten.gelu.default,
}


def _arg(node: Node, index: int, name: str, default: Any = None) -> Any:
    return node.args[index] if len(node.args) > index else node.kwargs.get(name, default)


def _tensor(model: GraphModule, node: Node) -> torch.Tensor | None:
    if node.op != "get_attr" or not isinstance(node.target, str):
        return None
    value: Any = model
    for part in node.target.split("."):
        value = getattr(value, part)
    return value if isinstance(value, torch.Tensor) else None


def _metadata(node: Node, source: Node, shape: tuple[int, ...]) -> None:
    node.meta = copy.copy(source.meta)
    node.meta.pop("tensor_meta", None)
    node.meta["val"] = source.meta["val"].new_empty(shape)


def _pointwise_act(conv: Node) -> Node | None:
    """Return the only user of ``conv`` if it is an elementwise activation with scalar extra arguments."""
    users = list(conv.users)
    if len(users) != 1:
        return None
    act = users[0]
    if act.op != "call_function" or act.target not in _POINTWISE_ACTS or not act.args or act.args[0] is not conv:
        return None
    extra = list(act.args[1:]) + list(act.kwargs.values())
    return None if any(isinstance(arg, Node) for arg in extra) else act


def _weight_phases(weight: torch.Tensor) -> torch.Tensor:
    # CRD channel order, with one pixel cropped from every side after shuffle.
    taps = (([0, 1], [2]), ([0], [1, 2]))
    weight_float64 = weight.detach().to(torch.float64)
    phases = []
    for row_phase in range(2):
        for column_phase in range(2):
            cells = [
                weight_float64[:, :, rows][:, :, :, cols].sum((-2, -1))
                for rows in taps[row_phase]
                for cols in taps[column_phase]
            ]
            phases.append(torch.stack(cells, dim=-1).reshape(*weight.shape[:2], 2, 2))
    return torch.stack(phases, dim=1).reshape(weight.shape[0] * 4, weight.shape[1], 2, 2).to(weight.dtype)


class ConvertUpsampleConvToSubpixelConv(OptPassBase):
    """Rewrite supported nearest x2 + Conv3x3 pairs before observer insertion.

    The original convolution is reparameterized as Conv2x2 with four times the
    output channels, PixelShuffle(2), and a one-pixel crop on all four sides.
    Replicate padding is moved to the low-resolution input. Groups and parameter
    dtype, device and requires_grad are preserved. Initial float outputs agree
    up to rounding; subsequent training optimizes the new parameterization.
    Convolutions directly followed by BatchNorm are skipped to retain the
    existing Conv-BN QAT fusion and running statistics updates.

    :param exclude: Original module-name patterns to leave unchanged.
    """

    def __init__(self, exclude: list[str] | None = None) -> None:
        self.exclude = exclude or []

    def call(self, model: GraphModule) -> GraphModule:
        tensors: dict[Node, torch.Tensor | None] = {}
        for attribute_node in model.graph.nodes:
            if attribute_node.op == "get_attr":
                tensors[attribute_node] = _tensor(model, attribute_node)
        storage_counts = Counter(
            tensor.untyped_storage()._cdata
            for tensor in tensors.values()
            if tensor is not None and tensor.layout == torch.strided
        )
        converted = 0
        for conv in list(model.graph.nodes):
            if conv.op != "call_function" or conv.target != torch.ops.aten.conv2d.default:
                continue
            source = _arg(conv, 0, "input")
            if not isinstance(source, Node):
                continue
            pad = source if source.op == "call_function" and source.target in _PADS else None
            resize = _arg(pad, 0, "self") if pad is not None else source
            if not isinstance(resize, Node) or resize.op != "call_function" or resize.target not in _NEAREST:
                continue
            reason = self._check(conv, resize, pad, tensors, storage_counts)
            if reason:
                logger.info(f"Skip subpixel conversion of {conv.name}: {reason}.")
                continue
            weight_node = _arg(conv, 1, "weight")
            bias_node = _arg(conv, 2, "bias")
            weight = tensors[weight_node]
            bias = tensors[bias_node] if bias_node is not None else None
            assert isinstance(weight, torch.nn.Parameter)
            merged = _weight_phases(weight)
            if not torch.isfinite(merged).all():
                logger.info(f"Skip subpixel conversion of {conv.name}: merged weights overflow or are non-finite.")
                continue
            self._replace(model, conv, resize, pad, weight, bias, merged)
            converted += 1
        if converted:
            model.graph.lint()
            model.recompile()
        logger.info(f"Subpixel convolution conversion: {converted} pair(s) converted.")
        return model

    def _check(
        self,
        conv: Node,
        resize: Node,
        pad: Node | None,
        tensors: dict[Node, torch.Tensor | None],
        storage_counts: Counter[int],
    ) -> str | None:
        name = get_node_original_module_name(conv) or conv.name
        if conv.meta.get("skip_quant", False) or any(fnmatch(name, pattern) for pattern in self.exclude):
            return "convolution is excluded"
        if any(is_batchnorm_node(user) for user in conv.users):
            return "following batch normalization requires preserving Conv-BN QAT fusion"
        if len(resize.users) != 1 or (pad is not None and len(pad.users) != 1):
            return "upsample or pad output has multiple consumers"
        x = _arg(resize, 0, "input" if resize.target == torch.ops.aten.upsample_nearest2d.vec else "self")
        value = x.meta.get("val") if isinstance(x, Node) else None
        output = conv.meta.get("val")
        if (
            not isinstance(value, torch.Tensor)
            or not isinstance(output, torch.Tensor)
            or not hasattr(output, "fake_mode")
            or (pad is not None and not isinstance(pad.meta.get("val"), torch.Tensor))
        ):
            return "missing exported tensor metadata"
        if value.ndim != 4 or any(type(d) is not int or d <= 0 for d in value.shape):
            return "requires a static rank-four NCHW input"
        h, w = value.shape[-2:]
        size = _arg(resize, 1, "output_size")
        if resize.target == torch.ops.aten.upsample_nearest2d.vec:
            scales = _arg(resize, 2, "scale_factors")
        else:
            scales = [_arg(resize, 2, "scales_h"), _arg(resize, 3, "scales_w")]
            scales = None if scales == [None, None] else scales
        if size is not None and (not isinstance(size, list | tuple) or list(size) != [2 * h, 2 * w]):
            return "output size is not exactly x2"
        if scales is not None and (not isinstance(scales, list | tuple) or list(scales) != [2.0, 2.0]):
            return "scale factors are not exactly x2"
        if size is None and scales is None:
            return "upsample size is unknown"
        if list(_arg(conv, 3, "stride", [1, 1])) != [1, 1] or list(_arg(conv, 5, "dilation", [1, 1])) != [1, 1]:
            return "stride or dilation is not one"
        expected_pad = [0, 0] if pad is not None else [1, 1]
        padding = _arg(conv, 4, "padding", [0, 0])
        if not isinstance(padding, list | tuple) or list(padding) != expected_pad:
            return "requires one-pixel zero or replicate padding"
        if pad is not None:
            if list(_arg(pad, 1, "pad" if pad.target == torch.ops.aten.pad.default else "padding", [])) != [1] * 4:
                return "explicit padding is not one pixel on every side"
            mode, fill = self._pad_mode(pad)
            if mode not in ("replicate", "constant") or (mode == "constant" and fill not in (None, 0, 0.0)):
                return "unsupported padding mode or nonzero fill"
        weight_node, bias_node = _arg(conv, 1, "weight"), _arg(conv, 2, "bias")
        weight = tensors.get(weight_node)
        if (
            not isinstance(weight, torch.nn.Parameter)
            or weight.layout != torch.strided
            or weight.ndim != 4
            or tuple(weight.shape[-2:]) != (3, 3)
        ):
            return "requires a 3x3 parameter weight"
        groups = _arg(conv, 6, "groups", 1)
        if (
            type(groups) is not int
            or groups <= 0
            or weight.shape[0] % groups
            or value.shape[1] != weight.shape[1] * groups
        ):
            return "unsupported groups or channel shape"
        if tuple(output.shape) != (value.shape[0], weight.shape[0], 2 * h, 2 * w):
            return "unexpected convolution output shape"
        if not output.is_contiguous() and not output.is_contiguous(memory_format=torch.channels_last):
            return "unsupported convolution output memory format"
        for node in [weight_node] + ([bias_node] if bias_node is not None else []):
            tensor = tensors.get(node)
            if (
                not isinstance(tensor, torch.nn.Parameter)
                or tensor.is_meta
                or tensor.device.type not in ("cpu", "cuda")
            ):
                return "requires real CPU or CUDA/ROCm parameters"
            if tensor.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
                return "unsupported parameter dtype"
            if set(node.users) != {conv} or storage_counts[tensor.untyped_storage()._cdata] != 1:
                return "shared, aliased or externally returned parameters"
            if not torch.isfinite(tensor).all():
                return "non-finite parameters"
        if bias_node is not None:
            bias = tensors[bias_node]
            if (
                bias is None
                or tuple(bias.shape) != (weight.shape[0],)
                or bias.dtype != weight.dtype
                or bias.device != weight.device
            ):
                return "unsupported bias shape, dtype or device"
        return None

    @staticmethod
    def _pad_mode(pad: Node) -> tuple[Any, Any]:
        if pad.target == torch.ops.aten.replication_pad2d.default:
            return "replicate", None
        if pad.target == torch.ops.aten.constant_pad_nd.default:
            return "constant", _arg(pad, 2, "value", 0)
        return _arg(pad, 2, "mode", "constant"), _arg(pad, 3, "value")

    @staticmethod
    def _replace(
        model: GraphModule,
        conv: Node,
        resize: Node,
        pad: Node | None,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        merged: torch.Tensor,
    ) -> None:
        graph = model.graph
        x = _arg(resize, 0, "input" if resize.target == torch.ops.aten.upsample_nearest2d.vec else "self")
        n, _, h, w = x.meta["val"].shape
        channels = weight.shape[0]
        # Keep an elementwise activation on the 4x-channel conv output and move the shuffle and
        # crop after it: conv -> act stays adjacent for the conv + activation annotator.
        act = _pointwise_act(conv)
        head = act if act is not None else conv
        old_users = list(head.users)
        original_meta = copy.copy(head.meta)

        def parameter(value: torch.Tensor, suffix: str, requires_grad: bool) -> Node:
            base = f"_subpixel_{conv.name}_{suffix}"
            name = base
            index = 0
            while hasattr(model, name) or any(node.target == name for node in graph.nodes):
                index += 1
                name = f"{base}_{index}"
            model.register_parameter(name, torch.nn.Parameter(value, requires_grad=requires_grad))
            node = graph.get_attr(name)
            _metadata(node, conv, tuple(value.shape))
            node.meta["val"] = node.meta["val"].to(dtype=value.dtype, device=value.device)
            return node

        with graph.inserting_before(conv):
            new_weight = parameter(merged, "weight", weight.requires_grad)
            new_bias = (
                parameter(bias.detach().repeat_interleave(4), "bias", bias.requires_grad) if bias is not None else None
            )
            padding = [1, 1]
            if pad is not None and ConvertUpsampleConvToSubpixelConv._pad_mode(pad)[0] == "replicate":
                low_pad = graph.call_function(torch.ops.aten.replication_pad2d.default, (x, [1, 1, 1, 1]))
                _metadata(low_pad, pad, (n, x.meta["val"].shape[1], h + 2, w + 2))
                x = low_pad
                padding = [0, 0]
        groups = _arg(conv, 6, "groups", 1)
        conv.args = (x, new_weight, new_bias, [1, 1], padding, [1, 1], groups)
        conv.kwargs = {}
        _metadata(conv, conv, (n, channels * 4, h + 1, w + 1))
        conv.meta["_quark_subpixel_conv"] = True
        if act is not None:
            _metadata(act, act, (n, channels * 4, h + 1, w + 1))
        with graph.inserting_after(head):
            shuffle = graph.call_function(torch.ops.aten.pixel_shuffle.default, (head, 2))
        _metadata(shuffle, head, (n, channels, 2 * h + 2, 2 * w + 2))
        with graph.inserting_after(shuffle):
            crop_h = graph.call_function(torch.ops.aten.slice.Tensor, (shuffle, 2, 1, -1))
        _metadata(crop_h, conv, (n, channels, 2 * h, 2 * w + 2))
        with graph.inserting_after(crop_h):
            crop_w = graph.call_function(torch.ops.aten.slice.Tensor, (crop_h, 3, 1, -1))
        crop_w.meta = original_meta
        # Slicing creates a view with gaps between rows. Conv outputs can be
        # flattened with view(), so retain their original dense memory format.
        memory_format = (
            torch.channels_last
            if original_meta["val"].is_contiguous(memory_format=torch.channels_last)
            else torch.contiguous_format
        )
        with graph.inserting_after(crop_w):
            dense = graph.call_function(torch.ops.aten.clone.default, (crop_w,), {"memory_format": memory_format})
        dense.meta = copy.copy(original_meta)
        # The tail only moves data. Annotators skip it, and the conv (+ activation) output quantizer is
        # propagated to its end, so it calibrates on the cropped tensor and consumers share it.
        for node in (shuffle, crop_h, crop_w, dense):
            node.meta["skip_quant"] = True
            node.meta["_quark_subpixel_tail"] = True
        for user in old_users:
            user.replace_input_with(head, dense)
        if pad is not None:
            graph.erase_node(pad)
        graph.erase_node(resize)
