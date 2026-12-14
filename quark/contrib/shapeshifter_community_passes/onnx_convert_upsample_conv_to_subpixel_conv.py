#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

import math
from collections import defaultdict
from typing import Any

import numpy as np
import onnx
from numpy.typing import NDArray
from onnx import AttributeProto, GraphProto, ModelProto, NodeProto, TensorProto, numpy_helper
from onnxruntime.quantization.onnx_model import ONNXModel

from quark.common.utils.log import ScreenLogger
from quark.shapeshifter.pass_base import ONNXPass, register_pass
from quark.shapeshifter.pass_config import PassConfigParam

logger = ScreenLogger(__name__)

# For output phase s (0/1) of the 2x2 pixel shuffle block, the 3x3 kernel rows (or columns) that read the same
# low-resolution pixel and therefore merge into tap 0 / tap 1 of the 2x2 kernel.
_MERGED_TAPS = {0: ([0, 1], [2]), 1: ([0], [1, 2])}

# Elementwise activations commute with DepthToSpace and Slice, so they stay directly after the new Conv and a
# Conv + activation pattern the quantizer fuses (for example Conv + Relu) is kept. PRelu (per-channel slope) is
# not moved.
_POINTWISE_ACTS = {
    "Relu",
    "LeakyRelu",
    "Clip",
    "Sigmoid",
    "HardSigmoid",
    "HardSwish",
    "Tanh",
    "Elu",
    "Selu",
    "Celu",
    "Softplus",
    "Gelu",
}


def _nearest_x2_is_exact(mode: str, nearest_mode: str, length: int | None) -> bool:
    """Check, following the ONNX Resize spec, that output index y reads input index y // 2 for every y."""
    if mode == "align_corners" and not length:
        return False
    n = length or 16
    for y in range(2 * n):
        if mode in ("half_pixel", "pytorch_half_pixel"):
            x = (y + 0.5) / 2 - 0.5
        elif mode == "asymmetric":
            x = y / 2
        elif mode == "tf_half_pixel_for_nn":
            x = (y + 0.5) / 2
        elif mode == "align_corners":
            x = y * (n - 1) / (2 * n - 1)
        else:
            return False
        if nearest_mode == "floor":
            i = math.floor(x)
        elif nearest_mode == "ceil":
            i = math.ceil(x)
        elif nearest_mode == "round_prefer_floor":
            i = math.ceil(x - 0.5)
        elif nearest_mode == "round_prefer_ceil":
            i = math.floor(x + 0.5)
        else:
            return False
        if min(max(i, 0), n - 1) != y // 2:
            return False
    return True


def subpixel_weights(weight: NDArray[Any]) -> NDArray[Any]:
    """Turn the weights of a 3x3 conv applied after nearest x2 upsampling into a 2x2 conv with 4x output channels.

    Output channel o * 4 + si * 2 + sj of the new conv produces phase (si, sj) of channel o, which matches the
    channel order of DepthToSpace(blocksize=2, mode="CRD"). The taps are summed in float64.
    """
    out_ch, in_ch = weight.shape[:2]
    w = weight.astype(np.float64)
    new = np.zeros((out_ch, 4, in_ch, 2, 2), dtype=np.float64)
    for si in (0, 1):
        for sj in (0, 1):
            for a in (0, 1):
                for b in (0, 1):
                    rows, cols = _MERGED_TAPS[si][a], _MERGED_TAPS[sj][b]
                    new[:, si * 2 + sj, :, a, b] = w[:, :, rows][:, :, :, cols].sum(axis=(2, 3))
    return new.reshape(out_ch * 4, in_ch, 2, 2)


def _attr(node: NodeProto, name: str, default: Any = None) -> Any:
    for attr in node.attribute:
        if attr.name == name:
            value = onnx.helper.get_attribute_value(attr)
            return value.decode() if isinstance(value, bytes) else value
    return default


def _subgraph_reads(graph: GraphProto) -> set[str]:
    """Names read by nodes inside the If / Loop / Scan bodies of ``graph``, including nested bodies."""
    names: set[str] = set()
    for node in graph.node:
        for attr in node.attribute:
            for body in [attr.g] if attr.type == AttributeProto.GRAPH else list(attr.graphs):
                names |= {name for sub in body.node for name in sub.input}
                names |= _subgraph_reads(body)
    return names


class _GraphView:
    """
    Producer / consumer / constant / shape lookups on the main graph.

    The view is built once per pass run and kept in sync with :meth:`add` and :meth:`remove`. A rewrite keeps the
    name and shape of every tensor it does not remove, so the shapes inferred up front stay valid.
    """

    def __init__(self, model: ModelProto) -> None:
        graph = model.graph
        self.initializers = {init.name: init for init in graph.initializer}
        # An initializer that is also a graph input can be overridden at run time, so it is not a constant.
        self.graph_inputs = {inp.name for inp in graph.input}
        self.producer: dict[str, NodeProto] = {}
        self.consumers: dict[str, list[NodeProto]] = defaultdict(list)
        for node in graph.node:
            self.add(node)
        self.outputs = {out.name for out in graph.output}
        # Tensors read inside control-flow bodies have consumers that ``consumers`` does not list.
        self.subgraph_reads = _subgraph_reads(graph)
        try:
            inferred = onnx.shape_inference.infer_shapes(model)
        except Exception as e:
            logger.warning(f"Shape inference failed ({e}); only the shapes stored in the model are used.")
            inferred = model
        self.shapes = {
            vi.name: [d.dim_value if d.HasField("dim_value") else -1 for d in vi.type.tensor_type.shape.dim]
            for vi in list(inferred.graph.value_info) + list(inferred.graph.input) + list(inferred.graph.output)
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape")
        }

    def add(self, node: NodeProto) -> None:
        for out in node.output:
            self.producer[out] = node
        for name in node.input:
            self.consumers[name].append(node)

    def remove(self, node: NodeProto) -> None:
        for out in node.output:
            self.producer.pop(out, None)
        for name in node.input:
            self.consumers[name] = [user for user in self.consumers[name] if user != node]

    def unused(self, name: str) -> bool:
        return not self.consumers.get(name) and name not in self.outputs and name not in self.subgraph_reads

    def const(self, name: str) -> NDArray[Any] | None:
        if not name or name in self.graph_inputs:
            return None
        if name in self.initializers:
            return numpy_helper.to_array(self.initializers[name])
        node = self.producer.get(name)
        if node is not None and node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    return numpy_helper.to_array(attr.t)
        return None

    def only_consumer(self, name: str) -> NodeProto | None:
        users = self.consumers.get(name, [])
        return users[0] if len(users) == 1 and name not in self.outputs and name not in self.subgraph_reads else None


class _Emitter:
    """Collect the new nodes and initializers of one rewrite under a unique name prefix."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.nodes: list[NodeProto] = []
        self.initializers: list[TensorProto] = []

    def init(self, suffix: str, value: NDArray[Any]) -> str:
        name = f"{self.prefix}_{suffix}"
        self.initializers.append(numpy_helper.from_array(np.asarray(value), name))
        return name

    def node(self, op_type: str, inputs: list[str], suffix: str, output: str | None = None, **attrs: Any) -> str:
        out = output or f"{self.prefix}_{suffix}_out"
        self.nodes.append(onnx.helper.make_node(op_type, inputs, [out], name=f"{self.prefix}_{suffix}", **attrs))
        return out


def _check_resize(view: _GraphView, node: NodeProto) -> str | None:
    """Return None if ``node`` repeats every pixel exactly 2x2 times on H and W of an NCHW tensor, else the reason."""
    if _attr(node, "mode", "nearest") != "nearest":
        return f"mode={_attr(node, 'mode')}"
    in_shape = view.shapes.get(node.input[0])
    if in_shape is not None and len(in_shape) != 4:
        return f"rank {len(in_shape)} input"
    axes = _attr(node, "axes")
    if axes is not None and sorted(a % 4 for a in axes) != [2, 3]:
        return f"axes={axes}"
    scales = view.const(node.input[2]) if len(node.input) > 2 else None
    sizes = view.const(node.input[3]) if len(node.input) > 3 else None
    if scales is not None and scales.size:
        full = list(scales) if axes is None else [1.0, 1.0, *scales]
        if [float(s) for s in full] != [1.0, 1.0, 2.0, 2.0]:
            return f"scales={list(scales)}"
    elif sizes is not None and sizes.size and in_shape is not None and all(d > 0 for d in in_shape):
        expected = [in_shape[0], in_shape[1], 2 * in_shape[2], 2 * in_shape[3]]
        if list(sizes) != (expected if axes is None else [expected[a % 4] for a in axes]):
            return f"sizes={list(sizes)} for input {in_shape}"
    else:
        return "scales / sizes are not constant or the input shape is unknown"
    ctm = _attr(node, "coordinate_transformation_mode", "half_pixel")
    nearest = _attr(node, "nearest_mode", "round_prefer_floor")
    lengths = [None, None] if in_shape is None else [d if d > 0 else None for d in in_shape[2:]]
    if not all(_nearest_x2_is_exact(ctm, nearest, n) for n in lengths):
        return f"{ctm} / {nearest} is not a plain 2x pixel repeat"
    return None


def _check_conv(node: NodeProto) -> str | None:
    """Return None for a stride 1, dilation 1, group 1, "same" padded Conv, else the reason."""
    if _attr(node, "group", 1) != 1:
        return "group != 1"
    if list(_attr(node, "strides", [1, 1])) != [1, 1] or list(_attr(node, "dilations", [1, 1])) != [1, 1]:
        return "stride or dilation != 1"
    kernel = _attr(node, "kernel_shape")
    if kernel is not None and list(kernel) != [3, 3]:
        return f"kernel {list(kernel)}"
    auto_pad = _attr(node, "auto_pad", "NOTSET")
    pads = list(_attr(node, "pads", [0, 0, 0, 0]))
    if auto_pad not in ("SAME_UPPER", "SAME_LOWER") and not (auto_pad == "NOTSET" and pads == [1, 1, 1, 1]):
        return f"padding {auto_pad} {pads} is not 'same'"
    return None


_FLOAT_ONLY = "quantized (Q/DQ) pattern; run the pass on the float model before quantization"


def _batch_norm(view: _GraphView, conv: NodeProto, out_ch: int) -> tuple[NodeProto, NDArray[Any], NDArray[Any]] | None:
    """
    Return the inference BatchNormalization that is the only consumer of the Conv output, with its per-channel
    scale and shift (float64), else None.
    """
    bn = view.only_consumer(conv.output[0])
    if bn is None or bn.op_type != "BatchNormalization" or bn.domain not in ("", "ai.onnx"):
        return None
    if bn.input[0] != conv.output[0] or any(bn.output[1:]) or _attr(bn, "training_mode", 0):
        return None
    params = [view.const(name) for name in bn.input[1:5]]
    if len(params) != 4 or any(p is None or p.shape != (out_ch,) for p in params):
        return None
    gamma, beta, mean, var = (p.astype(np.float64) for p in params)  # type: ignore[union-attr]
    with np.errstate(invalid="ignore", divide="ignore"):  # a negative or NaN variance is rejected after the fold
        scale = gamma / np.sqrt(var + _attr(bn, "epsilon", 1e-5))
    return bn, scale, beta - mean * scale


def _pointwise_act(view: _GraphView, head: NodeProto) -> NodeProto | None:
    """Return the only consumer of the ``head`` output if it is an elementwise activation, else None."""
    act = view.only_consumer(head.output[0])
    if act is None or act.domain not in ("", "ai.onnx") or act.op_type not in _POINTWISE_ACTS:
        return None
    # Clip min / max are scalars by definition; they must not be the head output itself.
    return act if act.input[0] == head.output[0] and head.output[0] not in act.input[1:] else None


def _convert_pair(view: _GraphView, resize: NodeProto, used_names: set[str]) -> tuple[_Emitter, list[NodeProto]] | str:
    """
    Build the sub-pixel replacement for one Resize.

    Returns:
        (emitter, nodes to replace: the Conv, an optional BatchNormalization and an optional elementwise
        activation) on success, otherwise the reason for skipping. The graph itself is not modified here.
    """
    if resize.output[0] in view.outputs:
        return "the Resize output is a graph output"
    conv = view.only_consumer(resize.output[0])
    if conv is not None and conv.op_type == "QuantizeLinear":
        return _FLOAT_ONLY
    if conv is None or conv.op_type != "Conv" or conv.input[0] != resize.output[0]:
        users = [f"{n.op_type}:{n.name}" for n in view.consumers.get(resize.output[0], [])]
        return f"not consumed by a single Conv (consumers: {users})"
    reason = _check_resize(view, resize) or _check_conv(conv)
    if reason:
        return f"{reason} (Conv {conv.name})"

    producers = [view.producer.get(name) for name in conv.input[1:] if name]
    if any(node is not None and node.op_type == "DequantizeLinear" for node in producers):
        return f"{_FLOAT_ONLY} (Conv {conv.name})"
    weight = view.const(conv.input[1])
    if weight is None or not np.issubdtype(weight.dtype, np.floating):
        return f"the weight of Conv {conv.name} is not a float constant"
    if weight.ndim != 4 or weight.shape[2:] != (3, 3):
        return f"weight shape {weight.shape}"
    has_bias = len(conv.input) > 2 and bool(conv.input[2])
    bias = view.const(conv.input[2]) if has_bias else None
    if has_bias and bias is None:
        return f"the bias of Conv {conv.name} is not a constant"

    replaced = [conv]
    # A BatchNormalization left after the Slice could no longer be folded into the Conv by the quantizer, so it is
    # folded here (in float64) before the weights are converted.
    dtype, folded = weight.dtype, _batch_norm(view, conv, weight.shape[0])
    if folded is not None:
        bn, scale, shift = folded
        weight = weight.astype(np.float64) * scale[:, None, None, None]
        bias = (0.0 if bias is None else bias.astype(np.float64)) * scale + shift
        replaced.append(bn)
    # Summed taps or folded BatchNormalization parameters can overflow a narrow dtype (e.g. float16) on the cast back.
    with np.errstate(over="ignore", invalid="ignore"):
        new_weight = subpixel_weights(weight).astype(dtype)
        new_bias = None if bias is None else np.repeat(bias, 4).astype(dtype)
    if not np.isfinite(new_weight).all() or (new_bias is not None and not np.isfinite(new_bias).all()):
        return f"the merged weight or bias of Conv {conv.name} is not finite in {dtype}"

    prefix = base = f"{conv.name or conv.output[0]}_subpixel"
    k = 1
    while any(name.startswith(prefix) for name in used_names):
        prefix, k = f"{base}{k}", k + 1
    emitter = _Emitter(prefix)
    conv_inputs = [resize.input[0], emitter.init("weight", new_weight)]
    if new_bias is not None:
        conv_inputs.append(emitter.init("bias", new_bias))

    out = emitter.node(
        "Conv", conv_inputs, "conv", kernel_shape=[2, 2], pads=[1, 1, 1, 1], strides=[1, 1], dilations=[1, 1], group=1
    )
    act = _pointwise_act(view, replaced[-1])
    if act is not None:
        attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in act.attribute}
        out = emitter.node(act.op_type, [out, *act.input[1:]], "act", **attrs)
        replaced.append(act)
    out = emitter.node("DepthToSpace", [out], "d2s", blocksize=2, mode="CRD")
    crop = [
        emitter.init(key, np.array(value, dtype=np.int64))
        for key, value in (("starts", [1, 1]), ("ends", [-1, -1]), ("axes", [2, 3]), ("steps", [1, 1]))
    ]
    emitter.node("Slice", [out, *crop], "crop", output=replaced[-1].output[0])
    return emitter, replaced


@register_pass
class ONNXConvertUpsampleConvToSubpixelConvPass(ONNXPass):
    """
    Replace nearest x2 upsampling followed by a 3x3 convolution with a sub-pixel convolution.

    The pattern ``Resize(nearest, x2) -> Conv(3x3, stride 1, pad 1)`` is rewritten as
    ``Conv(2x2, pad 1, 4x output channels) -> DepthToSpace(2, CRD) -> Slice(crop 1 pixel per side)``. The output
    is mathematically identical, while the convolution runs on the low-resolution input instead of the
    upsampled one (about 55% fewer MACs, and the 4x upsampled intermediate tensor disappears).

    An inference BatchNormalization that is the only consumer of the Conv is folded into the Conv weights first,
    since it could no longer be folded once DepthToSpace and Slice separate it from the Conv.

    If the Conv (or folded BatchNormalization) output feeds only an elementwise activation (Relu, Clip, LeakyRelu,
    Sigmoid, ...), the activation stays directly after the new Conv and DepthToSpace + Slice follow it, so a
    Conv + activation pattern the quantizer fuses (for example Conv + Relu or Conv + LeakyRelu) is kept. Other activations are quantized as in
    the original model. PRelu is not moved, so a Conv + PRelu pattern is not kept.

    The pass works on float models: run it before quantization (for example through ``preprocess_passes`` in PTQ).
    Pairs that are already in Q/DQ form are skipped. For QAT, apply the same rewrite to the PyTorch module before
    training: ``QConfig(enable_subpixel_conv=True)`` in FX graph mode, or by hand with :func:`subpixel_weights`
    initializing the 2x2 conv.

    Only the main graph is rewritten. Nodes inside If / Loop / Scan bodies are left as they are, and a main-graph
    Resize whose output is also read inside such a body is skipped.
    """

    def _default_config(self) -> dict[str, PassConfigParam]:
        """
        Return the default configuration for this pass.

        Returns:
            dict[str, PassConfigParam]: Configuration parameters including
            whether the Resize + Conv to sub-pixel Conv conversion is enabled.
        """
        config = {
            "convert_upsample_conv_to_subpixel_conv": PassConfigParam(
                type_=bool,
                default_value=True,
                required=True,
                description="Whether to convert nearest x2 Resize + 3x3 Conv into 2x2 Conv + DepthToSpace + Slice.",
            )
        }
        config.update(self.config)
        return config

    @staticmethod
    def _onnx_convert_upsample_conv_to_subpixel_conv(model: ModelProto) -> ModelProto:
        """
        Rewrite every matching Resize + Conv pair.

        This function:
            - Finds nearest Resize nodes that upsample H and W by exactly 2 and feed only a 3x3 "same" Conv
              with float constant weights.
            - Folds an inference BatchNormalization that is the only consumer of the Conv into its weights and bias.
            - Merges the 3x3 weights into 2x2 weights with 4x output channels (bias repeated 4 times).
            - Inserts Conv(2x2, pad 1) -> DepthToSpace(2, CRD) -> Slice that writes the original Conv output. An
              elementwise activation that is the only consumer of the Conv (or BatchNormalization) moves between
              the new Conv and DepthToSpace, and the Slice writes the activation output instead.
            - Removes the Resize, the replaced nodes and the constants that become unused.

        Args:
            model (ModelProto): The ONNX model to process.

        Returns:
            ModelProto: The updated ONNX model.
        """
        graph = model.graph
        resizes = [n for n in graph.node if n.op_type == "Resize"]
        if not resizes:
            return model
        opset = next((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), 0)
        if opset < 11:
            logger.warning(f"Opset {opset} has no DepthToSpace CRD mode; skip the sub-pixel conv conversion.")
            return model

        used_names = {n.name for n in graph.node} | {o for n in graph.node for o in n.output}
        used_names |= {i.name for i in graph.initializer} | {v.name for v in [*graph.input, *graph.output]}
        view = _GraphView(model)
        stale: set[str] = set()
        dead_inits: set[str] = set()
        quantized = converted = 0
        for resize in resizes:
            result = _convert_pair(view, resize, used_names)
            if isinstance(result, str):
                quantized += result.startswith(_FLOAT_ONLY)
                logger.debug(f"Skip Resize {resize.name or resize.output[0]}: {result}.")
                continue
            emitter, replaced = result
            conv = replaced[0]
            for node in (resize, *replaced):
                graph.node.remove(node)
                view.remove(node)
            for node in emitter.nodes:
                graph.node.append(node)
                view.add(node)
            graph.initializer.extend(emitter.initializers)
            view.initializers.update((init.name, init) for init in emitter.initializers)
            used_names |= {n.name for n in emitter.nodes} | {o for n in emitter.nodes for o in n.output}
            used_names |= {i.name for i in emitter.initializers}
            dead_inits |= _remove_dead_constants(
                graph, view, set(resize.input[1:]).union(*(node.input[1:] for node in replaced))
            )
            # The removed high-resolution Resize output and the outputs of the replaced nodes but the last are stale.
            converted += 1
            stale.add(resize.output[0])
            stale |= {node.output[0] for node in replaced[:-1]}
            folded = (
                " + BatchNormalization (folded)"
                if replaced[1:2] and replaced[1].op_type == "BatchNormalization"
                else ""
            )
            act = f" + {replaced[-1].op_type}" if replaced[-1].op_type in _POINTWISE_ACTS else ""
            logger.info(
                f"Replaced Resize {resize.name or resize.output[0]} (nearest x2) + Conv {conv.name or conv.output[0]} "
                f"(3x3){folded}{act} with 2x2 Conv{act} + DepthToSpace + Slice."
            )

        if quantized:
            logger.warning(f"Skipped {quantized} Resize + Conv pairs in Q/DQ form: {_FLOAT_ONLY}.")
        if converted + quantized < len(resizes):
            logger.info(
                f"{len(resizes) - converted - quantized} of {len(resizes)} Resize nodes do not match the sub-pixel "
                "conv pattern; set QUARK_LOG_LEVEL=debug to see the reasons."
            )
        if stale:
            kept_inits = [init for init in graph.initializer if init.name not in dead_inits]
            del graph.initializer[:]
            graph.initializer.extend(kept_inits)
            kept_info = [vi for vi in graph.value_info if vi.name not in stale]
            del graph.value_info[:]
            graph.value_info.extend(kept_info)
            onnx_model = ONNXModel(model)
            onnx_model.topological_sort()
            model = onnx_model.model
        return model

    def _run_for_config(self, model: ModelProto, config: dict[str, PassConfigParam]) -> ModelProto:
        """
        Execute the conversion if enabled in the configuration.

        Args:
            model (ModelProto): The ONNX model to process.
            config (dict[str, PassConfigParam]): The configuration for this pass.

        Returns:
            ModelProto: The updated model after conversion.
        """
        if config.get("convert_upsample_conv_to_subpixel_conv", True):
            model = self._onnx_convert_upsample_conv_to_subpixel_conv(model)
        else:
            logger.warning("onnx_convert_upsample_conv_to_subpixel_conv: the conversion is disabled, skipping.")
        return model


def _remove_dead_constants(graph: GraphProto, view: _GraphView, names: set[str]) -> set[str]:
    """
    Remove the Constant nodes among ``names`` that nothing reads any more.

    Returns:
        The initializers among ``names`` that nothing reads any more; the caller removes them from the graph.
    """
    dead = {name for name in names if name and view.unused(name)}
    for name in dead:
        node = view.producer.get(name)
        if node is not None and node.op_type == "Constant":
            graph.node.remove(node)
            view.remove(node)
    dead_inits = dead & view.initializers.keys()
    for name in dead_inits:
        del view.initializers[name]
    return dead_inits
