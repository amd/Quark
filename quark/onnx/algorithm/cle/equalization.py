#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Cross-layer equalization (CLE) of ONNX models.

This re-implements the weight equalization of "Markus Nagel et al., Data-Free Quantization through Weight Equalization
and Bias Correction", arXiv:1906.04721, 2019, on equalization groups found in the graph: the Conv/Gemm layers whose
output channels ("heads") reach other Conv/Gemm layers ("tails") through operators that act on each channel on its own
and are positively homogeneous (f(s * x) = s * f(x) for s > 0). Scaling output channel i of the heads by s_i and the
matching input channel of every tail by 1 / s_i keeps the float model exact. A head may reach several tails (fan-out),
and several heads may reach a tail through a Concat along the channels (fan-in).
"""

from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np
import onnx
from numpy.typing import NDArray
from onnx import ModelProto, NodeProto, numpy_helper

from quark.common.utils.log import ScreenLogger
from quark.onnx.optimizations import Optimizer
from quark.onnx.quantization.quant_utils import (
    get_model_weight_name_dict,
    get_tensor_to_consumer,
    get_weight_from_weight_name,
    infer_shape,
    remove_initializers,
    remove_nodes,
)

logger = ScreenLogger(__name__)

# The adaptive mode (``cle_steps=-1``) stops after this many steps if the weights still change.
_MAX_ADAPTIVE_STEPS = 100
# ... and, as in earlier versions, once a step changes the weights by the same amount this many steps in a row.
_ADAPTIVE_REPEATS = 20
# The ops between the two layers of the pairs that the pattern matcher of earlier versions equalized.
_PAIR_PATH_OPS = {"Relu", "LeakyRelu", "Pad", "ReduceMean"}

# Ops that act on each channel on its own and are positively homogeneous, so a per-channel scale of their first input
# reaches their first output unchanged. Ops with conditions (Pad, Clip, the reductions, Resize, Flatten, Concat) are
# checked in `_scale_path`.
_CHANNELWISE_HOMOGENEOUS_OPS = {
    "Relu",
    "LeakyRelu",
    "PRelu",
    "MaxPool",
    "AveragePool",
    "LpPool",
    "GlobalAveragePool",
    "GlobalMaxPool",
    "GlobalLpPool",
    "Identity",
    "Dropout",
}
# Of those, the ops that also apply after a Flatten, where a channel is spread over several features.
_ELEMENTWISE_HOMOGENEOUS_OPS = {"Relu", "LeakyRelu", "Identity", "Dropout"}
_REDUCE_OPS = {"ReduceMean", "ReduceMax", "ReduceMin", "ReduceSum"}
# An input of a node that is given but is not a constant (see `_input_or_attribute`).
_DYNAMIC = object()


def _get_trans_b(node: NodeProto) -> int:
    """Look up a Gemm node's transB by name (ONNX does not fix attribute order); defaults to 0."""
    return int(_attribute(node, "transB", 0))


def _attribute(node: NodeProto, name: str, default: Any = None) -> Any:
    for attr in node.attribute:
        if attr.name == name:
            return onnx.helper.get_attribute_value(attr)
    return default


def _abs_max(array: NDArray[Any], axis: int | tuple[int, ...] | None, keepdims: bool = False) -> NDArray[Any]:
    """``np.max(np.abs(array), axis)`` without a temporary of the size of ``array``."""
    largest = np.maximum(array.max(axis=axis, keepdims=True), -array.min(axis=axis, keepdims=True))
    return largest if keepdims else np.squeeze(largest, axis=axis)


def _calc_scale(
    head_range: NDArray[np.float64],
    tail_range: NDArray[np.float64],
    weight_threshold: float = 0.5,
    calc_scale_use_threshold: bool = True,
) -> NDArray[np.float64]:
    """Per-channel scale of the heads (the tails take its inverse) that gives both the range sqrt(head * tail)."""
    sqrt_of_ranges = np.sqrt(head_range * tail_range)
    scale = np.ones_like(tail_range)
    np.divide(tail_range, sqrt_of_ranges, out=scale, where=sqrt_of_ranges != 0)
    if calc_scale_use_threshold:
        scale = np.where((head_range + tail_range) < weight_threshold, 1.0, scale)
    return scale


def _combine_weight_and_bias(weights_ihw: NDArray[np.float32], bias: NDArray[np.float32] | None) -> Any:
    """The head weights (one row per output channel) with the bias appended as a column, shrunk so that it takes part
    in the range of a channel without dominating it."""
    if bias is not None:
        bias_clamp = bias.copy().reshape(-1, 1)
        if np.count_nonzero(weights_ihw) != weights_ihw.size:
            weight_ihw_clamp = weights_ihw.copy()
            for channel in range(weight_ihw_clamp.shape[0]):
                if np.count_nonzero(weight_ihw_clamp[channel]) == 0:
                    bias_clamp[channel] = 0.0
                    weight_ihw_clamp[channel] = 1e-7
                elif np.count_nonzero(weight_ihw_clamp[channel]) != weight_ihw_clamp[channel].size:
                    minval = np.min(
                        np.fabs(np.ma.masked_where(weight_ihw_clamp[channel] == 0.0, weight_ihw_clamp[channel]))
                    )
                    weight_ihw_clamp[channel] = np.where(
                        weight_ihw_clamp[channel] == 0.0, -minval, weight_ihw_clamp[channel]
                    )
            weight_ihw_clamp = np.where(np.fabs(weight_ihw_clamp) < 1e-7, 1e-7, weight_ihw_clamp)
            factor = np.fabs(bias_clamp) / np.fabs(weight_ihw_clamp)
        else:
            weight_ihw_clamp = weights_ihw.copy()
            weight_ihw_clamp = np.where(np.fabs(weight_ihw_clamp) < 1e-7, 1e-7, weight_ihw_clamp)
            factor = np.fabs(bias_clamp) / np.fabs(weight_ihw_clamp)

        if (np.fabs(bias).max() < 10) and (np.fabs(bias).max() / np.fabs(weight_ihw_clamp).max() < 20):
            if np.median(factor) > 100 or factor.mean() > 1000:
                shrink_factor = 5
            else:
                shrink_factor = 2
        else:
            if np.median(factor) > 30 or factor.mean() > 500:
                shrink_factor = 20
            elif np.median(factor) > 15 or factor.mean() > 100:
                shrink_factor = 10
            else:
                shrink_factor = 5
        weight_bias = np.concatenate((weights_ihw, bias_clamp / shrink_factor), axis=1).astype(np.float32)
    else:
        weight_bias = weights_ihw.astype(np.float32)
    return weight_bias


@dataclass
class _Flat:
    """The channel ids of a tensor flattened at axis 1: each channel covers ``features / len(ids)`` consecutive
    features."""

    ids: NDArray[np.int64]


# The group channel of each channel of a tensor, or of each channel before a Flatten.
_Ids = NDArray[np.int64] | _Flat


@dataclass
class _Tail:
    node: NodeProto
    # Group channel of each input channel (or of each input feature group after a Flatten); -1: not scaled.
    ids: _Ids


@dataclass
class _Group:
    heads: list[tuple[NodeProto, NDArray[np.int64]]] = field(default_factory=list)
    tails: list[_Tail] = field(default_factory=list)
    channels: int = 0
    # The op types between the heads and the tails.
    ops: set[str] = field(default_factory=set)


class _GraphIndex:
    """Producers, consumers and graph outputs of a model, and its static channel counts."""

    def __init__(self, model: ModelProto, equalization: "Equalization", shapes: ModelProto | None = None) -> None:
        graph = model.graph
        self.equalization = equalization
        self.weights = get_model_weight_name_dict(graph)
        self.producer: dict[str, NodeProto] = {}
        self.consumers: dict[str, list[NodeProto]] = {}
        for node in graph.node:
            for out in node.output:
                self.producer[out] = node
            for inp in node.input:
                if inp:
                    self.consumers.setdefault(inp, []).append(node)
        # A tensor read inside an If/Loop/Scan body leaves the graph like an output does.
        self.graph_outputs = {o.name for o in graph.output} | _subgraph_inputs(graph)
        self.channels: dict[str, int] = {}
        self.ranks: dict[str, int] = {}
        shape_graph = (shapes or model).graph
        for vi in list(shape_graph.value_info) + list(shape_graph.input) + list(shape_graph.output):
            if vi.type.HasField("tensor_type") and vi.type.tensor_type.HasField("shape"):
                self._add_shape(vi.name, [d.dim_value for d in vi.type.tensor_type.shape.dim])
        for name, init in self.weights.items():
            self._add_shape(name, list(init.dims))

    def _add_shape(self, name: str, dims: list[int]) -> None:
        self.ranks[name] = len(dims)
        if len(dims) >= 2 and dims[1] > 0:
            self.channels[name] = int(dims[1])

    def constant(self, name: str) -> NDArray[Any] | None:
        """The value of an initializer or of a Constant node output (the PyTorch exporter writes Clip and Pad inputs
        as Constant nodes)."""
        init = self.weights.get(name)
        if init is not None:
            return numpy_helper.to_array(init)
        node = self.producer.get(name)
        if node is None or node.op_type != "Constant":
            return None
        for attr in node.attribute:
            if attr.name == "value":
                return numpy_helper.to_array(attr.t)
            if attr.name in ("value_float", "value_floats", "value_int", "value_ints"):
                return np.array(onnx.helper.get_attribute_value(attr))
        return None

    def unused(self, name: str) -> bool:
        return not name or (name not in self.consumers and name not in self.graph_outputs)

    def own_initializer(self, name: str) -> bool:
        """An initializer that only this one input uses, so that scaling it changes nothing else."""
        return name in self.weights and len(self.consumers.get(name, ())) == 1 and name not in self.graph_outputs

    def head_channels(self, node: NodeProto) -> int:
        """Output channels of an eligible head (see `eligible`)."""
        shape = self.weights[node.input[1]].dims
        return int(shape[0] if node.op_type == "Conv" or _attribute(node, "transB", 0) else shape[1])

    def eligible(self, node: NodeProto, as_tail: bool = False) -> bool:
        """A Conv/Gemm whose weight (and, as a head, bias) are its own initializers, so that CLE can scale them."""
        if node.op_type not in ("Conv", "Gemm") or not self.equalization.should_quantize_node(node):
            return False
        if len(node.input) < 2 or not self.own_initializer(node.input[1]):
            return False
        if node.op_type == "Gemm" and (_attribute(node, "transA", 0) or len(self.weights[node.input[1]].dims) != 2):
            return False
        if not as_tail and len(node.input) > 2 and node.input[2]:
            bias = self.weights.get(node.input[2])
            if not self.own_initializer(node.input[2]) or bias is None:
                return False
            if int(np.prod(bias.dims)) != self.head_channels(node):
                return False
        return True


def _always(index: _GraphIndex, node: NodeProto, tensor: str, ids: _Ids) -> bool:
    return True


def _concat_on_channels(index: _GraphIndex, node: NodeProto, tensor: str, ids: _Ids) -> bool:
    return bool(_attribute(node, "axis") == 1)


def _flatten_at_channels(index: _GraphIndex, node: NodeProto, tensor: str, ids: _Ids) -> bool:
    return bool(_attribute(node, "axis", 1) == 1)


def _clip_keeps_scale(index: _GraphIndex, node: NodeProto, tensor: str, ids: _Ids) -> bool:
    """A Clip that is a ReLU (min 0) or the identity, without an upper bound."""
    if _input_or_attribute(index, node, 2, "max") is not None:
        return False
    low = _input_or_attribute(index, node, 1, "min")
    return low is None or (low is not _DYNAMIC and float(low) == 0.0)


def _pad_keeps_scale(index: _GraphIndex, node: NodeProto, tensor: str, ids: _Ids) -> bool:
    """A Pad that does not pad the channels and fills with zeros, or copies values (edge, reflect, wrap)."""
    mode = _attribute(node, "mode", b"constant")
    mode = mode.decode() if isinstance(mode, bytes) else mode
    pads = _input_or_attribute(index, node, 1, "pads")
    if len(node.input) > 3 and node.input[3]:
        return False  # explicit axes (opset 18): not needed by the exporters, not supported here
    if pads is None or pads is _DYNAMIC:
        return False
    pads = np.ravel(pads).tolist()
    if len(pads) < 4 or pads[1] != 0 or pads[len(pads) // 2 + 1] != 0:
        return False
    if mode != "constant":
        return True
    value = _input_or_attribute(index, node, 2, "value", 0.0)
    return value is not _DYNAMIC and not np.any(np.asarray(value))


def _reduce_keeps_scale(index: _GraphIndex, node: NodeProto, tensor: str, ids: _Ids) -> bool:
    """A reduction over given axes that are neither the batch nor the channels."""
    axes = _input_or_attribute(index, node, 1, "axes")
    if axes is None or axes is _DYNAMIC or not np.size(axes):
        return False
    axes = np.ravel(axes).tolist()
    if any(a < 0 for a in axes):
        rank = index.ranks.get(tensor)
        if rank is None:
            return False
        axes = [a + rank if a < 0 else a for a in axes]
    return 0 not in axes and 1 not in axes


def _resize_keeps_scale(index: _GraphIndex, node: NodeProto, tensor: str, ids: _Ids) -> bool:
    """A Resize or Upsample that keeps the batch and the channels and does not crop."""
    if _attribute(node, "coordinate_transformation_mode", b"") == b"tf_crop_and_resize":
        return False
    # Resize-10 and Upsample take the scales as input 1, later Resize as input 2 (after roi) and sizes as input 3.
    op = node.op_type
    scales = _input_or_attribute(index, node, 2 if op == "Resize" and len(node.input) > 2 else 1, "scales")
    if scales is not None and scales is not _DYNAMIC and len(scales) >= 2:
        return float(scales[0]) == 1.0 and float(scales[1]) == 1.0
    sizes = _input_or_attribute(index, node, 3, "") if op == "Resize" else None
    if sizes is not None and sizes is not _DYNAMIC and len(sizes) >= 2:
        return int(sizes[1]) == len(ids)
    return False


class _ScaleRule(NamedTuple):
    """How an op passes a per-channel scale of its input to its first output, and when it keeps the model exact."""

    # "same": the output channels carry the scale unchanged; "flatten": flattened at the channels, each channel
    # spread over consecutive features; "concat": the channels of all inputs, in order.
    path: str
    keeps_scale: Callable[[_GraphIndex, NodeProto, str, _Ids], bool]


# The ops a per-channel scale passes through. Ops that act on each channel on its own and are positively homogeneous
# (f(s * x) = s * f(x) for s > 0) always do; the others under conditions. Any other op ends an equalization group.
_SCALE_RULES: dict[str, _ScaleRule] = {
    **{op: _ScaleRule("same", _always) for op in _CHANNELWISE_HOMOGENEOUS_OPS},
    **{op: _ScaleRule("same", _reduce_keeps_scale) for op in _REDUCE_OPS},
    "Clip": _ScaleRule("same", _clip_keeps_scale),
    "Pad": _ScaleRule("same", _pad_keeps_scale),
    "Resize": _ScaleRule("same", _resize_keeps_scale),
    "Upsample": _ScaleRule("same", _resize_keeps_scale),
    "Flatten": _ScaleRule("flatten", _flatten_at_channels),
    "Concat": _ScaleRule("concat", _concat_on_channels),
}


def _scale_path(index: _GraphIndex, node: NodeProto, tensor: str, ids: _Ids) -> str | None:
    """How ``node`` passes a per-channel scale of its input ``tensor`` (whose channels have ``ids``) to its first output
    (`_ScaleRule.path`), or None if it does not keep the model exact."""
    rule = _SCALE_RULES.get(node.op_type)
    if rule is None:
        return None
    if rule.path != "concat":
        if node.input[0] != tensor or any(inp == tensor for inp in node.input[1:]):
            return None
        # Extra outputs (MaxPool indices, Dropout mask) would see the scale.
        if any(not index.unused(out) for out in node.output[1:]):
            return None
    # After a Flatten, a channel is spread over several features: only elementwise ops keep it.
    if isinstance(ids, _Flat) and node.op_type not in _ELEMENTWISE_HOMOGENEOUS_OPS:
        return None
    return rule.path if rule.keeps_scale(index, node, tensor, ids) else None


def _input_or_attribute(index: _GraphIndex, node: NodeProto, position: int, attribute: str, default: Any = None) -> Any:
    """Input ``position`` of ``node`` if it is given (its value, or `_DYNAMIC` if it is not a constant), else the
    attribute ``attribute`` (which older opsets use instead), else ``default``."""
    if len(node.input) > position and node.input[position]:
        value = index.constant(node.input[position])
        return _DYNAMIC if value is None else value
    return _attribute(node, attribute, default)


def _find_group(index: _GraphIndex, start: NodeProto) -> _Group | None:
    """The equalization group of the head ``start``, or None if one of its channels reaches something that a
    per-channel scale would change (another op, a graph output, a layer that cannot be scaled)."""
    group = _Group()
    known: dict[str, _Ids] = {}
    queue: deque[str] = deque()

    def add_head(node: NodeProto) -> None:
        channels = index.head_channels(node)
        ids = np.arange(group.channels, group.channels + channels, dtype=np.int64)
        group.channels += channels
        group.heads.append((node, ids))
        known[node.output[0]] = ids
        queue.append(node.output[0])

    def resolve(tensor: str) -> bool:
        """Bring a Concat input that the walk has not reached into the group: walk back through the ops that pass a
        scale to a head (or to a channel Concat, whose inputs are resolved in turn) and add it; a source that cannot be
        scaled keeps its channels unscaled (id -1). If the walk reaches such a tensor later with scaled channels, the
        group is refused (see `assign`)."""
        name, seen = tensor, set()
        while name in index.producer and name not in seen:
            seen.add(name)
            producer = index.producer[name]
            if index.eligible(producer) and producer.output[0] == name:
                if any(producer is head for head, _ in group.heads):
                    return True
                add_head(producer)
                return True
            if producer.op_type == "Concat" and _attribute(producer, "axis") == 1:
                if id(producer) not in pending:
                    pending[id(producer)] = producer
                    group.ops.add("Concat")
                    return all(inp in known or resolve(inp) for inp in producer.input)
                return True
            # Crossed without its conditions: the walk forward from the head that is found checks them.
            rule = _SCALE_RULES.get(producer.op_type)
            if rule is not None and rule.path == "same":
                group.ops.add(producer.op_type)
                name = producer.input[0]
                continue
            break
        channels = index.channels.get(tensor)
        if channels is None:
            return False
        known[tensor] = np.full(channels, -1, dtype=np.int64)
        return True

    def assign(tensor: str, ids: _Ids) -> bool:
        """Record the channel ids of ``tensor``; False if it already has others (a Concat input that `resolve` took as
        unscaled turns out to carry scaled channels)."""
        if tensor in known:
            return _same_ids(known[tensor], ids)
        known[tensor] = ids
        queue.append(tensor)
        return True

    # The channel Concats waiting for the ids of all their inputs, by id(node).
    pending: dict[int, NodeProto] = {}
    add_head(start)
    while queue or pending:
        if not queue:
            progressed = False
            for key, concat in list(pending.items()):
                if all(inp in known for inp in concat.input):
                    del pending[key]
                    if any(isinstance(known[inp], _Flat) for inp in concat.input):
                        return None
                    out_ids = np.concatenate([known[inp] for inp in concat.input])  # type: ignore[list-item]
                    if not assign(concat.output[0], out_ids):
                        return None
                    progressed = True
            if not progressed:
                return None
            continue
        tensor = queue.popleft()
        ids = known[tensor]
        if tensor in index.graph_outputs:
            return None
        for node in index.consumers.get(tensor, []):
            if node.op_type in ("Conv", "Gemm") and node.input[0] == tensor and tensor not in node.input[1:]:
                if not index.eligible(node, as_tail=True) or not _tail_fits(
                    node, index.weights[node.input[1]].dims, ids
                ):
                    return None
                group.tails.append(_Tail(node, ids))
                continue
            path = _scale_path(index, node, tensor, ids)
            if path is None:
                return None
            if path == "concat":
                if id(node) in pending:
                    continue
                pending[id(node)] = node
                group.ops.add("Concat")
                if not all(inp in known or resolve(inp) for inp in node.input):
                    return None
                continue
            group.ops.add(node.op_type)
            if not assign(node.output[0], _Flat(ids) if path == "flatten" else ids):  # type: ignore[arg-type]
                return None
    return group if group.tails else None


def _same_ids(a: _Ids, b: _Ids) -> bool:
    if isinstance(a, _Flat) or isinstance(b, _Flat):
        return isinstance(a, _Flat) and isinstance(b, _Flat) and np.array_equal(a.ids, b.ids)
    return np.array_equal(a, b)


def _subgraph_inputs(graph: onnx.GraphProto) -> set[str]:
    """The names that the nodes of the subgraphs of ``graph`` (If, Loop, Scan bodies, nested) read."""
    names: set[str] = set()
    for node in graph.node:
        for attr in node.attribute:
            for sub in [attr.g] if attr.type == onnx.AttributeProto.GRAPH else list(attr.graphs):
                names.update(inp for n in sub.node for inp in n.input)
                names |= _subgraph_inputs(sub)
    return names


def _find_groups(model: ModelProto, equalization: "Equalization") -> list[_Group]:
    try:
        # Only for the channel counts and ranks of the tensors; the nodes are the model's own.
        shapes = infer_shape(model)
    except Exception:  # pragma: no cover - without shapes, only the inputs of unknown channel count are refused
        shapes = model
    index = _GraphIndex(model, equalization, shapes)
    groups: list[_Group] = []
    tried: set[int] = set()
    for node in model.graph.node:
        if id(node) in tried or not index.eligible(node):
            continue
        group = _find_group(index, node)
        heads = [head for head, _ in group.heads] if group is not None else [node]
        if group is None:
            logger.debug(f"CrossLayerEqualization: no group from {node.name}")
        elif any(id(head) in tried for head in heads):
            # A head is scaled by one group only.
            logger.debug(f"CrossLayerEqualization: skipped the group of {node.name}, a head is in another group")
        else:
            groups.append(group)
        tried.update(id(head) for head in heads)
    return groups


class _Weights:
    """The working copies of the initializers that CLE changes, written back once at the end. They keep the type of
    the initializer, and every scaling rounds to it, as when earlier versions wrote each one back."""

    def __init__(self, model: ModelProto) -> None:
        self.graph = model.graph
        self.index = {init.name: i for i, init in enumerate(self.graph.initializer)}
        self.arrays: dict[str, NDArray[Any]] = {}

    def __getitem__(self, name: str) -> NDArray[Any]:
        if name not in self.arrays:
            self.arrays[name] = numpy_helper.to_array(self.graph.initializer[self.index[name]]).copy()
        return self.arrays[name]

    def write_back(self) -> None:
        for name, array in self.arrays.items():
            self.graph.initializer[self.index[name]].CopyFrom(numpy_helper.from_array(array, name))


def _head_rows(node: NodeProto, weight: NDArray[np.float64]) -> NDArray[np.float64]:
    """The head weight with one row per output channel."""
    if node.op_type == "Conv":
        return weight.reshape(weight.shape[0], -1)
    return weight if _attribute(node, "transB", 0) else weight.T


def _tail_fits(node: NodeProto, shape: Sequence[int], ids: _Ids) -> bool:
    """Whether a tail with weight ``shape`` takes the channels its input carries (false in an inconsistent model)."""
    if node.op_type == "Conv":
        groups = int(_attribute(node, "group", 1))
        return not isinstance(ids, _Flat) and shape[1] * groups == len(ids) and shape[0] % groups == 0
    inputs = shape[1] if _attribute(node, "transB", 0) else shape[0]
    return inputs % len(ids.ids) == 0 if isinstance(ids, _Flat) else inputs == len(ids)


def _tail_channel_view(
    node: NodeProto, weight: NDArray[np.float64], ids: _Ids
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """The tail weight as a view ``(..., inputs, ...)`` reshaped so that axis 1 is its input (channel or feature) and
    the group channel id of each input; the tail must fit its input (`_tail_fits`)."""
    if node.op_type == "Conv":
        groups = int(_attribute(node, "group", 1))
        out_channels, in_per_group = weight.shape[0], weight.shape[1]
        # (groups, out per group, in per group, kernel) -> input channel j = g * in_per_group + i
        return weight.reshape(groups, out_channels // groups, in_per_group, -1), ids  # type: ignore[return-value]
    matrix = weight.T if _attribute(node, "transB", 0) else weight  # (inputs, outputs)
    if isinstance(ids, _Flat):
        return matrix, np.repeat(ids.ids, matrix.shape[0] // len(ids.ids))
    return matrix, ids


@dataclass
class _TailView:
    """A tail weight as a view whose axis 1 is the tail input (`_tail_channel_view`), the group channel of each input,
    and the shape that a per-input factor takes to broadcast over the view."""

    array: NDArray[np.float64]
    ids: NDArray[np.int64]
    factor_shape: tuple[int, ...]


def _group_ranges(
    group: _Group, weights: _Weights, append_bias: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[_TailView]]:
    """The range of each group channel in the heads (with the bias if ``append_bias``) and in the tails, and the
    tail views. The ranges have the type of the head weights, so that the scales do too."""
    head_range = np.zeros(group.channels, dtype=weights[group.heads[0][0].input[1]].dtype)
    for node, ids in group.heads:
        rows = _head_rows(node, weights[node.input[1]])
        if append_bias:
            bias = weights[node.input[2]].reshape(-1) if len(node.input) > 2 and node.input[2] else None
            rows = _combine_weight_and_bias(rows.astype(np.float32), None if bias is None else bias.astype(np.float32))
        head_range[ids] = _abs_max(rows, axis=1)
    tail_range = np.zeros(group.channels, dtype=head_range.dtype)
    views = []
    for tail in group.tails:
        array, ids = _tail_channel_view(tail.node, weights[tail.node.input[1]], tail.ids)
        per_input = _abs_max(array, axis=(1, 3) if tail.node.op_type == "Conv" else 1, keepdims=True)
        live = ids >= 0
        np.maximum.at(tail_range, ids[live], per_input.reshape(-1)[live])
        views.append(_TailView(array, ids, per_input.shape))
    return head_range, tail_range, views


def _imbalance(groups: list[_Group], weights: _Weights) -> float:
    """Mean over the equalized channels of |log(head range / tail range)| (weights only): 0 when CLE gave every channel
    the same range in its heads and in its tails."""
    logs = []
    for group in groups:
        head_range, tail_range, _ = _group_ranges(group, weights, append_bias=False)
        live = (head_range > 0) & (tail_range > 0)
        logs.append(np.abs(np.log(head_range[live] / tail_range[live])))
    values = np.concatenate(logs) if logs else np.zeros(0)
    return float(values.mean()) if values.size else 0.0


def _per_tensor_int8_sqnr(groups: list[_Group], weights: _Weights) -> float:
    """Mean over the layers CLE changes of the SQNR (dB) of their weights quantized to symmetric per-tensor int8: the
    quantization that equalization is for."""
    names = {node.input[1] for group in groups for node, _ in group.heads}
    names |= {tail.node.input[1] for group in groups for tail in group.tails}
    sqnr = []
    for name in sorted(names):
        weight = weights[name]
        step = float(_abs_max(weight, axis=None)) / 127
        if step == 0:
            continue
        noise = weight / step
        np.round(noise, out=noise)
        np.clip(noise, -127, 127, out=noise)
        noise *= step
        noise -= weight
        sqnr.append(10 * np.log10(float(np.vdot(weight, weight)) / max(float(np.vdot(noise, noise)), 1e-30)))
    return float(np.mean(sqnr)) if sqnr else 0.0


def _equalize_group(
    group: _Group,
    weights: _Weights,
    weight_threshold: float,
    append_bias: bool,
    use_threshold: bool,
) -> float:
    """One equalization of ``group``; returns the mean absolute change of its weights, summed over its layers."""
    head_range, tail_range, views = _group_ranges(group, weights, append_bias)
    return _scale_group(group, weights, views, _calc_scale(head_range, tail_range, weight_threshold, use_threshold))


def _scale_group(
    group: _Group,
    weights: _Weights,
    views: list[_TailView],
    scale: NDArray[Any],
    inverse: NDArray[Any] | None = None,
) -> float:
    """Scale group channel c of the heads by ``scale[c]`` and the tail inputs by its inverse (``inverse[c]`` if given,
    to round as earlier versions did); returns the mean absolute change of the weights, summed over the layers."""
    if inverse is None:
        inverse = 1.0 / scale
    diff = 0.0
    for node, ids in group.heads:
        rows = _head_rows(node, weights[node.input[1]])
        factor = scale[ids].reshape(-1, 1)
        diff += float(np.mean(np.abs(rows) * np.abs(factor - 1)))
        rows *= factor
        if len(node.input) > 2 and node.input[2]:
            bias = weights[node.input[2]]
            bias *= scale[ids].reshape(bias.shape)
    for view in views:
        factor = np.ones(len(view.ids), dtype=inverse.dtype)
        live = view.ids >= 0
        factor[live] = inverse[view.ids[live]]
        factor = factor.reshape(view.factor_shape)
        diff += float(np.mean(np.abs(view.array) * np.abs(factor - 1)))
        view.array *= factor
    return diff


def _conv_group(node: NodeProto) -> int:
    return int(_attribute(node, "group", 1)) if node.op_type == "Conv" else 1


def _is_depthwise(node: NodeProto, weights: _Weights) -> bool:
    """A Conv whose every output channel reads one input channel of its own."""
    shape = weights[node.input[1]].shape
    return node.op_type == "Conv" and shape[1] == 1 and _conv_group(node) == shape[0]


def _plan(model: ModelProto, groups: list[_Group], weights: _Weights) -> list[tuple[_Group, ...]]:
    """What a step equalizes without calibration data: what the pattern matcher of earlier versions matched, so that
    the results on the models it handled correctly do not change.

    - Each group of one head and one tail linked through `_PAIR_PATH_OPS` only, pairwise (`_equalize_group`).
    - Each Conv -> depthwise Conv -> Conv chain of two such groups linked through Relu only, all three layers to the
      geometric mean of their ranges (`_equalize_depthwise_chain`), in addition to its two pairs.

    In the order of earlier versions: by first layer in the graph (a pair before the chain that starts with it), and
    the first one again at the end, which the accuracy needs (see below).
    """
    position = {id(node): i for i, node in enumerate(model.graph.node)}
    pairs = sorted(
        (g for g in groups if len(g.heads) == 1 and len(g.tails) == 1 and g.ops <= _PAIR_PATH_OPS),
        key=lambda g: position[id(g.heads[0][0])],
    )
    by_head = {id(g.heads[0][0]): g for g in pairs}
    chains = []
    for first in pairs:
        head, middle = first.heads[0][0], first.tails[0].node
        second = by_head.get(id(middle))
        if (
            second is not None
            and first.ops <= {"Relu"}
            and second.ops <= {"Relu"}
            and head.op_type == "Conv"
            and _conv_group(head) == 1
            and second.tails[0].node.op_type == "Conv"
            and _conv_group(second.tails[0].node) == 1
            and _is_depthwise(middle, weights)
        ):
            chains.append((first, second))
    items: list[tuple[_Group, ...]] = [(g,) for g in pairs]
    by_first: dict[int, list[tuple[_Group, ...]]] = {}
    for item in items + chains:
        by_first.setdefault(id(item[0].heads[0][0]), []).append(item)
    ordered = [item for node in model.graph.node for item in by_first.get(id(node), [])]
    # The first one again, because the accuracy needs it: the chain rule does not count the biases, so it can scale up
    # a channel whose weights are near zero and whose bias is not, and when the first item is a chain's first pair,
    # this extra pair step, which does count the bias, pulls that channel back. Without it, torchvision mnasnet1_0
    # loses 29 points of A8W8 top-1, one stem channel's bias growing from 1.1 to 328. Earlier versions did it by
    # accident, sorting the patterns with an `if` where an `elif` was meant, which is also why the equalized weights
    # match theirs bit for bit.
    return ordered + ordered[:1]


def _equalize_depthwise_chain(first: _Group, second: _Group, weights: _Weights) -> None:
    """Scale a Conv -> depthwise Conv -> Conv chain so that the range of each channel in the three layers is the
    geometric mean of the three (without the biases)."""
    head_range, _, first_views = _group_ranges(first, weights, append_bias=False)
    middle_range, tail_range, second_views = _group_ranges(second, weights, append_bias=False)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.power(head_range * middle_range * tail_range, 1.0 / 3)
        down = np.nan_to_num(head_range / mean, nan=1.0, posinf=1.0)
        up = np.nan_to_num(mean / tail_range, nan=1.0, posinf=1.0)
    down[down == 0.0] = 1.0
    up[up == 0.0] = 1.0
    _scale_group(first, weights, first_views, 1.0 / down, inverse=down)
    _scale_group(second, weights, second_views, 1.0 / up, inverse=up)


class Equalization(Optimizer):
    """Selects the nodes that CLE may change (``should_quantize_node``) and replaces Clip(0, 6) by Relu.

    Args:

        model (onnx.ModelProto): The ONNX model to be optimized.
        op_types_to_quantize (list): A list of operation types to be quantized.
        nodes_to_quantize (list): A list of node names to be quantized.
        nodes_to_exclude (list): A list of node names to be excluded from quantization.

    """

    def find_groups(self) -> list[_Group]:
        """The equalization groups of the model: each Conv/Gemm head with the layers its output channels reach."""
        return _find_groups(self.model, self)

    def replace_one_clip_relu(self, clip_node: NodeProto) -> list[str]:
        initializers_to_remove = []
        model_weight_name_dict = get_model_weight_name_dict(self.model.graph)
        clip_min = get_weight_from_weight_name(clip_node.input[1], model_weight_name_dict)
        clip_max = get_weight_from_weight_name(clip_node.input[2], model_weight_name_dict)

        if clip_min and clip_max:
            zero_compare = np.allclose(onnx.numpy_helper.to_array(clip_min), 0.0)
            six_compare = np.allclose(onnx.numpy_helper.to_array(clip_max), 6.0)
            if zero_compare and six_compare:
                relu_node = onnx.helper.make_node(
                    "Relu", inputs=[clip_node.input[0]], outputs=clip_node.output, name=clip_node.name
                )
                self.model.graph.node.extend([relu_node])
                initializers_to_remove.append(clip_min.name)
                initializers_to_remove.append(clip_max.name)

                logger.debug(
                    f"Replace node.name: {clip_node.name} from op_type: {clip_node.op_type} to op_type: {relu_node.op_type} "
                )

        return initializers_to_remove

    def replace_all_clip_relu(self) -> None:
        init_to_remove = []
        nodes_to_remove = []
        for node in self.model.graph.node:
            if node.op_type == "Clip":
                init_min_max = self.replace_one_clip_relu(node)
                # Only remove Clip when it was actually replaced by Relu (min/max were initializers and 0/6).
                if init_min_max and node not in nodes_to_remove:
                    nodes_to_remove.append(node)
                for init in init_min_max:

                    def _check_init_for_clip(model: ModelProto, init_name: str) -> bool:
                        """Check if an initializer is only used by Clip nodes.

                        Args:
                            model: The ONNX model to check.
                            init_name: The name of the initializer to check.

                        Returns:
                            bool: True if the initializer is only used by Clip nodes, False otherwise.
                        """
                        flag_clip = True
                        for node in model.graph.node:
                            if node.op_type == "Clip":
                                continue
                            if init_name in node.input:
                                flag_clip = False
                                break
                        return flag_clip

                    flag_clip = _check_init_for_clip(self.model, init)
                    if init not in init_to_remove and flag_clip:
                        init_to_remove.append(init)
        self.model = remove_nodes(self.model, nodes_to_remove)
        self.model = remove_initializers(self.model, init_to_remove)


def replace_all_clip6_to_relu(
    model: ModelProto,
    op_types_to_quantize: list[str],
    nodes_to_quantize: list[str] | None = None,
    nodes_to_exclude: list[str] | None = None,
) -> Any:
    equalization = Equalization(
        model,
        op_types_to_quantize,
        nodes_to_quantize,
        nodes_to_exclude,
    )
    logger.info("Replace all Clip(0,6) to Relu")
    equalization.replace_all_clip_relu()
    return equalization.model


def cle_transforms(
    model: ModelProto,
    op_types_to_quantize: list[str],
    nodes_to_quantize: list[str],
    nodes_to_exclude: list[str],
    cle_steps: int = -1,
    cle_balance_method: str = "max",
    cle_weight_threshold: float = 0.5,
    cle_scale_append_bias: bool = True,
    cle_scale_use_threshold: bool = True,
    cle_total_layer_diff_threshold: float = 1.9e-7,
) -> Any:
    """Cross-layer equalization of ``model``, in place.

    :param cle_steps: Equalization steps (see `_plan` for what a step equalizes), as an upper bound: as in earlier
        versions, a fixed count also stops early once a step changes the weights by at most
        ``cle_total_layer_diff_threshold`` (the mean absolute change of each layer, summed) or by the same amount 20
        steps in a row. -1 runs until one of those two stops it, and at most 100 steps.
    :param cle_balance_method: The range of a channel; only "max" (its largest absolute weight) is implemented, and
        another value falls back to it with a warning.
    :param cle_weight_threshold: With ``cle_scale_use_threshold``, a channel whose head and tail ranges sum to less is
        left unscaled.
    :param cle_scale_append_bias: Whether the head bias takes part in the range of its channel.
    """
    if cle_balance_method != "max":
        logger.warning(f"CLEBalanceMethod {cle_balance_method!r} is not implemented; using 'max'.")
    equalization = Equalization(model, op_types_to_quantize, nodes_to_quantize, nodes_to_exclude)
    groups = equalization.find_groups()
    weights = _Weights(equalization.model)
    plan = _plan(equalization.model, groups, weights)
    equalized = list({id(g): g for item in plan for g in item}.values())
    chains = sum(1 for item in plan if len(item) == 2)
    logger.info(
        f"CrossLayerEqualization groups: {len(groups)}; equalized: {len(equalized)} pairs of layers linked through "
        f"{', '.join(sorted(_PAIR_PATH_OPS))}, {chains} of them in Conv -> depthwise Conv -> Conv chains"
    )
    imbalance_before, sqnr_before = _imbalance(equalized, weights), _per_tensor_int8_sqnr(equalized, weights)
    layers = sorted(
        {n.input[1] for g in equalized for n, _ in g.heads} | {t.node.input[1] for g in equalized for t in g.tails}
    )
    steps, repeats, change = 0, 0, float("inf")
    while plan and change > cle_total_layer_diff_threshold and repeats < _ADAPTIVE_REPEATS:
        if 0 <= cle_steps <= steps:
            break
        if cle_steps < 0 and steps >= _MAX_ADAPTIVE_STEPS:
            logger.warning(f"CrossLayerEqualization stopped after {steps} steps; the last step changed {change:.3g}.")
            break
        # The change of the weights decides when the adaptive mode stops; the last step of a fixed count needs none.
        before = {name: weights[name].copy() for name in layers} if cle_steps < 0 or steps + 1 < cle_steps else None
        for item in plan:
            if len(item) == 1:
                _equalize_group(item[0], weights, cle_weight_threshold, cle_scale_append_bias, cle_scale_use_threshold)
            else:
                _equalize_depthwise_chain(item[0], item[1], weights)
        steps += 1
        if before is not None:
            step_change = sum(float(np.mean(np.abs(weights[name] - before[name]))) for name in layers)
            repeats = repeats + 1 if abs(change - step_change) <= 1e-9 else 0
            change = step_change
    if plan:
        logger.info(
            f"CrossLayerEqualization: {steps} steps; channel imbalance |log(head/tail range)| "
            f"{imbalance_before:.3f} -> {_imbalance(equalized, weights):.3f} (lower is better); per-tensor int8 "
            f"weight SQNR of the equalized layers {sqnr_before:.2f} -> {_per_tensor_int8_sqnr(equalized, weights):.2f} "
            f"dB (higher is better)"
        )
    weights.write_back()
    return equalization.model


# Positively-homogeneous pass-through ops (f(s*x)=s*f(x), s>0): a per-channel scale
# reaches the downstream BatchNorm unchanged. Clip(0,6)/HardSwish/Sigmoid are NOT.
_STEM_HOMOGENEOUS_OPS = {"Relu", "MaxPool", "AveragePool", "GlobalAveragePool", "Identity"}


def _tensor_channels(graph: onnx.GraphProto, tensor_name: str) -> int:
    """Channel count (NCHW dim 1) from static shape info, or -1 if unknown."""
    for vi in list(graph.value_info) + list(graph.input) + list(graph.output):
        if vi.name == tensor_name:
            dims = vi.type.tensor_type.shape.dim
            if len(dims) >= 2 and dims[1].dim_value > 0:
                return int(dims[1].dim_value)
    return -1


def _find_stem_conv(graph: onnx.GraphProto, equalization: "Equalization", graph_inputs: set[str]) -> NodeProto | None:
    """First quantizable group==1 Conv fed directly by a graph input, or None."""
    for node in graph.node:
        if node.op_type != "Conv" or not equalization.should_quantize_node(node):
            continue
        if not any(inp in graph_inputs for inp in node.input):
            continue
        group = next((a.i for a in node.attribute if a.name == "group"), 1)
        if group == 1:
            return node
    return None


def _pad_is_zero(node: NodeProto, weight_dict: dict[str, Any]) -> bool:
    """True iff this Pad is constant-mode with a statically-zero pad value, so a
    per-channel scale still passes through (f(s*x)=s*f(x)); else False -> caller aborts.
    """
    mode = "constant"
    value_attr = None
    for attr in node.attribute:
        if attr.name == "mode":
            mode = attr.s.decode() if isinstance(attr.s, bytes) else str(attr.s)
        elif attr.name == "value":  # opset < 11: pad value is an attribute
            value_attr = attr.f
    if mode != "constant":
        return False
    if value_attr is not None and value_attr != 0.0:
        return False
    if len(node.input) >= 3 and node.input[2]:  # opset >= 11: input constant_value
        cval_init = weight_dict.get(node.input[2])
        if cval_init is None:  # dynamic pad value, not statically zero
            return False
        if np.any(numpy_helper.to_array(cval_init) != 0):
            return False
    return True


def _concat_offset(graph: onnx.GraphProto, node: NodeProto, tensor: str) -> int:
    """Channel offset added by a Concat: the sum of channels of all inputs before
    `tensor`. Returns -1 if axis != 1 or any preceding input's channel count is
    statically unknown (caller aborts).
    """
    axis = next((a.i for a in node.attribute if a.name == "axis"), 1)
    if axis != 1:
        return -1
    offset = 0
    for inp in node.input:
        if inp == tensor:
            return offset
        ch = _tensor_channels(graph, inp)
        if ch < 0:
            return -1
        offset += ch
    # Unreachable: `tensor` is always in node.input, so the loop returns first; -1 mirrors the other give-up paths.
    return -1  # pragma: no cover


def _detect_stem_bn_groups(
    model: ModelProto, equalization: "Equalization"
) -> tuple[NodeProto | None, int, list[tuple[NodeProto, int]]]:
    """Find the stem conv (first group==1 Conv fed by a graph input) and the
    downstream BatchNorms reachable through homogeneous ops / Concat, with each
    BN's channel offset. Any other op aborts detection. Returns (None, 0, []) on failure.
    """
    graph = model.graph
    weight_dict = get_model_weight_name_dict(graph)
    consumers = get_tensor_to_consumer(model)

    stem = _find_stem_conv(graph, equalization, {i.name for i in graph.input})
    if stem is None:
        return None, 0, []

    w_name = next((inp for inp in stem.input if inp in weight_dict), None)
    if w_name is None:
        return None, 0, []
    cout = int(numpy_helper.to_array(weight_dict[w_name]).shape[0])

    # BFS from stem output, tracking channel offset until each BatchNorm.
    bn_groups: list[tuple[NodeProto, int]] = []
    visited: set[tuple[str, str, int]] = set()
    queue: deque[tuple[str, int]] = deque((out, 0) for out in stem.output)

    while queue:
        tensor, offset = queue.popleft()
        for node in consumers.get(tensor, []):
            key = (node.name, tensor, offset)
            if key in visited:  # pragma: no cover - DAG re-convergence guard
                continue
            visited.add(key)

            op = node.op_type
            if op == "BatchNormalization":
                # Fold writes gamma/mean[offset : offset+cout]; if this BN can't hold
                # that span, abort here so _stem_equalize can trust every BN is foldable.
                gamma = weight_dict.get(node.input[1])
                if gamma is None or gamma.dims[0] < offset + cout:
                    have = "missing" if gamma is None else gamma.dims[0]
                    logger.warning(
                        f"[stem-eq] BN '{node.name}' scale channels {have} < offset+cout {offset + cout}, skip stem-eq."
                    )
                    return None, 0, []
                bn_groups.append((node, offset))
                continue

            delta = 0  # channels prepended before `tensor` (only Concat shifts it)
            if op in _STEM_HOMOGENEOUS_OPS:
                pass
            elif op == "Pad":
                if not _pad_is_zero(node, weight_dict):
                    return None, 0, []
            elif op == "Concat":
                delta = _concat_offset(graph, node, tensor)
                if delta < 0:
                    return None, 0, []
            else:
                return None, 0, []

            for out in node.output:
                queue.append((out, offset + delta))

    if not bn_groups:
        return None, 0, []
    return stem, cout, bn_groups


def _stem_equalize(model: ModelProto, stem: NodeProto, cout: int, bn_groups: list[tuple[NodeProto, int]]) -> None:
    """Scale weak stem channels up by s_i=clip(target/absmax_i,1,_CLAMP) and fold 1/s
    into each downstream BN (gamma/=s, mean*=s), which keeps FP32 output exact.
    Early-returns (leaving the model untouched) log why, so a no-op is never silent.
    """
    # Empirical constants. TODO: explore adapting these per-model instead of fixing them.
    _LIVE_EPS = 1e-6  # channels with absmax below this are treated as dead (skip scaling)
    _CLAMP = 16.0  # upper bound on the per-channel scale, to avoid over-amplifying noise

    graph = model.graph
    weight_dict = get_model_weight_name_dict(graph)

    init_inputs = [inp for inp in stem.input if inp in weight_dict]
    w_name = init_inputs[0]
    b_name = init_inputs[1] if len(init_inputs) > 1 else None

    W = numpy_helper.to_array(weight_dict[w_name]).astype(np.float32)
    absmax = np.abs(W).reshape(cout, -1).max(axis=1)
    live = absmax > _LIVE_EPS
    if live.sum() == 0:
        logger.info(f"[stem-eq] stem='{stem.name}' has no live channel (all near-zero) -> no-op.")
        return
    target = absmax[live].max()

    s = np.ones(cout, dtype=np.float32)
    s[live] = np.clip(target / absmax[live], 1.0, _CLAMP)

    def _replace(name: str, arr: NDArray[np.float32]) -> None:
        old = weight_dict[name]
        graph.initializer.remove(old)
        new = numpy_helper.from_array(arr.astype(np.float32), name)
        graph.initializer.append(new)
        weight_dict[name] = new

    _replace(w_name, W * s[:, None, None, None])
    if b_name is not None:
        B = numpy_helper.to_array(weight_dict[b_name]).astype(np.float32)
        _replace(b_name, B * s)

    # ONNX BN inputs: X, scale(gamma), B(beta), input_mean, input_var.
    for bn, offset in bn_groups:
        gamma_name = bn.input[1]
        mean_name = bn.input[3]
        gamma = numpy_helper.to_array(weight_dict[gamma_name]).astype(np.float32).copy()
        mean = numpy_helper.to_array(weight_dict[mean_name]).astype(np.float32).copy()
        sl = slice(offset, offset + cout)
        gamma[sl] = gamma[sl] / s
        mean[sl] = mean[sl] * s
        _replace(gamma_name, gamma)
        _replace(mean_name, mean)
        logger.info(f"[stem-eq]   folded into BN '{bn.name}' at channels [{offset}:{offset + cout}]")


def stem_equalize_transforms(
    model: ModelProto,
    op_types_to_quantize: list[str],
    nodes_to_quantize: list[str],
    nodes_to_exclude: list[str],
) -> Any:
    """One-shot stem equalization, complementing Conv->Conv CLE for the stem conv
    whose downstream is a BN fan-out. No-op when no stem/BN pattern is found.

    Runs automatically when include_cle is enabled, but depends on no CLE state,
    so it can also be called directly on its own.
    """
    equalization = Equalization(model, op_types_to_quantize, nodes_to_quantize, nodes_to_exclude)
    stem, cout, bn_groups = _detect_stem_bn_groups(model, equalization)
    if stem is None:
        logger.info("[stem-eq] no matching stem/BN pattern -> no-op (model unchanged)")
        return model
    _stem_equalize(model, stem, cout, bn_groups)
    return model
