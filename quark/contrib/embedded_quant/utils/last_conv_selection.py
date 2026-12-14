# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Selection of the nodes after the last Conv, for the mixed quantization types.

Port of the VAISW presets AfterLastConv and BeforeLastConv. The walk goes backward from the
graph outputs and stops at the last Convs: ``Conv``, ``ConvTranspose``, ``Gemm``, and
``MatMul`` with constant weights. The nodes it passes are the tail.

Each last Conv comes with the activation the device fuses into it, if any
(``specs_activation.FUSED_ACTIVATIONS``).

A fixed decoding Conv, such as the DFL Conv of YOLOv8, does not stop the walk.

Constant nodes and shape computations are skipped.
"""

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import onnx
import onnx_ir as ir

from quark.contrib.embedded_quant.utils.specs import is_depthwise_conv, match_fused_activation

logger = logging.getLogger(__name__)

CONV_PRECISIONS = ("VINT8", "MX6", "BF16")

_FLOAT_TYPES = {ir.DataType.FLOAT, ir.DataType.FLOAT16, ir.DataType.BFLOAT16, ir.DataType.DOUBLE}
_STOP_OP_TYPES = {"Conv", "ConvTranspose", "Gemm"}
_GEMM_OP_TYPES = {"Gemm", "MatMul"}
_LAYOUT_OP_TYPES = {"Reshape", "Transpose"}


@dataclass
class LastConvSelection:
    """Result of the walk.

    :param list[ir.Node] tail: the nodes after the last Convs (``T``), in graph order. An
        unfused activation is in it; a fused one is not.
    :param list[ir.Node] last_conv_with_fused_act: the stopping nodes reached by the walk,
        each followed by its fused activation when it has one (``C``), in graph order.
    """

    tail: list[ir.Node] = field(default_factory=list)
    last_conv_with_fused_act: list[ir.Node] = field(default_factory=list)


def get_constant_array(value: ir.Value | None) -> np.ndarray | None:
    """Return the array of ``value`` when it is a constant (initializer or ``Constant`` output), else None.

    An absent optional input (None) is not a constant.
    """
    if value is None:
        return None
    tensor = ir.convenience.get_const_tensor(value)
    return None if tensor is None else tensor.numpy()


def _has_float_output(node: ir.Node) -> bool:
    """Return True when an output is float, or of unknown type."""
    return any(
        out.dtype is None or out.dtype == ir.DataType.UNDEFINED or out.dtype in _FLOAT_TYPES
        for out in node.outputs
        if out.name
    )


def _producers(values: Sequence[ir.Value | None]) -> list[ir.Node]:
    return [value.producer() for value in values if value is not None and value.producer() is not None]


def _single_consumer(value: ir.Value) -> ir.Node | None:
    consumers = value.consumers()
    if len(consumers) != 1 or value.is_graph_output():
        return None
    return consumers[0]


def _is_stop_node(node: ir.Node) -> bool:
    if node.op_type in _STOP_OP_TYPES:
        return True
    return node.op_type == "MatMul" and len(node.inputs) == 2 and get_constant_array(node.inputs[1]) is not None


def _layer_type(stop_node: ir.Node, conv_precision: str, depthwise_precision: str) -> str:
    """Return the ``FUSED_ACTIVATIONS`` key of ``stop_node``."""
    if stop_node.op_type in _GEMM_OP_TYPES:
        return "GEMM"
    if is_depthwise_conv(stop_node):
        return f"CONV_DEPTHWISE_{depthwise_precision}"
    return f"CONV_{conv_precision}"


def _find_fused_act(model: ir.Model, conv: ir.Node, layer_type: str) -> list[ir.Node]:
    """Return the activation the device merges into ``conv``, with the layout nodes before it.

    Empty when ``conv`` has no activation or an unfused one; an unfused activation is in the tail.
    """
    activation_input = conv.outputs[0]
    activation = match_fused_activation(model, activation_input, layer_type)
    if activation is not None:
        return activation
    layout: list[ir.Node] = []
    node = _single_consumer(activation_input)
    while node is not None and node.op_type in _LAYOUT_OP_TYPES and node.inputs[0] is activation_input:
        layout.append(node)
        activation_input = node.outputs[0]
        activation = match_fused_activation(model, activation_input, layer_type)
        if activation is not None:
            return layout + activation
        node = _single_consumer(activation_input)
    return []


def _fixed_decoding_conv_rejection(model: ir.Model, node: ir.Node, layer_type: str) -> str | None:
    """Return why ``node`` is not a fixed decoding Conv, or None when it is one."""
    if len(node.inputs) < 2:
        return "no weight input"
    weight = get_constant_array(node.inputs[1])
    if weight is None:
        return f"weight {node.inputs[1].name!r} is not a constant"
    if any(dim != 1 for dim in weight.shape[2:]):
        return f"kernel {list(weight.shape[2:])} is not 1x1"
    has_bias = len(node.inputs) > 2 and node.inputs[2] is not None
    bias = get_constant_array(node.inputs[2]) if has_bias else None
    if has_bias and bias is None:
        return f"bias {node.inputs[2].name!r} is not a constant"
    for name, neutral in (("strides", 1), ("dilations", 1), ("pads", 0)):
        values = node.attributes.get_ints(name, None)
        if values is not None and any(value != neutral for value in values):
            return f"{name}={list(values)}"
    auto_pad = node.attributes.get_string("auto_pad", "NOTSET")
    if auto_pad not in ("NOTSET", "VALID"):
        return f"auto_pad={auto_pad}"
    for label, values in (("weight", weight), ("bias", bias)):
        if values is None:
            continue
        off_grid = np.mod(values.astype(np.float64) * 4.0, 1.0) != 0.0
        if np.any(off_grid):
            return f"{int(off_grid.sum())}/{values.size} {label} values off the 0.25 grid, e.g. {values.flat[np.argmax(off_grid)]}"
    activation = match_fused_activation(model, node.outputs[0], layer_type)
    if activation is not None:
        return f"followed by fused activation {[n.op_type for n in activation]}"
    return None


def _is_fixed_decoding_conv(model: ir.Model, node: ir.Node, layer_type: str) -> bool:
    """Return True for a 1x1 Conv with quarter-grid constant weights and no fused activation."""
    if node.op_type != "Conv":
        return False
    rejection = _fixed_decoding_conv_rejection(model, node, layer_type)
    if rejection is None:
        weight = get_constant_array(node.inputs[1])
        assert weight is not None
        logger.info(
            f"Fixed decoding Conv {node.name!r}: weight {list(weight.shape)} on the 0.25 grid, no fused activation; "
            "it does not stop the last-Conv walk."
        )
        return True
    logger.debug(f"Conv {node.name!r} is not a fixed decoding Conv: {rejection}.")
    return False


def _check_names(nodes: list[ir.Node]) -> None:
    """Raise ValueError when a node has no name or shares its name with another."""
    for node in nodes:
        if not node.name:
            raise ValueError(f"A selected {node.op_type} node has no name; name every node before selecting.")
    duplicates = sorted(name for name, count in Counter(node.name for node in nodes).items() if count > 1)
    if duplicates:
        raise ValueError(f"Node names {duplicates} are used by several selected nodes; node names must be unique.")


def _in_graph_order(model: ir.Model, nodes: set[ir.Node]) -> list[ir.Node]:
    return [node for node in model.graph if node in nodes]


def _conv_with_fused_act(
    model: ir.Model, conv_precision: str, depthwise_precision: str
) -> dict[ir.Node, list[ir.Node]]:
    """Map every stopping node to itself followed by its fused activation, if any."""
    conv_with_fused_act: dict[ir.Node, list[ir.Node]] = {}
    for node in model.graph:
        if not _is_stop_node(node):
            continue
        layer_type = _layer_type(node, conv_precision, depthwise_precision)
        if not _is_fixed_decoding_conv(model, node, layer_type):
            conv_with_fused_act[node] = [node] + _find_fused_act(model, node, layer_type)
    return conv_with_fused_act


def _walk_backward(
    model: ir.Model, conv_with_fused_act: dict[ir.Node, list[ir.Node]]
) -> tuple[set[ir.Node], set[ir.Node]]:
    """Walk backward from the graph outputs; return the tail and the last Convs with their fused activation.

    A path stops at the first Conv or fused activation it meets. Every other node it passes is in
    the tail, so an unfused activation is in the tail and a fused one is not.
    """
    conv_with_fused_act_by_node = {node: nodes for nodes in conv_with_fused_act.values() for node in nodes}
    tail: set[ir.Node] = set()
    last_conv_with_fused_act: set[ir.Node] = set()
    to_visit = _producers(model.graph.outputs)
    visited: set[ir.Node] = set()
    while to_visit:
        node = to_visit.pop()
        if node in visited:
            continue
        visited.add(node)
        if node in conv_with_fused_act_by_node:
            # Going backward, the fused activation is met before its Conv: either one ends the path.
            last_conv_with_fused_act.update(conv_with_fused_act_by_node[node])
        elif node.op_type != "Constant" and _has_float_output(node):
            tail.add(node)
            to_visit.extend(_producers(node.inputs))
    return tail, last_conv_with_fused_act


def walk_last_convs(
    model: onnx.ModelProto | ir.Model, conv_precision: str = "VINT8", depthwise_precision: str | None = None
) -> LastConvSelection:
    """Walk backward from the graph outputs and return the tail and the last Convs.

    :param onnx.ModelProto | ir.Model model: the model to walk, the one given to the quantizer.
    :param str conv_precision: ``"VINT8"``, ``"MX6"`` or ``"BF16"``, the precision of the
        Convs in the main config. It sets which activations the device fuses into a Conv,
        and so which ones are in ``last_conv_with_fused_act`` rather than ``tail``. It does
        not depend on the precision the selected nodes are put in.
    :param str | None depthwise_precision: ``"VINT8"``, ``"BF16"`` or ``"FP32"`` (excluded,
        nothing fused), the precision of the depthwise Convs, which are never MX6. None
        (default) takes ``conv_precision``.
    :return: the selection, with ``tail`` (``T``) and ``last_conv_with_fused_act`` (``C``).
    :raises ValueError: on an unknown ``conv_precision``, or when a selected node has an
        empty or duplicate name.
    """
    if conv_precision not in CONV_PRECISIONS:
        raise ValueError(f"conv_precision must be one of {CONV_PRECISIONS}, got {conv_precision!r}.")
    if isinstance(model, onnx.ModelProto):
        model = ir.serde.deserialize_model(model)
    conv_with_fused_act = _conv_with_fused_act(model, conv_precision, depthwise_precision or conv_precision)
    tail, last_conv_with_fused_act = _walk_backward(model, conv_with_fused_act)
    if not conv_with_fused_act:
        logger.warning(
            "No Conv, ConvTranspose, Gemm or constant-weight MatMul in the model: every node is in the tail."
        )
    elif not tail:
        logger.warning("The tail after the last Conv is empty.")

    selection = LastConvSelection(
        tail=_in_graph_order(model, tail),
        last_conv_with_fused_act=_in_graph_order(model, last_conv_with_fused_act),
    )
    _check_names(selection.tail + selection.last_conv_with_fused_act)
    return selection
