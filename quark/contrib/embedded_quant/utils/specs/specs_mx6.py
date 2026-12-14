# Copyright(C) 2023-2026 Advanced Micro Devices Inc. All Rights Reserved.

from dataclasses import dataclass
from typing import Any

import onnx_ir as ir
from onnxscript.rewriter import pattern


def is_depthwise_conv(node: ir.Node) -> bool:
    """Return True for a 2D depthwise Conv."""
    if node.op_type != "Conv" or len(node.inputs) < 2 or node.inputs[1] is None:
        return False
    shape = node.inputs[1].shape
    group = node.attributes.get_int("group", 1)
    return group != 1 and shape is not None and len(shape) == 4 and shape[1] == 1


@dataclass
class MX6PatternSpec:
    name: str
    anchor_op: str
    patterns: list[Any]


"""SiLU activation pattern: f(x) = x * sigmoid(x), preceded by Conv."""


def _silu_after_conv(op: Any, x: Any, w: Any) -> Any:
    conv_out = op.Conv(x, w)
    return op.Mul(conv_out, op.Sigmoid(conv_out))


def _silu_after_conv_rev(op: Any, x: Any, w: Any) -> Any:
    conv_out = op.Conv(x, w)
    return op.Mul(op.Sigmoid(conv_out), conv_out)


def _silu_after_conv_bias(op: Any, x: Any, w: Any, b: Any) -> Any:
    conv_out = op.Conv(x, w, b)
    return op.Mul(conv_out, op.Sigmoid(conv_out))


def _silu_after_conv_bias_rev(op: Any, x: Any, w: Any, b: Any) -> Any:
    conv_out = op.Conv(x, w, b)
    return op.Mul(op.Sigmoid(conv_out), conv_out)


def _get_silu_pattern() -> MX6PatternSpec:
    return MX6PatternSpec(
        name="SiLU",
        anchor_op="Mul",
        patterns=[
            pattern.Pattern(_silu_after_conv),
            pattern.Pattern(_silu_after_conv_rev),
            pattern.Pattern(_silu_after_conv_bias),
            pattern.Pattern(_silu_after_conv_bias_rev),
        ],
    )


"""Sigmoid activation after Conv (standalone, not part of SiLU)."""


def _sigmoid_after_conv(op: Any, x: Any, w: Any) -> Any:
    return op.Sigmoid(op.Conv(x, w))


def _sigmoid_after_conv_bias(op: Any, x: Any, w: Any, b: Any) -> Any:
    return op.Sigmoid(op.Conv(x, w, b))


def _get_sigmoid_pattern() -> MX6PatternSpec:
    return MX6PatternSpec(
        name="ConvSigmoid",
        anchor_op="Sigmoid",
        patterns=[
            pattern.Pattern(_sigmoid_after_conv),
            pattern.Pattern(_sigmoid_after_conv_bias),
        ],
    )


"""Relu activation after Conv."""


def _relu_after_conv(op: Any, x: Any, w: Any) -> Any:
    return op.Relu(op.Conv(x, w))


def _relu_after_conv_bias(op: Any, x: Any, w: Any, b: Any) -> Any:
    return op.Relu(op.Conv(x, w, b))


def _get_relu_pattern() -> MX6PatternSpec:
    return MX6PatternSpec(
        name="ConvRelu",
        anchor_op="Relu",
        patterns=[
            pattern.Pattern(_relu_after_conv),
            pattern.Pattern(_relu_after_conv_bias),
        ],
    )


def get_mx6_patterns() -> list[MX6PatternSpec]:
    return [_get_relu_pattern(), _get_sigmoid_pattern(), _get_silu_pattern()]


def detect_mx6_pattern(model: Any) -> set[str]:
    """Match structural patterns using onnxscript against an ir.Model.

    A match on a depthwise Conv is dropped: the Conv is not MX6, so neither is its activation.
    """
    all_matched: set[str] = set()
    nodes_by_op: dict[str, list[Any]] = {}
    for node in model.graph:
        nodes_by_op.setdefault(node.op_type, []).append(node)
    for spec in get_mx6_patterns():
        count = 0
        for anchor in nodes_by_op.get(spec.anchor_op, []):
            for pat in spec.patterns:
                match = pat.match(
                    model,
                    model.graph,
                    anchor,
                    check_nodes_are_removable=False,
                )
                if match:
                    if not any(is_depthwise_conv(ir_node) for ir_node in match.nodes):
                        for ir_node in match.nodes:
                            if ir_node.name:
                                all_matched.add(ir_node.name)
                        count += 1
                    break
    return all_matched
