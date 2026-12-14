# Copyright (C) 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

"""Activations that the device fuses into the node computing their input, per layer type.

The device spec gives, for each layer type, the activations merged into it later in the flow.
``CONV_VINT8``, ``CONV_BF16``, ``CONV_DEPTHWISE_VINT8``, ``CONV_DEPTHWISE_BF16`` and ``GEMM``
fuse all the activations of ``ACTIVATION_PATTERNS``; ``CONV_MX6`` fuses RELU, SIGMOID and SILU
only; ``CONV_DEPTHWISE_FP32`` fuses none.

Provenance: the mllib kernel specs (``L1/metadata``) give the activation config of each layer
kernel and the standalone activation kernels; the FlexML InCoreChain patterns
(``data/Transform/pdll/incorechain_patterns``) chain a layer kernel with the activation kernel
that follows it.
"""

from typing import Any

import onnx_ir as ir
from onnxscript.rewriter import pattern

# ── What each activation looks like in ONNX; x is the activation input ──────────


def _relu(op: Any, x: Any) -> Any:
    return op.Relu(x)


def _leaky_relu(op: Any, x: Any) -> Any:
    return op.LeakyRelu(x)


def _sigmoid(op: Any, x: Any) -> Any:
    return op.Sigmoid(x)


def _hard_sigmoid(op: Any, x: Any) -> Any:
    return op.HardSigmoid(x)


def _hard_swish(op: Any, x: Any) -> Any:
    return op.HardSwish(x)


def _tanh(op: Any, x: Any) -> Any:
    return op.Tanh(x)


def _elu(op: Any, x: Any) -> Any:
    return op.Elu(x)


def _exp(op: Any, x: Any) -> Any:
    return op.Exp(x)


def _sqrt(op: Any, x: Any) -> Any:
    return op.Sqrt(x)


def _gelu(op: Any, x: Any) -> Any:
    return op.Gelu(x)


def _mish(op: Any, x: Any) -> Any:
    return op.Mish(x)


def _clip(op: Any, x: Any) -> Any:
    return op.Clip(x)


def _clip_low(op: Any, x: Any, low: Any) -> Any:
    return op.Clip(x, low)


def _clip_high(op: Any, x: Any, high: Any) -> Any:
    return op.Clip(x, None, high)


def _clip_low_high(op: Any, x: Any, low: Any, high: Any) -> Any:
    return op.Clip(x, low, high)


def _pow(op: Any, x: Any, exponent: Any) -> Any:
    return op.Pow(x, exponent)


def _silu(op: Any, x: Any) -> Any:
    return op.Mul(x, op.Sigmoid(x))


def _gelu_decomposed(op: Any, x: Any, sqrt_two: Any, one: Any, half: Any) -> Any:
    return op.Mul(op.Mul(x, op.Add(op.Erf(op.Div(x, sqrt_two)), one)), half)


def _mish_decomposed(op: Any, x: Any) -> Any:
    return op.Mul(x, op.Tanh(op.Softplus(x)))


def _mish_decomposed_rev(op: Any, x: Any) -> Any:
    return op.Mul(op.Tanh(op.Softplus(x)), x)


# ── Conditions on the matched values ──────────────────────────────────────────


def _constant(context: Any, x: ir.Value, **parameters: ir.Value) -> bool:
    """Every parameter of the activation (``Clip`` bounds, ``GELU`` constants) is a constant.

    ::

        Clip(x, low=0.0, high=6.0)       initializers or Constant nodes   -> True
        Clip(x, low=t)                   t produced by another node       -> False
    """
    return all(ir.convenience.get_const_tensor(value) is not None for value in parameters.values())


def _constant_scalar(context: Any, x: ir.Value, exponent: ir.Value) -> bool:
    """The exponent of ``Pow`` is a constant with one element.

    With a tensor exponent, ``Pow`` is a broadcasting binary op, which the device does not fuse::

        Pow(x, 2.0)                      constant scalar                  -> True
        Pow(x, [2.0, 2.0, 2.0, 2.0])     constant, 4 elements             -> False
        Pow(x, t)                        t produced by another node       -> False
    """
    tensor = ir.convenience.get_const_tensor(exponent)
    return tensor is not None and tensor.size == 1


# ── Activation name -> its ONNX forms ─────────────────────────────────────────

# PRelu, Softplus, and Selu have no kernel spec in mllib.

ACTIVATION_PATTERNS: dict[str, list[pattern.Pattern]] = {
    "RELU": [pattern.Pattern(_relu)],
    "LEAKY_RELU": [pattern.Pattern(_leaky_relu)],
    "SIGMOID": [pattern.Pattern(_sigmoid)],
    "HARD_SIGMOID": [pattern.Pattern(_hard_sigmoid)],
    "HARD_SWISH": [pattern.Pattern(_hard_swish)],
    "TANH": [pattern.Pattern(_tanh)],
    "ELU": [pattern.Pattern(_elu)],
    "EXP": [pattern.Pattern(_exp)],
    "SQRT": [pattern.Pattern(_sqrt)],
    "GELU": [pattern.Pattern(_gelu), pattern.Pattern(_gelu_decomposed, _constant)],
    "MISH": [pattern.Pattern(_mish), pattern.Pattern(_mish_decomposed), pattern.Pattern(_mish_decomposed_rev)],
    "CLIP": [
        pattern.Pattern(_clip),
        pattern.Pattern(_clip_low, _constant),
        pattern.Pattern(_clip_high, _constant),
        pattern.Pattern(_clip_low_high, _constant),
    ],
    "POW": [pattern.Pattern(_pow, _constant_scalar)],
    "SILU": [pattern.Pattern(_silu)],
}

FUSED_ACTIVATIONS: dict[str, tuple[str, ...]] = {
    "CONV_VINT8": tuple(ACTIVATION_PATTERNS),
    "CONV_BF16": tuple(ACTIVATION_PATTERNS),
    # MX6 has fewer activations: Conv2dMx6.yaml allows act_rtp in [LINEAR, RELU, SIGMOID, SILU],
    # and the only MX6 activation kernels in mllib are SigmoidMx6 and SiluMx6.
    "CONV_MX6": ("RELU", "SIGMOID", "SILU"),
    # A depthwise Conv is never MX6; it fuses what a Conv of the same precision fuses.
    "CONV_DEPTHWISE_VINT8": tuple(ACTIVATION_PATTERNS),
    "CONV_DEPTHWISE_BF16": tuple(ACTIVATION_PATTERNS),
    # An excluded (FP32) depthwise Conv is not on the device, so nothing is fused into it.
    "CONV_DEPTHWISE_FP32": (),
    "GEMM": tuple(ACTIVATION_PATTERNS),
}

# ── Matching ──────────────────────────────────────────────────────────────────


def match_fused_activation(model: ir.Model, activation_input: ir.Value, layer_type: str) -> list[ir.Node] | None:
    """Return the nodes of the activation fused into a ``layer_type`` layer whose output is ``activation_input``.

    Tries each activation the layer type fuses, in the order of ``FUSED_ACTIVATIONS``.
    With ``layer_type="CONV_MX6"`` (RELU, SIGMOID, SILU)::

        Conv ──activation_input──┬──> Sigmoid ──┐
                                 └──────────────┴──> Mul ──> ...

        -> [Sigmoid, Mul], the SILU form Mul(x, Sigmoid(x))

        Conv ──activation_input──> LeakyRelu ──> ...

        -> None, LEAKY_RELU is not fused into an MX6 Conv

    :param ir.Model model: the model holding ``activation_input``.
    :param ir.Value activation_input: the input value of the activation.
    :param str layer_type: a key of ``FUSED_ACTIVATIONS``.
    :return: the activation nodes, or None when no activation of ``layer_type`` is fused there.
    :raises ValueError: on a ``layer_type`` outside ``FUSED_ACTIVATIONS``.
    """
    if layer_type not in FUSED_ACTIVATIONS:
        raise ValueError(f"layer_type must be one of {list(FUSED_ACTIVATIONS)}, got {layer_type!r}.")
    for name in FUSED_ACTIVATIONS[layer_type]:
        nodes = _match_activation(model, activation_input, name)
        if nodes is not None:
            return nodes
    return None


def _match_activation(model: ir.Model, activation_input: ir.Value, name: str) -> list[ir.Node] | None:
    """Return the nodes of activation ``name`` applied to ``activation_input``, or None.

    A pattern is matched from its last node. Each node one or two consumer steps after
    ``activation_input`` is tried as that last node; with ``name="SILU"``::

        activation_input ──┬──> Sigmoid ──┐
                           └──────────────┴──> Mul
                                               ^ last_node: the pattern binds x to activation_input
    """
    for activation_pattern in ACTIVATION_PATTERNS[name]:
        for last_node in _nodes_within_two_steps(activation_input):
            # check_nodes_are_removable: the values inside the activation have no other reader
            match = activation_pattern.match(model, model.graph, last_node, check_nodes_are_removable=True)
            if match and _is_only_consumer(match, activation_input):
                return list(match.nodes)
    return None


def _nodes_within_two_steps(activation_input: ir.Value) -> list[ir.Node]:
    """The consumers of ``activation_input``, then the consumers of their outputs.

    The last node of every pattern is among them; the farthest is the outer ``Mul`` of the
    decomposed GELU::

        activation_input ──┬──> Div ──> Erf ──> Add ──┐
                           └──────────────────────────┴──> Mul ──> Mul
                                                    step 1 ^  step 2 ^
    """
    consumers = list(activation_input.consumers())
    consumers_of_consumers = []
    for consumer in consumers:
        for output in consumer.outputs:
            consumers_of_consumers.extend(output.consumers())
    # A node can be at both steps, like the Mul of SiLU (after x and after Sigmoid); keep it once, in order.
    return list(dict.fromkeys(consumers + consumers_of_consumers))


def _is_only_consumer(match: pattern.MatchResult, activation_input: ir.Value) -> bool:
    """True when the activation is the only reader of ``activation_input``.

    The fused layer never writes ``activation_input``, so no node outside the activation and
    no graph output may read it::

        Conv ──activation_input──> Relu ──> ...                  -> True

        Conv ──activation_input──┬──> Relu ──> ...               -> False, Neg also consumes it
                                 └──> Neg

        Conv ──activation_input──┬──> Relu ──> ...               -> False, it is a graph output
                                 └──> [graph output]
    """
    reads_input = match.bindings["x"] is activation_input
    has_every_consumer = set(activation_input.consumers()) <= set(match.nodes)
    return reads_input and has_every_consumer and not activation_input.is_graph_output()
