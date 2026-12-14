#
# Copyright (C) 2023 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""
Convert tensor float type in the ONNX ModelProto input to tensor float16.

:param model: ONNX ModelProto object
:param disable_shape_infer: Type/shape information is needed for conversion to work.
                            Set to True only if the model already has type/shape information for all tensors.
:return: converted ONNX ModelProto object

Examples:

::

    Example 1: Convert ONNX ModelProto object:
    import float16
    new_onnx_model = float16.convert_float_to_float16(onnx_model)

    Example 2: Convert ONNX model binary file:
    import onnx
    import float16
    onnx_model = onnx.load_model('model.onnx')
    new_onnx_model = float16.convert_float_to_float16(onnx_model)
    onnx.save_model(new_onnx_model, 'new_model.onnx')

Use the convert_float32_to_float16.py to convert a float32 model to a float16 model:

```
python convert_fp32_to_fp16.py --input $FLOAT_32_ONNX_MODEL_PATH --output $FLOAT_16_ONNX_MODEL_PATH
```

The conversion from float32 models to float16 models may result in
the generation of unnecessary operations such as casts in the model.
It is recommended to use onnx-simplifier to remove these redundant nodes.

Always-float inputs
-------------------

A few operator inputs are fixed as ``tensor(float)`` by the ONNX spec and cannot be float16
at all: ``Resize.scales``, ``GroupNorm.gamma``/``beta`` and so on. ONNX Runtime's converter
lists them in ``onnxruntime.transformers.float16.ALWAYS_FLOAT_INPUTS`` and, after taking the
graph to float16, casts them back to float32.

That cast is emitted once *per consumer*, with both the node name and the output tensor name
derived from the *source tensor* and no memoization, so a float initializer shared by N
consumers yields N identical ``Cast`` nodes that collide on their name and on their output.
Three defects follow, each only visible once the previous one is fixed:

1. duplicate node names and duplicate outputs, which ONNX Runtime rejects with
   ``This is an invalid model. Error: two nodes with same node name``;
2. the casts are appended to the end of ``graph.node``, after their consumers, so the graph
   is no longer topologically sorted;
3. replacing an *empty* initializer with a ``Cast`` output destroys the "an empty tensor
   means this optional input is absent" idiom, so shape inference can no longer tell that
   ``Resize`` is driven by ``sizes`` and reports ``Either 'sizes' or 'scales' must be
   provided, but not both of them``.

``repair_float16_model`` fixes all three at the root. When an always-float input is backed by
an initializer there is no reason to cast at runtime: the consumer is pointed at a float32
copy of that initializer and the now-dead ``Cast`` is deleted. No node is created, so (1) and
(2) cannot arise and the empty-tensor idiom survives.

When the always-float input is a real activation instead, the cast has to stay, and only (1)
and (2) apply: identical duplicates are dropped and the graph is put back into topological
order. ``convert()`` applies the repair automatically; it leaves models that do not hit the
bug untouched.
"""

from argparse import ArgumentParser, Namespace

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnxruntime.quantization.onnx_model import ONNXModel
from onnxruntime.transformers import float16
from onnxslim import slim

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

# Used when the installed ONNX Runtime predates ``float16.ALWAYS_FLOAT_INPUTS``; it mirrors
# the table that version introduced, which is still what ONNX Runtime carries today.
# ``Resize.scales`` is the only entry from the standard ONNX domain -- as of opset 27 it is
# the one live operator with an input fixed to ``tensor(float)`` while the operator itself
# handles float16, the deprecated ``Upsample`` aside. ``GroupNorm`` and ``SkipGroupNorm`` are
# com.microsoft contrib operators; the standard ``GroupNormalization`` takes its scale and
# bias as type T and so needs no entry.
_FALLBACK_ALWAYS_FLOAT_INPUTS: dict[str, list[int]] = {
    "Resize": [2],
    "GroupNorm": [1, 2],
    "SkipGroupNorm": [1, 2],
}


def _always_float_inputs(model: onnx.ModelProto) -> dict[str, list[int]]:
    """Map op_type to the input indices the ONNX spec fixes as ``tensor(float)``.

    Mirrors what ``convert_float_to_float16`` itself used, including its opset adjustment,
    so that this module undoes exactly the casts that function inserted. ``Resize`` gained
    its ``roi`` input in opset 11, which moved ``scales`` from index 1 to index 2.
    """
    table = dict(getattr(float16, "ALWAYS_FLOAT_INPUTS", _FALLBACK_ALWAYS_FLOAT_INPUTS))
    opset = max((o.version for o in model.opset_import if o.domain in ("", "ai.onnx")), default=11)
    if opset <= 10:
        table["Resize"] = [1]
    return table


def _tensor_names(graph: onnx.GraphProto) -> set[str]:
    """Every tensor name the graph already uses."""
    names = {initializer.name for initializer in graph.initializer}
    names |= {value.name for value in graph.input}
    names |= {value.name for value in graph.output}
    names |= {output for node in graph.node for output in node.output}
    return names


def _unique_name(base: str, taken: set[str]) -> str:
    """Return ``base``, or ``base_1``, ``base_2``, ... if ``base`` is already taken."""
    if base not in taken:
        return base
    index = 1
    while f"{base}_{index}" in taken:
        index += 1
    return f"{base}_{index}"


def _drop_orphan_nodes(graph: onnx.GraphProto, op_type: str) -> int:
    """Delete nodes of ``op_type`` whose outputs nobody consumes, and their value_info."""
    consumed = {node_input for node in graph.node for node_input in node.input}
    consumed |= {value.name for value in graph.output}
    dead = [
        index
        for index, node in enumerate(graph.node)
        if node.op_type == op_type and not any(output in consumed for output in node.output)
    ]
    orphan_outputs = {output for index in dead for output in graph.node[index].output}
    for index in sorted(dead, reverse=True):
        del graph.node[index]
    _drop_value_info(graph, orphan_outputs)
    return len(dead)


def _drop_value_info(graph: onnx.GraphProto, names: set[str]) -> None:
    """Remove the value_info entries for tensors that no longer exist."""
    stale = [index for index, value in enumerate(graph.value_info) if value.name in names]
    for index in sorted(stale, reverse=True):
        del graph.value_info[index]


def _drop_unused_initializers(graph: onnx.GraphProto, names: set[str]) -> int:
    """Delete the initializers in ``names`` that nothing references any more.

    Only called for initializers this module has just made redundant, never as a general
    cleanup pass, so an initializer that was dead before the repair is left alone.
    """
    referenced = {node_input for node in graph.node for node_input in node.input}
    referenced |= {value.name for value in graph.output}
    referenced |= {value.name for value in graph.input}  # keep initializers listed as inputs
    unused = {name for name in names if name not in referenced}
    stale = [index for index, initializer in enumerate(graph.initializer) if initializer.name in unused]
    for index in sorted(stale, reverse=True):
        del graph.initializer[index]
    _drop_value_info(graph, unused)
    return len(stale)


def _replace_always_float_casts(model: onnx.ModelProto) -> list[str]:
    """Replace initializer-backed always-float ``Cast`` nodes with float32 initializers.

    For every input listed in ``ALWAYS_FLOAT_INPUTS`` that is produced by a ``Cast`` to
    float32 over an initializer, point the consumer at a float32 copy of that initializer and
    drop the ``Cast``. One copy is made per source tensor however many consumers it has, so a
    shared initializer can no longer produce colliding ``Cast`` nodes. For an *empty*
    initializer this also preserves the "optional input absent" idiom that a ``Cast`` output
    cannot express to shape inference.

    Only the always-float input index is repointed. Other consumers of the same tensor -- for
    instance ``Resize.roi``, which does accept float16 -- keep the float16 original.

    :param model: float16 ONNX ModelProto to repair in place
    :return: one description per repaired input, empty when the model does not hit the bug
    :rtype: list[str]
    """
    graph = model.graph
    always_float_inputs = _always_float_inputs(model)
    initializers = {initializer.name: initializer for initializer in graph.initializer}
    producers = {output: node for node in graph.node for output in node.output}
    taken = _tensor_names(graph)
    fp32_copies: dict[str, str] = {}
    repaired: list[str] = []

    for node in graph.node:
        for index in always_float_inputs.get(node.op_type, []):
            if index >= len(node.input):
                continue
            cast = producers.get(node.input[index])
            if cast is None or cast.op_type != "Cast":
                continue
            if next((attr.i for attr in cast.attribute if attr.name == "to"), None) != TensorProto.FLOAT:
                continue
            source = cast.input[0]
            if source not in initializers:
                continue  # casting a genuine activation; that cast has to stay
            if source not in fp32_copies:
                array = numpy_helper.to_array(initializers[source]).astype(np.float32)
                copy_name = _unique_name(f"{source}_fp32", taken)
                taken.add(copy_name)
                graph.initializer.append(numpy_helper.from_array(array, copy_name))
                fp32_copies[source] = copy_name
            repaired.append(
                f"{node.op_type} '{node.name}' input[{index}]: {node.input[index]} -> "
                f"{fp32_copies[source]} (float32 initializer)"
            )
            node.input[index] = fp32_copies[source]

    if repaired:
        _drop_orphan_nodes(graph, "Cast")
        _drop_unused_initializers(graph, set(fp32_copies))
    return repaired


def _is_topologically_sorted(graph: onnx.GraphProto) -> bool:
    """True when every node appears after the node that produces each of its inputs."""
    positions = {output: index for index, node in enumerate(graph.node) for output in node.output}
    for index, node in enumerate(graph.node):
        if any(positions.get(node_input, -1) > index for node_input in node.input):
            return False
    return True


def _dedup_duplicate_outputs(model: onnx.ModelProto) -> int:
    """Drop nodes that re-produce a tensor an earlier node already produces.

    A defensive net for the non-initializer form of the same converter bug, where the
    always-float input is a real activation and the duplicate ``Cast`` nodes cannot be
    replaced by an initializer. Those duplicates are byte-identical, so keeping the first is
    lossless. A duplicate that is *not* identical is a different problem: it is reported and
    left in place rather than resolved by guesswork.

    :param model: ONNX ModelProto to deduplicate in place
    :return: number of nodes dropped
    :rtype: int
    """
    graph = model.graph
    first: dict[str, int] = {}
    dead: list[int] = []
    for index, node in enumerate(graph.node):
        for output in node.output:
            if output not in first:
                first[output] = index
                continue
            previous = graph.node[first[output]]
            if previous.SerializeToString() != node.SerializeToString():
                logger.warning(
                    f"Tensor '{output}' is produced by two different nodes ('{previous.name}' and "
                    f"'{node.name}'); leaving both in place, the model will not load as is."
                )
                continue
            dead.append(index)
            break
    for index in sorted(dead, reverse=True):
        del graph.node[index]
    return len(dead)


def repair_float16_model(model: onnx.ModelProto) -> onnx.ModelProto:
    """Repair the always-float casts that ONNX Runtime's float16 converter emits.

    See the module docstring for the three defects this works around: initializer-backed casts
    are replaced by float32 initializers, identical duplicate nodes are dropped, and the graph
    is put back into topological order if the appended casts left it out of order. A model
    that does not hit the bug is returned unchanged, so this is safe to call on the output of
    every conversion.

    :param model: float16 ONNX ModelProto, as returned by ``convert_float_to_float16``
    :return: the repaired model
    :rtype: onnx.ModelProto

    Examples:

    .. code-block:: python

        from quark.onnx.tools.convert_fp32_to_fp16 import repair_float16_model

        model_fp16 = repair_float16_model(model_fp16)
    """
    repaired = _replace_always_float_casts(model)
    deduplicated = _dedup_duplicate_outputs(model)
    if repaired:
        logger.info(f"Replaced {len(repaired)} always-float cast input(s) with float32 initializers.")
        for description in repaired:
            logger.debug(description)
    if deduplicated:
        logger.info(f"Dropped {deduplicated} node(s) that duplicated an existing output.")

    # The converter appends its casts to the end of graph.node, after the nodes that consume
    # them. That alone leaves the graph out of topological order, and so does removing some of
    # them above; either way the result is a graph onnx.checker rejects.
    if _is_topologically_sorted(model.graph):
        return model
    try:
        onnx_model = ONNXModel(model)
        onnx_model.topological_sort()
    except Exception as e:
        logger.warning(f"Could not restore topological order of the float16 model: {e}")
        return model
    logger.info("Restored the topological order of the float16 model.")
    return onnx_model.model


def parse_args() -> Namespace:
    parser = ArgumentParser("float32Converter")
    parser.add_argument("input", type=str)
    parser.add_argument("output", type=str)
    parser.add_argument("--keep_io_types", action="store_true")
    parser.add_argument("--disable_shape_infer", action="store_true")
    parser.add_argument("--save_as_external_data", action="store_true")
    parser.add_argument("--all_tensors_to_one_file", action="store_true")
    parser.add_argument("--not_simplify", action="store_true")
    args, _ = parser.parse_known_args()
    return args


def convert(args: Namespace) -> None:
    model = onnx.load(args.input)
    model_fp16 = float16.convert_float_to_float16(
        model, keep_io_types=args.keep_io_types, disable_shape_infer=args.disable_shape_infer
    )
    model_fp16 = repair_float16_model(model_fp16)
    if args.not_simplify:
        model_simp = model_fp16
    else:
        try:
            model_simp = slim(model_fp16)
        except Exception as e:
            print(f"Fail to Simplify ONNX model because of {e}.")
            model_simp = model_fp16

    onnx.save(
        model_simp,
        args.output,
        save_as_external_data=args.save_as_external_data,
        all_tensors_to_one_file=args.all_tensors_to_one_file,
    )
    print(f"Convert the float32 model {args.input} to the float16 model {args.output}.")


if __name__ == "__main__":
    args = parse_args()
    convert(args)
