#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for the always-float cast repair in ``quark.onnx.tools.convert_fp32_to_fp16``.

A few operator inputs are fixed as ``tensor(float)`` by the ONNX spec, so ONNX Runtime's
float16 converter casts them back after taking the graph to float16. It emits that cast once
per consumer, named after the source tensor, which makes a shared float tensor produce
colliding ``Cast`` nodes and leaves the graph unsorted. These tests build both shapes of the
problem and check that conversion now yields a model onnx.checker and ONNX Runtime accept.
"""

import copy
import tempfile
import unittest
from argparse import Namespace
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.transformers import float16

from quark.onnx.tools.convert_fp32_to_fp16 import (
    _FALLBACK_ALWAYS_FLOAT_INPUTS,
    _always_float_inputs,
    convert,
    repair_float16_model,
)

OPSET = 19
IR_VERSION = 10


def _make_model(nodes, inputs, outputs, initializers):
    graph = helper.make_graph(nodes, "g", inputs, outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])
    model.ir_version = IR_VERSION
    onnx.checker.check_model(model, full_check=True)
    return model


def shared_empty_initializer_model(num_resize=3):
    """Resize nodes sharing one *empty* float initializer as both ``roi`` and ``scales``.

    This is the InstSeg_v1 shape: an empty tensor in those positions is the ONNX idiom for
    "this optional input is absent", and the nodes are driven by ``sizes`` instead.
    """
    initializers = [
        numpy_helper.from_array(np.zeros((0,), np.float32), "roi_scales"),
        numpy_helper.from_array(np.array([1, 3, 16, 16], np.int64), "sizes"),
    ]
    nodes, resize_outputs = [], []
    for i in range(num_resize):
        nodes.append(
            helper.make_node(
                "Resize", ["X", "roi_scales", "roi_scales", "sizes"], [f"r{i}"], name=f"Resize_{i}", mode="nearest"
            )
        )
        resize_outputs.append(f"r{i}")
    accumulator = resize_outputs[0]
    for i in range(1, num_resize):
        nodes.append(helper.make_node("Add", [accumulator, resize_outputs[i]], [f"a{i}"], name=f"Add_{i}"))
        accumulator = f"a{i}"
    nodes.append(helper.make_node("Identity", [accumulator], ["Y"], name="Out"))
    return _make_model(
        nodes,
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 3, 16, 16])],
        initializers,
    )


def shared_activation_model(num_resize=2):
    """Resize nodes sharing a ``scales`` tensor that is computed at runtime.

    The always-float input is not initializer-backed here, so its cast cannot be replaced by
    an initializer and has to survive -- only the duplicates and the node order are repaired.
    """
    initializers = [numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], np.float32), "base")]
    nodes = [helper.make_node("Mul", ["base", "base"], ["scales"], name="MakeScales")]
    resize_outputs = []
    for i in range(num_resize):
        nodes.append(helper.make_node("Resize", ["X", "", "scales"], [f"r{i}"], name=f"Resize_{i}", mode="nearest"))
        resize_outputs.append(f"r{i}")
    nodes.append(helper.make_node("Add", resize_outputs, ["Y"], name="Out"))
    return _make_model(
        nodes,
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 4, 4])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 16, 16])],
        initializers,
    )


def plain_model():
    """A model with no always-float input, which the repair must leave untouched."""
    initializers = [numpy_helper.from_array(np.ones((2, 3, 1, 1), np.float32), "w")]
    nodes = [
        helper.make_node("Conv", ["X", "w"], ["c"], name="Conv_0"),
        helper.make_node("Relu", ["c"], ["Y"], name="Relu_0"),
    ]
    return _make_model(
        nodes,
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 3, 4, 4])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 4, 4])],
        initializers,
    )


def to_float16(model):
    return float16.convert_float_to_float16(copy.deepcopy(model), keep_io_types=False)


def duplicate_node_names(model):
    return {name: count for name, count in Counter(n.name for n in model.graph.node).items() if count > 1}


def run(model, feed):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory, "m.onnx").as_posix()
        onnx.save(model, path)
        session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
        return session.run(None, feed)


class TestAlwaysFloatInputs(unittest.TestCase):
    def test_fallback_matches_onnxruntime(self):
        # The fallback only applies to an ONNX Runtime too old to export the table, so it has
        # to stay in step with the one ONNX Runtime actually uses.
        table = getattr(float16, "ALWAYS_FLOAT_INPUTS", None)
        if table is None:
            self.skipTest(f"onnxruntime {onnxruntime.__version__} does not export ALWAYS_FLOAT_INPUTS")
        self.assertEqual(table, _FALLBACK_ALWAYS_FLOAT_INPUTS)

    def test_resize_index_follows_the_opset(self):
        # Resize gained its `roi` input in opset 11, which moved `scales` from 1 to 2. The
        # repair has to use the same index the converter used, or it undoes nothing.
        def table_at(opset):
            model = copy.deepcopy(plain_model())
            del model.opset_import[:]
            model.opset_import.append(helper.make_opsetid("", opset))
            return _always_float_inputs(model)

        self.assertEqual(table_at(10)["Resize"], [1])
        for opset in (11, 13, 19, OPSET):
            self.assertEqual(table_at(opset)["Resize"], [2])

    def test_resize_scales_is_the_only_standard_always_float_input(self):
        # Documents why the table carries a single standard-domain entry: GroupNorm and
        # SkipGroupNorm are com.microsoft contrib ops, and the standard GroupNormalization
        # takes its scale and bias as type T. If a future opset adds another float-only
        # input to a float16-capable op, this fails and the repair needs revisiting.
        float_only = set()
        for schema in onnx.defs.get_all_schemas():
            if schema.domain not in ("", "ai.onnx") or schema.deprecated:
                continue
            constraints = {c.type_param_str: set(c.allowed_type_strs) for c in schema.type_constraints}
            if not any("tensor(float16)" in allowed for allowed in constraints.values()):
                continue
            for index, value in enumerate(schema.inputs):
                if constraints.get(value.type_str, {value.type_str}) == {"tensor(float)"}:
                    float_only.add((schema.name, index))
        self.assertEqual(float_only, {("Resize", 2)})


class TestRepairFloat16Model(unittest.TestCase):
    def test_converter_emits_colliding_casts(self):
        # Reports the premise of the repair rather than enforcing it. ONNX Runtime has since
        # memoized the cast per source tensor on its main branch, so on a new enough release
        # the duplicates are gone and only the two remaining defects -- the appended casts
        # leaving the graph unsorted, and the empty-initializer idiom -- are left to repair.
        duplicates = duplicate_node_names(to_float16(shared_empty_initializer_model()))
        if not duplicates:
            self.skipTest(
                f"onnxruntime {onnxruntime.__version__} no longer emits one Cast per consumer; "
                "the deduplication half of the repair is not exercised here."
            )
        self.assertEqual(duplicates, {"roi_scales_cast_to_fp32_node": 3})

    def test_shared_empty_initializer_is_repaired(self):
        repaired = repair_float16_model(to_float16(shared_empty_initializer_model()))

        self.assertEqual(duplicate_node_names(repaired), {})
        self.assertEqual([n for n in repaired.graph.node if n.op_type == "Cast"], [])
        onnx.checker.check_model(repaired, full_check=True)

        # The empty "this optional input is absent" marker survives, as float32.
        empty_float32 = [
            t
            for t in repaired.graph.initializer
            if t.data_type == TensorProto.FLOAT and int(np.prod(t.dims)) == 0 and t.dims == [0]
        ]
        self.assertEqual(len(empty_float32), 1)
        scales = {n.input[2] for n in repaired.graph.node if n.op_type == "Resize"}
        self.assertEqual(scales, {empty_float32[0].name})

        outputs = run(repaired, {"X": np.full((1, 3, 8, 8), 0.5, np.float16)})
        self.assertEqual(outputs[0].shape, (1, 3, 16, 16))
        self.assertEqual(outputs[0].dtype, np.float16)

    def test_shared_activation_is_deduplicated_and_sorted(self):
        repaired = repair_float16_model(to_float16(shared_activation_model()))

        self.assertEqual(duplicate_node_names(repaired), {})
        # The cast is over a runtime tensor, so one of them has to stay.
        self.assertEqual(len([n for n in repaired.graph.node if n.op_type == "Cast"]), 1)
        onnx.checker.check_model(repaired, full_check=True)

        outputs = run(repaired, {"X": np.full((1, 1, 4, 4), 0.5, np.float16)})
        self.assertEqual(outputs[0].shape, (1, 1, 16, 16))

    def test_model_without_always_float_inputs_is_untouched(self):
        converted = to_float16(plain_model())
        before = converted.SerializeToString()
        self.assertEqual(repair_float16_model(converted).SerializeToString(), before)

    def test_repair_is_idempotent(self):
        once = repair_float16_model(to_float16(shared_empty_initializer_model()))
        before = once.SerializeToString()
        self.assertEqual(repair_float16_model(once).SerializeToString(), before)

    def test_convert_writes_a_loadable_model(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory, "fp32.onnx").as_posix()
            target = Path(directory, "fp16.onnx").as_posix()
            onnx.save(shared_empty_initializer_model(), source)

            convert(
                Namespace(
                    input=source,
                    output=target,
                    keep_io_types=False,
                    disable_shape_infer=False,
                    save_as_external_data=False,
                    all_tensors_to_one_file=False,
                    not_simplify=True,
                )
            )

            onnx.checker.check_model(onnx.load(target), full_check=True)
            session = onnxruntime.InferenceSession(target, providers=["CPUExecutionProvider"])
            self.assertEqual(session.get_inputs()[0].type, "tensor(float16)")


if __name__ == "__main__":
    unittest.main()
