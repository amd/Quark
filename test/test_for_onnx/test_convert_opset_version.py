#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for ``quark.onnx.tools.convert_opset_version``.

``target_opset`` is an exact pin by default: the model is converted to it whether that raises or
lowers its opset. ``upgrade_only=True`` turns it into a floor, so a model already at or above the
target is returned untouched. That opt-in exists because lowering an opset discards the semantics
of any newer operator the model uses, and ``onnx.version_converter`` raises outright when it
cannot represent one at the older version.

The opset lookup is domain-aware on purpose: ``opset_import`` is an unordered list that may carry
several domains, so reading index 0 can compare a non-``ai.onnx`` version against the target and
either skip a conversion that was needed or run one that was not.
"""

import unittest
from unittest import mock

import onnx
from onnx import TensorProto, helper

import quark.onnx.tools.convert_opset_version as convert_mod
from quark.onnx.tools.convert_opset_version import _ai_onnx_opset, convert_opset_version


def _make_model(opset_imports):
    """A trivial but valid model carrying the given opset imports."""
    node = helper.make_node("Identity", ["x"], ["y"])
    graph = helper.make_graph(
        [node],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    model = helper.make_model(graph, opset_imports=opset_imports)
    model.ir_version = 10
    return model


class TestAiOnnxOpsetLookup(unittest.TestCase):
    def test_default_domain_is_found(self):
        self.assertEqual(_ai_onnx_opset(_make_model([helper.make_opsetid("", 13)])), 13)

    def test_explicit_ai_onnx_domain_is_found(self):
        self.assertEqual(_ai_onnx_opset(_make_model([helper.make_opsetid("ai.onnx", 17)])), 17)

    def test_not_confused_by_a_leading_non_default_domain(self):
        """index 0 is not reliably the ai.onnx entry; the lookup must select by domain."""
        model = _make_model([helper.make_opsetid("ai.onnx.ml", 5), helper.make_opsetid("", 13)])
        self.assertEqual(model.opset_import[0].version, 5)  # what a naive index-0 read would get
        self.assertEqual(_ai_onnx_opset(model), 13)

    def test_ambiguous_model_returns_none(self):
        """Zero or several ai.onnx entries: report 'unknown' rather than guess."""
        self.assertIsNone(_ai_onnx_opset(_make_model([helper.make_opsetid("com.microsoft", 1)])))
        duplicated = _make_model([helper.make_opsetid("", 13)])
        duplicated.opset_import.append(helper.make_opsetid("ai.onnx", 17))
        self.assertIsNone(_ai_onnx_opset(duplicated))


class TestConvertOpsetVersionDefault(unittest.TestCase):
    """Without upgrade_only the target is an exact pin, in both directions."""

    def test_below_target_is_upgraded(self):
        model = _make_model([helper.make_opsetid("", 13)])
        converted = convert_opset_version(model, 21)
        self.assertEqual(_ai_onnx_opset(converted), 21)

    def test_above_target_is_downgraded(self):
        """The default must still honour a lower target -- that is the forced conversion."""
        model = _make_model([helper.make_opsetid("", 22)])
        converted = convert_opset_version(model, 18)
        self.assertEqual(_ai_onnx_opset(converted), 18)


class TestConvertOpsetVersionUpgradeOnly(unittest.TestCase):
    """With upgrade_only the target is a floor and the opset is never lowered."""

    def test_below_target_is_still_upgraded(self):
        model = _make_model([helper.make_opsetid("", 13)])
        converted = convert_opset_version(model, 21, upgrade_only=True)
        self.assertEqual(_ai_onnx_opset(converted), 21)

    def test_above_target_is_left_untouched(self):
        """A higher opset must survive, byte for byte."""
        model = _make_model([helper.make_opsetid("", 22)])
        before = model.SerializeToString()
        converted = convert_opset_version(model, 21, upgrade_only=True)
        self.assertEqual(_ai_onnx_opset(converted), 22)
        self.assertEqual(converted.SerializeToString(), before)

    def test_equal_to_target_is_left_untouched(self):
        model = _make_model([helper.make_opsetid("", 21)])
        before = model.SerializeToString()
        converted = convert_opset_version(model, 21, upgrade_only=True)
        self.assertEqual(_ai_onnx_opset(converted), 21)
        self.assertEqual(converted.SerializeToString(), before)

    def test_skip_decision_uses_the_ai_onnx_entry_not_index_zero(self):
        """A high-versioned foreign domain at index 0 must not suppress a needed upgrade.

        Without the domain-aware lookup the guard reads 22 >= 21 and skips, leaving ai.onnx at 13
        — which for the FP8 flow would emit float8 QDQ nodes ONNX Runtime cannot load.
        """
        model = _make_model([helper.make_opsetid("com.microsoft", 22), helper.make_opsetid("", 13)])
        self.assertEqual(model.opset_import[0].version, 22)  # the misleading index-0 value
        converted = convert_opset_version(model, 21, upgrade_only=True)
        self.assertEqual(_ai_onnx_opset(converted), 21)

    def test_undeterminable_opset_falls_through_to_the_converter(self):
        """With no ai.onnx entry we cannot prove a skip is safe, so hand it to the converter.

        Asserted on the call itself rather than on an output opset: such a model is malformed and
        the real converter rejects it, which would mask whether the floor guard had skipped.
        """
        model = _make_model([helper.make_opsetid("com.microsoft", 1)])
        self.assertIsNone(_ai_onnx_opset(model))

        with mock.patch.object(convert_mod.version_converter, "convert_version", return_value=model) as converter:
            convert_opset_version(model, 21, upgrade_only=True)

        converter.assert_called_once_with(model, 21)

    def test_upgraded_model_is_still_valid(self):
        model = _make_model([helper.make_opsetid("", 13)])
        onnx.checker.check_model(convert_opset_version(model, 21, upgrade_only=True), full_check=True)


if __name__ == "__main__":
    unittest.main()
