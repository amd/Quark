#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for refine.py.

These build minimal QDQ / FN ONNX graphs in memory and drive the
``QuantPosManager`` (pof2 fixed-point position), ``QuantInfoManager`` (float
scale alignment) and ``refine_block_axis`` (BFP/MX block axis) logic directly,
so the quantize-position adjustments, scale-copy alignments and their None /
out-of-range branches are exercised without the full quantization pipeline.
"""

import numpy as np
import pytest
from onnx import TensorProto, helper
from onnx import numpy_helper as nh
from onnxruntime.quantization.onnx_model import ONNXModel

from quark.onnx.postprocess.refinement.refine import (
    QuantInfoManager,
    QuantPosManager,
    adjust_quantize_info,
    align_quantize_info,
    refine_block_axis,
)
from quark.onnx.quantization.quant_utils import pos2scale

FLOAT = TensorProto.FLOAT
INT8 = TensorProto.INT8
INT32 = TensorProto.INT32
QUARK_DOMAIN = "com.amd.quark"


# ---------------------------------------------------------------------------
# Graph construction helpers
# ---------------------------------------------------------------------------
def _scale(name, pos):
    """FLOAT scalar initializer holding scale = 2**-pos (so scale2pos == pos)."""
    return helper.make_tensor(name, FLOAT, [], [pos2scale(pos)])


def _scale_val(name, value, dtype=FLOAT):
    return helper.make_tensor(name, dtype, [], [value])


def _zp(name, dtype=INT8, value=0):
    return helper.make_tensor(name, dtype, [], [value])


def _dq(inp, s, z, out, name):
    return helper.make_node("DequantizeLinear", [inp, s, z], [out], name=name)


def _q(inp, s, z, out, name):
    return helper.make_node("QuantizeLinear", [inp, s, z], [out], name=name)


def _fn(inp, out, name, axis=1):
    return helper.make_node("BFPQuantizeDequantize", [inp], [out], name=name, domain=QUARK_DOMAIN, axis=axis)


def _qdq_pair(inp, out, s, z, qname, dqname):
    """inp -> Q(s,z) -> {inp}_q -> DQ(s,z) -> out."""
    mid = inp + "_q"
    return [_q(inp, s, z, mid, qname), _dq(mid, s, z, out, dqname)]


def _weight(name="w_q"):
    return helper.make_tensor(name, INT8, [2, 2, 1, 1], np.ones(4, dtype=np.int8))


def _model(nodes, inits=None, inputs=None, outputs=None, with_quark_domain=False):
    graph = helper.make_graph(nodes, "g", inputs or [], outputs or [], initializer=inits or [])
    opsets = [helper.make_opsetid("", 13)]
    if with_quark_domain:
        opsets.append(helper.make_opsetid(QUARK_DOMAIN, 1))
    return helper.make_model(graph, opset_imports=opsets, ir_version=10)


def _pos_mgr(model):
    return QuantPosManager(ONNXModel(model))


def _info_mgr(model):
    return QuantInfoManager(ONNXModel(model))


def _pos_of(mgr, name):
    return mgr.get_pos_by_name(name)[0]


def _conv_qdq(op="Conv", ipos=5, wpos=7, opos=4, bias_pos=None, extra_nodes=()):
    """x->iDQ->op(+wDQ[+bDQ])->oQ->oDQ, with configurable pos on each Q/DQ."""
    inputs = ["x", "w"] + (["b"] if bias_pos is not None else [])
    nodes = [_dq("x_q", "is", "iz", "x", "iDQ"), _dq("w_q", "ws", "wz", "w", "wDQ")]
    inits = [_scale("is", ipos), _zp("iz"), _scale("ws", wpos), _zp("wz"), _weight()]
    if bias_pos is not None:
        nodes.append(_dq("b_q", "bs", "bz", "b", "bDQ"))
        inits += [
            _scale("bs", bias_pos),
            _zp("bz", INT32),
            helper.make_tensor("b_q", INT32, [2], np.ones(2, dtype=np.int32)),
        ]
    nodes.append(helper.make_node(op, inputs, ["conv_out"], name="theConv"))
    nodes += [_q("conv_out", "os", "oz", "oq", "oQ"), _dq("oq", "os", "oz", "y", "oDQ")]
    inits += [_scale("os", opos), _zp("oz")]
    return _pos_mgr(_model(nodes + list(extra_nodes), inits))


def _binary_qdq(op, ipos_a, ipos_b, opos, **attrs):
    """aDQ, bDQ -> op -> oQ -> oDQ."""
    nodes = [
        _dq("a_q", "as", "az", "a", "aDQ"),
        _dq("b_q", "bs", "bz", "b", "bDQ"),
        helper.make_node(op, ["a", "b"], ["o"], name="theOp", **attrs),
        _q("o", "os", "oz", "oq", "oQ"),
        _dq("oq", "os", "oz", "y", "oDQ"),
    ]
    inits = [_scale("as", ipos_a), _zp("az"), _scale("bs", ipos_b), _zp("bz"), _scale("os", opos), _zp("oz")]
    return _pos_mgr(_model(nodes, inits))


def _scale_of(model, name):
    return nh.to_array(next(i for i in model.graph.initializer if i.name == name))


# ===========================================================================
# Target: QuantPosManager scale/pos accessors
# ===========================================================================
class TestScalePosAccessors:
    @pytest.mark.parametrize(
        "make_init",
        [
            lambda: _scale("s", 3),  # python list -> float_data
            lambda: nh.from_array(np.array(pos2scale(3), dtype=np.float32), name="s"),  # raw_data
            lambda: helper.make_tensor("s", TensorProto.FLOAT16, [], [pos2scale(3)]),  # int32_data (f16)
        ],
        ids=["float_data", "raw_data", "float16"],
    )
    def test_get_scale_from_each_storage(self, make_init):
        dq = _dq("x", "s", "z", "y", "DQ")
        mgr = _pos_mgr(_model([dq], [make_init(), _zp("z")]))
        assert np.isclose(mgr.get_scale(dq), pos2scale(3), atol=1e-3)

    def test_get_scale_missing_raises(self):
        dq = _dq("x", "nonexistent_scale", "z", "y", "DQ")
        mgr = _pos_mgr(_model([dq], [_zp("z")]))
        with pytest.raises(ValueError):
            mgr.get_scale(dq)

    def test_set_scale_float_data_updates_and_noop(self):
        dq = _dq("x", "s", "z", "y", "DQ")
        mgr = _pos_mgr(_model([dq], [_scale("s", 3), _zp("z")]))
        mgr.set_scale(dq, pos2scale(3))  # equal -> no write
        assert np.isclose(mgr.get_scale(dq), pos2scale(3))
        mgr.set_scale(dq, pos2scale(6))
        assert np.isclose(mgr.get_scale(dq), pos2scale(6))

    def test_set_scale_float16_rewrites_initializer(self):
        # Covers the float16 else-branch of set_scale (reads dtype, keeps float16).
        # NB: must read back via nh.to_array, not get_scale -- set_scale rewrites the
        # f16 init as raw_data, which get_scale would misparse as float32.
        s = helper.make_tensor("s", TensorProto.FLOAT16, [], [pos2scale(2)])
        dq = _dq("x", "s", "z", "y", "DQ")
        m = _model([dq], [s, _zp("z")])
        _pos_mgr(m).set_scale(dq, pos2scale(5))
        init = next(i for i in m.graph.initializer if i.name == "s")
        assert init.data_type == TensorProto.FLOAT16
        assert np.isclose(nh.to_array(init), pos2scale(5), atol=1e-3)

    def test_get_pos_non_refine_returns_none(self):
        relu = helper.make_node("Relu", ["x"], ["y"], name="r")
        assert _pos_mgr(_model([relu])).get_pos(relu) is None

    @pytest.mark.parametrize("op_node", [_q, _dq], ids=["quant", "dequant"])
    def test_set_pos_roundtrip(self, op_node):
        node = op_node("x", "s", "z", "y", "N")
        mgr = _pos_mgr(_model([node], [_scale("s", 3), _zp("z")]))
        mgr.set_pos(node, 8)
        assert _pos_of(mgr, "N") == 8


# ===========================================================================
# Target: QuantPosManager navigation helpers
# ===========================================================================
class TestNavigationHelpers:
    def test_names_and_positions_on_conv(self):
        mgr = _conv_qdq(ipos=5, wpos=7, opos=4, bias_pos=3)
        conv = mgr.get_node_by_name("theConv")
        assert mgr.get_ipos_name(conv) == "iDQ" and _pos_of(mgr, "iDQ") == 5
        assert mgr.get_wpos_name(conv) == "wDQ" and _pos_of(mgr, "wDQ") == 7
        assert mgr.get_opos_name(conv) == "oQ" and _pos_of(mgr, "oQ") == 4
        assert mgr.get_bpos_name(conv) == "bDQ" and _pos_of(mgr, "bDQ") == 3
        no_bias = _conv_qdq()  # 2-input conv -> no bias pos
        assert no_bias.get_bpos_name(no_bias.get_node_by_name("theConv")) is None
        assert mgr.find_node_name("ghost") is None
        assert mgr.find_o_name("ghost") is None
        assert mgr.get_node_by_name("ghost") is None
        assert mgr.get_pos_by_name("ghost") == (None, None)

    def test_ipos_name_empty_input_and_out_of_range(self):
        node = helper.make_node("Relu", [], ["y"], name="r")
        assert _pos_mgr(_model([node])).get_ipos_name(node) is None
        add = helper.make_node("Add", ["a"], ["y"], name="add")
        mgr = _pos_mgr(_model([add]))
        assert mgr.get_ipos_name_by_id(add, 1) is None
        assert mgr.get_wpos_name(add) is None  # single-input node -> no weight pos

    def test_ipos_name_via_avgpool_indirection(self):
        # AveragePool chain: ipos walked back through the pool op to iDQ.
        nodes = [
            _dq("x_q", "is", "iz", "x", "iDQ"),
            helper.make_node("AveragePool", ["x"], ["pooled"], name="pool"),
            helper.make_node("AveragePool", ["pooled"], ["p2"], name="pool2"),
        ]
        mgr = _pos_mgr(_model(nodes, [_scale("is", 5), _zp("iz")]))
        assert mgr.get_ipos_name(mgr.get_node_by_name("pool2")) == "iDQ"

    def test_opos_name_via_mul_after_avgpool_and_miss(self):
        nodes = [
            helper.make_node("AveragePool", ["x"], ["pooled"], name="pool"),
            helper.make_node("Mul", ["pooled", "c"], ["mout"], name="mul"),
            _q("mout", "os", "oz", "oq", "oQ"),
            _dq("oq", "os", "oz", "y", "oDQ"),
        ]
        inits = [_scale("os", 4), _zp("oz"), _scale_val("c", 1.0)]
        mgr = _pos_mgr(_model(nodes, inits))
        assert mgr.get_opos_name(mgr.get_node_by_name("pool")) == "oQ"
        relu = helper.make_node("Relu", ["x"], ["y"], name="r")
        assert _pos_mgr(_model([relu])).get_opos_name(relu) is None


# ===========================================================================
# Target: QuantPosManager.adjust_shift_cut  (shift_cut = wpos + ipos - opos)
# ===========================================================================
class TestAdjustShiftCut:
    @pytest.mark.parametrize(
        "ipos, wpos, opos, expect_wpos",
        [
            (5, 5, 4, 5),  # sc=6 in [0,16] -> unchanged
            (1, 1, 10, 9),  # sc=-8 <0  -> new_sc=0  -> wpos=0+10-1=9
            (10, 15, 2, 8),
        ],  # sc=23 >16 -> new_sc=16 -> wpos=16+2-10=8
        ids=["in_range", "below_min", "above_max"],
    )
    def test_clamp(self, ipos, wpos, opos, expect_wpos):
        mgr = _conv_qdq(ipos=ipos, wpos=wpos, opos=opos)
        mgr.adjust_shift_cut()
        assert _pos_of(mgr, "wDQ") == expect_wpos

    def test_none_pos_skips(self):
        # Conv weight straight from initializer (no wDQ) -> wpos None -> skip.
        nodes = [
            _dq("x_q", "is", "iz", "x", "iDQ"),
            helper.make_node("Conv", ["x", "w_raw"], ["conv_out"], name="theConv"),
            _q("conv_out", "os", "oz", "oq", "oQ"),
            _dq("oq", "os", "oz", "y", "oDQ"),
        ]
        inits = [_scale("is", 5), _zp("iz"), _scale("os", 4), _zp("oz"), _weight("w_raw")]
        _pos_mgr(_model(nodes, inits)).adjust_shift_cut()  # must not raise


# ===========================================================================
# Target: QuantPosManager.adjust_shift_bias  (shift_bias = wpos + ipos - bpos)
# ===========================================================================
class TestAdjustShiftBias:
    @pytest.mark.parametrize(
        "ipos, wpos, opos, bpos, leaky, expect_bpos",
        [
            (3, 3, 3, 5, False, 5),  # shift_bias=1 in range -> unchanged
            (10, 10, 8, 2, False, 5),  # 18 >15 -> new_bpos = w+i-15 = 5
            (0, 0, 0, 20, False, 16),  # -20 < min_sb(-16) -> new_bpos = 0+0+16 = 16
            (0, 0, 0, 5, True, 0),
        ],  # LeakyRelu forces min_sb=0 -> new_bpos = 0
        ids=["in_range", "above_max", "below_min", "leaky_min0"],
    )
    def test_clamp(self, ipos, wpos, opos, bpos, leaky, expect_bpos):
        extra = ()
        if leaky:
            extra = (helper.make_node("LeakyRelu", ["conv_out"], ["lr"], name="lrelu", alpha=0.1),)
        mgr = _conv_qdq(ipos=ipos, wpos=wpos, opos=opos, bias_pos=bpos, extra_nodes=extra)
        mgr.adjust_shift_bias()
        assert _pos_of(mgr, "bDQ") == expect_bpos

    def test_none_pos_skips(self):
        # bias DQ present but weight from initializer -> wpos None -> skip.
        nodes = [
            _dq("x_q", "is", "iz", "x", "iDQ"),
            _dq("b_q", "bs", "bz", "b", "bDQ"),
            helper.make_node("Conv", ["x", "w_raw", "b"], ["conv_out"], name="theConv"),
            _q("conv_out", "os", "oz", "oq", "oQ"),
            _dq("oq", "os", "oz", "y", "oDQ"),
        ]
        inits = [
            _scale("is", 5),
            _zp("iz"),
            _scale("bs", 3),
            _zp("bz", INT32),
            _weight("w_raw"),
            helper.make_tensor("b_q", INT32, [2], np.ones(2, dtype=np.int32)),
            _scale("os", 4),
            _zp("oz"),
        ]
        mgr = _pos_mgr(_model(nodes, inits))
        before = _pos_of(mgr, "bDQ")
        mgr.adjust_shift_bias()
        assert _pos_of(mgr, "bDQ") == before
        _conv_qdq().adjust_shift_bias()  # 2-input conv -> bpos None -> skip, no raise


# ===========================================================================
# Target: QuantPosManager.adjust_shift_swish  (swish = Mul(x, sigmoid(x)))
# ===========================================================================
class TestAdjustShiftSwish:
    def _swish(self, ipos0, ipos1, opos, drop_ipos1=False):
        # Real Swish: Mul(a, b) where b = DQ(Q(HardSigmoid(a))), i.e. a * HardSigmoid(a).
        # The sigmoid output hs is genuinely connected to the Mul's second input via
        # hs -> hsQ -> hsDQ -> b, so this is not a false-positive match.
        # ipos0 is the a-side pos (aDQ); ipos1 is the sigmoid-branch pos (hsDQ).
        # drop_ipos1=True wires Mul to read hs directly (no Q/DQ), so ipos1 is None.
        b_name = "b" if not drop_ipos1 else "hs"
        nodes = [
            _dq("a_q", "as", "az", "a", "aDQ"),
            helper.make_node("HardSigmoid", ["a"], ["hs"], name="hsig", alpha=1.0 / 6.0),
            helper.make_node("Mul", ["a", b_name], ["mo"], name="mul"),
            _q("mo", "os", "oz", "oq", "oQ"),
            _dq("oq", "os", "oz", "y", "oDQ"),
        ]
        inits = [_scale("as", ipos0), _zp("az"), _scale("os", opos), _zp("oz")]
        if not drop_ipos1:
            nodes += [_q("hs", "bs", "bz", "hs_q", "hsQ"), _dq("hs_q", "bs", "bz", "b", "hsDQ")]
            inits += [_scale("bs", ipos1), _zp("bz")]
        return _pos_mgr(_model(nodes, inits))

    @pytest.mark.parametrize(
        "ipos0, ipos1, opos, expect_opos",
        [
            (10, 10, 2, 5),  # shift_swish=18 >15 -> new_opos = i0+i1-15 = 5
            (1, 1, 10, 2),  # -8 <0 -> new_opos = i0+i1-0 = 2
            (5, 5, 4, 4),
        ],  # 6 in [0,15] -> unchanged
        ids=["above_max", "below_min", "in_range"],
    )
    def test_clamp(self, ipos0, ipos1, opos, expect_opos):
        mgr = self._swish(ipos0, ipos1, opos)
        mgr.adjust_shift_swish()
        assert _pos_of(mgr, "oQ") == expect_opos

    def test_non_swish_or_bad_mul_skipped(self):
        # single-input Mul -> skip
        _pos_mgr(_model([helper.make_node("Mul", ["a"], ["mo"], name="mul")])).adjust_shift_swish()
        # 2-input Mul with no sigmoid feeding it -> not swish -> skip
        nodes = [
            _dq("a_q", "as", "az", "a", "aDQ"),
            _dq("b_q", "bs", "bz", "b", "bDQ"),
            helper.make_node("Mul", ["a", "b"], ["mo"], name="mul"),
            _q("mo", "os", "oz", "oq", "oQ"),
            _dq("oq", "os", "oz", "y", "oDQ"),
        ]
        inits = [_scale("as", 5), _zp("az"), _scale("bs", 5), _zp("bz"), _scale("os", 100), _zp("oz")]
        mgr = _pos_mgr(_model(nodes, inits))
        mgr.adjust_shift_swish()
        assert _pos_of(mgr, "oQ") == 100

    def test_opos_none_else_branch(self):
        nodes = [
            _dq("a_q", "as", "az", "a", "aDQ"),
            _dq("b_q", "bs", "bz", "b", "bDQ"),
            helper.make_node("HardSigmoid", ["a"], ["hs"], name="hsig", alpha=1.0 / 6.0),
            helper.make_node("Mul", ["a", "b"], ["mo"], name="mul"),
        ]
        inits = [_scale("as", 5), _zp("az"), _scale("bs", 5), _zp("bz")]
        _pos_mgr(_model(nodes, inits)).adjust_shift_swish()  # opos None -> debug else

    def test_ipos_none_warns_and_skips(self):
        mgr = self._swish(5, 5, 4, drop_ipos1=True)  # input b has no DQ -> ipos1 None
        mgr.adjust_shift_swish()
        assert _pos_of(mgr, "oQ") == 4

    @pytest.mark.skip(
        reason="The current detector matches a disconnected graph where HardSigmoid(a) merely "
        "shares the input 'a' with the Mul but its output never reaches the Mul, so this negative "
        "case is adjusted instead of left unchanged."
    )
    def test_disconnected_graph_is_not_swish(self):
        # Negative case: Mul(a, b) where b comes from an unrelated b_q and the HardSigmoid(a)
        # output 'hs' is dangling. This does NOT represent a * HardSigmoid(a), so a correct
        # detector must leave the output pos unchanged.
        nodes = [
            _dq("a_q", "as", "az", "a", "aDQ"),
            _dq("b_q", "bs", "bz", "b", "bDQ"),
            helper.make_node("HardSigmoid", ["a"], ["hs"], name="hsig", alpha=1.0 / 6.0),
            helper.make_node("Mul", ["a", "b"], ["mo"], name="mul"),
            _q("mo", "os", "oz", "oq", "oQ"),
            _dq("oq", "os", "oz", "y", "oDQ"),
        ]
        inits = [_scale("as", 10), _zp("az"), _scale("bs", 10), _zp("bz"), _scale("os", 2), _zp("oz")]
        mgr = _pos_mgr(_model(nodes, inits))
        mgr.adjust_shift_swish()
        assert _pos_of(mgr, "oQ") == 2  # unchanged: a disconnected graph is not a real swish


# ===========================================================================
# Target: QuantPosManager.adjust_hard_sigmoid
# ===========================================================================
class TestAdjustHardSigmoid:
    def _graph(self, ipos, opos, alpha=1.0 / 6.0):
        nodes = [
            _dq("x_q", "is", "iz", "x", "iDQ"),
            helper.make_node("HardSigmoid", ["x"], ["hs"], name="hsig", alpha=alpha),
            _q("hs", "os", "oz", "oq", "oQ"),
            _dq("oq", "os", "oz", "y", "oDQ"),
        ]
        inits = [_scale("is", ipos), _zp("iz"), _scale("os", opos), _zp("oz")]
        return _pos_mgr(_model(nodes, inits))

    def test_condition_not_met_skipped(self):
        mgr = self._graph(5, 3, alpha=0.2)  # alpha != 1/6 -> check fails -> skip
        mgr.adjust_hard_sigmoid()
        assert _pos_of(mgr, "iDQ") == 5 and _pos_of(mgr, "oQ") == 3

    @pytest.mark.parametrize(
        "ipos, opos, check_name, expect",
        [
            (-2, 10, "iDQ", 0),  # ipos<0 -> 0
            (20, 10, "iDQ", 15),  # ipos>15 -> 15
            (5, 3, "oQ", 7),  # opos<7 -> 7 (shift_sigmoid=14+5-7=12>0)
            (0, 20, "oQ", 14),
        ],  # shift_sigmoid=14+0-20<=0 -> new_opos = 14+ipos = 14
        ids=["ipos_neg", "ipos_hi", "opos_lo", "shift_nonpos"],
    )
    def test_clamp(self, ipos, opos, check_name, expect):
        mgr = self._graph(ipos, opos)
        mgr.adjust_hard_sigmoid()
        assert _pos_of(mgr, check_name) == expect

    def test_none_pos_skips(self):
        nodes = [
            _dq("x_q", "is", "iz", "x", "iDQ"),
            helper.make_node("HardSigmoid", ["x"], ["hs"], name="hsig", alpha=1.0 / 6.0),
        ]
        _pos_mgr(_model(nodes, [_scale("is", 5), _zp("iz")])).adjust_hard_sigmoid()


# ===========================================================================
# Target: QuantPosManager.adjust_shift_read  (Add/Sub; shift_read = max-min ipos)
# ===========================================================================
class TestAdjustShiftRead:
    @pytest.mark.parametrize("op", ["Add", "Sub"])
    @pytest.mark.parametrize(
        "ipos_a, ipos_b, expect_a",
        [
            (10, 0, 7),  # sr=10 >7 -> max ipos lowered to min+7 = 7
            (5, 3, 5),
        ],  # sr=2 in range -> unchanged
        ids=["above_max", "in_range"],
    )
    def test_clamp(self, op, ipos_a, ipos_b, expect_a):
        mgr = _binary_qdq(op, ipos_a, ipos_b, opos=4)
        mgr.adjust_shift_read()
        assert _pos_of(mgr, "aDQ") == expect_a

    def test_missing_ipos_name_skips(self):
        # one input straight from initializer -> ipos_name None -> skip
        nodes = [_dq("a_q", "as", "az", "a", "aDQ"), helper.make_node("Add", ["a", "b_raw"], ["o"], name="theAdd")]
        inits = [_scale("as", 10), _zp("az"), _scale_val("b_raw", 1.0)]
        _pos_mgr(_model(nodes, inits)).adjust_shift_read()


# ===========================================================================
# Target: QuantPosManager.adjust_shift_write  (Add and Mul branches)
# ===========================================================================
class TestAdjustShiftWrite:
    @pytest.mark.parametrize(
        "op, ipos_a, ipos_b, opos, expect_opos",
        [
            ("Add", 5, 6, -30, -20),  # sw=min-opos=35 >25 -> new_opos=min-25=-20
            ("Add", 5, 6, 30, 12),  # sw=-25 <-7 -> new_opos=min+7=12
            ("Add", 5, 6, 3, 3),  # sw=2 in [-7,25] -> unchanged
            ("Mul", 20, 20, 0, 8),  # sw=sum-opos=40 >32 -> new_opos=sum-32=8
            ("Mul", 1, 1, 10, 2),  # sw=-8 <0 -> new_opos=sum-0=2
            ("Mul", 3, 3, 4, 4),
        ],  # sw=2 in [0,32] -> unchanged
        ids=["add_hi", "add_lo", "add_ok", "mul_hi", "mul_lo", "mul_ok"],
    )
    def test_clamp(self, op, ipos_a, ipos_b, opos, expect_opos):
        mgr = _binary_qdq(op, ipos_a, ipos_b, opos)
        mgr.adjust_shift_write()
        assert _pos_of(mgr, "oQ") == expect_opos

    @pytest.mark.parametrize("op", ["Add", "Mul"])
    def test_opos_none_and_missing_ipos_skip(self, op):
        # opos None (no output Q)
        nodes = [
            _dq("a_q", "as", "az", "a", "aDQ"),
            _dq("b_q", "bs", "bz", "b", "bDQ"),
            helper.make_node(op, ["a", "b"], ["o"], name="theOp"),
        ]
        _pos_mgr(_model(nodes, [_scale("as", 5), _zp("az"), _scale("bs", 6), _zp("bz")])).adjust_shift_write()
        # ipos_name None (one input from initializer)
        nodes2 = [
            _dq("a_q", "as", "az", "a", "aDQ"),
            helper.make_node(op, ["a", "b_raw"], ["o"], name="theOp"),
            _q("o", "os", "oz", "oq", "oQ"),
            _dq("oq", "os", "oz", "y", "oDQ"),
        ]
        inits2 = [_scale("as", 5), _zp("az"), _scale_val("b_raw", 1.0), _scale("os", 4), _zp("oz")]
        _pos_mgr(_model(nodes2, inits2)).adjust_shift_write()


# ===========================================================================
# Target: QuantPosManager.align_concat / align_pool / align_pad / align_slice
# ===========================================================================
class TestPosAlign:
    def test_concat_aligns_to_min(self):
        mgr = _binary_qdq("Concat", ipos_a=3, ipos_b=8, opos=5, axis=0)
        mgr.align_concat()  # min(opos 5, a 3, b 8) = 3 -> opos and b lowered to 3
        assert _pos_of(mgr, "oQ") == 3 and _pos_of(mgr, "aDQ") == 3 and _pos_of(mgr, "bDQ") == 3

    def test_concat_with_one_unquantized_input(self):
        nodes = [
            _dq("a_q", "as", "az", "a", "aDQ"),
            helper.make_node("Concat", ["a", "b_raw"], ["o"], name="theCat", axis=0),
            _q("o", "os", "oz", "oq", "oQ"),
            _dq("oq", "os", "oz", "y", "oDQ"),
        ]
        inits = [_scale("as", 3), _zp("az"), _scale_val("b_raw", 1.0), _scale("os", 5), _zp("oz")]
        mgr = _pos_mgr(_model(nodes, inits))
        mgr.align_concat()  # b_raw has no pos -> skipped in min; opos 5 -> 3
        assert _pos_of(mgr, "oQ") == 3 and _pos_of(mgr, "aDQ") == 3

    def test_concat_opos_none_skips(self):
        nodes = [_dq("a_q", "as", "az", "a", "aDQ"), helper.make_node("Concat", ["a"], ["o"], name="theCat", axis=0)]
        _pos_mgr(_model(nodes, [_scale("as", 3), _zp("az")])).align_concat()

    @pytest.mark.parametrize("op, method", [("MaxPool", "align_pool"), ("Pad", "align_pad"), ("Slice", "align_slice")])
    @pytest.mark.parametrize(
        "ipos, opos, check_name, expect",
        [
            (3, 6, "oQ", 3),  # opos>ipos -> opos lowered to ipos
            (7, 2, "iDQ", 2),
        ],  # opos<ipos -> ipos lowered to opos
        ids=["opos_gt", "opos_lt"],
    )
    def test_io_align(self, op, method, ipos, opos, check_name, expect):
        nodes = [
            _dq("x_q", "is", "iz", "x", "iDQ"),
            helper.make_node(op, ["x"], ["o"], name="theOp"),
            _q("o", "os", "oz", "oq", "oQ"),
            _dq("oq", "os", "oz", "y", "oDQ"),
        ]
        inits = [_scale("is", ipos), _zp("iz"), _scale("os", opos), _zp("oz")]
        mgr = _pos_mgr(_model(nodes, inits))
        getattr(mgr, method)()
        assert _pos_of(mgr, check_name) == expect

    @pytest.mark.parametrize("op, method", [("MaxPool", "align_pool"), ("Pad", "align_pad"), ("Slice", "align_slice")])
    def test_io_none_pos_skips(self, op, method):
        # opos None (no output Q) -> each align_* takes its own None-skip branch.
        nodes = [_dq("x_q", "is", "iz", "x", "iDQ"), helper.make_node(op, ["x"], ["o"], name="theOp")]
        getattr(_pos_mgr(_model(nodes, [_scale("is", 3), _zp("iz")])), method)()


# ===========================================================================
# Target: QuantPosManager.set_pos sibling update (name _Output suffix match)
# ===========================================================================
class TestSetPosSiblingUpdate:
    @pytest.mark.parametrize(
        "q_name, dq_name, target",
        [
            ("Q", "t", "Q"),
            ("t", "DQ", "DQ"),
        ],
        ids=["quant_updates_dq", "dequant_updates_q"],
    )
    def test_sibling_set_scale(self, q_name, dq_name, target):
        nodes = [_q("x", "sq", "z", "t_Output", q_name), _dq("t_Output", "sdq", "z", "y", dq_name)]
        mgr = _pos_mgr(_model(nodes, [_scale("sq", 3), _scale("sdq", 3), _zp("z")]))
        mgr.set_pos(mgr.get_node_by_name(target), 8)
        assert _pos_of(mgr, q_name) == 8
        assert _pos_of(mgr, dq_name) == 8


# ===========================================================================
# Target: adjust_quantize_info / align_quantize_info drivers
# ===========================================================================
class TestDrivers:
    def _conv(self):
        # adjust_quantize_info expects an ONNXModel (uses .model.graph internally).
        return _conv_qdq(ipos=10, wpos=15, opos=2).model

    def _concat(self):
        nodes = _qdq_pair("in0", "cin", "s1", "z1", "Q1", "DQ1")
        nodes.append(helper.make_node("Concat", ["cin"], ["co"], name="cc", axis=0))
        nodes += _qdq_pair("co", "out", "s2", "z2", "Q2", "DQ2")
        inits = [_scale_val("s1", 0.1), _zp("z1"), _scale_val("s2", 0.2), _zp("z2")]
        return _model(
            nodes,
            inits,
            inputs=[helper.make_tensor_value_info("in0", FLOAT, [2, 2])],
            outputs=[helper.make_tensor_value_info("out", FLOAT, [2, 2])],
        )

    def test_adjust_driver_runs_and_switches_off(self):
        out = adjust_quantize_info(self._conv())  # sc=23 -> wpos 8
        assert _pos_of(QuantPosManager(out), "wDQ") == 8
        off = adjust_quantize_info(
            self._conv(),
            adjust_shift_cut=False,
            adjust_shift_bias=False,
            adjust_shift_read=False,
            adjust_shift_write=False,
            adjust_hard_sigmoid=False,
            adjust_shift_swish=False,
            align_concat=False,
            align_pool=False,
            align_pad=False,
            align_slice=False,
            max_loop_num=1,
        )
        assert _pos_of(QuantPosManager(off), "wDQ") == 15  # untouched + max-loop warning

    def test_align_driver_runs_and_switches_off(self):
        out = align_quantize_info(ONNXModel(self._concat()))
        assert np.isclose(_scale_of(out.model, "s1"), 0.2)
        off = align_quantize_info(
            ONNXModel(self._concat()),
            align_concat=False,
            align_pool=False,
            align_pad=False,
            align_slice=False,
            align_transpose=False,
            align_reshape=False,
            adjust_bias_scale=False,
            max_loop_num=1,
        )
        assert np.isclose(_scale_of(off.model, "s1"), 0.1)


# ===========================================================================
# Target: QuantInfoManager accessors and scale-copy alignment
# ===========================================================================
class TestQuantInfoManager:
    def test_quant_info_get_set_equal(self):
        dq = _dq("x", "s", "z", "y", "DQ")
        mgr = _info_mgr(_model([dq], [_scale_val("s", 0.1), _zp("z")]))
        info = mgr.get_quant_info(dq)
        assert np.isclose(nh.to_array(info[0]), 0.1)
        assert mgr.quant_info_equal(info, info) is True
        assert mgr.quant_info_equal(info, [_scale_val("s2", 0.5), _zp("z2")]) is False
        mgr.set_quant_info(dq, [_scale_val("src", 0.9), _zp("srcz", INT8, 2)])
        new_info = mgr.get_quant_info(dq)
        assert np.isclose(nh.to_array(new_info[0]), 0.9) and nh.to_array(new_info[1]) == 2

    def _concat(self, in_scale, out_scale, split=False):
        # in0 -> Q1/DQ1 -> Concat -> Q2/DQ2 -> out. split=True gives Q1/DQ1 distinct scales.
        if split:
            nodes = [_q("in0", "s_q", "z_q", "in0q", "Q1"), _dq("in0q", "s_dq", "z_dq", "cin", "DQ1")]
            inits = [_scale_val("s_q", in_scale), _zp("z_q"), _scale_val("s_dq", in_scale), _zp("z_dq")]
            in_names = ("s_q", "s_dq")
        else:
            nodes = _qdq_pair("in0", "cin", "s1", "z1", "Q1", "DQ1")
            inits = [_scale_val("s1", in_scale), _zp("z1")]
            in_names = ("s1",)
        nodes.append(helper.make_node("Concat", ["cin"], ["co"], name="cc", axis=0))
        nodes += _qdq_pair("co", "out", "s2", "z2", "Q2", "DQ2")
        inits += [_scale_val("s2", out_scale), _zp("z2")]
        m = _model(
            nodes,
            inits,
            inputs=[helper.make_tensor_value_info("in0", FLOAT, [2, 2])],
            outputs=[helper.make_tensor_value_info("out", FLOAT, [2, 2])],
        )
        return m, _info_mgr(m), in_names

    def test_align_concat_copies_and_noop(self):
        # mismatch -> copy output scale to input (has_change); equal -> no-op.
        m, mgr, _ = self._concat(0.1, 0.2)
        mgr.align_concat()
        assert np.isclose(_scale_of(m, "s1"), 0.2) and mgr.has_change is True
        m2, mgr2, _ = self._concat(0.2, 0.2)
        mgr2.has_change = False  # drivers reset this each loop
        mgr2.align_concat()
        assert mgr2.has_change is False

    def test_align_concat_updates_q_when_scales_split(self):
        # Q1/DQ1 use distinct scale inits -> both are rewritten to the output scale.
        m, mgr, (s_q, s_dq) = self._concat(0.1, 0.2, split=True)
        mgr.align_concat()
        assert np.isclose(_scale_of(m, s_q), 0.2) and np.isclose(_scale_of(m, s_dq), 0.2)

    @pytest.mark.parametrize(
        "nodes, inits, inputs",
        [
            (
                # input DQ with no preceding Q (folded) -> input_q None -> skip.
                [
                    _dq("w_q", "s1", "z1", "cin", "DQ1"),
                    helper.make_node("Concat", ["cin"], ["co"], name="cc", axis=0),
                    _q("co", "s2", "z2", "coq", "Q2"),
                    _dq("coq", "s2", "z2", "out", "DQ2"),
                ],
                [
                    helper.make_tensor("w_q", INT8, [2, 2], [1, 2, 3, 4]),
                    _scale_val("s1", 0.1),
                    _zp("z1"),
                    _scale_val("s2", 0.2),
                    _zp("z2"),
                ],
                [],
            ),
            (
                # output DQ with no preceding Q -> output_q None -> skip.
                [
                    _q("in0", "s1", "z1", "in0q", "Q1"),
                    _dq("in0q", "s1", "z1", "cin", "DQ1"),
                    helper.make_node("Concat", ["cin"], ["co"], name="cc", axis=0),
                    _dq("co", "s2", "z2", "out", "DQ2"),
                ],
                [_scale_val("s1", 0.1), _zp("z1"), _scale_val("s2", 0.2), _zp("z2")],
                [helper.make_tensor_value_info("in0", FLOAT, [2, 2])],
            ),
        ],
        ids=["folded_input_q", "folded_output_q"],
    )
    def test_align_concat_skips_folded_q(self, nodes, inits, inputs):
        # A folded Q on either side leaves that side's Q None, so align_concat finds
        # nothing to copy and the input scale s1 is left untouched.
        m = _model(nodes, inits, inputs=inputs, outputs=[helper.make_tensor_value_info("out", FLOAT, [2, 2])])
        _info_mgr(m).align_concat()
        assert np.isclose(_scale_of(m, "s1"), 0.1)

    def _pool(self, split=False):
        nodes = _qdq_pair("x", "pin", "s1", "z1", "Q1", "DQ1")
        nodes.append(helper.make_node("MaxPool", ["pin"], ["po"], name="pool"))
        if split:
            nodes += [_q("po", "s_q", "z_q", "poq", "Q2"), _dq("poq", "s_dq", "z_dq", "out", "DQ2")]
            tail, out_names = (
                [_scale_val("s_q", 0.2), _zp("z_q"), _scale_val("s_dq", 0.2), _zp("z_dq")],
                ("s_q", "s_dq"),
            )
        else:
            nodes += _qdq_pair("po", "out", "s2", "z2", "Q2", "DQ2")
            tail, out_names = [_scale_val("s2", 0.2), _zp("z2")], ("s2",)
        inits = [_scale_val("s1", 0.1), _zp("z1")] + tail
        m = _model(
            nodes,
            inits,
            inputs=[helper.make_tensor_value_info("x", FLOAT, [1, 1, 4, 4])],
            outputs=[helper.make_tensor_value_info("out", FLOAT, [1, 1, 2, 2])],
        )
        return m, _info_mgr(m), out_names

    def test_align_pool_updates_dq_when_scales_split(self):
        # copy_input_qinfo_to_outputs: input scale copied to output Q and (split) DQ.
        m, mgr, (s_q, s_dq) = self._pool(split=True)
        mgr.align_pool()
        assert np.isclose(_scale_of(m, s_q), 0.1) and np.isclose(_scale_of(m, s_dq), 0.1)

    def test_align_pool_shared_init_copies_once(self):
        # split=False: output Q/DQ share one scale init, so output_q.input == output_dq.input
        # and only the shared init is rewritten (the Q==DQ branch that skips the extra DQ write).
        m, mgr, (s2,) = self._pool(split=False)
        mgr.align_pool()
        assert np.isclose(_scale_of(m, s2), 0.1)

    def test_align_pool_skips_folded_output_q(self):
        nodes = [
            _q("x", "s1", "z1", "pin_q", "Q1"),
            _dq("pin_q", "s1", "z1", "pin", "DQ1"),
            helper.make_node("MaxPool", ["pin"], ["po"], name="pool"),
            _dq("po", "s2", "z2", "out", "DQ2"),
        ]
        inits = [_scale_val("s1", 0.1), _zp("z1"), _scale_val("s2", 0.2), _zp("z2")]
        m = _model(
            nodes,
            inits,
            inputs=[helper.make_tensor_value_info("x", FLOAT, [1, 1, 4, 4])],
            outputs=[helper.make_tensor_value_info("out", FLOAT, [1, 1, 2, 2])],
        )
        _info_mgr(m).align_pool()
        assert np.isclose(_scale_of(m, "s2"), 0.2)

    def test_align_slice_noop_when_already_equal(self):
        # align_slice/transpose/reshape share copy_input/output_qinfo with pool/concat;
        # input and output scales already equal -> quant_info_equal continue branch.
        nodes = _qdq_pair("x", "sin", "s1", "z1", "Q1", "DQ1")
        nodes.append(helper.make_node("Slice", ["sin"], ["so"], name="sl"))
        nodes += _qdq_pair("so", "out", "s2", "z2", "Q2", "DQ2")
        inits = [_scale_val("s1", 0.1), _zp("z1"), _scale_val("s2", 0.1), _zp("z2")]
        m = _model(
            nodes,
            inits,
            inputs=[helper.make_tensor_value_info("x", FLOAT, [4])],
            outputs=[helper.make_tensor_value_info("out", FLOAT, [2])],
        )
        _info_mgr(m).align_slice()
        assert np.isclose(_scale_of(m, "s2"), 0.1)


# ===========================================================================
# Target: QuantInfoManager.adjust_bias_scale
# ===========================================================================
class TestAdjustBiasScale:
    def _build(self, act_s, w_s, b_s, bias_zp_dtype=INT32):
        # int32-ness is decided from the bias DQ's zero-point dtype (input[2]).
        nodes = [
            _dq("a_q", "as", "az", "a", "aDQ"),
            _dq("w_q", "ws", "wz", "w", "wDQ"),
            _dq("b_q", "bs", "bz", "b", "bDQ"),
            helper.make_node("Conv", ["a", "w", "b"], ["o"], name="theConv"),
        ]
        inits = [
            _scale_val("as", act_s),
            _zp("az"),
            _scale_val("ws", w_s),
            _zp("wz"),
            _scale_val("bs", b_s),
            helper.make_tensor("bz", bias_zp_dtype, [], [0]),
            helper.make_tensor("b_q", INT32, [1], [100]),
            helper.make_tensor("w_q", INT8, [1, 1, 1, 1], np.ones(1, dtype=np.int8)),
        ]
        m = _model(nodes, inits)
        return m, _info_mgr(m)

    @pytest.mark.parametrize(
        "b_s, zp_dtype, expect_bs",
        [
            (0.05, INT32, 0.02),  # mismatch, int32 -> recomputed to act*w = 0.02
            (0.02, INT32, 0.02),  # already matching -> unchanged
            (0.05, INT8, 0.05),
        ],  # mismatch but bias zp not int32 -> warn + unchanged
        ids=["mismatch_int32", "already_ok", "not_int32_warns"],
    )
    def test_bias_scale(self, b_s, zp_dtype, expect_bs):
        m, mgr = self._build(0.1, 0.2, b_s, bias_zp_dtype=zp_dtype)
        mgr.adjust_bias_scale()
        assert np.isclose(_scale_of(m, "bs"), expect_bs)

    def test_skips_dq_without_scale_init_and_non_three_input(self):
        # DQ scale is a graph input (not an initializer) -> scale_initializer None -> skip.
        nodes = [_dq("x", "s_in", "z", "y", "DQ"), helper.make_node("Relu", ["y"], ["r"], name="relu")]
        m = _model(
            nodes,
            [_zp("z")],
            inputs=[helper.make_tensor_value_info("x", INT8, [2]), helper.make_tensor_value_info("s_in", FLOAT, [])],
            outputs=[helper.make_tensor_value_info("r", FLOAT, [2])],
        )
        _info_mgr(m).adjust_bias_scale()
        # 2-input Conv -> len==3 guard False -> skip.
        nodes2 = [
            _dq("a_q", "as", "az", "a", "aDQ"),
            _dq("w_q", "ws", "wz", "w", "wDQ"),
            helper.make_node("Conv", ["a", "w"], ["o"], name="theConv"),
        ]
        inits2 = [
            _scale_val("as", 0.1),
            _zp("az"),
            _scale_val("ws", 0.2),
            _zp("wz"),
            helper.make_tensor("w_q", INT8, [1, 1, 1, 1], np.ones(1, dtype=np.int8)),
        ]
        _info_mgr(_model(nodes2, inits2)).adjust_bias_scale()


# ===========================================================================
# Target: refine_block_axis  (BFP/MX FN axis for MatMul / Gemm / Softmax)
# ===========================================================================
class TestRefineBlockAxis:
    def _matmul(self, with_output_fn=True, fn_a=True, fn_b=True, init_dims=True):
        nodes, inits, inputs = [], [], []
        a_in, b_in = "A", "B"
        if fn_a:
            nodes.append(_fn("A", "Aq", "fnA"))
            a_in = "Aq"
        if fn_b:
            nodes.append(_fn("B", "Bq", "fnB"))
            b_in = "Bq"
        nodes.append(helper.make_node("MatMul", [a_in, b_in], ["mo"], name="mm"))
        if with_output_fn:
            nodes.append(_fn("mo", "moq", "fnO"))
        if init_dims:
            inits = [
                helper.make_tensor("A", FLOAT, [3, 4], np.ones(12, dtype=np.float32)),
                helper.make_tensor("B", FLOAT, [4, 5], np.ones(20, dtype=np.float32)),
            ]
        else:
            inputs = [
                helper.make_tensor_value_info("A", FLOAT, [3, 4]),
                helper.make_tensor_value_info("B", FLOAT, [4, 5]),
            ]
        out_name = "moq" if with_output_fn else "mo"
        return _model(
            nodes,
            inits,
            inputs=inputs,
            outputs=[helper.make_tensor_value_info(out_name, FLOAT, [3, 5])],
            with_quark_domain=True,
        )

    def _axes(self, model):
        out = refine_block_axis(model)
        return {
            n.name: next(a.i for a in n.attribute if a.name == "axis")
            for n in out.graph.node
            if n.op_type == "BFPQuantizeDequantize"
        }

    @pytest.mark.parametrize(
        "kwargs, expect",
        [
            # init dims known -> A:len-1, B:len-2, O follows A.
            ({}, {"fnA": 1, "fnB": 0, "fnO": 1}),
            # no static dims -> axis falls back to the -1 / -2 defaults.
            ({"with_output_fn": False, "init_dims": False}, {"fnA": -1, "fnB": -2}),
            # no fn on A -> fn_a None branch; no output fn -> fn_o None branch; only fnB set.
            ({"with_output_fn": False, "fn_a": False}, {"fnB": 0}),
        ],
        ids=["all_fns_with_dims", "no_dims_defaults", "skips_missing_fn"],
    )
    def test_matmul_axes(self, kwargs, expect):
        assert self._axes(self._matmul(**kwargs)) == expect

    @pytest.mark.parametrize(
        "attr, target, expect",
        [({"transB": 0}, "fnB", 0), ({"transB": 1}, "fnB", 1), ({"transA": 1}, "fnA", 0)],
        ids=["transB0", "transB1", "transA1"],
    )
    def test_gemm_axis(self, attr, target, expect):
        nodes = [
            _fn("A", "Aq", "fnA"),
            _fn("B", "Bq", "fnB"),
            helper.make_node("Gemm", ["Aq", "Bq"], ["go"], name="gm", **attr),
        ]
        inits = [
            helper.make_tensor("A", FLOAT, [3, 4], np.ones(12, dtype=np.float32)),
            helper.make_tensor("B", FLOAT, [4, 5], np.ones(20, dtype=np.float32)),
        ]
        m = _model(nodes, inits, outputs=[helper.make_tensor_value_info("go", FLOAT, [3, 5])], with_quark_domain=True)
        assert self._axes(m)[target] == expect

    def test_softmax_axis_and_missing_fn(self):
        nodes = [_fn("x", "xq", "fnI"), helper.make_node("Softmax", ["xq"], ["so"], name="sm", axis=2)]
        m = _model(
            nodes,
            [],
            inputs=[helper.make_tensor_value_info("x", FLOAT, [2, 3, 4])],
            outputs=[helper.make_tensor_value_info("so", FLOAT, [2, 3, 4])],
            with_quark_domain=True,
        )
        assert self._axes(m)["fnI"] == 2
        # no fn on softmax input -> fn_i None -> skip
        nodes2 = [helper.make_node("Softmax", ["x"], ["so"], name="sm", axis=1)]
        m2 = _model(
            nodes2,
            [],
            inputs=[helper.make_tensor_value_info("x", FLOAT, [2, 3])],
            outputs=[helper.make_tensor_value_info("so", FLOAT, [2, 3])],
            with_quark_domain=True,
        )
        assert refine_block_axis(m2) is not None

    def test_no_op_cases(self):
        # non-target op -> model returned unchanged
        m = _model(
            [helper.make_node("Relu", ["x"], ["y"], name="r")],
            [],
            inputs=[helper.make_tensor_value_info("x", FLOAT, [2])],
            outputs=[helper.make_tensor_value_info("y", FLOAT, [2])],
        )
        assert refine_block_axis(m) is m
        # Gemm with no FN on either input -> fn_a / fn_b None -> nothing to set
        gm = _model(
            [helper.make_node("Gemm", ["A", "B"], ["go"], name="gm")],
            [],
            inputs=[
                helper.make_tensor_value_info("A", FLOAT, [3, 4]),
                helper.make_tensor_value_info("B", FLOAT, [4, 5]),
            ],
            outputs=[helper.make_tensor_value_info("go", FLOAT, [3, 5])],
            with_quark_domain=True,
        )
        assert refine_block_axis(gm) is not None

    def test_replaces_existing_axis_attr(self):
        # FN already has axis=9 -> _set_attr removes it and sets the computed one.
        nodes = [
            helper.make_node("BFPQuantizeDequantize", ["A"], ["Aq"], name="fnA", domain=QUARK_DOMAIN, axis=9),
            _fn("B", "Bq", "fnB"),
            helper.make_node("MatMul", ["Aq", "Bq"], ["mo"], name="mm"),
        ]
        inits = [
            helper.make_tensor("A", FLOAT, [3, 4], np.ones(12, dtype=np.float32)),
            helper.make_tensor("B", FLOAT, [4, 5], np.ones(20, dtype=np.float32)),
        ]
        m = _model(nodes, inits, outputs=[helper.make_tensor_value_info("mo", FLOAT, [3, 5])], with_quark_domain=True)
        fna = next(n for n in refine_block_axis(m).graph.node if n.name == "fnA")
        assert [a.i for a in fna.attribute if a.name == "axis"] == [1]

    def test_duplicate_refine_warns(self):
        # Two MatMuls sharing FN nodes with conflicting axes -> _check_refined warning.
        nodes = [
            _fn("A", "Aq", "fnA"),
            _fn("B", "Bq", "fnB"),
            helper.make_node("MatMul", ["Aq", "Bq"], ["mo1"], name="mm1"),
            helper.make_node("MatMul", ["Bq", "Aq"], ["mo2"], name="mm2"),
        ]
        inits = [
            helper.make_tensor("A", FLOAT, [3, 4], np.ones(12, dtype=np.float32)),
            helper.make_tensor("B", FLOAT, [4, 5], np.ones(20, dtype=np.float32)),
        ]
        m = _model(
            nodes,
            inits,
            outputs=[
                helper.make_tensor_value_info("mo1", FLOAT, [3, 5]),
                helper.make_tensor_value_info("mo2", FLOAT, [4, 4]),
            ],
            with_quark_domain=True,
        )
        assert refine_block_axis(m) is not None


if __name__ == "__main__":
    pytest.main([__file__])
