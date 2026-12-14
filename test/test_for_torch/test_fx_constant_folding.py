#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Training semantics and coverage of bounded FX constant propagation."""

import copy
from unittest.mock import patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import Graph, GraphModule
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

from quark.common.utils.import_utils import export_for_training, is_package_lower_or_equal
from quark.torch.quantization.graph.optimization.pre_quant.constant_folding import CONSTANT_ATTRIBUTE, ConstantEvaluator
from quark.torch.quantization.graph.optimization.pre_quant.opt_pass_before_quant import FoldConstantDivQOPass


def _export(model, example):
    return export_for_training(model, (example,)).module()


def _constant_attr(graph, name):
    # Hand-built fixtures explicitly model attributes created from literals by
    # Quark. A register_buffer call alone must never grant this provenance.
    node = graph.get_attr(name)
    node.meta[CONSTANT_ATTRIBUTE] = True
    return node


@pytest.mark.parametrize("requires_grad", [True, False])
def test_parameter_expression_preserves_updates_and_gradient(requires_grad):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor([2.0, 3.0]), requires_grad=requires_grad)

        def forward(self, x):
            return x + self.weight * 2

    before = _export(Model(), torch.zeros(2))
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    for model in (before, after):
        if requires_grad:
            model(torch.zeros(2)).sum().backward()
            torch.testing.assert_close(model.weight.grad, torch.tensor([2.0, 2.0]))
        with torch.no_grad():
            model.weight.add_(1)
    torch.testing.assert_close(before(torch.zeros(2)), after(torch.zeros(2)))


@pytest.mark.parametrize("alias", [False, True])
def test_mutable_buffer_is_not_frozen(alias):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("counter", torch.ones(1))

        def forward(self, x):
            value = self.counter.view(1) if alias else self.counter
            value.add_(1)
            return x + self.counter * 2

    before = _export(Model(), torch.zeros(1))
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    for _ in range(2):
        torch.testing.assert_close(before(torch.zeros(1)), after(torch.zeros(1)))
    torch.testing.assert_close(before.counter, after.counter)


def test_shared_storage_with_parameter_is_not_constant():
    module = torch.nn.Module()
    module.register_parameter("weight", torch.nn.Parameter(torch.ones(2, dtype=torch.int32), requires_grad=False))
    module.register_buffer("snapshot", module.weight.detach())
    graph = Graph()
    x = graph.placeholder("x")
    const = graph.call_function(torch.ops.aten.mul.Tensor, (_constant_attr(graph, "snapshot"), 2))
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, const)))
    gm = GraphModule(module, graph)
    # GraphModule only retains referenced attributes; retain the trainable owner.
    gm.register_parameter("weight", module.weight)
    FoldConstantDivQOPass()(gm)
    with torch.no_grad():
        gm.weight.add_(1)
    torch.testing.assert_close(gm(torch.zeros(2, dtype=torch.int32)), torch.full((2,), 4, dtype=torch.int32))


def test_rng_and_unused_random_operations_are_preserved():
    graph = Graph()
    x = graph.placeholder("x")
    # The random op is unused: folding another branch must not DCE its RNG effect.
    graph.call_function(torch.ops.aten.rand.default, ([2],))
    zeros = graph.call_function(torch.ops.aten.zeros.default, ([2],))
    uniform = graph.call_function(torch.ops.aten.uniform_.default, (zeros,))
    ones = graph.call_function(torch.ops.aten.ones.default, ([2],), {"dtype": torch.int32})
    result = graph.call_function(torch.ops.aten.add.Tensor, (x, ones))
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (result, uniform)))
    before = GraphModule(torch.nn.Module(), graph)
    after = copy.deepcopy(before)
    rng = torch.get_rng_state().clone()
    FoldConstantDivQOPass()(after)
    assert torch.equal(rng, torch.get_rng_state())
    with torch.random.fork_rng(devices=[]):
        for model in (before, after):
            torch.manual_seed(72)
            outputs = [model(torch.zeros(2)) for _ in range(2)]
            if model is before:
                reference = outputs
            else:
                for a, b in zip(reference, outputs, strict=True):
                    torch.testing.assert_close(a, b)
    assert not torch.equal(outputs[0], outputs[1])


def test_oversized_factory_is_rejected_before_real_execution():
    graph = Graph()
    x = graph.placeholder("x")
    node = graph.call_function(torch.ops.aten.ones.default, ([10000],), {"dtype": torch.int32})
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, node)))
    gm = GraphModule(torch.nn.Module(), graph)
    original = torch._ops.OpOverload.__call__

    def guarded(op, *args, **kwargs):
        if (
            op is torch.ops.aten.ones.default
            and torch.device(kwargs.get("device") or "cpu").type != "meta"
            and not any(isinstance(m, FakeTensorMode) for m in _get_current_dispatch_mode_stack())
        ):
            pytest.fail("Oversized factory executed with real storage")
        return original(op, *args, **kwargs)

    with patch.object(torch._ops.OpOverload, "__call__", guarded):
        evaluator = ConstantEvaluator(gm, max_bytes=16)
        assert not isinstance(evaluator.evaluate(node), torch.Tensor)


def test_fresh_constant_output_does_not_become_persistent_storage():
    class Model(torch.nn.Module):
        def forward(self, x):
            return torch.ones(2, dtype=torch.int32)

    gm = _export(Model(), torch.zeros(2))
    FoldConstantDivQOPass()(gm)
    gm(torch.zeros(2)).add_(1)
    torch.testing.assert_close(gm(torch.zeros(2)), torch.ones(2, dtype=torch.int32))


def test_dynamic_factory_and_kwargs_remain_runtime():
    graph = Graph()
    steps = graph.placeholder("steps")
    node = graph.call_function(torch.ops.aten.linspace.default, (0.0, 1.0, steps))
    graph.output(node)
    gm = GraphModule(torch.nn.Module(), graph)
    FoldConstantDivQOPass()(gm)
    torch.testing.assert_close(gm(3), torch.linspace(0, 1, 3))


def test_grid_dataflow_folds_without_expression_patterns():
    class Model(torch.nn.Module):
        def forward(self, x):
            a = torch.arange(4, dtype=torch.int64)
            b = torch.arange(3, dtype=torch.int64)
            y, z = torch.meshgrid(a, b, indexing="ij")
            grid = torch.cat((y.unsqueeze(-1), z.unsqueeze(-1)), -1).reshape(1, 4, 3, 2)
            return x + torch.div(grid, 2, rounding_mode="floor")

    before = _export(Model(), torch.zeros(1, 4, 3, 2))
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    torch.testing.assert_close(before(torch.zeros(1, 4, 3, 2)), after(torch.zeros(1, 4, 3, 2)))
    targets = [n.target for n in after.graph.nodes if n.op == "call_function"]
    assert targets == [torch.ops.aten.add.Tensor]
    count = len(list(after.graph.nodes))
    FoldConstantDivQOPass()(after)
    assert len(list(after.graph.nodes)) == count


@pytest.mark.parametrize("kind", ["sincos", "floor", "exp", "where", "normalize", "flip"])
def test_floating_math_constant_chains_remain_runtime(kind):
    class Model(torch.nn.Module):
        def forward(self, x):
            t = torch.arange(1, 5, dtype=torch.float32)
            if kind == "sincos":
                value = t.sin() + t.cos()
            elif kind == "floor":
                value = (t / 3).floor()
            elif kind == "exp":
                value = (t / 4).exp()
            elif kind == "where":
                value = torch.where(t > 2, t, -t)
            elif kind == "normalize":
                value = t / t.sum()
            else:
                value = t.flip([0])
            return x * value

    example = torch.ones(4)
    before = _export(Model(), example)
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    assert [n.target for n in after.graph.nodes if n.op == "call_function"] == [
        n.target for n in before.graph.nodes if n.op == "call_function"
    ]
    for model in (before, after):
        x = example.clone().requires_grad_()
        output = model(x)
        output.sum().backward()
        if model is before:
            expected_output, expected_gradient = output.detach(), x.grad.clone()
        else:
            torch.testing.assert_close(output, expected_output)
            torch.testing.assert_close(x.grad, expected_gradient)


@pytest.mark.parametrize("op", [torch.ops.aten.empty.memory_format, torch.ops.aten._print.default])
def test_uninitialized_and_effectful_operations_are_not_executed(op):
    graph = Graph()
    x = graph.placeholder("x")
    # Schema and tags may omit these effects. Neither operation is safe to
    # execute: empty is uninitialized; _print has an external effect.
    node = graph.call_function(op, ([2],) if op is torch.ops.aten.empty.memory_format else ("side effect",))
    ones = graph.call_function(torch.ops.aten.ones.default, ([2],), {"dtype": torch.int32})
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, ones)))
    gm = GraphModule(torch.nn.Module(), graph)
    original = torch._ops.OpOverload.__call__

    def guarded(target, *args, **kwargs):
        if target is op:
            pytest.fail("An unproven operation was executed during constant folding")
        return original(target, *args, **kwargs)

    with patch.object(torch._ops.OpOverload, "__call__", guarded):
        FoldConstantDivQOPass()(gm)
    assert node in gm.graph.nodes


def test_total_budget_rejects_factory_before_real_execution():
    graph = Graph()
    x = graph.placeholder("x")
    first = graph.call_function(torch.ops.aten.ones.default, ([3],), {"dtype": torch.int32})
    second = graph.call_function(torch.ops.aten.zeros.default, ([3],), {"dtype": torch.int32})
    result = graph.call_function(torch.ops.aten.add.Tensor, (x, first))
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (result, second)))
    gm = GraphModule(torch.nn.Module(), graph)
    original = torch._ops.OpOverload.__call__

    def guarded(op, *args, **kwargs):
        if (
            op is torch.ops.aten.zeros.default
            and torch.device(kwargs.get("device") or "cpu").type != "meta"
            and not any(isinstance(m, FakeTensorMode) for m in _get_current_dispatch_mode_stack())
        ):
            pytest.fail("Factory exceeded the cumulative byte budget")
        return original(op, *args, **kwargs)

    with patch.object(torch._ops.OpOverload, "__call__", guarded):
        evaluator = ConstantEvaluator(gm, max_bytes=16, total_bytes=20)
        assert isinstance(evaluator.evaluate(first), torch.Tensor)
        assert not isinstance(evaluator.evaluate(second), torch.Tensor)
        assert evaluator.remaining_bytes == 8


def test_mutated_fresh_alias_preserves_each_forward():
    class Model(torch.nn.Module):
        def forward(self, x):
            value = torch.ones(2, dtype=torch.int32)
            value.view(2).add_(1)
            return x + value

    before = _export(Model(), torch.zeros(2))
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    for _ in range(2):
        torch.testing.assert_close(before(torch.zeros(2)), after(torch.zeros(2)))


def _opaque_update(value):
    value.add_(1)
    return value


def test_opaque_consumer_cannot_freeze_mutable_storage():
    module = torch.nn.Module()
    module.register_buffer("counter", torch.ones(2))
    graph = Graph()
    x = graph.placeholder("x")
    counter = graph.get_attr("counter")
    doubled = graph.call_function(torch.ops.aten.mul.Tensor, (counter, 2))
    updated = graph.call_function(_opaque_update, (counter,))
    result = graph.call_function(torch.ops.aten.add.Tensor, (doubled, updated))
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, result)))
    before = GraphModule(module, graph)
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    for _ in range(2):
        torch.testing.assert_close(before(torch.zeros(2)), after(torch.zeros(2)))
    torch.testing.assert_close(before.counter, after.counter)


def test_missing_fake_support_does_not_fall_back_to_real_execution():
    module = torch.nn.Module()
    module.register_buffer("value", torch.ones(2, dtype=torch.int32))
    graph = Graph()
    x = graph.placeholder("x")
    negation = graph.call_function(torch.ops.aten.neg.default, (_constant_attr(graph, "value"),))
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, negation)))
    gm = GraphModule(module, graph)
    original = torch._ops.OpOverload.__call__

    def guarded(op, *args, **kwargs):
        if op is torch.ops.aten.neg.default:
            pytest.fail("Missing fake support caused a real-kernel fallback")
        return original(op, *args, **kwargs)

    with (
        patch.object(FakeTensorMode, "from_tensor", side_effect=NotImplementedError("No fake support")),
        patch.object(torch._ops.OpOverload, "__call__", guarded),
    ):
        FoldConstantDivQOPass()(gm)
    assert negation in gm.graph.nodes
    torch.testing.assert_close(gm(torch.zeros(2, dtype=torch.int32)), torch.ones(2, dtype=torch.int32).neg())


def test_folded_buffer_name_does_not_overwrite_existing_attribute():
    module = torch.nn.Module()
    original = torch.tensor([1, 2], dtype=torch.int32)
    module.register_buffer("_folded_const_1", original.clone())
    graph = Graph()
    x = graph.placeholder("x")
    negation = graph.call_function(torch.ops.aten.neg.default, (_constant_attr(graph, "_folded_const_1"),))
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, negation)))
    gm = GraphModule(module, graph)
    FoldConstantDivQOPass()(gm)
    torch.testing.assert_close(gm._folded_const_1, original)
    torch.testing.assert_close(gm(torch.zeros(2, dtype=torch.int32)), original.neg())
    assert not any(n.op == "get_attr" and not n.users for n in gm.graph.nodes)


def test_runtime_buffers_do_not_exhaust_constant_folding_budget():
    module = torch.nn.Module()
    graph = Graph()
    x = graph.placeholder("x")
    outputs = []
    buffers = []
    for i in range(4):
        buffer = torch.ones(4 << 20)  # Each buffer is 16 MiB; all four are runtime inputs.
        module.register_buffer(f"buf{i}", buffer)
        buffers.append(buffer)
        outputs.append(graph.call_function(torch.ops.aten.mul.Tensor, (x, graph.get_attr(f"buf{i}"))))
    ones = graph.call_function(torch.ops.aten.ones.default, ([2],), {"dtype": torch.int32})
    scaled = graph.call_function(torch.ops.aten.mul.Scalar, (ones, 3))
    outputs.append(graph.call_function(torch.ops.aten.add.Tensor, (x, scaled)))
    graph.output(tuple(outputs))
    gm = GraphModule(module, graph)

    FoldConstantDivQOPass()(gm)

    targets = [n.target for n in gm.graph.nodes if n.op == "call_function"]
    assert targets.count(torch.ops.aten.mul.Tensor) == 4
    assert torch.ops.aten.ones.default not in targets
    assert torch.ops.aten.mul.Scalar not in targets
    torch.testing.assert_close(gm._folded_const_1, torch.full((2,), 3, dtype=torch.int32))
    for i, buffer in enumerate(buffers):
        assert getattr(gm, f"buf{i}") is buffer


def test_buffer_read_is_a_reference_and_large_input_can_produce_a_small_result():
    module = torch.nn.Module()
    module.register_buffer("value", torch.arange(16, dtype=torch.int32))
    graph = Graph()
    x = graph.placeholder("x")
    attr = _constant_attr(graph, "value")
    total = graph.call_function(torch.ops.aten.sum.default, (attr,), {"dtype": torch.int32})
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, total)))
    gm = GraphModule(module, graph)

    evaluator = ConstantEvaluator(gm, max_bytes=4, total_bytes=4)
    value = evaluator.evaluate(attr)
    assert value.untyped_storage().data_ptr() == gm.value.untyped_storage().data_ptr()
    assert evaluator.remaining_bytes == 4
    torch.testing.assert_close(evaluator.evaluate(total), gm.value.sum(dtype=torch.int32))
    assert evaluator.remaining_bytes == 0


def test_large_computed_result_is_rejected_after_a_free_buffer_read():
    module = torch.nn.Module()
    module.register_buffer("value", torch.ones(16, dtype=torch.int32))
    graph = Graph()
    x = graph.placeholder("x")
    negation = graph.call_function(torch.ops.aten.neg.default, (_constant_attr(graph, "value"),))
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, negation)))
    gm = GraphModule(module, graph)
    original = torch._ops.OpOverload.__call__

    def guarded(op, *args, **kwargs):
        if (
            op is torch.ops.aten.neg.default
            and not any(isinstance(m, FakeTensorMode) for m in _get_current_dispatch_mode_stack())
            and not (args and isinstance(args[0], torch.Tensor) and args[0].device.type == "meta")
        ):
            pytest.fail("Oversized result executed after a buffer read")
        return original(op, *args, **kwargs)

    with patch.object(torch._ops.OpOverload, "__call__", guarded):
        evaluator = ConstantEvaluator(gm, max_bytes=4, total_bytes=4)
        assert not isinstance(evaluator.evaluate(negation), torch.Tensor)
        assert evaluator.remaining_bytes == 4


def test_materialized_view_does_not_share_source_buffer_storage():
    module = torch.nn.Module()
    original = torch.arange(4, dtype=torch.int32)
    module.register_buffer("value", original.clone())
    graph = Graph()
    x = graph.placeholder("x")
    view = graph.call_function(torch.ops.aten.view.default, (_constant_attr(graph, "value"), [2, 2]))
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, view)))
    gm = GraphModule(module, graph)

    FoldConstantDivQOPass()(gm)

    assert gm._folded_const_1.untyped_storage().data_ptr() != gm.value.untyped_storage().data_ptr()
    torch.testing.assert_close(gm(torch.zeros(2, 2, dtype=torch.int32)), original.view(2, 2))
    gm._folded_const_1.add_(1)
    torch.testing.assert_close(gm.value, original)


@pytest.mark.parametrize("start_in_eval", [False, True])
def test_batch_norm_running_statistics_remain_live(start_in_eval):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.bn = torch.nn.BatchNorm1d(3)

        def forward(self, x):
            return self.bn(x) + self.bn.running_mean * 2

    sample = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    before = _export(Model().train(not start_in_eval), sample)
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    if start_in_eval:
        if is_package_lower_or_equal("torch", "2.10.99"):
            from torch.ao.quantization.pt2e.export_utils import _move_exported_model_to_train
        else:
            from torchao.quantization.pt2e.export_utils import _move_exported_model_to_train

        # Exercise the same BN pattern rewrite used when exported QAT models
        # switch back to training after prepare.
        with torch.random.fork_rng(devices=[]):
            for model in (before, after):
                _move_exported_model_to_train(model)
    for step in range(3):
        outputs, gradients = [], []
        for model in (before, after):
            model.zero_grad()
            x = (sample + step).requires_grad_()
            output = model(x)
            output.square().sum().backward()
            outputs.append(output.detach())
            gradients.append(x.grad.clone())
        torch.testing.assert_close(outputs[0], outputs[1])
        torch.testing.assert_close(gradients[0], gradients[1])
        torch.testing.assert_close(after.bn.running_mean, before.bn.running_mean)
        torch.testing.assert_close(after.bn.running_var, before.bn.running_var)
        torch.testing.assert_close(after.bn.weight.grad, before.bn.weight.grad)
    assert before.bn.running_mean.abs().sum() > 0


def test_fresh_factory_statistics_are_not_materialized_across_batch_norm_calls():
    class Model(torch.nn.Module):
        def forward(self, x):
            mean = torch.zeros(3)
            variance = torch.ones(3)
            y = torch.nn.functional.batch_norm(x, mean, variance, training=True)
            return y + mean * 2

    sample = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    before = _export(Model(), sample)
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    for step in range(3):
        torch.testing.assert_close(before(sample + step), after(sample + step))


@pytest.mark.parametrize("name", ["scale", "_tensor_constant_0", "_folded_const_1"])
@pytest.mark.parametrize("persistent", [False, True])
@pytest.mark.parametrize("mutation", ["fill", "copy"])
def test_external_buffer_updates_are_visible(name, persistent, mutation):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer(name, torch.ones(2), persistent=persistent)

        def forward(self, x):
            return x * (getattr(self, name).view(2) * 2)

    before = _export(Model(), torch.ones(2))
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    for model in (before, after):
        buffer = getattr(model, name)
        if mutation == "fill":
            buffer.fill_(5)
        else:
            buffer.copy_(torch.full_like(buffer, 5))
        x = torch.ones(2, requires_grad=True)
        output = model(x)
        torch.testing.assert_close(output, torch.full((2,), 10.0))
        output.sum().backward()
        torch.testing.assert_close(x.grad, torch.full((2,), 10.0))


def test_loading_new_buffer_state_changes_the_folded_model_output():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("scale", torch.ones(2))

        def forward(self, x):
            return x * (self.scale * 2)

    model = _export(Model(), torch.ones(2))
    FoldConstantDivQOPass()(model)
    model.load_state_dict({"scale": torch.full((2,), 5.0)})
    torch.testing.assert_close(model(torch.ones(2)), torch.full((2,), 10.0))


def test_meshgrid_alias_mutation_is_not_frozen():
    class Model(torch.nn.Module):
        def forward(self, x):
            values = torch.arange(2, dtype=torch.float32)
            rows, _ = torch.meshgrid(values, values, indexing="ij")
            rows[0, 0].add_(1)
            return x + values * 2

    before = _export(Model(), torch.zeros(2))
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    for _ in range(2):
        torch.testing.assert_close(before(torch.zeros(2)), after(torch.zeros(2)))


@pytest.mark.parametrize("count", [2, 64])
def test_native_export_lifted_tensor_literals_still_fold(count):
    class Model(torch.nn.Module):
        def forward(self, x):
            return x + torch.tensor(list(range(count)), dtype=torch.int64).flip([0]) * 2

    before = _export(Model(), torch.ones(count))
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    assert [n.target for n in after.graph.nodes if n.op == "call_function"] == [torch.ops.aten.add.Tensor]
    torch.testing.assert_close(before(torch.ones(count)), after(torch.ones(count)))


def test_quark_scalar_literal_provenance_survives_prepare_and_repeated_folding():
    from quark.torch.quantization.graph.optimization.pre_quant.convert_scalars_to_attrs import convert_scalars_to_attrs

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.tensor(1.0))

        def forward(self, x):
            return x * self.weight + torch.ones(2, dtype=torch.int64) * 3

    sample = torch.ones(2)
    before = _export(Model(), sample)
    after = convert_scalars_to_attrs(copy.deepcopy(before))
    assert any(node.op == "get_attr" and node.meta.get(CONSTANT_ATTRIBUTE) for node in after.graph.nodes)
    FoldConstantDivQOPass()(after)
    torch.testing.assert_close(after(sample), before(sample))
    targets = [node.target for node in after.graph.nodes if node.op == "call_function"]
    assert targets.count(torch.ops.aten.mul.Tensor) == 1  # Only x * trainable weight remains.
    FoldConstantDivQOPass()(after)
    assert [node.target for node in after.graph.nodes if node.op == "call_function"] == targets
    torch.testing.assert_close(after(sample), before(sample))


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("kind", ["exp", "linspace_div", "lifted_literal", "comparison"])
def test_dtype_conversion_preserves_floating_constant_expressions(dtype, kind, copied):
    class Model(torch.nn.Module):
        def forward(self, x):
            if kind == "exp":
                value = torch.arange(1, 5, dtype=torch.float32).exp()
            elif kind == "linspace_div":
                value = torch.linspace(1, 4, 4, dtype=torch.float32) / 3
            elif kind == "lifted_literal":
                value = torch.tensor([0.123456, 1.23456, 2.34567, 3.45678]).sin()
            else:
                # A boolean result can still depend on a floating attribute's
                # precision after Module.to(), even though bool buffers do not cast.
                value = torch.tensor([0.9999, 1.0001, 1.9999, 2.0001]) > 1
            return x + value

    before = _export(Model(), torch.zeros(4))
    after = _export(Model(), torch.zeros(4))
    if copied:
        # FX deepcopy registers native plain tensor constants as buffers. Both
        # sides must use the same representation when testing pass equivalence.
        before, after = copy.deepcopy(before), copy.deepcopy(after)
    FoldConstantDivQOPass()(after)
    for model in (before, after):
        model.to(dtype=dtype)
    for _ in range(2):
        outputs, gradients = [], []
        for model in (before, after):
            x = torch.zeros(4, dtype=dtype, requires_grad=True)
            output = model(x)
            output.sum().backward()
            outputs.append(output)
            gradients.append(x.grad)
        assert outputs[0].dtype == outputs[1].dtype
        torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
        torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)


@pytest.mark.parametrize("prepare_amp", [False, True])
@pytest.mark.parametrize("runtime_amp", [False, True])
@pytest.mark.parametrize("kind", ["exp", "pow", "sum"])
@pytest.mark.parametrize("device, dtype", [("cpu", torch.bfloat16), ("cuda", torch.float16), ("cuda", torch.bfloat16)])
def test_autocast_context_changes_preserve_constant_expressions(device, dtype, kind, prepare_amp, runtime_amp):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA autocast requires a CUDA device")
    if device == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        pytest.skip("CUDA bfloat16 autocast requires bfloat16 support")

    class Model(torch.nn.Module):
        def forward(self, x):
            value = torch.arange(1, 5, device=device, dtype=dtype)
            if kind == "exp":
                value = value.exp()
            elif kind == "pow":
                value = value.pow(3)
            else:
                value = value.sum().reshape(1)
            return x + value

    sample = torch.zeros(4, device=device, dtype=dtype)
    before = _export(Model(), sample)
    after = copy.deepcopy(before)
    with torch.autocast(device, dtype=dtype, enabled=prepare_amp):
        FoldConstantDivQOPass()(after)
    outputs, gradients = [], []
    for model in (before, after):
        x = sample.clone().requires_grad_()
        with torch.autocast(device, dtype=dtype, enabled=runtime_amp):
            output = model(x)
        output.sum().backward()
        outputs.append(output)
        gradients.append(x.grad)
    assert outputs[0].dtype == outputs[1].dtype
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    torch.testing.assert_close(gradients[0], gradients[1], rtol=0, atol=0)


def test_integer_and_boolean_subgraphs_fold_across_dtype_and_autocast_changes():
    class Model(torch.nn.Module):
        def forward(self, x):
            values = torch.arange(4, dtype=torch.int64)
            return x + (values * 3) + (values > 1)

    sample = torch.zeros(4)
    before = _export(Model(), sample)
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    targets = [node.target for node in after.graph.nodes if node.op == "call_function"]
    assert targets == [torch.ops.aten.add.Tensor, torch.ops.aten.add.Tensor]
    assert {tensor.dtype for tensor in after.buffers()} == {torch.int64, torch.bool}
    for dtype in (torch.float16, torch.bfloat16, torch.float64):
        before.to(dtype=dtype)
        after.to(dtype=dtype)
        for enabled in (False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
                x = torch.zeros(4, dtype=dtype)
                torch.testing.assert_close(before(x), after(x), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.complex64])
def test_floating_and_complex_factories_are_rejected_before_real_execution(dtype):
    graph = Graph()
    x = graph.placeholder("x")
    constant = graph.call_function(torch.ops.aten.ones.default, ([2],), {"dtype": dtype})
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, constant)))
    gm = GraphModule(torch.nn.Module(), graph)
    original = torch._ops.OpOverload.__call__

    def guarded(op, *args, **kwargs):
        if (
            op is torch.ops.aten.ones.default
            and torch.device(kwargs.get("device") or "cpu").type != "meta"
            and not any(isinstance(mode, FakeTensorMode) for mode in _get_current_dispatch_mode_stack())
        ):
            pytest.fail("Floating factory executed eagerly during constant folding")
        return original(op, *args, **kwargs)

    with patch.object(torch._ops.OpOverload, "__call__", guarded):
        FoldConstantDivQOPass()(gm)
    assert constant in gm.graph.nodes


def test_integer_comparison_with_float_scalar_stays_sensitive_to_default_dtype():
    class Model(torch.nn.Module):
        def forward(self, x):
            values = torch.arange(16777216, 16777220, dtype=torch.int64)
            return x + (values > 16777215.5)

    sample = torch.zeros(4)
    before = _export(Model(), sample)
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    old_dtype = torch.get_default_dtype()
    try:
        for dtype in (torch.float32, torch.float64):
            torch.set_default_dtype(dtype)
            torch.testing.assert_close(before(sample), after(sample), rtol=0, atol=0)
    finally:
        torch.set_default_dtype(old_dtype)


def test_unfolded_float_literals_export_and_retain_fresh_storage(tmp_path):
    import numpy as np
    import onnx
    import onnxruntime

    class Model(torch.nn.Module):
        def forward(self, x):
            value = torch.tensor([0.123456, 1.23456, 2.34567, 3.45678])
            value.add_(1)
            return x + value.sin()

    sample = torch.zeros(4, requires_grad=True)
    before = copy.deepcopy(_export(Model(), sample))
    after = copy.deepcopy(before)
    FoldConstantDivQOPass()(after)
    for _ in range(2):
        torch.testing.assert_close(before(sample), after(sample), rtol=0, atol=0)
    assert torch.ops.aten.lift_fresh_copy.default not in [node.target for node in after.graph.nodes]
    path = str(tmp_path / "floating_literal.onnx")
    torch.onnx.export(after, (sample.detach(),), path, input_names=["x"], dynamo=False)
    onnx.checker.check_model(onnx.load(path))
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    actual = session.run(None, {"x": sample.detach().numpy()})[0]
    np.testing.assert_allclose(actual, before(sample).detach().numpy(), rtol=1e-6, atol=1e-6)


def test_recursive_evaluation_depth_is_bounded():
    graph = Graph()
    x = graph.placeholder("x")
    value = graph.call_function(torch.ops.aten.ones.default, ([2],), {"dtype": torch.int32})
    for _ in range(64):
        value = graph.call_function(torch.ops.aten.add.Tensor, (value, 1))
    graph.output(graph.call_function(torch.ops.aten.add.Tensor, (x, value)))
    gm = GraphModule(torch.nn.Module(), graph)
    assert not isinstance(ConstantEvaluator(gm).evaluate(value), torch.Tensor)
    # The pass evaluates in topological order, so its memoization can still
    # safely fold this graph without a deep recursive traversal.
    FoldConstantDivQOPass()(gm)
    torch.testing.assert_close(gm(torch.zeros(2, dtype=torch.int32)), torch.full((2,), 65, dtype=torch.int32))


def test_literal_lowering_does_not_rewrite_copies_of_runtime_inputs():
    graph = Graph()
    x = graph.placeholder("x")
    copied = graph.call_function(torch.ops.aten.lift_fresh_copy.default, (x,))
    graph.output(copied)
    gm = GraphModule(torch.nn.Module(), graph)
    FoldConstantDivQOPass()(gm)
    assert copied.target == torch.ops.aten.lift_fresh_copy.default
    value = torch.zeros(2)
    gm(value).add_(1)
    torch.testing.assert_close(value, torch.zeros(2))
    torch.testing.assert_close(gm(value), torch.zeros(2))
