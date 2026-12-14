#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Bounded constant propagation for the training FX graph.

The allowlist describes pure operations, not model-specific expression patterns.
Parameters, mutable storage and unknown effects remain in the runtime graph.
"""

import operator
from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx import GraphModule, Node
from torch.utils._pytree import tree_flatten, tree_map

from quark.common.utils.import_utils import _get_tensor_constant_from_node
from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

_PURE_PACKETS = frozenset(
    {
        "lift_fresh_copy",
        "detach",
        "alias",
        "clone",
        "contiguous",
        "view",
        "view_copy",
        "reshape",
        "unsqueeze",
        "unsqueeze_copy",
        "squeeze",
        "squeeze_copy",
        "permute",
        "transpose",
        "expand",
        "repeat",
        "cat",
        "stack",
        "meshgrid",
        "linspace",
        "arange",
        "full",
        "full_like",
        "zeros",
        "zeros_like",
        "ones",
        "ones_like",
        "add",
        "sub",
        "mul",
        "div",
        "neg",
        "pow",
        "sqrt",
        "sin",
        "cos",
        "floor",
        "exp",
        "where",
        "gt",
        "ge",
        "lt",
        "le",
        "eq",
        "ne",
        "sum",
        "flip",
        "clamp",
        "slice",
        "select",
        "_to_copy",
    }
)
_MISSING = object()
# Set only where Quark creates an attribute from a literal or an evaluated
# constant expression. Ordinary model buffers never acquire this provenance.
CONSTANT_ATTRIBUTE = "_quark_constant_attribute"


def _is_constant_attribute(node: Node) -> bool:
    """Recognize Quark-created constants or Torch's lifted-constant metadata."""
    return node.meta.get(CONSTANT_ATTRIBUTE) is True or isinstance(
        getattr(node.meta.get("val"), "constant", None), torch.Tensor
    )


def _context_independent(value: Any) -> bool:
    # Floating/complex expressions can depend on autocast, and materializing
    # them as buffers changes Module.half()/to(dtype) semantics. Reject floating
    # inputs too: even a boolean comparison may depend on their precision.
    return all(
        not (v.is_floating_point() or v.is_complex())
        if isinstance(v, torch.Tensor)
        else not isinstance(v, float | complex)
        for v in tree_flatten(value)[0]
    )


def _pure_target(node: Node) -> Any:
    if node.op != "call_function":
        return None
    target = node.target
    if target is operator.getitem:
        return target
    if not isinstance(target, torch._ops.OpOverload) or target.namespace != "aten":
        return None
    # Exported tensor literals can contain detach_(lift_fresh_copy(attr)). Its
    # private fresh storage has no observable metadata mutation; use pure detach.
    if target == torch.ops.aten.detach_.default:
        source = node.args[0]
        if (
            isinstance(source, Node)
            and source.target == torch.ops.aten.lift_fresh_copy.default
            and len(source.users) == 1
        ):
            return torch.ops.aten.detach.default
        return None
    # Schema and tags reject known effects; they are not a purity certificate.
    # For example, empty has uninitialized results and _print has an observable
    # effect, although neither is mutable or tagged nondeterministic.
    if target._schema.is_mutable or any("nondeterministic" in str(tag) for tag in target.tags):
        return None
    return target if target.overloadpacket.__name__ in _PURE_PACKETS else None


def _may_be_mutated(node: Node) -> bool:
    """Conservatively follow aliases to writes or opaque consumers."""
    pending = [node]
    seen: set[Node] = set()
    while pending:
        source = pending.pop()
        if source in seen:
            continue
        seen.add(source)
        for user in source.users:
            if user.op == "output":
                # A caller can mutate a returned alias between forwards. Do not
                # replace fresh output storage by a persistent module buffer.
                return True
            if user.target is operator.getitem:
                pending.append(user)
                continue
            # Being an ATen op with no schema writes does not establish purity:
            # batch_norm updates running stats despite its read-only schema.
            if _pure_target(user) is None:
                return True
            schema = user.target._schema
            # meshgrid returns views through a Tensor[] result whose schema
            # does not describe those aliases. Follow its getitem consumers too.
            if user.target.overloadpacket.__name__ == "meshgrid" or any(
                result.alias_info is not None for result in schema.returns
            ):
                pending.append(user)
    return False


class ConstantEvaluator:
    """Evaluate pure, static expressions within per-value and total byte budgets.

    Ordinary buffers remain runtime state, including when no graph-visible write
    exists. Only attributes with lifted-constant or Quark literal provenance are
    eligible, and reads do not consume the result budget. Parameters, gradients,
    unsafe storage aliases and unproven consumers are excluded. FakeTensor checks
    computed results before allocation; materialized constants own their storage.
    Floating/complex inputs and results remain runtime computations so dtype
    conversion and autocast do not change their original execution semantics.
    """

    def __init__(self, module: GraphModule, max_bytes: int = 16 << 20, total_bytes: int = 64 << 20) -> None:
        self.module = module
        self.max_bytes = max_bytes
        self.remaining_bytes = total_bytes
        self.memo: dict[Node, Any] = {}
        self.fake_mode = FakeTensorMode(allow_fallback_kernels=False)
        self.unsafe_storage: set[tuple[torch.device, int]] = set()
        for tensor in module.parameters():
            self.unsafe_storage.add(self._storage_key(tensor))
        for node in module.graph.nodes:
            if node.op == "get_attr":
                tensor = self._attribute(node)
                if tensor is not None and (
                    not _is_constant_attribute(node) or tensor.requires_grad or _may_be_mutated(node)
                ):
                    self.unsafe_storage.add(self._storage_key(tensor))

    @staticmethod
    def _storage_key(tensor: torch.Tensor) -> tuple[torch.device, int]:
        return tensor.device, tensor.untyped_storage().data_ptr()

    def _attribute(self, node: Node) -> torch.Tensor | None:
        try:
            value = _get_tensor_constant_from_node(node, self.module)
        except (AttributeError, RuntimeError, TypeError):
            return None
        return value if isinstance(value, torch.Tensor) else None

    @staticmethod
    def _bytes(value: Any) -> int:
        return sum(int(v.numel()) * v.element_size() for v in tree_flatten(value)[0] if isinstance(v, torch.Tensor))

    def resolve(self, value: Any, depth: int) -> Any:
        return tree_map(lambda v: self.evaluate(v, depth + 1) if isinstance(v, Node) else v, value)

    def evaluate(self, node: Node, depth: int = 0) -> Any:
        if depth > 32:
            return _MISSING
        if node in self.memo:
            return self.memo[node]
        result: Any = _MISSING
        if node.op == "get_attr":
            value = self._attribute(node)
            if (
                value is not None
                and _is_constant_attribute(node)
                and _context_independent(value)
                and not isinstance(value, torch.nn.Parameter)
                and not value.requires_grad
                and self._storage_key(value) not in self.unsafe_storage
            ):
                # Proven constants can be read without copying existing storage
                # or charging the computed-result budget.
                result = value.detach()
        elif (target := _pure_target(node)) is not None and not _may_be_mutated(node):
            args = self.resolve(node.args, depth)
            kwargs = self.resolve(node.kwargs, depth)
            if _context_independent((args, kwargs)) and not any(v is _MISSING for v in tree_flatten((args, kwargs))[0]):
                try:
                    fake_args, fake_kwargs = tree_map(
                        lambda v: (
                            self.fake_mode.from_tensor(v, static_shapes=True) if isinstance(v, torch.Tensor) else v
                        ),
                        (args, kwargs),
                    )
                    with self.fake_mode:
                        estimate = target(*fake_args, **fake_kwargs)
                    if _context_independent(estimate) and self._bytes(estimate) <= min(
                        self.max_bytes, self.remaining_bytes
                    ):
                        result = target(*args, **kwargs)
                except (RuntimeError, TypeError, ValueError, IndexError, NotImplementedError):
                    # Dynamic sizes or operators without a usable fake implementation
                    # are left alone rather than falling back to unbounded evaluation.
                    result = _MISSING
        if result is not _MISSING and node.op != "get_attr":
            self.remaining_bytes -= self._bytes(result)
        self.memo[node] = result
        return result


def fold_constants(module: GraphModule) -> GraphModule:
    evaluator = ConstantEvaluator(module)
    for node in module.graph.nodes:
        evaluator.evaluate(node)
    # Floating literals now stay in the runtime graph. Lower their export-only
    # copy wrappers to ordinary ONNX-supported operations without capturing any
    # values or changing the fresh-storage/gradient behavior of the literal.
    lowered_literals = False
    for node in module.graph.nodes:
        if node.op != "call_function" or node.target != torch.ops.aten.lift_fresh_copy.default:
            continue
        source = node.args[0]
        if not isinstance(source, Node) or source.op != "get_attr" or not _is_constant_attribute(source):
            continue
        value = evaluator._attribute(source)
        if value is None or isinstance(value, torch.nn.Parameter) or value.requires_grad:
            continue
        for user in node.users:
            if user.target == torch.ops.aten.detach_.default and _pure_target(user) == torch.ops.aten.detach.default:
                user.target = torch.ops.aten.detach.default
        node.target = torch.ops.aten.clone.default
        lowered_literals = True
    folded_count = 0
    for node in list(module.graph.nodes):
        value = evaluator.memo.get(node, _MISSING)
        if node.op != "call_function" or not isinstance(value, torch.Tensor) or not node.users:
            continue
        if all(evaluator.memo.get(user, _MISSING) is not _MISSING for user in node.users):
            continue
        index = 1
        while hasattr(module, f"_folded_const_{index}"):
            index += 1
        name = f"_folded_const_{index}"
        module.register_buffer(name, value.clone())
        with module.graph.inserting_before(node):
            replacement = module.graph.get_attr(name)
            replacement.meta[CONSTANT_ATTRIBUTE] = True
            fake_value = node.meta.get("val")
            if isinstance(fake_value, torch.Tensor) and hasattr(fake_value, "fake_mode"):
                replacement.meta["val"] = fake_value.fake_mode.from_tensor(value, static_shapes=True)
            replacement.meta["skip_quant"] = node.meta.get("skip_quant", False)
        node.replace_all_uses_with(replacement)
        folded_count += 1
    if folded_count:
        # Only remove nodes proven pure by this evaluator. General dead-code
        # elimination could remove an unused random op and change the RNG stream.
        for node in reversed(list(module.graph.nodes)):
            value = evaluator.memo.get(node, _MISSING)
            if not node.users and (
                (node.op == "call_function" and value is not _MISSING)
                or (node.op == "get_attr" and isinstance(value, torch.Tensor))
            ):
                module.graph.erase_node(node)
    if folded_count or lowered_literals:
        module.graph.lint()
        module.recompile()
    logger.info("FoldConstantDivQOPass: materialized %d constant subgraph(s)", folded_count)
    return module
