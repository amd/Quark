#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

"""Regression tests for the checks in ``timm_test.py``.

``examples/torch/vision/internal_scripts/timm_coverage_test/timm_test.py`` runs the eval-mode
FP32 baseline forward, the exported FX-graph forward, and the quantized-model forward without
disabling autograd. Each call retains the full activation graph, so a large model (e.g. the
timm 1.0.30 ``vit_5b_patch16_sapiens2``, ~5B params) can run out of GPU memory on its very first
forward pass even though weight-only memory would comfortably fit (QUARK-1277).

This test statically enforces that every ``model(...)``-style forward call in
``timm_test.py`` is wrapped in a ``with torch.no_grad():`` block, so a future edit that
reintroduces a bare forward call fails here instead of surfacing as an intermittent OOM in the
weekly timm regression run.

The file also covers the FP32 eager-vs-export comparison (QUARK-1958): the comparison must be
scale-relative instead of element-wise ``atol``, and the model must be created under a fixed seed,
so a model with a large output magnitude does not fail only because eager and exported kernels
differ in the last fp32 bit. MIOpen / cuDNN must also run deterministic algorithms, because
non-deterministic algorithms already make two eager forwards of the same model differ.
"""

import ast
import importlib.util
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
TIMM_TEST_PY = REPO_ROOT / "examples" / "torch" / "vision" / "internal_scripts" / "timm_coverage_test" / "timm_test.py"

# Names bound to the results of `export_for_training(...).module()` or `quantizer.quantize_model(...)`:
# calling any of these, or the fixed name `model`, is a "model forward" for the purposes of this check.
_MODEL_CALLEE_NAMES = {"model", "graph_model", "quantized_model"}


def _is_call_to(node: ast.AST, names: set[str]) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in names


def _forward_calls_missing_no_grad(tree: ast.AST) -> list[int]:
    """Line numbers of model forward calls not nested under a `with torch.no_grad():` block."""
    missing = []

    class Visitor(ast.NodeVisitor):
        def __init__(self):
            self.no_grad_depth = 0

        def visit_With(self, node: ast.With):
            is_no_grad = any(
                isinstance(item.context_expr, ast.Call)
                and isinstance(item.context_expr.func, ast.Attribute)
                and item.context_expr.func.attr == "no_grad"
                for item in node.items
            )
            if is_no_grad:
                self.no_grad_depth += 1
            self.generic_visit(node)
            if is_no_grad:
                self.no_grad_depth -= 1

        def visit_Call(self, node: ast.Call):
            if _is_call_to(node, _MODEL_CALLEE_NAMES) and self.no_grad_depth == 0:
                missing.append(node.lineno)
            self.generic_visit(node)

    Visitor().visit(tree)
    return missing


def test_timm_test_forward_calls_are_under_no_grad():
    source = TIMM_TEST_PY.read_text()
    tree = ast.parse(source)
    missing = _forward_calls_missing_no_grad(tree)
    assert not missing, (
        f"{TIMM_TEST_PY} calls a model forward outside `with torch.no_grad():` at "
        f"line(s) {missing}. Without no_grad(), eval-mode forward passes still build the "
        "autograd graph, which can OOM large models (e.g. vit_5b_patch16_sapiens2) on the "
        "very first forward. Wrap the call in `with torch.no_grad():`."
    )


def _load_timm_test_module():
    """Import ``timm_test.py`` as a module so its helpers can be tested directly."""
    pytest.importorskip("timm")
    spec = importlib.util.spec_from_file_location("timm_test_under_test", TIMM_TEST_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scale_relative_comparison_accepts_last_bit_difference_at_large_scale():
    """A last-fp32-bit difference on a large-magnitude output must not fail the FP32 check."""
    timm_test = _load_timm_test_module()
    eager_output = torch.tensor([1.5e7, -3.0e7, 2.0e5])
    exported_output = eager_output.clone()
    # One differing last bit at 1.5e7 is about 2 ULP of fp32, i.e. far above atol=1e-5.
    exported_output[0] += 2.0

    max_abs_diff, max_abs_output, relative_diff, all_finite = timm_test.compare_fp32_outputs(
        eager_output, exported_output
    )

    assert max_abs_diff == 2.0
    assert max_abs_output == 3.0e7
    assert relative_diff < timm_test.FP32_RELATIVE_TOLERANCE
    assert all_finite


def test_scale_relative_comparison_rejects_real_divergence_at_small_scale():
    """A genuine divergence on a small-magnitude output must still fail the FP32 check."""
    timm_test = _load_timm_test_module()
    eager_output = torch.tensor([0.1, -0.15, 0.05])
    exported_output = eager_output * 1.1

    _, max_abs_output, relative_diff, all_finite = timm_test.compare_fp32_outputs(eager_output, exported_output)

    assert max_abs_output == pytest.approx(0.15)
    assert relative_diff > timm_test.FP32_RELATIVE_TOLERANCE
    assert all_finite


def test_scale_relative_comparison_reports_non_finite_output():
    """A non-finite FP32 output must be reported so the caller can skip quantization."""
    timm_test = _load_timm_test_module()
    eager_output = torch.tensor([float("inf"), 1.0])

    _, _, _, all_finite = timm_test.compare_fp32_outputs(eager_output, eager_output)

    assert not all_finite


def test_scale_relative_comparison_handles_all_zero_output():
    """An all-zero output has no scale to divide by; identical zeros must still compare as equal."""
    timm_test = _load_timm_test_module()

    max_abs_diff, max_abs_output, relative_diff, _ = timm_test.compare_fp32_outputs(torch.zeros(4), torch.zeros(4))

    assert max_abs_diff == 0.0
    assert max_abs_output == 0.0
    assert relative_diff == 0.0


def test_timm_test_seeds_model_creation():
    """The model must be created under a fixed seed so the nightly gives a stable verdict."""
    tree = ast.parse(TIMM_TEST_PY.read_text())
    manual_seed_calls = []
    create_model_lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        if isinstance(function, ast.Attribute) and function.attr == "manual_seed":
            manual_seed_calls.append(node.lineno)
        target = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
        if target == "create_model":
            create_model_lines.append(node.lineno)

    assert create_model_lines, f"{TIMM_TEST_PY} no longer calls timm create_model; update this test."
    first_create_model = min(create_model_lines)
    assert any(line < first_create_model for line in manual_seed_calls), (
        "timm_test.py must call torch.manual_seed() before create_model(), so the randomly "
        "initialized weights are reproducible across runs (QUARK-1958)."
    )


def test_timm_test_does_not_use_elementwise_atol_for_fp32_comparison():
    """The FP32 check must be scale-relative, not an element-wise allclose with atol."""
    tree = ast.parse(TIMM_TEST_PY.read_text())
    allclose_calls = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "allclose"
            and isinstance(node.func.value, ast.Attribute)
            and node.func.value.attr == "torch"
        ):
            allclose_calls.append(node.lineno)

    assert not allclose_calls, (
        f"timm_test.py uses torch.allclose() at line(s) {allclose_calls}. On models whose random "
        "FP32 output reaches 1e7 or more, an element-wise tolerance is effectively a bit-exact "
        "comparison and makes the pass / fail verdict depend on the GPU (QUARK-1958). Use "
        "compare_fp32_outputs() instead."
    )


def test_enable_deterministic_algorithms_sets_cudnn_flags():
    """The helper must enable deterministic MIOpen / cuDNN algorithms and disable benchmarking."""
    timm_test = _load_timm_test_module()
    original_deterministic = torch.backends.cudnn.deterministic
    original_benchmark = torch.backends.cudnn.benchmark
    try:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True

        timm_test.enable_deterministic_algorithms()

        assert torch.backends.cudnn.deterministic
        assert not torch.backends.cudnn.benchmark
    finally:
        torch.backends.cudnn.deterministic = original_deterministic
        torch.backends.cudnn.benchmark = original_benchmark


def test_timm_test_enables_deterministic_algorithms_before_model_creation():
    """Deterministic algorithms must be enabled before the first forward, so eager runs are reproducible."""
    tree = ast.parse(TIMM_TEST_PY.read_text())
    enable_lines = []
    create_model_lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        target = function.attr if isinstance(function, ast.Attribute) else getattr(function, "id", "")
        if target == "enable_deterministic_algorithms":
            enable_lines.append(node.lineno)
        if target == "create_model":
            create_model_lines.append(node.lineno)

    assert create_model_lines, f"{TIMM_TEST_PY} no longer calls timm create_model; update this test."
    assert any(line < min(create_model_lines) for line in enable_lines), (
        "timm_test.py must call enable_deterministic_algorithms() before create_model(). Without it, "
        "non-deterministic MIOpen algorithms make two eager forwards of the same randomly initialized "
        "model differ by up to 70%, and the eager-vs-export check fails for a correct graph (QUARK-1958)."
    )
