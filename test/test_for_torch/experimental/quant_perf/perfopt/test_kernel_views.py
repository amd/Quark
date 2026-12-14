#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import inspect
import json
import shutil
import sys
import uuid
from pathlib import Path

import pytest

from quark.experimental.torch.quant_perf.perfopt import kernel_views
from quark.experimental.torch.quant_perf.perfopt.kernel_views import KernelViews, module_name


@pytest.fixture
def package(monkeypatch):
    """A package name no other test imports; its modules and import hooks are dropped afterwards."""
    name = f"kv_pkg_{uuid.uuid4().hex[:8]}"
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(sys, "meta_path", list(sys.meta_path))
    yield name
    for module in [module for module in sys.modules if module == name or module.startswith(f"{name}.")]:
        del sys.modules[module]
    importlib.invalidate_caches()


def _write(root: Path, files: dict[str, str]) -> None:
    for relative, text in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _pristine(package: str) -> dict[str, str]:
    return {
        f"{package}/__init__.py": "",
        f"{package}/ops/__init__.py": "",
        f"{package}/ops/helper.py": "def value():\n    return 'pristine'\n",
        f"{package}/ops/kernel.py": f"from {package}.ops.helper import value\n\n\ndef kernel():\n    return value()\n",
    }


def _edited(package: str) -> dict[str, str]:
    return {
        f"{package}/ops/helper.py": "def value():\n    return 'edited'\n",
        f"{package}/ops/kernel.py": f"from {package}.ops.helper import value\n\n\ndef kernel():\n    return value() + '!'\n",
    }


def _trees(tmp_path: Path, package: str) -> tuple[Path, Path, list[str]]:
    """A candidate repository with edits and the pristine copy of its editable directory."""
    repo, baseline = tmp_path / "repo", tmp_path / "baseline"
    pristine = _pristine(package)
    _write(repo, pristine)
    _write(repo, _edited(package))
    editable = {relative: text for relative, text in pristine.items() if relative.startswith(f"{package}/ops/")}
    _write(baseline, editable)
    return repo, baseline, sorted(editable)


def _modules(package: str) -> list[str]:
    return [f"{package}/ops/helper.py", f"{package}/ops/kernel.py"]


def _receipt(repo: Path, baseline: Path, package: str) -> dict[str, dict[str, str]]:
    """Both sides loading the package's editable modules, with the digests of their files."""
    return {
        side: {path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in _modules(package)}
        for side, root in (("baseline", baseline), ("candidate", repo))
    }


def test_module_names_are_dotted_repository_paths():
    assert module_name("vllm/v1/attention/ops/triton_unified_attention.py") == (
        "vllm.v1.attention.ops.triton_unified_attention"
    )
    assert module_name("vllm/model_executor/layers/fused_moe/__init__.py") == "vllm.model_executor.layers.fused_moe"
    assert module_name("csrc/kernel.cu") == ""
    assert module_name("third-party/kernel.py") == ""


def test_each_side_imports_the_editable_modules_it_uses_from_its_own_tree(tmp_path, package):
    repo, baseline, files = _trees(tmp_path, package)
    sys.path.insert(0, str(repo))
    receipt = tmp_path / "receipt.json"
    views = KernelViews({"baseline": str(baseline), "candidate": str(repo)}, files, str(receipt))

    pristine = views.load("baseline", f"{package}.ops.kernel")
    edited = views.load("candidate", f"{package}.ops.kernel")

    assert pristine.kernel() == "pristine"
    assert edited.kernel() == "edited!"
    assert pristine.__file__ == str(baseline / package / "ops" / "kernel.py")
    regular = importlib.import_module(f"{package}.ops.kernel")
    assert regular is not pristine and regular is not edited
    assert sys.modules[f"{package}.ops.helper"].__file__ == str(repo / package / "ops" / "helper.py")
    assert sys.modules[f"{package}.ops"].kernel is regular
    assert views.load("baseline", f"{package}.ops.kernel") is pristine
    assert json.loads(receipt.read_text()) == _receipt(repo, baseline, package)


def test_a_side_runs_the_bytes_it_read_even_if_the_file_changes_later(tmp_path, package):
    repo, baseline, files = _trees(tmp_path, package)
    sys.path.insert(0, str(repo))
    views = KernelViews({"baseline": str(baseline), "candidate": str(repo)}, files)

    edited = views.load("candidate", f"{package}.ops.kernel")
    (repo / package / "ops" / "kernel.py").write_text("def kernel():\n    return 'swapped'\n")

    assert edited.kernel() == "edited!"
    assert "value() + '!'" in inspect.getsource(edited.kernel)


def test_a_file_that_changes_between_loads_is_recorded_as_changed(tmp_path, package):
    repo, baseline, files = _trees(tmp_path, package)
    receipt = tmp_path / "receipt.json"
    views = KernelViews({"baseline": str(baseline), "candidate": str(repo)}, files, str(receipt))
    helper = f"{package}/ops/helper.py"

    views.path("candidate", helper)
    (repo / helper).write_text("def value():\n    return 'swapped'\n")
    views.path("candidate", helper)

    assert json.loads(receipt.read_text())["candidate"] == {helper: kernel_views.CHANGED}


def test_the_candidate_side_uses_repository_edits_when_imports_resolve_to_another_tree(tmp_path, package):
    repo, baseline, files = _trees(tmp_path, package)
    integration = tmp_path / "integration"
    _write(integration, _pristine(package))
    sys.path.insert(0, str(integration))
    views = KernelViews({"baseline": str(baseline), "candidate": str(repo)}, files)

    assert views.load("candidate", f"{package}.ops.kernel").kernel() == "edited!"
    assert views.load("baseline", f"{package}.ops.kernel").kernel() == "pristine"
    assert importlib.import_module(f"{package}.ops.kernel").__file__ == str(integration / package / "ops" / "kernel.py")


def test_packages_are_shared_by_both_sides(tmp_path, package):
    repo, baseline, files = _trees(tmp_path, package)
    sys.path.insert(0, str(repo))
    views = KernelViews({"baseline": str(baseline), "candidate": str(repo)}, files)

    pristine = views.load("baseline", f"{package}.ops.kernel")

    ops = sys.modules[f"{package}.ops"]
    assert ops.__file__ == str(repo / package / "ops" / "__init__.py")
    assert pristine.__spec__.parent == f"{package}.ops"
    assert ops.kernel is sys.modules[f"{package}.ops.kernel"] is not pristine
    with pytest.raises(ModuleNotFoundError, match="not an editable module"):
        views.load("candidate", f"{package}.ops")


def test_views_refuse_modules_files_and_sides_outside_the_editable_scope(tmp_path, package):
    repo, baseline, files = _trees(tmp_path, package)
    views = KernelViews({"baseline": str(baseline), "candidate": str(repo)}, files)

    with pytest.raises(ModuleNotFoundError, match="not an editable module"):
        views.load("baseline", package)
    with pytest.raises(FileNotFoundError, match="not an editable file"):
        views.path("candidate", f"{package}/__init__.py")
    with pytest.raises(ValueError, match="unknown side"):
        views.load("integration", f"{package}.ops.kernel")


def test_a_copied_module_reads_its_manifest_and_writes_the_receipt_it_is_given(tmp_path, package, monkeypatch):
    repo, baseline, files = _trees(tmp_path, package)
    sys.path.insert(0, str(repo))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    shutil.copy2(kernel_views.__file__, scratch / "kernel_views.py")
    manifest = {"roots": {"baseline": str(baseline), "candidate": str(repo)}, "files": files}
    (scratch / kernel_views.MANIFEST).write_text(json.dumps(manifest))
    receipt = scratch / "recheck.views.json"
    monkeypatch.setenv(kernel_views.RECEIPT_ENV, str(receipt))
    spec = importlib.util.spec_from_file_location(f"{package}_views", scratch / "kernel_views.py")
    copied = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copied)

    assert copied.baseline(f"{package}.ops.kernel").kernel() == "pristine"
    assert copied.candidate(f"{package}.ops.kernel").kernel() == "edited!"
    assert copied.baseline_path(f"{package}/ops/helper.py") == str(baseline / package / "ops" / "helper.py")
    assert sorted(copied.modules()) == [f"{package}.ops.helper", f"{package}.ops.kernel"]
    assert json.loads(receipt.read_text()) == _receipt(repo, baseline, package)
