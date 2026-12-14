#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

import json
from pathlib import Path

import pytest

from ..testing import init_git_repo, make_spec
from ..testing import run_git as _git


def _repo(tmp_path: Path, package: str) -> Path:
    return init_git_repo(tmp_path / f"{package}-repo", {f"{package}/__init__.py": "VALUE = 1\n"})


@pytest.mark.parametrize("tampered", [False, True])
def test_rematerialization_accepts_only_unchanged_recorded_native_links(tmp_path, tampered):
    from quark.experimental.torch.quant_perf.workspace.sources import (
        ResolvedSource,
        SourceResolutionError,
        materialize_source,
    )

    package = tmp_path / "installed" / "vllm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "_C.so").write_bytes(b"\x7fELFextension")
    source = ResolvedSource("framework", "installed_package", package_names=("vllm",), package_roots=(str(package),))
    overlay = materialize_source(source, session_dir=tmp_path / "first")
    copied = Path(overlay.source_root) / "vllm"
    if tampered:
        library = tmp_path / "other.so"
        library.write_bytes(b"\x7fELFunrelated")
        (copied / "_C.so").unlink()
        (copied / "_C.so").symlink_to(library)
    source = ResolvedSource("framework", "installed_package", package_names=("vllm",), package_roots=(str(copied),))
    if tampered:
        with pytest.raises(SourceResolutionError, match="symlink escapes"):
            materialize_source(source, session_dir=tmp_path / "second")
    else:
        second = materialize_source(source, session_dir=tmp_path / "second")
        assert (Path(second.source_root) / "vllm/_C.so").resolve() == package / "_C.so"


def test_explicit_source_has_highest_priority(tmp_path):
    from quark.experimental.torch.quant_perf.workspace.sources import resolve_source

    repo = _repo(tmp_path, "vllm")
    source = resolve_source(
        role="framework",
        mode="auto",
        explicit_repo=str(repo),
        package_names=("vllm",),
    )

    assert source.kind == "explicit_git"
    assert source.source_root == str(repo.resolve())
    assert source.modifiable is True


def test_auto_discovers_editable_git_source(tmp_path, monkeypatch):
    from quark.experimental.torch.quant_perf.workspace import sources as workspace_sources

    repo = _repo(tmp_path, "vllm")
    monkeypatch.setattr(
        workspace_sources,
        "_package_origin",
        lambda _name: repo / "vllm",
    )
    monkeypatch.setattr(
        workspace_sources,
        "_editable_project_root",
        lambda _name: repo,
    )

    source = workspace_sources.resolve_source(
        role="framework",
        mode="auto",
        package_names=("vllm",),
    )

    assert source.kind == "editable_git"
    assert source.source_root == str(repo.resolve())


@pytest.mark.parametrize("interrupted", [False, True])
def test_auto_materializes_installed_package_as_git_overlay(
    tmp_path,
    monkeypatch,
    interrupted,
):
    from quark.experimental.torch.quant_perf.workspace import sources as workspace_sources

    site = tmp_path / "site-packages"
    package = site / "vllm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 1\n")
    monkeypatch.setattr(
        workspace_sources,
        "_package_origin",
        lambda _name: package,
    )
    monkeypatch.setattr(
        workspace_sources,
        "_editable_project_root",
        lambda _name: None,
    )

    source = workspace_sources.resolve_source(
        role="framework",
        mode="auto",
        package_names=("vllm",),
    )
    overlay = tmp_path / "session" / "workspaces" / "framework-overlay" / "source"
    if interrupted:
        overlay.mkdir(parents=True)
        _git(overlay, "init", "-b", "main")
        (overlay / "interrupted-marker").write_text("preserve")
    managed = workspace_sources.materialize_source(
        source,
        session_dir=tmp_path / "session",
    )

    overlay = Path(managed.source_root)
    assert managed.kind == "installed_overlay"
    assert (overlay / "vllm" / "__init__.py").read_text() == "VALUE = 1\n"
    assert _git(overlay, "status", "--porcelain") == ""
    assert _git(overlay, "rev-parse", "HEAD")
    assert (package / "__init__.py").read_text() == "VALUE = 1\n"
    if interrupted:
        assert list(overlay.parent.glob("source.incomplete-*/interrupted-marker"))


def test_installed_overlay_copies_sources_links_binaries_and_omits_generated_files(
    tmp_path,
    monkeypatch,
):
    from quark.experimental.torch.quant_perf.workspace import sources as workspace_sources

    site = tmp_path / "site-packages"
    package = site / "vllm"
    package.mkdir(parents=True)
    source_file = package / "kernel.py"
    source_file.write_text("VALUE = 1\n")
    shared_library = package / "_C.abi3.so"
    shared_library.write_bytes(b"\x7fELFcompiled extension")
    executable = package / "vllm-rs"
    executable.write_bytes(b"\x7fELFcompiled executable")
    executable.chmod(0o755)
    generated_source = package / "build" / "module" / "kernel.hpp"
    generated_source.parent.mkdir(parents=True)
    generated_source.write_text("__global__ void duplicate_kernel() {}\n")
    cache_file = package / "__pycache__" / "kernel.pyc"
    cache_file.parent.mkdir()
    cache_file.write_bytes(b"cache")
    stable_generated_source = package / "generated" / "stable_kernel.py"
    stable_generated_source.parent.mkdir()
    stable_generated_source.write_text("def stable_kernel():\n    pass\n")
    monkeypatch.setattr(
        workspace_sources,
        "_package_origin",
        lambda _name: package,
    )
    monkeypatch.setattr(
        workspace_sources,
        "_editable_project_root",
        lambda _name: None,
    )

    source = workspace_sources.resolve_source(
        role="framework",
        mode="auto",
        package_names=("vllm",),
    )
    managed = workspace_sources.materialize_source(
        source,
        session_dir=tmp_path / "session",
    )

    overlay_package = Path(managed.source_root) / "vllm"
    assert (overlay_package / "kernel.py").is_file()
    assert not (overlay_package / "kernel.py").is_symlink()
    assert (overlay_package / "_C.abi3.so").is_symlink()
    assert (overlay_package / "_C.abi3.so").resolve() == shared_library
    assert (overlay_package / "vllm-rs").is_symlink()
    assert (overlay_package / "vllm-rs").resolve() == executable
    assert not (overlay_package / "build").exists()
    assert not (overlay_package / "__pycache__").exists()
    assert (overlay_package / "generated" / "stable_kernel.py").is_file()
    assert _git(Path(managed.source_root), "ls-files", "-s", "vllm/_C.abi3.so").startswith("120000 ")


def test_reused_overlay_rejects_missing_runtime_asset(
    tmp_path,
    monkeypatch,
):
    from quark.experimental.torch.quant_perf.workspace import sources as workspace_sources

    site = tmp_path / "site-packages"
    package = site / "vllm"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    shared_library = package / "_C.abi3.so"
    shared_library.write_bytes(b"\x7fELFcompiled extension")
    monkeypatch.setattr(
        workspace_sources,
        "_package_origin",
        lambda _name: package,
    )
    monkeypatch.setattr(
        workspace_sources,
        "_editable_project_root",
        lambda _name: None,
    )
    source = workspace_sources.resolve_source(
        role="framework",
        mode="auto",
        package_names=("vllm",),
    )
    workspace_sources.materialize_source(
        source,
        session_dir=tmp_path / "session",
    )
    shared_library.unlink()

    with pytest.raises(
        workspace_sources.SourceResolutionError,
        match="runtime asset is missing",
    ):
        workspace_sources.materialize_source(
            source,
            session_dir=tmp_path / "session",
        )


def test_readonly_mode_never_materializes_a_modifiable_source(tmp_path):
    from quark.experimental.torch.quant_perf.workspace.sources import materialize_source, resolve_source

    source = resolve_source(
        role="framework",
        mode="readonly",
        explicit_repo=str(_repo(tmp_path, "vllm")),
        package_names=("vllm",),
    )
    managed = materialize_source(source, session_dir=tmp_path / "session")

    assert managed.kind == "readonly"
    assert managed.modifiable is False


def test_aiter_overlay_includes_sibling_aiter_meta(tmp_path, monkeypatch):
    from quark.experimental.torch.quant_perf.workspace import sources as workspace_sources

    site = tmp_path / "site-packages"
    aiter = site / "aiter"
    meta = site / "aiter_meta"
    aiter.mkdir(parents=True)
    meta.mkdir()
    (aiter / "__init__.py").write_text("")
    config = aiter / "jit" / "optCompilerConfig.json"
    config.parent.mkdir()
    config.write_text("{}")
    jit_library = aiter / "jit" / "module_quant.so"
    jit_library.write_bytes(b"\x7fELFjit module")
    jit_build_source = aiter / "jit" / "build" / "module_quant" / "kernel.cpp"
    jit_build_source.parent.mkdir(parents=True)
    jit_build_source.write_text("void generated_kernel() {}\n")
    canonical_source = meta / "csrc" / "kernel.py"
    canonical_source.parent.mkdir()
    canonical_source.write_text("TILE = 64\n")
    ck_generator = meta / "3rdparty" / "composable_kernel" / "example" / "generate.py"
    ck_generator.parent.mkdir(parents=True)
    ck_generator.write_text("print('generate')\n")
    code_object = meta / "hsa" / "gfx950" / "kernel.co"
    code_object.parent.mkdir(parents=True)
    code_object.write_bytes(b"\x7fELFcode object")
    monkeypatch.setattr(
        workspace_sources,
        "_package_origin",
        lambda name: {"aiter": aiter, "aiter_meta": meta}.get(name),
    )
    monkeypatch.setattr(
        workspace_sources,
        "_editable_project_root",
        lambda _name: None,
    )

    source = workspace_sources.resolve_source(
        role="kernel",
        mode="auto",
        package_names=("aiter", "aiter_meta"),
    )
    managed = workspace_sources.materialize_source(
        source,
        session_dir=tmp_path / "session",
    )

    overlay = Path(managed.source_root)
    assert (overlay / "aiter" / "__init__.py").is_file()
    assert (overlay / "aiter" / "jit" / "optCompilerConfig.json").is_file()
    assert (overlay / "aiter" / "jit" / "module_quant.so").is_symlink()
    assert not (overlay / "aiter" / "jit" / "build").exists()
    assert (overlay / "aiter_meta" / "csrc" / "kernel.py").is_file()
    assert (overlay / "aiter_meta" / "3rdparty" / "composable_kernel" / "example" / "generate.py").is_file()
    assert (overlay / "aiter_meta" / "hsa" / "gfx950" / "kernel.co").is_symlink()


def test_overlay_rejects_symlink_that_escapes_package_root(
    tmp_path,
    monkeypatch,
):
    from quark.experimental.torch.quant_perf.workspace import sources as workspace_sources

    site = tmp_path / "site-packages"
    package = site / "vllm"
    package.mkdir(parents=True)
    outside = tmp_path / "secret.txt"
    outside.write_text("secret")
    (package / "escaped.py").symlink_to(outside)
    monkeypatch.setattr(
        workspace_sources,
        "_package_origin",
        lambda _name: package,
    )
    monkeypatch.setattr(
        workspace_sources,
        "_editable_project_root",
        lambda _name: None,
    )

    source = workspace_sources.resolve_source(
        role="framework",
        mode="auto",
        package_names=("vllm",),
    )

    with pytest.raises(
        workspace_sources.SourceResolutionError,
        match="symlink escapes",
    ):
        workspace_sources.materialize_source(
            source,
            session_dir=tmp_path / "session",
        )


def test_runtime_origin_verifier_requires_managed_root(tmp_path):
    from quark.experimental.torch.quant_perf.workspace.sources import (
        SessionRuntime,
        verify_runtime_origins,
    )

    root = tmp_path / "overlay"
    package = root / "demo_pkg"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    runtime = SessionRuntime(
        pythonpath_prefixes=(str(root),),
        expected_origins={"demo_pkg": str(root)},
    )

    evidence = verify_runtime_origins(runtime)

    assert evidence["demo_pkg"]["matched"] is True
    assert str(root) in evidence["demo_pkg"]["origin"]


def test_activated_runtime_allows_codegen_script_sibling_imports(tmp_path, monkeypatch):
    import subprocess
    import sys

    from quark.experimental.torch.quant_perf.session.spec import Spec
    from quark.experimental.torch.quant_perf.workspace.sources import activate_runtime

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", "")
    script_dir = tmp_path / "codegen"
    script_dir.mkdir()
    (script_dir / "helper.py").write_text("VALUE = 42\n")
    script = script_dir / "generate.py"
    script.write_text("from helper import VALUE\nprint(VALUE)\n")
    spec = Spec(
        model_dir=str(tmp_path),
        base_model=str(tmp_path),
        framework="vllm",
        gpu_type="mi350x",
        gpu_arch="MI350X",
        isl=1024,
        osl=1024,
        quant_strategy=None,
        session_dir=str(tmp_path / "session"),
    )
    selected_python = tmp_path / "python"
    selected_python.symlink_to(sys.executable)
    spec.runtime.runtime_python = str(selected_python)
    spec.runtime.runtime_env = {"VERIFIED_RUNTIME": "1", "PYTHONSAFEPATH": "1"}

    runtime = activate_runtime(spec)
    assert runtime.python_exe == str(selected_python)
    assert spec.runtime_env["VERIFIED_RUNTIME"] == "1"
    result = subprocess.run(
        [runtime.python_exe, str(script)],
        cwd=tmp_path,
        env=runtime.subprocess_env(),
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "42"


@pytest.mark.parametrize("isolated", [False, True])
def test_runtime_activation_preserves_quark_environment(tmp_path, monkeypatch, isolated):
    import os
    import subprocess
    import sys
    import sysconfig
    import venv

    import quark
    from quark.experimental.torch.quant_perf.workspace.sources import activate_runtime

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", "")
    python = Path(sys.executable)
    expected = Path(quark.__file__).resolve()
    if isolated:
        directory = tmp_path / "venv"
        venv.EnvBuilder(symlinks=True).create(directory)
        python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        package = Path(sysconfig.get_path("purelib", scheme="venv", vars={"base": str(directory)})) / "quark"
        package.mkdir()
        expected = package / "__init__.py"
        expected.write_text("")
    spec = make_spec(tmp_path / "session")
    spec.runtime.runtime_python = str(python)
    overlay = tmp_path / "overlay"
    overlay.mkdir()
    spec.runtime.package_worktrees["overlay_pkg"] = str(overlay)
    runtime = activate_runtime(spec)
    assert runtime.env["PYTHONPATH"].split(os.pathsep)[0] == str(overlay)
    result = subprocess.run(
        [runtime.python_exe, "-c", "import importlib.util; print(importlib.util.find_spec('quark').origin)"],
        cwd=tmp_path,
        env=runtime.subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert Path(result.stdout.strip()).resolve() == expected


def test_runtime_origin_mismatch_is_explicit(tmp_path):
    from quark.experimental.torch.quant_perf.workspace.sources import (
        RuntimeOriginMismatch,
        SessionRuntime,
        verify_runtime_origins,
    )

    runtime = SessionRuntime(
        expected_origins={"json": str(tmp_path / "not-json")},
    )

    with pytest.raises(RuntimeOriginMismatch, match="runtime_origin_mismatch"):
        verify_runtime_origins(runtime)


def test_source_state_is_json_serializable(tmp_path):
    from quark.experimental.torch.quant_perf.workspace.sources import resolve_source

    source = resolve_source(
        role="framework",
        mode="readonly",
        explicit_repo=str(tmp_path),
        package_names=("vllm",),
    )

    assert json.loads(json.dumps(source.to_dict()))["kind"] == "readonly"


def test_compiled_changes_are_detected_for_overlay_gate(tmp_path):
    from quark.experimental.torch.quant_perf.workspace.sources import compiled_changes

    repo = _repo(tmp_path, "vllm")
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "kernel.cpp").write_text("int value = 1;\n")
    _git(repo, "add", "kernel.cpp")
    _git(repo, "commit", "-m", "compiled change")

    assert compiled_changes(repo, base) == ["kernel.cpp"]
