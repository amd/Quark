#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Tests for quark.common.torch_windows_rocm_jit (QUARK-1582)."""

import importlib.util
import os
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest
import torch
from torch.utils import cpp_extension
from torch.utils.hipify import hipify_python

from quark.common import torch_windows_rocm_jit as jit
from quark.common.torch_windows_rocm_jit import HipifyBackport, WindowsRocmJitEnvironment

_BEFORE_THE_FIX = torch.torch_version.TorchVersion(torch.__version__) < "2.16"


def _copy_of_hipify() -> types.ModuleType:
    """torch's hipify_python as torch ships it, under another name, so a test can rewrite it
    without touching torch (which Quark's own kernel build may already have patched)."""
    copy = types.ModuleType("hipify_python_copy")
    copy.__dict__.update(vars(hipify_python))
    for name in HipifyBackport.EDITS:
        setattr(copy, name, HipifyBackport.original(hipify_python, name))
    return copy


@pytest.mark.skipif(not _BEFORE_THE_FIX, reason="torch >= 2.16 has the upstream fixes")
@pytest.mark.parametrize("name", ["hipify", "preprocessor"])
def test_installed_torch_is_a_known_source(name):
    source = HipifyBackport.source(hipify_python, name)
    if HipifyBackport.FIXED_MARKERS[name] in source:
        pytest.skip("this torch already has the upstream fix")
    assert HipifyBackport.digest(source) in HipifyBackport.KNOWN_SOURCES[name], (
        f"torch {torch.__version__}'s hipify {name}() is new: check HipifyBackport.EDITS against it and add it"
    )


@pytest.mark.skipif(not _BEFORE_THE_FIX, reason="torch >= 2.16 has the upstream fixes")
@pytest.mark.parametrize("name", ["hipify", "preprocessor"])
def test_edits_apply_to_the_installed_torch(name):
    source = HipifyBackport.source(hipify_python, name)
    edited = HipifyBackport.edited(name, source)
    compile(edited, "<edited>", "exec")
    for _, new in HipifyBackport.EDITS[name]:
        assert new in edited


@pytest.mark.skipif(not _BEFORE_THE_FIX, reason="torch >= 2.16 has the upstream fixes")
def test_apply_rewrites_a_copy_once_and_leaves_torch_alone():
    torch_functions = (hipify_python.hipify, hipify_python.preprocessor)
    copy = _copy_of_hipify()
    assert HipifyBackport.apply(copy) == ["hipify", "preprocessor"]
    assert "normalized_extra_files" in copy.hipify.__code__.co_varnames
    assert copy.hipify.__code__.co_filename.startswith("<QUARK-1582 back-port of ")
    assert HipifyBackport.apply(copy) == []  # idempotent
    assert HipifyBackport.source(copy, "hipify") == HipifyBackport.source(hipify_python, "hipify")
    assert (hipify_python.hipify, hipify_python.preprocessor) == torch_functions


@pytest.mark.skipif(not _BEFORE_THE_FIX, reason="torch >= 2.16 has the upstream fixes")
def test_the_rewritten_hipify_still_hipifies(tmp_path):
    copy = _copy_of_hipify()
    HipifyBackport.apply(copy)
    source = tmp_path / "kernel.cu"
    source.write_text("#include <cuda_runtime.h>\n__global__ void k() { cudaDeviceSynchronize(); }\n")
    result = copy.hipify(
        project_directory=str(tmp_path),
        output_directory=str(tmp_path),
        extra_files=[str(source)],
        show_detailed=False,
        show_progress=False,
        is_pytorch_extension=True,
        hipify_extra_files_only=True,
    )
    hipified = result[str(source)].hipified_path
    assert hipified is not None and Path(hipified).is_file()
    assert "hip/hip_runtime.h" in Path(hipified).read_text()


def _module_from(tmp_path: Path, body: str) -> types.ModuleType:
    path = tmp_path / "fake_hipify.py"
    path.write_text(textwrap.dedent(body))
    spec = importlib.util.spec_from_file_location("fake_hipify", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_unknown_source_is_left_alone(tmp_path):
    module = _module_from(tmp_path, "def hipify():\n    return 1\n\ndef preprocessor():\n    return 2\n")
    original = (module.hipify, module.preprocessor)
    assert HipifyBackport.apply(module) == []
    assert (module.hipify, module.preprocessor) == original


def test_a_source_with_the_fix_is_left_alone(tmp_path):
    module = _module_from(
        tmp_path,
        "def hipify():\n    normalized_extra_files = []\n\ndef preprocessor():\n    return _rel_path_for_hipify(1, 2)\n",
    )
    original = (module.hipify, module.preprocessor)
    assert HipifyBackport.apply(module) == []
    assert (module.hipify, module.preprocessor) == original


def test_an_edit_that_does_not_match_once_is_refused():
    with pytest.raises(ValueError, match="does not match the back-port"):
        HipifyBackport.edited("hipify", "def hipify():\n    pass\n")


@pytest.mark.parametrize(("path", "base", "rel"), [("/a/b/c.cu", "/a", "b/c.cu"), ("/a/c.cu", "/a/b", "../c.cu")])
def test_rel_path_for_hipify(path, base, rel):
    assert jit._rel_path_for_hipify(path, base) == (base, rel)


def test_rel_path_for_hipify_across_drives_anchors_at_the_drive_root(monkeypatch):
    def no_relative_path(path, start):
        raise ValueError("path is on mount 'D:', start on mount 'C:'")

    monkeypatch.setattr(jit.os.path, "relpath", no_relative_path)
    assert jit._rel_path_for_hipify("/src/kernels/a.cu", "/build") == (os.sep, "src/kernels/a.cu")


def test_apply_defaults_to_torchs_hipify(monkeypatch):
    monkeypatch.setattr(HipifyBackport, "_patched", {id(hipify_python)})  # as if already applied: leave torch alone
    assert HipifyBackport.apply() == []


def _fake_rocm_sdk_path(monkeypatch, root=None, error=None):
    def run(cmd, **kwargs):
        assert cmd[1:] == ["-m", "rocm_sdk", "path", "--root"]
        if error is not None:
            raise error
        return subprocess.CompletedProcess(cmd, 0, stdout=f"some log line\n{root}\n", stderr="")

    monkeypatch.setattr(jit.subprocess, "run", run)
    jit.rocm_sdk_root.cache_clear()


def test_rocm_sdk_root_is_the_sdk_with_hipcc(monkeypatch, tmp_path):
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "hipcc.exe").write_text("")
    _fake_rocm_sdk_path(monkeypatch, root=tmp_path)
    assert jit.rocm_sdk_root() == tmp_path
    jit.rocm_sdk_root.cache_clear()


@pytest.mark.parametrize("error", [None, FileNotFoundError("python"), subprocess.CalledProcessError(1, "rocm_sdk")])
def test_rocm_sdk_root_without_a_usable_sdk(monkeypatch, tmp_path, error):
    _fake_rocm_sdk_path(monkeypatch, root=tmp_path, error=error)  # tmp_path has no bin/hipcc.exe
    assert jit.rocm_sdk_root() is None
    jit.rocm_sdk_root.cache_clear()


@pytest.fixture
def windows_rocm(monkeypatch, tmp_path):
    """Pretend to be a Windows ROCm torch with a ROCm SDK unpacked under tmp_path."""
    root = tmp_path / "_rocm_sdk_devel"
    (root / "bin").mkdir(parents=True)
    (root / "bin" / "hipcc.exe").write_text("")
    (root / "lib" / "llvm" / "bin").mkdir(parents=True)
    (root / "lib" / "llvm" / "bin" / "clang-cl.exe").write_text("")
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(torch.version, "hip", "7.1.0")
    monkeypatch.setattr(jit, "rocm_sdk_root", lambda: root)
    monkeypatch.setattr(HipifyBackport, "apply", classmethod(lambda cls, module=None: []))
    for key in ("ROCM_HOME", "ROCM_PATH", "HIP_PATH", "HIP_DEVICE_LIB_PATH", "CXX"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(cpp_extension, "ROCM_HOME", str(tmp_path / "conda-env"))
    return root


def test_the_environment_points_the_build_at_the_rocm_sdk_and_restores_it(windows_rocm, tmp_path):
    with WindowsRocmJitEnvironment():
        assert os.environ["ROCM_HOME"] == os.environ["ROCM_PATH"] == os.environ["HIP_PATH"] == str(windows_rocm)
        assert os.environ["HIP_DEVICE_LIB_PATH"] == str(windows_rocm / "lib" / "llvm" / "amdgcn" / "bitcode")
        assert "CXX" not in os.environ  # the stable-ABI build keeps MSVC's cl
        assert str(windows_rocm) == cpp_extension.ROCM_HOME
    for key in ("ROCM_HOME", "ROCM_PATH", "HIP_PATH", "HIP_DEVICE_LIB_PATH", "CXX"):
        assert key not in os.environ
    assert str(tmp_path / "conda-env") == cpp_extension.ROCM_HOME


def test_non_stable_abi_builds_compile_host_code_with_the_sdks_clang_cl(windows_rocm):
    with WindowsRocmJitEnvironment(sdk_clang_cl=True):
        assert os.environ["CXX"] == str(windows_rocm / "lib" / "llvm" / "bin" / "clang-cl.exe")
    assert "CXX" not in os.environ


def test_the_environment_keeps_the_users_cxx_and_a_working_rocm_home(windows_rocm, monkeypatch):
    monkeypatch.setenv("CXX", "my-compiler")
    monkeypatch.setenv("HIP_PATH", r"C:\Program Files\AMD\ROCm\7.2")
    monkeypatch.setattr(cpp_extension, "ROCM_HOME", str(windows_rocm))
    with WindowsRocmJitEnvironment(sdk_clang_cl=True):
        assert os.environ["CXX"] == "my-compiler"
        assert os.environ["HIP_PATH"] == str(windows_rocm)
    assert os.environ["HIP_PATH"] == r"C:\Program Files\AMD\ROCm\7.2"


def test_without_a_rocm_sdk_the_environment_leaves_the_build_to_torch(windows_rocm, monkeypatch):
    monkeypatch.setattr(jit, "rocm_sdk_root", lambda: None)
    monkeypatch.setattr(torch, "__version__", "2.13.0+rocm10.1.0")
    warnings = []
    monkeypatch.setattr(jit.logger, "warning", warnings.append)
    before = dict(os.environ)
    with WindowsRocmJitEnvironment(sdk_clang_cl=True):
        assert dict(os.environ) == before
    assert len(warnings) == 1
    assert 'pip install "rocm[devel]==10.1.0"' in warnings[0]
    assert "rocm-sdk init" in warnings[0]


def test_the_environment_is_a_no_op_off_windows_rocm(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    before = dict(os.environ)
    rocm_home = cpp_extension.ROCM_HOME
    with WindowsRocmJitEnvironment():
        assert dict(os.environ) == before
    assert rocm_home == cpp_extension.ROCM_HOME


def test_host_flags_on_windows_rocm(windows_rocm):
    flags = ["/O2", "/std:c++17", "-DUSE_CUDA"]
    assert WindowsRocmJitEnvironment.host_flags(flags) == ["-O2", "-DUSE_CUDA"]


def test_host_flags_elsewhere(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(torch.version, "hip", None)
    flags = ["/O2", "/std:c++17"]
    assert WindowsRocmJitEnvironment.host_flags(flags) is flags
