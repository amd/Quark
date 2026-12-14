# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""tools/hip_ep/make_wheel.py: what the quark-hip-ep wheel ships and what its lm-eval plugin does
at import. The tools script is loaded by path (it is not part of the package)."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def make_wheel():
    spec = importlib.util.spec_from_file_location("hip_ep_make_wheel", ROOT / "tools" / "hip_ep" / "make_wheel.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses and typing look the module up there
    spec.loader.exec_module(module)
    yield module
    del sys.modules[spec.name]


def _windows_wheel(make_wheel, archs):
    wheel = make_wheel.WindowsWheel("0.5.2.post65", "7.13.0", [], archs, [])
    return wheel


def _lib(tmp_path, *kernels):
    lib = tmp_path / "bin"
    lib.mkdir()
    for kernel in kernels:
        (lib / kernel).write_bytes(b"MZ")
    return lib


def test_the_windows_wheel_ships_only_the_kernels_of_the_requested_archs(make_wheel, tmp_path):
    # An incremental build narrowed to gfx1201 leaves gfx1151's kernel library in the install: the
    # wheel would advertise a GPU it has no hipBLASLt kernels for.
    lib = _lib(tmp_path, "custom_kernels_gfx1151.dll", "custom_kernels_gfx1201.dll", "other.dll")
    wheel = _windows_wheel(make_wheel, ["gfx1201"])
    try:
        assert [k.name for k in wheel.wanted_kernels(lib)] == ["custom_kernels_gfx1201.dll"]
    finally:
        shutil.rmtree(wheel.stage)


def test_the_windows_wheel_refuses_an_arch_the_install_has_no_kernels_for(make_wheel, tmp_path):
    lib = _lib(tmp_path, "custom_kernels_gfx1201.dll")
    wheel = _windows_wheel(make_wheel, ["gfx1151", "gfx1201"])
    try:
        with pytest.raises(SystemExit, match=r"no custom_kernels_\*\.dll for gfx1151 .*build with -Archs including it"):
            wheel.wanted_kernels(lib)
    finally:
        shutil.rmtree(wheel.stage)


def test_the_linux_wheel_ships_every_kernel_it_is_given(make_wheel, tmp_path):
    lib = _lib(tmp_path, "libcustom_kernels_gfx90a.so", "libcustom_kernels_gfx942.so")
    wheel = make_wheel.LinuxWheel("0.5.2.post65", "7.2")
    try:
        assert [k.name for k in wheel.wanted_kernels(lib)] == [
            "libcustom_kernels_gfx90a.so",
            "libcustom_kernels_gfx942.so",
        ]
    finally:
        shutil.rmtree(wheel.stage)


def _import_plugin(make_wheel, tmp_path, monkeypatch, *, ep_path):
    """Run the plugin's source as an import would, as on Windows, with the wheel's EP at ``ep_path``."""
    package = type(sys)("quark_hip_ep")
    package.EP_PATH = ep_path
    monkeypatch.setitem(sys.modules, "quark_hip_ep", package)
    monkeypatch.setattr(os, "name", "nt")  # only os.path is used after the check, which is the host's
    exec(compile(make_wheel.PLUGIN, "lm_eval_plugin.py", "exec"), {"__name__": "quark_hip_ep.lm_eval_plugin"})


def test_the_plugin_puts_the_wheels_own_ep_directory_first_on_path(make_wheel, tmp_path, monkeypatch):
    monkeypatch.setenv("AMDGPU_EP_PATH", "")  # so that the plugin's setdefault is undone at teardown
    monkeypatch.delenv("AMDGPU_EP_PATH")
    monkeypatch.setenv("PATH", "/somewhere")
    own = tmp_path / "wheel" / "amdgpu-ep.dll"
    _import_plugin(make_wheel, tmp_path, monkeypatch, ep_path=own)
    assert os.environ["AMDGPU_EP_PATH"] == str(own)
    assert os.environ["PATH"] == f"{(tmp_path / 'wheel').resolve()}{os.pathsep}/somewhere"


def test_the_plugin_puts_the_directory_of_the_ep_amdgpu_ep_path_names_first_on_path(make_wheel, tmp_path, monkeypatch):
    # The supported override: its runtime, not the wheel's bundled ROCm, must be found first.
    external = tmp_path / "external" / "amdgpu-ep.dll"
    monkeypatch.setenv("AMDGPU_EP_PATH", str(external))
    monkeypatch.setenv("PATH", "/somewhere")
    _import_plugin(make_wheel, tmp_path, monkeypatch, ep_path=tmp_path / "wheel" / "amdgpu-ep.dll")
    assert os.environ["AMDGPU_EP_PATH"] == str(external)
    assert os.environ["PATH"] == f"{(tmp_path / 'external').resolve()}{os.pathsep}/somewhere"


def _write(wheel, tmp_path):
    """The wheel's METADATA and the names of its files, after ``wheel`` was given its kernels and licenses."""
    hip_ep, llvm = tmp_path / "LICENSE", tmp_path / "LICENSE.TXT"
    hip_ep.write_text("MIT")
    llvm.write_text("Apache-2.0 WITH LLVM-exception")
    wheel.add_licenses(hip_ep, llvm)
    with zipfile.ZipFile(wheel.write(tmp_path / "dist")) as zf:
        [metadata] = [n for n in zf.namelist() if n.endswith("METADATA")]
        return zf.read(metadata).decode(), zf.namelist()


def test_the_windows_wheel_asks_for_torch_on_linux_only_and_names_both_licenses(make_wheel, tmp_path):
    wheel = _windows_wheel(make_wheel, ["gfx1201"])
    (wheel.package / "custom_kernels_gfx1201.dll").write_bytes(b"MZ")
    metadata, names = _write(wheel, tmp_path)
    assert "Requires-Dist: onnxruntime-genai>=0.18" in metadata and "Requires-Python: >=3.10" in metadata
    assert "Requires-Dist: torch; sys_platform == 'linux'" in metadata  # the same lines in every wheel of a version
    assert "License-File: LICENSE-LLVM.TXT" in metadata
    assert any(n.endswith("licenses/LICENSE") for n in names) and any(
        n.endswith("licenses/LICENSE-LLVM.TXT") for n in names
    )


@pytest.mark.skipif(not (shutil.which("gcc") and shutil.which("objdump")), reason="needs gcc and objdump to tag it")
def test_the_linux_wheel_needs_the_torch_whose_rocm_it_runs_on(make_wheel, tmp_path):
    source = tmp_path / "f.c"
    source.write_text("int f(void) { return 0; }\n")
    wheel = make_wheel.LinuxWheel("0.5.2.post65", "7.2")
    subprocess.run(
        ["gcc", "-shared", "-o", str(wheel.package / "libcustom_kernels_gfx942.so"), str(source)], check=True
    )
    metadata, _ = _write(wheel, tmp_path)
    assert "Requires-Dist: torch; sys_platform == 'linux'\n" in metadata
    assert "Requires-Dist: onnxruntime-genai>=0.18" in metadata


def test_the_windows_wheel_ships_the_runtime_the_ep_loads_and_what_those_import(make_wheel, tmp_path, monkeypatch):
    """The EP's DLL closure: the DLLs loaded by name (hipBLASLt, comgr, hiprtc), and everything the
    EP and they import that the SDK or the MSVC redistributable has, transitively. A system DLL (in
    neither) is left to the machine; an import cycle ends."""
    sdk, crt = tmp_path / "sdk", tmp_path / "crt"
    (sdk / "bin").mkdir(parents=True)
    crt.mkdir()
    for name in ("libhipblaslt.dll", "amd_comgr0.dll", "hiprtc0702.dll", "amdhip64_7.dll", "rocm_kpack.dll"):
        (sdk / "bin" / name).write_bytes(b"MZ")
    (sdk / "bin" / "unrelated.dll").write_bytes(b"MZ")  # nothing imports it
    for name in ("msvcp140.dll", "vcruntime140.dll"):
        (crt / name).write_bytes(b"MZ")
    graph = {
        "amdgpu-ep.dll": ["amdhip64_7.dll", "kernel32.dll"],  # kernel32 is in neither directory
        "amdhip64_7.dll": ["rocm_kpack.dll"],
        "rocm_kpack.dll": ["amdhip64_7.dll"],  # a cycle
        "libhipblaslt.dll": ["msvcp140.dll"],
        "msvcp140.dll": ["vcruntime140.dll"],  # transitive, from the redistributable
        "hiprtc0702.dll": ["amd_comgr0.dll"],
        "amd_comgr0.dll": [],
        "vcruntime140.dll": [],
    }
    monkeypatch.setattr(make_wheel, "_pe_imports", lambda dll: graph[dll.name])
    wheel = make_wheel.WindowsWheel("0.5.2.post65", "7.13.0", [sdk], ["gfx1201"], [crt])
    try:
        (wheel.package / wheel.ep).write_bytes(b"MZ")
        wheel._add_runtime()
        assert sorted(f.name for f in wheel.package.iterdir()) == [
            "amd_comgr0.dll",
            "amdgpu-ep.dll",
            "amdhip64_7.dll",
            "hiprtc0702.dll",
            "libhipblaslt.dll",
            "msvcp140.dll",
            "rocm_kpack.dll",
            "vcruntime140.dll",
        ]
    finally:
        shutil.rmtree(wheel.stage)


def test_the_wheel_ships_the_third_party_licenses_and_claims_no_license_expression(make_wheel, tmp_path):
    wheel = _windows_wheel(make_wheel, ["gfx1201"])
    (wheel.package / "custom_kernels_gfx1201.dll").write_bytes(b"MZ")
    third_party = tmp_path / "third-party"
    third_party.mkdir()
    (third_party / "protobuf-LICENSE").write_text("BSD-3-Clause")
    (third_party / "libdwarf-COPYING").write_text("LGPL-2.1")
    hip_ep, llvm = tmp_path / "LICENSE", tmp_path / "LICENSE.TXT"
    hip_ep.write_text("MIT")
    llvm.write_text("Apache-2.0 WITH LLVM-exception")
    wheel.add_licenses(hip_ep, llvm, third_party)
    with zipfile.ZipFile(wheel.write(tmp_path / "dist")) as zf:
        [metadata] = [n for n in zf.namelist() if n.endswith("METADATA")]
        text = zf.read(metadata).decode()
        names = zf.namelist()
    for name in ("third-party/protobuf-LICENSE", "third-party/libdwarf-COPYING", "LICENSE", "LICENSE-LLVM.TXT"):
        assert f"License-File: {name}\n" in text
        assert any(n.endswith(f"licenses/{name}") for n in names)
    assert "License-Expression" not in text
    with zipfile.ZipFile(next((tmp_path / "dist").glob("*.whl"))) as zf:  # LF on every host, Windows included
        for name in zf.namelist():
            if name.endswith(("METADATA", "WHEEL", "RECORD", "__init__.py", "lm_eval_plugin.py")):
                assert b"\r" not in zf.read(name), name
