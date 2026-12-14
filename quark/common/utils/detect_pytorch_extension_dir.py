#!/usr/bin/env python3
#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
# Script to detect extension_subdir based on Python version and PyTorch GPU support
# Returns extension_subdir in the format: py<major><minor>_cu<cuda_major><cuda_minor> or py<major><minor>_cpu

import sys

import torch

from quark.common.utils.import_utils import is_package_lower_or_equal


def _version_key(version: str) -> str:
    """Strip a ``-<git sha>`` suffix and the dots, as torch >= 2.15 does for its build folder."""
    return version.split("-", maxsplit=1)[0].replace(".", "")


def detect_pytorch_extension_dir() -> str:
    """Detect PyTorch extension subdirectory based on Python version and GPU support.

    Mirrors the naming logic of ``torch.utils.cpp_extension._get_build_directory``.

    For torch <= 2.10: only CUDA is recognized, HIP falls back to CPU.
    For torch 2.11 - 2.14: HIP takes priority and uses ``rocm{hip_version_no_dots}``.
    For torch >= 2.15: HIP uses ``rocm{rocm_version}_hip{hip_version}`` (git sha
    suffixes stripped, dots removed), or ``rocm{hip_version}`` when
    ``torch.version.rocm`` is unset.

    Returns:
        Extension subdirectory string in format:
        - py<major><minor>_cu<cuda_major><cuda_minor> for CUDA
        - py<major><minor>_rocm<hip_version_no_dots> for HIP (torch 2.11 - 2.14)
        - py<major><minor>_rocm<rocm_version>_hip<hip_version> for HIP (torch >= 2.15)
        - py<major><minor>_cpu for CPU-only or HIP on torch <= 2.10

    Examples:
        >>> detect_pytorch_extension_dir()  # Python 3.11 with CUDA 12.1
        'py311_cu121'
        >>> detect_pytorch_extension_dir()  # Python 3.11 with HIP 6.3.0, torch 2.11 - 2.14
        'py311_rocm630'
        >>> detect_pytorch_extension_dir()  # Python 3.13 with ROCm 7.14.1 / HIP 7.14.60850, torch >= 2.15
        'py313_rocm7141_hip71460850'
        >>> detect_pytorch_extension_dir()  # Python 3.10 CPU-only
        'py310_cpu'
    """

    py_ver = sys.version_info
    py_str = f"{py_ver.major}{py_ver.minor}"

    cuda_ver = None
    if hasattr(torch.version, "cuda") and torch.version.cuda and torch.version.cuda != "":
        cuda_ver = torch.version.cuda

    hip_ver = None
    if hasattr(torch.version, "hip") and torch.version.hip and torch.version.hip != "":
        hip_ver = torch.version.hip

    old_torch = is_package_lower_or_equal("torch", "2.10.99")
    rocm_and_hip_key = not is_package_lower_or_equal("torch", "2.14.99")

    if old_torch:
        if cuda_ver is not None:
            parts = cuda_ver.split(".")
            if len(parts) >= 2:
                ext_subdir = f"py{py_str}_cu{parts[0]}{parts[1]}"
            else:
                ext_subdir = f"py{py_str}_cpu"
        else:
            ext_subdir = f"py{py_str}_cpu"
    else:
        if hip_ver is not None and rocm_and_hip_key:
            rocm_ver = getattr(torch.version, "rocm", None)
            if rocm_ver:
                ext_subdir = f"py{py_str}_rocm{_version_key(rocm_ver)}_hip{_version_key(hip_ver)}"
            else:
                ext_subdir = f"py{py_str}_rocm{_version_key(hip_ver)}"
        elif hip_ver is not None:
            ext_subdir = f"py{py_str}_rocm{hip_ver.replace('.', '')}"
        elif cuda_ver is not None:
            parts = cuda_ver.split(".")
            if len(parts) >= 2:
                ext_subdir = f"py{py_str}_cu{parts[0]}{parts[1]}"
            else:
                ext_subdir = f"py{py_str}_cpu"
        else:
            ext_subdir = f"py{py_str}_cpu"

    return ext_subdir


def main() -> None:
    """Main entry point when script is run directly."""
    ext_subdir = detect_pytorch_extension_dir()
    print(ext_subdir)


if __name__ == "__main__":
    main()
