# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Return Block-AP's freed host allocations to the OS before E2E workers fork.

QwQ-32B Block-AP keeps several lists of ``[1, seq, hidden]`` bf16 activations.
At seq 2048 and hidden 5120 each tensor is ~20 MiB. glibc's default mmap
threshold is 128 KiB, so those tensors are mapped. The first time one is
freed, glibc raises the threshold (up to 32 MiB) and later ~20 MiB tensors
are served from the malloc heap. ``free()`` does not return heap pages, so
the process RSS stays at the Block-AP high-water mark after the Python
references are gone.

E2E then forks DataLoader workers. The workers inherit that resident heap and
copy-on-write it as they allocate, which is what pushes the host into the
OOM killer. Pinning the threshold disables the dynamic raise, and
``malloc_trim(0)`` returns whatever already landed on the heap.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import gc

# glibc mallopt parameter. Setting it (to any value) also sets
# ``no_dyn_threshold``, which is the actual fix: the default 128 KiB threshold
# is already below a Block-AP activation, but it does not stay there.
_M_MMAP_THRESHOLD = -3

_LIBC: ctypes.CDLL | None = None
_LIBC_TRIED = False


def _libc() -> ctypes.CDLL | None:
    global _LIBC, _LIBC_TRIED
    if _LIBC_TRIED:
        return _LIBC
    _LIBC_TRIED = True
    name = ctypes.util.find_library("c") or "libc.so.6"
    try:
        lib = ctypes.CDLL(name)
    except OSError:
        return None
    if hasattr(lib, "mallopt"):
        lib.mallopt.argtypes = [ctypes.c_int, ctypes.c_int]
        lib.mallopt.restype = ctypes.c_int
    if hasattr(lib, "malloc_trim"):
        lib.malloc_trim.argtypes = [ctypes.c_size_t]
        lib.malloc_trim.restype = ctypes.c_int
    _LIBC = lib
    return lib


def pin_glibc_mmap_threshold(threshold_bytes: int = 128 * 1024) -> bool:
    """Freeze glibc's mmap threshold so mid-size tensors stay off the heap.

    ``threshold_bytes`` should stay at glibc's default (128 KiB). The call
    matters because it disables dynamic growth of the threshold, not because
    of the particular value. Returns False when ``mallopt`` is unavailable.
    """
    libc = _libc()
    if libc is None or not hasattr(libc, "mallopt"):
        return False
    return libc.mallopt(_M_MMAP_THRESHOLD, int(threshold_bytes)) == 1


def release_host_memory() -> None:
    """Drop cyclic garbage and ask glibc to return free heap pages to the OS."""
    gc.collect()
    _empty_cuda_cache()
    libc = _libc()
    if libc is not None and hasattr(libc, "malloc_trim"):
        libc.malloc_trim(0)


def host_rss_gb() -> float | None:
    """Resident set size of this process, in GiB, from ``/proc/self/status``."""
    try:
        with open("/proc/self/status", encoding="utf-8") as status:
            for line in status:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024 * 1024)
    except OSError:
        return None
    return None


def _empty_cuda_cache() -> None:
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
