#
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Host-RSS behavior of QAD Block-AP activation caches.

QwQ-32B Block-AP holds ~20 MiB CPU tensors. With glibc's default dynamic mmap
threshold, freed tensors can stay resident on the heap, so RSS stays high after
they are released. ``pin_glibc_mmap_threshold`` disables that growth, so each
tensor is its own mapping and freeing it returns the memory to the OS.

The checks run in a subprocess so the allocator state is fresh. They assert
only that freeing pinned-allocated tensors drops RSS by most of their size. They
do not assert anything about the unpinned case, which depends on allocator
history and was flaky in CI.
"""

import os
import subprocess
import sys
import textwrap

import pytest

_QAD = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../examples/torch/language_modeling/llm_qad"))

_PROBE = textwrap.dedent(
    """
    import gc

    import torch

    from host_memory import host_rss_gb, pin_glibc_mmap_threshold, release_host_memory

    assert pin_glibc_mmap_threshold()

    def activation():
        # Same shape Block-AP caches: [1, 2048, 5120] bf16, ~20 MiB.
        tensor = torch.empty(1, 2048, 5120, dtype=torch.bfloat16)
        tensor.fill_(1)
        return tensor

    # Warm the allocator once so the baseline is not skewed by first-use growth.
    warm = activation()
    del warm
    gc.collect()

    baseline = host_rss_gb()
    tensors = [activation() for _ in range(16)]  # ~320 MiB
    peak = host_rss_gb()
    assert baseline is not None and peak is not None
    assert peak - baseline > 0.2, (baseline, peak)

    del tensors
    gc.collect()
    after_free = host_rss_gb()
    assert after_free is not None
    assert peak - after_free > 0.2, (peak, after_free)

    release_host_memory()
    print(f"ok baseline={baseline:.2f} peak={peak:.2f} after_free={after_free:.2f}")
    """
)


def test_pinned_activation_memory_is_returned_to_os():
    if sys.platform != "linux":
        pytest.skip("glibc host-RSS behavior is Linux-specific")
    env = os.environ.copy()
    env["PYTHONPATH"] = _QAD + os.pathsep + env.get("PYTHONPATH", "")
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
