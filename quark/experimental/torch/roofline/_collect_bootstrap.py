#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Standalone collector bootstrap; execute by file path, never with ``-m``.

Some ROCm vLLM builds must promote libtorch symbols before torch is imported
for rocprofiler-sdk to intercept GPU queues. The import must also execute on
multiprocessing spawn reentry, before deserializing the worker target.
"""

import sys
from pathlib import Path

# Remove the script directory before importing dependencies: its profile.py
# would otherwise shadow Python's stdlib profile module (used by cProfile).
_script_directory = Path(__file__).resolve().parent
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != _script_directory]
# Use the same Quark source in the parent and spawn children, including when
# launched from a checkout without PYTHONPATH or an editable installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

import vllm  # noqa: E402, F401 -- initialize before Quark/torch, including in spawned children.

if __name__ == "__main__":
    from quark.experimental.torch.roofline.collect import main

    main(bootstrapped=True)
