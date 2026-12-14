#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Landing: dispatch to the selected framework adapter.

Repair policy belongs to the Orchestrator/RepairService boundary; this module
only attempts the requested load and surfaces a StageError on failure.
"""

from __future__ import annotations

from quark.experimental.torch.quant_perf.session.spec import ServerHandle, Spec, StageError


def _serve(quant_ckpt_dir: str, spec: Spec, profiler_dir: str | None = None) -> ServerHandle:
    from quark.experimental.torch.quant_perf.runtime.inference import get_backend

    if spec.framework not in {"atom", "vllm"}:
        raise StageError("land", f"framework {spec.framework!r} is not implemented")
    return get_backend(spec.framework).serve(quant_ckpt_dir, spec, profiler_dir=profiler_dir)


def load(quant_ckpt_dir: str, spec: Spec, profiler_dir: str | None = None) -> ServerHandle:
    """Load the model once; callers own repair and retry decisions."""
    return _serve(quant_ckpt_dir, spec, profiler_dir=profiler_dir)
