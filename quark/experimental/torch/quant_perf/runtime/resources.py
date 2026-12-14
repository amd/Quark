#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Single-node parallel resources and physical ROCm device allocation."""

from __future__ import annotations

from typing import Any


def parallel_resources(options: dict[str, Any]) -> dict[str, int]:
    sizes = {
        f"{kind}_parallel_size": int(options.get(f"{kind}_parallel_size", 1)) for kind in ("tensor", "pipeline", "data")
    }
    if min(sizes.values()) < 1:
        raise ValueError("parallel sizes must be positive")
    dp = sizes["data_parallel_size"]
    if (
        options.get("data_parallel_size_local") not in (None, dp)
        or options.get("data_parallel_rank") is not None
        or options.get("data_parallel_start_rank", 0) != 0
        or options.get("nnodes", 1) != 1
        or options.get("node_rank", 0) != 0
        or options.get("prefill_context_parallel_size", 1) != 1
        or options.get("data_parallel_external_lb", False)
        or options.get("data_parallel_hybrid_lb", False)
    ):
        raise ValueError("Quant-Perf requires all TP/PP/DP ranks on one node and prefill_context_parallel_size=1")
    model_parallel_size = sizes["tensor_parallel_size"] * sizes["pipeline_parallel_size"]
    return {**sizes, "model_parallel_size": model_parallel_size, "local_gpu_count": model_parallel_size * dp}


def single_engine_resources(options: dict[str, Any]) -> dict[str, int]:
    resources = parallel_resources(options)
    if resources["data_parallel_size"] != 1:
        raise ValueError(
            "Quant-Perf offline execution requires data_parallel_size=1; native serving DP and "
            "lm-eval Ray DP require different process and preparation coordination"
        )
    return resources


def configure_gpu_visibility(env: dict[str, str], gpu_id: int, gpu_count: int) -> None:
    """Narrow an allocation to physical IDs without applying HIP masks twice.

    HIP/CUDA masks index the ROCR allocation when one is present. Fold them
    into the physical allocation before vLLM assigns its own worker masks.
    An explicit ROCR allocation supplies device order starting at ``gpu_id``;
    without one, select consecutive physical indices. UUID allocations cannot
    be matched to physical indices here.
    """
    if gpu_id < 0 or gpu_count < 1:
        raise ValueError("GPU start index must be nonnegative and GPU count must be positive")
    selected = [str(index) for index in range(gpu_id, gpu_id + gpu_count)]
    rocr = env.get("ROCR_VISIBLE_DEVICES")
    physical = [item.strip() for item in rocr.split(",")] if rocr is not None else None
    if physical is not None:
        if not all(item.isdecimal() for item in physical) or len(set(physical)) != len(physical):
            raise ValueError("ROCR_VISIBLE_DEVICES must contain distinct physical GPU indices")
        if str(gpu_id) not in physical:
            raise ValueError(f"requested GPU devices {','.join(selected)} are outside the visible device allocation")
        start = physical.index(str(gpu_id))
        selected = physical[start : start + gpu_count]
        if len(selected) != gpu_count:
            raise ValueError("requested GPU devices are outside the visible device allocation")
    allocations = [physical] if physical is not None else []
    for key in ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        if key not in env:
            continue
        indices = [item.strip() for item in env[key].split(",")]
        if not all(i.isdecimal() for i in indices):
            raise ValueError(f"cannot map {key} to physical GPU devices")
        if physical is not None:
            if any(int(i) >= len(physical) for i in indices):
                raise ValueError(f"{key} indexes outside the ROCR device allocation")
            indices = [physical[int(i)] for i in indices]
        allocations.append(indices)
    if any(not set(selected).issubset(allocation) for allocation in allocations):
        raise ValueError(f"requested GPU devices {','.join(selected)} are outside the visible device allocation")
    env["ROCR_VISIBLE_DEVICES"] = ",".join(selected)
    env.pop("HIP_VISIBLE_DEVICES", None)
    env.pop("CUDA_VISIBLE_DEVICES", None)
