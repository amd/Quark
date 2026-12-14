#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Collect loaded-worker source provenance outside measured GPU work."""

from __future__ import annotations

import hashlib
import inspect
import marshal
import os
import sys
from pathlib import Path
from typing import Any


def fusion_profile_window(output_length: int) -> tuple[int, int]:
    """Fit a steady decode window inside the declared workload, excluding its tail."""
    if output_length < 3:
        raise ValueError("fusion profiling requires at least three output tokens for a decode window")
    delay = min(128, max(1, output_length // 4))
    return delay, min(32, output_length - delay - 1)


class FusionSourceWorkerExtension:
    """A named vLLM worker RPC, avoiding serialized executable callables."""

    device: Any  # Supplied by the concrete vLLM worker in the extension MRO.

    def quant_perf_source_receipt(self, expected: dict[str, str]) -> dict[str, Any]:
        files = []
        for filename, digest in expected.items():
            path = Path(filename).resolve()
            loaded = [
                name
                for name, module in list(sys.modules.items())
                if getattr(module, "__file__", None) and Path(module.__file__).resolve() == path
            ]
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
            if not loaded or actual != digest:
                raise ValueError(f"worker source mismatch or unloaded production module: {path}")
            files.append({"path": str(path), "sha256": actual, "modules": sorted(loaded)})
        torch: Any = sys.modules["torch"]
        device = self.device
        properties = torch.cuda.get_device_properties(device)
        root = Path(next(path for path in expected if path.endswith("vllm/__init__.py"))).parent.parent
        loaded_python = []
        entries = []
        for name, module in list(sys.modules.items()):
            loaded_filename = getattr(module, "__file__", None)
            if not name.startswith("vllm") or not loaded_filename or Path(loaded_filename).suffix != ".py":
                continue
            path = Path(loaded_filename).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"worker loaded a Python source outside the managed vLLM root: {path}")
            loaded_python.append(
                {"module": name, "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            )
            for value in vars(module).values():
                if inspect.isclass(value) and value.__module__ == name:
                    for method in ("forward", "forward_hip", "apply_weights", "apply_scaled_mm"):
                        function = inspect.unwrap(vars(value).get(method))
                        code = getattr(function, "__code__", None)
                        if code is not None:
                            entries.append(
                                {
                                    "class": name + "." + value.__qualname__,
                                    "method": method,
                                    "code_filename": code.co_filename,
                                    "code_sha256": hashlib.sha256(marshal.dumps(code)).hexdigest(),
                                }
                            )
        return {
            "pid": os.getpid(),
            "start_ticks": Path("/proc/self/stat").read_text().rsplit(")", 1)[1].split()[19],
            "device": str(device),
            "gpu_name": properties.name,
            "gpu_arch": getattr(properties, "gcnArchName", None),
            "pci_bus_id": str(getattr(properties, "pci_bus_id", "")),
            "uuid": str(getattr(properties, "uuid", "")),
            "rocr_visible_devices": os.environ.get("ROCR_VISIBLE_DEVICES"),
            "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "rank": getattr(self, "rank", 0),
            "local_rank": getattr(self, "local_rank", 0),
            "tensor_parallel_size": getattr(getattr(self, "parallel_config", None), "tensor_parallel_size", 1),
            "worker_type": type(self).__module__ + "." + type(self).__qualname__,
            "files": files,
            "loaded_python": loaded_python,
            "production_entries": entries,
        }
