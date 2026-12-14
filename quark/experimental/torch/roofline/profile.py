#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Validated measured execution costs for profile-guided roofline estimates.

The artifact contains one representative phase on one TP rank. Kernel work
is rank-local, and measured durations are totals over the recorded window.
Collection is deliberately separate from this module.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .estimator import RooflineScenario
from .operators import OpDtypeInfo

# GPU architecture modeled by each roofline hardware target.
_TARGET_ARCH = {"mi300x": "gfx942", "mi325x": "gfx942", "mi355x": "gfx950"}
# Accepted product names when the driver reports one (ROCm may report "").
# MI350X currently reuses this parameter model; performance equivalence is unverified.
_TARGET_PRODUCTS = {"mi300x": ("MI300X",), "mi325x": ("MI325X",), "mi355x": ("MI355X", "MI350X")}


def _positive(name: str, value: float, *, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        raise ValueError(f"{name} must be finite and {'non-negative' if allow_zero else 'positive'}: {value!r}")


def validate_profile_device(runtime: dict[str, Any], gpu_type: str) -> None:
    """Reject evidence measured on a GPU other than the roofline hardware target.

    Measured kernel times are scaled by ``gpu_type`` roofline ratios, so they
    must come from that GPU. The architecture is always checked; the product
    name is checked as well when the driver reports one.

    :param runtime: Runtime identity recorded at collection.
    :param gpu_type: Normalized roofline hardware target, e.g. ``mi355x``.
    """
    expected = _TARGET_ARCH.get(gpu_type)
    if expected is None:
        raise ValueError(f"No captured-device mapping for roofline hardware target {gpu_type!r}")
    arch = str(runtime.get("device_arch") or "").split(":")[0].lower()
    name = str(runtime.get("device_name") or "")
    if not arch:
        raise ValueError("Performance profile does not record its captured GPU architecture; recollect the baseline")
    product = re.search(r"MI\d{3}[A-Z]*", name.upper())
    if arch != expected or (product is not None and product.group() not in _TARGET_PRODUCTS[gpu_type]):
        captured = arch + (f" ({name})" if name else "")
        raise ValueError(
            f"Performance profile was captured on {captured}, which does not match roofline target "
            f"{gpu_type} ({expected}); collect the profile on the target GPU"
        )


def model_fingerprint(model_path: str) -> str:
    """Fingerprint a local checkpoint's identity without reading weight payloads.

    :param model_path: Local Hugging Face checkpoint directory.
    :return: Digest of configuration, index, and weight file size/mtime metadata.
    """
    root = Path(model_path).resolve()
    if not (root / "config.json").is_file():
        raise ValueError(f"Profile roofline requires a local checkpoint with config.json: {root}")
    digest = hashlib.sha256(str(root).encode())
    for path in sorted(root.iterdir()):
        if path.name == "config.json" or path.name.endswith(".index.json"):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
        elif path.suffix in (".safetensors", ".bin") and path.is_file():
            stat = path.stat()
            digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    return digest.hexdigest()


@dataclass(frozen=True)
class ProfileGemm:
    """One mapped GPU GEMM region, including its logical Quark targets.

    Work quantities and time use the same window, including call multiplicity.
    Fusion members must resolve to the same target precision. Non-GEMM kernels
    (including attention BMMs) remain in the profile's residual time.
    Candidate QConfig resolution determines whether a mapped region is actually
    quantized; excluded or native GEMMs retain their measured evidence here.
    """

    name: str
    module_names: tuple[str, ...]
    source_dtype: OpDtypeInfo
    measured_time_s: float
    flops: float
    weight_elements: float
    input_elements: float
    output_elements: float
    calls: int
    shape: tuple[int, int, int]
    source_kernel: str = ""
    module_type_names: tuple[str, ...] = ("torch.nn.modules.linear.Linear",)

    def __post_init__(self) -> None:
        if not self.name or not self.module_names or len(set(self.module_names)) != len(self.module_names):
            raise ValueError("Profile GEMM requires a name and unique module names")
        if any(not name for name in self.module_names):
            raise ValueError("Empty profile module name")
        if isinstance(self.calls, bool) or not isinstance(self.calls, int) or self.calls <= 0:
            raise ValueError("Profile GEMM calls must be a positive integer")
        if len(self.shape) != 3 or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in self.shape):
            raise ValueError("Profile GEMM shape must contain positive M, N, K")
        for key in ("measured_time_s", "flops", "weight_elements", "input_elements", "output_elements"):
            _positive(key, getattr(self, key))
        for key in ("weight_bpe", "input_bpe", "input_compute_bpe", "output_bpe", "weight_compute_bpe"):
            _positive(key, getattr(self.source_dtype, key))


@dataclass(frozen=True)
class PerformanceProfile:
    """Serializable baseline evidence for one phase and exact workload.

    :param scenario: Workload used by collection; no implicit batch sweep.
    :param total_time_s: Elapsed device timeline window, including idle gaps.
    :param token_count: Tokens processed in this same window.
    :param runtime: Effective framework/backend/parallel/graph identity.
    """

    scenario: RooflineScenario
    model_fingerprint: str
    runtime: dict[str, Any]
    phase: str
    total_time_s: float
    token_count: int
    gemms: tuple[ProfileGemm, ...]
    rank: int = 0
    trace_path: str = ""
    notes: tuple[str, ...] = ()
    schema_version: int = 1

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"Unsupported performance profile schema {self.schema_version}")
        if self.phase not in ("prefill", "decode"):
            raise ValueError("Profile phase must be prefill or decode")
        if not self.model_fingerprint or not self.runtime:
            raise ValueError("Profile requires checkpoint and runtime identity")
        _positive("total_time_s", self.total_time_s)
        if isinstance(self.token_count, bool) or not isinstance(self.token_count, int) or self.token_count <= 0:
            raise ValueError("Profile token_count must be a positive integer")
        if isinstance(self.rank, bool) or not isinstance(self.rank, int) or not 0 <= self.rank < self.scenario.num_gpus:
            raise ValueError("Invalid profile TP rank")
        if not self.gemms:
            raise ValueError("Profile contains no mapped GEMMs; cannot guide quantization search")
        if len({row.name for row in self.gemms}) != len(self.gemms):
            raise ValueError("Duplicate profile GEMM region")
        if self.gemm_time_s > self.total_time_s * (1 + 1e-9):
            raise ValueError("GEMM times exceed the measured window; overlapping or duplicate attribution")

    @property
    def gemm_time_s(self) -> float:
        return sum(row.measured_time_s for row in self.gemms)

    @property
    def fixed_time_s(self) -> float:
        return max(0.0, self.total_time_s - self.gemm_time_s)

    @property
    def artifact_id(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True, allow_nan=False).encode()).hexdigest()

    def save(self, path: str | Path) -> None:
        """Save evidence with an integrity digest.

        :param path: Destination JSON file.
        """
        Path(path).write_text(json.dumps({"artifact_id": self.artifact_id, **asdict(self)}, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> PerformanceProfile:
        """Load and validate an artifact, rejecting changed evidence.

        :param path: Previously saved performance profile JSON.
        :return: Validated profile.
        """
        data = json.loads(Path(path).read_text())
        digest = data.pop("artifact_id")
        data["scenario"] = RooflineScenario(**data["scenario"])
        data["notes"] = tuple(data["notes"])
        rows = []
        for row in data["gemms"]:
            row["source_dtype"] = OpDtypeInfo(**row["source_dtype"])
            for key in ("module_names", "module_type_names", "shape"):
                row[key] = tuple(row[key])
            rows.append(ProfileGemm(**row))
        data["gemms"] = tuple(rows)
        result = cls(**data)
        if result.artifact_id != digest:
            raise ValueError("Performance profile integrity mismatch")
        return result

    def validate_compatibility(
        self, model_path: str, scenario: RooflineScenario, *, runtime: dict[str, Any] | None = None
    ) -> None:
        """Reject reuse for another checkpoint, workload, runtime or GPU.

        :param model_path: Checkpoint that will be searched.
        :param scenario: Requested prediction workload.
        :param runtime: Expected deployment runtime, required by search reuse.
        """
        if model_fingerprint(model_path) != self.model_fingerprint:
            raise ValueError("Performance profile belongs to a different or changed checkpoint")
        if scenario != self.scenario:
            raise ValueError("Performance profile workload mismatch; collect a matching profile")
        if runtime is not None:

            def execution_settings(value: dict[str, Any]) -> dict[str, Any]:
                value = dict(value)
                if isinstance(value.get("environment"), dict):
                    # Managed search preparation injects this startup timeout;
                    # completed-search export retries do not. It cannot change
                    # the sampled decode execution. Keep it in saved evidence,
                    # but exclude it from compatibility on both sides.
                    value["environment"] = {
                        key: item for key, item in value["environment"].items() if key != "VLLM_ENGINE_READY_TIMEOUT_S"
                    }
                return value

            expected, captured = execution_settings(runtime), execution_settings(self.runtime)
            if expected != captured:
                changed = sorted(
                    key for key in expected.keys() | captured.keys() if expected.get(key) != captured.get(key)
                )
                if "environment" in changed:
                    left, right = expected.get("environment", {}), captured.get("environment", {})
                    if isinstance(left, dict) and isinstance(right, dict):
                        changed += [
                            f"environment.{key}"
                            for key in sorted(left.keys() | right.keys())
                            if left.get(key) != right.get(key)
                        ]
                raise ValueError(
                    "Performance profile runtime mismatch in "
                    + ", ".join(changed)
                    + "; collect matching framework/backend evidence"
                )
        validate_profile_device(self.runtime, scenario.gpu_type)
