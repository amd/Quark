#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Framework boundary for execution after mixed-precision search.

Adapters own native argument interpretation and execution. Search retains its
independent vLLM runtime; selecting an inference backend does not select search.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from pathlib import Path

    from quark.experimental.torch.quant_perf.evaluation.throughput import ThroughputMeasurement
    from quark.experimental.torch.quant_perf.repair.types import RepairRequest, VerificationResult
    from quark.experimental.torch.quant_perf.session.spec import ServerHandle, Spec


class InferenceBackend(Protocol):
    engines: dict[str, str]

    def execution_engines(self, spec: Spec) -> dict[str, str]: ...
    def prepare(self, spec: Spec) -> None: ...
    def resources(self, spec: Spec) -> dict[str, int | float]: ...
    def describe(self, spec: Spec) -> dict[str, Any]: ...
    def fingerprint(self, spec: Spec, model_dir: str, env: dict[str, str]) -> dict[str, Any]: ...
    def shape_trace_spec(self, spec: Spec) -> Spec | None: ...
    def evaluate(self, spec: Spec, model_dir: str, **options: Any) -> float: ...
    def measure(self, spec: Spec, model_dir: str, **options: Any) -> ThroughputMeasurement: ...
    def benchmark(self, spec: Spec, model_dir: str, **options: Any) -> float: ...
    def profile(self, spec: Spec, model_dir: str, profiler_dir: str, **options: Any) -> Path: ...
    def serve(self, model_dir: str, spec: Spec, **options: Any) -> ServerHandle: ...
    def verification_options(self, spec: Spec) -> dict[str, Any]: ...
    def evaluate_repair(self, request: RepairRequest, *, runtime_env: dict[str, str]) -> float: ...
    def verify_repair(
        self,
        request: RepairRequest,
        *,
        runtime_env: dict[str, str],
        timeout_s: int,
        diagnostic_dir: Path | None,
    ) -> VerificationResult: ...
    def reproduction(self, spec: Spec, model_dir: str, **options: Any) -> dict[str, str]: ...


def get_backend(framework: str) -> InferenceBackend:
    """Import only the selected adapter; unsupported engines never fall back."""
    if framework == "vllm":
        from quark.experimental.torch.quant_perf.landing.vllm_adapter import VllmBackend

        return VllmBackend()
    if framework == "atom":
        from quark.experimental.torch.quant_perf.landing.atom_adapter import AtomBackend

        return AtomBackend()
    raise ValueError(f"Inference framework {framework!r} is not implemented")
