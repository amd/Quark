#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""AccuracyGate: shared by the quantization gate and the GEAK kernel-patch
gate.

Design ref: IMPL_SPEC §4.7.

Every evaluation goes through the selected inference backend with the same
frozen EvalProfile. lm_eval's offline vLLM backend is the default; Atom
perfopt-only runs (--skip-quantization) query Atom's OpenAI-compatible server
so that validation exercises the patched Atom/AITER code.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from quark.experimental.torch.quant_perf.session.spec import AccuracyResult, Spec


def has_finite_measurements(*values: Any) -> bool:
    """Require actual numeric measurements; booleans and missing/nonfinite values are not scores."""
    return bool(values) and all(
        isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) for value in values
    )


class AccuracyGate:
    def __init__(self, spec: Spec):
        self.spec = spec
        # The baseline (source) gsm8k score, measured once per run and
        # reused by eval_quantized().
        self._source_cache: float | None = None
        self._baseline_artifact: str = ""
        self._artifact_attempts: dict[str, int] = {}
        self.baseline_diagnostics: dict[str, Any] = {}

    def _next_artifact_dir(self, role: str) -> Path:
        attempt = self._artifact_attempts.get(role, 0) + 1
        root = Path(self.spec.session_dir) / "evaluation" / role
        artifact_dir = root / f"attempt-{attempt}"
        while artifact_dir.exists():
            attempt += 1
            artifact_dir = root / f"attempt-{attempt}"
        self._artifact_attempts[role] = attempt
        return artifact_dir

    def reserve_artifact_dir(self, role: str) -> Path:
        """Reserve the next durable artifact path for an evaluation role."""
        return self._next_artifact_dir(role)

    def warm_baseline(
        self,
        *,
        output_dir: str | Path | None = None,
    ) -> None:
        """Measures the baseline (unquantized) model's GSM8K score offline.

        The result is cached for the lifetime of this AccuracyGate instance so
        it is only measured once per run regardless of how many times
        eval_quantized() is called.
        """
        if self._source_cache is not None:
            return
        from quark.experimental.torch.quant_perf.runtime.inference import get_backend

        output_dir = Path(output_dir) if output_dir is not None else self._next_artifact_dir("baseline")
        self._baseline_artifact = str(output_dir)
        score = get_backend(self.spec.framework).evaluate(
            self.spec,
            self.spec.base_model,
            output_dir=output_dir,
            request_cache_dir=Path(self.spec.session_dir) / "evaluation" / "requests",
        )
        if not has_finite_measurements(score):
            raise RuntimeError("baseline GSM8K score is not finite")
        self._source_cache = score

    def check_baseline_health(self) -> tuple[bool, str, float]:
        """Verify the framework can run the BASE (unquantized) model before any
        quantized measurement. Returns (healthy, diagnosis, baseline_gsm8k).

        Preparation and generation use the actual evaluation runtime. The
        score must clear spec.baseline_floor to reject silent failures, and is
        cached for the accuracy gap. floor<=0 disables the floor check.
        """
        try:
            self.warm_baseline()
        except Exception as e:  # a crash in the full eval is itself a framework failure
            return False, f"baseline GSM8K eval failed: {e}", 0.0
        if not has_finite_measurements(self._source_cache):
            return False, "baseline GSM8K score is not finite", 0.0
        base = self._source_cache or 0.0
        from .health import diagnose_baseline

        self.baseline_diagnostics = diagnose_baseline(base, self.spec.eval_profile, self._baseline_artifact)
        if self._baseline_artifact:
            import json

            Path(self._baseline_artifact).mkdir(parents=True, exist_ok=True)
            (Path(self._baseline_artifact) / "baseline_diagnosis.json").write_text(
                json.dumps(self.baseline_diagnostics, indent=2)
            )
        if self.baseline_diagnostics["faults"]:
            return False, "baseline evaluation fault: " + ", ".join(self.baseline_diagnostics["faults"]), base
        if base < self.spec.baseline_floor:
            return (
                False,
                f"baseline GSM8K {base:.4f} is below the health floor "
                f"{self.spec.baseline_floor:.4f}; insufficient reference for an accuracy comparison, "
                "without evidence of a runtime fault",
                base,
            )
        return True, "", base

    def eval_quantized(
        self,
        quant_ckpt_dir: str,
        *,
        gpu_memory_utilization: float | None = None,
        output_dir: str | Path | None = None,
    ) -> AccuracyResult:
        """Evaluates the quantized checkpoint offline and returns an
        AccuracyResult.  warm_baseline() is called automatically if it has
        not already been called. Repair and retry policy is owned by the
        Orchestrator; load/inference failures are surfaced unchanged.
        """
        if self._source_cache is None:
            self.warm_baseline()
        from quark.experimental.torch.quant_perf.runtime.inference import get_backend

        output_dir = Path(output_dir) if output_dir is not None else self._next_artifact_dir("quantized")
        score = get_backend(self.spec.framework).evaluate(
            self.spec,
            quant_ckpt_dir,
            gpu_memory_utilization=gpu_memory_utilization,
            output_dir=output_dir,
            request_cache_dir=Path(self.spec.session_dir) / "evaluation" / "requests",
        )

        source_score = self._source_cache
        if not has_finite_measurements(source_score, score):
            raise RuntimeError("baseline or quantized GSM8K score is not finite")
        assert source_score is not None
        gap = max(0.0, (source_score - score) / max(source_score, 1e-9))
        return AccuracyResult(
            gap=gap,
            source_gsm8k=source_score,
            quantized_gsm8k=score,
            passed=gap <= self.spec.accuracy_gap,
            artifacts={
                **({"baseline": self._baseline_artifact} if self._baseline_artifact else {}),
                "quantized": str(output_dir),
            },
        )
