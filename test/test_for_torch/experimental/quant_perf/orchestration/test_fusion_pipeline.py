#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit regressions for authoritative fusion routing and saved continuation."""

from dataclasses import asdict
from unittest.mock import MagicMock

import pytest

from quark.experimental.torch.quant_perf.orchestration.orchestrator import Orchestrator
from quark.experimental.torch.quant_perf.perfopt import fusion
from quark.experimental.torch.quant_perf.session.spec import Checkpoint, PerfResult, Spec, StageError


def make_spec(tmp_path, **kwargs):
    (tmp_path / "model").mkdir(exist_ok=True)
    return Spec(
        model_dir=str(tmp_path / "model"),
        base_model=str(tmp_path / "model"),
        framework="vllm",
        gpu_type="mi350x",
        gpu_arch="MI350X",
        isl=1024,
        osl=1024,
        quant_strategy=None,
        session_dir=str(tmp_path / "session"),
        target_gain=1.2,
        **kwargs,
    )


@pytest.mark.parametrize("retained_gain,reconciled_gain", [(1.1, None), (1.2, None), (1.1, 1.5), (1.5, 1.1)])
@pytest.mark.parametrize("enabled", [False, True])
def test_fusion_uses_the_authoritative_retention_or_reconciliation_gain(
    tmp_path, monkeypatch, retained_gain, reconciled_gain, enabled
):
    spec = make_spec(tmp_path, kernel_fusion=enabled)
    ckpt = Checkpoint.fresh(spec)
    orchestrator = Orchestrator(perfopt=MagicMock())
    orchestrator.landing_stage = MagicMock()
    orchestrator.landing_stage.load_model_with_repair.return_value.port = 12345
    orchestrator._cleanup_framework_repo = MagicMock()
    orchestrator.perfopt.generate_optimization_candidates.return_value = PerfResult([], 1.1)
    retention = MagicMock()
    retention.validate_and_retain_candidates.return_value = ([], [], retained_gain, 0.0)
    orchestrator.candidate_retention_service = retention
    gain = retained_gain if reconciled_gain is None else reconciled_gain
    if reconciled_gain is not None:
        ckpt.state["retention_stack"] = [{"active": True}]
        retention.reconcile_final_stack.return_value = (reconciled_gain, 0.0)
    runner = MagicMock(return_value=(gain, 0.0))
    binding = MagicMock(return_value="qualified baseline")
    monkeypatch.setattr(fusion, "run_kernel_fusion", runner)
    monkeypatch.setattr(fusion.FusionStage, "current_recovery_binding", binding)
    perf, _, actual_gain, _ = orchestrator._run_perfopt_and_validate_candidates(
        spec, ckpt, MagicMock(), spec.model_dir, 1.1
    )
    assert actual_gain == perf.gain == gain
    if not enabled or gain >= spec.target_gain:
        runner.assert_not_called()
        binding.assert_not_called()
        assert ckpt.state["kernel_fusion"]["status"] == ("skipped" if enabled else "disabled")
        assert ("--kernel-fusion" in ckpt.state["kernel_fusion"]["reason"]) is not enabled
        assert not ckpt.state.get("fusion_pipeline_context")
    else:
        runner.assert_called_once()
        binding.assert_called_once()
        assert ckpt.state["fusion_pipeline_context"]["gain"] == gain


@pytest.mark.parametrize("drift", [False, True])
def test_saved_fusion_continues_above_target_and_rejects_binding_drift(tmp_path, monkeypatch, drift):
    spec = make_spec(tmp_path, kernel_fusion=True)
    ckpt = Checkpoint.fresh(spec)
    ckpt.state.update(
        kernel_fusion={"status": "awaiting_repair"},
        fusion_pipeline_context={
            "quant_ckpt_dir": spec.model_dir,
            "quant_gain": 1.1,
            "gain": 1.3,
            "gap": 0.0,
            "perf": asdict(PerfResult(["retained.diff"], 1.3)),
            "binding": "qualified baseline",
        },
    )
    monkeypatch.setattr(
        fusion.FusionStage, "current_recovery_binding", lambda self: "changed" if drift else "qualified baseline"
    )
    runner = MagicMock(return_value=(1.3, 0.0))
    monkeypatch.setattr(fusion, "run_kernel_fusion", runner)
    orchestrator = Orchestrator()
    orchestrator._finish_optimized_pipeline = MagicMock()
    assert orchestrator._fusion_continuation_pending(ckpt)
    if drift:
        with pytest.raises(StageError, match="changed"):
            orchestrator._resume_fusion_pipeline(spec, ckpt)
        runner.assert_not_called()
    else:
        result = orchestrator._resume_fusion_pipeline(spec, ckpt)
        assert result is orchestrator._finish_optimized_pipeline.return_value
        runner.assert_called_once()
        assert runner.call_args.args[3].patches == ["retained.diff"]
        assert runner.call_args.args[4] == 1.3
