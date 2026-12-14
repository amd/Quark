# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Support policy must constrain execution, not just reporting."""

import json
from unittest.mock import MagicMock, patch

import pytest
from test_for_torch.experimental.quant_perf.testing import init_git_repo, run_git
from test_for_torch.experimental.quant_perf.testing import make_spec as request

from quark.experimental.torch.quant_perf import cli
from quark.experimental.torch.quant_perf.orchestration.orchestrator import Orchestrator
from quark.experimental.torch.quant_perf.session.spec import Checkpoint, Spec


@pytest.mark.parametrize("day0,mode", [(False, "auto"), (True, "auto"), (True, "readonly")])
def test_transformers_structure_repair_requires_day0_and_writable_sources(tmp_path, day0, mode):
    from quark.experimental.torch.quant_perf.pipeline.model_support import ModelSupportStage

    spec = request(
        tmp_path, day0_support=day0, fix_base_framework=not day0, workspace_source=mode, framework_repo="/fw"
    )
    spec.runtime.package_worktrees = {"transformers": "/tf"}
    service = MagicMock()
    service.repair.return_value.status = "fixed"
    error = 'File "/tf/transformers/configuration_utils.py", line 1\nValueError: invalid rope parameters'
    accepted = ModelSupportStage(service).repair(spec, Checkpoint.fresh(spec), error, stage="structure")
    assert accepted is (day0 and mode != "readonly")
    if accepted:
        repair = service.repair.call_args.args[0]
        assert repair.target_role == "transformers"
        assert repair.verifier_profile == "structure"
        assert repair.immutable_constraints["validate_search_bindings"] is False
    else:
        service.repair.assert_not_called()


@pytest.mark.parametrize("baseline_fault", [False, True])
def test_source_runtime_repair_checks_search_bindings_except_for_baseline_accuracy(tmp_path, baseline_fault):
    from quark.experimental.torch.quant_perf.pipeline.model_support import ModelSupportStage

    spec = request(tmp_path, day0_support=True, framework_repo="/fw")
    ckpt = Checkpoint.fresh(spec)
    error = 'File "/fw/vllm/model_executor/models/custom.py", line 1\nRuntimeError: unsupported model'
    if baseline_fault:
        ckpt.state["baseline_measurements"] = [{"score": 0.0, "diagnostics": {"faults": ["empty answer"]}}]
        error = "baseline evaluation fault: empty answer"
    service = MagicMock()
    service.repair.return_value.status = "fixed"

    assert ModelSupportStage(service).repair(spec, ckpt, error)
    repair = service.repair.call_args.args[0]
    assert repair.quant_ckpt_dir == spec.base_model
    assert repair.immutable_constraints["validate_search_bindings"] is not baseline_fault


def test_source_dependency_verification_checks_search_bindings(tmp_path):
    spec = request(tmp_path, day0_support=True)
    orchestrator = Orchestrator()
    orchestrator.model_support_stage.recover = MagicMock(return_value=None)

    def restore(selected, ckpt, error, *, verify, consumer):
        verify(selected, consumer)
        return None

    orchestrator.model_support_stage.restore_dependencies = restore
    backend = MagicMock()
    backend.verify_repair.return_value.passed = True
    with patch("quark.experimental.torch.quant_perf.runtime.inference.get_backend", return_value=backend):
        assert orchestrator._resolve_model_support(spec, Checkpoint.fresh(spec), "missing dependency") is None
    repair = backend.verify_repair.call_args.args[0]
    assert repair.quant_ckpt_dir == spec.base_model
    assert repair.immutable_constraints["validate_search_bindings"] is True


@pytest.mark.parametrize("native,accepted", [(True, True), (False, False), (False, True)])
@pytest.mark.parametrize("day0,repair", [(False, True), (True, False)])
def test_dependency_restoration_verifies_selected_runtime(tmp_path, monkeypatch, native, accepted, day0, repair):
    from quark.experimental.torch.quant_perf.pipeline.model_support import ModelSupportStage
    from quark.experimental.torch.quant_perf.runtime import compatibility

    if not native:
        (tmp_path / "README.md").write_text("pip install xlstm==2.0.4\n")
    spec = request(
        tmp_path, day0_support=day0, fix_base_framework=repair, model_dir=str(tmp_path), base_model=str(tmp_path)
    )
    ckpt = Checkpoint.fresh(spec)

    def probe(*args, **kwargs):
        if kwargs.get("purpose") == "dependency_diagnostics":
            return {"requirements": ["torchvision==0.26.0"], "native_packages": ["torchvision"]}
        return {"packages": {"transformers": {"version": "5.13.1"}}, "accelerator": {"rocm": "7.2"}}

    monkeypatch.setattr(compatibility, "probe_runtime", probe)
    wheel = "torchvision @ https://download.pytorch.org/rocm-wheel.whl"
    monkeypatch.setattr(compatibility, "_torch_requirement", lambda *a, **k: wheel)
    install = MagicMock(return_value=({"python_exe": "/restored/python", "env": {}, "replaced_packages": []}, {}))
    monkeypatch.setattr(compatibility, "_install_candidate", install)
    verified = []

    def verify(selected, consumer):
        verified.append((selected.runtime_python, consumer))
        if not accepted:
            raise ValueError("still fails")

    consumer = "vllm" if native else "transformers"
    error = (
        RuntimeError("operator torchvision::nms does not exist")
        if native
        else ModuleNotFoundError("No module named 'xlstm'", name="xlstm")
    )
    candidate = ModelSupportStage(MagicMock()).restore_dependencies(spec, ckpt, error, consumer=consumer, verify=verify)
    assert bool(candidate) is accepted
    assert verified == [("/restored/python", consumer)]
    assert spec.runtime_python == ""
    assert install.call_args.kwargs["additional_requirements"] == ["torchvision==0.26.0" if native else "xlstm==2.0.4"]
    assert install.call_args.kwargs.get("reinstall_requirements", []) == ([wheel] if native else [])
    assert ckpt.state["dependency_recovery"][0]["status"] == ("accepted" if accepted else "rejected")


def test_new_request_defaults_to_no_day0(tmp_path):
    assert request(tmp_path).to_dict().get("day0_support") is False
    assert request(tmp_path).baseline_repair_enabled is False


def test_cli_exposes_explicit_support_policy():
    parser = cli.build_parser()
    options = {option for action in parser._actions for option in action.option_strings}
    assert {"--day0-support", "--no-day0-support"} <= options


@pytest.mark.parametrize("explicit_repair", [False, True])
def test_day0_repair_authorization_survives_resume(tmp_path, explicit_repair):
    parser = cli.build_parser()
    options = ["--model", "original", "--session-dir", str(tmp_path), "--day0-support"]
    if explicit_repair:
        options.append("--fix-base-framework")
    spec = cli.build_spec(parser.parse_args(options))
    Checkpoint.fresh(spec).save()
    restored = Spec.from_dict(spec.to_dict())
    assert restored.baseline_repair_enabled is True
    assert restored.fix_base_framework is explicit_repair
    options[options.index("--day0-support")] = "--no-day0-support"
    resumed = cli._restore_compatibility_request(parser, options, cli.build_spec(parser.parse_args(options)))
    assert resumed.baseline_repair_enabled is explicit_repair


def test_schema_migrates_without_inventing_authorization(tmp_path):
    state = Checkpoint.fresh(request(tmp_path)).state
    state["schema_version"] = 10
    state["run_spec"] = request(tmp_path).to_dict()
    state["run_spec"].pop("day0_support", None)
    state["day0"].update(
        preparation={"sha256": "facts"}, artifacts=[{"role": "temporary_start"}], request={"model_dir": "original"}
    )
    (tmp_path / "state.json").write_text(json.dumps(state))
    loaded = Checkpoint.load(tmp_path).state
    assert loaded["schema_version"] == 12
    assert loaded["run_spec"]["day0_support"] is False
    assert loaded["mix_precision_search"]["preparation"] == {"sha256": "facts"}
    assert loaded["quantization_artifacts"] == [{"role": "temporary_start"}]
    assert not {"request", "preparation", "artifacts"} & loaded["day0"].keys()


def test_ordinary_failure_does_not_create_unscored_export(tmp_path):
    spec = request(tmp_path)
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["day0"]["preparation"] = {"sha256": "facts"}
    with patch("quark.experimental.torch.quant_perf.orchestration.orchestrator.export_temporary_start") as export:
        Orchestrator()._save_independent_artifact(spec, ckpt)
    export.assert_not_called()


def test_day0_does_not_export_after_invalid_input(tmp_path):
    spec = request(tmp_path, day0_support=True)
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["last_execution_failure"] = {"code": "invalid_search_configuration"}
    with patch("quark.experimental.torch.quant_perf.orchestration.orchestrator.export_temporary_start") as export:
        Orchestrator()._save_independent_artifact(spec, ckpt)
    export.assert_not_called()


@pytest.mark.parametrize("has_baseline", [False, True])
def test_independent_export_records_real_validation_and_preserves_failure(tmp_path, has_baseline):
    from quark.experimental.torch.quant_perf.session.spec import AccuracyResult

    spec = request(tmp_path, day0_support=True)
    ckpt = Checkpoint.fresh(spec)
    ckpt.state.update(stage="failed", terminal_result={"code": "primary_failure"}, baseline_gsm8k=0.8)

    def export(*args):
        ckpt.state["quantization_artifacts"] = [{"path": "/export", "validation": {"status": "success"}}]
        return "/export"

    orchestrator = Orchestrator()
    orchestrator._framework_commit = lambda spec: "head"
    orchestrator.baseline_health_stage.can_reuse_baseline = lambda *args: has_baseline
    orchestrator.accuracy_stage.evaluate_quantized_checkpoint = MagicMock(
        return_value=AccuracyResult(gap=0.01, source_gsm8k=0.8, quantized_gsm8k=0.792, passed=True)
    )
    backend = MagicMock()
    backend.verify_repair.return_value.passed = True
    backend.verify_repair.return_value.failure = ""
    with (
        patch(
            "quark.experimental.torch.quant_perf.orchestration.orchestrator.export_temporary_start", side_effect=export
        ),
        patch("quark.experimental.torch.quant_perf.runtime.recovery.build_runtime_fingerprint", return_value="runtime"),
        patch(
            "quark.experimental.torch.quant_perf.orchestration.orchestrator.build_runtime_fingerprint",
            return_value="runtime",
        ),
        patch("quark.experimental.torch.quant_perf.runtime.inference.get_backend", return_value=backend),
    ):
        orchestrator._save_independent_artifact(spec, ckpt)
    artifact = ckpt.state["quantization_artifacts"][0]
    assert artifact["load_validation"]["status"] == "passed"
    assert artifact["accuracy_validation"]["status"] == ("passed" if has_baseline else "skipped")
    assert ckpt.state["stage"] == "failed" and ckpt.state["terminal_result"] == {"code": "primary_failure"}
    assert orchestrator.accuracy_stage.evaluate_quantized_checkpoint.call_count == int(has_baseline)
    if not has_baseline:
        repair = backend.verify_repair.call_args.args[0]
        assert repair.quant_ckpt_dir == "/export"
        assert repair.immutable_constraints["validate_search_bindings"] is False


def test_custom_load_preserves_first_missing_dependency(tmp_path):
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
    from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer

    quantizer = MixPrecisionQuantizer(MixPrecisionConfig(hf_trust_remote_code=True))
    first = ModuleNotFoundError("No module named 'fla'", name="fla")
    with patch(
        "quark.experimental.torch.mix_precision.quantizer.load_transformers_model",
        side_effect=[first, ValueError("permission required")],
    ) as load:
        with pytest.raises(ModuleNotFoundError) as caught:
            quantizer._load_search_model(str(tmp_path))
    assert caught.value is first
    assert load.call_count == 1


@pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
def test_standard_export_failure_does_not_silently_stream(tmp_path, error_type):
    from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
    from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer

    quantizer = MixPrecisionQuantizer(MixPrecisionConfig())
    quantizer.model_path = "original"
    with (
        patch.object(quantizer, "prepare_export", return_value=False),
        patch.object(quantizer, "_export_best_standard", side_effect=error_type("load failed")),
        patch.object(quantizer, "_export_best_file_to_file") as stream,
    ):
        with pytest.raises(error_type, match="load failed"):
            quantizer.export_config({"dense_mlp_mode": "ptpc_fp8"}, str(tmp_path))
    stream.assert_not_called()
    assert quantizer.result is None


def test_unknown_repair_target_is_rejected():
    from quark.experimental.torch.quant_perf.repair.source_router import resolve_repair_target
    from quark.experimental.torch.quant_perf.repair.types import RepairRequest

    request = RepairRequest(
        "load_run",
        "unknown model architecture",
        "model",
        "model",
        "vllm",
        "/framework",
        "",
        {},
        "",
        {},
        {},
        "load_inference",
    )
    assert resolve_repair_target(request).repo == ""


def test_file_presence_and_fixed_probe_are_not_full_success():
    from quark.experimental.torch.quant_perf.reporting.service import _capability_summary

    summary = _capability_summary({"quant_ckpt_dir": "/export", "repair_journey": [{"status": "fixed"}]})
    assert summary["quantization_search"]["status"] == "not_completed"
    assert summary["runtime_repair"]["status"] != "completed"


def test_unhealthy_measured_baseline_remains_visible(tmp_path):
    from quark.experimental.torch.quant_perf.reporting.service import build_session_breakdown
    from quark.experimental.torch.quant_perf.session.spec import DeployPackage

    spec = request(tmp_path)
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["baseline_measurements"] = [{"score": 10 / 1319, "healthy": False, "gsm8k_num_samples": 1319}]
    with patch("quark.experimental.torch.quant_perf.reporting.service._reproduction", return_value={}):
        report = build_session_breakdown(spec, ckpt.state, DeployPackage(status="base_unhealthy"))
    assert report["recovery_details"]["baseline_measurements"][0]["score"] == 10 / 1319


@pytest.mark.parametrize("repair", [False, True])
def test_support_off_does_not_probe_or_install(tmp_path, repair):
    from quark.experimental.torch.quant_perf.pipeline.model_support import ModelSupportStage

    spec = request(tmp_path, fix_base_framework=repair)
    with (
        patch("quark.experimental.torch.quant_perf.runtime.compatibility.probe_support") as probe,
        patch("quark.experimental.torch.quant_perf.runtime.compatibility._install_candidate") as install,
    ):
        stage = ModelSupportStage(MagicMock())
        assert (
            stage.recover(
                spec,
                Checkpoint.fresh(spec),
                ValueError("unknown architecture"),
                stage="structure",
                verify=lambda s: None,
            )
            is None
        )
    probe.assert_not_called()
    install.assert_not_called()


def test_structure_repair_request_does_not_parse_inference_engine(tmp_path):
    from quark.experimental.torch.quant_perf.repair.request import build_repair_request

    with patch(
        "quark.experimental.torch.quant_perf.repair.request.get_backend",
        side_effect=ValueError("EngineArgs cannot load model"),
    ):
        repair = build_repair_request(
            request(tmp_path),
            failure_class="structure",
            error="missing class",
            quant_ckpt_dir="original",
            verifier_profile="structure",
        )
    assert repair.immutable_constraints["trust_remote_code"] is True
    assert repair.immutable_constraints["day0_support"] is False


def test_structure_verifier_uses_selected_runtime_without_engine_parser(tmp_path):
    from quark.experimental.torch.quant_perf.repair.service import RepairService
    from quark.experimental.torch.quant_perf.repair.types import RepairRequest

    repair = RepairRequest(
        "load_run",
        "missing mapping",
        "model",
        "model",
        "vllm",
        "",
        "",
        {},
        "",
        {},
        {"runtime_python": "/candidate/python", "trust_remote_code": True, "day0_support": True},
        "structure",
    )
    with patch(
        "quark.experimental.torch.quant_perf.runtime.compatibility.probe_runtime", return_value={"status": "supported"}
    ) as probe:
        result = RepairService()._run_verification(str(tmp_path), repair, timeout_s=10, diagnostic_dir=None)
    assert result.passed
    assert probe.call_args.kwargs["purpose"] == "structure"
    assert probe.call_args.kwargs["payload"]["trust_remote_code"] is True


def test_file2file_worker_does_not_require_engine_args(tmp_path, isolated_gpu_visibility):
    import subprocess
    from unittest.mock import PropertyMock

    from quark.experimental.torch.quant_perf.quantize import isolated_search

    spec = request(tmp_path, vllm_extra_args=["--tensor-parallel-size=2"])
    with (
        patch.object(
            Spec, "vllm_engine_options", new_callable=PropertyMock, side_effect=ValueError("unsupported model")
        ),
        patch.object(
            isolated_search, "run_isolated_subprocess", return_value=subprocess.CompletedProcess([], 0)
        ) as run,
    ):
        isolated_search._run_worker(spec, tmp_path / "result.json", prepare_search=False, mode="temporary")
    assert run.call_args.kwargs["env"]["ROCR_VISIBLE_DEVICES"] == "0,1"


@pytest.mark.parametrize("committed", [False, True])
def test_fixed_runtime_repair_rejects_architecture_registration(tmp_path, committed):
    from quark.experimental.torch.quant_perf.repair.service import RepairService
    from quark.experimental.torch.quant_perf.repair.types import RepairRequest

    repo = init_git_repo(tmp_path / "repo", {"model.py": "x = 1\n"})
    baseline = run_git(repo, "rev-parse", "HEAD")
    source = repo / "model.py"
    source.write_text('x = 1\nModelRegistry.register_model("Unknown", "Existing")\n')
    if committed:
        run_git(repo, "commit", "-am", "register architecture")
    repair = RepairRequest(
        "load_run",
        "known failure",
        "model",
        "model",
        "vllm",
        str(repo),
        "",
        {},
        "",
        {},
        {"repair_scope": "fixed_runtime", "repair_base_sha": baseline},
        "load_inference",
    )
    verifier = MagicMock(return_value=(True, ""))
    result = RepairService(verifier=verifier)._run_verification(str(repo), repair, timeout_s=1, diagnostic_dir=None)
    assert result.passed is False
    verifier.assert_not_called()


def test_vllm_source_relaxes_only_approved_dependency_metadata(tmp_path, monkeypatch):
    import io
    import tarfile

    from quark.experimental.torch.quant_perf.runtime import compatibility

    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        for name, data in {
            "vllm-1/requirements/rocm.txt": b"amd-quark==0.12.post1\ntorch==2.12\n",
            "vllm-1/requirements/common.txt": b"transformers>=5.16,<5.21\nnumpy>=2\n",
            "vllm-1/model.py": b"model_math = True\n",
        }.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    payload = archive.getvalue()
    monkeypatch.setattr(compatibility.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(payload))
    manifest = {}
    source = compatibility.materialize_runtime_source(
        {"version": "1", "tag": "v1", "repository": "vllm-project/vllm"}, tmp_path, manifest, timeout_s=10
    )
    assert (source / "requirements/rocm.txt").read_text().strip() == "torch==2.12"
    assert (source / "requirements/common.txt").read_text().splitlines() == ["transformers", "numpy>=2"]
    assert (source / "model.py").read_bytes() == b"model_math = True\n"
    assert manifest["source_archive"]["sha256"]
