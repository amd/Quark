#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Compatibility recovery preserves the request and requires execution evidence."""

from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from test_for_torch.experimental.quant_perf.testing import make_spec as request
from test_for_torch.experimental.quant_perf.testing import mock_vllm_parser as _mock_vllm_parser  # noqa: F401

from quark.experimental.torch.quant_perf import cli
from quark.experimental.torch.quant_perf.orchestration.orchestrator import Orchestrator
from quark.experimental.torch.quant_perf.session.spec import Checkpoint


@pytest.mark.parametrize("replaced_package,manifest", [("transformers", True), ("vllm", True), ("transformers", False)])
def test_support_adoption_preserves_unreplaced_framework(tmp_path, monkeypatch, replaced_package, manifest):
    import os
    import sys

    from test_for_torch.experimental.quant_perf.testing import init_git_repo

    from quark.experimental.torch.quant_perf.pipeline.model_support import _runtime_candidate

    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", "")
    repo = init_git_repo(tmp_path / "framework", {"vllm/__init__.py": "VERSION = 'original'\n"})
    packages = tmp_path / "candidate"
    package = packages / replaced_package
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VERSION = 'candidate'\n")
    spec = request(tmp_path / "session", day0_support=True, framework_repo=str(repo))
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["resolved_sources"] = {
        "framework": {"source_root": str(repo), "kind": "explicit_git"},
        "kernel": {"kind": "readonly"},
    }
    monkeypatch.setattr("quark.experimental.torch.quant_perf.runtime.inference.get_backend", lambda _: MagicMock())
    monkeypatch.setattr(
        "quark.experimental.torch.quant_perf.orchestration.spec_factory.print_resolved_config", lambda _: None
    )
    ckpt.state["runtime_inventory"] = {"test": True}
    orchestrator = Orchestrator()
    orchestrator._prepare_managed_workspaces(spec, ckpt)
    original = spec.active_framework_repo
    candidate = _runtime_candidate(
        spec,
        {
            "python_exe": sys.executable,
            "env": {**spec.runtime_env, "PYTHONPATH": os.pathsep.join([str(packages), spec.runtime_env["PYTHONPATH"]])},
            "replaced_packages": [replaced_package],
            "expected_origins": {replaced_package: str(package)},
        },
    )
    if manifest:
        ckpt.state["day0"]["active_runtime"] = {"manifest_path": str(packages / "manifest.json")}
    monkeypatch.setattr(orchestrator.model_support_stage, "restore_dependencies", lambda *a, **k: None)
    monkeypatch.setattr(orchestrator.model_support_stage, "recover", lambda *a, **k: candidate)
    monkeypatch.setattr(orchestrator, "_bind_execution_evidence", lambda *a: None)
    accepted = orchestrator._resolve_model_support(spec, ckpt, ValueError("unsupported"))
    root = Path(accepted.active_framework_repo)
    assert (root / "vllm/__init__.py").is_file()
    expected_version = "original" if replaced_package == "transformers" else "candidate"
    assert (root / "vllm/__init__.py").read_text() == f"VERSION = '{expected_version}'\n"
    assert (str(root) == original) is (replaced_package == "transformers")
    assert all(value["matched"] for value in ckpt.state["runtime_origin_evidence"].values())
    assert replaced_package in ckpt.state["session_runtime"]["expected_origins"]


def test_resume_keeps_saved_search_and_only_applies_explicit_options(tmp_path):
    original = request(
        tmp_path,
        layer_precision_candidates=["mxfp4"],
        gsm8k_num_samples=8,
        vllm_extra_args=["--tensor-parallel-size=2"],
    )
    ckpt = Checkpoint.fresh(original)
    ckpt.state["invocation"] = {"spec": original.to_dict()}
    ckpt.state["mix_precision_search"].update(status="completed", config={"max_configs": None})
    ckpt.state["day0"] = {"artifacts": [{"path": str(tmp_path / "temporary"), "role": "temporary_start"}]}
    ckpt.save()
    argv = [
        "--model",
        "original",
        "--session-dir",
        str(tmp_path),
        "--retry-compatibility",
        "--baseline-flo=0",
        "--geak-timeout=321",
    ]
    parser = cli.build_parser()
    restored = cli._restore_compatibility_request(parser, argv, cli.build_spec(parser.parse_args(argv)))
    assert restored.model_dir == original.model_dir
    assert restored.layer_precision_candidates == ["mxfp4"]
    assert restored.gsm8k_num_samples == 8
    assert restored.vllm_extra_args == original.vllm_extra_args
    assert restored.baseline_floor == 0
    assert restored.geak_timeout_s == 321
    assert restored.max_search_candidates == 0
    before = (tmp_path / "state.json").read_bytes()
    changed = [*argv, "--max-search-cand=2"]
    with pytest.raises(ValueError, match="new session"):
        cli._restore_compatibility_request(parser, changed, cli.build_spec(parser.parse_args(changed)))
    assert (tmp_path / "state.json").read_bytes() == before


@pytest.mark.parametrize(
    "phase, scored",
    [
        ("engine initialization", False),
        ("reference evaluation", False),
        ("candidate idx=2 evaluation", True),
    ],
)
def test_day0_independent_artifact_follows_failure_with_or_without_scores(tmp_path, phase, scored):
    spec = request(tmp_path, day0_support=True)
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["day0"] = {"preparation": {"binding": "source"}}
    recipe = {"mlp_mode": "mxfp4"}
    ckpt.state["mix_precision_search"].update(
        status="failed",
        failure_phase=phase,
        result={"best_config": recipe} if scored else {},
        candidate_queue=[{"config": recipe, "search_metrics": {"gsm8k": 0.5}}] if scored else [],
    )
    with patch("quark.experimental.torch.quant_perf.orchestration.orchestrator.export_temporary_start") as export:
        Orchestrator()._save_independent_artifact(spec, ckpt, search_attempted=True)
    export.assert_called_once()
    assert ckpt.state.get("best_candidate") is None and ckpt.state.get("quant_ckpt_dir") is None


@pytest.mark.parametrize("safetensors", [False, True])
def test_source_revision_is_bound_once_and_original_request_is_preserved(
    tmp_path, monkeypatch, safetensors, mock_vllm_parser
):
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text('{"model_type":"llama","hidden_size":128}')
    spec = request(tmp_path, model_dir="org/model", base_model="org/model", vllm_extra_args=["--revision=stable"])
    mock_vllm_parser((spec.vllm_extra_args, {"revision": "stable"}))
    ckpt = Checkpoint.fresh(spec)
    download = MagicMock(return_value=str(source))
    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    filenames = [
        "pytorch_model.bin",
        "original/model.safetensors",
        "helper.py",
        "custom.pt",
        "speech_tokenizer/model.safetensors",
    ]
    if safetensors:
        filenames.append("model.safetensors")
    monkeypatch.setattr(
        "huggingface_hub.model_info",
        lambda *args, **kwargs: MagicMock(
            sha="immutable-sha",
            siblings=[MagicMock(rfilename=name) for name in filenames],
        ),
    )
    resolved = Orchestrator._bind_original_source(spec, ckpt)
    assert resolved.model_dir == resolved.base_model == str(source)
    assert ckpt.state["invocation"]["spec"]["model_dir"] == "org/model"
    download.assert_called_once()
    assert download.call_args.kwargs["revision"] == "immutable-sha"
    assert set(download.call_args.kwargs["allow_patterns"]) == {
        "model.safetensors" if safetensors else "pytorch_model.bin",
        "helper.py",
        "custom.pt",
        "speech_tokenizer/model.safetensors",
    }
    Orchestrator._bind_original_source(spec, ckpt)
    assert download.call_count == 1

    from quark.experimental.torch.quant_perf.session.spec import EvalProfile

    profile = EvalProfile("bound", "", "base", False, None, "test").with_computed_hash()
    frozen = Checkpoint.fresh(replace(resolved, eval_profile=profile))
    frozen.state["day0"] = ckpt.state["day0"]
    frozen.state.update(stage="done", terminal_result={"status": "success"})
    frozen.save()
    with (
        patch(
            "quark.experimental.torch.quant_perf.orchestration.orchestrator.prepare_eval_context",
            side_effect=lambda model, p, **kwargs: p,
        ) as prepared,
        patch.object(Orchestrator, "_cleanup_workspaces_and_generate_final_reports", side_effect=lambda s, c, p: p),
    ):
        assert Orchestrator().run(replace(spec, retry_perfopt=True)).status == "success"
    assert prepared.call_args.args[0] == str(source)
    assert download.call_count == 1


def test_unchanged_retry_keeps_frozen_profile_and_cleaned_framework_binding(tmp_path, mock_vllm_parser):
    from test_for_torch.experimental.quant_perf.testing import init_git_repo

    from quark.experimental.torch.quant_perf.runtime.backends import configure_runtime_env
    from quark.experimental.torch.quant_perf.session.spec import EvalProfile
    from quark.experimental.torch.quant_perf.workspace.manager import RepoWorkspaceManager
    from quark.experimental.torch.quant_perf.workspace.sources import SessionRuntime

    repo = init_git_repo(tmp_path / "framework", {"vllm/__init__.py": "VERSION = 'stable'\n"})
    source = tmp_path / "model"
    source.mkdir()
    (source / "config.json").write_text("{}")
    original = request(tmp_path, model_dir="org/model", base_model="org/model", framework_repo=str(repo))
    profile = EvalProfile("frozen", "frozen-hash", "base", False, None, "test")
    spec = replace(original, model_dir=str(source), base_model=str(source), model_arch="Llama", eval_profile=profile)
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["invocation"] = {"spec": original.to_dict()}
    ckpt.state["day0"]["sources"] = {'["org/model", null]': str(source)}
    ckpt.state["resolved_sources"] = {
        "framework": {"source_root": str(repo), "kind": "explicit_git"},
        "kernel": {"kind": "unavailable"},
    }
    manager = RepoWorkspaceManager(session_dir=str(tmp_path), session_id=ckpt.state["session_id"], ckpt=ckpt)
    workspace = manager.prepare("framework", repo)
    spec.runtime.framework_worktree = str(workspace.integration_path)
    spec.runtime.runtime_env = {"PYTHONPATH": str(workspace.integration_path)}
    configure_runtime_env(spec, env=spec.runtime.runtime_env)
    ckpt.save_runtime(spec)
    current_version = ["stable"]
    checking_retry = [False]

    def probe(*args, **kwargs):
        if checking_retry[0]:
            assert Checkpoint.load(tmp_path).state["run_spec"] == saved_spec
        origin = str(workspace.integration_path / "vllm") if workspace.integration_path.exists() else "/installed/vllm"
        return {"packages": {"vllm": {"version": current_version[0], "origin": origin}}}

    with (
        patch("quark.experimental.torch.quant_perf.runtime.compatibility.probe_runtime", side_effect=probe) as identity,
        patch.object(Orchestrator, "_activate_repo_paths", return_value=SessionRuntime()),
        patch("quark.experimental.torch.quant_perf.runtime.inference.get_backend", return_value=MagicMock()),
    ):
        orchestrator = Orchestrator()
        orchestrator._bind_execution_evidence(spec, ckpt)
        before = dict(ckpt.state["day0"]["bindings"])
        manager.cleanup_terminal()
        assert not workspace.integration_path.exists()
        ckpt.state.update(stage="done", terminal_result={"status": "success"})
        saved_spec = dict(ckpt.state["run_spec"])
        saved_history = list(ckpt.state["day0"]["history"])
        ckpt.save()
        argv = ["--model", "org/model", "--session-dir", str(tmp_path), "--retry-compatibility"]
        parser = cli.build_parser()
        restored = cli._restore_compatibility_request(parser, argv, cli.build_spec(parser.parse_args(argv)))
        assert restored.eval_profile is None and restored.model_arch == ""
        identity.reset_mock()
        checking_retry[0] = True
        resumed = Orchestrator()
        with (
            patch.object(
                resumed, "_resolve_and_freeze_eval_profile", side_effect=lambda s, c: replace(s, eval_profile=profile)
            ),
            patch.object(resumed, "_execute_checkpointed_pipeline") as execute,
        ):
            assert resumed.run(restored).status == "success"
        execute.assert_not_called()
        identity.assert_called_once()
        final = Checkpoint.load(tmp_path).state
        assert final["day0"]["bindings"] == before
        assert final["day0"]["history"] == saved_history
        assert final["run_spec"] == saved_spec
        assert final["cleanup"]["status"] == "complete"
        assert not workspace.integration_path.exists()
        current_version[0] = "new-stable"
        assert Orchestrator()._execution_bindings(spec, ckpt) != before


@pytest.mark.parametrize(
    "change, fixed, changed_bindings",
    [
        ("runtime", False, {"search", "inference"}),
        ("runtime", True, {"inference"}),
        ("concurrency", False, {"performance"}),
        ("concurrency", True, {"performance"}),
        ("input", True, {"search"}),
        ("calibration", True, {"search"}),
        ("kv", True, {"search"}),
    ],
)
def test_execution_changes_invalidate_only_affected_evidence(tmp_path, fixed, change, changed_bindings):
    source, artifact = tmp_path / "source", tmp_path / "quant_ckpt"
    for path in (source, artifact):
        path.mkdir()
        (path / "config.json").write_text('{"model_type":"llama"}')
    (artifact / "marker").write_text("valid artifact")
    spec = request(tmp_path, model_dir=str(source), base_model=str(source), quant_strategy="fp8" if fixed else None)
    ckpt, orchestrator = Checkpoint.fresh(spec), Orchestrator()
    retained = {
        "baseline_gsm8k": 0.5,
        "baseline_reference": {"score": 0.5},
        "accuracy_validation": {"passed": True},
        "quant_ckpt_dir": str(artifact),
        "best_candidate": {"mlp_mode": "mxfp4"},
        "mix_precision_search": {"result": {"scores": [0.5]}},
    }
    preparation = {"binding": "source"}
    with (
        patch(
            "quark.experimental.torch.quant_perf.orchestration.orchestrator.build_runtime_fingerprint",
            return_value="same",
        ),
        patch(
            "quark.experimental.torch.quant_perf.runtime.compatibility.probe_runtime",
            return_value={"packages": {"transformers": {"version": "stable"}, "TraceLens": {"version": ""}}},
        ),
    ):
        orchestrator._bind_execution_evidence(spec, ckpt)
        assert ckpt.state["day0"]["runtime_identity"]["packages"]["transformers"]["version"] == "stable"
        assert "TraceLens" not in ckpt.state["day0"]["runtime_identity"]["packages"]
        prior = dict(ckpt.state["day0"]["bindings"])
        ckpt.state.update(retained, baseline_tps=5.0, quant_tps=10.0, performance_measurements=[{"throughput": 10.0}])
        ckpt.state["mix_precision_search"]["preparation"] = preparation
        spec.runtime.performance_target = {"gain": 1.8, "source": "roofline_auto"}
        ckpt.save_runtime(spec)
        if change == "runtime":
            spec.runtime.runtime_python = "/new/python"
        elif change == "input":
            (source / "config.json").write_text('{"model_type":"llama","hidden_size":128}')
        else:
            updates = {
                "concurrency": {"bench_concurrency": spec.bench_concurrency * 2},
                "calibration": {"num_calib_data": 8},
                "kv": {"kv_cache_scheme": "fp8"},
            }
            spec = replace(spec, **updates[change])
        orchestrator._bind_execution_evidence(spec, ckpt)
    day0 = ckpt.state["day0"]
    assert {key for key in prior if prior[key] != day0["bindings"][key]} == changed_bindings
    assert ckpt.state["baseline_tps"] == ckpt.state["quant_tps"] == 0.0
    assert ckpt.state["performance_measurements"] == []
    assert spec.runtime.performance_target is None
    assert "performance_target" not in ckpt.state["runtime_context"]
    assert len(day0["history"]) == 1
    history = day0["history"][0]
    assert history["quant_tps"] == 10.0
    assert Path(history["quant_ckpt_dir"]).joinpath("marker").read_text() == "valid artifact"
    assert ckpt.state["run_spec"]["model_dir"] == str(source)
    assert (source / "config.json").is_file()
    if "search" in changed_bindings or "inference" in changed_bindings:
        assert ckpt.state["baseline_gsm8k"] is None
        assert ckpt.state["baseline_reference"] is None
        assert ckpt.state["accuracy_validation"] is None
        assert history["baseline_gsm8k"] == 0.5
        assert history["baseline_reference"] == retained["baseline_reference"]
    else:
        assert {key: ckpt.state[key] for key in retained} == retained
    if "search" in changed_bindings:
        assert ckpt.state["quant_ckpt_dir"] is None
        assert ckpt.state["best_candidate"] is None
        assert ckpt.state["mix_precision_search"] == {}
        assert "preparation" not in ckpt.state["mix_precision_search"]
        assert history["mix_precision_search"] == {**retained["mix_precision_search"], "preparation": preparation}
        assert history["mix_precision_search"]["preparation"] == preparation
    else:
        assert ckpt.state["quant_ckpt_dir"] == str(artifact)
        assert ckpt.state["best_candidate"] == retained["best_candidate"]
        assert ckpt.state["mix_precision_search"] == {**retained["mix_precision_search"], "preparation": preparation}
        assert ckpt.state["mix_precision_search"]["preparation"] == preparation


@pytest.mark.parametrize("input_checkpoint", [False, True])
def test_invalidating_evidence_never_moves_original_or_external_checkpoint(tmp_path, input_checkpoint):
    session = tmp_path / "session"
    source = session / "quant_ckpt" if input_checkpoint else tmp_path / "external"
    source.mkdir(parents=True)
    (source / "config.json").write_text("original")
    spec = request(
        session,
        model_dir=str(source),
        skip_quantization=input_checkpoint,
        framework="atom" if input_checkpoint else "vllm",
        performance_mode="optimize",
        target_gain=1.2,
    )
    ckpt = Checkpoint.fresh(spec)
    ckpt.state["quant_ckpt_dir"] = str(source)
    ckpt.invalidate_evidence("input changed", search=True)
    assert (source / "config.json").read_text() == "original"
    assert ckpt.state["day0"]["history"][-1]["quant_ckpt_dir"] == str(source)


def test_profiler_retry_preserves_search_checkpoint_and_accuracy(tmp_path, mock_vllm_parser):
    source, artifact = tmp_path / "source", tmp_path / "quant_ckpt"
    for path in (source, artifact):
        path.mkdir()
        (path / "config.json").write_text('{"model_type":"llama"}')
    (artifact / "marker").write_text("exported")
    profiler_args = ["--profiler-config", '{"max_iterations":4,"torch_profiler_with_stack":false}']
    mock_vllm_parser((profiler_args, {"profiler_config": {"max_iterations": 4}}))
    spec = request(tmp_path, model_dir=str(source), base_model=str(source), max_search_candidates=20)
    ckpt, runner = Checkpoint.fresh(spec), Orchestrator()
    retained = {
        "quant_ckpt_dir": str(artifact),
        "mix_precision_search": {"status": "completed", "result": {"total_configs_evaluated": 20}},
        "accuracy_validation": {"passed": True, "baseline": 0.95, "quantized": 0.95},
        "performance_measurements": [{"role": "quant_only", "gain": 1.2}],
    }
    with (
        patch("quark.experimental.torch.quant_perf.runtime.compatibility.probe_runtime", return_value={"packages": {}}),
        patch(
            "quark.experimental.torch.quant_perf.orchestration.orchestrator.build_runtime_fingerprint",
            side_effect=lambda current, **kwargs: str(current.inference_vllm_args),
        ),
    ):
        runner._bind_execution_evidence(spec, ckpt)
        ckpt.state.update(retained)
        prior = dict(ckpt.state["day0"]["bindings"])
        runner._bind_execution_evidence(replace(spec, retry_perfopt=True, vllm_extra_args=profiler_args), ckpt)
    assert ckpt.state["day0"]["bindings"] == prior
    assert ckpt.state["day0"]["history"] == []
    assert {key: ckpt.state[key] for key in retained} == retained
    assert (artifact / "marker").read_text() == "exported"
