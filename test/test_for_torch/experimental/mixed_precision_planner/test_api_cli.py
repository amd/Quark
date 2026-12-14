#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import argparse
import copy
import gc
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

import quark.experimental.torch.mixed_precision_planner.cli as planner_cli
import quark.experimental.torch.mixed_precision_planner.model_source as planner_model_source
from quark.common.utils.testing_utils import require_torch_cuda, torch_device
from quark.experimental.torch.mixed_precision_planner import (
    Candidates,
    EvaluationRuntimeContext,
    MixedPrecisionPlan,
    MixedPrecisionPlanner,
    MixedPrecisionStrategy,
    TokenDataset,
)
from quark.experimental.torch.mixed_precision_planner._artifact import Artifact
from quark.experimental.torch.mixed_precision_planner.cli import MixedPrecisionPlannerCLI
from quark.experimental.torch.mixed_precision_planner.data import TokenPurpose
from quark.experimental.torch.mixed_precision_planner.errors import (
    ArtifactCompatibilityError,
    ModelSourceError,
    PlanSelectionError,
    SchemaValidationError,
)
from quark.experimental.torch.mixed_precision_planner.evaluators.hf import HfMetricRuntime, prepend_model
from quark.experimental.torch.mixed_precision_planner.mixed_precision_plan import CandidateEvaluationStatus
from quark.experimental.torch.mixed_precision_planner.mixed_precision_strategy import (
    DeploymentBackendConfig,
    DeploymentBackendName,
)
from quark.experimental.torch.mixed_precision_planner.qconfig_builder import qconfig_semantic_hash
from quark.experimental.torch.mixed_precision_planner.quality_metrics import MetricResult, measure_ppl
from quark.torch import ModelQuantizer, export_safetensors, import_model_from_safetensors

_TEST_TOKENIZER_FINGERPRINT = "sha256:test-tokenizer"


def baseline_ppl(plan: MixedPrecisionPlan) -> MetricResult:
    """The Plan's baseline ``ppl`` measurement."""
    (result,) = plan.payload.baseline
    return result


def ppl_result(nll_sum: float, count: int, ppl: float) -> MetricResult:
    return MetricResult(metric="ppl", version=1, value=ppl, count=count, details={"nll_sum": nll_sum})


class TinyLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(32, 32, bias=False)
        self.k_proj = nn.Linear(32, 32, bias=False)


class TinyCausalQwen3(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(model_type="qwen3")
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(16, 32)
        self.model.layers = nn.ModuleList([TinyLayer()])
        self.lm_head = nn.Linear(32, 16, bias=False)
        self.to(dtype=torch.bfloat16)

    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.model.embed_tokens(input_ids)
        layer = self.model.layers[0]
        hidden = torch.tanh(layer.q_proj(hidden) + layer.k_proj(hidden))
        return {"logits": self.lm_head(hidden)}


def make_strategy(
    output_dir: str = "./run",
    *,
    budget: float = 8.5,
    num_candidates: int = 1,
    schemes: list[str] | None = None,
) -> MixedPrecisionStrategy:
    decision_space: dict[str, object] = {"exclude_patterns": []}
    if schemes is not None:
        decision_space["quantization_formats"] = schemes
    return MixedPrecisionStrategy.from_dict(
        {
            "schema_version": 2,
            "hardware": {"target": "mi355"},
            "deployment_backend": {"name": "no_fusion"},
            "decision_space": decision_space,
            "sensitivity_profile": {"method": "weight_mse"},
            "calibration": {
                "dataset": "pileval",
                "num_samples": 2,
                "max_length": 8,
                "batch_size": 1,
            },
            "search": {
                "granularity": "fine",
                "algorithm": "linear_programming",
                "budget": {"metric": "effective_bits", "value": budget, "scope": "quantizable"},
                "num_candidates": num_candidates,
            },
            "plan_selection": {
                "evaluator": {"backend": "hf"},
                "eval_tokens": {"dataset": "wikitext2", "num_chunks": 1, "max_length": 2048},
                "quality_metrics": [{"name": "ppl", "max_degradation": 10.0}],
                "selection_policy": "lowest_effective_bits",
            },
            "output": {"dir": output_dir},
            "seed": 42,
        }
    )


def make_tokens() -> tuple[TokenDataset, TokenDataset]:
    calibration = TokenDataset.create(
        purpose=TokenPurpose.CALIBRATION,
        dataset="mit-han-lab/pile-val-backup",
        split="validation",
        revision=None,
        tokenizer_id="tiny",
        tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
        sampling_seed=42,
        sequences=(tuple(range(8)), tuple(range(8, 16))),
    )
    ppl = TokenDataset.create(
        purpose=TokenPurpose.EVAL,
        dataset="Salesforce/wikitext/wikitext-2-raw-v1",
        split="test",
        revision=None,
        tokenizer_id="tiny",
        tokenizer_fingerprint=_TEST_TOKENIZER_FINGERPRINT,
        sequences=(tuple(index % 16 for index in range(2048)),),
    )
    return calibration, ppl


def run_cli(arguments: list[str]) -> None:
    parser = argparse.ArgumentParser()
    MixedPrecisionPlannerCLI.register_subcommand(parser)
    args = parser.parse_args(arguments)
    MixedPrecisionPlannerCLI(parser, args, []).run()


@pytest.fixture(autouse=True)
def resolve_cli_model_source_without_hub(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        planner_cli,
        "resolve_model_source",
        lambda source, revision=None: SimpleNamespace(
            requested=source,
            revision=revision,
            resolved_path=f"/resolved/{source}",
            commit_hash="resolved-commit",
        ),
    )


@pytest.fixture(scope="module")
def workflow() -> SimpleNamespace:
    torch.manual_seed(37)
    source = TinyCausalQwen3()
    state = copy.deepcopy(source.state_dict())
    strategy = make_strategy()
    planner = MixedPrecisionPlanner(strategy)
    space = planner.decision_space(source)
    profile = planner.sensitivity_profile(source, space)
    candidates = planner.search(space, profile)
    calibration, ppl = make_tokens()

    def factory() -> nn.Module:
        model = TinyCausalQwen3()
        model.load_state_dict(state)
        return model

    plan = planner.select_best_plan(factory, space, candidates, calibration, ppl, device="cpu")
    qconfig = planner.build_qconfig_from_plan(space, plan)
    return SimpleNamespace(
        state=state,
        strategy=strategy,
        planner=planner,
        space=space,
        profile=profile,
        candidates=candidates,
        calibration=calibration,
        ppl=ppl,
        factory=factory,
        plan=plan,
        qconfig=qconfig,
    )


def test_planner_facade_builds_audited_qconfig(workflow: SimpleNamespace) -> None:
    qconfig = workflow.planner.build_qconfig(workflow.factory(), workflow.space, workflow.plan)
    rebuilt_qconfig = workflow.planner.build_qconfig_from_plan(workflow.space, workflow.plan)
    assert qconfig.layer_quant_config
    assert qconfig.global_quant_config.weight is None
    assert rebuilt_qconfig.to_dict() == qconfig.to_dict()

    other_artifact = Artifact.create(
        "mixed_precision_plan",
        workflow.plan.payload.to_dict(),
        model_fingerprint=workflow.space.model_fingerprint,
        upstream={"decision_space": "sha256:other"},
    )
    wrong_plan = MixedPrecisionPlan(other_artifact, workflow.plan.payload)
    with pytest.raises(ArtifactCompatibilityError, match="belong"):
        workflow.planner.build_qconfig(workflow.factory(), workflow.space, wrong_plan)
    with pytest.raises(ArtifactCompatibilityError, match="belong"):
        workflow.planner.build_qconfig_from_plan(workflow.space, wrong_plan)

    evaluations = list(workflow.plan.payload.evaluations)
    evaluations[0] = replace(evaluations[0], qconfig_hash="sha256:old-recipe")
    drifted_plan = MixedPrecisionPlan.create(
        replace(workflow.plan.payload, evaluations=tuple(evaluations)),
        decision_space=workflow.space,
        candidates=workflow.candidates,
        strategy=workflow.strategy,
    )
    with pytest.raises(ArtifactCompatibilityError, match="recipe"):
        workflow.planner.build_qconfig(workflow.factory(), workflow.space, drifted_plan)
    with pytest.raises(ArtifactCompatibilityError, match="recipe"):
        workflow.planner.build_qconfig_from_plan(workflow.space, drifted_plan)

    # The Plan records calibration.sync_moe_expert_input_amax: a Strategy that changes it cannot rebuild the Plan.
    # The field requires the vllm deployment backend, which the Plan's own inputs do not record.
    calibration = workflow.strategy.calibration
    flipped_strategy = replace(
        workflow.strategy,
        deployment_backend=DeploymentBackendConfig(name=DeploymentBackendName.VLLM),
        calibration=replace(calibration, sync_moe_expert_input_amax=not calibration.sync_moe_expert_input_amax),
    )
    with pytest.raises(ArtifactCompatibilityError):
        MixedPrecisionPlanner(flipped_strategy).build_qconfig_from_plan(workflow.space, workflow.plan)

    with pytest.raises(SchemaValidationError, match="Artifact envelope"):
        replace(
            workflow.plan,
            payload=replace(
                workflow.plan.payload,
                evaluator=replace(workflow.plan.payload.evaluator, runtime_version="changed"),
            ),
        )

    changed_model = workflow.factory()
    with torch.no_grad():
        next(changed_model.parameters()).add_(1)
    with pytest.raises(ArtifactCompatibilityError, match="checkpoint"):
        workflow.planner.build_qconfig(changed_model, workflow.space, workflow.plan)


def test_quark_cli_search_stage(tmp_path: Path, workflow: SimpleNamespace) -> None:
    strategy_path = tmp_path / "strategy.json"
    space_path = tmp_path / "decision_space.json"
    profile_path = tmp_path / "sensitivity_profile.json"
    candidates_path = tmp_path / "candidates.json"
    workflow.strategy.save(strategy_path)
    workflow.space.save(space_path)
    workflow.profile.save(profile_path)

    run_cli(
        [
            "search",
            "--strategy",
            str(strategy_path),
            "--decision-space",
            str(space_path),
            "--sensitivity-profile",
            str(profile_path),
            "--candidates",
            str(candidates_path),
        ]
    )
    assert candidates_path.exists()


def test_model_source_resolution_pins_hub_revision_and_canonicalizes_local_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    local_model = tmp_path / "local-model"
    local_model.mkdir()
    local = planner_model_source.resolve_model_source(str(local_model))
    assert local.resolved_path == str(local_model.resolve())
    assert local.commit_hash is None
    planner_model_source.validate_writable_paths(local, (tmp_path / "planner-output",))
    with pytest.raises(ModelSourceError, match="outside the source checkpoint"):
        planner_model_source.validate_writable_paths(local, (local_model / "exported",))
    with pytest.raises(ModelSourceError, match="local checkpoint"):
        planner_model_source.resolve_model_source(str(local_model), "main")
    with pytest.raises(ModelSourceError, match="does not exist"):
        planner_model_source.resolve_model_source(str(tmp_path / "missing"))

    snapshot = tmp_path / "cache" / "snapshots" / "0123456789abcdef"
    snapshot.mkdir(parents=True)
    calls: list[tuple[str, str | None]] = []

    def snapshot_download(*, repo_id: str, revision: str | None) -> str:
        calls.append((repo_id, revision))
        return str(snapshot)

    monkeypatch.setattr(
        planner_model_source.importlib,
        "import_module",
        lambda name: (
            SimpleNamespace(snapshot_download=snapshot_download) if name == "huggingface_hub" else __import__(name)
        ),
    )
    hub = planner_model_source.resolve_model_source("Qwen/Qwen3-0.6B-Base", "revision")
    assert calls == [("Qwen/Qwen3-0.6B-Base", "revision")]
    assert hub.resolved_path == str(snapshot.resolve())
    assert hub.commit_hash == "0123456789abcdef"


def test_cli_rejects_output_inside_model_source_before_creating_it(
    tmp_path: Path,
    workflow: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strategy_path = tmp_path / "strategy.json"
    workflow.strategy.save(strategy_path)
    shared_path = tmp_path / "model-and-output"

    def resolve(source: str, revision: str | None) -> planner_model_source.ResolvedModelSource:
        assert source == str(shared_path)
        assert revision is None
        assert not shared_path.exists()
        return planner_model_source.ResolvedModelSource(source, None, str(shared_path.resolve()), None)

    monkeypatch.setattr(planner_cli, "resolve_model_source", resolve)
    with pytest.raises(ModelSourceError, match="outside the source checkpoint"):
        run_cli(
            [
                "decision-space",
                "--strategy",
                str(strategy_path),
                "--model-dir",
                str(shared_path),
                "--output-dir",
                str(shared_path),
            ]
        )
    assert not shared_path.exists()


def test_cli_model_loading_and_required_argument(monkeypatch: pytest.MonkeyPatch) -> None:
    parser = argparse.ArgumentParser()
    MixedPrecisionPlannerCLI.register_subcommand(parser)
    missing_args = parser.parse_args(["decision-space", "--strategy", "strategy.json"])
    command = MixedPrecisionPlannerCLI(parser, missing_args, [])
    with pytest.raises(ValueError, match="model-dir"):
        command._require_model_dir()

    args = parser.parse_args(
        [
            "decision-space",
            "--strategy",
            "strategy.json",
            "--model-dir",
            "model",
            "--model-revision",
            "revision",
            "--device",
            "cpu",
        ]
    )
    command = MixedPrecisionPlannerCLI(parser, args, [])
    model = TinyCausalQwen3()
    resolution_calls: list[tuple[str, str | None]] = []
    model_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        planner_cli,
        "resolve_model_source",
        lambda source, revision: (
            resolution_calls.append((source, revision))
            or SimpleNamespace(
                requested=source,
                revision=revision,
                resolved_path="/cache/snapshots/commit",
                commit_hash="commit",
            )
        ),
    )
    monkeypatch.setattr(
        planner_cli,
        "get_model",
        lambda **kwargs: model_calls.append(kwargs) or (model, None),
    )
    assert command._load_model() is model
    assert command._load_model() is model
    assert resolution_calls == [("model", "revision")]
    assert [call["ckpt_path"] for call in model_calls] == [
        "/cache/snapshots/commit",
        "/cache/snapshots/commit",
    ]


@pytest.mark.parametrize(
    ("extra_args", "expected_multi_gpu"),
    [
        ([], "auto"),
        (["--multi-gpu", "balanced", "--device", "cuda:1"], "balanced"),
        # --device cpu keeps the whole model on the CPU, whatever --multi-gpu says.
        (["--device", "cpu"], None),
        (["--multi-gpu", "balanced", "--device", "cpu"], None),
    ],
)
def test_cli_multi_gpu_is_passed_to_model_loading(
    monkeypatch: pytest.MonkeyPatch, extra_args: list[str], expected_multi_gpu: str | None
) -> None:
    parser = argparse.ArgumentParser()
    MixedPrecisionPlannerCLI.register_subcommand(parser)
    args = parser.parse_args(["decision-space", "--strategy", "strategy.json", "--model-dir", "/model", *extra_args])
    command = MixedPrecisionPlannerCLI(parser, args, [])
    command._resolved_source = SimpleNamespace(resolved_path="/model")
    model_calls: list[dict[str, object]] = []
    monkeypatch.setattr(
        planner_cli, "get_model", lambda **kwargs: model_calls.append(kwargs) or (TinyCausalQwen3(), None)
    )
    command._load_model()
    assert model_calls[0]["multi_gpu"] == expected_multi_gpu
    assert model_calls[0]["multi_device"] is False


def test_cli_model_stages(tmp_path: Path, workflow: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    strategy_path = tmp_path / "strategy.json"
    workflow.strategy.save(strategy_path)
    monkeypatch.setattr(MixedPrecisionPlannerCLI, "_load_model", lambda _self: workflow.factory())

    run_cli(
        [
            "decision-space",
            "--strategy",
            str(strategy_path),
            "--model-dir",
            "model",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert (tmp_path / "decision_space.json").exists()

    run_cli(
        [
            "sensitivity-profile",
            "--strategy",
            str(strategy_path),
            "--model-dir",
            "model",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert (tmp_path / "sensitivity_profile.json").exists()


@pytest.mark.parametrize("requires_calibration", [False, True])
def test_cli_sensitivity_profile_loads_calibration_tokens_only_when_required(
    tmp_path: Path,
    workflow: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    requires_calibration: bool,
) -> None:
    strategy_path = tmp_path / "strategy.json"
    workflow.strategy.save(strategy_path)
    workflow.space.save(tmp_path / "decision_space.json")
    monkeypatch.setattr(MixedPrecisionPlannerCLI, "_load_model", lambda _self: workflow.factory())
    monkeypatch.setitem(
        planner_cli.SENSITIVITY_METHODS,
        workflow.strategy.sensitivity_profile.method,
        SimpleNamespace(requires_calibration=requires_calibration),
    )
    tokenizer_loads: list[str] = []
    monkeypatch.setattr(planner_cli, "get_tokenizer", lambda path, **_kwargs: tokenizer_loads.append(path) or object())
    monkeypatch.setattr(
        planner_cli,
        "fingerprint_tokenizer",
        lambda _tokenizer: workflow.calibration.tokenizer_fingerprint,
    )
    monkeypatch.setattr(planner_cli, "materialize_calibration_tokens", lambda *_args, **_kwargs: workflow.calibration)
    profile_tokens: list[TokenDataset | None] = []
    monkeypatch.setattr(
        planner_cli.MixedPrecisionPlanner,
        "sensitivity_profile",
        lambda _self, _model, _space, calibration_tokens=None: (
            profile_tokens.append(calibration_tokens) or workflow.profile
        ),
    )

    run_cli(
        [
            "sensitivity-profile",
            "--strategy",
            str(strategy_path),
            "--model-dir",
            "model",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert (tmp_path / "sensitivity_profile.json").exists()
    if requires_calibration:
        assert tokenizer_loads == ["/resolved/model"]
        assert profile_tokens == [workflow.calibration]
        assert TokenDataset.load(tmp_path / "calibration_tokens.json") == workflow.calibration
    else:
        assert tokenizer_loads == []
        assert profile_tokens == [None]
        assert not (tmp_path / "calibration_tokens.json").exists()


@pytest.mark.parametrize(
    ("placement_args", "expected_multi_gpu"),
    [
        (["--device", "cpu"], None),
        (["--device", "cuda", "--multi-gpu", "balanced"], "balanced"),
    ],
)
def test_cli_plan_and_qconfig_stages(
    tmp_path: Path,
    workflow: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    placement_args: list[str],
    expected_multi_gpu: str | None,
) -> None:
    strategy_path = tmp_path / "strategy.json"
    workflow.strategy.save(strategy_path)
    workflow.space.save(tmp_path / "decision_space.json")
    workflow.candidates.save(tmp_path / "candidates.json")
    workflow.calibration.save(tmp_path / "calibration_tokens.json")
    workflow.ppl.save(tmp_path / "eval_tokens.json")
    monkeypatch.setattr(planner_cli, "get_tokenizer", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        planner_cli,
        "fingerprint_tokenizer",
        lambda _tokenizer: workflow.calibration.tokenizer_fingerprint,
    )
    monkeypatch.setattr(MixedPrecisionPlannerCLI, "_load_model", lambda _self: workflow.factory())
    runtimes: list[EvaluationRuntimeContext] = []
    monkeypatch.setattr(
        planner_cli.MixedPrecisionPlanner,
        "select_best_plan_with_runtime",
        lambda _self, runtime, *_args, **_kwargs: runtimes.append(runtime) or workflow.plan,
    )

    common = [
        "--strategy",
        str(strategy_path),
        "--model-dir",
        "model",
        *placement_args,
        "--output-dir",
        str(tmp_path),
    ]
    run_cli(["select-best-plan", *common])
    assert (tmp_path / "mixed_precision_plan.json").exists()
    assert runtimes[0].model_source == "/resolved/model"
    assert runtimes[0].multi_gpu == expected_multi_gpu
    assert runtimes[0].model_revision == "resolved-commit"
    monkeypatch.setattr(
        planner_cli,
        "get_tokenizer",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("offline")),
    )
    run_cli(["build-qconfig", *common])
    assert (tmp_path / "qconfig.json").exists()


def test_cli_rejects_cached_calibration_from_a_different_seed(
    tmp_path: Path,
    workflow: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strategy = replace(workflow.strategy, seed=43)
    strategy.save(tmp_path / "strategy.json")
    workflow.space.save(tmp_path / "decision_space.json")
    workflow.candidates.save(tmp_path / "candidates.json")
    workflow.calibration.save(tmp_path / "calibration_tokens.json")
    workflow.ppl.save(tmp_path / "eval_tokens.json")
    monkeypatch.setattr(planner_cli, "get_tokenizer", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        planner_cli,
        "fingerprint_tokenizer",
        lambda _tokenizer: workflow.calibration.tokenizer_fingerprint,
    )
    monkeypatch.setattr(
        planner_cli.MixedPrecisionPlanner,
        "select_best_plan_with_runtime",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("evaluation must not start")),
    )

    with pytest.raises(PlanSelectionError, match="sampling inputs"):
        run_cli(
            [
                "select-best-plan",
                "--strategy",
                str(tmp_path / "strategy.json"),
                "--model-dir",
                "model",
                "--device",
                "cpu",
                "--output-dir",
                str(tmp_path),
            ]
        )


@pytest.mark.parametrize(
    ("placement_args", "expected_multi_gpu"),
    [
        (["--device", "cpu"], None),
        (["--device", "cpu", "--multi-gpu", "balanced"], None),
        (["--device", "cuda"], "auto"),
        (["--device", "cuda:1", "--multi-gpu", "balanced"], "balanced"),
    ],
)
def test_cli_run_stage(
    tmp_path: Path,
    workflow: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    placement_args: list[str],
    expected_multi_gpu: str | None,
) -> None:
    strategy = make_strategy(str(tmp_path))
    strategy_path = tmp_path / "strategy.json"
    strategy.save(strategy_path)
    runtimes: list[EvaluationRuntimeContext] = []

    model_loads = 0

    def load_model(_self: MixedPrecisionPlannerCLI) -> nn.Module:
        nonlocal model_loads
        model_loads += 1
        return workflow.factory()

    monkeypatch.setattr(MixedPrecisionPlannerCLI, "_load_model", load_model)
    monkeypatch.setattr(planner_cli, "get_tokenizer", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        planner_cli,
        "fingerprint_tokenizer",
        lambda _tokenizer: workflow.calibration.tokenizer_fingerprint,
    )
    monkeypatch.setattr(planner_cli, "materialize_calibration_tokens", lambda *_args, **_kwargs: workflow.calibration)
    monkeypatch.setattr(planner_cli, "materialize_eval_tokens", lambda *_args, **_kwargs: workflow.ppl)
    monkeypatch.setattr(planner_cli.MixedPrecisionPlanner, "decision_space", lambda _self, _model: workflow.space)
    profile_tokens: list[TokenDataset | None] = []
    monkeypatch.setattr(
        planner_cli.MixedPrecisionPlanner,
        "sensitivity_profile",
        lambda _self, _model, _space, calibration_tokens=None: (
            profile_tokens.append(calibration_tokens) or workflow.profile
        ),
    )
    monkeypatch.setattr(
        planner_cli.MixedPrecisionPlanner,
        "search",
        lambda _self, _space, _profile: workflow.candidates,
    )
    monkeypatch.setattr(
        planner_cli.MixedPrecisionPlanner,
        "select_best_plan_with_runtime",
        lambda _self, runtime, *_args, **_kwargs: runtimes.append(runtime) or workflow.plan,
    )
    qconfig = workflow.planner.build_qconfig(workflow.factory(), workflow.space, workflow.plan)
    monkeypatch.setattr(
        planner_cli.MixedPrecisionPlanner,
        "build_qconfig_from_plan",
        lambda _self, _space, _plan: qconfig,
    )

    run_cli(
        [
            "run",
            "--strategy",
            str(strategy_path),
            "--model-dir",
            "model",
            *placement_args,
            "--output-dir",
            str(tmp_path),
        ]
    )
    assert model_loads == 1
    assert profile_tokens == [workflow.calibration]
    assert [runtime.multi_gpu for runtime in runtimes] == [expected_multi_gpu]
    for name in (
        "decision_space.json",
        "sensitivity_profile.json",
        "candidates.json",
        "calibration_tokens.json",
        "eval_tokens.json",
        "mixed_precision_plan.json",
        "qconfig.json",
    ):
        assert (tmp_path / name).exists()


def test_cli_run_reuses_profile_model_and_skips_qconfig_reload(
    tmp_path: Path,
    workflow: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    strategy = make_strategy(str(tmp_path))
    strategy_path = tmp_path / "strategy.json"
    strategy.save(strategy_path)
    model_loads = 0

    def load_model(_self: MixedPrecisionPlannerCLI) -> nn.Module:
        nonlocal model_loads
        model_loads += 1
        return workflow.factory()

    monkeypatch.setattr(MixedPrecisionPlannerCLI, "_load_model", load_model)
    monkeypatch.setattr(planner_cli, "get_tokenizer", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        planner_cli,
        "fingerprint_tokenizer",
        lambda _tokenizer: workflow.calibration.tokenizer_fingerprint,
    )
    monkeypatch.setattr(planner_cli, "materialize_calibration_tokens", lambda *_args, **_kwargs: workflow.calibration)
    monkeypatch.setattr(planner_cli, "materialize_eval_tokens", lambda *_args, **_kwargs: workflow.ppl)

    run_cli(
        [
            "run",
            "--strategy",
            str(strategy_path),
            "--model-dir",
            "model",
            "--device",
            "cpu",
            "--output-dir",
            str(tmp_path),
        ]
    )

    assert model_loads == 1 + strategy.search.num_candidates


def _run_tiny_qwen3_e2e(
    tmp_path: Path,
    device: str | torch.device,
    *,
    budget: float = 8.5,
    num_candidates: int = 1,
    schemes: list[str] | None = None,
) -> tuple[Candidates, MixedPrecisionPlan]:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(41)
    config = Qwen3Config(
        vocab_size=16,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        max_position_embeddings=2048,
        tie_word_embeddings=True,
    )
    source = Qwen3ForCausalLM(config).to(device=device, dtype=torch.bfloat16).eval()
    source_state = copy.deepcopy(source.state_dict())
    strategy = make_strategy(str(tmp_path), budget=budget, num_candidates=num_candidates, schemes=schemes)
    planner = MixedPrecisionPlanner(strategy)
    space = planner.decision_space(source)
    profile = planner.sensitivity_profile(source, space)
    candidates = planner.search(space, profile)
    calibration, ppl = make_tokens()

    def factory() -> nn.Module:
        model = Qwen3ForCausalLM(config).to(device=device, dtype=torch.bfloat16).eval()
        model.load_state_dict(source_state)
        return model

    device_name = str(device)
    selection_model_factory = prepend_model(source, factory)
    del source
    plan = planner.select_best_plan(selection_model_factory, space, candidates, calibration, ppl, device=device_name)
    qconfig = planner.build_qconfig_from_plan(space, plan)
    assert qconfig.layer_quant_config
    # The planner ends at the QConfig; Quark quantizes, exports and reloads it unchanged.
    export_dir = tmp_path / "exported"
    model = factory()
    try:
        audited = planner.build_qconfig(model, space, plan)
        assert qconfig_semantic_hash(audited) == qconfig_semantic_hash(qconfig)
        quantizer = ModelQuantizer(qconfig)
        model = quantizer.quantize_model(model, calibration.to_dataloader(device_name))
        model = quantizer.freeze(model)
        probe = torch.tensor([ppl.sequences[0][:256]], device=device_name)
        with torch.no_grad():
            quantized_logits = model(probe).logits.float().cpu()
        export_safetensors(
            model=model,
            output_dir=export_dir,
            custom_mode="quark",
            weight_format="real_quantized",
            pack_method="reorder",
        )
    finally:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    reloaded = import_model_from_safetensors(
        model=None, model_dir=str(export_dir), multi_device=False, attn_implementation="eager", device=device_name
    )
    assert qconfig_semantic_hash(reloaded.quant_config) == qconfig_semantic_hash(qconfig)
    assert not any(tensor.is_meta for tensor in (*reloaded.parameters(), *reloaded.buffers()))
    assert measure_ppl(HfMetricRuntime(reloaded, device_name), ppl).value > 0
    # The real-quantized export must reload to the model Quark quantized, not just to some finite model.
    with torch.no_grad():
        reloaded_logits = reloaded(probe).logits.float().cpu()
    torch.testing.assert_close(reloaded_logits, quantized_logits, rtol=1e-2, atol=1e-2)
    return candidates, plan


def test_tiny_qwen3_quantize_export_and_fresh_reload(tmp_path: Path) -> None:
    _run_tiny_qwen3_e2e(tmp_path, "cpu")


@require_torch_cuda
def test_tiny_qwen3_gpu_end_to_end(tmp_path: Path) -> None:
    _run_tiny_qwen3_e2e(tmp_path, torch_device)


@require_torch_cuda
def test_tiny_qwen3_mxfp4_gpu_end_to_end(tmp_path: Path) -> None:
    candidates, plan = _run_tiny_qwen3_e2e(tmp_path, torch_device, budget=4.25, num_candidates=2)

    assert len(candidates.payload.candidates) == len(plan.payload.evaluations) == 2
    assert all(candidate.effective_bits == pytest.approx(4.25) for candidate in candidates.payload.candidates)
    quantized_schemes = {
        entry.scheme
        for candidate in candidates.payload.candidates
        for entry in candidate.assignment
        if entry.scheme != "native"
    }
    assert quantized_schemes == {"mxfp4_fp8", "mxfp4"}
    assert all(evaluation.status is CandidateEvaluationStatus.SUCCEEDED for evaluation in plan.payload.evaluations)


def _quantized_schemes(candidates: Candidates) -> set[str]:
    return {
        entry.scheme
        for candidate in candidates.payload.candidates
        for entry in candidate.assignment
        if entry.scheme != "native"
    }


def test_tiny_qwen3_mxfp8_export_and_fresh_reload(tmp_path: Path) -> None:
    # MXFP8 activation QDQ has a CPU path, unlike MXFP4.
    candidates, plan = _run_tiny_qwen3_e2e(tmp_path, "cpu", budget=8.25, schemes=["mxfp8_e4m3"])

    assert candidates.payload.candidates[0].effective_bits == pytest.approx(8.25)
    assert _quantized_schemes(candidates) == {"mxfp8_e4m3"}
    assert plan.payload.evaluations[0].status is CandidateEvaluationStatus.SUCCEEDED


@require_torch_cuda
def test_tiny_qwen3_mxfp4_mxfp8_gpu_end_to_end(tmp_path: Path) -> None:
    candidates, plan = _run_tiny_qwen3_e2e(tmp_path, torch_device, budget=6.25, schemes=["mxfp4", "mxfp8_e4m3"])

    candidate = candidates.payload.candidates[0]
    assert 4.25 < candidate.effective_bits <= 6.25
    assert _quantized_schemes(candidates) == {"mxfp4", "mxfp8_e4m3"}
    assert plan.payload.evaluations[0].status is CandidateEvaluationStatus.SUCCEEDED
