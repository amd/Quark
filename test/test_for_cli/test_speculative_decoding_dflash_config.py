#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""CPU-only tests for the DSpark and DFlash2 typed config, recipes, geometry, rendered TorchSpec YAML and CLI dispatch.
Optional real-artifact checks (QSD_QWEN3_4B_DIR, QSD_TORCHSPEC_DIR, QSD_TORCHSPEC_TEST_IMAGE, QSD_QWEN3_8_27B_DIR) skip when absent."""

from __future__ import annotations

import ast
import dataclasses
import getpass
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import yaml

from quark.experimental.speculative_decoding import config as qcfg
from quark.experimental.speculative_decoding import run as run_module
from quark.experimental.speculative_decoding import setup as setup_cli
from quark.experimental.speculative_decoding import torchspec_runner
from quark.experimental.speculative_decoding.dflash_family import (
    find_assets,
    geometry,
    lineage,
    pins,
    settings,
    targets,
)
from quark.experimental.speculative_decoding.dflash_family import train_config as tcfg

REPO_ROOT = Path(__file__).resolve().parents[2]
METHODS = ("dspark", "dflash2")
ORCHESTRATOR = "quark.experimental.speculative_decoding.dflash_family.orchestrator"
SETUP_ENV = "quark.experimental.speculative_decoding.dflash_family.setup_env"

# The public Qwen/Qwen3-4B config.json at the pinned revision.
QWEN3_4B_CONFIG: dict[str, Any] = {
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 2560,
    "initializer_range": 0.02,
    "intermediate_size": 9728,
    "max_position_embeddings": 40960,
    "max_window_layers": 36,
    "model_type": "qwen3",
    "num_attention_heads": 32,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 1000000,
    "sliding_window": None,
    "tie_word_embeddings": True,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.51.0",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 151936,
}
_LAYER_TENSORS = (
    "input_layernorm.weight",
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "post_attention_layernorm.weight",
    "self_attn.k_norm.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_norm.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
)


def _weight_map(num_layers: int = 36, *, lm_head: bool = False, norm: bool = True) -> dict[str, str]:
    weights = {
        f"model.layers.{i}.{name}": "model-00001-of-00003.safetensors"
        for i in range(num_layers)
        for name in _LAYER_TENSORS
    }
    weights["model.embed_tokens.weight"] = "model-00001-of-00003.safetensors"
    if norm:
        weights["model.norm.weight"] = "model-00003-of-00003.safetensors"
    if lm_head:
        weights["lm_head.weight"] = "model-00003-of-00003.safetensors"
    return weights


def _write_snapshot(
    root: Path,
    *,
    config: dict[str, Any] | None = None,
    weight_map: dict[str, str] | None = None,
    last_token_id: int = 151668,
) -> Path:
    """A metadata-only Qwen3-4B snapshot: config, index and tokenizer id ranges."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps(config or QWEN3_4B_CONFIG), encoding="utf-8")
    index = {"metadata": {"total_size": 8044936192}, "weight_map": weight_map or _weight_map()}
    (root / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    added = {str(i): {"content": f"<special_{i}>", "special": True} for i in range(151643, last_token_id + 1)}
    (root / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": added}), encoding="utf-8")
    (root / "vocab.json").write_text(json.dumps({"!": 0, "a": 151642}), encoding="utf-8")
    return root


@pytest.fixture
def snapshot(tmp_path: Path) -> Path:
    return _write_snapshot(tmp_path / "models" / "Qwen3-4B")


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, str]:
    """Isolate cache/models environment overrides from the caller's shell."""
    for name in (pins.CACHE_DIR_ENV, pins.MODELS_DIR_ENV, "QUARK_EAGLE3_CACHE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    return {}


def _cfg(method: str, snapshot: Path, run_root: Path, *overrides: str) -> dict[str, Any]:
    return run_module.load_config(
        f"recipes/{method}_qwen3_4b.yaml",
        [f"model.target_model_path={snapshot}", f"training.output_dir={run_root}", *overrides],
    )


def _resolve(method: str, snapshot: Path, run_root: Path, *overrides: str) -> settings.ResolvedRun:
    return settings.resolve(_cfg(method, snapshot, run_root, *overrides), environ={})


def _lineage_path(method: str, run_root: Path, lineage_id: str) -> Path:
    """``execution.run_dir`` is the path of the lineage directory under the run root."""
    return run_root / method / "lineages" / lineage_id


def _lineage_overrides(method: str, run_root: Path, lineage_id: str) -> tuple[str, ...]:
    return (f"execution.run_dir={_lineage_path(method, run_root, lineage_id)}",)


# --- typed config ---------------------------------------------------------------


def test_block_semantics_give_seven_proposals() -> None:
    dspark, dflash2 = qcfg.DSPARK_QWEN3_4B_PLAN, qcfg.DFLASH2_QWEN3_4B_PLAN
    # DSpark: every slot of [anchor, MASK x 6] is a proposal -- no off-by-one.
    assert dspark.block_size == dspark.num_speculative_tokens == dspark.proposals_per_block == 7
    # DFlash2: the anchor is not a proposal.
    assert dflash2.block_size == 8
    assert dflash2.num_speculative_tokens == dflash2.proposals_per_block == dflash2.block_size - 1 == 7
    assert (dspark.vllm_method, dflash2.vllm_method) == ("dspark", "dflash")
    assert dspark.target_layer_ids == dflash2.target_layer_ids == (1, 9, 17, 25, 33)
    assert dspark.mask_token_id == dflash2.mask_token_id == 151669


def test_plan_recipes_match_the_plan_hyperparameters() -> None:
    dspark, dflash2 = qcfg.DSPARK_QWEN3_4B_PLAN, qcfg.DFLASH2_QWEN3_4B_PLAN
    assert (dspark.ce_loss_alpha, dspark.l1_loss_alpha, dspark.confidence_head_alpha) == (0.1, 0.9, 1.0)
    assert (dspark.loss_decay_gamma, dspark.markov_rank, dspark.markov_head_type) == (4.0, 256, "vanilla")
    assert (dflash2.conv_kernel_size, dflash2.conv_group_size) == (2, 16)
    assert (dflash2.selector_rank, dflash2.selector_top_k, dflash2.loss_decay_gamma) == (256, 16, 4.0)
    assert (dflash2.ce_loss_alpha, dflash2.l1_loss_alpha, dflash2.selector_loss_alpha) == (0.1, 0.45, 1.0)
    assert dflash2.store_last_hidden_states is True
    training = qcfg.DFLASH_TRAINING_PLAN
    assert (training.learning_rate, training.min_lr, training.weight_decay) == (6e-4, 0.0, 0.0)
    assert (training.lr_decay_style, training.max_grad_norm, training.attention_backend) == (
        "cosine",
        1.0,
        "flex_attention",
    )
    assert (qcfg.DSPARK_DATA_PLAN.max_seq_length, qcfg.DFLASH2_DATA_PLAN.max_seq_length) == (4096, 8192)
    assert qcfg.DSPARK_DATA_PLAN.min_loss_tokens == qcfg.DFLASH2_DATA_PLAN.min_loss_tokens == 32
    assert qcfg.DFLASH2_DATA_PLAN.pilot_size == 20_000
    assert (qcfg.DSPARK_DATA_PLAN.gate_suite_decontamination, qcfg.DFLASH2_DATA_PLAN.gate_suite_decontamination) == (
        "record",
        "remove",
    )


def test_quality_is_reported_without_a_threshold() -> None:
    # AL is reported only: the quality gate holds the sampling and no floor, ratio or rule.
    assert [field.name for field in dataclasses.fields(qcfg.QualityGate)] == ["temperature"]
    for spec in (qcfg.DSPARK_GATE_SPEC, qcfg.DSPARK_FIXED_GATE_SPEC, qcfg.DFLASH2_GATE_SPEC):
        assert spec.quality == qcfg.QualityGate(temperature=0.0)
        assert not hasattr(spec.quality, "threshold")
    assert qcfg.DFLASH2_GATE_SPEC.control_remeasure is None


def test_speed_correctness_and_control_gates_match_the_plan() -> None:
    for spec in (qcfg.DSPARK_GATE_SPEC, qcfg.DFLASH2_GATE_SPEC):
        speed = spec.speed
        assert speed.concurrency == (1, 8, 32)
        assert [speed.min_speedup(c) for c in (1, 8, 32)] == [1.30, 1.10, 1.00]
        assert speed.c1_target_speedup == 1.35
        assert (spec.max_tokens, speed.max_tokens, speed.prompts) == (2048, 1024, 320)
        assert spec.suite == qcfg.DFLASH_DEFAULT_EVAL_SUITE == "spec-bench"
        for removed in ("suite_tasks", "suite_rows", "humaneval_in_macro", "first_turn_only"):
            assert not hasattr(spec, removed)
        with pytest.raises(ValueError, match="no speed gate"):
            speed.min_speedup(4)
        approved = dataclasses.replace(speed, c32_report_only=True, c32_report_only_approval="user, 2026-10-14")
        assert approved.min_speedup(32) is None
        correctness = spec.correctness
        assert (correctness.max_divergence_margin_nats, correctness.top_logprobs, correctness.gsm8k_rows) == (
            1.0,
            5,
            1319,
        )
        # Hard failure needs significance AND a real drop; either alone warns.
        assert correctness.mcnemar_verdict(0.005, 1.2) == "fail"
        assert correctness.mcnemar_verdict(0.005, 0.8) == "warn"
        assert correctness.mcnemar_verdict(0.2, 0.6) == "warn"
        assert correctness.mcnemar_verdict(0.03, 0.1) == "warn"
        assert correctness.mcnemar_verdict(0.2, 0.4) == "pass"
    control = qcfg.DSPARK_GATE_SPEC.control_remeasure
    assert control is not None and (control.rows, control.tolerance) == (300, 0.03)


def test_stage_budget_counts_n_epoch_passes_over_the_kept_rows() -> None:
    def budget(n_epoch: int, rows: int, gbs: int) -> qcfg.StageBudget:
        return qcfg.StageBudget(n_epoch=n_epoch, train_rows=rows, global_batch_size=gbs, warmup_ratio=0.04)

    one = budget(1, 618_000, 128)
    assert (one.steps_per_epoch, one.num_train_steps, one.cumulative_sample_passes) == (4828, 4828, 4828 * 128)
    three = budget(3, 852_398, 120)
    assert (three.steps_per_epoch, three.num_train_steps) == (852_398 // 120, 3 * (852_398 // 120))
    # TorchSpec floors the rows per epoch to whole batches and clamps to one step.
    assert budget(5, 10, 128).steps_per_epoch == 1 and budget(5, 10, 128).num_train_steps == 5
    assert budget(100, 618_000, 128).num_train_steps == 482_800


def test_existing_eagle3_config_classes_are_unchanged() -> None:
    spec = qcfg.SpecConfig()
    assert (spec.method, spec.aux_hidden_layers, spec.ttt_length) == ("eagle3", [2, -3, -1], 7)
    run = qcfg.TorchSpecRunConfig()
    assert (run.profile, run.cache_dir, run.image) == (
        "full",
        qcfg.default_cache_dir("eagle3"),
        "quark-specdec-rocm:latest",
    )
    assert (run.min_speedup, run.min_served_al, run.num_prompts) == (1.25, 2.35, 150_000)
    train = qcfg.TrainConfig()
    assert (train.learning_rate, train.warmup_ratio, train.output_dir) == (1e-4, 0.02, "ckpts/eagle3")
    assert qcfg.DataConfig().max_seq_length == 4096
    assert not dataclasses.fields(qcfg.TorchSpecRunConfig)[0].metadata


def test_new_settings_classes_are_frozen_and_have_no_defaults() -> None:
    for cls in (
        qcfg.DSparkSettings,
        qcfg.DFlash2Settings,
        qcfg.DFlashTargetModelSettings,
        qcfg.DFlashDataSettings,
        qcfg.DFlashTrainingSettings,
        qcfg.GateSpec,
        qcfg.StageBudget,
        qcfg.TrainingTopology,
    ):
        assert cls.__dataclass_params__.frozen  # type: ignore[attr-defined]
        # Only the shuffle switch has a default (on, TorchSpec's dataloader behaviour).
        defaulted = {field.name for field in dataclasses.fields(cls) if field.default is not dataclasses.MISSING}
        assert defaulted <= {"shuffle_dataset"}, (cls, defaulted)
    with pytest.raises(dataclasses.FrozenInstanceError):
        qcfg.DFLASH2_QWEN3_4B_PLAN.block_size = 16  # type: ignore[misc]


# --- pins -----------------------------------------------------------------------


def test_pins_match_the_frozen_prerequisites() -> None:
    assert pins.TORCHSPEC_COMMIT == "076a738fdd7e64be1495338f055e8188784633c4"
    assert pins.VLLM_BASE_REF == (
        "vllm/vllm-openai-rocm:nightly-rocm100-77154ca6116ae34cbfe314beef1016bde9b63989"
        "@sha256:7164f874815b44cfd639126cee25d80a5c4872a6f8e59c4495a2b172cc7e5d15"
    )
    assert (
        pins.QWEN3_4B_REVISION == qcfg.DFLASH_TARGET_MODEL_PLAN.revision == "1cfa9a7208912126459214e8b04321603b3df60c"
    )
    assert pins.DEEPSPEC_COMMIT == "005e03b81cec38b7da6399833d609ee89a2587f2"
    assert pins.SPEC_BENCH_COMMIT == "fd2c1cd7d2201ef71db4c5f4e455008f017967bf"
    assert pins.SPEC_BENCH_REPO.removesuffix(".git").endswith("hemingkx/Spec-Bench")
    assert pins.DEFAULT_CACHE_DIR == "~/.cache/amd-quark/dflash-family" and pins.CACHE_DIR_ENV == "QUARK_DFLASH_CACHE"
    assert pins.DERIVED_IMAGE_REPO == "quark-specdec-dflash-rocm"
    # EAGLE-3 keeps its own TorchSpec pin.
    assert setup_cli._DEFAULT_TORCHSPEC_COMMIT.startswith("d230a3f")
    assert set(pins.QWEN3_4B_FILE_SHA256) >= {"config.json", "model.safetensors.index.json", "tokenizer.json"}


def test_derived_image_tag_is_content_addressed() -> None:
    lock = pins.TORCHSPEC_DEPS_LOCK_SHA256
    payload = f"{pins.VLLM_BASE_DIGEST}|{pins.TORCHSPEC_COMMIT}|{lock}".encode()
    assert pins.derived_image_tag() == hashlib.sha256(payload).hexdigest()[:16]
    assert pins.derived_image_ref() == f"quark-specdec-dflash-rocm:{pins.derived_image_tag()}"
    assert pins.derived_image_tag("0" * 64) != pins.derived_image_tag()
    assert pins.derived_image_labels() == {
        "qsd.base_digest": pins.VLLM_BASE_DIGEST,
        "qsd.torchspec_commit": pins.TORCHSPEC_COMMIT,
        "qsd.deps_lock_sha256": lock,
    }


# --- recipes and strict resolution ------------------------------------------------


@pytest.mark.parametrize("method", METHODS)
def test_packaged_recipe_resolves_from_any_cwd(
    method: str, snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env: dict[str, str]
) -> None:
    monkeypatch.chdir(tmp_path)
    run = _resolve(method, snapshot, tmp_path / "run")
    assert run.method == method and run.stage.n_epoch == 2
    # The packaged default trains only; export and eval are separate runs on its lineage.
    assert run.phases == ("data", "controls", "gate", "train")
    assert run.num_speculative_tokens == 7
    assert run.vllm_method == ("dspark" if method == "dspark" else "dflash")
    assert run.paths.base_model_dir == snapshot.resolve()
    assert run.paths.method_root == (tmp_path / "run" / method).resolve()
    assert run.paths.cache_dir == Path(pins.DEFAULT_CACHE_DIR).expanduser().resolve()
    assert run.stage.global_batch_size == 128 and run.stage.num_train_steps == 2 * (618_000 // 128)
    assert run.deviations == ()
    assert run.gate == (qcfg.DSPARK_GATE_SPEC if method == "dspark" else qcfg.DFLASH2_GATE_SPEC)
    json.dumps(run.as_dict())  # JSON-ready for reports


def test_recipes_carry_only_the_hub_id_and_revision(clean_env: dict[str, str]) -> None:
    for method in METHODS:
        raw = yaml.safe_load((Path(run_module.__file__).parent / "recipes" / f"{method}_qwen3_4b.yaml").read_text())
        assert raw["model"]["target_model_path"] == "Qwen/Qwen3-4B"
        assert raw["model"]["revision"] == pins.QWEN3_4B_REVISION
        assert raw["model"]["initial_draft_model_path"] is None
        assert raw["training"]["output_dir"] is None
        text = (Path(run_module.__file__).parent / "recipes" / f"{method}_qwen3_4b.yaml").read_text()
        assert "/home/" not in text


def test_recipe_needs_a_local_snapshot_at_run_time(tmp_path: Path, clean_env: dict[str, str]) -> None:
    cfg = run_module.load_config("recipes/dflash2_qwen3_4b.yaml", [f"training.output_dir={tmp_path}"])
    with pytest.raises(ValueError, match="--base_model"):
        settings.resolve(cfg, environ={})
    with pytest.raises(ValueError, match="not a local directory"):
        settings.resolve({**cfg, "model": {**cfg["model"], "target_model_path": str(tmp_path / "nowhere")}}, environ={})
    # The hub id resolves inside models_dir (recipe key or environment).
    snapshot = _write_snapshot(tmp_path / "models" / "Qwen3-4B")
    via_key = run_module.load_config(
        "recipes/dflash2_qwen3_4b.yaml",
        [f"training.output_dir={tmp_path / 'run'}", f"execution.models_dir={tmp_path / 'models'}"],
    )
    assert settings.resolve(via_key, environ={}).paths.base_model_dir == snapshot.resolve()
    via_env = settings.resolve(cfg, environ={pins.MODELS_DIR_ENV: str(tmp_path / "models")})
    assert via_env.paths.base_model_dir == snapshot.resolve()
    (snapshot / "config.json").unlink()
    with pytest.raises(ValueError, match="no config.json"):
        settings.resolve(via_key, environ={})


def test_run_root_is_required(snapshot: Path, clean_env: dict[str, str]) -> None:
    cfg = run_module.load_config("recipes/dspark_qwen3_4b.yaml", [f"model.target_model_path={snapshot}"])
    with pytest.raises(ValueError, match="training.output_dir is required"):
        settings.resolve(cfg, environ={})


@pytest.mark.parametrize("method", METHODS)
def test_data_source_manifest_is_a_packaged_name(
    method: str, snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env: dict[str, str]
) -> None:
    run = _resolve(method, snapshot, tmp_path)
    packaged = find_assets() / settings.DATA_SOURCES_DIR / run.data.source_manifest
    assert packaged.is_file(), packaged
    outside = tmp_path / "reviewed.yaml"
    outside.write_text("version: 1\n", encoding="utf-8")
    for value, message in (
        (str(outside), "must name a packaged data-source manifest"),
        ("data_sources/x.yaml", "must name a packaged data-source manifest"),
        ("not_there.yaml", "is not in dflash_family/common/scripts/data_sources"),
    ):
        with pytest.raises(ValueError, match=message):
            _resolve(method, snapshot, tmp_path, f"data.source_manifest={value}")
    if method == "dspark":
        # DSpark's data source is fixed: another packaged manifest contradicts the plan.
        assets = tmp_path / "assets"
        (assets / settings.DATA_SOURCES_DIR).mkdir(parents=True)
        (assets / settings.DATA_SOURCES_DIR / "other_mixture.yaml").write_text("version: 1\n", encoding="utf-8")
        monkeypatch.setattr(settings, "find_assets", lambda: assets)
        with pytest.raises(ValueError, match="contradicts the plan value"):
            _resolve(method, snapshot, tmp_path, "data.source_manifest=other_mixture.yaml")
    else:
        # The algorithms never share data: DFlash2 never borrows DSpark's.
        with pytest.raises(ValueError, match="never DSpark's"):
            _resolve(method, snapshot, tmp_path, "data.source_manifest=dspark_open_perfectblend.yaml")


def test_dflash2_mixture_may_be_revised_after_the_pilot(
    snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env: dict[str, str]
) -> None:
    assets = tmp_path / "assets"
    sources = assets / settings.DATA_SOURCES_DIR
    sources.mkdir(parents=True)
    for name in ("dflash2_mixture_v1.yaml", "dflash2_mixture_frozen.yaml"):
        (sources / name).write_text("version: 1\n", encoding="utf-8")
    monkeypatch.setattr(settings, "find_assets", lambda: assets)
    revised = _resolve("dflash2", snapshot, tmp_path, "data.source_manifest=dflash2_mixture_frozen.yaml")
    assert revised.deviations == (
        "data.source_manifest='dflash2_mixture_frozen.yaml' (plan 'dflash2_mixture_v1.yaml')",
    )
    assert revised.recipe_sha256 != _resolve("dflash2", snapshot, tmp_path).recipe_sha256


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("execution.profile=quick", r"execution.profile is removed; the run length is training.n_epoch"),
        ("execution.profile=full-r1", r"execution.profile is removed"),
        ("execution.approved_continue=true", r"execution.approved_continue is removed"),
        ("execution.max_retries=2", r"execution.max_retries is removed"),
        ("execution.c_adjudication=/x.json", r"execution.c_adjudication is removed"),
        ("budgets.quick.extra=1", r"'budgets' is removed; set training.n_epoch"),
        ("data.prefix_sizes=[2000]", r"data.prefix_sizes is removed"),
    ],
)
def test_the_profile_api_is_gone_with_a_pointer_to_its_replacement(
    method: str, override: str, message: str, snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match=message):
        _resolve(method, snapshot, tmp_path, override)


@pytest.mark.parametrize(
    ("method", "override", "message"),
    [
        ("dspark", "dspark.blok_size=7", "unknown key dspark.blok_size"),
        ("dflash2", "dflash2.blok_size=7", "unknown key dflash2.blok_size"),
        ("dflash2", "dflash2.sample_from_anchor=true", "unknown key dflash2.sample_from_anchor"),
        ("dspark", "execution.image=foo", "unknown key execution.image"),
        ("dflash2", "execution.image=foo", "unknown key execution.image"),
        ("dspark", "training.num_epochs=2", "unknown key training.num_epochs"),
        ("dflash2", "training.num_epochs=2", "unknown key training.num_epochs"),
        ("dspark", "eagle.ttt_length=7", "unknown section 'eagle'"),
        ("dflash2", "eagle.ttt_length=7", "unknown section 'eagle'"),
        ("dspark", "dflash2.block_size=8", "belongs to the other algorithm"),
        ("dflash2", "dspark.block_size=7", "belongs to the other algorithm"),
        ("dspark", "training.n_epochs=2", "unknown key training.n_epochs"),
        ("dflash2", "training.n_epochs=2", "unknown key training.n_epochs"),
        ("dspark", "gate.speed.extra=1", "gate.speed: unknown extra"),
        ("dflash2", "gate.speed.extra=1", "gate.speed: unknown extra"),
        ("dspark", "data.generation.temp=0.7", "data.generation: unknown temp"),
        ("dflash2", "data.generation.temp=0.7", "data.generation: unknown temp"),
        ("dspark", "topology.gpus=8", "unknown key topology.gpus"),
        ("dflash2", "topology.gpus=8", "unknown key topology.gpus"),
    ],
)
def test_unknown_keys_are_errors(
    method: str, override: str, message: str, snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match=message):
        _resolve(method, snapshot, tmp_path, override)


@pytest.mark.parametrize(
    ("method", "section", "key"),
    [
        ("dspark", "dspark", "block_size"),
        ("dspark", "dspark", "l1_loss_alpha"),
        ("dflash2", "dflash2", "block_size"),
        ("dflash2", "dflash2", "l1_loss_alpha"),
        ("dspark", "training", "learning_rate"),
        ("dflash2", "training", "learning_rate"),
        ("dspark", "training", "max_grad_norm"),
        ("dspark", "training", "n_epoch"),
        ("dflash2", "training", "n_epoch"),
        ("dspark", "training", "global_batch_size"),
        ("dflash2", "training", "warmup_ratio"),
        ("dspark", "data", "min_loss_tokens"),
        ("dflash2", "data", "min_loss_tokens"),
        ("dspark", "execution", "phases"),
        ("dspark", "model", "lm_head_key"),
        ("dspark", "serving", "vllm_method"),
        ("dflash2", "serving", "vllm_method"),
        ("dspark", "gate", "quality"),
        ("dflash2", "gate", "quality"),
    ],
)
def test_missing_critical_keys_never_fall_back(
    method: str, section: str, key: str, snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    cfg = _cfg(method, snapshot, tmp_path)
    del cfg[section][key]
    with pytest.raises(ValueError, match=rf"missing key {section}\.{key}"):
        settings.resolve(cfg, environ={})


def test_missing_nested_gate_key_never_falls_back(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    cfg = _cfg("dspark", snapshot, tmp_path)
    del cfg["gate"]["speed"]["c32_min_speedup"]
    with pytest.raises(ValueError, match="gate.speed: missing c32_min_speedup"):
        settings.resolve(cfg, environ={})


@pytest.mark.parametrize(
    ("method", "override", "message"),
    [
        ("dspark", "dspark.block_size=16", "dspark.block_size=16 contradicts the plan value 7"),
        ("dflash2", "dflash2.block_size=16", "dflash2.block_size=16 contradicts the plan value 8"),
        ("dspark", "dspark.num_speculative_tokens=6", "num_speculative_tokens=6 contradicts"),
        ("dflash2", "dflash2.num_speculative_tokens=6", "num_speculative_tokens=6 contradicts"),
        ("dflash2", "dflash2.num_speculative_tokens=8", "num_speculative_tokens=8 contradicts"),
        ("dflash2", "dflash2.mask_token_id=151668", "mask_token_id=151668 contradicts"),
        ("dspark", "dspark.markov_head_type=gated", "markov_head_type='gated' contradicts"),
        ("dflash2", "dflash2.store_last_hidden_states=false", "store_last_hidden_states=False contradicts"),
        ("dspark", "model.lm_head_key=lm_head.weight", "model.lm_head_key='lm_head.weight' contradicts"),
        ("dflash2", "model.lm_head_key=lm_head.weight", "model.lm_head_key='lm_head.weight' contradicts"),
        ("dspark", "model.revision=main", "model.revision='main' contradicts"),
        ("dflash2", "model.revision=main", "model.revision='main' contradicts"),
        ("dspark", "data.max_seq_length=8192", "data.max_seq_length=8192 contradicts"),
        ("dflash2", "data.max_seq_length=4096", "data.max_seq_length=4096 contradicts"),
        ("dflash2", "data.min_loss_tokens=16", "data.min_loss_tokens=16 contradicts"),
        ("dspark", "data.generation.temperature=0.0", "data.generation.temperature=0.0 contradicts"),
        ("dflash2", "data.generation.temperature=0.0", "data.generation.temperature=0.0 contradicts"),
        ("dspark", "data.generation.enable_thinking=true", "enable_thinking=True contradicts"),
        ("dflash2", "data.generation.enable_thinking=true", "enable_thinking=True contradicts"),
        ("dspark", "training.attention_backend=sdpa", "attention_backend='sdpa' contradicts"),
        ("dflash2", "training.attention_backend=sdpa", "attention_backend='sdpa' contradicts"),
        ("dspark", "training.lr_decay_style=WSD", "lr_decay_style='WSD' contradicts"),
        ("dflash2", "training.lr_decay_style=WSD", "lr_decay_style='WSD' contradicts"),
        ("dflash2", "serving.vllm_method=eagle", "serving.vllm_method='eagle' contradicts"),
        ("dspark", "gate.quality.temperature=0.7", "gate.quality.temperature=0.7 contradicts the plan value"),
        ("dflash2", "gate.quality.al_floor=4.0", "unknown key gate.quality.al_floor|unknown al_floor"),
        ("dspark", "gate.max_tokens=1024", "the evaluation protocol is fixed"),
        ("dspark", "gate.speed.c1_min_speedup=1.2", "gate.speed.c1_min_speedup=1.2 contradicts"),
        ("dflash2", "gate.speed.c1_min_speedup=1.2", "gate.speed.c1_min_speedup=1.2 contradicts"),
        ("dspark", "gate.control_remeasure.tolerance=0.05", "gate.control_remeasure.tolerance=0.05"),
        ("dspark", "gate.correctness.mcnemar_fail_p=0.05", "gate.correctness.mcnemar_fail_p=0.05"),
        ("dflash2", "gate.correctness.mcnemar_fail_p=0.05", "gate.correctness.mcnemar_fail_p=0.05"),
        ("dspark", "gate.speed.c32_report_only=true", "c32_report_only_approval naming who approved"),
        ("dflash2", "gate.speed.c32_report_only=true", "c32_report_only_approval naming who approved"),
        ("dspark", "data.dev_size=64", "data.dev_size=64 contradicts the plan value 512"),
        ("dflash2", "data.max_seq_length=4096", "data.max_seq_length=4096 contradicts the plan value 8192"),
        ("dspark", "topology.extractors=5", "not a planned split"),
        ("dflash2", "topology.extractors=5", "not a planned split"),
    ],
)
def test_plan_invariants_cannot_be_overridden(
    method: str, override: str, message: str, snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match=message.replace("(", r"\(").replace(")", r"\)")):
        _resolve(method, snapshot, tmp_path, override)


def test_dspark_and_dflash2_use_independent_frozen_values(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    # A DFlash2 value is a contradiction in a DSpark recipe, and vice versa.
    with pytest.raises(ValueError, match="gate.control_remeasure=None contradicts"):
        _resolve("dspark", snapshot, tmp_path, "gate.control_remeasure=null")
    with pytest.raises(ValueError, match="data.gate_suite_decontamination='record' contradicts"):
        _resolve("dflash2", snapshot, tmp_path, "data.gate_suite_decontamination=record")


def test_tunables_are_recorded_as_deviations_and_change_the_recipe_identity(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    base = _resolve("dspark", snapshot, tmp_path)
    pure_ce = _resolve("dspark", snapshot, tmp_path, "dspark.l1_loss_alpha=0.0", "training.learning_rate=3e-4")
    assert pure_ce.algorithm.l1_loss_alpha == 0.0
    assert pure_ce.deviations == (
        "dspark.l1_loss_alpha=0.0 (plan 0.9)",
        "training.learning_rate=0.0003 (plan 0.0006)",
    )
    assert pure_ce.recipe_sha256 != base.recipe_sha256
    with pytest.raises(ValueError, match="markov_rank must be >= 1"):
        _resolve("dspark", snapshot, tmp_path, "dspark.markov_rank=0")
    with pytest.raises(ValueError, match="needs ce_loss_alpha or l1_loss_alpha"):
        _resolve("dspark", snapshot, tmp_path, "dspark.l1_loss_alpha=0.0", "dspark.ce_loss_alpha=0.0")


def test_dflash2_tunables_are_recorded_as_deviations(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    base = _resolve("dflash2", snapshot, tmp_path)
    pure_ce = _resolve("dflash2", snapshot, tmp_path, "dflash2.l1_loss_alpha=0.0", "training.learning_rate=3e-4")
    assert pure_ce.algorithm.l1_loss_alpha == 0.0
    assert pure_ce.deviations == (
        "dflash2.l1_loss_alpha=0.0 (plan 0.45)",
        "training.learning_rate=0.0003 (plan 0.0006)",
    )
    assert pure_ce.recipe_sha256 != base.recipe_sha256
    with pytest.raises(ValueError, match="selector_loss_alpha must be a positive number"):
        _resolve("dflash2", snapshot, tmp_path, "dflash2.selector_loss_alpha=0")
    with pytest.raises(ValueError, match="needs ce_loss_alpha or l1_loss_alpha"):
        _resolve("dflash2", snapshot, tmp_path, "dflash2.l1_loss_alpha=0.0", "dflash2.ce_loss_alpha=0.0")


def test_recipe_identity_ignores_runtime_inputs(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    other = _write_snapshot(tmp_path / "elsewhere" / "Qwen3-4B")
    base = _resolve("dflash2", snapshot, tmp_path / "a")
    other_run = _resolve(
        "dflash2",
        other,
        tmp_path / "b",
        "training.n_epoch=7",
        "training.global_batch_size=70",
        "topology.extractors=3",
        "topology.trainers=5",
        "execution.phases=train,export",
        "training.save_interval_minutes=30.0",
    )
    # The run length and batch are the run's, not the recipe's: they never change the lineage identity.
    assert base.recipe_sha256 == other_run.recipe_sha256
    assert base.recipe_sha256 != _resolve("dflash2", snapshot, tmp_path, "training.seed=1").recipe_sha256
    assert base.recipe_sha256 != _resolve("dflash2", snapshot, tmp_path, "training.warmup_ratio=0.05").recipe_sha256
    assert base.recipe_sha256 != _resolve("dspark", snapshot, tmp_path).recipe_sha256
    assert "phases" in base.recipe()["execution"] and base.recipe()["training"]["output_dir"]


def test_yaml_exponent_without_dot_is_rejected(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    cfg = _cfg("dflash2", snapshot, tmp_path)
    cfg["training"]["learning_rate"] = yaml.safe_load("lr: 6e-4")["lr"]  # YAML 1.1 reads a string
    with pytest.raises(ValueError, match="write exponents as 6.0e-4"):
        settings.resolve(cfg, environ={})
    cfg["training"]["learning_rate"] = True
    with pytest.raises(ValueError, match="must be a number"):
        settings.resolve(cfg, environ={})


def test_lineage_request_takes_the_path_of_a_lineage_directory(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    lineage_id = "dflash2-20261014T000000Z-a1"
    path = _lineage_path("dflash2", tmp_path, lineage_id)
    run = _resolve("dflash2", snapshot, tmp_path, f"execution.run_dir={path}")
    assert run.lineage == qcfg.LineageRequest(lineage_id)
    # A trailing slash names the same directory.
    assert _resolve("dflash2", snapshot, tmp_path, f"execution.run_dir={path}/").lineage.lineage_id == lineage_id
    assert _resolve("dflash2", snapshot, tmp_path).lineage == qcfg.LineageRequest(None)
    # A bare id, a bad name, or a directory elsewhere is not a run of this training.output_dir.
    for bad in (lineage_id, "../escape", "123", "a/b"):
        with pytest.raises(
            ValueError, match="execution.run_dir must be the path|is not a run of this training.output_dir"
        ):
            _resolve("dflash2", snapshot, tmp_path, f"execution.run_dir={bad}")
    elsewhere = tmp_path / "elsewhere" / "lineages" / lineage_id
    with pytest.raises(ValueError, match="is not a run of this training.output_dir"):
        _resolve("dflash2", snapshot, tmp_path, f"execution.run_dir={elsewhere}")
    other_method = _lineage_path("dspark", tmp_path, "dspark-20261014T000000Z-a1")
    with pytest.raises(ValueError, match="is not a run of this training.output_dir"):
        _resolve("dflash2", snapshot, tmp_path, f"execution.run_dir={other_method}")


def test_new_lineage_reason_is_gone(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="execution.new_lineage_reason is removed"):
        _resolve("dflash2", snapshot, tmp_path, "execution.new_lineage_reason=why")


@pytest.mark.parametrize("bad", ["0", "-1", "1.5", "True", "null", "abc"])
@pytest.mark.parametrize("method", METHODS)
def test_n_epoch_rejects_everything_but_a_positive_integer(
    method: str, bad: str, snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match=r"training\.n_epoch"):
        _resolve(method, snapshot, tmp_path, f"training.n_epoch={bad}")
    cfg = _cfg(method, snapshot, tmp_path)
    cfg["training"]["n_epoch"] = "3"
    with pytest.raises(ValueError, match="training.n_epoch must be an integer"):
        settings.resolve(cfg, environ={})
    cfg["training"]["n_epoch"] = True
    with pytest.raises(ValueError, match="training.n_epoch must be an integer"):
        settings.resolve(cfg, environ={})


@pytest.mark.parametrize("n_epoch", [1, 2, 3, 100])
@pytest.mark.parametrize("method", METHODS)
def test_any_positive_n_epoch_sets_the_run_length(
    method: str, n_epoch: int, snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve(method, snapshot, tmp_path, f"training.n_epoch={n_epoch}")
    assert run.stage.n_epoch == n_epoch and run.deviations == ()
    # Before the data phase pins the kept rows an epoch is bounded by the pool size.
    per_epoch = run.data.pool_size // run.stage.global_batch_size
    assert run.stage.steps_per_epoch == per_epoch and run.stage.num_train_steps == n_epoch * per_epoch
    assert run.as_dict()["stage"]["num_train_steps"] == n_epoch * per_epoch


def test_n_epoch_missing_from_a_recipe_is_an_error(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    cfg = _cfg("dspark", snapshot, tmp_path)
    del cfg["training"]["n_epoch"]
    with pytest.raises(ValueError, match=r"missing key training\.n_epoch"):
        settings.resolve(cfg, environ={})


@pytest.mark.parametrize("method", METHODS)
def test_pin_train_rows_pins_the_kept_rows_and_refuses_bad_counts(
    method: str, snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve(method, snapshot, tmp_path, "training.n_epoch=3")
    pinned = settings.pin_train_rows(run, 600_001)
    assert pinned.stage.train_rows == 600_001 and pinned.stage.steps_per_epoch == 600_001 // 128
    assert pinned.stage.num_train_steps == 3 * (600_001 // 128)
    assert settings.pin_train_rows(pinned, 600_001) is pinned
    assert settings.pin_train_rows(run, run.data.pool_size) is run
    for rows in (0, -5, run.data.pool_size + 1):
        with pytest.raises(ValueError, match="the finalized pool holds"):
            settings.pin_train_rows(run, rows)
    # 100 steps are the floor: 1 epoch over fewer than 100 batches is refused.
    floor_rows = qcfg.DFLASH_MIN_STEPS * run.stage.global_batch_size
    one = _resolve(method, snapshot, tmp_path, "training.n_epoch=1")
    assert settings.pin_train_rows(one, floor_rows).stage.num_train_steps == qcfg.DFLASH_MIN_STEPS
    with pytest.raises(ValueError, match=r"need(s)? >= 100|the plan needs >= 100"):
        settings.pin_train_rows(one, floor_rows - 1)


def test_a_run_below_the_step_floor_is_refused_at_resolution(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match="the plan needs >= 100"):
        _resolve("dflash2", snapshot, tmp_path, "training.n_epoch=1", "data.pool_size=10000")
    run = _resolve("dflash2", snapshot, tmp_path, "training.n_epoch=1", "data.pool_size=20000")
    assert run.stage.num_train_steps == 20000 // 128 and run.deviations == ("data.pool_size=20000 (plan 618000)",)


def test_exact_pool_belongs_to_the_tulu_plan_only(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    for method in METHODS:
        assert _resolve(method, snapshot, tmp_path).exact_pool is False


def test_default_phases_train_only_and_export_eval_are_separate_runs() -> None:
    root = Path(qcfg.__file__).parent / "recipes"
    for name in ("dspark_qwen3_4b", "dflash2_qwen3_4b", "dspark_qwen3_8_27b_tulu3", "dflash2_qwen3_8_27b"):
        recipe = yaml.safe_load((root / f"{name}.yaml").read_text())
        assert recipe["execution"]["phases"] == ["data", "controls", "gate", "train"], name
        assert recipe["training"]["n_epoch"] >= 1 and "budgets" not in recipe and "profile" not in recipe["execution"]
        assert "prefix_sizes" not in recipe["data"]


def test_initial_draft_must_stay_empty(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="cold start only"):
        _resolve("dflash2", snapshot, tmp_path, f"model.initial_draft_model_path={tmp_path}")
    # An empty value on the CLI means "empty", not an error.
    assert (
        _resolve("dflash2", snapshot, tmp_path, "model.initial_draft_model_path=").model.initial_draft_model_path
        is None
    )


def test_native_backend_is_refused_in_resolution(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="only with execution.backend=torchspec"):
        _resolve("dspark", snapshot, tmp_path, "execution.backend=native")


@pytest.mark.parametrize(("extractors", "trainers", "expected"), [(4, 4, 128), (3, 5, 120), (2, 6, 120)])
def test_auto_global_batch_follows_the_trainer_count(
    extractors: int, trainers: int, expected: int, snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve("dflash2", snapshot, tmp_path, f"topology.extractors={extractors}", f"topology.trainers={trainers}")
    assert run.stage.global_batch_size == expected
    assert run.stage.global_batch_size % trainers == 0 and run.stage.num_train_steps >= qcfg.DFLASH_MIN_STEPS
    assert run.deviations == ()


def test_global_batch_bounds_and_divisibility(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="not divisible by micro_batch_size x trainers = 5"):
        _resolve(
            "dflash2",
            snapshot,
            tmp_path,
            "topology.extractors=3",
            "topology.trainers=5",
            "training.global_batch_size=64",
        )
    with pytest.raises(ValueError, match=r"outside the planned range \[64, 128\]"):
        _resolve("dflash2", snapshot, tmp_path, "training.global_batch_size=512")
    with pytest.raises(ValueError, match=r"outside the planned range \[64, 128\]"):
        _resolve("dflash2", snapshot, tmp_path, "training.global_batch_size=16")
    with pytest.raises(ValueError, match="must be an integer or auto"):
        _resolve("dflash2", snapshot, tmp_path, "training.global_batch_size=big")
    explicit = _resolve("dflash2", snapshot, tmp_path, "training.global_batch_size=64", "training.n_epoch=1")
    assert explicit.stage.global_batch_size == 64 and explicit.stage.num_train_steps == 618_000 // 64
    # The batch is a run choice, not a plan deviation.
    assert explicit.deviations == ()


def test_warmup_deviation_is_recorded(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    run = _resolve("dflash2", snapshot, tmp_path, "training.warmup_ratio=0.03")
    assert run.deviations == ("training.warmup_ratio=0.03 (plan 0.04)",)
    assert run.stage.warmup_ratio == 0.03
    for bad in ("0.5", "0.0", "-0.1"):
        with pytest.raises(ValueError, match=r"warmup_ratio must be in \(0, 0.1\]"):
            _resolve("dflash2", snapshot, tmp_path, f"training.warmup_ratio={bad}")


@pytest.mark.parametrize(
    ("phases", "expected"),
    [("data,gate", ("data", "gate")), ("train,export,eval,report", ("train", "export", "eval", "report"))],
)
def test_phases_accept_a_comma_list(
    phases: str, expected: tuple[str, ...], snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    assert _resolve("dflash2", snapshot, tmp_path, f"execution.phases={phases}").phases == expected


@pytest.mark.parametrize("phases", ["train,data", "data,data", "data,serve", ""])
def test_bad_phases_are_rejected(phases: str, snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="execution.phases"):
        _resolve("dflash2", snapshot, tmp_path, f"execution.phases={phases}")


def test_cache_root_env_override_and_eagle3_isolation(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    cfg = _cfg("dflash2", snapshot, tmp_path)
    env_cache = tmp_path / "env-cache"
    assert settings.resolve(cfg, environ={pins.CACHE_DIR_ENV: str(env_cache)}).paths.cache_dir == env_cache.resolve()
    for shared in ("~/.cache/amd-quark/eagle3", "~/.cache/amd-quark"):
        with pytest.raises(ValueError, match="overlaps the EAGLE-3 cache"):
            settings.resolve({**cfg, "execution": {**cfg["execution"], "cache_dir": shared}}, environ={})
    with pytest.raises(ValueError, match="overlaps the EAGLE-3 cache"):
        settings.resolve_cache_dir(str(tmp_path / "x"), {"QUARK_EAGLE3_CACHE": str(tmp_path / "x" / "eagle")})


# --- geometry and the draft JSON ---------------------------------------------------


def test_target_check_accepts_the_qwen3_4b_snapshot(snapshot: Path) -> None:
    check = geometry.check_target(
        snapshot,
        embedding_key="model.embed_tokens.weight",
        lm_head_key="model.embed_tokens.weight",
        norm_key="model.norm.weight",
    )
    assert check.geometry == geometry.QWEN3_4B_GEOMETRY
    assert check.max_token_id == 151668
    assert check.config_sha256 == hashlib.sha256((snapshot / "config.json").read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"hidden_size": 4096}, "hidden_size is 4096, expected 2560"),
        ({"head_dim": None}, "head_dim is 80, expected 128"),
        ({"rope_theta": 10000}, "rope_theta is 10000.0"),
        ({"vocab_size": 152064}, "vocab_size is 152064"),
        ({"tie_word_embeddings": False}, "tie_word_embeddings is False"),
        ({"num_hidden_layers": 28}, "num_hidden_layers is 28"),
        ({"model_type": "llama"}, "architectures/model_type"),
        ({"rope_parameters": {"rope_theta": 5.0}}, "conflicting rope_theta"),
    ],
)
def test_target_check_names_every_geometry_mismatch(change: dict[str, Any], message: str, tmp_path: Path) -> None:
    config = {**QWEN3_4B_CONFIG, **change}
    model = _write_snapshot(tmp_path / "m", config={k: v for k, v in config.items() if v is not None})
    with pytest.raises(ValueError, match=message):
        geometry.check_target(
            model,
            embedding_key="model.embed_tokens.weight",
            lm_head_key="model.embed_tokens.weight",
            norm_key="model.norm.weight",
        )


def test_rope_theta_may_live_in_rope_parameters(tmp_path: Path) -> None:
    config = {k: v for k, v in QWEN3_4B_CONFIG.items() if k != "rope_theta"}
    config["rope_parameters"] = {"rope_theta": 1000000.0, "rope_type": "default"}
    assert geometry.target_geometry(config).rope_theta == 1e6
    with pytest.raises(ValueError, match="no rope_theta"):
        geometry.target_geometry({k: v for k, v in QWEN3_4B_CONFIG.items() if k != "rope_theta"})


def test_tied_target_needs_the_embedding_as_lm_head(tmp_path: Path) -> None:
    model = _write_snapshot(tmp_path / "m")
    keys = {"embedding_key": "model.embed_tokens.weight", "norm_key": "model.norm.weight"}
    with pytest.raises(ValueError, match="lm_head key 'lm_head.weight' is not in the safetensors index"):
        geometry.check_target(model, lm_head_key="lm_head.weight", **keys)
    no_norm = _write_snapshot(tmp_path / "n", weight_map=_weight_map(norm=False))
    with pytest.raises(ValueError, match="norm key 'model.norm.weight' is not in the safetensors index"):
        geometry.check_target(no_norm, lm_head_key="model.embed_tokens.weight", **keys)
    missing_layer = _write_snapshot(tmp_path / "l", weight_map=_weight_map(num_layers=35))
    with pytest.raises(ValueError, match=r"missing \[35\]"):
        geometry.check_target(missing_layer, lm_head_key="model.embed_tokens.weight", **keys)
    with pytest.raises(ValueError, match="last token id is 151670"):
        geometry.check_target(
            _write_snapshot(tmp_path / "t", last_token_id=151670), lm_head_key="model.embed_tokens.weight", **keys
        )
    assert (
        geometry.weight_key_errors(
            _weight_map(lm_head=True),
            embedding_key="model.embed_tokens.weight",
            lm_head_key="lm_head.weight",
            norm_key="model.norm.weight",
        )
        == []
    )


def test_tap_and_mask_rules() -> None:
    geometry.check_target_layer_ids((1, 9, 17, 25, 33), num_target_layers=36, expected_count=5)
    for taps, message in (
        ((1, 9, 9, 25, 33), "strictly ascending"),
        ((1, 9, 17, 25, 36), r"\[0, 36\)"),
        ((33, 25, 17, 9, 1), "strictly ascending"),
        ((1, 9, 17, 25), "expected 5"),
    ):
        with pytest.raises(ValueError, match=message):
            geometry.check_target_layer_ids(taps, num_target_layers=36, expected_count=5)
    geometry.check_mask_token_id(151669, vocab_size=151936, max_token_id=151668)
    for mask in (151668, 151936):
        with pytest.raises(ValueError, match="mask_token_id"):
            geometry.check_mask_token_id(mask, vocab_size=151936, max_token_id=151668)


def test_dspark_draft_json_uses_torchspec_semantics() -> None:
    draft = geometry.build_draft_config(qcfg.DSPARK_QWEN3_4B_PLAN)
    assert draft["architectures"] == ["Qwen3DSparkModel"] and draft["model_type"] == "qwen3_dspark"
    expected = {
        "hidden_size": 2560,
        "intermediate_size": 9728,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "rope_theta": 1e6,
        "vocab_size": 151936,
        "draft_vocab_size": 151936,
        "num_hidden_layers": 5,
        "max_position_embeddings": 40960,
        "rms_norm_eps": 1e-6,
        "num_target_layers": 5,
        "target_num_hidden_layers": 36,
        "target_hidden_size": 2560,
        "target_layer_ids": [1, 9, 17, 25, 33],
        "mask_token_id": 151669,
        "markov_rank": 256,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "block_size": 7,
        "layer_types": ["full_attention"] * 5,
        "tie_word_embeddings": False,
    }
    assert {key: draft[key] for key in expected} == expected
    assert not geometry.contains_key(draft, "sample_from_anchor")
    assert "dflash_config" not in draft and "eagle_aux_hidden_state_layer_ids" not in draft
    assert geometry.draft_block_size(draft) == 7


def test_dflash2_draft_json_nests_its_block_config() -> None:
    draft = geometry.build_draft_config(qcfg.DFLASH2_QWEN3_4B_PLAN)
    assert draft["architectures"] == ["DFlash2DraftModel"] and draft["model_type"] == "qwen3_dflash2"
    assert (draft["num_target_layers"], draft["target_num_hidden_layers"], draft["target_hidden_size"]) == (5, 36, 2560)
    assert draft["is_causal"] is False and draft["layer_types"] == ["full_attention"] * 5
    assert draft["head_dim"] == 128 and draft["rope_theta"] == 1e6 and draft["vocab_size"] == 151936
    assert draft["dflash_config"] == {
        "block_size": 8,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "target_layer_ids": [1, 9, 17, 25, 33],
        "mask_token_id": 151669,
    }
    assert "target_layer_ids" not in draft and not geometry.contains_key(draft, "sample_from_anchor")
    assert geometry.draft_block_size(draft) == 8 and geometry.draft_target_layer_ids(draft) == [1, 9, 17, 25, 33]


def test_draft_json_check_catches_tampering(tmp_path: Path) -> None:
    plan = qcfg.DFLASH2_QWEN3_4B_PLAN
    draft = geometry.build_draft_config(plan)
    geometry.check_draft_config(draft, plan)
    with pytest.raises(ValueError, match="head_dim"):
        geometry.check_draft_config({**draft, "head_dim": 80}, plan)
    with pytest.raises(ValueError, match="sample_from_anchor"):
        geometry.check_draft_config({**draft, "sample_from_anchor": True}, plan)
    path = tmp_path / "stage" / "draft_config.json"
    sha = geometry.write_draft_config(path, draft)
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    assert json.loads(path.read_text()) == draft
    bad = dataclasses.replace(qcfg.DFLASH2_QWEN3_4B_PLAN, conv_group_size=48)
    with pytest.raises(ValueError, match="must divide hidden_size"):
        geometry.build_draft_config(bad)


# --- the TorchSpec training YAML --------------------------------------------------


def _render(
    run: settings.ResolvedRun,
    tmp_path: Path,
    *,
    load_path: Path | None = None,
    draft: dict[str, Any] | None = None,
    weights: dict[str, str] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    stage_dir = lineage.stage_dir(tmp_path / "lineage")
    paths = tcfg.LaunchPaths.same_as_host(
        run,
        stage_dir=stage_dir,
        train_data_path=tmp_path / "data" / "train_p150000_abc.parquet",
        eval_data_path=tmp_path / "data" / "dev_abc.parquet",
        load_path=load_path,
    )
    return tcfg.render(
        run,
        paths=paths,
        seed=kwargs.pop("seed", 0),
        draft_config=draft if draft is not None else geometry.build_draft_config(run.algorithm),
        weight_map=weights if weights is not None else _weight_map(),
        **kwargs,
    )


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n_epoch", [1, 3])
def test_rendered_yaml_is_explicit_and_follows_the_recipe(
    method: str, n_epoch: int, snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve(method, snapshot, tmp_path / "run", f"training.n_epoch={n_epoch}")
    rendered = _render(run, tmp_path)
    assert tcfg.coverage_errors(rendered) == []
    model, dataset, training = rendered["model"], rendered["dataset"], rendered["training"]
    inference, mooncake, logging = rendered["inference"], rendered["mooncake"], rendered["logging"]
    assert model["target_model_path"] == str(snapshot.resolve())
    assert model["initial_draft_model_path"] is None and model["trust_remote_code"] is False
    assert model["lm_head_key"] == model["embedding_key"] == "model.embed_tokens.weight"
    assert dataset["chat_template"] is None and dataset["min_loss_tokens"] == 32
    stage = run.stage
    assert training["num_train_steps"] == training["lr_total_steps"] == n_epoch * (618_000 // 128)
    assert training["num_epochs"] == n_epoch
    assert training["warmup_ratio"] == 0.04
    assert (
        training["micro_batch_size"] * training["draft_accumulation_steps"] * training["training_num_gpus_per_node"]
        == stage.global_batch_size
    )
    assert (training["max_grad_norm"], training["learning_rate"], training["min_lr"]) == (1.0, 6e-4, 0.0)
    assert (training["max_checkpoints"], training["save_per_epoch"], training["continual_training"]) == (
        0,
        False,
        False,
    )
    assert training["load_path"] is None and training["attention_backend"] == "flex_attention"
    assert training["save_interval"] == max(1, stage.num_train_steps // 8) == dataset["eval_interval"]
    assert (training["training_num_gpus_per_node"], inference["inference_num_gpus"]) == (4, 4)
    assert inference["aux_hidden_states_layers"] == [1, 9, 17, 25, 33]
    assert inference["inference_engine_type"] == "vllm" and inference["store_last_hidden_states"] is True
    assert "max_model_len" not in inference["vllm"]["extra_args"]
    assert (mooncake["hidden_dim"], mooncake["protocol"]) == (2560, "tcp")
    assert mooncake["max_seq_len"] == training["max_seq_length"] == run.data.max_seq_length
    assert (logging["report_to"], logging["wandb_mode"], logging["wandb_key"]) == ("wandb", "offline", None)
    assert not geometry.contains_key(rendered, "sample_from_anchor")
    if method == "dspark":
        assert training["dflash_block_size"] == 7
        assert (training["dspark_num_anchors"], training["dspark_num_target_layers"]) == (512, 5)
        assert (training["dspark_loss_decay_gamma"], training["dspark_ce_loss_alpha"]) == (4.0, 0.1)
        assert (training["dspark_l1_loss_alpha"], training["dspark_confidence_head_alpha"]) == (0.9, 1.0)
    else:
        assert training["dflash_block_size"] == 8
        assert (training["dflash_num_anchors"], training["dflash_num_target_layers"]) == (512, 5)
        assert (training["dflash_loss_decay_gamma"], training["dflash_loss_objective"]) == (4.0, "decay")
        assert (training["dflash_ce_loss_alpha"], training["dflash_l1_loss_alpha"]) == (0.1, 0.45)
        assert training["dflash2_selector_loss_alpha"] == 1.0
    assert yaml.safe_load(tcfg.to_yaml(rendered)) == rendered


def test_a_resume_renders_the_same_schedule_and_loads_its_own_checkpoints(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve(
        "dflash2",
        snapshot,
        tmp_path / "run",
        "training.n_epoch=3",
        *_lineage_overrides("dflash2", tmp_path / "run", "dflash2-20261014T000000Z-a1"),
        "topology.extractors=3",
        "topology.trainers=5",
    )
    checkpoints = lineage.stage_dir(tmp_path / "lineage") / "train" / "checkpoints"
    fresh = _render(run, tmp_path)["training"]
    resumed = _render(run, tmp_path, load_path=checkpoints)["training"]
    assert resumed["continual_training"] is False and resumed["load_path"] == str(checkpoints)
    assert fresh["load_path"] is None
    assert {k: v for k, v in resumed.items() if k != "load_path"} == {
        k: v for k, v in fresh.items() if k != "load_path"
    }
    assert resumed["warmup_ratio"] == 0.04 and resumed["draft_accumulation_steps"] == 24
    assert resumed["num_train_steps"] == 3 * (618_000 // 120)
    assert (resumed["training_num_gpus_per_node"], _render(run, tmp_path)["inference"]["inference_num_gpus"]) == (5, 3)


def test_a_template_that_continues_another_checkpoint_is_refused(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve("dspark", snapshot, tmp_path / "run")
    template = _tampered_template(tmp_path, "dspark", lambda d: d["training"].update(continual_training=True))
    with pytest.raises(ValueError, match="continual_training must stay off"):
        _render(run, tmp_path, template=template)


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (lambda d, w: ({**d, "block_size": 8}, w), "differs from the dflash2 recipe in: block_size"),
        (lambda d, w: ({**d, "target_layer_ids": [2, 10, 18, 26, 34]}, w), "recipe in: target_layer_ids"),
        (lambda d, w: ({**d, "sample_from_anchor": True}, w), "serving-only field"),
        (lambda d, w: ({**d, "max_position_embeddings": 8192}, w), "max_position_embeddings"),
        (lambda d, w: (d, {k: v for k, v in w.items() if k != "model.norm.weight"}), "norm key"),
    ],
)
def test_prelaunch_checks_refuse_inconsistent_inputs(
    tamper: Callable[[dict[str, Any], dict[str, str]], tuple[dict[str, Any], dict[str, str]]],
    message: str,
    snapshot: Path,
    tmp_path: Path,
    clean_env: dict[str, str],
) -> None:
    run = _resolve("dflash2", snapshot, tmp_path / "run")
    draft, weights = tamper(geometry.build_draft_config(run.algorithm), _weight_map())
    with pytest.raises(ValueError, match=message):
        _render(run, tmp_path, draft=draft, weights=weights)


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        (lambda d, w: ({**d, "block_size": 8}, w), "block size mismatch"),
        (lambda d, w: ({**d, "target_layer_ids": [2, 10, 18, 26, 34]}, w), "aux_hidden_states_layers"),
    ],
)
def test_dspark_prelaunch_checks_refuse_inconsistent_inputs(
    tamper: Callable[[dict[str, Any], dict[str, str]], tuple[dict[str, Any], dict[str, str]]],
    message: str,
    snapshot: Path,
    tmp_path: Path,
    clean_env: dict[str, str],
) -> None:
    run = _resolve("dspark", snapshot, tmp_path / "run")
    draft, weights = tamper(geometry.build_draft_config(run.algorithm), _weight_map())
    with pytest.raises(ValueError, match=message):
        _render(run, tmp_path, draft=draft, weights=weights)


def test_dflash2_block_mismatch_between_training_and_json_is_refused(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve("dflash2", snapshot, tmp_path / "run")
    draft = geometry.build_draft_config(run.algorithm)
    draft["dflash_config"] = {**draft["dflash_config"], "block_size": 16}
    with pytest.raises(ValueError, match="block size mismatch: training 8, draft JSON 16"):
        _render(run, tmp_path, draft=draft)


def _tampered_template(tmp_path: Path, method: str, edit: Callable[[dict[str, Any]], None]) -> Path:
    raw = yaml.safe_load(tcfg.template_path(method).read_text(encoding="utf-8"))
    edit(raw)
    path = tmp_path / f"{method}_template.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda raw: raw["training"].pop("save_per_epoch"), "leaves save_per_epoch to TorchSpec defaults"),
        (lambda raw: raw["training"].pop("max_grad_norm"), "no placeholder for stage values: max_grad_norm"),
        (lambda raw: raw["training"].update(ckpt_step=3), "keys TorchSpec 076a738 does not define: ckpt_step"),
        (lambda raw: raw.update(decode={}), "keys TorchSpec 076a738 does not define: decode"),
        (lambda raw: raw["model"].update(lm_head_key="<<qsd:nope>>"), "placeholder <<qsd:nope>> at model.lm_head_key"),
        (lambda raw: raw["training"].update(seed=0), "no placeholder for stage values: seed"),
        (lambda raw: raw["training"].update(seed="x<<qsd:seed>>"), "malformed placeholder"),
        (lambda raw: raw["model"].update(initial_draft_model_path="/x"), "initial_draft_model_path must be null"),
        (lambda raw: raw["training"].update(max_checkpoints=2), "checkpoint rotation must stay off"),
        (lambda raw: raw["logging"].update(wandb_mode="online"), "offline W&B"),
        (lambda raw: raw["mooncake"].update(async_put_pool_size=4), "async_put_pool_size must equal"),
    ],
)
def test_template_drift_is_caught(
    edit: Callable[[dict[str, Any]], Any], message: str, snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve("dflash2", snapshot, tmp_path / "run")
    template = _tampered_template(tmp_path, "dflash2", edit)
    with pytest.raises(ValueError, match=message.replace("(", r"\(")):
        _render(run, tmp_path, template=template)


def test_extractor_args_may_not_set_max_model_len(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    run = _resolve("dspark", snapshot, tmp_path / "run")
    target = dataclasses.replace(run.target, extractor_extra_args={"max_model_len": 4096})
    with pytest.raises(ValueError, match="must not set max_model_len"):
        _render(dataclasses.replace(run, target=target), tmp_path)


def test_save_interval_policy(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    run = _resolve("dflash2", snapshot, tmp_path / "run", "training.n_epoch=1")
    stage, training = run.stage, run.training
    assert tcfg.compute_save_interval(stage, training) == 4828 // 8
    # 45 min at 20 samples/s and GBS 128 is 421 steps: the measured window binds below the 1/8 rule.
    assert tcfg.compute_save_interval(stage, training, samples_per_second=20.0) == 421
    # At 2 samples/s a 45-minute window is 42 steps.
    assert tcfg.compute_save_interval(stage, training, samples_per_second=2.0) == 42
    with pytest.raises(ValueError, match="samples_per_second"):
        tcfg.compute_save_interval(stage, training, samples_per_second=0.0)
    assert _render(run, tmp_path, save_interval=100)["training"]["save_interval"] == 100


def test_identity_ignores_only_the_launch_mode(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    run = _resolve("dspark", snapshot, tmp_path / "run")
    first = _render(run, tmp_path)
    resumed = _render(run, tmp_path, load_path=lineage.stage_dir(tmp_path / "lineage") / "train" / "checkpoints")
    assert tcfg.identity_sha256(first) == tcfg.identity_sha256(resumed)
    assert tcfg.identity_sha256(first) != tcfg.identity_sha256(_render(run, tmp_path, seed=1))
    assert tcfg.identity_sha256(first) != tcfg.identity_sha256(_render(run, tmp_path, train_env_vars={"A": "1"}))
    path = tmp_path / "out" / "torchspec.yaml"
    sha = tcfg.write_yaml(first, path)
    assert sha == hashlib.sha256(path.read_bytes()).hexdigest()
    assert yaml.safe_load(path.read_text()) == first


def test_templates_are_packaged_and_free_of_local_paths() -> None:
    root = find_assets()
    for method in METHODS:
        template = tcfg.template_path(method)
        assert template.is_relative_to(root) and template.is_file()
        text = template.read_text(encoding="utf-8")
        assert "/home/" not in text and "sample_from_anchor" not in text.replace("`sample_from_anchor`", "")
        # Template keys mirror the schema exactly; placeholders fill in the rest.
        assert tcfg.coverage_errors(yaml.safe_load(text)) == []
    assert {
        "": frozenset({"decode"}),
        "inference": frozenset({"offline", "sglang", "trtllm", "tokenspeed"}),
    } == tcfg.TORCHSPEC_UNCOVERED


# --- lineage and resume ------------------------------------------------------------


def _fake_checkpoint(checkpoints: Path, iteration: int, *, tracker: bool = True, complete: bool = True) -> Path:
    iter_dir = checkpoints / lineage.iteration_dir_name(iteration)
    for sub in ("model", "optimizer", "lr_scheduler"):
        (iter_dir / sub).mkdir(parents=True, exist_ok=True)
        (iter_dir / sub / ".metadata").write_bytes(f"{sub}-{iteration}".encode())
        (iter_dir / sub / "__0_0.distcp").write_bytes(secrets.token_bytes(16))
    (iter_dir / "rng.pt").write_bytes(b"rng")
    if complete:
        (iter_dir / "meta.json").write_text(json.dumps({"global_step": iteration - 1, "iteration": iteration}))
    if tracker:
        (checkpoints / lineage.TRACKER_FILE).write_text(str(iteration))
    return iter_dir


def _launch(
    plan: lineage.StagePlan, run: settings.ResolvedRun, tmp_path: Path, *, seed: int | None = None
) -> dict[str, Any]:
    paths = tcfg.LaunchPaths.same_as_host(
        run,
        stage_dir=plan.stage_dir,
        train_data_path=tmp_path / "train.parquet",
        eval_data_path=tmp_path / "dev.parquet",
        load_path=plan.load_path,
    )
    draft = geometry.build_draft_config(run.algorithm)
    rendered = tcfg.render(
        run,
        paths=paths,
        seed=plan.seed if seed is None else seed,
        draft_config=draft,
        weight_map=_weight_map(),
        save_interval=plan.save_interval,
    )
    identity = lineage.stage_identity(
        run, rendered, draft_config_sha256="d" * 64, train_data_sha256="t" * 64, eval_data_sha256="e" * 64
    )
    lineage.record_launch(plan, identity, torchspec_yaml_sha256=tcfg.identity_sha256(rendered))
    return rendered


def test_new_lineage_then_crash_resume_with_identical_identity(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve("dflash2", snapshot, tmp_path / "run")
    plan = lineage.plan_stage(run, new_lineage_id_value="dflash2-20261014T000000Z-aaaaaa")
    assert (plan.action, plan.load_path, plan.seed) == ("new", None, 0)
    assert (
        plan.stage_dir == lineage.stage_dir(plan.lineage_root) == plan.lineage_root / "stages" / qcfg.DFLASH_STAGE_NAME
    )
    assert plan.lineage_root == run.paths.method_root / "lineages" / "dflash2-20261014T000000Z-aaaaaa"
    lineage.materialize(plan, run, data_manifest_sha256="m" * 64)
    record = lineage.load_lineage(plan.lineage_root)
    assert (record["seed"], record["recipe_sha256"]) == (0, run.recipe_sha256)
    assert "root_profile" not in record and record["data_manifest_sha256"] == {qcfg.DFLASH_STAGE_NAME: "m" * 64}
    stage_record = lineage.load_stage(plan.stage_dir)
    assert "profile" not in stage_record and "parent" not in stage_record
    assert stage_record["budget"]["n_epoch"] == 2 and stage_record["budget"]["num_train_steps"] == 2 * (618_000 // 128)
    first = _launch(plan, run, tmp_path)
    assert lineage.load_stage(plan.stage_dir)["status"] == "running"

    resume_run = _resolve(
        "dflash2",
        snapshot,
        tmp_path / "run",
        *_lineage_overrides("dflash2", tmp_path / "run", "dflash2-20261014T000000Z-aaaaaa"),
    )
    restart = lineage.plan_stage(resume_run)
    assert restart.action == "restart" and restart.load_path is None  # nothing saved yet
    _fake_checkpoint(plan.checkpoints_dir, 294)
    resume = lineage.plan_stage(resume_run)
    assert (resume.action, resume.load_path) == ("resume", plan.checkpoints_dir)
    assert resume.save_interval == first["training"]["save_interval"]
    lineage.check_training_inputs(resume, run.paths.method_root, [tmp_path / "train.parquet"])
    resumed = _launch(resume, resume_run, tmp_path)
    assert resumed["training"]["load_path"] == str(plan.checkpoints_dir)
    with pytest.raises(ValueError, match="identity changed .*seed: 0 -> 7"):
        _launch(resume, resume_run, tmp_path, seed=7)
    launches = lineage.load_stage(plan.stage_dir)["launches"]
    assert [entry["action"] for entry in launches] == ["new", "resume"]


def test_resume_refuses_partial_checkpoints_and_changed_recipes(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve("dspark", snapshot, tmp_path / "run")
    plan = lineage.materialize(lineage.plan_stage(run, new_lineage_id_value="dspark-20261014T000000Z-bbbbbb"), run)
    _launch(plan, run, tmp_path)
    again = _resolve(
        "dspark",
        snapshot,
        tmp_path / "run",
        *_lineage_overrides("dspark", tmp_path / "run", "dspark-20261014T000000Z-bbbbbb"),
    )
    _fake_checkpoint(plan.checkpoints_dir, 16, tracker=False)
    with pytest.raises(ValueError, match="no latest_checkpointed_iteration.txt"):
        lineage.plan_stage(again)
    (plan.checkpoints_dir / lineage.TRACKER_FILE).write_text("16")
    (plan.checkpoints_dir / "iter_0000016" / "rng.pt").unlink()
    with pytest.raises(ValueError, match="points at an incomplete checkpoint"):
        lineage.plan_stage(again)
    changed = _resolve(
        "dspark",
        snapshot,
        tmp_path / "run",
        *_lineage_overrides("dspark", tmp_path / "run", "dspark-20261014T000000Z-bbbbbb"),
        "dspark.l1_loss_alpha=0.0",
    )
    with pytest.raises(ValueError, match="recipe changed since lineage"):
        lineage.plan_stage(changed)
    # DFlash2 looks only under its own method root: a DSpark lineage path is not one of its lineages.
    with pytest.raises(ValueError, match="is not a run of this training.output_dir"):
        _resolve(
            "dflash2",
            snapshot,
            tmp_path / "run",
            *_lineage_overrides("dspark", tmp_path / "run", "dspark-20261014T000000Z-bbbbbb"),
        )
    # Re-issuing the train command without a lineage plans another run; an existing lineage directory is never overwritten.
    with pytest.raises(ValueError, match="already exists"):
        lineage.plan_stage(run, new_lineage_id_value="dspark-20261014T000000Z-bbbbbb")


def test_a_different_n_epoch_is_another_run_not_a_resume(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    lineage_id = "dspark-20261014T000000Z-ffffff"
    run = _resolve("dspark", snapshot, tmp_path / "run", "training.n_epoch=2")
    plan = lineage.materialize(lineage.plan_stage(run, new_lineage_id_value=lineage_id), run)
    _launch(plan, run, tmp_path)
    _fake_checkpoint(plan.checkpoints_dir, 16)
    longer = _resolve(
        "dspark",
        snapshot,
        tmp_path / "run",
        "training.n_epoch=3",
        *_lineage_overrides("dspark", tmp_path / "run", lineage_id),
    )
    # The recipe (lineage identity) is the same; the run length is part of the stage identity only.
    assert longer.recipe_sha256 == run.recipe_sha256
    resume = lineage.plan_stage(longer)
    assert resume.action == "resume"
    with pytest.raises(ValueError, match=r"identity changed .*num_train_steps.*another run"):
        _launch(resume, longer, tmp_path)
    assert [entry["action"] for entry in lineage.load_stage(plan.stage_dir)["launches"]] == ["new"]


def test_a_completed_run_is_refused_and_a_failed_one_trains_again_as_another_lineage(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    lineage_id = "dflash2-20261014T000000Z-cccccc"
    run = _resolve("dflash2", snapshot, tmp_path / "run")
    plan = lineage.materialize(lineage.plan_stage(run, new_lineage_id_value=lineage_id), run)
    _launch(plan, run, tmp_path)
    again = _resolve(
        "dflash2", snapshot, tmp_path / "run", *_lineage_overrides("dflash2", tmp_path / "run", lineage_id)
    )
    with pytest.raises(ValueError, match="no complete checkpoint"):
        lineage.mark_stage(plan.stage_dir, "completed")
    _fake_checkpoint(plan.checkpoints_dir, 1000, tracker=False)
    _fake_checkpoint(plan.checkpoints_dir, 2345)
    stage = lineage.mark_stage(plan.stage_dir, "completed", results={"train_verdict": {"verdict": "pass"}})
    assert (stage["final_iteration"], stage["selected_iteration"], stage["status"]) == (2345, 2345, "completed")
    with pytest.raises(ValueError, match="already completed; export and evaluate it"):
        lineage.plan_stage(again)
    # A run that trained to the end but failed its criteria is never resumed or replaced in place.
    failed = {"verdict": "fail", "failures": ["losses_finite: nan"], "warnings": []}
    lineage.update_stage(plan.stage_dir, train_verdict=failed)
    with pytest.raises(ValueError, match=r"failed its training criteria.*another run"):
        lineage.plan_stage(again)
    with pytest.raises(ValueError, match="continue|not a stage result"):
        lineage.update_stage(plan.stage_dir, continue_validated={})


def test_a_second_run_of_the_recipe_is_allowed_and_only_an_unfinished_one_warns(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    warned = Mock()
    monkeypatch.setattr(lineage, "logger", Mock(warning=warned))
    lineage_id = "dspark-20261014T000000Z-eeeeee"
    run = _resolve("dspark", snapshot, tmp_path / "run")
    lineage.warn_unfinished_lineages(run)  # nothing trained yet
    warned.assert_not_called()
    plan = lineage.materialize(lineage.plan_stage(run, new_lineage_id_value=lineage_id), run)
    _launch(plan, run, tmp_path)
    assert [entry["lineage_id"] for entry in lineage.lineage_stages(run)] == [lineage_id]
    lineage.warn_unfinished_lineages(run)
    assert warned.call_count == 1 and str(plan.lineage_root) in str(warned.call_args)
    warned.reset_mock()
    lineage.warn_unfinished_lineages(run, ignore_running=True)  # a running one is re-attached by the backend
    warned.assert_not_called()
    _fake_checkpoint(plan.checkpoints_dir, 50)
    lineage.mark_stage(plan.stage_dir, "completed", results={"train_verdict": {"verdict": "pass"}})
    lineage.warn_unfinished_lineages(run)  # a completed run needs no warning
    warned.assert_not_called()
    # Another run of the recipe (e.g. another n_epoch) simply plans a new lineage.
    other = _resolve("dspark", snapshot, tmp_path / "run", "training.n_epoch=5")
    second = lineage.materialize(
        lineage.plan_stage(other, new_lineage_id_value="dspark-20261014T000000Z-222222"), other
    )
    assert second.action == "new"
    record = lineage.load_lineage(second.lineage_root)
    assert record["follows_lineages"] == [lineage_id] and "new_lineage_reason" not in record


def test_path_rules_keep_controls_and_foreign_checkpoints_out(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve("dflash2", snapshot, tmp_path / "run")
    plan = lineage.materialize(lineage.plan_stage(run, new_lineage_id_value="dflash2-20261014T000000Z-dddddd"), run)
    controls = run.paths.controls_dir / "official"
    controls.mkdir(parents=True)
    with pytest.raises(ValueError, match="controls are never a training input"):
        lineage.check_training_inputs(plan, run.paths.method_root, [controls / "train.parquet"])
    # A resume loads this run's own tracked checkpoint ...
    own = dataclasses.replace(plan, action="resume", load_path=plan.checkpoints_dir)
    with pytest.raises(ValueError, match="has no latest_checkpointed_iteration.txt"):
        lineage.check_training_inputs(own, run.paths.method_root, [])
    _fake_checkpoint(plan.checkpoints_dir, 50)
    lineage.check_training_inputs(own, run.paths.method_root, [])
    # ... and a load path outside the lineage (e.g. a public draft) is refused.
    _fake_checkpoint(tmp_path / "foreign" / "checkpoints", 50)
    outside = dataclasses.replace(plan, load_path=tmp_path / "foreign" / "checkpoints")
    with pytest.raises(ValueError, match="resolves outside lineage root"):
        lineage.check_training_inputs(outside, run.paths.method_root, [])


def _data_files(root: Path, content: bytes = b"rows") -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    (root / "train_p150000_abc.parquet").write_bytes(content)
    (root / "dev_abc.parquet").write_bytes(b"dev")
    return root / "train_p150000_abc.parquet", root / "dev_abc.parquet"


def test_stage_planning_ignores_hf_export_directories_in_the_checkpoint_tree(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve("dflash2", snapshot, tmp_path / "run")
    plan = lineage.materialize(lineage.plan_stage(run, new_lineage_id_value="dflash2-20261014T000000Z-dddddd"), run)
    _launch(plan, run, tmp_path)
    again = _resolve(
        "dflash2",
        snapshot,
        tmp_path / "run",
        *_lineage_overrides("dflash2", tmp_path / "run", "dflash2-20261014T000000Z-dddddd"),
    )

    # An export is not a save: without a tracker the stage simply restarts.
    export = plan.checkpoints_dir / "iter_0000016_hf"
    export.mkdir(parents=True)
    assert lineage.plan_stage(again).action == "restart"

    # With a tracker, only a real save newer than it is stale, never the export of the tracked one.
    _fake_checkpoint(plan.checkpoints_dir, 16)
    _fake_checkpoint(plan.checkpoints_dir, 20, tracker=False)
    resumed = lineage.plan_stage(again)
    assert resumed.action == "resume" and resumed.stale_iterations == ("iter_0000020",)


def test_prepare_stage_launch_runs_new_restart_and_resume_in_order(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    lineage_id = "dflash2-20261014T000000Z-111111"
    run = _resolve("dflash2", snapshot, tmp_path / "run")
    train, dev = _data_files(run.paths.data_dir)
    first = lineage.prepare_stage_launch(
        run, train_data_path=train, eval_data_path=dev, new_lineage_id_value=lineage_id
    )
    plan = first.plan
    assert plan.action == "new" and first.torchspec_yaml.is_file()
    assert yaml.safe_load(first.torchspec_yaml.read_text()) == first.rendered
    assert first.torchspec_yaml_sha256 == hashlib.sha256(first.torchspec_yaml.read_bytes()).hexdigest()
    assert json.loads(first.draft_config.read_text()) == geometry.build_draft_config(run.algorithm)
    assert first.draft_config_sha256 == hashlib.sha256(first.draft_config.read_bytes()).hexdigest()
    assert first.identity["train_data_sha256"] == hashlib.sha256(b"rows").hexdigest()
    stage = lineage.load_stage(plan.stage_dir)
    assert stage["status"] == "running" and stage["identity"] == dict(first.identity)
    assert first.rendered["model"]["draft_model_config"] == str(first.draft_config)

    again = _resolve(
        "dflash2", snapshot, tmp_path / "run", *_lineage_overrides("dflash2", tmp_path / "run", lineage_id)
    )
    restart = lineage.prepare_stage_launch(again, train_data_path=train, eval_data_path=dev)
    assert restart.plan.action == "restart" and restart.identity == first.identity
    _fake_checkpoint(plan.checkpoints_dir, 294)
    resume = lineage.prepare_stage_launch(again, train_data_path=train, eval_data_path=dev)
    assert resume.plan.action == "resume"
    assert resume.rendered["training"]["load_path"] == str(plan.checkpoints_dir)
    assert resume.rendered["training"]["continual_training"] is False
    assert yaml.safe_load(plan.torchspec_yaml_path.read_text())["training"]["load_path"] == str(plan.checkpoints_dir)
    assert [entry["action"] for entry in lineage.load_stage(plan.stage_dir)["launches"]] == ["new", "restart", "resume"]

    # Different data bytes change the identity: refused, and nothing is rewritten.
    before = plan.torchspec_yaml_path.read_bytes()
    train.write_bytes(b"other rows")
    with pytest.raises(ValueError, match="identity changed .*train_data_sha256"):
        lineage.prepare_stage_launch(again, train_data_path=train, eval_data_path=dev)
    assert plan.torchspec_yaml_path.read_bytes() == before
    assert len(lineage.load_stage(plan.stage_dir)["launches"]) == 3
    # A tampered draft JSON is refused too.
    train.write_bytes(b"rows")
    draft = json.loads(first.draft_config.read_text())
    first.draft_config.write_text(json.dumps({**draft, "head_dim": 80}))
    with pytest.raises(ValueError, match="draft config differs"):
        lineage.prepare_stage_launch(again, train_data_path=train, eval_data_path=dev)


def test_prepare_stage_launch_fails_before_creating_anything(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve("dspark", snapshot, tmp_path / "run")
    controls_train, controls_dev = _data_files(run.paths.controls_dir / "roundtrip")
    with pytest.raises(ValueError, match="controls are never a training input"):
        lineage.prepare_stage_launch(run, train_data_path=controls_train, eval_data_path=controls_dev)
    with pytest.raises(ValueError, match="does not exist"):
        lineage.prepare_stage_launch(run, train_data_path=tmp_path / "missing.parquet", eval_data_path=controls_dev)
    tied_wrong = _write_snapshot(tmp_path / "bad" / "Qwen3-4B", weight_map=_weight_map(norm=False))
    bad = _resolve("dspark", tied_wrong, tmp_path / "run")
    train, dev = _data_files(bad.paths.data_dir)
    with pytest.raises(ValueError, match="norm key"):
        lineage.prepare_stage_launch(bad, train_data_path=train, eval_data_path=dev)
    assert not run.paths.lineages_dir.exists()


def test_checkpoint_completeness_and_tree_hash(tmp_path: Path) -> None:
    iter_dir = _fake_checkpoint(tmp_path / "ckpt", 7)
    assert lineage.checkpoint_is_complete(iter_dir)
    (iter_dir / "meta.json").write_text(json.dumps({"iteration": 7}))
    assert lineage.checkpoint_problems(iter_dir) == ["meta.json global_step"]
    (iter_dir / "optimizer" / ".metadata").unlink()
    assert "optimizer/.metadata" in lineage.checkpoint_problems(iter_dir)
    assert lineage.checkpoint_problems(tmp_path / "missing") != []
    # sha256sum-style manifest, the same digest checkpoints.tree_sha256 records.
    tree = tmp_path / "tree"
    (tree / "b").mkdir(parents=True)
    (tree / "a.txt").write_bytes(b"alpha")
    (tree / "b" / "c.bin").write_bytes(b"\x00\x01")
    manifest = "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n"
        for name, data in (("a.txt", b"alpha"), ("b/c.bin", b"\x00\x01"))
    )
    assert lineage.tree_sha256(tree) == hashlib.sha256(manifest.encode()).hexdigest()
    (tree / "b" / "link").symlink_to(tree / "a.txt")
    with pytest.raises(ValueError, match="contains a symlink"):
        lineage.tree_sha256(tree)
    assert lineage.tree_sha256(tree / "a.txt") == hashlib.sha256(b"alpha").hexdigest()


def test_lineage_ids_are_generated_safely() -> None:
    for method in METHODS:
        lineage_id = lineage.new_lineage_id(method)
        assert lineage_id.startswith(f"{method}-") and settings.LINEAGE_ID_PATTERN.match(lineage_id)
        assert lineage.new_lineage_id(method) != lineage.new_lineage_id(method)


# --- CLI dispatch: run.py, torchspec_runner.py, setup.py ----------------------------


def test_backend_dispatch_without_method_still_means_eagle3(monkeypatch: pytest.MonkeyPatch) -> None:
    native = Mock(return_value={"backend": "native"})
    monkeypatch.setattr(run_module, "_run_native_from_config", native)
    cfg = {"execution": {"backend": "native"}}
    assert run_module.run_from_config(cfg) == {"backend": "native"}
    native.assert_called_once_with(cfg)
    torchspec = Mock(return_value={"backend": "torchspec"})
    monkeypatch.setattr(torchspec_runner, "run_torchspec_from_config", torchspec)
    eagle = {"method": "eagle3", "execution": {"backend": "torchspec"}}
    assert run_module.run_from_config(eagle) == {"backend": "torchspec"}
    torchspec.assert_called_once_with(eagle)


@pytest.mark.parametrize("method", METHODS)
def test_native_backend_rejects_dflash_family_before_heavy_imports(
    method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    native = Mock()
    monkeypatch.setattr(run_module, "_run_native_from_config", native)
    for cfg in ({"method": method, "execution": {"backend": "native"}}, {"method": method}):
        with pytest.raises(ValueError, match="not supported by execution.backend=native"):
            run_module.run_from_config(cfg)
    native.assert_not_called()


def test_native_rejection_imports_nothing_heavy() -> None:
    probe = (
        "import sys\n"
        "from quark.experimental.speculative_decoding import run\n"
        "try:\n"
        "    run.run_from_config({'method': 'dflash2', 'execution': {'backend': 'native'}})\n"
        "except ValueError as error:\n"
        "    assert 'backend=native' in str(error)\n"
        "else:\n"
        "    raise SystemExit('not rejected')\n"
        "heavy = [m for m in ('torch', 'transformers', 'vllm', 'quark.experimental.speculative_decoding.convert',\n"
        "                     'quark.experimental.speculative_decoding.dflash_family.orchestrator') if m in sys.modules]\n"
        "raise SystemExit(f'heavy imports: {heavy}' if heavy else 0)\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


def test_dflash_family_modules_import_without_torch() -> None:
    modules = ", ".join(
        f"quark.experimental.speculative_decoding.dflash_family.{name}"
        for name in ("pins", "settings", "geometry", "train_config", "lineage")
    )
    probe = (
        f"import sys, importlib\nfor m in '{modules}'.split(', '): importlib.import_module(m)\n"
        "raise SystemExit('torch' in sys.modules or 'transformers' in sys.modules)"
    )
    assert subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, check=False).returncode == 0


def test_unknown_method_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown method='medusa'"):
        run_module.run_from_config({"method": "medusa", "execution": {"backend": "torchspec"}})
    with pytest.raises(ValueError, match="unknown execution.backend='mystery'"):
        run_module.run_from_config({"method": "dflash2", "execution": {"backend": "mystery"}})


def test_dflash_recipe_keys_are_checked_before_the_runner(monkeypatch: pytest.MonkeyPatch) -> None:
    torchspec = Mock()
    monkeypatch.setattr(torchspec_runner, "run_torchspec_from_config", torchspec)
    cfg = run_module.load_config("recipes/dflash2_qwen3_4b.yaml", ["training.bogus=1"])
    with pytest.raises(ValueError, match="unknown key training.bogus"):
        run_module.run_from_config(cfg)
    torchspec.assert_not_called()
    good = run_module.load_config("recipes/dflash2_qwen3_4b.yaml", [])
    run_module.run_from_config(good)
    torchspec.assert_called_once_with(good)


def test_torchspec_runner_routes_to_the_orchestrator(
    snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env: dict[str, str]
) -> None:
    calls: list[settings.ResolvedRun] = []
    fake = types.ModuleType(ORCHESTRATOR)
    fake.run = lambda resolved: calls.append(resolved) or {"status": "completed"}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, ORCHESTRATOR, fake)
    eagle3_settings = Mock(side_effect=AssertionError("EAGLE-3 settings must not be resolved"))
    monkeypatch.setattr(torchspec_runner, "resolve_torchspec_settings", eagle3_settings)
    cfg = _cfg("dspark", snapshot, tmp_path / "run", "training.n_epoch=3")
    assert run_module.run_from_config(cfg) == {"status": "completed"}
    (resolved,) = calls
    assert isinstance(resolved, settings.ResolvedRun) and resolved.method == "dspark" and resolved.stage.n_epoch == 3
    fake.run = lambda resolved: ["not", "a", "report"]  # type: ignore[attr-defined]
    with pytest.raises(TypeError, match="expected a report dict"):
        torchspec_runner.run_torchspec_from_config(cfg)
    # A strict-resolution failure surfaces before the orchestrator is imported.
    monkeypatch.delitem(sys.modules, ORCHESTRATOR)
    with pytest.raises(ValueError, match="--base_model"):
        torchspec_runner.run_torchspec_from_config(
            {**cfg, "model": {**cfg["model"], "target_model_path": "Qwen/Qwen3-4B"}}
        )
    assert ORCHESTRATOR not in sys.modules or sys.modules[ORCHESTRATOR] is not fake


def _run_setup(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["setup", *argv])
    setup_cli.main()


@pytest.mark.parametrize("argv", [(), ("--method", "eagle3")])
def test_setup_cli_keeps_eagle3_defaults(argv: tuple[str, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    prepare = Mock()
    monkeypatch.setattr(setup_cli, "prepare_environment", prepare)
    monkeypatch.delenv("VLLM_ROCM_IMAGE", raising=False)
    _run_setup(monkeypatch, *argv)
    prepare.assert_called_once_with(
        base_model="Qwen/Qwen3-8B",
        cache_dir=None,
        image="quark-specdec-rocm:latest",
        torchspec_commit=None,
        force_build=False,
        base_image=None,
        runner_profile=None,
    )


def test_setup_cli_passes_eagle3_overrides_through(monkeypatch: pytest.MonkeyPatch) -> None:
    prepare = Mock()
    monkeypatch.setattr(setup_cli, "prepare_environment", prepare)
    monkeypatch.setenv("VLLM_ROCM_IMAGE", "base:env")
    _run_setup(monkeypatch, "--base_model", "Qwen/Qwen3-8B", "--cache-dir", "/c", "--image", "img", "--force-build")
    assert prepare.call_args.kwargs == {
        "base_model": "Qwen/Qwen3-8B",
        "cache_dir": "/c",
        "image": "img",
        "torchspec_commit": None,
        "force_build": True,
        "base_image": "base:env",
        "runner_profile": None,
    }
    with pytest.raises(SystemExit):
        _run_setup(monkeypatch, "--models-dir", "/m")


@pytest.mark.parametrize("method", METHODS)
def test_setup_cli_prepares_the_dflash_family_environment(
    method: str, snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env: dict[str, str]
) -> None:
    fake = types.ModuleType(SETUP_ENV)
    fake.prepare = Mock(return_value=tmp_path / "manifest.json")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, SETUP_ENV, fake)
    eagle3 = Mock()
    monkeypatch.setattr(setup_cli, "prepare_environment", eagle3)
    _run_setup(monkeypatch, "--method", method, "--base_model", str(snapshot))
    fake.prepare.assert_called_once_with(  # type: ignore[attr-defined]
        method=method,
        base_model=str(snapshot.resolve()),
        cache_dir=str(Path(pins.DEFAULT_CACHE_DIR).expanduser().resolve()),
        models_dir=None,
        force_build=False,
    )
    eagle3.assert_not_called()
    fake.prepare.reset_mock()  # type: ignore[attr-defined]
    _run_setup(
        monkeypatch,
        "--method",
        method,
        "--models-dir",
        str(snapshot.parent),
        "--cache-dir",
        str(tmp_path / "c"),
        "--force-build",
    )
    assert fake.prepare.call_args.kwargs == {  # type: ignore[attr-defined]
        "method": method,
        "base_model": str(snapshot.resolve()),
        "cache_dir": str((tmp_path / "c").resolve()),
        "models_dir": str(snapshot.parent.resolve()),
        "force_build": True,
    }
    # A models directory from the environment that does not hold the snapshot
    # passed with --base_model is not handed on (setup_env would reject it).
    fake.prepare.reset_mock()  # type: ignore[attr-defined]
    monkeypatch.setenv(pins.MODELS_DIR_ENV, str(tmp_path / "other-models"))
    _run_setup(monkeypatch, "--method", method, "--base_model", str(snapshot))
    assert fake.prepare.call_args.kwargs["models_dir"] is None  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (("--method", "dspark"), "local BF16 Qwen/Qwen3-4B snapshot"),
        (("--method", "dspark", "--base_model", "Qwen/Qwen3-8B"), "is not a local directory"),
        (("--method", "dflash2"), "local BF16 Qwen/Qwen3-4B snapshot"),
        (("--method", "dflash2", "--base_model", "Qwen/Qwen3-8B"), "is not a local directory"),
        (("--method", "dflash2", "--base_model", "{snapshot}", "--image", "x"), "--image apply to --method eagle3"),
        (("--method", "dflash2", "--base_model", "{snapshot}", "--torchspec-commit", "abc"), "--torchspec-commit"),
        (
            ("--method", "dflash2", "--base_model", "{snapshot}", "--cache-dir", "~/.cache/amd-quark/eagle3"),
            "overlaps the EAGLE-3 cache",
        ),
        (("--method", "medusa"), "invalid choice"),
    ],
)
def test_setup_cli_rejects_bad_dflash_family_requests(
    argv: tuple[str, ...],
    message: str,
    snapshot: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    clean_env: dict[str, str],
) -> None:
    fake = types.ModuleType(SETUP_ENV)
    fake.prepare = Mock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, SETUP_ENV, fake)
    with pytest.raises(SystemExit):
        _run_setup(monkeypatch, *(arg.format(snapshot=snapshot) for arg in argv))
    assert message in capsys.readouterr().err
    fake.prepare.assert_not_called()  # type: ignore[attr-defined]


def test_documented_eagle3_setup_command_parses_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    prepare = Mock()
    monkeypatch.setattr(setup_cli, "prepare_environment", prepare)
    _run_setup(monkeypatch, "--base_model", "Qwen/Qwen3-8B")
    assert prepare.call_args.kwargs["base_model"] == "Qwen/Qwen3-8B"
    assert prepare.call_args.kwargs["image"] == "quark-specdec-rocm:latest"


# --- optional checks against real artifacts --------------------------------------


def test_real_qwen3_4b_snapshot_matches_the_pins() -> None:
    root = os.environ.get("QSD_QWEN3_4B_DIR")
    if not root:
        pytest.skip("set QSD_QWEN3_4B_DIR to a local Qwen/Qwen3-4B snapshot")
    model = Path(root)
    for name in ("config.json", "model.safetensors.index.json", "tokenizer_config.json", "vocab.json"):
        assert hashlib.sha256((model / name).read_bytes()).hexdigest() == pins.QWEN3_4B_FILE_SHA256[name], name
    check = geometry.check_target(
        model,
        embedding_key="model.embed_tokens.weight",
        lm_head_key="model.embed_tokens.weight",
        norm_key="model.norm.weight",
    )
    assert check.geometry == geometry.QWEN3_4B_GEOMETRY and check.max_token_id == 151668


def _torchspec_dir() -> Path:
    root = os.environ.get("QSD_TORCHSPEC_DIR")
    if not root or not (Path(root) / "torchspec" / "config" / "train_config.py").is_file():
        pytest.skip("set QSD_TORCHSPEC_DIR to a TorchSpec 076a738 checkout")
    return Path(root)


def _dataclass_fields(source: Path) -> dict[str, list[str]]:
    tree = ast.parse(source.read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            out[node.name] = [
                item.target.id
                for item in node.body
                if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
            ]
    return out


def test_schema_mirror_matches_torchspec_source() -> None:
    root = _torchspec_dir()
    train = _dataclass_fields(root / "torchspec" / "config" / "train_config.py")
    inference = _dataclass_fields(root / "torchspec" / "config" / "inference_config.py")
    mirror = tcfg.TORCHSPEC_SCHEMA
    for section, cls in (
        ("model", "ModelConfig"),
        ("dataset", "DatasetConfig"),
        ("training", "TrainingConfig"),
        ("logging", "LoggingConfig"),
        ("debug", "DebugConfig"),
    ):
        assert mirror[section] == frozenset(train[cls]), section
    assert mirror[""] | tcfg.TORCHSPEC_UNCOVERED[""] == frozenset(train["Config"])
    assert mirror["inference"] | tcfg.TORCHSPEC_UNCOVERED["inference"] == frozenset(inference["InferenceConfig"])
    assert mirror["inference.vllm"] == frozenset(inference["VllmConfig"])
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
    if commit.returncode == 0:
        assert commit.stdout.strip() == pins.TORCHSPEC_COMMIT


_CONTAINER_CHECK = r"""
import json, sys
from pathlib import Path
from omegaconf import OmegaConf
from torchspec.config.train_config import Config, config_to_flat_args, load_config
from torchspec.models.draft.auto import AutoDraftModelConfig, AutoEagle3DraftModel
from torchspec.train_entry import _resolve_batch_size, _validate_and_configure_dflash
from torchspec.data.dataset import load_conversation_dataset
import copy
import pyarrow as pa
import pyarrow.parquet as pq
import torch

def parquet(path, lengths):
    # The finalize_parquet.py row contract: one pretokenized conversation per row.
    rows = [{"data_id": f"row{i}", "input_ids": list(range(100, 100 + n)), "loss_mask": [0] * 8 + [1] * (n - 8),
             "seq_len": n, "loss_tokens": n - 8, "source": "s", "domain": "chat", "num_turns": 1}
            for i, n in enumerate(lengths)]
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path

work = Path(sys.argv[1])
cases = json.loads((work / "cases.json").read_text())
schema = OmegaConf.structured(Config)
out = {"schema": {s: sorted(schema[s].keys()) for s in ("model", "dataset", "training", "logging", "debug")}}
out["schema"]["inference"] = sorted(schema.inference.keys())
out["schema"]["inference.vllm"] = sorted(schema.inference.vllm.keys())
out["schema"][""] = sorted(schema.keys())
results = {}
for case in cases:
    cfg = load_config(config_path=str(work / case["yaml"]))  # OmegaConf struct merge: unknown keys raise
    args = config_to_flat_args(cfg)
    _resolve_batch_size(args)
    draft = AutoDraftModelConfig.from_file(str(work / case["draft"]))
    _validate_and_configure_dflash(args, draft)
    with torch.device("meta"):
        model = AutoEagle3DraftModel.from_config(draft)
    # TorchSpec's own loader takes the pretokenized rows as they are, with the
    # rendered dataset settings (no chat template), and refuses over-length rows.
    data_args = copy.copy(args)
    data_args.train_data_path = parquet(f"/tmp/{case['name']}.parquet", [40, 64, args.max_seq_length])
    prompts = load_conversation_dataset(data_args)
    loaded = [(p["data_id"], len(p["input_ids"]), p["formatted_prompt"]) for p in prompts]
    data_args.train_data_path = parquet(f"/tmp/{case['name']}-long.parquet", [args.max_seq_length + 1])
    try:
        load_conversation_dataset(data_args)
        over_length = "accepted"
    except ValueError as error:
        over_length = str(error)
    results[case["name"]] = {
        "config_class": type(draft).__name__,
        "global_batch_size": args.global_batch_size,
        "aux_hidden_states_layers": list(args.aux_hidden_states_layers),
        "num_target_layers": draft.num_target_layers,
        "target_layer_ids": list(draft.target_layer_ids),
        "head_dim": draft.head_dim,
        "rope_theta": float(draft.rope_theta),
        "block_size": getattr(draft, "block_size", None),
        "params": sum(p.numel() for p in model.parameters()),
        "max_grad_norm": args.max_grad_norm,
        "chat_template": args.chat_template,
        "min_loss_tokens": args.min_loss_tokens,
        "dflash_block_size": args.dflash_block_size,
        "last_hidden_states_prenorm": args.last_hidden_states_prenorm,
        "loaded": loaded,
        "over_length": over_length,
    }
out["results"] = results
print("QSD_RESULT " + json.dumps(out))
"""


def test_rendered_yaml_loads_in_torchspec_probe_image(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    """TorchSpec's own loader (OmegaConf struct) proves no unknown or misspelled key."""
    torchspec_dir = _torchspec_dir()
    image = os.environ.get("QSD_TORCHSPEC_TEST_IMAGE", "qsd-specdec-dflash-rocm:probe")
    if shutil.which("docker") is None:
        pytest.skip("docker is not available")
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True, check=False).returncode != 0:
        pytest.skip(f"image {image} is not present")
    work = tmp_path / "work"
    work.mkdir()
    cases = []
    for method in METHODS:
        for mode, load_path in (("fresh", None), ("resume", tmp_path / "checkpoints")):
            run = _resolve(method, snapshot, tmp_path / "run")
            draft = geometry.build_draft_config(run.algorithm)
            rendered = _render(run, tmp_path, load_path=load_path)
            name = f"{method}-{mode}"
            tcfg.write_yaml(rendered, work / f"{name}.yaml")
            geometry.write_draft_config(work / f"{name}.json", draft)
            cases.append({"name": name, "yaml": f"{name}.yaml", "draft": f"{name}.json"})
    (work / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    (work / "check.py").write_text(_CONTAINER_CHECK, encoding="utf-8")
    name = f"qsd-{getpass.getuser()}-impl-A-{secrets.token_hex(3)}"
    command = [
        "docker", "run", "--rm", "--network", "none", "--name", name,
        "--label", f"qsd.owner={getpass.getuser()}", "--label", "qsd.run_id=impl-A",
        "-e", "NUMBA_CACHE_DIR=/tmp/numba", "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-v", f"{work}:/work:ro", "-v", f"{torchspec_dir}:/workspace/TorchSpec:ro",
        "-w", "/tmp", "--entrypoint", "python3", image, "/work/check.py", "/work",
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=900)
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    (line,) = [line for line in result.stdout.splitlines() if line.startswith("QSD_RESULT ")]
    report = json.loads(line.removeprefix("QSD_RESULT "))
    mirror = tcfg.TORCHSPEC_SCHEMA
    for section, keys in report["schema"].items():
        assert mirror[section] | tcfg.TORCHSPEC_UNCOVERED.get(section, frozenset()) == frozenset(keys), section
    results = report["results"]
    for method, cls, block, params in (
        ("dspark", "DSparkConfig", 7, 1_004_177_409),
        ("dflash2", "DFlash2Config", 8, 1_021_316_352),
    ):
        for mode, gbs in (("fresh", 128), ("resume", 128)):
            got = results[f"{method}-{mode}"]
            assert got["config_class"] == cls
            assert got["global_batch_size"] == gbs
            assert got["aux_hidden_states_layers"] == got["target_layer_ids"] == [1, 9, 17, 25, 33]
            assert (got["num_target_layers"], got["head_dim"], got["rope_theta"]) == (5, 128, 1e6)
            assert (got["dflash_block_size"], got["max_grad_norm"], got["min_loss_tokens"]) == (block, 1.0, 32)
            assert got["chat_template"] is None and got["last_hidden_states_prenorm"] is True
            assert got["params"] == params
            if method == "dflash2":
                assert got["block_size"] == 8
            max_len = 4096 if method == "dspark" else 8192
            assert got["loaded"] == [["row0", 40, None], ["row1", 64, None], ["row2", max_len, None]]
            assert "above max_seq_length" in got["over_length"]


# --- adversarial-review regressions -------------------------------------------------


MANIFEST_BY_METHOD = {"dspark": "dspark_open_perfectblend.yaml", "dflash2": "dflash2_mixture_v1.yaml"}
TUNED_BY_METHOD = {"dspark": "dspark.markov_rank=128", "dflash2": "dflash2.selector_top_k=8"}


@pytest.mark.parametrize("method", METHODS)
def test_the_recipe_identity_follows_the_data_source_manifest_content(
    method: str, snapshot: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, clean_env: dict[str, str]
) -> None:
    assets = tmp_path / "assets"
    sources = assets / settings.DATA_SOURCES_DIR
    sources.mkdir(parents=True)
    manifest = sources / MANIFEST_BY_METHOD[method]
    manifest.write_text(f"version: 1\nname: {manifest.stem}\nstatus: draft\n", encoding="utf-8")
    monkeypatch.setattr(settings, "find_assets", lambda: assets)
    draft = _resolve(method, snapshot, tmp_path)
    assert draft.source_manifest_status == "draft"
    assert draft.source_manifest_sha256 == hashlib.sha256(manifest.read_bytes()).hexdigest()
    # Freezing the mixture in place (same file name) is a new recipe identity, never a silent edit.
    manifest.write_text(f"version: 1\nname: {manifest.stem}\nstatus: frozen\n", encoding="utf-8")
    frozen = _resolve(method, snapshot, tmp_path)
    assert frozen.source_manifest_status == "frozen" and frozen.recipe_sha256 != draft.recipe_sha256
    # The data-independent controls (keyed by the draft identity) survive freezing the mixture.
    assert frozen.draft_identity_sha256 == draft.draft_identity_sha256
    tuned = _resolve(method, snapshot, tmp_path, TUNED_BY_METHOD[method])
    assert tuned.draft_identity_sha256 != frozen.draft_identity_sha256
    manifest.write_text("version: 1\n", encoding="utf-8")
    assert _resolve(method, snapshot, tmp_path).source_manifest_status == "unknown"


def test_another_lineage_records_the_earlier_runs_and_no_evaluation_suite(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve("dflash2", snapshot, tmp_path / "run")
    first = lineage.materialize(lineage.plan_stage(run, new_lineage_id_value="dflash2-20261014T000000Z-aaaaaa"), run)
    record = lineage.load_lineage(first.lineage_root)
    # A run is not bound to an evaluation suite: neither record names a Gate Spec.
    assert "gate_spec_sha256" not in record and "new_lineage_reason" not in record
    assert record["follows_lineages"] == [] and record["data_source_manifest_sha256"] == run.source_manifest_sha256
    assert "gate_spec_sha256" not in lineage.load_stage(first.stage_dir)
    lineage.mark_stage(first.stage_dir, "failed")
    second = lineage.materialize(lineage.plan_stage(run, new_lineage_id_value="dflash2-20261014T000000Z-bbbbbb"), run)
    assert second.action == "new"
    assert lineage.load_lineage(second.lineage_root)["follows_lineages"] == ["dflash2-20261014T000000Z-aaaaaa"]
    with pytest.raises(ValueError, match="positive number of GPU-hours"):
        _resolve("dflash2", snapshot, tmp_path / "run", "execution.approved_gpu_hours=-1")
    assert _resolve("dflash2", snapshot, tmp_path / "run", "execution.approved_gpu_hours=40").approved_gpu_hours == 40.0


def test_mark_stage_writes_the_verdict_with_the_completion(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve("dflash2", snapshot, tmp_path / "run")
    plan = lineage.materialize(lineage.plan_stage(run, new_lineage_id_value="dflash2-20261014T000000Z-aaaaaa"), run)
    _fake_checkpoint(plan.checkpoints_dir, 2344)
    with pytest.raises(ValueError, match="records only"):
        lineage.mark_stage(plan.stage_dir, "completed", results={"identity": {}})
    stage = lineage.mark_stage(
        plan.stage_dir, "completed", final_iteration=2344, results={"train_verdict": {"verdict": "pass"}}
    )
    on_disk = lineage.load_stage(plan.stage_dir)
    assert (
        on_disk["status"] == "completed" and on_disk["train_verdict"] == {"verdict": "pass"} == stage["train_verdict"]
    )


def test_the_torchspec_cache_is_private_to_a_trainer_count(
    snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    narrow = _resolve("dflash2", snapshot, tmp_path / "run")
    wide = _resolve("dflash2", snapshot, tmp_path / "run", "topology.extractors=2", "topology.trainers=6")
    dev = tmp_path / "run" / "dflash2" / "data" / "final" / "dev_0123456789ab.parquet"
    paths = [
        tcfg.LaunchPaths.same_as_host(
            r, stage_dir=tmp_path / "s", train_data_path=dev, eval_data_path=dev, load_path=None
        )
        for r in (narrow, wide)
    ]
    assert paths[0].cache_dir.endswith("torchspec_cache/trainers4") and paths[1].cache_dir.endswith("trainers6")
    # The eval-cache key is TorchSpec 076a738's own (controller/eval.py), so the host sees the shards it writes.
    key = hashlib.md5(f"{dev}|{snapshot.resolve()}|8192|[1,9,17,25,33]".encode(), usedforsecurity=False).hexdigest()[
        :12
    ]
    cache = tcfg.eval_cache_dir(narrow, dev)
    assert cache == narrow.paths.method_root / "torchspec_cache" / "trainers4" / "eval_cache" / key
    rendered = {
        "cache_dir": paths[0].cache_dir,
        "dataset": {"eval_data_path": str(dev)},
        "model": {"target_model_path": str(snapshot.resolve())},
        "training": {"max_seq_length": 8192},
        "inference": {"aux_hidden_states_layers": [1, 9, 17, 25, 33]},
    }
    assert tcfg.rendered_eval_cache_dir(rendered) == cache
    cache.mkdir(parents=True)
    for rank in (0, 1):
        (cache / f"eval_rank_{rank}.pt").write_bytes(b"x")
    (cache / "eval_rank_2.pt.tmp").write_bytes(b"half")
    assert tcfg.eval_cache_partial(cache, 4) and not tcfg.eval_cache_complete(cache, 4)
    for rank in (2, 3):
        (cache / f"eval_rank_{rank}.pt").write_bytes(b"x")
    assert tcfg.eval_cache_complete(cache, 4) and not tcfg.eval_cache_partial(cache, 4)
    assert tcfg.eval_cache_partial(cache, 6)  # four shards are never what six ranks read


# --- Qwen3.8-27B target ---------------------------------------------------------

QWEN3_8_27B_RECIPES = {"dspark": "recipes/dspark_qwen3_8_27b_tulu3.yaml", "dflash2": "recipes/dflash2_qwen3_8_27b.yaml"}

# The multimodal checkpoint layout: geometry under text_config, the text model under model.language_model.
QWEN3_8_27B_CONFIG: dict[str, Any] = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "model_type": "qwen3_5",
    "tie_word_embeddings": False,
    "text_config": {
        "head_dim": 256,
        "hidden_size": 5120,
        "intermediate_size": 17408,
        "max_position_embeddings": 262144,
        "num_attention_heads": 24,
        "num_hidden_layers": 64,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "vocab_size": 248320,
    },
}


def _weight_map_27b(num_layers: int = 64) -> dict[str, str]:
    weights = {f"model.language_model.layers.{i}.mlp.up_proj.weight": "shard-1" for i in range(num_layers)}
    weights |= {f"mtp.layers.0.{name}": "shard-2" for name in ("mlp.up_proj.weight", "norm.weight")}
    weights |= {
        "model.language_model.embed_tokens.weight": "shard-1",
        "model.language_model.norm.weight": "shard-2",
        "lm_head.weight": "shard-2",
        "model.visual.blocks.0.attn.qkv.weight": "shard-2",
    }
    return weights


def _write_qwen3_8_27b_snapshot(root: Path, *, layers: int = 64) -> Path:
    """A metadata-only Qwen3.8-27B snapshot: hybrid text_config, language-model keys, untied head."""
    _write_snapshot(root, config=QWEN3_8_27B_CONFIG, weight_map=_weight_map_27b(layers), last_token_id=248076)
    (root / "vocab.json").write_text(json.dumps({"!": 0, "a": 248000}), encoding="utf-8")
    added = {str(i): {"content": f"<special_{i}>", "special": True} for i in range(248044, 248077)}
    (root / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": added}), encoding="utf-8")
    return root


@pytest.fixture
def snapshot_27b(tmp_path: Path) -> Path:
    return _write_qwen3_8_27b_snapshot(tmp_path / "models" / "Qwen3.8-27B")


def _resolve_27b(snapshot_27b: Path, run_root: Path, *overrides: str, method: str = "dflash2") -> settings.ResolvedRun:
    cfg = run_module.load_config(
        QWEN3_8_27B_RECIPES[method],
        [f"model.target_model_path={snapshot_27b}", f"training.output_dir={run_root}", *overrides],
    )
    return settings.resolve(cfg, environ={})


def test_qwen3_8_27b_recipe_selects_its_target_and_plan(
    snapshot_27b: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve_27b(snapshot_27b, tmp_path / "run", method="dspark")
    assert run.target is targets.QWEN3_8_27B and run.deviations == ()
    assert run.algorithm == qcfg.DSPARK_QWEN3_8_27B_PLAN and run.model == dataclasses.replace(
        qcfg.QWEN3_8_27B_TARGET_MODEL_PLAN, target_model_path=str(snapshot_27b)
    )
    assert (run.target_layer_ids, run.mask_token_id) == ((3, 15, 31, 47, 59), 248077)
    assert run.data.generation.presence_penalty == 1.5 and run.data.generation.enable_thinking is False
    assert run.training.shuffle_dataset is True
    assert run.gate.suite == "spec-bench" and run.gate.control_remeasure is None
    assert run.exact_pool and run.stage == qcfg.StageBudget(
        n_epoch=3, train_rows=852_398, global_batch_size=128, warmup_ratio=0.04
    )
    # The 4B recipe keeps its own target and plan.
    assert _resolve("dspark", _write_snapshot(tmp_path / "models" / "Qwen3-4B"), tmp_path / "r4").target is (
        targets.QWEN3_4B
    )


@pytest.mark.parametrize("n_epoch", [1, 3, 5])
def test_qwen3_8_27b_trains_n_epoch_epochs_over_the_whole_pool(
    n_epoch: int, snapshot_27b: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve_27b(snapshot_27b, tmp_path / "run", f"training.n_epoch={n_epoch}", method="dspark")
    stage = run.stage
    assert run.lineage.lineage_id is None and run.exact_pool
    assert (stage.n_epoch, stage.train_rows, stage.global_batch_size) == (n_epoch, 852_398, 128)
    assert stage.cumulative_sample_passes == n_epoch * (852_398 // 128) * 128
    pinned = settings.pin_train_rows(run, 730_381)
    assert (pinned.stage.train_rows, pinned.stage.cumulative_sample_passes) == (730_381, n_epoch * 5706 * 128)
    assert (pinned.stage.steps_per_epoch, pinned.stage.num_train_steps) == (5706, n_epoch * 5706)
    assert pinned.recipe_sha256 == run.recipe_sha256
    assert settings.pin_train_rows(pinned, 730_381) is pinned
    assert tcfg.compute_save_interval(pinned.stage, pinned.training) == n_epoch * 5706 // 8
    # 45 minutes at 40 samples/s and GBS 128 is 843 steps.
    assert tcfg.compute_save_interval(pinned.stage, pinned.training, samples_per_second=40.0) == min(
        843, n_epoch * 5706 // 8
    )
    with pytest.raises(ValueError, match="the plan needs >= 100"):
        settings.pin_train_rows(_resolve_27b(snapshot_27b, tmp_path / "run", method="dspark"), 3000)
    with pytest.raises(ValueError, match="expected 1..852398"):
        settings.pin_train_rows(run, 900_000)


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("budgets.full-r3.prefix_rows=852398", "'budgets' is removed"),
        ("training.n_epoch=0", "training.n_epoch must be an integer >= 1"),
        ("dspark.mask_token_id=248044", "dspark.mask_token_id=248044 contradicts"),
        ("dspark.num_draft_layers=6", "dspark.num_draft_layers=6 contradicts"),
        ("model.lm_head_key=model.language_model.embed_tokens.weight", "model.lm_head_key=.* contradicts"),
        ("data.source_manifest=dspark_open_perfectblend.yaml", "contradicts the plan value 'dspark_tulu3"),
        ("execution.profile=full-r3", "execution.profile is removed"),
        ("gate.quality.temperature=0.7", "the evaluation protocol is fixed"),
        ("gate.suite=mmlu", "is not a known evaluation suite"),
    ],
)
def test_qwen3_8_27b_plan_invariants_are_enforced(
    override: str, message: str, snapshot_27b: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match=message):
        _resolve_27b(snapshot_27b, tmp_path / "run", override, method="dspark")


def test_qwen3_8_27b_tunables_are_recorded_deviations(
    snapshot_27b: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    base = _resolve_27b(snapshot_27b, tmp_path / "run", method="dspark")
    unshuffled = _resolve_27b(snapshot_27b, tmp_path / "run", "training.shuffle_dataset=false", method="dspark")
    assert unshuffled.deviations == ("training.shuffle_dataset=False (plan True)",)
    assert unshuffled.recipe_sha256 != base.recipe_sha256


def test_qwen3_8_27b_target_check_and_draft_config(snapshot_27b: Path, tmp_path: Path) -> None:
    spec = targets.QWEN3_8_27B
    keys = {"embedding_key": spec.embedding_key, "lm_head_key": spec.lm_head_key, "norm_key": spec.norm_key}
    checked = spec.check(snapshot_27b, **keys)
    assert checked.geometry == spec.geometry and checked.max_token_id == 248076
    with pytest.raises(ValueError, match="not the expected Qwen/Qwen3.8-27B target.*missing \\[63\\]"):
        spec.check(_write_qwen3_8_27b_snapshot(tmp_path / "short", layers=63), **keys)
    with pytest.raises(ValueError, match="architectures/model_type"):
        spec.check(_write_snapshot(tmp_path / "qwen3-4b"), **keys)
    # The Qwen3-4B check still refuses the hybrid target.
    with pytest.raises(ValueError, match="not the expected Qwen3-4B target"):
        geometry.check_target(
            snapshot_27b, embedding_key=spec.embedding_key, lm_head_key=spec.lm_head_key, norm_key=spec.norm_key
        )

    draft = spec.draft_config(qcfg.DSPARK_QWEN3_8_27B_PLAN, "dspark")
    # TorchSpec 076a738 configs/ci/qwen3_8_27b_dspark_draft.json, except Quark's mask (above the tokenizer).
    reference = {
        "hidden_size": 5120,
        "intermediate_size": 8192,
        "num_hidden_layers": 5,
        "num_attention_heads": 40,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 248320,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 262144,
        "rope_theta": 10000000.0,
        "num_target_layers": 5,
        "target_hidden_size": 5120,
        "target_num_hidden_layers": 64,
        "target_layer_ids": [3, 15, 31, 47, 59],
        "mask_token_id": 248077,
        "markov_rank": 256,
        "markov_head_type": "vanilla",
        "enable_confidence_head": True,
        "confidence_head_with_markov": True,
        "tie_word_embeddings": False,
    }
    assert {key: draft[key] for key in reference} == reference
    geometry.check_draft_config(draft, qcfg.DSPARK_QWEN3_8_27B_PLAN, spec.geometry, spec.draft_shapes["dspark"])
    with pytest.raises(
        ValueError, match="differs from the dspark recipe in: head_dim, intermediate_size, num_attention_heads"
    ):
        geometry.check_draft_config(draft, qcfg.DSPARK_QWEN3_8_27B_PLAN, spec.geometry)  # the target's layer shape


def test_qwen3_8_27b_torchspec_config_loads_the_language_model_only(
    snapshot_27b: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve_27b(snapshot_27b, tmp_path / "run", "training.shuffle_dataset=false", method="dspark")
    weights = geometry.load_weight_map(snapshot_27b)
    rendered = _render(run, tmp_path, draft=run.target.draft_config(run.algorithm, run.method), weights=weights)
    assert rendered["inference"]["vllm"]["extra_args"] == {
        "max_num_batched_tokens": 8192,
        "language_model_only": True,
        "enforce_eager": True,
    }
    assert rendered["inference"]["aux_hidden_states_layers"] == [3, 15, 31, 47, 59]
    assert rendered["mooncake"]["hidden_dim"] == 5120 and rendered["dataset"]["shuffle_dataset"] is False
    model = rendered["model"]
    assert (model["embedding_key"], model["lm_head_key"], model["norm_key"]) == (
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.norm.weight",
    )
    # Qwen3-4B renders exactly what its template held before: no target arguments, shuffled.
    run_4b = _resolve("dspark", _write_snapshot(tmp_path / "models" / "Qwen3-4B"), tmp_path / "r4")
    rendered_4b = _render(run_4b, tmp_path / "r4")
    assert rendered_4b["inference"]["vllm"]["extra_args"] == {"max_num_batched_tokens": 8192}
    assert rendered_4b["dataset"]["shuffle_dataset"] is True


def test_qwen3_8_27b_snapshot_resolves_from_the_models_dir(snapshot_27b: Path, tmp_path: Path) -> None:
    models = snapshot_27b.parent
    target = targets.QWEN3_8_27B
    assert settings.resolve_base_model_dir("Qwen/Qwen3.8-27B", models, target) == snapshot_27b
    with pytest.raises(ValueError, match="Qwen3.8-27B/"):
        settings.resolve_base_model_dir("Qwen/Qwen3.8-27B", None, target)
    assert targets.for_hf_id("Qwen/Qwen3.8-27B") is targets.for_revision(pins.QWEN3_8_27B_REVISION) is target
    with pytest.raises(ValueError, match="supported: Qwen/Qwen3-4B@1cfa9a7, Qwen/Qwen3.8-27B@1d4bf0f"):
        targets.for_revision("main")


@pytest.mark.skipif(not os.environ.get("QSD_QWEN3_8_27B_DIR"), reason="set QSD_QWEN3_8_27B_DIR to the local snapshot")
def test_real_qwen3_8_27b_snapshot_matches_its_target() -> None:
    from quark.experimental.speculative_decoding.dflash_family import setup_env

    model = Path(os.environ["QSD_QWEN3_8_27B_DIR"])
    spec = targets.QWEN3_8_27B
    spec.check(model, embedding_key=spec.embedding_key, lm_head_key=spec.lm_head_key, norm_key=spec.norm_key)
    assert setup_env.detect_target(model) is spec
    info = setup_env.verify_model_snapshot(model)
    assert (info["hf_id"], info["revision"], info["verified"]) == (spec.hf_id, spec.revision, True)


def test_targets_are_found_by_revision_id_and_snapshot(snapshot: Path, snapshot_27b: Path) -> None:
    assert targets.for_revision(pins.QWEN3_4B_REVISION) is targets.QWEN3_4B
    assert targets.for_revision(pins.QWEN3_8_27B_REVISION) is targets.QWEN3_8_27B
    assert targets.for_hf_id("Qwen/Qwen3.8-27B") is targets.QWEN3_8_27B
    assert targets.for_hf_id("Qwen/Qwen3-8B") is None
    with pytest.raises(ValueError, match="contradicts the plan.*Qwen/Qwen3.8-27B@1d4bf0f"):
        targets.for_revision("main")
    # An unrecognized snapshot is named by its directory, else treated as the default target.
    assert targets.for_snapshot(snapshot_27b) is targets.QWEN3_8_27B
    assert targets.for_snapshot(snapshot) is targets.QWEN3_4B


def test_pinned_tables_describe_one_snapshot_each() -> None:
    for target in targets.TARGETS:
        assert len(target.revision) == 40 and "config.json" in target.file_sha256
        assert all(len(sha) == 64 for sha in target.file_sha256.values())
    shards = [name for name in pins.QWEN3_8_27B_FILE_SHA256 if name.endswith(".safetensors")]
    assert len(shards) == 18 and all(name.endswith("-of-00018.safetensors") for name in shards)


def test_the_27b_recipe_resolves_to_its_own_plan(snapshot_27b: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    run = _resolve_27b(snapshot_27b, tmp_path / "run")
    assert run.algorithm == qcfg.DFLASH2_QWEN3_8_27B_PLAN and run.deviations == ()
    assert run.target_layer_ids == (1, 16, 31, 46, 61) and run.mask_token_id == 248077
    assert (run.model.embedding_key, run.model.lm_head_key, run.model.norm_key) == (
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.norm.weight",
    )
    # Everything except the target is the shared plan: the Gate Spec, data and serving are not re-tuned.
    four = qcfg.DFLASH2_QWEN3_4B_PLAN
    assert dataclasses.replace(run.algorithm, target_layer_ids=four.target_layer_ids, mask_token_id=151669) == four
    assert run.gate == qcfg.DFLASH2_GATE_SPEC and run.serving == qcfg.DFLASH2_SERVING_PLAN


def test_the_27b_and_4b_recipes_are_different_lineages(
    snapshot: Path, snapshot_27b: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    big = _resolve_27b(snapshot_27b, tmp_path / "run")
    small = _resolve("dflash2", snapshot, tmp_path / "run")
    assert big.recipe_sha256 != small.recipe_sha256
    assert big.draft_identity_sha256 != small.draft_identity_sha256


def test_a_recipe_cannot_pair_a_target_with_another_targets_taps(
    snapshot_27b: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    with pytest.raises(ValueError, match=r"dflash2\.target_layer_ids"):
        _resolve_27b(snapshot_27b, tmp_path / "run", "dflash2.target_layer_ids=[1, 9, 17, 25, 33]")
    # Another revision selects another target's plan, which the 27B keys and taps contradict.
    with pytest.raises(ValueError, match=r"model.embedding_key=.*dflash2.mask_token_id=248077 contradicts"):
        _resolve_27b(snapshot_27b, tmp_path / "run", f"model.revision={pins.QWEN3_4B_REVISION}")


def test_the_27b_models_dir_lookup_names_its_snapshot(tmp_path: Path, clean_env: dict[str, str]) -> None:
    with pytest.raises(ValueError, match=r"Qwen/Qwen3.8-27B@1d4bf0f snapshot as Qwen3.8-27B/"):
        settings.resolve_base_model_dir("Qwen/Qwen3.8-27B", tmp_path, targets.QWEN3_8_27B)
    with pytest.raises(ValueError, match="holding Qwen3.8-27B/"):
        settings.resolve_base_model_dir("Qwen/Qwen3.8-27B", None)


def test_check_target_accepts_the_nested_27b_layout(snapshot_27b: Path) -> None:
    target = targets.QWEN3_8_27B
    keys = {
        "embedding_key": "model.language_model.embed_tokens.weight",
        "lm_head_key": "lm_head.weight",
        "norm_key": "model.language_model.norm.weight",
        "layer_key_prefix": "model.language_model.layers",
    }
    kwargs = {
        "expected": target.geometry,
        "expected_last_token_id": target.last_token_id,
        "architectures": target.architectures,
        "model_type": target.model_type,
        "label": target.name,
    }
    check = geometry.check_target(snapshot_27b, **keys, **kwargs)
    assert check.geometry == geometry.QWEN3_8_27B_GEOMETRY and check.max_token_id == 248076
    # The 4B defaults refuse it, naming the target they expect.
    with pytest.raises(ValueError, match="not the expected Qwen3-4B target"):
        geometry.check_target(snapshot_27b, **keys)
    # A missing decoder layer is found through the language_model prefix.
    broken = _write_snapshot(
        snapshot_27b.parent / "broken", config=QWEN3_8_27B_CONFIG, weight_map=_weight_map_27b(63), last_token_id=248076
    )
    (broken / "tokenizer_config.json").write_text(
        (snapshot_27b / "tokenizer_config.json").read_text(), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="decoder layers differ from num_hidden_layers=64"):
        geometry.check_target(broken, **keys, **kwargs)


def test_the_27b_draft_config_and_rendered_yaml_follow_its_geometry(
    snapshot_27b: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    run = _resolve_27b(snapshot_27b, tmp_path / "run")
    target = targets.for_revision(run.model.revision)
    draft = geometry.build_draft_config(run.algorithm, target.geometry)
    assert (draft["hidden_size"], draft["intermediate_size"], draft["head_dim"]) == (5120, 17408, 256)
    assert draft["num_target_layers"] == 5 and draft["target_num_hidden_layers"] == 64
    assert draft["dflash_config"]["target_layer_ids"] == [1, 16, 31, 46, 61]
    assert draft["dflash_config"]["mask_token_id"] == 248077 and draft["rope_theta"] == 10_000_000.0
    geometry.check_draft_config(draft, run.algorithm, target.geometry)
    with pytest.raises(ValueError, match=r"must lie in \[0, 36\)"):
        geometry.check_draft_config(draft, run.algorithm)  # the 4B geometry default
    stage = tmp_path / "stage"
    stage.mkdir()
    paths = tcfg.LaunchPaths.same_as_host(
        run,
        stage_dir=stage,
        train_data_path=tmp_path / "train.parquet",
        eval_data_path=tmp_path / "dev.parquet",
        load_path=None,
    )
    rendered = tcfg.render(
        run,
        paths=paths,
        seed=0,
        draft_config=draft,
        weight_map=geometry.load_weight_map(run.paths.base_model_dir),
    )
    assert rendered["mooncake"]["hidden_dim"] == 5120
    assert rendered["inference"]["aux_hidden_states_layers"] == [1, 16, 31, 46, 61]
    assert rendered["model"]["lm_head_key"] == "lm_head.weight"
    assert rendered["training"]["dflash_num_target_layers"] == 5


def test_real_qwen3_8_27b_snapshot_matches_the_pins() -> None:
    root = os.environ.get("QSD_QWEN3_8_27B_DIR")
    if not root:
        pytest.skip("set QSD_QWEN3_8_27B_DIR to a local Qwen/Qwen3.8-27B snapshot")
    model = Path(root)
    for name in ("config.json", "model.safetensors.index.json", "tokenizer_config.json", "vocab.json"):
        assert hashlib.sha256((model / name).read_bytes()).hexdigest() == pins.QWEN3_8_27B_FILE_SHA256[name], name
    target = targets.QWEN3_8_27B
    check = geometry.check_target(
        model,
        embedding_key=target.model.embedding_key,
        lm_head_key=target.model.lm_head_key,
        norm_key=target.model.norm_key,
        expected=target.geometry,
        expected_last_token_id=target.last_token_id,
        architectures=target.architectures,
        model_type=target.model_type,
        label=target.name,
    )
    assert check.max_token_id == 248076
    # Every shard the index names is pinned, and nothing else is.
    shards = set(geometry.load_weight_map(model).values())
    assert shards == {name for name in pins.QWEN3_8_27B_FILE_SHA256 if name.endswith(".safetensors")}


@pytest.mark.parametrize("method", ["dspark", "dflash2"])
def test_gate_suite_selects_a_pinned_suite_without_binding_the_run(
    method: str, snapshot: Path, tmp_path: Path, clean_env: dict[str, str]
) -> None:
    spec_bench = _resolve(method, snapshot, tmp_path / "run")
    deepspec = _resolve(method, snapshot, tmp_path / "run", "gate.suite=deepspec")
    assert (spec_bench.gate.suite, deepspec.gate.suite) == ("spec-bench", "deepspec")
    assert spec_bench.deviations == deepspec.deviations == ()
    # The evaluation suite is not part of the run's identity: one trained run serves every suite.
    assert spec_bench.recipe_sha256 == deepspec.recipe_sha256
    method_root = tmp_path / "run" / method
    assert spec_bench.paths.gate_dir == method_root / "gate" / "spec-bench"
    assert deepspec.paths.gate_dir == method_root / "gate" / "deepspec"
    assert spec_bench.paths.gate_root == deepspec.paths.gate_root == method_root / "gate"
    assert spec_bench.paths.gsm8k_dir == deepspec.paths.gsm8k_dir == method_root / "gate" / "gsm8k"
    assert spec_bench.paths.suite_sources_dir("deepspec") == method_root / "gate" / "sources" / "deepspec"
    with pytest.raises(ValueError, match="gate.suite='mmlu' is not a known evaluation suite"):
        _resolve(method, snapshot, tmp_path / "run", "gate.suite=mmlu")


def test_every_recipe_evaluates_on_spec_bench_by_default() -> None:
    assert qcfg.DFLASH_EVAL_SUITES == ("spec-bench", "deepspec")
    for name in ("dspark_qwen3_4b", "dspark_qwen3_8_27b_tulu3", "dflash2_qwen3_4b", "dflash2_qwen3_8_27b"):
        gate = yaml.safe_load((Path(qcfg.__file__).parent / "recipes" / f"{name}.yaml").read_text(encoding="utf-8"))[
            "gate"
        ]
        assert gate["suite"] == "spec-bench", name
        assert gate["quality"] == {"temperature": 0.0}, name
        assert not {"suite_tasks", "suite_rows", "humaneval_in_macro", "first_turn_only"} & set(gate), name


def test_eval_rerun_reason_is_gone(snapshot: Path, tmp_path: Path, clean_env: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="execution.eval_rerun_reason is removed"):
        _resolve("dflash2", snapshot, tmp_path, "execution.eval_rerun_reason=again")
