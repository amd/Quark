#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Lineages and the stage of DSpark and DFlash2 training.
A lineage is one training run of ``training.n_epoch`` epochs, kept in one stage directory; a *resume* is a crash
restart inside that stage and must match its identity. Every ``load_path`` stays inside its lineage root; nothing
under ``controls/`` is a training input."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import secrets
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quark.experimental.speculative_decoding.config import DFLASH_STAGE_NAME
from quark.experimental.speculative_decoding.dflash_family import checkpoints, pins
from quark.experimental.speculative_decoding.dflash_family.geometry import (
    check_draft_config,
    draft_config_bytes,
    load_weight_map,
    write_draft_config,
)
from quark.experimental.speculative_decoding.dflash_family.settings import (
    LINEAGE_ID_PATTERN,
    ResolvedRun,
    canonical_json,
)
from quark.experimental.speculative_decoding.dflash_family.train_config import (
    LaunchPaths,
    identity_sha256,
    render,
    write_yaml,
)
from quark.experimental.speculative_decoding.utils.logging import get_logger

logger = get_logger(__name__)

LINEAGE_SCHEMA = "qsd_dflash_lineage_v1"
STAGE_SCHEMA = "qsd_dflash_stage_v1"
# Checkpoint layout, completeness and hashing have one implementation: checkpoints.py.
TRACKER_FILE = checkpoints.TRACKER_FILE
ACTIONS = ("new", "restart", "resume")
STAGE_STATUSES = ("planned", "running", "failed", "completed")
# Files TorchSpec writes into a complete iter_* directory (meta.json last).
CHECKPOINT_REQUIRED = checkpoints.REQUIRED_ENTRIES
# Fields of the stage identity a resume must match exactly.
IDENTITY_FIELDS = (
    "recipe_sha256",
    "torchspec_commit",
    "torchspec_yaml_identity_sha256",
    "draft_config_sha256",
    "train_data_sha256",
    "eval_data_sha256",
    "train_rows",
    "global_batch_size",
    "micro_batch_size",
    "draft_accumulation_steps",
    "trainers",
    "extractors",
    "seed",
    "max_seq_length",
    "min_loss_tokens",
    "num_train_steps",
    "lr_total_steps",
    "warmup_ratio",
    "save_interval",
)


@dataclasses.dataclass(frozen=True)
class StagePlan:
    """What the next launch of a stage must do (see :func:`plan_stage`)."""

    action: str
    method: str
    lineage_id: str
    lineage_root: Path
    stage_dir: Path
    seed: int
    # TorchSpec training.load_path (host path); None for a fresh start.
    load_path: Path | None
    # stage.json of an existing stage (resume/restart), else None.
    recorded: Mapping[str, Any] | None
    # Recorded save interval to reuse (resume/restart), else None.
    save_interval: int | None
    # Incomplete iter_* directories newer than the tracker (resume only).
    stale_iterations: tuple[str, ...] = ()

    @property
    def stage_json(self) -> Path:
        return self.stage_dir / "stage.json"

    @property
    def train_dir(self) -> Path:
        """TorchSpec ``output_dir``."""
        return self.stage_dir / "train"

    @property
    def checkpoints_dir(self) -> Path:
        return self.train_dir / "checkpoints"

    @property
    def draft_config_path(self) -> Path:
        return self.stage_dir / "draft_config.json"

    @property
    def torchspec_yaml_path(self) -> Path:
        return self.stage_dir / "torchspec.yaml"

    @property
    def metrics_path(self) -> Path:
        return self.stage_dir / "metrics.jsonl"

    @property
    def logs_dir(self) -> Path:
        return self.stage_dir / "logs"

    @property
    def wandb_dir(self) -> Path:
        return self.stage_dir / "wandb"

    @property
    def exports_dir(self) -> Path:
        return self.stage_dir / "exports"

    @property
    def eval_dir(self) -> Path:
        return self.stage_dir / "eval"

    @property
    def report_path(self) -> Path:
        return self.stage_dir / "report.json"


def new_lineage_id(method: str, *, now: datetime | None = None, suffix: str | None = None) -> str:
    """Return ``{method}-{utc yyyymmddThhmmssZ}-{6 hex}``."""
    stamp = (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    lineage_id = f"{method}-{stamp}-{suffix or secrets.token_hex(3)}"
    if not LINEAGE_ID_PATTERN.match(lineage_id):
        raise ValueError(f"invalid lineage id {lineage_id!r}")
    return lineage_id


def stage_dir(lineage_root: Path) -> Path:
    return Path(lineage_root) / "stages" / DFLASH_STAGE_NAME


def plan_stage(resolved: ResolvedRun, *, new_lineage_id_value: str | None = None) -> StagePlan:
    """Decide new / restart / resume for the run (read-only); raises ``ValueError`` on a rule break."""
    lineage_id = resolved.lineage.lineage_id
    if lineage_id is None:
        lineage_id = new_lineage_id_value or new_lineage_id(resolved.method)
        root = resolved.paths.lineage_root(lineage_id)
        if root.exists():
            raise ValueError(f"lineage {lineage_id} already exists at {root}; refusing to overwrite it")
        return StagePlan(
            action="new",
            method=resolved.method,
            lineage_id=lineage_id,
            lineage_root=root,
            stage_dir=stage_dir(root),
            seed=resolved.training.seed,
            load_path=None,
            recorded=None,
            save_interval=None,
        )

    root = resolved.paths.lineage_root(lineage_id)
    lineage = load_lineage(root)
    if lineage.get("method") != resolved.method:
        raise ValueError(f"lineage {lineage_id} is a {lineage.get('method')} lineage, not {resolved.method}")
    if lineage.get("recipe_sha256") != resolved.recipe_sha256:
        raise ValueError(
            f"the recipe changed since lineage {lineage_id} was created (recipe sha {resolved.recipe_sha256[:12]} != "
            f"{str(lineage.get('recipe_sha256'))[:12]}). A recipe revision starts a new lineage, which "
            "is another run: rerun without execution.run_dir to start it."
        )
    directory = stage_dir(root)
    if not (directory / "stage.json").is_file():
        raise ValueError(f"lineage {lineage_id} has no stage ({directory}/stage.json does not exist)")
    return _plan_existing_stage(resolved, root, directory, lineage_id)


def materialize(
    plan: StagePlan,
    resolved: ResolvedRun,
    *,
    data_manifest_sha256: str | None = None,
    now: datetime | None = None,
) -> StagePlan:
    """Create the directories and manifests the plan needs (``lineage.json``, ``stage.json``) and return the plan."""
    stamp = _utc(now)
    if plan.action == "new":
        earlier = sorted({entry["lineage_id"] for entry in lineage_stages(resolved)})
        plan.lineage_root.mkdir(parents=True, exist_ok=False)
        record: dict[str, Any] = {
            "schema": LINEAGE_SCHEMA,
            "lineage_id": plan.lineage_id,
            "method": plan.method,
            "seed": resolved.training.seed,
            "created_utc": stamp,
            "recipe_sha256": resolved.recipe_sha256,
            "data_source_manifest_sha256": resolved.source_manifest_sha256,
            "follows_lineages": earlier,
            "torchspec_commit": pins.TORCHSPEC_COMMIT,
            "target": {"hf_id": resolved.target.hf_id, "revision": resolved.model.revision},
            "data_manifest_sha256": {},
            "history": [],
        }
        _write_json(plan.lineage_root / "lineage.json", record)
    if plan.action == "new":
        if plan.stage_dir.exists():
            raise ValueError(f"stage directory {plan.stage_dir} already exists; refusing to reuse it")
        plan.stage_dir.mkdir(parents=True)
        stage: dict[str, Any] = {
            "schema": STAGE_SCHEMA,
            "lineage_id": plan.lineage_id,
            "method": plan.method,
            "status": "planned",
            "created_utc": stamp,
            "action": plan.action,
            "seed": plan.seed,
            "budget": {
                "n_epoch": resolved.stage.n_epoch,
                "train_rows": resolved.stage.train_rows,
                "steps_per_epoch": resolved.stage.steps_per_epoch,
                "cumulative_sample_passes": resolved.stage.cumulative_sample_passes,
                "global_batch_size": resolved.stage.global_batch_size,
                "num_train_steps": resolved.stage.num_train_steps,
                "warmup_ratio": resolved.stage.warmup_ratio,
            },
            "identity": None,
            "final_iteration": None,
            "selected_iteration": None,
            "completed_utc": None,
            "launches": [],
        }
        _write_json(plan.stage_json, stage)
    for directory in (plan.logs_dir, plan.eval_dir, plan.exports_dir):
        directory.mkdir(parents=True, exist_ok=True)
    _append_history(plan, resolved, plan.action, stamp, data_manifest_sha256)
    return plan


def stage_identity(
    resolved: ResolvedRun,
    rendered: Mapping[str, Any],
    *,
    draft_config_sha256: str,
    train_data_sha256: str,
    eval_data_sha256: str,
) -> dict[str, Any]:
    """The values a crash resume must reproduce exactly (see :data:`IDENTITY_FIELDS`)."""
    training = rendered["training"]
    identity = {
        "recipe_sha256": resolved.recipe_sha256,
        "torchspec_commit": pins.TORCHSPEC_COMMIT,
        "torchspec_yaml_identity_sha256": identity_sha256(rendered),
        "draft_config_sha256": draft_config_sha256,
        "train_data_sha256": train_data_sha256,
        "eval_data_sha256": eval_data_sha256,
        "train_rows": resolved.stage.train_rows,
        "global_batch_size": resolved.stage.global_batch_size,
        "micro_batch_size": training["micro_batch_size"],
        "draft_accumulation_steps": training["draft_accumulation_steps"],
        "trainers": training["training_num_gpus_per_node"],
        "extractors": rendered["inference"]["inference_num_gpus"],
        "seed": training["seed"],
        "max_seq_length": training["max_seq_length"],
        "min_loss_tokens": rendered["dataset"]["min_loss_tokens"],
        "num_train_steps": training["num_train_steps"],
        "lr_total_steps": training["lr_total_steps"],
        "warmup_ratio": training["warmup_ratio"],
        "save_interval": training["save_interval"],
    }
    return identity


def record_launch(
    plan: StagePlan,
    identity: Mapping[str, Any],
    *,
    torchspec_yaml_sha256: str,
    now: datetime | None = None,
) -> None:
    """Record (first launch) or verify (restart/resume) the stage identity; raises ``ValueError`` listing differing
    fields."""
    recorded = _check_identity(plan, identity)
    stage = load_stage(plan.stage_dir)
    stage["identity"] = dict(identity) if recorded is None else recorded
    stage["status"] = "running"
    stage.setdefault("launches", []).append(
        {
            "utc": _utc(now),
            "action": plan.action,
            "load_path": None if plan.load_path is None else _relative(plan.load_path, plan.lineage_root),
            "torchspec_yaml_sha256": torchspec_yaml_sha256,
        }
    )
    _write_json(plan.stage_json, stage)


def mark_stage(
    stage_directory: Path,
    status: str,
    *,
    final_iteration: int | None = None,
    selected_iteration: int | None = None,
    results: Mapping[str, Any] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Update a stage's status; ``completed`` requires a complete final checkpoint.
    ``selected_iteration`` (default: the final one) is what export and eval use; ``results`` update atomically.
    """
    if status not in STAGE_STATUSES:
        raise ValueError(f"status must be one of {STAGE_STATUSES}, got {status!r}")
    unknown = sorted(set(results or {}) - set(STAGE_RESULT_FIELDS))
    if unknown:
        raise ValueError(f"mark_stage records only {STAGE_RESULT_FIELDS} as results, not {unknown}")
    stage_directory = Path(stage_directory)
    stage = load_stage(stage_directory)
    stage.update(results or {})
    checkpoints = stage_directory / "train" / "checkpoints"
    if status == "completed":
        final = final_iteration if final_iteration is not None else latest_checkpoint(checkpoints)
        if final is None:
            raise ValueError(f"{checkpoints} has no complete checkpoint; the stage cannot be completed")
        selected = final if selected_iteration is None else selected_iteration
        for iteration in {final, selected}:
            problems = checkpoint_problems(checkpoints / iteration_dir_name(iteration))
            if problems:
                raise ValueError(f"iteration {iteration} is not a complete checkpoint: {', '.join(problems)}")
        stage.update(final_iteration=final, selected_iteration=selected, completed_utc=_utc(now))
    stage["status"] = status
    _write_json(stage_directory / "stage.json", stage)
    return stage


# Fields of stage.json that only update_stage() writes (results, never identity or budget).
STAGE_RESULT_FIELDS = (
    "final_checkpoint",
    "train_verdict",
    "throughput",
    "retention",
)


def update_stage(stage_directory: Path, **fields: Any) -> dict[str, Any]:
    """Record stage results (:data:`STAGE_RESULT_FIELDS`) in ``stage.json``; identity and budget stay untouched."""
    unknown = sorted(set(fields) - set(STAGE_RESULT_FIELDS))
    if unknown:
        raise ValueError(f"update_stage records only {STAGE_RESULT_FIELDS}, not {unknown}")
    stage_directory = Path(stage_directory)
    stage = load_stage(stage_directory)
    stage.update(fields)
    _write_json(stage_directory / "stage.json", stage)
    return stage


def check_training_inputs(plan: StagePlan, method_root: Path, inputs: Iterable[Path]) -> None:
    """Enforce the host path rules of a launch: ``load_path`` stays inside the lineage and nothing comes from
    ``controls/``."""
    controls = (Path(method_root) / "controls").resolve()
    lineage_root = plan.lineage_root.resolve()
    candidates = [Path(path) for path in inputs]
    if plan.load_path is not None:
        load_path = plan.load_path.resolve()
        if not _inside(load_path, lineage_root):
            raise ValueError(f"load_path {plan.load_path} resolves outside lineage root {lineage_root}")
        iteration = read_tracker(plan.load_path)
        if iteration is None:
            raise ValueError(f"load_path {plan.load_path} has no {TRACKER_FILE}; TorchSpec would silently start fresh")
        target = (plan.load_path / iteration_dir_name(iteration)).resolve()
        if not _inside(target, lineage_root):
            raise ValueError(f"{plan.load_path / iteration_dir_name(iteration)} resolves outside the lineage root")
        problems = checkpoint_problems(target)
        if problems:
            raise ValueError(f"load_path iteration {target} is incomplete: {', '.join(problems)}")
        candidates += [plan.load_path, target]
    for path in candidates:
        if _inside(path.resolve(), controls):
            raise ValueError(f"{path} resolves under {controls}: controls are never a training input")


@dataclasses.dataclass(frozen=True)
class PreparedLaunch:
    """Everything a training container needs for one launch of a stage."""

    plan: StagePlan
    rendered: Mapping[str, Any]
    torchspec_yaml: Path
    torchspec_yaml_sha256: str
    draft_config: Path
    draft_config_sha256: str
    identity: Mapping[str, Any]
    launch_paths: LaunchPaths


def prepare_stage_launch(
    resolved: ResolvedRun,
    *,
    train_data_path: Path,
    eval_data_path: Path,
    train_data_sha256: str | None = None,
    eval_data_sha256: str | None = None,
    data_manifest_sha256: str | None = None,
    samples_per_second: float | None = None,
    train_env_vars: Mapping[str, str] | None = None,
    new_lineage_id_value: str | None = None,
    now: datetime | None = None,
) -> PreparedLaunch:
    """Prepare the next launch on the host in the safe order: plan, verify, render and check, then materialize and
    record.
    Never starts a container; raises ``ValueError`` on any rule failure, leaving a resume identity untouched."""
    plan = plan_stage(resolved, new_lineage_id_value=new_lineage_id_value)
    # Everything that can fail runs before the stage is created or touched.
    model = resolved.model
    resolved.target.check(
        resolved.paths.base_model_dir,
        embedding_key=model.embedding_key,
        lm_head_key=model.lm_head_key,
        norm_key=model.norm_key,
    )
    weight_map = load_weight_map(resolved.paths.base_model_dir)
    for path in (train_data_path, eval_data_path):
        if not Path(path).is_file():
            raise ValueError(f"training input {path} does not exist")
    draft = resolved.target.draft_config(resolved.algorithm, resolved.method)
    if plan.draft_config_path.is_file():
        # restart/resume: the stage keeps the draft JSON it was launched with.
        check_draft_config(
            _read_json(plan.draft_config_path),
            resolved.algorithm,
            resolved.target.geometry,
            resolved.target.draft_shapes.get(resolved.method),
        )
        draft_sha = file_sha256(plan.draft_config_path)
    else:
        draft_sha = hashlib.sha256(draft_config_bytes(draft)).hexdigest()
    launch_paths = LaunchPaths.same_as_host(
        resolved,
        stage_dir=plan.stage_dir,
        train_data_path=Path(train_data_path),
        eval_data_path=Path(eval_data_path),
        load_path=plan.load_path,
    )
    rendered = render(
        resolved,
        paths=launch_paths,
        seed=plan.seed,
        draft_config=draft,
        weight_map=weight_map,
        save_interval=plan.save_interval,
        samples_per_second=samples_per_second,
        train_env_vars=train_env_vars,
    )
    identity = stage_identity(
        resolved,
        rendered,
        draft_config_sha256=draft_sha,
        train_data_sha256=train_data_sha256 or file_sha256(Path(train_data_path)),
        eval_data_sha256=eval_data_sha256 or file_sha256(Path(eval_data_path)),
    )
    if plan.action in ("restart", "resume"):
        _check_identity(plan, identity)
    # The stage does not exist yet; the load-path rules run below, once it does.
    check_training_inputs(
        dataclasses.replace(plan, load_path=None), resolved.paths.method_root, [train_data_path, eval_data_path]
    )

    plan = materialize(
        plan,
        resolved,
        data_manifest_sha256=data_manifest_sha256,
        now=now,
    )
    if not plan.draft_config_path.is_file():
        write_draft_config(plan.draft_config_path, draft)
    check_training_inputs(
        plan, resolved.paths.method_root, [Path(train_data_path), Path(eval_data_path), plan.draft_config_path]
    )
    yaml_sha = write_yaml(rendered, plan.torchspec_yaml_path)
    record_launch(plan, identity, torchspec_yaml_sha256=yaml_sha, now=now)
    return PreparedLaunch(
        plan=plan,
        rendered=rendered,
        torchspec_yaml=plan.torchspec_yaml_path,
        torchspec_yaml_sha256=yaml_sha,
        draft_config=plan.draft_config_path,
        draft_config_sha256=draft_sha,
        identity=identity,
        launch_paths=launch_paths,
    )


def lineage_stages(resolved: ResolvedRun) -> list[dict[str, Any]]:
    """Every existing run (stage) in this method's lineages, sorted by lineage id."""
    found: list[dict[str, Any]] = []
    lineages = resolved.paths.lineages_dir
    if not lineages.is_dir():
        return found
    for stage_json in sorted(lineages.glob(f"*/stages/{DFLASH_STAGE_NAME}/stage.json")):
        directory = stage_json.parent
        lineage_id = directory.parent.parent.name
        try:
            status = str(load_stage(directory).get("status"))
        except ValueError:
            status = "unreadable"
        found.append({"lineage_id": lineage_id, "stage_dir": directory, "status": status})
    return found


def warn_unfinished_lineages(resolved: ResolvedRun, *, ignore_running: bool = False) -> None:
    """Warn before a train without ``execution.run_dir`` starts a new run while an earlier one did not complete."""
    unfinished = [
        entry
        for entry in lineage_stages(resolved)
        if entry["status"] != "completed" and not (ignore_running and entry["status"] == "running")
    ]
    if unfinished:
        listed = ", ".join(f"{entry['stage_dir'].parent.parent} ({entry['status']})" for entry in unfinished)
        logger.warning(
            "starting a new run, but an earlier one did not complete: %s. Resume it with execution.run_dir=<its path> "
            "(a crash resume continues from its last complete checkpoint).",
            listed,
        )


def checkpoint_problems(iter_dir: Path) -> list[str]:
    """Missing pieces of a TorchSpec checkpoint directory (empty means complete), per
    :func:`.checkpoints.inspect_checkpoint`."""
    iter_dir = Path(iter_dir)
    if not iter_dir.is_dir():
        return [f"{iter_dir} does not exist"]
    if checkpoints.iteration_of(iter_dir) is None:
        return [f"{iter_dir} is not a TorchSpec iter_<N> checkpoint directory"]
    return list(checkpoints.inspect_checkpoint(iter_dir).problem_labels)


def checkpoint_is_complete(iter_dir: Path) -> bool:
    return not checkpoint_problems(iter_dir)


def iteration_dir_name(iteration: int) -> str:
    """TorchSpec's ``iter_{N:07d}`` (N = completed steps + 1)."""
    return checkpoints.iteration_dir_name(iteration)


def read_tracker(checkpoints_dir: Path) -> int | None:
    return checkpoints.read_tracker(checkpoints_dir)


def _saved_iterations(checkpoints_dir: Path) -> list[tuple[int, str]]:
    """``(iteration, name)`` of every real ``iter_<N>`` save; ``iter_<N>_hf`` exports and symlinks are not saves."""
    return [(status.iteration, status.path.name) for status in checkpoints.list_checkpoints(checkpoints_dir)]


def latest_checkpoint(checkpoints_dir: Path) -> int | None:
    """The tracker's iteration if that checkpoint is complete, else ``None``."""
    iteration = read_tracker(checkpoints_dir)
    if iteration is None or not checkpoint_is_complete(Path(checkpoints_dir) / iteration_dir_name(iteration)):
        return None
    return iteration


def file_sha256(path: Path) -> str:
    return checkpoints.file_sha256(path)


def tree_sha256(root: Path) -> str:
    """Content hash of a file, or of a directory tree as a ``sha256sum`` manifest (see
    :func:`.checkpoints.path_sha256`);
    independent of mtimes and owners, and a symlink inside the tree is refused."""
    base = Path(root)
    if not base.exists():
        raise ValueError(f"{root} does not exist")
    return checkpoints.path_sha256(base)


def load_lineage(lineage_root: Path) -> dict[str, Any]:
    path = Path(lineage_root) / "lineage.json"
    if not path.is_file():
        raise ValueError(f"unknown lineage: {path} does not exist (check execution.run_dir and training.output_dir)")
    value = _read_json(path)
    if value.get("schema") != LINEAGE_SCHEMA:
        raise ValueError(f"{path} is not a {LINEAGE_SCHEMA} manifest")
    return value


def load_stage(stage_directory: Path) -> dict[str, Any]:
    path = Path(stage_directory) / "stage.json"
    if not path.is_file():
        raise ValueError(f"{path} does not exist")
    value = _read_json(path)
    if value.get("schema") != STAGE_SCHEMA:
        raise ValueError(f"{path} is not a {STAGE_SCHEMA} manifest")
    return value


# --- internals ------------------------------------------------------------------


def _plan_existing_stage(resolved: ResolvedRun, root: Path, directory: Path, lineage_id: str) -> StagePlan:
    stage = load_stage(directory)
    if stage.get("method") != resolved.method:
        raise ValueError(f"{directory}/stage.json belongs to {stage.get('method')}")
    failed = _failed_criteria(stage)
    if stage.get("status") == "completed":
        if failed:
            raise ValueError(
                f"the run of lineage {lineage_id} failed its training criteria ({'; '.join(failed)}); "
                "train again as another run: omit execution.run_dir"
            )
        raise ValueError(
            f"the run of lineage {lineage_id} is already completed; export and evaluate it "
            "(execution.phases=export, then eval,report), or train again as another run by omitting "
            "execution.run_dir"
        )
    checkpoints = directory / "train" / "checkpoints"
    saved = _saved_iterations(checkpoints)
    iterations = [name for _, name in saved]
    tracker = read_tracker(checkpoints) if checkpoints.is_dir() else None
    identity = stage.get("identity") or {}
    recorded_interval = identity.get("save_interval")
    common = {
        "method": resolved.method,
        "lineage_id": lineage_id,
        "lineage_root": root,
        "stage_dir": directory,
        "seed": int(stage["seed"]),
        "recorded": stage,
        "save_interval": int(recorded_interval) if recorded_interval is not None else None,
    }
    if tracker is not None:
        problems = checkpoint_problems(checkpoints / iteration_dir_name(tracker))
        if problems:
            raise ValueError(
                f"{checkpoints}/{TRACKER_FILE} points at an incomplete checkpoint ({', '.join(problems)}); "
                "inspect the stage before resuming"
            )
        stale = tuple(name for number, name in saved if number > tracker)
        return StagePlan(action="resume", load_path=checkpoints, stale_iterations=stale, **common)
    if iterations:
        raise ValueError(
            f"{checkpoints} holds {iterations} but no {TRACKER_FILE}: a save was interrupted before any checkpoint "
            "completed. Inspect and remove the partial directories before restarting the run."
        )
    # Nothing was saved: relaunch the run from the start.
    return StagePlan(action="restart", load_path=None, **common)


def _failed_criteria(stage: Mapping[str, Any]) -> list[str]:
    """The failures of a stage that trained to the end but failed its training criteria, else ``[]``."""
    verdict = stage.get("train_verdict") or {}
    if stage.get("status") != "completed" or verdict.get("verdict") != "fail":
        return []
    return [str(item) for item in verdict.get("failures") or ()] or ["failed"]


def _free_name(path: Path) -> Path:
    candidate, counter = path, 1
    while candidate.exists():
        candidate = path.with_name(f"{path.name}-{counter}")
        counter += 1
    return candidate


def _check_identity(plan: StagePlan, identity: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Compare with the recorded identity; return it (``None`` before the first launch)."""
    recorded = load_stage(plan.stage_dir).get("identity")
    if recorded is not None:
        differing = [name for name in IDENTITY_FIELDS if recorded.get(name) != identity.get(name)]
        if differing:
            detail = ", ".join(f"{name}: {recorded.get(name)!r} -> {identity.get(name)!r}" for name in differing)
            raise ValueError(
                f"refusing to {plan.action} the run of lineage {plan.lineage_id}: its identity changed "
                f"({detail}). A crash resume must reproduce the run byte for byte; a different training.n_epoch "
                "or recipe is another run: omit execution.run_dir to start it."
            )
        return dict(recorded)
    if plan.action == "resume":
        raise ValueError(f"stage {plan.stage_dir} has checkpoints but no recorded identity; refusing to resume")
    return None


def _append_history(
    plan: StagePlan,
    resolved: ResolvedRun,
    event: str,
    stamp: str,
    data_manifest_sha256: str | None,
) -> None:
    path = plan.lineage_root / "lineage.json"
    lineage = load_lineage(plan.lineage_root)
    entry: dict[str, Any] = {"utc": stamp, "event": event, "seed": plan.seed}
    if resolved.deviations:
        entry["deviations"] = list(resolved.deviations)
    if data_manifest_sha256 is not None:
        entry["data_manifest_sha256"] = data_manifest_sha256
        lineage.setdefault("data_manifest_sha256", {})[DFLASH_STAGE_NAME] = data_manifest_sha256
    lineage.setdefault("history", []).append(entry)
    _write_json(path, lineage)


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _relative(path: Path, root: Path) -> str:
    return Path(os.path.relpath(path, root)).as_posix()


def _utc(now: datetime | None) -> str:
    return (now or datetime.now(UTC)).astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path} must hold a JSON object")
    return value


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(json.loads(canonical_json(value)), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)
