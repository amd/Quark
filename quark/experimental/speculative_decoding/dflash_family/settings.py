#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Strict resolution of a DSpark or DFlash2 recipe into a frozen :class:`ResolvedRun`.

Every key must be present (no silent defaults), unknown keys and plan-contradicting values are errors, and tunable deviations are recorded in :attr:`ResolvedRun.deviations`."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import re
import types
import typing
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, TypeVar, cast

import yaml

from quark.experimental.speculative_decoding.config import (
    DFLASH2_DATA_PLAN,
    DFLASH2_GATE_SPEC,
    DFLASH2_QWEN3_4B_PLAN,
    DFLASH2_QWEN3_8_27B_PLAN,
    DFLASH2_SERVING_PLAN,
    DFLASH_AUTO_GBS,
    DFLASH_EVAL_SUITES,
    DFLASH_FAMILY_METHODS,
    DFLASH_FAMILY_PHASES,
    DFLASH_GBS_RANGE,
    DFLASH_MIN_STEPS,
    DFLASH_TARGET_MODEL_PLAN,
    DFLASH_TOPOLOGY_CANDIDATES,
    DFLASH_TRAINING_PLAN,
    DSPARK_DATA_PLAN,
    DSPARK_FIXED_GATE_SPEC,
    DSPARK_GATE_SPEC,
    DSPARK_QWEN3_4B_PLAN,
    DSPARK_QWEN3_8_27B_PLAN,
    DSPARK_SERVING_PLAN,
    QWEN3_8_27B_TARGET_MODEL_PLAN,
    QWEN3_8_27B_TRAINING_PLAN,
    QWEN3_8_27B_TULU3_DATA_PLAN,
    DFlash2Settings,
    DFlashDataSettings,
    DFlashRunPaths,
    DFlashServingSettings,
    DFlashTargetModelSettings,
    DFlashTrainingSettings,
    DSparkSettings,
    GateSpec,
    LineageRequest,
    StageBudget,
    TrainingTopology,
)
from quark.experimental.speculative_decoding.dflash_family import find_assets, pins, targets
from quark.experimental.speculative_decoding.dflash_family.targets import TargetSpec
from quark.experimental.speculative_decoding.utils.logging import get_logger

logger = get_logger("qsd.dflash.settings")

AlgorithmSettings = DSparkSettings | DFlash2Settings

_T = TypeVar("_T")

# Lineage directory names: generated as ``{method}-{utc}-{hex}``; validated so a
# value can never escape ``lineages/`` or be mistaken for a number.
LINEAGE_ID_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9._-]{2,127}$")

# Packaged data-source manifests, relative to the runner asset root.
DATA_SOURCES_DIR = Path("dflash_family") / "common" / "scripts" / "data_sources"

_EAGLE3_DEFAULT_CACHE = "~/.cache/amd-quark/eagle3"
_EAGLE3_CACHE_ENV = "QUARK_EAGLE3_CACHE"

_EXECUTION_KEYS = ("backend", "phases", "run_dir", "cache_dir", "models_dir")
# Optional run-time inputs (recipe or CLI): backend evidence import, new-lineage reason, approved GPU hours
# and eval-rerun reason; each is validated and recorded by the orchestrator.
_OPTIONAL_EXECUTION_KEYS = (
    "serving_backends_evidence",
    "approved_gpu_hours",
)
# Keys that earlier recipes carried; naming the replacement beats a bare "unknown key".
_REMOVED_KEYS = {
    "execution.lineage": "renamed to execution.run_dir",
    "execution.profile": "removed; the run length is training.n_epoch (epochs over the whole data pool)",
    "execution.approved_continue": "removed together with continue stages; one run trains training.n_epoch epochs",
    "execution.max_retries": "removed together with continue stages",
    "execution.new_lineage_reason": "removed; a train without execution.run_dir starts a new run",
    "execution.eval_rerun_reason": "removed; an export can be evaluated again at any time",
    "execution.c_adjudication": "removed together with the parent-stage approval it fed",
    "budgets": "removed; set training.n_epoch, training.global_batch_size and training.warmup_ratio",
    "data.prefix_sizes": "removed; an epoch is one pass over the whole data pool",
}
_TOPOLOGY_KEYS = ("extractors", "trainers")
# ``training.output_dir`` is RUN_ROOT: a run-time path, not a hyperparameter.
_TRAINING_RUNTIME_KEYS = ("output_dir",)
# Tunables with no plan value to deviate from.
_UNPLANNED_FIELDS = frozenset(
    {"seed", "pool_seed", "seed_base", "concurrency", "target_model_path", "n_epoch", "global_batch_size"}
)
# Excluded from the lineage recipe identity: execution choices, not the recipe.
_IDENTITY_EXCLUDED = {
    "training": frozenset({"save_interval_minutes", "min_saves_per_stage", "n_epoch", "global_batch_size"}),
    "generation": frozenset({"concurrency"}),
}


@dataclasses.dataclass(frozen=True)
class _MethodPlan:
    algorithm_cls: type[DSparkSettings] | type[DFlash2Settings]
    algorithm: AlgorithmSettings
    data: DFlashDataSettings
    serving: DFlashServingSettings
    gate: GateSpec
    model: DFlashTargetModelSettings = DFLASH_TARGET_MODEL_PLAN
    training: DFlashTrainingSettings = DFLASH_TRAINING_PLAN
    # The pool is every row that survives filtering (``prepare_pool.py --whole-pool``), so ``pool_size`` is exact.
    exact_pool: bool = False


# (method, target Hugging Face id) -> plan. A method/target pair absent here is not supported.
_METHOD_PLANS: dict[tuple[str, str], _MethodPlan] = {
    ("dspark", pins.QWEN3_4B_HF_ID): _MethodPlan(
        DSparkSettings, DSPARK_QWEN3_4B_PLAN, DSPARK_DATA_PLAN, DSPARK_SERVING_PLAN, DSPARK_GATE_SPEC
    ),
    ("dspark", pins.QWEN3_8_27B_HF_ID): _MethodPlan(
        DSparkSettings,
        DSPARK_QWEN3_8_27B_PLAN,
        QWEN3_8_27B_TULU3_DATA_PLAN,
        DSPARK_SERVING_PLAN,
        DSPARK_FIXED_GATE_SPEC,
        model=QWEN3_8_27B_TARGET_MODEL_PLAN,
        training=QWEN3_8_27B_TRAINING_PLAN,
        exact_pool=True,
    ),
    ("dflash2", pins.QWEN3_4B_HF_ID): _MethodPlan(
        DFlash2Settings,
        DFLASH2_QWEN3_4B_PLAN,
        DFLASH2_DATA_PLAN,
        DFLASH2_SERVING_PLAN,
        DFLASH2_GATE_SPEC,
    ),
    ("dflash2", pins.QWEN3_8_27B_HF_ID): _MethodPlan(
        DFlash2Settings,
        DFLASH2_QWEN3_8_27B_PLAN,
        DFLASH2_DATA_PLAN,
        DFLASH2_SERVING_PLAN,
        DFLASH2_GATE_SPEC,
        model=QWEN3_8_27B_TARGET_MODEL_PLAN,
    ),
}

# Manifests that belong to a DSpark plan (a DFlash2 recipe may never use them).
_DSPARK_MANIFESTS = frozenset(
    plan.data.source_manifest for (method, _), plan in _METHOD_PLANS.items() if method == "dspark"
)


@dataclasses.dataclass(frozen=True)
class ResolvedRun:
    """Everything one DSpark or DFlash2 run needs, validated and immutable.

    Produced only by :func:`resolve`; paths are absolute host paths."""

    method: str
    phases: tuple[str, ...]
    algorithm: AlgorithmSettings
    model: DFlashTargetModelSettings
    data: DFlashDataSettings
    training: DFlashTrainingSettings
    stage: StageBudget
    topology: TrainingTopology
    serving: DFlashServingSettings
    gate: GateSpec
    paths: DFlashRunPaths
    lineage: LineageRequest
    # sha256 of the recipe identity (no run-time paths, lineage, run length or
    # topology): equal for every run of one lineage, or the lineage refuses.
    recipe_sha256: str
    # The recipe exactly as resolved (YAML + overrides), as canonical JSON.
    recipe_json: str
    deviations: tuple[str, ...]
    # Content of the packaged data-source manifest (``data.source_manifest``):
    # its sha256 is part of the recipe identity, and only a ``frozen`` mixture
    # may build training data.
    source_manifest_sha256: str = ""
    source_manifest_status: str = "unknown"
    approved_gpu_hours: float | None = None
    # The verifier the recipe's ``model.revision`` pins (geometry, keys, vLLM flags, controls).
    target: TargetSpec = targets.QWEN3_4B
    # Its pool is every row that survives filtering, so pool preparation must cover them all (plan).
    exact_pool: bool = False

    @property
    def block_size(self) -> int:
        return self.algorithm.block_size

    @property
    def num_speculative_tokens(self) -> int:
        """Serving K; equal to the proposals one training block makes."""
        return self.algorithm.num_speculative_tokens

    @property
    def vllm_method(self) -> str:
        return self.serving.vllm_method

    @property
    def target_layer_ids(self) -> tuple[int, ...]:
        return self.algorithm.target_layer_ids

    @property
    def mask_token_id(self) -> int:
        return self.algorithm.mask_token_id

    @property
    def draft_identity_sha256(self) -> str:
        """sha256 of what shapes the trained draft and its serving (algorithm, target, sequence length, serving).

        The pre-training controls depend on exactly these, so they are keyed by this identity."""
        model = dataclasses.asdict(self.model)
        model["target_model_path"] = self.target.hf_id
        identity = {
            "schema": "qsd_dflash_draft_identity_v1",
            "method": self.method,
            "algorithm": dataclasses.asdict(self.algorithm),
            "model": model,
            "max_seq_length": self.data.max_seq_length,
            "min_loss_tokens": self.data.min_loss_tokens,
            "serving": dataclasses.asdict(self.serving),
        }
        return hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest()

    def recipe(self) -> dict[str, Any]:
        """A fresh copy of the resolved recipe dict (for reports)."""
        value = json.loads(self.recipe_json)
        if not isinstance(value, dict):
            raise TypeError("resolved recipe is not a mapping")
        return value

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready view: every setting, paths as strings, derived stage values."""
        out = _jsonable(dataclasses.asdict(self))
        out.pop("recipe_json", None)
        out["target"] = {"hf_id": self.target.hf_id, "revision": self.target.revision}
        out["recipe"] = self.recipe()
        out["stage"].update(
            {
                "cumulative_sample_passes": self.stage.cumulative_sample_passes,
                "num_train_steps": self.stage.num_train_steps,
                "steps_per_epoch": self.stage.steps_per_epoch,
            }
        )
        out["algorithm"]["proposals_per_block"] = self.algorithm.proposals_per_block
        return out


def recipe_keys(method: str, target: TargetSpec = targets.QWEN3_4B) -> dict[str, frozenset[str]]:
    """Return the keys each top-level section of a ``method`` recipe on ``target`` holds.

    :param method: ``dspark`` or ``dflash2``.
    :param target: The verifier; its plan decides which methods are supported.
    :return: ``{section: keys}``; ``method`` itself maps to an empty set.
    """
    plan = _method_plan(method, target)
    keys: dict[str, frozenset[str]] = {
        "method": frozenset(),
        "execution": frozenset(_EXECUTION_KEYS + _OPTIONAL_EXECUTION_KEYS),
        "model": _field_names(DFlashTargetModelSettings),
        method: _field_names(plan.algorithm_cls),
        "data": _field_names(DFlashDataSettings),
        "training": _field_names(DFlashTrainingSettings) | frozenset(_TRAINING_RUNTIME_KEYS),
        "topology": frozenset(_TOPOLOGY_KEYS),
        "serving": _field_names(DFlashServingSettings),
        "gate": _field_names(GateSpec),
    }
    return keys


def check_recipe_keys(cfg: Mapping[str, Any]) -> None:
    """Fail on missing or unknown sections/keys of a DSpark/DFlash2 recipe (cheap and import-free).

    :raises ValueError: Naming every missing and every unknown key.
    """
    method = _method(cfg)
    expected = recipe_keys(method, _recipe_target(cfg))
    problems: list[str] = []
    other = [m for m in DFLASH_FAMILY_METHODS if m != method]
    for section in cfg:
        if section in other:
            problems.append(
                f"section {section!r} belongs to the other algorithm; DSpark and DFlash2 recipes are independent"
            )
        elif section in _REMOVED_KEYS:
            problems.append(f"{section!r} is {_REMOVED_KEYS[section]}")
        elif section not in expected:
            problems.append(f"unknown section {section!r}")
    for section, keys in expected.items():
        if section not in cfg:
            problems.append(f"missing section {section!r}")
            continue
        if section == "method" or not keys:
            continue
        block = cfg[section]
        if not isinstance(block, Mapping):
            problems.append(f"{section} must be a mapping, got {type(block).__name__}")
            continue
        problems += [
            f"{section}.{key} is {_REMOVED_KEYS[f'{section}.{key}']}"
            if f"{section}.{key}" in _REMOVED_KEYS
            else f"unknown key {section}.{key}"
            for key in block
            if key not in keys
        ]
        optional = _OPTIONAL_EXECUTION_KEYS if section == "execution" else ()
        problems += [f"missing key {section}.{key}" for key in sorted(keys) if key not in block and key not in optional]
    if problems:
        raise ValueError(f"{method} recipe is invalid ({len(problems)} problem(s)): " + "; ".join(problems))


def resolve_cache_dir(value: str | None, environ: Mapping[str, str] | None = None) -> Path:
    """Resolve the DFlash-family software cache (``QUARK_DFLASH_CACHE`` wins); it may not overlap EAGLE-3's."""
    env = os.environ if environ is None else environ
    raw = env.get(pins.CACHE_DIR_ENV) or value or pins.DEFAULT_CACHE_DIR
    cache = Path(raw).expanduser().resolve()
    eagle3 = Path(env.get(_EAGLE3_CACHE_ENV) or _EAGLE3_DEFAULT_CACHE).expanduser().resolve()
    if cache == eagle3 or cache in eagle3.parents or eagle3 in cache.parents:
        raise ValueError(
            f"DSpark/DFlash2 cache_dir {cache} overlaps the EAGLE-3 cache {eagle3}; the two families must not "
            f"share a TorchSpec checkout or manifests. Use the default {pins.DEFAULT_CACHE_DIR} "
            f"or another directory (execution.cache_dir / {pins.CACHE_DIR_ENV})."
        )
    return cache


def resolve_models_dir(value: str | None, environ: Mapping[str, str] | None = None) -> Path | None:
    """Resolve ``execution.models_dir``, falling back to ``QUARK_DFLASH_MODELS_DIR``."""
    env = os.environ if environ is None else environ
    raw = value or env.get(pins.MODELS_DIR_ENV)
    return Path(raw).expanduser().resolve() if raw else None


def resolve_base_model_dir(target_model_path: str, models_dir: Path | None, target: TargetSpec | None = None) -> Path:
    """Resolve the local BF16 snapshot of ``target`` the run trains against.

    ``target_model_path`` is a local snapshot directory or the recipe's HF id (resolved under ``<models_dir>``);
    ``target`` defaults to the target with that HF id. Nothing is downloaded.

    :raises ValueError: If no local snapshot with a ``config.json`` is found.
    """
    target = target or targets.for_hf_id(target_model_path) or targets.DEFAULT_TARGET
    local = Path(target_model_path).expanduser()
    if local.is_dir():
        candidate = local.resolve()
    elif target_model_path == target.hf_id and models_dir is not None:
        candidate = models_dir / target.name
        if not candidate.is_dir():
            raise ValueError(
                f"{candidate} does not exist; the models directory must contain the local "
                f"{target.label} snapshot as {target.name}/"
            )
    elif target_model_path == target.hf_id:
        raise ValueError(
            f"this recipe trains only against a local BF16 {target.hf_id} snapshot "
            f"(revision {target.revision}). Pass --base_model <local snapshot dir>, or point "
            f"execution.models_dir (setup: --models-dir) or {pins.MODELS_DIR_ENV} at the directory holding "
            f"{target.name}/."
        )
    else:
        raise ValueError(
            f"model.target_model_path={target_model_path!r} is not a local directory; pass the local "
            f"{target.hf_id} snapshot with --base_model <dir>"
        )
    if not (candidate / "config.json").is_file():
        raise ValueError(f"{candidate} is not a Hugging Face model snapshot (no config.json)")
    return candidate


def resolve(cfg: Mapping[str, Any], *, environ: Mapping[str, str] | None = None) -> ResolvedRun:
    """Resolve a DSpark/DFlash2 recipe strictly into a :class:`ResolvedRun`.

    :param cfg: The recipe mapping (YAML plus dotlist overrides).
    :param environ: Environment for the cache/models overrides (default ``os.environ``).
    :return: The frozen, fully validated run description.
    :raises ValueError: On any missing, unknown, mistyped or plan-contradicting value.
    """
    check_recipe_keys(cfg)
    method = _method(cfg)
    target = _recipe_target(cfg)
    plan = _method_plan(method, target)
    errors: list[str] = []
    deviations: list[str] = []

    execution = cfg["execution"]
    backend = str(execution["backend"]).lower()
    if backend != "torchspec":
        raise ValueError(
            f"{method} runs only with execution.backend=torchspec (got {execution['backend']!r}); "
            "the native backend trains EAGLE-3 drafts only."
        )
    phases = _phases(execution["phases"])
    lineage = _lineage_request(execution["run_dir"])
    approved_gpu_hours = _optional_positive(execution.get("approved_gpu_hours"), "execution.approved_gpu_hours")

    model = _load(DFlashTargetModelSettings, _blank_to_none(cfg["model"], "initial_draft_model_path"), "model")
    if model.initial_draft_model_path is not None:
        raise ValueError(
            f"model.initial_draft_model_path={model.initial_draft_model_path!r}: DSpark and DFlash2 are cold start "
            "only, and any initial draft is a warm start. Leave it empty; public drafts belong under "
            "<training.output_dir>/<method>/controls/ and are never a training input."
        )
    _compare(model, plan.model, "model", errors, deviations)

    algorithm: AlgorithmSettings = _load(plan.algorithm_cls, cfg[method], method)
    _compare(algorithm, plan.algorithm, method, errors, deviations)
    _check_algorithm(algorithm, errors)

    data = _load(DFlashDataSettings, cfg["data"], "data")
    _compare(data, plan.data, "data", errors, deviations)
    _check_data(data, algorithm, plan, errors)

    training_raw = dict(cfg["training"])
    output_dir = training_raw.pop("output_dir")
    training = _load(DFlashTrainingSettings, training_raw, "training")
    _compare(training, plan.training, "training", errors, deviations)
    _check_training(training, errors)

    topology = _load(TrainingTopology, cfg["topology"], "topology")
    if (topology.extractors, topology.trainers) not in DFLASH_TOPOLOGY_CANDIDATES:
        candidates = ", ".join(f"{e}+{t}" for e, t in DFLASH_TOPOLOGY_CANDIDATES)
        errors.append(
            f"topology {topology.extractors} extractors + {topology.trainers} trainers is not a planned "
            f"split of one 8-GPU node (or of its half); use one of {candidates}"
        )

    serving = _load(DFlashServingSettings, cfg["serving"], "serving")
    _compare(serving, plan.serving, "serving", errors, deviations)

    gate = _load(GateSpec, cfg["gate"], "gate")
    _check_gate(gate, plan.gate, errors, deviations)

    if errors:
        raise ValueError(f"{method} recipe contradicts the plan: " + "; ".join(errors))

    stage = _stage_budget(training, topology, data.pool_size)

    run_root = _required_path(output_dir, "training.output_dir", "the run root (RUN_ROOT)")
    cache_dir = resolve_cache_dir(_optional_str(execution["cache_dir"], "execution.cache_dir"), environ)
    models_dir = resolve_models_dir(_optional_str(execution["models_dir"], "execution.models_dir"), environ)
    evidence = _optional_str(execution.get("serving_backends_evidence"), "execution.serving_backends_evidence")
    if evidence is not None and not Path(evidence).expanduser().is_absolute():
        raise ValueError(
            f"execution.serving_backends_evidence={evidence!r} must be an absolute path to a recorded "
            "runtime-calibration JSON file"
        )
    base_model_dir = resolve_base_model_dir(model.target_model_path, models_dir, target)
    method_root = run_root / method
    if base_model_dir == method_root or method_root in base_model_dir.parents:
        raise ValueError(f"the target snapshot {base_model_dir} must not live inside the run tree {method_root}")
    paths = DFlashRunPaths(
        run_root=run_root,
        method_root=method_root,
        cache_dir=cache_dir,
        models_dir=models_dir,
        base_model_dir=base_model_dir,
        eval_suite=gate.suite,
    )

    if (
        lineage.lineage_id is not None
        and paths.lineage_root(lineage.lineage_id).resolve() != Path(str(execution["run_dir"])).expanduser().resolve()
    ):
        raise ValueError(
            f"execution.run_dir={execution['run_dir']} is not a run of this training.output_dir: expected "
            f"{paths.lineages_dir}/<id> (training.output_dir={run_root})"
        )
    for deviation in deviations:
        logger.warning("%s recipe departs from the plan: %s", method, deviation)
    manifest_sha256, manifest_status = source_manifest_facts(data.source_manifest)
    identity = _recipe_identity(method, target, model, algorithm, data, training, serving)
    # The manifest's content, not only its file name: an edited mixture is another recipe.
    identity["data_source_manifest_sha256"] = manifest_sha256
    return ResolvedRun(
        method=method,
        phases=phases,
        algorithm=algorithm,
        model=model,
        data=data,
        training=training,
        stage=stage,
        topology=topology,
        serving=serving,
        gate=gate,
        paths=paths,
        lineage=lineage,
        recipe_sha256=hashlib.sha256(canonical_json(identity).encode("utf-8")).hexdigest(),
        recipe_json=canonical_json(cfg),
        deviations=tuple(deviations),
        source_manifest_sha256=manifest_sha256,
        source_manifest_status=manifest_status,
        approved_gpu_hours=approved_gpu_hours,
        target=target,
        exact_pool=plan.exact_pool,
    )


def pin_train_rows(resolved: ResolvedRun, kept_rows: int) -> ResolvedRun:
    """The run with its epochs pinned to the ``kept_rows`` the finalized pool holds.

    Until the data phase finishes, the stage trains ``data.pool_size`` rows per epoch; the pool keeps fewer after
    the ``max_seq_length`` and ``min_loss_tokens`` filters. A run already pinned to this count is returned as is.

    :raises ValueError: When the count is not positive, exceeds the pool, or falls below the plan's step floor.
    """
    stage = resolved.stage
    if stage.train_rows == kept_rows:
        return resolved
    if not 0 < kept_rows <= resolved.data.pool_size:
        raise ValueError(f"the finalized pool holds {kept_rows} rows; expected 1..{resolved.data.pool_size}")
    pinned = dataclasses.replace(stage, train_rows=kept_rows)
    if pinned.num_train_steps < DFLASH_MIN_STEPS:
        raise ValueError(
            f"{stage.n_epoch} epoch(s) over the finalized pool ({kept_rows} kept rows) run {pinned.num_train_steps} "
            f"optimizer steps at global batch {stage.global_batch_size}; the plan needs >= {DFLASH_MIN_STEPS}. "
            "Raise training.n_epoch or data.pool_size."
        )
    return dataclasses.replace(resolved, stage=pinned)


def source_manifest_path(name: str) -> Path:
    """The packaged data-source manifest ``name`` (``data.source_manifest``)."""
    return find_assets() / DATA_SOURCES_DIR / name


def source_manifest_facts(name: str) -> tuple[str, str]:
    """``(sha256, status)`` of a packaged data-source manifest; only a ``frozen`` one may build training data."""
    path = source_manifest_path(name)
    data = path.read_bytes()
    try:
        value = yaml.safe_load(data)
    except yaml.YAMLError:
        value = None
    status = value.get("status") if isinstance(value, Mapping) else None
    return hashlib.sha256(data).hexdigest(), status if isinstance(status, str) and status else "unknown"


def canonical_json(value: Any) -> str:
    """Deterministic JSON (sorted keys, no whitespace) used for every recorded hash."""
    return json.dumps(_jsonable(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


# --- recipe sections ------------------------------------------------------------


def _method(cfg: Mapping[str, Any]) -> str:
    if not isinstance(cfg, Mapping):
        raise ValueError(f"a recipe must be a mapping, got {type(cfg).__name__}")
    method = cfg.get("method")
    if method not in DFLASH_FAMILY_METHODS:
        raise ValueError(f"method={method!r} is not a DFlash-family method; expected one of {DFLASH_FAMILY_METHODS}")
    return str(method)


def _method_plan(method: str, target: TargetSpec = targets.QWEN3_4B) -> _MethodPlan:
    if method not in DFLASH_FAMILY_METHODS:
        raise ValueError(f"unknown DFlash-family method {method!r}; expected one of {DFLASH_FAMILY_METHODS}")
    try:
        return _METHOD_PLANS[(method, target.hf_id)]
    except KeyError as error:
        supported = ", ".join(f"{m} on {hf_id}" for m, hf_id in _METHOD_PLANS)
        raise ValueError(f"{method} on {target.hf_id} has no plan; supported: {supported}") from error


def _recipe_target(cfg: Mapping[str, Any]) -> TargetSpec:
    """The target ``model.revision`` pins.

    Any other revision selects Qwen3-4B, whose plan then refuses it as a contradicted invariant."""
    model = cfg.get("model")
    revision = model.get("revision") if isinstance(model, Mapping) else None
    return next((spec for spec in targets.TARGETS if spec.revision == revision), targets.QWEN3_4B)


def _phases(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        items = [part.strip() for part in value.split(",")]
    elif isinstance(value, list | tuple):
        items = list(value)
    else:
        raise ValueError(f"execution.phases must be a list or a comma-separated string, got {value!r}")
    if not items or any(not isinstance(item, str) or item not in DFLASH_FAMILY_PHASES for item in items):
        raise ValueError(f"execution.phases must name phases from {DFLASH_FAMILY_PHASES}, got {value!r}")
    phases = tuple(items)
    if len(set(phases)) != len(phases):
        raise ValueError(f"execution.phases lists a phase twice: {value!r}")
    order = [DFLASH_FAMILY_PHASES.index(phase) for phase in phases]
    if order != sorted(order):
        raise ValueError(f"execution.phases must keep the pipeline order {DFLASH_FAMILY_PHASES}, got {value!r}")
    return phases


def _lineage_request(lineage: object) -> LineageRequest:
    """``execution.run_dir`` is the path of an existing run, ``<RUN_ROOT>/<method>/lineages/<id>``; the id is its name."""
    if lineage is None:
        return LineageRequest(lineage_id=None)
    name = Path(lineage).expanduser().name if isinstance(lineage, str) and lineage.strip() else ""
    if not LINEAGE_ID_PATTERN.match(name):
        raise ValueError(
            "execution.run_dir must be the path of a run directory, "
            f"<RUN_ROOT>/<method>/lineages/<id> (e.g. .../dspark/lineages/dspark-20261014T130000Z-a1b2c3), got {lineage!r}"
        )
    return LineageRequest(lineage_id=name)


def _check_algorithm(algorithm: AlgorithmSettings, errors: list[str]) -> None:
    label = algorithm.method
    if algorithm.num_speculative_tokens != algorithm.proposals_per_block:
        errors.append(
            f"{label}.num_speculative_tokens={algorithm.num_speculative_tokens} must equal the "
            f"{algorithm.proposals_per_block} proposals a block of {algorithm.block_size} makes"
        )
    ids = list(algorithm.target_layer_ids)
    if ids != sorted(set(ids)) or any(layer < 0 for layer in ids):
        errors.append(f"{label}.target_layer_ids must be strictly ascending and non-negative, got {ids}")
    if algorithm.num_anchors < 1:
        errors.append(f"{label}.num_anchors must be >= 1")
    if not algorithm.loss_decay_gamma > 0 or not math.isfinite(algorithm.loss_decay_gamma):
        errors.append(f"{label}.loss_decay_gamma must be a positive number")
    alphas = {"ce_loss_alpha": algorithm.ce_loss_alpha, "l1_loss_alpha": algorithm.l1_loss_alpha}
    if isinstance(algorithm, DSparkSettings):
        alphas["confidence_head_alpha"] = algorithm.confidence_head_alpha
        if algorithm.markov_rank < 1:
            errors.append("dspark.markov_rank must be >= 1 (the vanilla Markov head needs a rank)")
        if algorithm.confidence_head_with_markov and not algorithm.enable_confidence_head:
            errors.append("dspark.confidence_head_with_markov requires enable_confidence_head")
    else:
        if not 1 <= algorithm.conv_kernel_size <= algorithm.block_size:
            errors.append(f"dflash2.conv_kernel_size must be in [1, block_size={algorithm.block_size}]")
        if algorithm.conv_group_size < 1:
            errors.append("dflash2.conv_group_size must be >= 1")
        if algorithm.selector_rank < 1 or algorithm.selector_top_k < 2:
            errors.append("dflash2.selector_rank must be >= 1 and selector_top_k >= 2")
        if not algorithm.selector_loss_alpha > 0 or not math.isfinite(algorithm.selector_loss_alpha):
            errors.append("dflash2.selector_loss_alpha must be a positive number (TorchSpec rejects 0)")
    for name, alpha in alphas.items():
        if not math.isfinite(alpha) or alpha < 0:
            errors.append(f"{label}.{name} must be a finite number >= 0, got {alpha}")
    if algorithm.ce_loss_alpha <= 0 and algorithm.l1_loss_alpha <= 0:
        errors.append(f"{label} needs ce_loss_alpha or l1_loss_alpha > 0")


def _check_data(data: DFlashDataSettings, algorithm: AlgorithmSettings, plan: _MethodPlan, errors: list[str]) -> None:
    manifest = data.source_manifest
    if Path(manifest).name != manifest or not manifest.endswith(".yaml"):
        errors.append(
            f"data.source_manifest={manifest!r} must name a packaged data-source manifest (*.yaml) in "
            f"{DATA_SOURCES_DIR}; only those are mounted into the data container"
        )
    elif not (find_assets() / DATA_SOURCES_DIR / manifest).is_file():
        errors.append(
            f"data.source_manifest={manifest!r} is not in {DATA_SOURCES_DIR}; add the reviewed manifest there "
            "and reference it by name"
        )
    # DSpark's data is fixed per target (Open-PerfectBlend for Qwen3-4B, as in the official recipe); only
    # DFlash2's mixture may be revised (after its pilot), and never to a DSpark one.
    if isinstance(algorithm, DSparkSettings):
        if manifest != plan.data.source_manifest:
            errors.append(f"data.source_manifest={manifest!r} contradicts the plan value {plan.data.source_manifest!r}")
    elif manifest in _DSPARK_MANIFESTS:
        errors.append(f"data.source_manifest={manifest!r}: DFlash2 uses its own data sources, never DSpark's")
    if data.pool_size < 1:
        errors.append(f"data.pool_size must be >= 1, got {data.pool_size}")
    if data.pilot_size is not None and data.pilot_size < 1:
        errors.append("data.pilot_size must be >= 1 or null")
    if data.min_loss_tokens < 2 * algorithm.block_size:
        errors.append(f"data.min_loss_tokens must be >= 2 x block_size = {2 * algorithm.block_size} (TorchSpec)")
    if data.max_seq_length > data.generation.max_model_len:
        errors.append("data.generation.max_model_len must be >= data.max_seq_length")
    if data.generation.concurrency < 1:
        errors.append("data.generation.concurrency must be >= 1")
    for name in ("pool_seed",):
        if getattr(data, name) < 0:
            errors.append(f"data.{name} must be >= 0")


def _check_training(training: DFlashTrainingSettings, errors: list[str]) -> None:
    if not training.learning_rate > 0:
        errors.append("training.learning_rate must be > 0")
    if not 0 <= training.min_lr <= training.learning_rate:
        errors.append("training.min_lr must be in [0, learning_rate]")
    if training.weight_decay < 0:
        errors.append("training.weight_decay must be >= 0")
    if not training.max_grad_norm > 0:
        errors.append("training.max_grad_norm must be > 0 (0 zeroes every gradient)")
    if training.micro_batch_size < 1:
        errors.append("training.micro_batch_size must be >= 1")
    if training.seed < 0:
        errors.append("training.seed must be >= 0")
    if not training.save_interval_minutes > 0 or training.min_saves_per_stage < 1:
        errors.append("training.save_interval_minutes must be > 0 and min_saves_per_stage >= 1")
    if training.n_epoch < 1:
        errors.append(f"training.n_epoch must be an integer >= 1, got {training.n_epoch}")
    if not 0 < training.warmup_ratio <= 0.1:
        errors.append(f"training.warmup_ratio must be in (0, 0.1], got {training.warmup_ratio}")


def _check_gate(gate: GateSpec, frozen: GateSpec, errors: list[str], deviations: list[str]) -> None:
    speed = gate.speed
    if speed.c32_report_only:
        if not speed.c32_report_only_approval:
            errors.append(
                "gate.speed.c32_report_only=true needs gate.speed.c32_report_only_approval naming who approved it "
                "and why (runtime calibration showed C32 unreachable at fixed K=7)"
            )
        else:
            deviations.append(f"gate.speed.c32_report_only=true ({speed.c32_report_only_approval})")
    elif speed.c32_report_only_approval is not None:
        errors.append("gate.speed.c32_report_only_approval is set but c32_report_only is false")
    if gate.suite not in DFLASH_EVAL_SUITES:
        errors.append(f"gate.suite={gate.suite!r} is not a known evaluation suite; choose one of {DFLASH_EVAL_SUITES}")
    expected = dataclasses.replace(
        frozen,
        suite=gate.suite,
        speed=dataclasses.replace(
            frozen.speed,
            c32_report_only=speed.c32_report_only,
            c32_report_only_approval=speed.c32_report_only_approval,
        ),
    )
    for name, got, want in _leaf_differences(gate, expected, "gate"):
        errors.append(
            f"{name}={got!r} contradicts the plan value {want!r}; the evaluation protocol is fixed (choose the "
            "suite with gate.suite)"
        )


def _stage_budget(training: DFlashTrainingSettings, topology: TrainingTopology, pool_size: int) -> StageBudget:
    errors: list[str] = []
    gbs = _global_batch_size(training.global_batch_size, topology, errors)
    stage = StageBudget(
        n_epoch=max(training.n_epoch, 1),
        train_rows=pool_size,
        global_batch_size=max(gbs, 1),
        warmup_ratio=training.warmup_ratio,
    )
    # The pool size bounds the rows an epoch trains on until the data phase pins the kept count.
    if training.n_epoch >= 1 and gbs and stage.num_train_steps < DFLASH_MIN_STEPS:
        errors.append(
            f"training.n_epoch={training.n_epoch} over data.pool_size={pool_size} rows runs {stage.num_train_steps} "
            f"optimizer steps at global batch {stage.global_batch_size}; the plan needs >= {DFLASH_MIN_STEPS}"
        )
    per_step = training.micro_batch_size * topology.trainers
    if gbs and per_step and stage.global_batch_size % per_step:
        errors.append(
            f"training.global_batch_size={stage.global_batch_size} is not divisible by "
            f"micro_batch_size x trainers = {per_step}; pick a multiple of {per_step} in range"
        )
    if errors:
        raise ValueError("training budget contradicts the plan: " + "; ".join(errors))
    return stage


def _global_batch_size(value: object, topology: TrainingTopology, errors: list[str]) -> int:
    label = "training.global_batch_size"
    low, high = DFLASH_GBS_RANGE
    if value == "auto":
        if topology.trainers not in DFLASH_AUTO_GBS:
            errors.append(f"{label}=auto is defined only for 2, 4, 5 or 6 trainers")
            return 0
        return DFLASH_AUTO_GBS[topology.trainers]
    if isinstance(value, bool) or not isinstance(value, int):
        errors.append(f"{label} must be an integer or auto, got {value!r}")
        return 0
    if not low <= value <= high:
        errors.append(f"{label}={value} is outside the planned range [{low}, {high}]")
    return value


def _recipe_identity(
    method: str,
    target: TargetSpec,
    model: DFlashTargetModelSettings,
    algorithm: AlgorithmSettings,
    data: DFlashDataSettings,
    training: DFlashTrainingSettings,
    serving: DFlashServingSettings,
) -> dict[str, Any]:
    """What shapes the trained draft. The evaluation (``gate``) is excluded: any suite can evaluate any run."""
    model_view = dataclasses.asdict(model)
    model_view["target_model_path"] = target.hf_id
    data_view = dataclasses.asdict(data)
    data_view["generation"] = _without(data_view["generation"], _IDENTITY_EXCLUDED["generation"])
    training_view = _without(dataclasses.asdict(training), _IDENTITY_EXCLUDED["training"])
    # Every epoch was shuffled before the key existed: only turning it off changes a lineage's recipe.
    if training.shuffle_dataset:
        training_view.pop("shuffle_dataset")
    return {
        "schema": "qsd_dflash_recipe_identity_v1",
        "method": method,
        "model": model_view,
        method: dataclasses.asdict(algorithm),
        "data": data_view,
        "training": training_view,
        "serving": dataclasses.asdict(serving),
    }


# --- typed loading --------------------------------------------------------------


def _field_names(cls: type[Any]) -> frozenset[str]:
    return frozenset(field.name for field in dataclasses.fields(cls))


def _check_exact_keys(block: Mapping[str, Any], expected: Iterable[str], label: str) -> None:
    expected_set = set(expected)
    unknown = sorted(str(key) for key in block if key not in expected_set)
    missing = sorted(key for key in expected_set if key not in block)
    if unknown or missing:
        parts = [f"unknown {', '.join(unknown)}" if unknown else "", f"missing {', '.join(missing)}" if missing else ""]
        raise ValueError(f"{label}: " + "; ".join(part for part in parts if part))


def _load(cls: type[_T], raw: object, label: str) -> _T:
    """Build a frozen settings dataclass from a mapping: every field, nothing else."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be a mapping, got {type(raw).__name__}")
    hints = typing.get_type_hints(cls)
    names = [field.name for field in dataclasses.fields(cast(Any, cls))]
    _check_exact_keys(raw, names, label)
    values = {name: _coerce(hints[name], raw[name], f"{label}.{name}") for name in names}
    return cast(Callable[..., _T], cls)(**values)


def _coerce(annotation: Any, value: object, label: str) -> Any:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin in (types.UnionType, typing.Union):
        if value is None:
            if type(None) in args:
                return None
            raise ValueError(f"{label} must not be null")
        inner = [arg for arg in args if arg is not type(None)]
        if len(inner) == 1:
            return _coerce(inner[0], value, label)
        for arg in inner:
            # ``int | str``: a number when it is one, else the text (``auto``).
            if (arg is int and isinstance(value, int) and not isinstance(value, bool)) or (
                arg is str and isinstance(value, str)
            ):
                return _coerce(arg, value, label)
        raise ValueError(f"{label} must be one of {[a.__name__ for a in inner]}, got {value!r}")
    if value is None:
        raise ValueError(f"{label} is required and must not be null")
    if dataclasses.is_dataclass(annotation) and isinstance(annotation, type):
        return _load(annotation, value, label)
    if origin is tuple:
        if not isinstance(value, list | tuple) or not value:
            raise ValueError(f"{label} must be a non-empty list, got {value!r}")
        return tuple(_coerce(args[0], item, f"{label}[{index}]") for index, item in enumerate(value))
    if annotation is bool:
        if not isinstance(value, bool):
            raise ValueError(f"{label} must be true or false, got {value!r}")
        return value
    if annotation is int:
        return _as_int(value, label)
    if annotation is float:
        return _as_float(value, label)
    if annotation is str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{label} must be a non-empty string, got {value!r}")
        return value
    if annotation is Path:
        return _required_path(value, label, "a path")
    raise TypeError(f"{label}: unsupported settings type {annotation!r}")


def _as_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    return value


def _as_float(value: object, label: str) -> float:
    # YAML 1.1 reads ``6e-4`` (no dot) as a string; write ``6.0e-4``.
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{label} must be a number, got {value!r} (write exponents as 6.0e-4)")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return float(value)


def _optional_text(value: object, label: str) -> str | None:
    """A free-text run-time input (a recorded reason); blank means unset."""
    if value is None or value == "":
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty text, got {value!r}")
    return value.strip()


def _optional_positive(value: object, label: str) -> float | None:
    if value is None or value == "":
        return None
    number = _as_float(value, label)
    if number <= 0:
        raise ValueError(f"{label} must be a positive number of GPU-hours, got {value!r}")
    return number


def _optional_str(value: object, label: str) -> str | None:
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a path string or null, got {value!r}")
    return value


def _required_path(value: object, label: str, what: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} is required: {what}, e.g. {label}=<absolute-path> (got {value!r})")
    return Path(value).expanduser().resolve()


def _blank_to_none(block: object, key: str) -> object:
    if isinstance(block, Mapping) and block.get(key) == "":
        return {**block, key: None}
    return block


def _without(value: Mapping[str, Any], keys: frozenset[str]) -> dict[str, Any]:
    return {key: item for key, item in value.items() if key not in keys}


# --- plan comparison ------------------------------------------------------------


def _compare(got: object, plan: object, label: str, errors: list[str], deviations: list[str]) -> None:
    """Invariant fields must equal the plan; other fields may differ but are recorded."""
    invariants = getattr(type(got), "INVARIANTS", ())
    for field in dataclasses.fields(cast(Any, got)):
        value, planned = getattr(got, field.name), getattr(plan, field.name)
        name = f"{label}.{field.name}"
        if dataclasses.is_dataclass(value):
            _compare(value, planned, name, errors, deviations)
        elif value != planned:
            if field.name in invariants:
                errors.append(f"{name}={_show(value)!r} contradicts the plan value {_show(planned)!r}")
            elif field.name not in _UNPLANNED_FIELDS:
                deviations.append(f"{name}={_show(value)!r} (plan {_show(planned)!r})")


def _leaf_differences(got: object, want: object, label: str) -> list[tuple[str, Any, Any]]:
    if dataclasses.is_dataclass(got) and dataclasses.is_dataclass(want) and type(got) is type(want):
        out: list[tuple[str, Any, Any]] = []
        for field in dataclasses.fields(cast(Any, got)):
            out += _leaf_differences(getattr(got, field.name), getattr(want, field.name), f"{label}.{field.name}")
        return out
    return [] if got == want else [(label, _show(got), _show(want))]


def _show(value: object) -> object:
    return list(value) if isinstance(value, tuple) else value


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _jsonable(dataclasses.asdict(value))
    return value
