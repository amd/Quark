#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The default train backend of the DFlash-family orchestrator: one TorchSpec lineage stage.
Plans and records the stage, launches or re-attaches the container, verifies each attempt (resume included), bounds the disk and judges the metrics.
The export candidate is always the stage-final checkpoint, never ``best_checkpointed_iteration.txt``."""

from __future__ import annotations

import dataclasses
import json
import math
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

from quark.experimental.speculative_decoding.config import DFLASH_MIN_STEPS, DFLASH_STAGE_NAME
from quark.experimental.speculative_decoding.dflash_family import (
    checkpoints,
    lineage,
    pins,
    serving,
    train_config,
    training,
    watchdog,
)
from quark.experimental.speculative_decoding.dflash_family.docker_ops import (
    LABEL_METHOD,
    LABEL_OWNER,
    LABEL_ROLE,
    CommandRunner,
    ContainerState,
    ForeignContainerError,
    RunIdentity,
    inspect_container,
    remove_container,
    run_command,
)
from quark.experimental.speculative_decoding.utils.logging import get_logger

if TYPE_CHECKING:
    from quark.experimental.speculative_decoding.dflash_family.orchestrator import (
        OrchestratorError,
        RunContext,
        TrainOutcome,
    )
    from quark.experimental.speculative_decoding.dflash_family.settings import ResolvedRun

logger = get_logger(__name__)

TRAIN_VERDICT_SCHEMA = "qsd_dflash_train_verdict_v1"
TRAIN_VERDICT_FILE = "train_verdict.json"
#: The last-10% mean total loss is reported against this multiple of the first 10% (``loss_decrease``; report only).
MAX_LOSS_RATIO = 0.85
WINDOW_FRACTION = 0.1
#: Model-only snapshots a stage keeps (the stage-final included).
MAX_MODEL_ONLY = 4
#: Loss components TorchSpec 076a738 pools per method, with the recipe field of their weight.
LOSS_COMPONENTS: Mapping[str, tuple[tuple[str, str], ...]] = {
    "dspark": (
        ("ce_loss", "ce_loss_alpha"),
        ("l1_loss", "l1_loss_alpha"),
        ("confidence_loss", "confidence_head_alpha"),
    ),
    "dflash2": (("ce_loss", "ce_loss_alpha"), ("l1_loss", "l1_loss_alpha"), ("selector_loss", "selector_loss_alpha")),
}
#: Criteria that decide the verdict; every other criterion is reported only.
ENFORCED = ("losses_finite", "grad_norm_finite", "components")
#: A measured rate needs this many steps before it can serve as the next stage's throughput baseline.
MIN_BASELINE_STEPS = 20
#: GPU bring-up (MI350X, TorchSpec 076a738): capacity in samples/s per trainer GPU and per extractor GPU.
#: Training is trainer-bound, which lets a measured rate carry over to another GPU split.
BRINGUP_TRAINER_CAPACITY: Mapping[str, float] = {"dspark": 9.5, "dflash2": 7.8}
BRINGUP_EXTRACTOR_CAPACITY = 80.0
#: Extraction must out-run training by this factor before a rate is scaled by trainer count.
TRAINER_BOUND_MARGIN = 2.0
_DFLASH2_COMPONENT_GAP = (
    "TorchSpec 076a738 pools only train/selector_loss for DFlash2 (DFlash2Trainer._extra_loss_component_keys) and "
    "never logs the CE and L1 terms it optimizes; the Quark sitecustomize observable (QSD_DFLASH2_COMPONENTS=1, "
    "'[qsd] dflash2-components armed') logs train/ce_loss and train/l1_loss, so a missing term means it was not "
    "armed. The L1 path is never replaced by pure CE behind the user's back."
)


# --------------------------------------------------------------------------- helpers


def _orchestrator_error(message: str, **attributes: Any) -> OrchestratorError:
    """An ``orchestrator.OrchestratorError`` (imported late: the orchestrator imports this module)."""
    from quark.experimental.speculative_decoding.dflash_family.orchestrator import OrchestratorError

    error = OrchestratorError(message)
    for name, value in attributes.items():
        setattr(error, name, value)
    return error


def _json_safe(value: Any) -> Any:
    """``value`` with NaN/Inf floats spelled as strings (``stage.json`` is strict JSON)."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(_json_safe(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def _utc() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def _to_dict(value: Any) -> Any:
    """``value.to_dict()`` when it has one (a retention plan), else ``None``."""
    method = getattr(value, "to_dict", None)
    return method() if callable(method) else None


# --------------------------------------------------------------------------- training verdict


def loss_alphas(resolved: ResolvedRun) -> dict[str, float]:
    """``{component: weight}`` of the stage's optimized loss (from the resolved recipe, as rendered)."""
    algorithm = resolved.algorithm
    return {name: float(getattr(algorithm, field_name)) for name, field_name in LOSS_COMPONENTS[resolved.method]}


def _record_step(record: Mapping[str, Any]) -> int | None:
    value = _finite(record.get("train/global_step"))
    return int(value) if value is not None else watchdog.train_step_of(record)


def step_history(records: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    """One training record per optimizer step, in step order (a replayed step after a crash resume: the later record wins)."""
    by_step: dict[int, Mapping[str, Any]] = {}
    for record in records:
        step = _record_step(record)
        if step is not None:
            by_step[step] = record
    return [by_step[step] for step in sorted(by_step)]


def _eval_history(records: Iterable[Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    by_step: dict[Any, Mapping[str, Any]] = {}
    for record in records:
        if _record_step(record) is None and any(str(key).startswith("eval/") for key in record):
            by_step[record.get("eval/step")] = record
    return list(by_step.values())


def _windows(values: Sequence[float], fraction: float) -> tuple[int, float, float]:
    size = max(1, math.ceil(fraction * len(values)))
    return size, _mean(values[:size]), _mean(values[-size:])


def evaluate_training(
    records: Iterable[Mapping[str, Any]],
    *,
    method: str,
    alphas: Mapping[str, float],
    min_steps: int = DFLASH_MIN_STEPS,
    max_loss_ratio: float = MAX_LOSS_RATIO,
    window_fraction: float = WINDOW_FRACTION,
) -> dict[str, Any]:
    """Judge a stage from its ``metrics.jsonl`` records: :data:`ENFORCED` decide the verdict, every other criterion is reported.
    The total loss is the optimized objective rebuilt from the pooled components (``alphas``), not TorchSpec's ``train/avg_loss``."""
    records = list(records)
    history = step_history(records)
    evals = _eval_history(records)
    steps = [step for step in (_record_step(record) for record in history) if step is not None]
    count = len(history)
    criteria: dict[str, dict[str, Any]] = {}

    criteria["min_steps"] = {
        "ok": count >= min_steps,
        "required": min_steps,
        "logged_steps": count,
        "last_step": steps[-1] if steps else None,
    }

    nonfinite_losses = []
    for step, record in [*zip(steps, history, strict=True), *((record.get("eval/step"), record) for record in evals)]:
        for key in watchdog.watched_metric_keys(record):
            if key != "train/grad_norm" and not watchdog.is_finite_number(record[key]):
                nonfinite_losses.append({"step": step, "key": key, "value": repr(record[key])})
    criteria["losses_finite"] = {
        "ok": count > 0 and not nonfinite_losses,
        "nonfinite": nonfinite_losses[:20],
        "count": len(nonfinite_losses),
    }

    bad_grad = [
        {"step": step, "value": repr(record.get("train/grad_norm"))}
        for step, record in zip(steps, history, strict=True)
        if _finite(record.get("train/grad_norm")) is None
    ]
    criteria["grad_norm_finite"] = {"ok": count > 0 and not bad_grad, "missing_or_nonfinite": bad_grad[:20]}

    components = [name for name, _ in LOSS_COMPONENTS[method]]
    weighted = {name: float(alphas.get(name, 0.0)) for name in components}
    # Every term the stage optimizes (weight > 0) must be observable on every step.
    required = [name for name in components if weighted[name] > 0]
    missing = {name: sum(1 for record in history if f"train/{name}" not in record) for name in required}
    missing = {name: number for name, number in missing.items() if number}
    bad_components = [
        {"step": step, "key": f"train/{name}", "value": repr(record.get(f"train/{name}"))}
        for step, record in zip(steps, history, strict=True)
        for name in components
        if f"train/{name}" in record and _finite(record.get(f"train/{name}")) is None
    ]
    component_check: dict[str, Any] = {
        "ok": count > 0 and not missing and not bad_components,
        "required": [f"train/{name}" for name in required],
        "missing_steps": missing,
        "nonfinite": bad_components[:20],
    }
    if method == "dflash2" and ("ce_loss" in missing or "l1_loss" in missing):
        component_check["note"] = _DFLASH2_COMPONENT_GAP
    criteria["components"] = component_check

    formula = " + ".join(f"{weight:g} x train/{name}" for name, weight in weighted.items())
    totals: list[float] = []
    for record in history:
        logged = [(weight, _finite(record.get(f"train/{name}"))) for name, weight in weighted.items() if weight]
        # A logged 0.0 is a value, not a missing one: only an absent or non-finite term poisons the total.
        terms = [weight * (math.nan if value is None else value) for weight, value in logged]
        totals.append(sum(terms) if terms and all(math.isfinite(term) for term in terms) else math.nan)
    decrease: dict[str, Any] = {"ok": False, "formula": formula, "max_ratio": max_loss_ratio}
    if count < 2:
        decrease["detail"] = f"needs at least 2 logged steps, got {count}"
    elif not all(math.isfinite(total) for total in totals):
        decrease["detail"] = "the total loss is not computable on every step (a component is missing or non-finite)"
    else:
        window, first, last = _windows(totals, window_fraction)
        ratio = last / first if first > 0 else math.inf
        decrease.update(ok=ratio <= max_loss_ratio, window_steps=window, first_mean=first, last_mean=last, ratio=ratio)
    criteria["loss_decrease"] = decrease

    unobservable = [
        step for step, record in zip(steps, history, strict=True) if _finite(record.get("qsd/adam_step")) is None
    ]
    flagged = [step for step, record in zip(steps, history, strict=True) if record.get("qsd/optimizer_skipped") == 1.0]
    lagging = [
        step
        for step, record in zip(steps, history, strict=True)
        if (adam := _finite(record.get("qsd/adam_step"))) is not None and int(round(adam)) != step
    ]
    final_adam = _finite(history[-1].get("qsd/adam_step")) if history else None
    criteria["no_silent_skips"] = {
        "ok": count > 0 and not unobservable and not flagged and not lagging,
        "observable": count > 0 and not unobservable,
        "unobservable_steps": len(unobservable),
        "flagged_skipped_steps": flagged[:20],
        "adam_step_behind_global_step": lagging[:20],
        "adam_step_final": final_adam,
        "global_step_final": steps[-1] if steps else None,
    }

    enforced = list(ENFORCED)
    if method == "dflash2":
        l1_weight = weighted.get("l1_loss", 0.0)
        l1_values = [_finite(record.get("train/l1_loss")) for record in history]
        l1: dict[str, Any] = {"ok": False, "l1_loss_alpha": l1_weight}
        observed: dict[str, Any] = {"ok": False, "l1_loss_alpha": l1_weight}
        if l1_weight <= 0:
            l1.update(ok=True, enforced=False, detail="l1_loss_alpha=0 in the recipe")
            observed.update(ok=True, enforced=False, detail=l1["detail"])
        elif count < 2 or any(value is None for value in l1_values):
            l1["detail"] = observed["detail"] = "train/l1_loss is missing or non-finite on some steps"
            if "l1_loss" in missing:
                l1["note"] = observed["note"] = _DFLASH2_COMPONENT_GAP
        else:
            values = [float(value) for value in l1_values if value is not None]
            window, first, last = _windows(values, window_fraction)
            l1.update(
                ok=min(values) > 0 and last < first,
                window_steps=window,
                first_mean=first,
                last_mean=last,
                min=min(values),
                detail="L1 must stay non-zero and decrease",
            )
            observed.update(ok=min(values) > 0, min=min(values), detail="L1 must be logged, finite and non-zero")
        criteria["l1_nonzero_decreasing"] = l1
        criteria["l1_observable_nonzero"] = observed
        if l1_weight > 0:
            enforced.append("l1_observable_nonzero")

    warnings: list[str] = []
    failures = [f"{name}: {_failure_text(name, criteria[name])}" for name in enforced if not criteria[name]["ok"]]
    return {
        "schema": TRAIN_VERDICT_SCHEMA,
        "method": method,
        "verdict": "fail" if failures else "pass",
        "enforced": enforced,
        "failures": failures,
        "warnings": warnings,
        "criteria": criteria,
        "logged_steps": count,
        "eval_records": len(evals),
        "held_out": held_out_metrics(evals, components),
        "superseded_records": sum(1 for record in records if _record_step(record) is not None) - count,
    }


def held_out_metrics(evals: Sequence[Mapping[str, Any]], components: Sequence[str]) -> dict[str, Any] | None:
    """The last dev-set evaluation of the stage, with every pooled loss component (report only; never selects a checkpoint)."""
    if not evals:
        return None
    last = evals[-1]
    keys = ["eval/avg_loss", "eval/avg_acc", "eval/simulated_acc_len", *(f"eval/{name}" for name in components)]
    return {"eval_step": last.get("eval/step"), **{key: last[key] for key in keys if key in last}}


def _failure_text(name: str, check: Mapping[str, Any]) -> str:
    if name == "min_steps":
        return f"{check['logged_steps']} optimizer steps logged, need >= {check['required']}"
    if name == "losses_finite":
        return (
            f"{check['count']} non-finite loss values (first: {check['nonfinite'][:3]})"
            if check["count"]
            else "no steps"
        )
    if name == "grad_norm_finite":
        return f"train/grad_norm missing or non-finite at {check['missing_or_nonfinite'][:3]}"
    if name == "components":
        text = f"missing {check['missing_steps']} non-finite {check['nonfinite'][:3]}"
        return text + (f" -- {check['note']}" if "note" in check else "")
    if name == "loss_decrease":
        if "ratio" in check:
            return (
                f"last-window mean {check['last_mean']:.4g} / first-window mean {check['first_mean']:.4g} = "
                f"{check['ratio']:.3f} > {check['max_ratio']} ({check['formula']})"
            )
        return str(check.get("detail"))
    if name == "no_silent_skips":
        if not check["observable"]:
            return f"qsd/adam_step not observable on {check['unobservable_steps']} steps (Quark sitecustomize missing?)"
        return f"skipped {check['flagged_skipped_steps'][:5]}, AdamW step behind at {check['adam_step_behind_global_step'][:5]}"
    if name == "l1_nonzero_decreasing":
        if "first_mean" in check:
            return f"L1 first-window {check['first_mean']:.4g} -> last-window {check['last_mean']:.4g}, min {check['min']:.4g}"
        return str(check.get("detail")) + (f" -- {check['note']}" if "note" in check else "")
    if name == "l1_observable_nonzero":
        if "min" in check:
            return f"L1 reached {check['min']:.4g} (must stay > 0)"
        return str(check.get("detail")) + (f" -- {check['note']}" if "note" in check else "")
    return json.dumps(_json_safe(check))[:300]


# --------------------------------------------------------------------------- throughput baseline


@dataclass(frozen=True)
class ThroughputBaseline:
    """A finished stage's measured end-to-end rate: the watchdog's throughput reference."""

    samples_per_s: float
    source: str
    measured_steps: int


def trainer_bound(method: str, extractors: int, trainers: int) -> bool:
    """True when the bring-up capacities put this GPU split clearly on the trainer side."""
    need = TRAINER_BOUND_MARGIN * trainers * BRINGUP_TRAINER_CAPACITY[method]
    return trainers > 0 and extractors * BRINGUP_EXTRACTOR_CAPACITY >= need


def throughput_baseline(resolved: ResolvedRun, *, exclude: Path | None = None) -> ThroughputBaseline | None:
    """The newest measured throughput of a completed stage of this method, for this topology.
    Same-split stages are used as measured; otherwise scaled by trainer count only when both splits are trainer-bound.
    Bring-up mini runs are never a baseline."""
    lineages = resolved.paths.lineages_dir
    if not lineages.is_dir():
        return None
    topology = {"extractors": resolved.topology.extractors, "trainers": resolved.topology.trainers}
    best: tuple[str, ThroughputBaseline] | None = None
    scalable: tuple[str, ThroughputBaseline] | None = None
    for stage_json in sorted(lineages.glob("*/stages/*/stage.json")):
        if exclude is not None and stage_json.parent.resolve() == Path(exclude).resolve():
            continue
        try:
            stage = json.loads(stage_json.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        throughput = stage.get("throughput") if isinstance(stage, dict) else None
        if stage.get("status") != "completed" or not isinstance(throughput, dict):
            continue
        rate = _finite(throughput.get("samples_per_s"))
        steps = throughput.get("measured_steps")
        if rate is None or rate <= 0 or not isinstance(steps, int) or steps < MIN_BASELINE_STEPS:
            continue
        stamp = str(stage.get("completed_utc") or "")
        source = str(stage_json.parent.relative_to(lineages))
        measured = throughput.get("topology") or {}
        if measured == topology:
            if best is None or stamp > best[0]:
                best = (stamp, ThroughputBaseline(rate, source, steps))
            continue
        extractors, trainers = measured.get("extractors"), measured.get("trainers")
        if not isinstance(extractors, int) or not isinstance(trainers, int):
            continue
        if not (
            trainer_bound(resolved.method, extractors, trainers)
            and trainer_bound(resolved.method, topology["extractors"], topology["trainers"])
        ):
            continue
        scaled = ThroughputBaseline(
            rate * topology["trainers"] / trainers,
            f"{source} ({extractors}+{trainers}) scaled to {topology['trainers']} trainers: trainer-bound per the "
            "GPU bring-up",
            steps,
        )
        if scalable is None or stamp > scalable[0]:
            scalable = (stamp, scaled)
    chosen = best or scalable
    return None if chosen is None else chosen[1]


# --------------------------------------------------------------------------- re-attach


@dataclass(frozen=True)
class AttachTarget:
    """A training container of this run root that is still running its stage."""

    state: ContainerState
    identity: RunIdentity
    stage_dir: Path
    lineage_id: str
    #: The stage's ``start`` record of the running attempt (``logs/train_launches.jsonl``).
    record: Mapping[str, Any]


def find_attach_target(
    resolved: ResolvedRun,
    *,
    user: str,
    train_data_sha256: str | None = None,
    eval_data_sha256: str | None = None,
    runner: CommandRunner = run_command,
) -> AttachTarget | None:
    """Find a running training container this request should re-attach to (or an exited one to verify), else ``None``.
    Raises when a container of this run root runs a different stage, since a second training would share the GPUs."""
    lineages = resolved.paths.lineages_dir.resolve()
    running = []
    for state in training.running_train_containers(user, resolved.method, runner=runner):
        label = state.labels.get(training.LABEL_STAGE_DIR)
        if not label:
            logger.warning(
                "training container %s carries no %s label; not adopting it", state.name, training.LABEL_STAGE_DIR
            )
            continue
        if Path(label).resolve().is_relative_to(lineages):
            running.append((state, Path(label)))
    if not running:
        running = _finished_unwatched(resolved, user=user, runner=runner)
    if not running:
        return None
    if resolved.lineage.lineage_id is not None:
        wanted = (resolved.paths.lineage_root(resolved.lineage.lineage_id) / "stages" / DFLASH_STAGE_NAME).resolve()
        matching = [(state, stage) for state, stage in running if stage.resolve() == wanted]
    else:
        matching = [(state, stage) for state, stage in running if stage.name == DFLASH_STAGE_NAME]
    busy = ", ".join(f"{state.name} ({stage})" for state, stage in running)
    if len(matching) != 1:
        raise _orchestrator_error(
            f"training container(s) of this run root are still running: {busy}. A second training would share the "
            f"node's GPUs; wait for it, re-attach with execution.run_dir=<its run dir>, or stop "
            "it (the watchdog's alert path, or docker stop <name>)"
        )
    state, stage_dir = matching[0]
    starts = [record for record in training.read_launch_records(stage_dir) if record.get("event") == "start"]
    problems = []
    record = starts[-1] if starts else None
    if record is None or record.get("container_id") not in (state.id, state.name):
        problems.append("the stage's last start record does not name this container")
    try:
        stage = lineage.load_stage(stage_dir)
    except ValueError as error:
        problems.append(str(error))
        stage = {}
    if stage and stage.get("status") != "running":
        problems.append(f"stage.json says {stage.get('status')!r}, not 'running'")
    identity = stage.get("identity") or {}
    expected = {
        "recipe_sha256": resolved.recipe_sha256,
        "num_train_steps": resolved.stage.num_train_steps,
        "global_batch_size": resolved.stage.global_batch_size,
        "train_rows": resolved.stage.train_rows,
        "train_data_sha256": train_data_sha256,
        "eval_data_sha256": eval_data_sha256,
    }
    problems += [
        f"{key}: running {identity.get(key)!r}, requested {value!r}"
        for key, value in expected.items()
        if value is not None and identity.get(key) != value
    ]
    if problems or record is None:
        raise _orchestrator_error(
            f"{state.name} is still training {stage_dir}, but it is not this request's stage ({'; '.join(problems)}). "
            "Refusing to attach to it and refusing to launch a second training next to it."
        )
    return AttachTarget(
        state=state,
        identity=training.container_identity(state),
        stage_dir=stage_dir,
        lineage_id=stage_dir.parent.parent.name,
        record=record,
    )


def _unfinished_start(stage_dir: Path) -> Mapping[str, Any] | None:
    """The stage's last ``start`` record when no ``finish`` record closed that attempt."""
    records = training.read_launch_records(stage_dir)
    starts = [record for record in records if record.get("event") == "start"]
    if not starts:
        return None
    last = starts[-1]
    closed = any(r.get("event") == "finish" and r.get("attempt") == last.get("attempt") for r in records)
    return None if closed else last


def _finished_unwatched(
    resolved: ResolvedRun, *, user: str, runner: CommandRunner
) -> list[tuple[ContainerState, Path]]:
    """Exited training containers of ``running`` stages whose last attempt nobody closed."""
    if resolved.lineage.lineage_id is not None:
        stages = [resolved.paths.lineage_root(resolved.lineage.lineage_id) / "stages" / DFLASH_STAGE_NAME]
    else:
        stages = sorted(resolved.paths.lineages_dir.glob(f"*/stages/{DFLASH_STAGE_NAME}"))
    found = []
    for stage_dir in stages:
        try:
            if lineage.load_stage(stage_dir).get("status") != "running":
                continue
        except ValueError:
            continue
        record = _unfinished_start(stage_dir)
        reference = None if record is None else record.get("container_id") or record.get("container")
        state = None if not reference else inspect_container(str(reference), runner=runner)
        if state is None or state.running:
            continue
        labels = state.labels
        if (
            labels.get(LABEL_OWNER) == user
            and labels.get(LABEL_METHOD) == resolved.method
            and labels.get(LABEL_ROLE) == training.TRAIN_ROLE
            and labels.get(training.LABEL_STAGE_DIR) == str(stage_dir.resolve())
        ):
            found.append((state, stage_dir.resolve()))
    return found


# --------------------------------------------------------------------------- the backend


@dataclass
class _StageRun:
    """One supervised attempt of a stage, launched or re-attached."""

    lineage_id: str
    lineage_root: Path
    stage_dir: Path
    action: str
    seed: int
    result: Any
    attached: bool
    container_identity: RunIdentity
    container_ref: str
    baseline: ThroughputBaseline | None


class TorchSpecStageBackend:
    """Default ``orchestrator.TrainBackend``: one TorchSpec lineage stage on the node's GPUs.
    ``run_stage`` trains, resumes or re-attaches; ``locate_stage`` returns a completed stage for export or eval."""

    def __init__(
        self,
        *,
        runner: CommandRunner = run_command,
        watchdog_config: watchdog.WatchdogConfig | None = None,
        poll_interval_s: float = 30.0,
        retain: bool = True,
        attach: bool = True,
        chown: bool = True,
        popen: Callable[..., Any] = subprocess.Popen,
        echo: IO[str] | None = None,
        vram_wait: Callable[..., Mapping[int, int]] = serving.wait_vram_released,
        observers: Sequence[training.AttemptObserver] = (),
    ) -> None:
        self.runner = runner
        self.watchdog_config = watchdog_config
        self.poll_interval_s = poll_interval_s
        self.retain = retain
        self.attach = attach
        self.chown = chown
        self.popen = popen
        self.echo = echo
        #: Waits until a stopped training container's processes released their VRAM (``wait_vram_released``).
        self.vram_wait = vram_wait
        #: Polled with the watchdog of every attempt this backend supervises.
        self.observers: list[training.AttemptObserver] = list(observers)

    # ---- orchestrator API

    def find_attachable(self, ctx: RunContext) -> AttachTarget | None:
        """The running training container of the requested stage, if any (see :func:`find_attach_target`)."""
        if not self.attach:
            return None
        data = ctx.data
        return find_attach_target(
            ctx.resolved,
            user=ctx.identity.user,
            train_data_sha256=None if data is None else data.train_sha256,
            eval_data_sha256=None if data is None else data.dev_sha256,
            runner=self.runner,
        )

    def stop_attachable(self, ctx: RunContext, target: AttachTarget, *, reason: str) -> str:
        """Stop the stage's running container (label-guarded) when the orchestrator will not re-attach to it; ``ALERT.json`` says why."""
        if not target.state.running:
            return f"{target.state.name} had already exited; its unverified result is adopted by a later run"
        action = training.stop_train_container(target.state.id, target.identity, reason=reason, runner=self.runner)
        watchdog.write_alert(
            ctx.alert_path,
            watchdog.Alert(
                rule="attach-refused",
                message=f"the orchestrator refused to re-attach to {target.state.name}: {reason}",
                evidence={"container": target.state.name, "stage_dir": str(target.stage_dir)},
                time=time.time(),
            ),
            action=action,
            context={"lineage_id": target.lineage_id},
            checkpoints_root=target.stage_dir / "train" / "checkpoints",
        )
        return f"{action}; ALERT.json written ({ctx.alert_path})"

    def run_stage(self, ctx: RunContext) -> TrainOutcome:
        if ctx.data is None:
            raise _orchestrator_error("the train phase needs the frozen data prefix (data phase)")
        # Before anything is planned, recorded or cleaned: an unresolved watchdog alert needs a human.
        training.refuse_on_unacknowledged_alert(ctx.alert_path)
        target = self.find_attachable(ctx)
        run = self._attach(ctx, target) if target is not None else self._launch(ctx)
        return self._finish(ctx, run)

    def locate_stage(self, ctx: RunContext) -> TrainOutcome:
        if ctx.lineage_id is None:
            raise _orchestrator_error("locating a stage needs execution.run_dir=<run dir>")
        stage_dir = ctx.resolved.paths.lineage_root(ctx.lineage_id) / "stages" / DFLASH_STAGE_NAME
        try:
            stage = lineage.load_stage(stage_dir)
        except ValueError as error:
            raise _orchestrator_error(f"cannot locate stage {stage_dir}: {error}") from error
        if stage.get("status") != "completed" or stage.get("final_iteration") is None:
            raise _orchestrator_error(
                f"stage {stage_dir} is {stage.get('status')!r}; train it to completion before export/eval"
            )
        verdict = stage.get("train_verdict") or {}
        verdict_path = stage_dir / TRAIN_VERDICT_FILE
        try:
            recorded_verdict = json.loads(verdict_path.read_text(encoding="utf-8")) if verdict_path.is_file() else {}
        except ValueError:
            recorded_verdict = {}
        if verdict.get("verdict") != "pass" or (recorded_verdict or {}).get("verdict") != "pass":
            failures = verdict.get("failures") or (recorded_verdict or {}).get("failures") or []
            state = (
                f"failed its training criteria ({'; '.join(failures)})"
                if "fail" in (verdict.get("verdict"), (recorded_verdict or {}).get("verdict"))
                else "has no passing training verdict (stage.json and train_verdict.json must both say pass)"
            )
            raise _orchestrator_error(
                f"stage {stage_dir} {state}; see {verdict_path}. It is neither exported nor evaluated -- report it "
                "and decide.",
                train_verdict=verdict or recorded_verdict,
            )
        iteration = int(stage.get("selected_iteration") or stage["final_iteration"])
        path = stage_dir / "train" / "checkpoints" / checkpoints.iteration_dir_name(iteration)
        if not path.is_dir():
            raise _orchestrator_error(f"the selected checkpoint {path} of stage {stage_dir} does not exist")
        status = checkpoints.inspect_checkpoint(path)
        if not status.exportable:
            raise _orchestrator_error(f"checkpoint {path} cannot be exported: missing {', '.join(status.missing)}")
        recorded = stage.get("final_checkpoint") or {}
        if recorded.get("iteration") == iteration and recorded.get("sha256") and recorded.get("model_sha256"):
            model_sha = checkpoints.model_sha256(path)
            if model_sha != recorded["model_sha256"]:
                raise _orchestrator_error(
                    f"the weights of {path} changed since the stage completed (model sha256 {model_sha[:12]} != "
                    f"recorded {str(recorded['model_sha256'])[:12]})"
                )
            checkpoint_sha = str(recorded["sha256"])
        else:
            checkpoint_sha, model_sha = checkpoints.checkpoint_sha256(path), checkpoints.model_sha256(path)
        rendered = training.load_train_config(stage_dir / "torchspec.yaml")
        return self._outcome(
            ctx.lineage_id,
            stage_dir,
            path,
            checkpoint_sha,
            rendered,
            details={
                "located": True,
                "final_iteration": iteration,
                "global_step": status.global_step,
                "model_only": status.model_only,
                "model_sha256": model_sha,
                "train_verdict": verdict or None,
            },
        )

    # ---- launch / attach

    def _watchdog_config(
        self, resolved: ResolvedRun, rendered: Mapping[str, Any], baseline: ThroughputBaseline | None
    ) -> watchdog.WatchdogConfig:
        config = self.watchdog_config or watchdog.WatchdogConfig()
        train_cfg = rendered.get("training") or {}
        return dataclasses.replace(
            config,
            baseline_samples_per_s=config.baseline_samples_per_s
            or (None if baseline is None else baseline.samples_per_s),
            global_batch_size=config.global_batch_size or resolved.stage.global_batch_size,
            save_interval=config.save_interval or train_cfg.get("save_interval"),
            num_train_steps=config.num_train_steps or train_cfg.get("num_train_steps"),
        )

    def _launch(self, ctx: RunContext) -> _StageRun:
        from quark.experimental.speculative_decoding.dflash_family.orchestrator import NODE_GPUS, check_training_inputs

        resolved, data = ctx.resolved, ctx.data
        assert data is not None
        baseline = throughput_baseline(resolved)
        planned = lineage.plan_stage(resolved)
        _refuse_an_empty_resume(planned, resolved)
        _refuse_an_unproven_resume(planned)
        prepared = lineage.prepare_stage_launch(
            resolved,
            train_data_path=data.train_parquet,
            eval_data_path=data.dev_parquet,
            train_data_sha256=data.train_sha256,
            eval_data_sha256=data.dev_sha256,
            data_manifest_sha256=data.manifest_sha256,
            samples_per_second=None if baseline is None else baseline.samples_per_s,
        )
        plan, rendered = prepared.plan, prepared.rendered
        check_training_inputs(rendered, resolved.paths.controls_dir)
        _check_launch_mode(plan, rendered, resolved)
        self._discard_partial_eval_cache(ctx, rendered)
        if plan.action == "resume" and self.retain:
            # A stop during the pre-save eval or the save leaves a newer partial iter_*.
            training.discard_saves_after_tracker(
                plan.stage_dir,
                run_root=resolved.paths.method_root,
                identity=ctx.identity,
                image=ctx.train_image,
                runner=self.runner,
            )
        gpus = NODE_GPUS[: resolved.topology.world_size]
        launch = training.prepare_launch(
            ctx.identity,
            image=ctx.train_image,
            gpus=gpus,
            stage_dir=plan.stage_dir,
            model_dir=ctx.model_dir,
            torchspec_dir=ctx.torchspec_dir,
            cache_root=resolved.paths.cache_dir,
            base_digest=pins.VLLM_BASE_DIGEST,
            config_path=plan.torchspec_yaml_path,
            lineage_root=plan.lineage_root,
            run_tree=resolved.paths.method_root,
            read_only=[data.train_parquet.parent],
            runner=self.runner,
        )
        logger.info("train: %s run of lineage %s (seed %d)", plan.action, plan.lineage_id, plan.seed)
        result = training.run_training_attempt(
            launch,
            alert_path=ctx.alert_path,
            watchdog_config=self._watchdog_config(resolved, rendered, baseline),
            gpu_probe=watchdog.docker_gpu_probe(ctx.identity, gpus, runner=self.runner),
            disk_path=resolved.paths.method_root,
            num_train_steps=resolved.stage.num_train_steps,
            forbidden_roots=[resolved.paths.controls_dir],
            runner=self.runner,
            poll_interval_s=self.poll_interval_s,
            popen=self.popen,
            echo=self.echo,
            on_checkpoint=self._checkpoint_hook(ctx, plan.stage_dir, rendered),
            observers=self.observers,
        )
        return _StageRun(
            lineage_id=plan.lineage_id,
            lineage_root=plan.lineage_root,
            stage_dir=plan.stage_dir,
            action=plan.action,
            seed=plan.seed,
            result=result,
            attached=False,
            container_identity=ctx.identity,
            container_ref=ctx.identity.container_name(training.TRAIN_ROLE),
            baseline=baseline,
        )

    def _attach(self, ctx: RunContext, target: AttachTarget) -> _StageRun:
        from quark.experimental.speculative_decoding.dflash_family.orchestrator import check_training_inputs

        resolved, data = ctx.resolved, ctx.data
        assert data is not None
        record = target.record
        stage = lineage.load_stage(target.stage_dir)
        last_launch = (stage.get("launches") or [{}])[-1]
        rendered = training.load_train_config(target.stage_dir / "torchspec.yaml")
        check_training_inputs(rendered, resolved.paths.controls_dir)
        baseline = throughput_baseline(resolved, exclude=target.stage_dir)
        lineage_root = target.stage_dir.parent.parent
        launch = training.prepare_launch(
            target.identity,
            image=str(record.get("image") or ctx.train_image),
            gpus=[int(gpu) for gpu in record.get("gpus") or ()],
            stage_dir=target.stage_dir,
            model_dir=ctx.model_dir,
            torchspec_dir=ctx.torchspec_dir,
            cache_root=resolved.paths.cache_dir,
            base_digest=pins.VLLM_BASE_DIGEST,
            config_path=str(record.get("config_path") or target.stage_dir / "torchspec.yaml"),
            lineage_root=lineage_root,
            run_tree=resolved.paths.method_root,
            read_only=[data.train_parquet.parent],
            extra_env={str(k): str(v) for k, v in (record.get("extra_env") or {}).items()},
            attempt=int(record.get("attempt", 1)),
            runner=self.runner,
        )
        logger.warning(
            "train: %s %s of lineage %s (attempt %d)",
            "re-attaching to the running" if target.state.running else "adopting the finished, unverified",
            target.state.name,
            target.lineage_id,
            launch.attempt,
        )
        result = training.attach_training_attempt(
            launch,
            target.state,
            record,
            alert_path=ctx.alert_path,
            watchdog_config=self._watchdog_config(resolved, rendered, baseline),
            gpu_probe=watchdog.docker_gpu_probe(target.identity, launch.gpus, runner=self.runner),
            disk_path=resolved.paths.method_root,
            num_train_steps=resolved.stage.num_train_steps,
            runner=self.runner,
            poll_interval_s=self.poll_interval_s,
            popen=self.popen,
            echo=self.echo,
            on_checkpoint=self._checkpoint_hook(ctx, target.stage_dir, rendered),
            observers=self.observers,
        )
        return _StageRun(
            lineage_id=target.lineage_id,
            lineage_root=lineage_root,
            stage_dir=target.stage_dir,
            action=str(last_launch.get("action") or stage.get("action")),
            seed=int(stage["seed"]),
            result=result,
            attached=True,
            container_identity=target.identity,
            container_ref=target.state.id,
            baseline=baseline,
        )

    def _discard_partial_eval_cache(self, ctx: RunContext, rendered: Mapping[str, Any]) -> None:
        """Remove an eval hidden-state cache that does not hold exactly one shard per trainer rank (a partial set hangs the eval)."""
        trainers = int((rendered.get("training") or {})["training_num_gpus_per_node"])
        path = train_config.rendered_eval_cache_dir(rendered)
        if not train_config.eval_cache_partial(path, trainers):
            return
        logger.warning(
            "train: %s holds eval shards for ranks %s, not exactly 0..%d; removing it so every rank regenerates it",
            path,
            sorted(train_config.eval_cache_ranks(path)),
            trainers - 1,
        )
        training.container_remover(ctx.identity, ctx.train_image, runner=self.runner)(path)

    def _hand_back(self, ctx: RunContext, run: _StageRun, rendered: Mapping[str, Any]) -> None:
        """chown the attempt's root-written outputs (stage tree, TorchSpec cache, kernel cache) back to the user."""
        if not self.chown:
            return
        paths = [run.stage_dir, Path(str(rendered.get("cache_dir") or ""))]
        paths.append(training.kernel_cache_dir(ctx.resolved.paths.cache_dir, pins.VLLM_BASE_DIGEST))
        try:
            training.container_chowner(ctx.identity, ctx.train_image, runner=self.runner)(
                [path for path in paths if str(path) not in ("", ".")]
            )
        except Exception as error:  # noqa: BLE001 - ownership is housekeeping; the verdict must still be recorded
            logger.warning("train: could not hand the training outputs back to the user: %s", error)

    # ---- per-checkpoint housekeeping

    def _checkpoint_hook(
        self, ctx: RunContext, stage_dir: Path, rendered: Mapping[str, Any]
    ) -> watchdog.CheckpointHook | None:
        if not self.retain:
            return None
        resolved = ctx.resolved
        train_cfg = rendered.get("training") or {}
        candidates = _candidates(train_cfg)
        final = checkpoints.iteration_after_step(int(train_cfg["num_train_steps"]))

        def on_checkpoint(status: checkpoints.CheckpointStatus) -> None:
            training.retain_stage_checkpoints(
                stage_dir,
                run_root=resolved.paths.method_root,
                identity=ctx.identity,
                image=ctx.train_image,
                candidates=candidates,
                stage_final=final,
                runner=self.runner,
            )

        return on_checkpoint

    # ---- completion

    def _finish(self, ctx: RunContext, run: _StageRun) -> TrainOutcome:
        resolved = ctx.resolved
        result = run.result
        checkpoints_dir = run.stage_dir / "train" / "checkpoints"
        self._hand_back(ctx, run, training.load_train_config(run.stage_dir / "torchspec.yaml"))
        if not result.ok:
            lineage.mark_stage(run.stage_dir, "failed")
            alert = result.watchdog.alert.to_dict() if result.watchdog and result.watchdog.alert else None
            verification = getattr(result, "verification", None)
            problems = list(getattr(verification, "problems", ()))
            kept = f"; the stopped container {run.container_ref} is kept for inspection" if run.attached else ""
            raise _orchestrator_error(
                f"training of lineage {run.lineage_id} failed (exit {result.exit_code}, "
                f"watchdog {alert}, verification problems {problems}); the last complete checkpoint stays under "
                f"{checkpoints_dir} for a crash resume (execution.run_dir={run.lineage_root}){kept}"
            )
        try:
            final = checkpoints.require_resumable(checkpoints_dir)
        except (checkpoints.IncompleteCheckpointError, ValueError) as error:
            raise _orchestrator_error(
                f"training finished but its stage-final checkpoint is unusable: {error}"
            ) from error
        rendered = training.load_train_config(run.stage_dir / "torchspec.yaml")
        train_cfg = rendered.get("training") or {}
        records = watchdog.read_metrics(run.stage_dir / "metrics.jsonl")
        verdict = evaluate_training(
            records,
            method=resolved.method,
            alphas=loss_alphas(resolved),
        )
        verdict.update(stage_dir=str(run.stage_dir), lineage_id=run.lineage_id, evaluated_utc=_utc())
        _write_json(run.stage_dir / TRAIN_VERDICT_FILE, verdict)
        measured = watchdog.measure_throughput(records, global_batch_size=resolved.stage.global_batch_size)
        throughput = None
        if measured is not None:
            throughput = {
                **measured,
                "topology": {"extractors": resolved.topology.extractors, "trainers": resolved.topology.trainers},
            }
        candidates = _candidates(train_cfg)
        checkpoint_sha, model_sha = checkpoints.checkpoint_sha256(final.path), checkpoints.model_sha256(final.path)
        # One atomic write: the stage is never "completed" without its verdict and final checkpoint.
        lineage.mark_stage(
            run.stage_dir,
            "completed",
            final_iteration=final.iteration,
            results={
                "final_checkpoint": {
                    "iteration": final.iteration,
                    "global_step": final.global_step,
                    "sha256": checkpoint_sha,
                    "model_sha256": model_sha,
                    "hash": "checkpoints.tree_sha256 (sha256sum manifest of every file)",
                },
                "train_verdict": _json_safe(
                    {
                        "verdict": verdict["verdict"],
                        "failures": verdict["failures"],
                        "warnings": verdict["warnings"],
                        "file": TRAIN_VERDICT_FILE,
                    }
                ),
                "throughput": _json_safe(throughput),
                "retention": {"candidates": list(candidates), "stage_final": final.iteration},
            },
        )
        retention = None
        if self.retain:
            retention = training.retain_stage_checkpoints(
                run.stage_dir,
                run_root=resolved.paths.method_root,
                identity=ctx.identity,
                image=ctx.train_image,
                candidates=candidates,
                stage_final=final.iteration,
                runner=self.runner,
            )
        if run.attached:
            try:
                remove_container(run.container_ref, run.container_identity, runner=self.runner)
            except ForeignContainerError as error:
                logger.warning("train: leaving %s in place: %s", run.container_ref, error)
        verification = getattr(result, "verification", None)
        details = {
            "action": run.action,
            "seed": run.seed,
            "attached": run.attached,
            "final_iteration": final.iteration,
            "global_step": final.global_step,
            "num_train_steps": resolved.stage.num_train_steps,
            "global_batch_size": resolved.stage.global_batch_size,
            "model_sha256": model_sha,
            "selection": "stage-final (tracker target at num_train_steps); never best_checkpointed_iteration.txt",
            "train_verdict": _json_safe(verdict),
            "throughput": _json_safe(throughput),
            "watchdog_baseline": None if run.baseline is None else dataclasses.asdict(run.baseline),
            "watchdog": None if result.watchdog is None else _json_safe(dict(result.watchdog.summary)),
            "verification": None if verification is None else _json_safe(dict(verification.facts)),
            "retention": _to_dict(retention),
        }
        if verdict["verdict"] != "pass":
            raise _orchestrator_error(
                f"the run of lineage {run.lineage_id} trained to the end but failed its training "
                f"criteria: {'; '.join(verdict['failures'])}. Stopping before export/eval; see "
                f"{run.stage_dir / TRAIN_VERDICT_FILE} and report it -- nothing falls back to pure CE.",
                train_verdict=verdict,
            )
        return self._outcome(run.lineage_id, run.stage_dir, final.path, checkpoint_sha, rendered, details=details)

    @staticmethod
    def _outcome(
        lineage_id: str,
        stage_dir: Path,
        final: Path,
        checkpoint_sha: str,
        rendered: Mapping[str, Any],
        *,
        details: Mapping[str, Any],
    ) -> TrainOutcome:
        from quark.experimental.speculative_decoding.dflash_family.orchestrator import TrainOutcome

        layers = (rendered.get("inference") or {}).get("aux_hidden_states_layers") or []
        return TrainOutcome(
            lineage_id=lineage_id,
            stage_dir=stage_dir,
            final_checkpoint=final,
            checkpoint_sha256=checkpoint_sha,
            draft_config=stage_dir / "draft_config.json",
            draft_config_sha256=checkpoints.file_sha256(stage_dir / "draft_config.json"),
            train_config=stage_dir / "torchspec.yaml",
            train_config_sha256=checkpoints.file_sha256(stage_dir / "torchspec.yaml"),
            aux_layers=tuple(int(layer) for layer in layers),
            details=dict(details),
        )


def _candidates(train_cfg: Mapping[str, Any]) -> tuple[int, ...]:
    return checkpoints.planned_candidates(
        int(train_cfg["num_train_steps"]), int(train_cfg["save_interval"]), MAX_MODEL_ONLY
    )


def _refuse_an_empty_resume(plan: lineage.StagePlan, resolved: ResolvedRun) -> None:
    """A resume whose tracker already sits at the last step would train nothing and fail verification."""
    if plan.action != "resume":
        return
    tracked = checkpoints.require_resumable(plan.checkpoints_dir)
    if tracked.global_step == resolved.stage.num_train_steps:
        raise _orchestrator_error(
            f"stage {plan.stage_dir} already saved its final step {tracked.global_step} in an attempt no orchestrator "
            "verified, and that attempt's container is gone, so its log cannot be replayed. A resume would train "
            "nothing; inspect logs/ (the per-rank torchspec-NN logs, metrics.jsonl) and report it instead of "
            "relaunching."
        )


def _refuse_an_unproven_resume(plan: lineage.StagePlan) -> None:
    """A crash resume must prove its exact restore, so the tracked step needs its after-save fingerprint.
    A tracker written just before an attempt ended has none; refused before anything launches."""
    if plan.action != "resume":
        return
    tracked = checkpoints.require_resumable(plan.checkpoints_dir)
    if training.saved_fingerprint(plan.stage_dir, tracked.global_step) is not None:
        return
    proven = [
        status.path.name
        for status in checkpoints.list_checkpoints(plan.checkpoints_dir)
        if status.complete
        and status.iteration < tracked.iteration
        and training.saved_fingerprint(plan.stage_dir, status.global_step) is not None
    ]
    raise _orchestrator_error(
        f"stage {plan.stage_dir} would resume from {tracked.path.name} (global_step {tracked.global_step}), but no "
        "attempt recorded its rank-0 after-save fingerprint in logs/qsd_events-*.jsonl: the last attempt ended between "
        "TorchSpec's tracker write and the Quark fingerprint of that save, so the resume could not prove its exact "
        "restore and its verification would fail after training. Nothing was launched; report it and decide (the "
        f"newest complete checkpoint with a fingerprint is {proven[-1] if proven else 'none'})."
    )


def _check_launch_mode(plan: lineage.StagePlan, rendered: Mapping[str, Any], resolved: ResolvedRun) -> None:
    """A resume and a fresh start are never conflated: cross-check the rendered launch-mode keys against the plan."""
    train_cfg = rendered.get("training") or {}
    continual, load_path = train_cfg.get("continual_training"), train_cfg.get("load_path")
    problems = []
    if plan.action == "resume":
        if continual is not False or load_path != str(plan.checkpoints_dir):
            problems.append(f"a crash resume must load {plan.checkpoints_dir} with continual_training=false")
    elif continual is not False or load_path is not None:
        problems.append("a new run must not load anything (continual_training=false, load_path=null)")
    if train_cfg.get("warmup_ratio") != resolved.stage.warmup_ratio:
        problems.append(f"warmup_ratio {train_cfg.get('warmup_ratio')} != stage {resolved.stage.warmup_ratio}")
    # TorchSpec floors warmup_ratio x lr_total_steps; a fresh optimizer with no warmup step degrades the
    # eval CE, so every run needs at least one.
    warmup = train_cfg.get("warmup_ratio")
    total = train_cfg.get("lr_total_steps", train_cfg.get("num_train_steps"))
    if isinstance(warmup, int | float) and isinstance(total, int) and int(warmup * total) < 1:
        problems.append(f"warmup_ratio {warmup} x lr_total_steps {total} rounds to 0 warmup steps")
    if train_cfg.get("num_train_steps") != resolved.stage.num_train_steps:
        problems.append(f"num_train_steps {train_cfg.get('num_train_steps')} != stage {resolved.stage.num_train_steps}")
    if problems:
        raise _orchestrator_error(f"refusing to launch {plan.action} of {plan.stage_dir}: " + "; ".join(problems))


def default_train_backend() -> TorchSpecStageBackend:
    """The backend the orchestrator uses unless a test injects another ``TrainBackend``."""
    return TorchSpecStageBackend()
