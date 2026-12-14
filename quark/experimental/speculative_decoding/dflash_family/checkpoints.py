#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Checkpoint completeness, content hashing and retention for DFlash-family stages.
A checkpoint is complete only when model/, optimizer/, lr_scheduler/, rng.pt and meta.json
all exist (TorchSpec resumes silently from any subset); stdlib-only."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from quark.experimental.speculative_decoding.utils.logging import get_logger

logger = get_logger(__name__)

#: TorchSpec's tracker file; resume always loads the iteration it names.
TRACKER_FILE = "latest_checkpointed_iteration.txt"
#: Files TorchSpec writes next to the ``iter_*`` directories; retention never touches them.
CHECKPOINT_SIDE_FILES = (TRACKER_FILE, "best_meta.json", "best_checkpointed_iteration.txt")
#: Every piece a resumable checkpoint needs (DESIGN §8).
REQUIRED_ENTRIES = ("model/.metadata", "optimizer/.metadata", "lr_scheduler/.metadata", "rng.pt", "meta.json")
#: The DCP sub-directories; each must hold its ``.metadata`` plus at least one non-empty shard.
DCP_SUBDIRS = ("model", "optimizer", "lr_scheduler")

_ITER_DIR_RE = re.compile(r"^iter_(\d+)$")
_HASH_CHUNK = 4 * 1024 * 1024


# --------------------------------------------------------------------------- completeness


@dataclass(frozen=True)
class CheckpointStatus:
    path: Path
    iteration: int
    global_step: int | None
    #: Required pieces that are absent or invalid, each ``"<piece>"`` or ``"<piece>: <detail>"``
    #: (``"optimizer/.metadata"``, ``"meta.json global_step: must be ..."``).
    missing: tuple[str, ...]
    has_optimizer_dir: bool

    @property
    def complete(self) -> bool:
        """All five pieces are present: TorchSpec can resume from it exactly."""
        return not self.missing

    @property
    def model_only(self) -> bool:
        """A complete checkpoint whose ``optimizer/`` was pruned (a served-AL candidate)."""
        return not self.has_optimizer_dir and all(item.startswith("optimizer/") for item in self.missing)

    @property
    def exportable(self) -> bool:
        """Weights and ``meta.json`` are complete: an export can be made from it (complete or model-only)."""
        return self.complete or self.model_only

    @property
    def problem_labels(self) -> tuple[str, ...]:
        """The missing pieces without their details (``"meta.json global_step"``)."""
        return tuple(item.split(": ", 1)[0] for item in self.missing)

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "iteration": self.iteration,
            "global_step": self.global_step,
            "complete": self.complete,
            "model_only": self.model_only,
            "missing": list(self.missing),
        }


def iteration_of(path: Path) -> int | None:
    """``101`` for ``.../iter_0000101``; ``None`` for anything else (``iter_0000101_hf`` included)."""
    match = _ITER_DIR_RE.fullmatch(path.name)
    return int(match.group(1)) if match else None


def iteration_dir_name(iteration: int) -> str:
    """Zero-padded to 7 digits, matching TorchSpec's ``checkpoint.py``."""
    if iteration < 0:
        raise ValueError(f"checkpoint iteration must be >= 0, got {iteration}")
    return f"iter_{iteration:07d}"


def iteration_after_step(global_step: int) -> int:
    """The ``iter_*`` number TorchSpec saves after ``global_step`` optimizer steps (``step_id = step + 1``)."""
    if global_step < 0:
        raise ValueError(f"global_step must be >= 0, got {global_step}")
    return global_step + 1


def _read_meta(path: Path) -> tuple[int | None, str | None, Mapping[str, Any]]:
    """Return ``(global_step, problem, payload)`` for a checkpoint's ``meta.json``."""
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, "meta.json", {}
    except (OSError, ValueError) as error:
        return None, f"meta.json: unreadable ({error})", {}
    if not isinstance(payload, dict):
        return None, "meta.json: not a JSON object", {}
    step = payload.get("global_step")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        return None, f"meta.json global_step: must be a non-negative integer, got {step!r}", payload
    return step, None, payload


def _dcp_problems(subdir: Path, name: str) -> list[str]:
    if not (subdir / ".metadata").is_file():
        return [f"{name}/.metadata"]
    shards = [p for p in subdir.glob("*.distcp") if p.is_file()]
    if not shards or all(p.stat().st_size == 0 for p in shards):
        return [f"{name}/*.distcp: no non-empty shard next to .metadata"]
    return []


def inspect_checkpoint(path: str | os.PathLike[str]) -> CheckpointStatus:
    """Inspect one ``iter_*`` directory without loading it; DCP ``.metadata`` plus a non-empty shard proves a finished
    write."""
    root = Path(path)
    iteration = iteration_of(root)
    if iteration is None:
        raise ValueError(f"{root} is not a TorchSpec checkpoint directory (expected iter_<digits>)")
    missing: list[str] = []
    for name in DCP_SUBDIRS:
        missing += _dcp_problems(root / name, name)
    rng = root / "rng.pt"
    if not rng.is_file() or rng.stat().st_size == 0:
        missing.append("rng.pt")
    global_step, meta_problem, payload = _read_meta(root / "meta.json")
    if meta_problem:
        missing.append(meta_problem)
    elif payload.get("iteration") is not None and payload.get("iteration") != iteration:
        missing.append(f"meta.json iteration: {payload.get('iteration')!r} does not match directory {root.name}")
    return CheckpointStatus(
        path=root,
        iteration=iteration,
        global_step=global_step,
        missing=tuple(missing),
        has_optimizer_dir=(root / "optimizer").is_dir(),
    )


def read_tracker(checkpoints_root: str | os.PathLike[str]) -> int | None:
    """Iteration named by ``latest_checkpointed_iteration.txt``; ``None`` when there is none."""
    tracker = Path(checkpoints_root) / TRACKER_FILE
    try:
        text = tracker.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    if not text.isdigit():
        raise ValueError(f"{tracker} must hold a single iteration number, got {text!r}")
    return int(text)


def list_checkpoints(checkpoints_root: str | os.PathLike[str]) -> list[CheckpointStatus]:
    """Every real ``iter_*`` directory (symlinks excluded), oldest first."""
    root = Path(checkpoints_root)
    if not root.is_dir():
        return []
    statuses = []
    for entry in root.iterdir():
        if iteration_of(entry) is None or entry.is_symlink() or not entry.is_dir():
            continue
        statuses.append(inspect_checkpoint(entry))
    return sorted(statuses, key=lambda status: status.iteration)


def latest_complete_checkpoint(checkpoints_root: str | os.PathLike[str]) -> CheckpointStatus | None:
    complete = [status for status in list_checkpoints(checkpoints_root) if status.complete]
    return complete[-1] if complete else None


class IncompleteCheckpointError(RuntimeError):
    """A checkpoint that must be resumable is missing pieces."""


def require_complete(path: str | os.PathLike[str]) -> CheckpointStatus:
    """Inspect ``path`` (an ``iter_*`` directory, possibly a symlink) and raise unless it is complete."""
    status = inspect_checkpoint(path)
    if not status.complete:
        raise IncompleteCheckpointError(
            f"checkpoint {status.path} is incomplete; missing or invalid: {', '.join(status.missing)}. "
            "TorchSpec would resume from it silently with partial state; resume from an older complete "
            "checkpoint instead (point the tracker at it) or restart the stage."
        )
    return status


def require_resumable(checkpoints_root: str | os.PathLike[str]) -> CheckpointStatus:
    """The checkpoint a TorchSpec resume would load (the tracker target, not the newest directory), verified
    complete."""
    root = Path(checkpoints_root)
    iteration = read_tracker(root)
    if iteration is None:
        raise IncompleteCheckpointError(
            f"no {TRACKER_FILE} under {root}: TorchSpec would log 'skipping load' and train from scratch. "
            "There is nothing to resume; relaunch the stage as a fresh start instead."
        )
    target = root / iteration_dir_name(iteration)
    if not target.is_dir():
        raise IncompleteCheckpointError(f"{root / TRACKER_FILE} names {target.name}, which does not exist")
    return require_complete(target)


def saves_after_tracker(checkpoints_root: str | os.PathLike[str]) -> list[CheckpointStatus]:
    """``iter_*`` directories newer than the tracker target: leftovers of an interrupted save (empty without a
    tracker)."""
    try:
        tracker = read_tracker(checkpoints_root)
    except ValueError:
        return []
    if tracker is None:
        return []
    return [status for status in list_checkpoints(checkpoints_root) if status.iteration > tracker]


# --------------------------------------------------------------------------- hashing


def file_sha256(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tree_files(root: str | os.PathLike[str]) -> list[str]:
    """Relative POSIX paths of every regular file under ``root``, sorted; a symlink inside the tree raises."""
    base = Path(root).resolve()
    if not base.is_dir():
        raise NotADirectoryError(f"cannot hash {root}: not a directory")
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(base):
        for name in dirnames + filenames:
            full = Path(dirpath) / name
            if full.is_symlink():
                raise ValueError(f"refusing to hash {base}: it contains a symlink at {full}")
        for name in filenames:
            full = Path(dirpath) / name
            if not stat.S_ISREG(full.lstat().st_mode):
                raise ValueError(f"refusing to hash {base}: {full} is not a regular file")
            found.append(full.relative_to(base).as_posix())
    return sorted(found)


def tree_sha256(root: str | os.PathLike[str], *, workers: int = 8) -> str:
    """Deterministic content hash of a directory tree: sha256 of a ``sha256sum``-style manifest, independent of order
    and mtimes."""
    base = Path(root).resolve()
    files = tree_files(base)
    if not files:
        return hashlib.sha256(b"").hexdigest()
    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(files)))) as pool:
        digests = list(pool.map(lambda rel: file_sha256(base / rel), files))
    manifest = "".join(f"{digest}  {rel}\n" for rel, digest in zip(files, digests, strict=True))
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


def path_sha256(path: str | os.PathLike[str]) -> str:
    target = Path(path)
    return tree_sha256(target) if target.is_dir() else file_sha256(target)


def checkpoint_sha256(iter_dir: str | os.PathLike[str]) -> str:
    """Content hash of a whole ``iter_*`` checkpoint (what a child stage records for its parent)."""
    return tree_sha256(iter_dir)


def model_sha256(iter_dir: str | os.PathLike[str]) -> str:
    """Content hash of a checkpoint's ``model/`` (the weights an export is made from)."""
    return tree_sha256(Path(iter_dir) / "model")


def dir_size_bytes(path: str | os.PathLike[str]) -> int:
    """Bytes held by regular files under ``path`` (symlinks are not followed)."""
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for name in filenames:
            try:
                info = os.lstat(os.path.join(dirpath, name))
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode):
                total += info.st_size
    return total


def load_root_target(load_root: str | os.PathLike[str]) -> Path:
    """The ``iter_*`` directory the tracker of ``load_root`` (a TorchSpec ``training.load_path``) names."""
    root = Path(load_root)
    iteration = read_tracker(root)
    if iteration is None:
        raise FileNotFoundError(f"{root} has no {TRACKER_FILE}; it is not a TorchSpec load root")
    entry = root / iteration_dir_name(iteration)
    if not entry.exists():
        raise FileNotFoundError(f"{root / TRACKER_FILE} names {entry.name}, which does not exist")
    return entry.resolve()


# --------------------------------------------------------------------------- retention

RetentionKind = Literal["keep", "prune-optimizer", "delete"]


@dataclass(frozen=True)
class RetentionAction:
    kind: RetentionKind
    path: Path
    iteration: int
    reason: str
    bytes_freed: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.kind,
            "path": str(self.path),
            "iteration": self.iteration,
            "reason": self.reason,
            "bytes_freed": self.bytes_freed,
        }


@dataclass(frozen=True)
class RetentionPlan:
    checkpoints_root: Path
    run_root: Path
    actions: tuple[RetentionAction, ...]
    warnings: tuple[str, ...] = field(default_factory=tuple)
    #: The stage is finished and never resumes again, so its tracker target may lose its optimizer.
    stage_completed: bool = False

    @property
    def changes(self) -> tuple[RetentionAction, ...]:
        """Actions that delete something (whole checkpoints or their ``optimizer/``)."""
        return tuple(action for action in self.actions if action.kind != "keep")

    @property
    def bytes_freed(self) -> int:
        return sum(action.bytes_freed for action in self.changes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoints_root": str(self.checkpoints_root),
            "run_root": str(self.run_root),
            "actions": [action.to_dict() for action in self.actions],
            "warnings": list(self.warnings),
            "bytes_freed": self.bytes_freed,
            "stage_completed": self.stage_completed,
        }


class RetentionScopeError(RuntimeError):
    """A retention target lies outside the run root it is allowed to touch."""


def _require_inside(path: Path, run_root: Path, what: str) -> Path:
    resolved = path.resolve()
    if resolved == run_root or not resolved.is_relative_to(run_root):
        raise RetentionScopeError(
            f"refusing to touch {what} {path}: it resolves to {resolved}, which is not inside the run root "
            f"{run_root}. Retention only ever deletes this run's own checkpoints."
        )
    return resolved


def planned_candidates(num_train_steps: int, save_interval: int, max_model_only: int = 4) -> tuple[int, ...]:
    """Model-only candidates of a stage, fixed before it starts: the stage-final plus evenly spaced quantile saves."""
    if num_train_steps < 1 or save_interval < 1:
        raise ValueError(f"num_train_steps and save_interval must be >= 1, got {num_train_steps} and {save_interval}")
    final = iteration_after_step(num_train_steps)
    if max_model_only < 1:
        return ()
    saves = list(range(save_interval, num_train_steps, save_interval))
    picked = {final}
    slots = max_model_only - 1
    for index in range(1, slots + 1):
        if not saves:
            break
        target = num_train_steps * index / (slots + 1)
        best = min(saves, key=lambda step: (abs(step - target), step))
        picked.add(iteration_after_step(best))
    return tuple(sorted(picked))


def default_candidates(
    statuses: Sequence[CheckpointStatus], stage_final: int | None, max_model_only: int = 4
) -> tuple[int, ...]:
    """Stage-final plus up to ``max_model_only - 1`` evenly spaced earlier complete checkpoints."""
    if max_model_only < 1:
        return ()
    earlier = [s.iteration for s in statuses if (s.complete or s.model_only) and s.iteration != stage_final]
    picked: list[int] = [] if stage_final is None else [stage_final]
    slots = max_model_only - len(picked)
    if slots > 0 and earlier:
        if len(earlier) <= slots:
            picked += earlier
        else:
            step = len(earlier) / slots
            picked += sorted({earlier[min(len(earlier) - 1, int((i + 1) * step) - 1)] for i in range(slots)})
    return tuple(sorted(set(picked)))


def plan_retention(
    checkpoints_root: str | os.PathLike[str],
    *,
    run_root: str | os.PathLike[str],
    candidates: Iterable[int] = (),
    stage_final: int | None = None,
    protect: Iterable[int] = (),
    keep_latest_complete: int = 2,
    max_model_only: int = 4,
) -> RetentionPlan:
    """Decide what to keep, prune to model-only, or delete in one stage's ``checkpoints/``;
    the newest complete checkpoints, the tracker target, ``protect`` and anything newer are never touched; unknown
    entries are left alone."""
    run = Path(run_root).resolve()
    root = _require_inside(Path(checkpoints_root), run, "checkpoints root")
    wanted = set(candidates)
    if stage_final is not None:
        wanted.add(stage_final)
    protected = set(protect)
    warnings: list[str] = []
    actions: list[RetentionAction] = []
    if keep_latest_complete < 1:
        raise ValueError("keep_latest_complete must be >= 1: retention must never remove the resumable state")

    statuses: list[CheckpointStatus] = []
    if root.is_dir():
        for entry in sorted(root.iterdir()):
            iteration = iteration_of(entry)
            if entry.name in CHECKPOINT_SIDE_FILES:
                continue
            if iteration is None:
                hint = " (an export; exports belong outside checkpoints/)" if entry.name.startswith("iter_") else ""
                warnings.append(f"left unknown entry {entry.name} untouched{hint}")
                continue
            if entry.is_symlink() or not entry.is_dir():
                warnings.append(f"left {entry.name} untouched: not a real directory")
                continue
            statuses.append(inspect_checkpoint(entry))
    statuses.sort(key=lambda s: s.iteration)

    complete = [s for s in statuses if s.complete]
    if not complete:
        warnings.append("no complete checkpoint yet; nothing is eligible for deletion")
        actions = [RetentionAction("keep", s.path, s.iteration, "no complete checkpoint exists yet") for s in statuses]
        return RetentionPlan(root, run, tuple(actions), tuple(warnings))

    newest = {s.iteration for s in complete[-keep_latest_complete:]}
    horizon = complete[-1].iteration
    try:
        tracker = read_tracker(root)
    except ValueError as error:
        tracker = None
        warnings.append(str(error))
    if tracker is not None and tracker not in {s.iteration for s in statuses}:
        warnings.append(f"tracker names iteration {tracker}, which has no directory")

    for status in statuses:
        it = status.iteration
        if it > horizon:
            reason = "newer than the newest complete checkpoint (a save may be in progress)"
            actions.append(RetentionAction("keep", status.path, it, reason))
        elif it in newest or it == tracker:
            actions.append(
                RetentionAction("keep", status.path, it, f"one of the {keep_latest_complete} newest complete")
            )
        elif it in protected:
            actions.append(RetentionAction("keep", status.path, it, "protected (a child stage may still need it)"))
        elif status.complete:
            if it in wanted:
                freed = dir_size_bytes(status.path / "optimizer")
                why = "stage-final" if it == stage_final else "served-AL candidate"
                actions.append(RetentionAction("prune-optimizer", status.path, it, f"{why}: keep model-only", freed))
            else:
                freed = dir_size_bytes(status.path)
                actions.append(RetentionAction("delete", status.path, it, "superseded complete checkpoint", freed))
        elif status.model_only:
            if it in wanted:
                actions.append(RetentionAction("keep", status.path, it, "model-only candidate"))
            else:
                freed = dir_size_bytes(status.path)
                actions.append(
                    RetentionAction("delete", status.path, it, "model-only snapshot no longer a candidate", freed)
                )
        else:
            freed = dir_size_bytes(status.path)
            missing = ", ".join(status.missing)
            actions.append(
                RetentionAction(
                    "delete", status.path, it, f"incomplete leftover of an interrupted save ({missing})", freed
                )
            )

    model_only_after = [
        a.iteration
        for a in actions
        if a.kind == "prune-optimizer" or (a.kind == "keep" and a.reason == "model-only candidate")
    ]
    if len(model_only_after) > max_model_only:
        raise ValueError(
            f"retention would keep {len(model_only_after)} model-only snapshots {sorted(model_only_after)} in {root}, "
            f"more than max_model_only={max_model_only}; pass fewer candidates"
        )
    for action in actions:
        if action.kind != "keep":
            _require_inside(action.path, run, "checkpoint")
    return RetentionPlan(root, run, tuple(actions), tuple(warnings))


def _rmtree(path: Path) -> None:
    shutil.rmtree(path)


def apply_retention(
    plan: RetentionPlan,
    *,
    dry_run: bool = False,
    audit_log: str | os.PathLike[str] | None = None,
    remover: Callable[[Path], None] = _rmtree,
) -> list[RetentionAction]:
    """Carry out ``plan``, re-checking each target before deleting it; every deletion is logged (and appended to
    ``audit_log``)."""
    done: list[RetentionAction] = []
    for message in plan.warnings:
        logger.warning("retention %s: %s", plan.checkpoints_root, message)
    for action in plan.changes:
        target = action.path if action.kind == "delete" else action.path / "optimizer"
        resolved = _require_inside(target, plan.run_root, "retention target")
        if target.is_symlink() or not resolved.is_dir():
            logger.warning("retention: skipping %s, no longer a real directory", target)
            continue
        if iteration_of(action.path) != action.iteration:
            raise RetentionScopeError(f"retention target {action.path} is not iter_{action.iteration:07d}")
        finished_prune = plan.stage_completed and action.kind == "prune-optimizer"
        if read_tracker(plan.checkpoints_root) == action.iteration and not finished_prune:
            raise RetentionScopeError(f"refusing to delete {target}: it became the resume target since planning")
        verb = "would delete" if dry_run else "deleting"
        logger.info("retention: %s %s (%s; %.2f GB)", verb, target, action.reason, action.bytes_freed / 1_000_000_000)
        if not dry_run:
            remover(resolved)
        if audit_log is not None:
            record = {"time": time.time(), "dry_run": dry_run, "target": str(target), **action.to_dict()}
            log_path = Path(audit_log)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
        done.append(action)
    return done
