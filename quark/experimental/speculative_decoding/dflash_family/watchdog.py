#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Long-run watchdog for one DFlash-family (DSpark, DFlash2) training stage: trips on non-finite or skipped steps,
low throughput, stalls, low disk, forbidden log lines, Ray or GPU faults, foreign GPU load and container exit, then
stops the container (label-guarded).
Speed and environment alerts wait up to ``save_grace_s`` for a due save; faults never wait."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import shutil
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from quark.experimental.speculative_decoding.dflash_family import checkpoints
from quark.experimental.speculative_decoding.dflash_family.docker_ops import (
    DISK_RESERVE_BYTES,
    GB,
    CommandRunner,
    RunIdentity,
    check_external_gpu_load,
    inspect_container,
    run_command,
)
from quark.experimental.speculative_decoding.utils.logging import get_logger

logger = get_logger(__name__)

#: Lines that must never appear in a DFlash-family training log.
FORBIDDEN_LOG_PATTERNS: tuple[str, ...] = (
    "skipping load",
    "Failed to load",
    "(lossy)",
    "Engine dispatch failed",
    "Pool insufficient",
)
#: A Ray actor (trainer, controller, extraction engine) died.
RAY_DEATH_PATTERNS: tuple[str, ...] = (
    "ActorDiedError",
    "RayActorError",
    "The actor died",
    "Engine actor died",
    "WorkerCrashedError",
    "A worker died or was killed",
    "NodeDiedError",
    "OutOfMemoryError",
)
#: Printed by the driver once the loop has finished; Ray tears its actors down afterwards, and the
#: teardown logs actor-death lines ("The actor died unexpectedly ...") in perfectly healthy runs.
COMPLETION_MARKER = "Training completed:"
#: ROCm runtime faults; a fixed-step fault calls for a reseed-continue, not a blind restart.
GPU_FAULT_PATTERNS: tuple[str, ...] = ("Memory access fault by GPU", "HSA_STATUS_ERROR", "GPU core dump")
#: A Python process died in native code (``PYTHONFAULTHANDLER=1`` prints these); ignored after completion.
PROCESS_CRASH_PATTERNS: tuple[str, ...] = ("Fatal Python error",)
#: TorchSpec's checkpoint progress lines (controller/loop.py, training/checkpoint.py).
_TRAIN_STEP_RE = re.compile(r"TRAIN_STEP step=(\d+)")
_SAVING_RE = re.compile(r"Saving (?:final )?checkpoint at step (\d+)")
_SAVED_RE = re.compile(r"Saved checkpoint to \S*iter_(\d+)")
#: The Quark sitecustomize refused to continue (drift, empty AdamW restore, failed resume).
QSD_FAILURE_PATTERNS: tuple[str, ...] = (
    "[qsd] adamw-restore FAILED",
    "[qsd] adamw-fresh FAILED",
    "[qsd] resume FAILED",
    "[qsd] continue FAILED",
    "[qsd] metrics-tee FAILED",
    "[qsd] pinned-h2d FAILED",
    "[qsd] source drift",
)

AlertRule = Literal[
    "nonfinite-metric",
    "skipped-steps",
    "throughput",
    "stall",
    "startup-timeout",
    "disk",
    "log-pattern",
    "ray-actor-death",
    "gpu-fault",
    "process-crash",
    "qsd-patch",
    "external-gpu-load",
    "container-exit",
    # The orchestrator refused to re-attach to a still-running training container and stopped it.
    "attach-refused",
]
#: Rules about speed or the environment: they wait (bounded) for a due checkpoint save before stopping.
DEFERRABLE_RULES: frozenset[str] = frozenset({"throughput", "stall", "disk", "external-gpu-load"})
#: Consecutive failed container probes (e.g. a busy Docker daemon) read as "still running" before the error propagates.
CONTAINER_PROBE_MAX_FAILURES = 10


@dataclass(frozen=True)
class WatchdogConfig:
    """Thresholds; ``None`` disables a time-based rule."""

    max_consecutive_skipped: int = 3
    #: Measured end-to-end throughput baseline (samples/s with ``global_batch_size``, else steps/s).
    baseline_samples_per_s: float | None = None
    global_batch_size: int | None = None
    throughput_fraction: float = 0.5
    throughput_window_s: float = 1800.0
    rate_window_s: float = 300.0
    stall_timeout_s: float | None = 1800.0
    startup_timeout_s: float | None = 3600.0
    min_free_bytes: int = DISK_RESERVE_BYTES
    #: Consecutive polls with foreign GPU load before tripping (one poll can be a blip).
    external_gpu_polls: int = 2
    forbidden_patterns: tuple[str, ...] = FORBIDDEN_LOG_PATTERNS
    #: Lines containing any of these never trip a log rule (e.g. a known-harmless library warning).
    benign_patterns: tuple[str, ...] = ()
    #: The stage's ``training.save_interval`` / ``num_train_steps``: which steps end in a save.
    save_interval: int | None = None
    num_train_steps: int | None = None
    #: How long a deferrable alert waits for a due pre-save eval + save to finish (0 disables waiting).
    save_grace_s: float = 900.0

    def __post_init__(self) -> None:
        if self.max_consecutive_skipped < 1:
            raise ValueError("max_consecutive_skipped must be >= 1")
        if not 0.0 < self.throughput_fraction <= 1.0:
            raise ValueError("throughput_fraction must be in (0, 1]")
        if self.baseline_samples_per_s is not None and self.baseline_samples_per_s <= 0:
            raise ValueError("baseline_samples_per_s must be > 0 when given")
        if self.rate_window_s <= 0 or self.throughput_window_s < self.rate_window_s:
            raise ValueError("need 0 < rate_window_s <= throughput_window_s")
        if self.save_interval is not None and self.save_interval < 1:
            raise ValueError("save_interval must be >= 1 when given")
        if self.save_grace_s < 0:
            raise ValueError("save_grace_s must be >= 0")


@dataclass(frozen=True)
class Alert:
    """The first condition that tripped the watchdog."""

    rule: AlertRule
    message: str
    evidence: Mapping[str, Any] = field(default_factory=dict)
    time: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"rule": self.rule, "message": self.message, "evidence": dict(self.evidence), "time": self.time}


# --------------------------------------------------------------------------- metric helpers


def is_finite_number(value: Any) -> bool:
    """False for NaN/Inf numbers and their string spellings; True for every other number."""
    if isinstance(value, str):
        return value.strip().lower() not in {"nan", "-nan", "inf", "+inf", "-inf", "infinity", "-infinity"}
    if isinstance(value, bool) or not isinstance(value, int | float):
        return True
    return math.isfinite(value)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def watched_metric_keys(record: Mapping[str, Any]) -> list[str]:
    """Keys whose values must stay finite: every train/eval loss and the gradient norm."""
    keys = []
    for key in record:
        section, _, name = key.partition("/")
        if key == "train/grad_norm" or (section in ("train", "eval") and "loss" in name):
            keys.append(key)
    return keys


def parse_metrics_line(line: str) -> dict[str, Any] | None:
    """One ``metrics.jsonl`` record (``NaN``/``Infinity`` allowed); ``None`` for blank or broken lines."""
    text = line.strip()
    if not text:
        return None
    try:
        record = json.loads(text)
    except ValueError:
        return None
    return record if isinstance(record, dict) else None


def read_metrics(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """All parseable records of a metrics file (missing file: empty list)."""
    target = Path(path)
    if not target.is_file():
        return []
    records = []
    with target.open(encoding="utf-8") as handle:
        for line in handle:
            record = parse_metrics_line(line)
            if record is not None:
                records.append(record)
    return records


def train_step_of(record: Mapping[str, Any]) -> int | None:
    """The optimizer-step counter of a training record (``train/step``, else ``train/global_step``)."""
    for key in ("train/step", "train/global_step"):
        value = _number(record.get(key))
        if value is not None and math.isfinite(value):
            return int(value)
    return None


def _median(values: Sequence[float]) -> float | None:
    ordered = sorted(v for v in values if math.isfinite(v))
    if not ordered:
        return None
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def measure_throughput(
    records: Iterable[Mapping[str, Any]], *, global_batch_size: int, skip_first: int = 3
) -> dict[str, Any] | None:
    """End-to-end training throughput of a finished stage (the unit the throughput rule compares), else ``None``.
    Each attempt drops its first ``skip_first`` records (start-up) and counts ``steps x global_batch_size`` over its wall time."""
    segments: list[list[tuple[float, int]]] = []
    train_capacity: list[float] = []
    infer_capacity: list[float] = []
    previous: int | None = None
    for record in records:
        step, when = train_step_of(record), _number(record.get("_timestamp"))
        if step is None or when is None:
            continue
        if previous is None or step <= previous:
            segments.append([])
        previous = step
        segments[-1].append((when, step))
        for key, sink in (("perf/train_capacity", train_capacity), ("perf/infer_capacity", infer_capacity)):
            value = _number(record.get(key))
            if value is not None:
                sink.append(value)
    steps = seconds = 0.0
    for segment in segments:
        usable = segment[skip_first:]
        if len(usable) < 2 or usable[-1][0] <= usable[0][0]:
            continue
        steps += usable[-1][1] - usable[0][1]
        seconds += usable[-1][0] - usable[0][0]
    if seconds <= 0 or steps <= 0:
        return None
    return {
        "samples_per_s": steps * global_batch_size / seconds,
        "steps_per_s": steps / seconds,
        "measured_steps": int(steps),
        "measured_seconds": seconds,
        "attempts": len(segments),
        "global_batch_size": global_batch_size,
        "train_capacity_median": _median(train_capacity),
        "infer_capacity_median": _median(infer_capacity),
    }


# --------------------------------------------------------------------------- pure core


class WatchdogState:
    """Rule evaluation over everything observed so far; every ``observe_*`` returns the new alert, if any."""

    def __init__(self, config: WatchdogConfig, *, start_time: float) -> None:
        self.config = config
        self.start_time = start_time
        self.alerts: list[Alert] = []
        self.train_records = 0
        self.last_step: int | None = None
        self.first_train_time: float | None = None
        self.last_progress_time: float | None = None
        self.last_good_time: float | None = None
        self.skip_streak = 0
        self.skipped_total = 0
        self.max_skip_streak = 0
        self._prev_global: int | None = None
        self._prev_adam: float | None = None
        self._points: deque[tuple[float, int]] = deque()
        self._gpu_hits = 0
        self.completed = False
        #: Newest completed step seen in the log, the step being saved, and the newest saved step.
        self.log_step: int | None = None
        self.saving_step: int | None = None
        self.saved_step: int | None = None
        #: Rules that are already pending (a deferred stop) and must not be raised again.
        self.suppressed: set[str] = set()

    @property
    def alert(self) -> Alert | None:
        return self.alerts[0] if self.alerts else None

    def _raise(self, rule: AlertRule, message: str, now: float, **evidence: Any) -> Alert | None:
        if rule in self.suppressed:
            return None
        alert = Alert(rule=rule, message=message, evidence=evidence, time=now)
        self.alerts.append(alert)
        return alert

    def save_due(self, step: int) -> bool:
        """Whether TorchSpec saves at ``step``: every ``save_interval`` steps and at the last one."""
        cfg = self.config
        return (cfg.save_interval is not None and step % cfg.save_interval == 0) or step == cfg.num_train_steps

    @property
    def save_pending(self) -> int | None:
        """The step whose pre-save eval or checkpoint save is running and not yet saved, if any."""
        saved = -1 if self.saved_step is None else self.saved_step
        if self.saving_step is not None and self.saving_step > saved:
            return self.saving_step
        if self.log_step is not None and self.log_step > saved and self.save_due(self.log_step):
            return self.log_step
        return None

    # ---- metrics

    def observe_metric(self, record: Mapping[str, Any], now: float) -> Alert | None:
        """Feed one ``metrics.jsonl`` record (training, eval or inference)."""
        when = _number(record.get("_timestamp")) or now
        bad = [key for key in watched_metric_keys(record) if not is_finite_number(record[key])]
        if bad:
            step = train_step_of(record)
            return self._raise(
                "nonfinite-metric",
                f"non-finite {', '.join(bad)} at step {step}: NaN/Inf loss or gradient norm",
                when,
                keys=bad,
                values={key: repr(record[key]) for key in bad},
                step=step,
            )
        step = train_step_of(record)
        if step is None:
            return None
        self.train_records += 1
        if self.first_train_time is None:
            self.first_train_time = when
            self.last_good_time = when
        if self.last_step is None or step > self.last_step:
            self.last_progress_time = when
        if self.last_step is not None and step <= self.last_step:
            self._points.clear()  # a relaunch replays steps; restart the throughput history
        self.last_step = step
        self._points.append((when, step))
        while len(self._points) > 2 and self._points[1][0] <= when - self.config.rate_window_s:
            self._points.popleft()
        return self._observe_skips(record, when)

    def _observe_skips(self, record: Mapping[str, Any], when: float) -> Alert | None:
        global_step = _number(record.get("train/global_step"))
        adam = _number(record.get("qsd/adam_step"))
        adam = adam if adam is not None and math.isfinite(adam) else None
        grad_norm = record.get("train/grad_norm")
        skipped = 0
        replay = (
            global_step is not None and self._prev_global is not None and int(global_step) <= self._prev_global
        ) or (adam is not None and self._prev_adam is not None and adam < self._prev_adam)
        if replay:
            self.skip_streak = 0  # a relaunch (resume) restarts the counters; never compare across it
        elif record.get("qsd/optimizer_skipped") == 1.0 or not is_finite_number(grad_norm):
            skipped = 1
        elif (
            adam is not None
            and self._prev_adam is not None
            and global_step is not None
            and self._prev_global is not None
        ):
            skipped = max(0, int(global_step) - self._prev_global - int(round(adam - self._prev_adam)))
        elif adam is None and _number(grad_norm) == 0.0:
            skipped = 1  # no AdamW counter: an exactly-zero gradient norm is the only sign of a no-op step
        self._prev_global = None if global_step is None else int(global_step)
        self._prev_adam = adam
        if skipped:
            self.skip_streak += skipped
            self.skipped_total += skipped
        elif not replay:
            self.skip_streak = 0
        self.max_skip_streak = max(self.max_skip_streak, self.skip_streak)
        if self.skip_streak >= self.config.max_consecutive_skipped:
            return self._raise(
                "skipped-steps",
                f"{self.skip_streak} consecutive optimizer steps were skipped (the scheduler and global_step kept "
                "advancing without a weight update)",
                when,
                streak=self.skip_streak,
                global_step=None if global_step is None else int(global_step),
                adam_step=adam,
                grad_norm=repr(grad_norm),
            )
        return None

    # ---- logs and probes

    def observe_log_line(self, line: str, now: float) -> Alert | None:
        """Feed one line of the training container log (Ray actor-death lines after :data:`COMPLETION_MARKER` are ignored)."""
        if any(pattern in line for pattern in self.config.benign_patterns):
            return None
        if COMPLETION_MARKER in line:
            self.completed = True
        self._observe_progress(line)
        teardown = self.completed
        groups: tuple[tuple[AlertRule, tuple[str, ...]], ...] = (
            ("qsd-patch", QSD_FAILURE_PATTERNS),
            ("gpu-fault", GPU_FAULT_PATTERNS),
            ("process-crash", () if teardown else PROCESS_CRASH_PATTERNS),
            ("ray-actor-death", () if teardown else RAY_DEATH_PATTERNS),
            ("log-pattern", self.config.forbidden_patterns),
        )
        for rule, patterns in groups:
            for pattern in patterns:
                if pattern in line:
                    return self._raise(
                        rule, f"training log contains {pattern!r}", now, pattern=pattern, line=line[:2000]
                    )
        return None

    def _observe_progress(self, line: str) -> None:
        if (match := _TRAIN_STEP_RE.search(line)) is not None:
            self.log_step = max(int(match.group(1)), self.log_step or 0)
        if (match := _SAVING_RE.search(line)) is not None:
            self.saving_step = int(match.group(1))
        if (match := _SAVED_RE.search(line)) is not None:
            # TorchSpec saves step S as iter_{S+1} (checkpoint.py:453).
            self.saved_step = max(int(match.group(1)) - 1, self.saved_step or 0)

    def observe_disk(self, free_bytes: int, now: float, *, path: str = "") -> Alert | None:
        if free_bytes < self.config.min_free_bytes:
            return self._raise(
                "disk",
                f"only {free_bytes / GB:.1f} GB free on {path or 'the run filesystem'}, below the "
                f"{self.config.min_free_bytes / GB:.0f} GB reserve",
                now,
                free_bytes=free_bytes,
                min_free_bytes=self.config.min_free_bytes,
                path=path,
            )
        return None

    def observe_gpu(self, foreign: Sequence[str], now: float) -> Alert | None:
        """Feed one external-GPU-load check (empty = clean)."""
        self._gpu_hits = self._gpu_hits + 1 if foreign else 0
        if self._gpu_hits >= self.config.external_gpu_polls:
            return self._raise(
                "external-gpu-load",
                f"foreign GPU load on our GPUs for {self._gpu_hits} consecutive checks: {'; '.join(foreign)}",
                now,
                foreign=list(foreign),
            )
        return None

    def observe_container(self, running: bool, exit_code: int | None, now: float) -> Alert | None:
        if running or exit_code in (0, None):
            return None
        return self._raise(
            "container-exit", f"training container exited with code {exit_code}", now, exit_code=exit_code
        )

    # ---- time-based rules

    def current_rate(self, now: float) -> float | None:
        """Samples/s (steps/s without a global batch size) over the trailing rate window, or ``None``."""
        if not self._points:
            return None
        start = now - self.config.rate_window_s
        if self._points[0][0] > start:
            return None
        base = next(step for when, step in reversed(self._points) if when <= start)
        steps = self._points[-1][1] - base
        return steps * (self.config.global_batch_size or 1) / self.config.rate_window_s

    def check_time(self, now: float) -> Alert | None:
        cfg = self.config
        if self.first_train_time is None:
            if cfg.startup_timeout_s is not None and now - self.start_time >= cfg.startup_timeout_s:
                return self._raise(
                    "startup-timeout",
                    f"no training step logged {now - self.start_time:.0f}s after start",
                    now,
                    waited_s=now - self.start_time,
                )
            return None
        assert self.last_progress_time is not None and self.last_good_time is not None
        if cfg.stall_timeout_s is not None and now - self.last_progress_time >= cfg.stall_timeout_s:
            return self._raise(
                "stall",
                f"no new training step for {now - self.last_progress_time:.0f}s (last step {self.last_step})",
                now,
                last_step=self.last_step,
                idle_s=now - self.last_progress_time,
            )
        if cfg.baseline_samples_per_s is None:
            return None
        threshold = cfg.throughput_fraction * cfg.baseline_samples_per_s
        rate = self.current_rate(now)
        if rate is not None and rate >= threshold:
            self.last_good_time = now
        if now - self.last_good_time >= cfg.throughput_window_s:
            return self._raise(
                "throughput",
                f"throughput {0.0 if rate is None else rate:.2f}/s stayed below {threshold:.2f}/s "
                f"({cfg.throughput_fraction:.0%} of the baseline {cfg.baseline_samples_per_s:.2f}/s) "
                f"for {now - self.last_good_time:.0f}s",
                now,
                rate=rate,
                threshold=threshold,
                baseline=cfg.baseline_samples_per_s,
                below_for_s=now - self.last_good_time,
            )
        return None

    def summary(self) -> dict[str, Any]:
        return {
            "train_records": self.train_records,
            "last_step": self.last_step,
            "skipped_total": self.skipped_total,
            "max_skip_streak": self.max_skip_streak,
            "saved_step": self.saved_step,
            "alerts": [alert.to_dict() for alert in self.alerts],
        }


# --------------------------------------------------------------------------- file tailing


class FileTail:
    """Complete lines appended to a file since the last read (a partial last line waits; a truncated file restarts)."""

    def __init__(self, path: str | os.PathLike[str], *, from_end: bool = False) -> None:
        self.path = Path(path)
        self._offset = self.path.stat().st_size if from_end and self.path.is_file() else 0
        self._pending = b""

    def read_lines(self) -> list[str]:
        try:
            size = self.path.stat().st_size
        except FileNotFoundError:
            return []
        if size < self._offset:
            self._offset, self._pending = 0, b""
        if size == self._offset:
            return []
        with self.path.open("rb") as handle:
            handle.seek(self._offset)
            data = handle.read(size - self._offset)
        self._offset += len(data)
        chunks = (self._pending + data).split(b"\n")
        self._pending = chunks.pop()
        return [chunk.decode("utf-8", errors="replace").rstrip("\r") for chunk in chunks]


# --------------------------------------------------------------------------- alert file


def write_alert(
    alert_path: str | os.PathLike[str],
    alert: Alert,
    *,
    action: str,
    context: Mapping[str, Any] | None = None,
    checkpoints_root: str | os.PathLike[str] | None = None,
) -> Path:
    """Write ``ALERT.json`` atomically and append the same record to ``alerts.jsonl`` beside it."""
    path = Path(alert_path)
    usable: dict[str, Any] | None = None
    if checkpoints_root is not None:
        latest = checkpoints.latest_complete_checkpoint(checkpoints_root)
        usable = None if latest is None else latest.to_dict()
    record = {
        "schema": "qsd_alert_v1",
        "detected_at_utc": datetime.fromtimestamp(alert.time or time.time(), UTC).isoformat(),
        **alert.to_dict(),
        "action": action,
        "last_complete_checkpoint": usable,
        "context": dict(context or {}),
        "next_step": (
            "Training was stopped by the watchdog. Inspect the evidence, then either resume from the last "
            "complete checkpoint (same stage) or report to the user; delete ALERT.json only after deciding."
        ),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)
    with (path.parent / "alerts.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")
    return path


def read_alert(alert_path: str | os.PathLike[str]) -> dict[str, Any] | None:
    """The unacknowledged alert at ``alert_path``, if any (launchers refuse to start while one exists)."""
    path = Path(alert_path)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else {"raw": payload}


def alert_path_for(run_root: str | os.PathLike[str], method: str) -> Path:
    """``RUN_ROOT/{method}/ALERT.json``."""
    return Path(run_root) / method / "ALERT.json"


# --------------------------------------------------------------------------- loop driver


@dataclass(frozen=True)
class WatchdogOutcome:
    """How a watchdog loop ended."""

    status: Literal["finished", "alert", "interrupted"]
    alert: Alert | None = None
    container_exit_code: int | None = None
    alert_path: Path | None = None
    action: str = ""
    summary: Mapping[str, Any] = field(default_factory=dict)

    @property
    def exit_code(self) -> int:
        """0 when training finished cleanly, 2 on an alert, 1 when interrupted."""
        return {"finished": 0, "alert": 2, "interrupted": 1}[self.status]


ContainerProbe = Callable[[], tuple[bool, int | None]]
StopAction = Callable[[Alert], str]
GpuProbe = Callable[[], Sequence[str]]
#: Called once per new complete checkpoint of the running attempt (retention).
CheckpointHook = Callable[[checkpoints.CheckpointStatus], None]
#: Called on every poll with the watchdog state (e.g. a VRAM sampler).
PollHook = Callable[["WatchdogState"], None]


def default_disk_free(path: Path) -> int:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return int(shutil.disk_usage(probe).free)


class WatchdogLoop:
    """Poll a running stage until it finishes or an alert trips (see the module docstring)."""

    def __init__(
        self,
        config: WatchdogConfig,
        *,
        metrics_path: str | os.PathLike[str],
        alert_path: str | os.PathLike[str],
        log_path: str | os.PathLike[str] | None = None,
        disk_path: str | os.PathLike[str] | None = None,
        container_probe: ContainerProbe | None = None,
        stop_action: StopAction | None = None,
        gpu_probe: GpuProbe | None = None,
        disk_free: Callable[[Path], int] = default_disk_free,
        checkpoints_root: str | os.PathLike[str] | None = None,
        context: Mapping[str, Any] | None = None,
        clock: Callable[[], float] = time.time,
        sleep: Callable[[float], None] = time.sleep,
        poll_interval_s: float = 30.0,
        metrics_from_start: bool = False,
        on_checkpoint: CheckpointHook | None = None,
        on_poll: PollHook | None = None,
    ) -> None:
        """See the class docstring.

        :param on_poll: Called on every poll; its failures are recorded, never raised.
        """
        self.config = config
        self.clock = clock
        self.sleep = sleep
        self.poll_interval_s = poll_interval_s
        self.state = WatchdogState(config, start_time=clock())
        # Records already in the file belong to an earlier attempt; only new ones are judged.
        self.metrics = FileTail(metrics_path, from_end=not metrics_from_start)
        self.log = None if log_path is None else FileTail(log_path)
        self.alert_path = Path(alert_path)
        self.disk_path = None if disk_path is None else Path(disk_path)
        self.container_probe = container_probe
        self.stop_action = stop_action
        self.gpu_probe = gpu_probe
        self.disk_free = disk_free
        self.checkpoints_root = checkpoints_root
        self.context = dict(context or {})
        self.container_exit_code: int | None = None
        self._probe_failures = 0
        self.on_checkpoint = on_checkpoint
        self.on_poll = on_poll
        self.hook_errors: list[str] = []
        # Checkpoints that existed before this attempt (or attach) are not "new".
        self._seen_tracker = self._tracker()
        self._deferred: tuple[Alert, float] | None = None
        if gpu_probe is None:
            logger.info("watchdog: external GPU load check disabled (no probe given)")

    def _tracker(self) -> int | None:
        if self.checkpoints_root is None:
            return None
        try:
            return checkpoints.read_tracker(self.checkpoints_root)
        except (OSError, ValueError):
            return None

    def _check_new_checkpoint(self) -> None:
        """Hand every newly tracked, complete checkpoint to ``on_checkpoint`` (its failures never stop training)."""
        if self.on_checkpoint is None or self.checkpoints_root is None:
            return
        tracker = self._tracker()
        if tracker is None or tracker == self._seen_tracker:
            return
        path = Path(self.checkpoints_root) / checkpoints.iteration_dir_name(tracker)
        try:
            status = checkpoints.inspect_checkpoint(path)
        except (OSError, ValueError) as error:
            logger.warning("watchdog: cannot inspect new checkpoint %s: %s", path, error)
            return
        if not status.complete:
            return  # meta.json is rewritten right after the save; look again at the next poll
        self._seen_tracker = tracker
        try:
            self.on_checkpoint(status)
        except Exception as error:  # noqa: BLE001 - housekeeping must never stop a healthy run
            message = f"checkpoint hook failed for {path.name}: {type(error).__name__}: {error}"
            logger.warning("watchdog: %s", message)
            self.hook_errors.append(message)

    def _run_on_poll(self) -> None:
        if self.on_poll is None:
            return
        try:
            self.on_poll(self.state)
        except Exception as error:  # noqa: BLE001 - a hook must never stop a healthy run
            message = f"poll hook failed: {type(error).__name__}: {error}"
            logger.warning("watchdog: %s", message)
            self.hook_errors.append(message)

    def _drain(self, now: float) -> Alert | None:
        alert = None
        for line in self.metrics.read_lines():
            record = parse_metrics_line(line)
            if record is not None:
                alert = alert or self.state.observe_metric(record, now)
        if self.log is not None:
            for line in self.log.read_lines():
                alert = alert or self.state.observe_log_line(line, now)
        return alert

    def _probe_container(self) -> tuple[bool, int | None]:
        """``(running, exit_code)``; a transient probe failure reads as still running so a healthy run is not cut short."""
        if self.container_probe is None:
            return True, None
        try:
            state = self.container_probe()
        except Exception as error:  # noqa: BLE001 - a busy Docker daemon must not end the watch of a healthy run
            self._probe_failures += 1
            if self._probe_failures >= CONTAINER_PROBE_MAX_FAILURES:
                raise
            logger.warning(
                "watchdog: container probe failed (%d/%d in a row), treating it as running: %s",
                self._probe_failures,
                CONTAINER_PROBE_MAX_FAILURES,
                error,
            )
            return True, None
        self._probe_failures = 0
        return state

    def poll_once(self) -> Alert | Literal["finished"] | None:
        """One round of checks; the first alert wins."""
        now = self.clock()
        running, exit_code = self._probe_container()
        alert = self._drain(now)
        self._check_new_checkpoint()
        self._run_on_poll()
        if alert is None and self.disk_path is not None:
            alert = self.state.observe_disk(self.disk_free(self.disk_path), now, path=str(self.disk_path))
        if alert is None and self.gpu_probe is not None and running:
            try:
                foreign = list(self.gpu_probe())
            except Exception as error:  # noqa: BLE001 - a failing probe must not mask training alerts
                logger.warning("watchdog: external GPU load check failed: %s", error)
                foreign = []
            alert = self.state.observe_gpu(foreign, now)
        if alert is None and not running:
            self.container_exit_code = exit_code
            alert = self.state.observe_container(running, exit_code, now)
            if alert is None:
                return "finished"
        if alert is None:
            alert = self.state.check_time(now)
        return alert

    def trip(self, alert: Alert) -> WatchdogOutcome:
        """Stop training (via the injected action), write ALERT.json and build the outcome."""
        action = "no stop action configured"
        if self.stop_action is not None:
            try:
                action = self.stop_action(alert)
            except Exception as error:  # noqa: BLE001 - the alert must be written even if stopping failed
                action = f"stopping the training container FAILED: {error}"
        path = write_alert(
            self.alert_path, alert, action=action, context=self.context, checkpoints_root=self.checkpoints_root
        )
        logger.error("watchdog: %s (%s); %s; wrote %s", alert.rule, alert.message, action, path)
        return WatchdogOutcome(
            status="alert",
            alert=alert,
            container_exit_code=self.container_exit_code,
            alert_path=path,
            action=action,
            summary=self.summary(),
        )

    def summary(self) -> dict[str, Any]:
        summary = self.state.summary()
        if self.hook_errors:
            summary["checkpoint_hook_errors"] = list(self.hook_errors)
        return summary

    def _defer(self, alert: Alert, now: float) -> bool:
        """Hold a speed/environment alert while a due checkpoint save is still running (bounded)."""
        pending = self.state.save_pending
        if alert.rule not in DEFERRABLE_RULES or pending is None or self.state.config.save_grace_s <= 0:
            return False
        self._deferred = (alert, now)
        self.state.suppressed.add(alert.rule)
        logger.warning(
            "watchdog: %s (%s); waiting up to %.0fs for the save of step %s before stopping (a stop during the "
            "pre-save eval or the save loses every step since the previous checkpoint)",
            alert.rule,
            alert.message,
            self.state.config.save_grace_s,
            pending,
        )
        return True

    def _deferred_due(self, now: float) -> Alert | None:
        if self._deferred is None:
            return None
        alert, since = self._deferred
        waited = now - since
        if self.state.save_pending is None or waited >= self.state.config.save_grace_s:
            evidence = {**alert.evidence, "deferred_for_save_s": round(waited, 1), "saved_step": self.state.saved_step}
            return dataclasses.replace(alert, evidence=evidence)
        return None

    def run(self, stop_event: threading.Event | None = None) -> WatchdogOutcome:
        """Poll every ``poll_interval_s`` until training finishes, an alert trips, or ``stop_event`` is set."""
        while True:
            result = self.poll_once()
            if result == "finished":
                if self._deferred is not None and not self.state.completed:
                    return self.trip(self._deferred_due(self.clock()) or self._deferred[0])
                summary = self.summary()
                if self._deferred is not None:
                    # A speed or environment alert held for a save is a note once training completed.
                    held = self._deferred[0]
                    logger.warning(
                        "watchdog: %s (%s) was held, but training completed; no alert", held.rule, held.message
                    )
                    summary["dropped_alert"] = held.to_dict()
                return WatchdogOutcome(status="finished", container_exit_code=self.container_exit_code, summary=summary)
            if isinstance(result, Alert) and not (self._deferred is None and self._defer(result, self.clock())):
                return self.trip(result)
            due = self._deferred_due(self.clock())
            if due is not None:
                return self.trip(due)
            if stop_event is not None and stop_event.wait(self.poll_interval_s):
                return WatchdogOutcome(status="interrupted", summary=self.summary())
            if stop_event is None:
                self.sleep(self.poll_interval_s)


# --------------------------------------------------------------------------- docker-backed probes


def docker_container_probe(container: str, *, runner: CommandRunner = run_command) -> ContainerProbe:
    """``(running, exit_code)`` of ``container``; a vanished container reads as exited with code -1."""

    def probe() -> tuple[bool, int | None]:
        state = inspect_container(container, runner=runner)
        if state is None:
            return False, -1
        return state.running, None if state.running else state.exit_code

    return probe


def docker_gpu_probe(
    identity: RunIdentity, gpus: Sequence[int] | None, *, runner: CommandRunner = run_command
) -> GpuProbe:
    """Foreign GPU load on ``gpus`` via :func:`docker_ops.check_external_gpu_load` (never kills anything)."""

    def probe() -> list[str]:
        report = check_external_gpu_load(identity, gpus=gpus, runner=runner)
        return [] if report.ok else [report.summary()]

    return probe


def _parse_gpus(text: str | None) -> list[int] | None:
    if not text:
        return None
    return [int(item) for item in text.split(",") if item.strip()]


def main(argv: Iterable[str] | None = None) -> int:
    """Watch a running stage from a separate process; exits 0 when training finished, 2 on an alert."""
    parser = argparse.ArgumentParser(description="Watchdog for a DFlash-family TorchSpec training stage.")
    parser.add_argument("--stage-dir", type=Path, required=True, help="RUN_ROOT/{method}/lineages/<id>/stages/main")
    parser.add_argument("--run-root", type=Path, required=True, help="training.output_dir (ALERT.json goes under it)")
    parser.add_argument("--method", required=True, choices=("dspark", "dflash2"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--user", default=None)
    parser.add_argument(
        "--log-path", type=Path, default=None, help="tee'd container log (default: newest logs/train-*.log)"
    )
    parser.add_argument("--gpus", default=None, help="comma-separated GPU indices for the external-load check")
    parser.add_argument("--baseline-samples-per-s", type=float, default=None)
    parser.add_argument("--global-batch-size", type=int, default=None)
    parser.add_argument("--max-consecutive-skipped", type=int, default=3)
    parser.add_argument("--min-free-gb", type=float, default=DISK_RESERVE_BYTES / GB)
    parser.add_argument("--stall-timeout-s", type=float, default=1800.0)
    parser.add_argument("--startup-timeout-s", type=float, default=3600.0)
    parser.add_argument("--save-interval", type=int, default=None, help="training.save_interval of the stage")
    parser.add_argument("--num-train-steps", type=int, default=None, help="training.num_train_steps of the stage")
    parser.add_argument("--poll-interval-s", type=float, default=30.0)
    parser.add_argument("--no-stop", action="store_true", help="write ALERT.json but leave the container running")
    args = parser.parse_args(None if argv is None else list(argv))

    from quark.experimental.speculative_decoding.dflash_family import docker_ops, training

    identity = RunIdentity(user=args.user or docker_ops.current_user(), method=args.method, run_id=args.run_id)
    container = identity.container_name("train")
    stage = args.stage_dir.resolve()
    log_path = args.log_path or training.latest_train_log(stage)
    config = WatchdogConfig(
        max_consecutive_skipped=args.max_consecutive_skipped,
        baseline_samples_per_s=args.baseline_samples_per_s,
        global_batch_size=args.global_batch_size,
        min_free_bytes=int(args.min_free_gb * GB),
        stall_timeout_s=args.stall_timeout_s,
        startup_timeout_s=args.startup_timeout_s,
        save_interval=args.save_interval,
        num_train_steps=args.num_train_steps,
    )

    def stop(alert: Alert) -> str:
        if args.no_stop:
            return "container left running (--no-stop)"
        return training.stop_train_container(container, identity, reason=alert.rule)

    loop = WatchdogLoop(
        config,
        metrics_path=stage / "metrics.jsonl",
        alert_path=alert_path_for(args.run_root.resolve(), args.method),
        log_path=log_path,
        disk_path=args.run_root,
        container_probe=docker_container_probe(container),
        stop_action=stop,
        gpu_probe=None if args.gpus is None else docker_gpu_probe(identity, _parse_gpus(args.gpus)),
        checkpoints_root=stage / "train" / "checkpoints",
        context={"method": args.method, "run_id": args.run_id, "container": container, "stage_dir": str(stage)},
        poll_interval_s=args.poll_interval_s,
    )
    outcome = loop.run()
    print(json.dumps({"status": outcome.status, "alert": None if outcome.alert is None else outcome.alert.to_dict()}))
    return outcome.exit_code


if __name__ == "__main__":
    sys.exit(main())
