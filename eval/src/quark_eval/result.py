# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Uniform output — the backend-neutral QuarkResult (schema id quark-eval/v1).

A single output file holds one or more backend runs under ``runs`` (always a list), one
per workload, named by the workload's ``id``. Each backend keeps its own results/provenance;
``extensions`` carries backend-specific extras keyed by short backend id;
``raw_backend_output_ref`` is a uniform (optional) pointer to the untouched native output.
The broker never compares across backends.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_serializer

from .config import API_VERSION, RESULT_FILE
from .envs import _StrEnum
from .errors import BackendRunError
from .pins import Layer, Pin


class Metric(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    value: float
    filter: str | None = None
    stderr: float | None = None
    higher_is_better: bool | None = None


class TaskResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: str
    request_type: str | None = None
    n_shot: int | None = None
    n_samples: dict[str, int] = Field(default_factory=dict)
    metrics: list[Metric] = Field(default_factory=list)


class RunStatus(_StrEnum):
    """How a workload's run ended: a closed set, so a status a backend makes up (``error``,
    ``skipped``) is refused instead of being read as one of these."""

    COMPLETED = "completed"
    """The backend ran and reported its scores."""
    FAILED = "failed"
    """The backend, its setup or the model failed: no score, ``error`` says why. Exit code 3."""
    INTERRUPTED = "interrupted"
    """The server the run used was lost (``ServerRuntime.lost``): no score, whatever the backend
    said; infrastructure, not the model, so rerun it. Exit code 4."""


class BackendRun(BaseModel):
    """The result of ONE backend within a (possibly multi-backend) evaluation."""

    model_config = ConfigDict(extra="forbid")
    id: str | None = None  # the workload's id, set by the orchestrator
    backend: dict[str, Any]  # {name, version, argv_sha256}; the orchestrator sets argv_sha256
    status: RunStatus
    """``completed`` or ``failed`` as the backend says; ``interrupted`` when the server it ran
    against was lost (``ServerRuntime.lost``): then it reports no score, whatever the backend said,
    with the reason in ``error`` and the server in ``provenance``. Any other value is refused."""
    error: str | None = None
    results: list[TaskResult] = Field(default_factory=list)
    provenance: dict[str, Any] = Field(default_factory=dict)
    extensions: dict[str, dict[str, Any]] = Field(default_factory=dict)
    raw_backend_output_ref: str | None = None
    observed_pins: dict[Layer, Pin] = Field(default_factory=dict, exclude=True)
    """What the run observed about the layers its backend declared (a value for a ``ref`` or
    ``digest`` only the run knows, per-task digests, a weaker kind than declared with the reason):
    the core merges it into ``provenance.pins`` (``PinTable.merged``), and it is not part of the
    result file."""
    reused_from: dict[str, Any] | None = None
    """Set when the workload finished in an earlier run in the same ``output_dir`` and was not run
    again: that run's record and when it finished (``quark_eval.resume``)."""

    @field_serializer("status")
    def _status_value(self, status: RunStatus) -> str:
        return RunStatus(status).value  # the plain value in the file; an assignment may have set a str


class QuarkResult(BaseModel):
    """The backend-neutral result. ``runs`` is always a list, invariant to backend count."""

    model_config = ConfigDict(extra="forbid")
    api_version: str = API_VERSION
    config: dict[str, Any] = Field(default_factory=dict)
    model: dict[str, Any] = Field(default_factory=dict)
    provenance: dict[str, Any] = Field(default_factory=dict)
    """Which run it was (``run_id``), when it ran (``timing``) and what it ran on (``machine``);
    what each backend ran from, and when, is in its run's."""
    runs: list[BackendRun] = Field(default_factory=list)

    FILE: ClassVar[str] = RESULT_FILE
    """Named ``quark_eval_result`` (not ``quark_result``) to avoid ambiguity with the separate
    Quark quantization project."""
    _path: Path | None = PrivateAttr(default=None)

    def write(self, output_dir: Path) -> Path:
        """Serialize to ``<output_dir>/quark_eval_result.yaml`` and return the path."""
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / self.FILE
        path.write_text(
            yaml.safe_dump(self.model_dump(exclude_none=False), sort_keys=False, width=100), encoding="utf-8"
        )
        self._path = path
        return path

    @classmethod
    def load(cls, path: str | Path) -> QuarkResult:
        """A result file a run wrote."""
        result = cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
        result._path = Path(path)
        return result

    @property
    def path(self) -> Path | None:
        """The result file this result was written to or read from."""
        return self._path

    @property
    def snapshot_path(self) -> Path | None:
        """The effective config of the run that made it (``config.eval_request_ref``), when it
        was made by a run; also for a result read back from its file."""
        ref = self.config.get("eval_request_ref")
        return Path(ref) if ref else None

    def run(self, id: str) -> BackendRun:
        """The run of the workload with this ``id``."""
        for run in self.runs:
            if run.id == id:
                return run
        raise KeyError(f"no run {id!r}; runs: {[run.id for run in self.runs]}")

    def metric(self, id: str, task: str, name: str, filter: str | None = None) -> float:
        """One value: metric ``name`` of ``task`` in the run of workload ``id``. ``filter`` picks
        among values the backend reports under several filters (lm-eval's ``strict-match``,
        ``flexible-extract``); without it, the metric must have one."""
        results = [r for r in self.run(id).results if r.task == task]
        if not results:
            raise KeyError(f"run {id!r} has no task {task!r}")
        found = [m for r in results for m in r.metrics if m.name == name and (filter is None or m.filter == filter)]
        if len(found) == 1:
            return found[0].value
        if not found:
            raise KeyError(
                f"run {id!r}, task {task!r} has no metric {name!r}" + (f" with filter {filter!r}" if filter else "")
            )
        raise KeyError(
            f"run {id!r}, task {task!r} has metric {name!r} under filters {[m.filter for m in found]}; pass one"
        )

    @property
    def failed(self) -> list[BackendRun]:
        """The runs whose status is ``failed`` (a result of the model, the backend or its setup)."""
        return [run for run in self.runs if run.status == RunStatus.FAILED]

    @property
    def interrupted(self) -> list[BackendRun]:
        """The runs to rerun, because infrastructure and not the model ended them.

        Returns:
            The runs whose status is ``interrupted``: the loss of their server ended them.
        """
        return [run for run in self.runs if run.status == RunStatus.INTERRUPTED]

    def raise_for_failures(self) -> None:
        """Raise ``BackendRunError`` naming every failed and every interrupted run, if any."""
        if self.failed or self.interrupted:
            raise BackendRunError(self.failed + self.interrupted)

    def records(self) -> list[dict[str, Any]]:
        """One row per metric, flat enough for ``pandas.DataFrame(result.records())``."""
        return [
            {
                "run": run.id,
                "backend": run.backend.get("name"),
                "task": task.task,
                "metric": metric.name,
                "filter": metric.filter,
                "value": metric.value,
                "stderr": metric.stderr,
            }
            for run in self.runs
            for task in run.results
            for metric in task.metrics
        ]
