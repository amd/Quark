# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""EvalScope backend — drives the upstream ``evalscope eval`` CLI against a served endpoint.

The workload's service (``engine.type: api``) is an OpenAI-compatible server the user already
runs. All of a workload's tasks run in one ``evalscope eval``, exactly as a hand-written run
would::

    python -m evalscope.cli.cli eval --model <id> --eval-type openai_api --api-url <url> \\
        --api-key <key or EMPTY> --datasets <task> [<task> ...] --work-dir <workdir>/runs ...

EvalScope owns the prompt, sampling, answer extraction and scoring; the broker only builds
the command and lifts the scores out of ``reports/<model>/<dataset>.json``.

``args`` use EvalScope's own flag names (``eval-batch-size``, ``generation-config``,
``dataset-args``, ``limit`` …) and each is passed to the flag of the same name; a key that
is not one of them is rejected rather than dropped. Dict-valued flags go over as JSON.
Nothing is defaulted on the user's behalf, so an unset knob falls back to EvalScope's own
default — the same as a hand-written run.
"""

from __future__ import annotations

import glob
import json
import shutil
import sys
from pathlib import Path
from typing import Any, ClassVar

import yaml
from pydantic import Field, field_validator

from ...backend import BackendAdapter, BackendArgs, BackendInfo, Capabilities, Invocation, Phase
from ...command import Command
from ...config import EvalRequest, ServiceConfig, Workload
from ...endpoint import Endpoint, ServedEndpoint
from ...extensions import ExtensionManifest
from ...pins import Layer, Pin
from ...result import BackendRun, Metric, TaskResult

_EVALSCOPE_MODULE = "evalscope.cli.cli"

# Under the workdir, EvalScope's output dir goes here (see build_invocation).
_RUNS = "runs"

_SET_BY_QUARK = "is set by quark-eval from {}."


class EvalScopeArgs(BackendArgs):
    """``evalscope eval`` options quark-eval passes, as declared in ``evalscope/arguments.py`` of
    the pinned release: each key is the long flag without ``--`` (``eval-batch-size``)."""

    refused: ClassVar[dict[str, str]] = {
        "model": _SET_BY_QUARK.format("services.<name>.engine.id"),
        "model-id": _SET_BY_QUARK.format("services.<name>.engine.id"),
        "eval-type": "is fixed to openai_api: quark-eval runs against a served endpoint.",
        "api-url": _SET_BY_QUARK.format("services.<name>.engine.url"),
        "api-key": _SET_BY_QUARK.format("services.<name>.engine.api_key"),
        "datasets": _SET_BY_QUARK.format("workloads[].tasks"),
        "work-dir": "is set by quark-eval: results go under output_dir.",
        "no-timestamp": "is not allowed: quark-eval reads the report from the <timestamp>/ directory.",
        "eval-backend": "is fixed to EvalScope's Native backend, whose reports quark-eval reads.",
        "eval-config": "configures EvalScope's other eval backends, which quark-eval does not run.",
    }
    abbreviations: ClassVar[bool] = True  # argparse

    eval_batch_size: int | None = Field(None, alias="eval-batch-size")
    """Number of requests in flight."""
    generation_config: dict[str, Any] | None = Field(None, alias="generation-config")
    """Sampling settings sent with every request, as JSON. Keep one key: an empty one makes EvalScope greedy."""
    dataset_hub: str | None = Field(None, alias="dataset-hub")
    """Where datasets come from: modelscope (EvalScope's default) or huggingface."""
    dataset_args: dict[str, Any] | None = Field(None, alias="dataset-args")
    """Per-dataset settings in EvalScope's shape: {dataset: {...}}."""
    limit: int | float | None = None
    """Maximum samples per subset; a value below 1 is a fraction."""
    repeats: int | None = None
    """Times each sample runs."""
    seed: int | None = None
    """Seed of EvalScope's own random number generators; use generation-config.seed per request."""
    ignore_errors: bool | None = Field(None, alias="ignore-errors")
    """Drop samples that fail instead of stopping the run."""
    rerun_review: bool | None = Field(None, alias="rerun-review")
    """Re-score the cached predictions."""
    debug: bool | None = None
    """EvalScope's debug mode."""
    use_cache: str | None = Field(None, alias="use-cache")
    """An earlier run's runs/<timestamp> directory, relative to the work directory; reuses its predictions."""

    @field_validator("use_cache")
    @classmethod
    def _use_cache_is_a_path(cls, value: str | None) -> str | None:
        if value is not None and not value:
            raise ValueError("must be the path of an earlier run's <timestamp>/ directory.")
        return value


def _cache_dir(args: EvalScopeArgs, workdir: Path) -> Path | None:
    """The earlier run directory ``use-cache`` resumes, made absolute so the report can be
    found again after the run. A relative path is relative to the backend's work directory,
    like the other relative paths in ``args``."""
    return (workdir / Path(args.use_cache).expanduser()).resolve() if args.use_cache else None


def _check_tasks(tasks: list[str]) -> None:
    if not tasks:
        raise ValueError("evalscope needs at least one task (an `evalscope eval --datasets` name).")
    for task in tasks:
        if not task or "/" in task or task.startswith("."):
            # A path would work as a --datasets entry (EvalScope reads it as a local dataset),
            # but parse_output finds each task's report by the task's name.
            raise ValueError(
                f"evalscope task {task!r} is not a dataset name, and quark-eval finds each task's report by "
                f"its name. For data of your own, name the benchmark (e.g. general_qa) as the task and set "
                f"args.dataset-args: {{<task>: {{local_path: <dir>}}}}."
            )


def _warn(msg: str) -> None:
    print(f"{Command.name}: warning: {msg}", file=sys.stderr)


class EvalScopeBackend(BackendAdapter):
    name = "evalscope"
    layers = frozenset({Layer.BENCHMARK})
    lock = Path(__file__).parent
    args_model = EvalScopeArgs
    info = BackendInfo(
        summary="EvalScope: LLM benchmarks (GSM8K, MMLU-Pro, GPQA, ...) scored against a served endpoint.",
        homepage="https://github.com/modelscope/evalscope",
        docs="https://evalscope.readthedocs.io",
        license="Apache-2.0",
        package="evalscope",
        command="evalscope eval (python -m evalscope.cli.cli eval)",
        notes=(
            "Uses your running server (--eval-type openai_api); quark-eval launches nothing.",
            "tasks are evalscope --datasets names; all of a workload's tasks run in one evalscope eval.",
            "An empty generation-config makes EvalScope greedy (temperature 0.0); set at least one key to avoid it.",
        ),
    )

    def pins(self, request: EvalRequest, wl: Workload) -> dict[Layer, Pin]:
        hub = EvalScopeArgs.parse(wl).dataset_hub or "modelscope"
        return {
            Layer.BENCHMARK: Pin.unpinned(
                f"datasets are downloaded from {hub} when the run starts; no revision is set", hub=hub
            )
        }

    def capabilities(self) -> Capabilities:
        return Capabilities(needs_url=True)

    def check(self, wl: Workload, svc: ServiceConfig | None) -> None:
        _check_tasks(wl.tasks)
        super().check(wl, svc)

    def build_invocation(self, request: EvalRequest, wl: Workload, workdir: Path) -> Invocation:
        argv = self._argv(request, wl, workdir)
        output_glob = f"{_RUNS}/*/reports/*/*.json"
        return Invocation(
            phases=[Phase(argv=argv, output_glob=output_glob, takes_extra_args=True)],
            cwd=workdir,
            output_glob=output_glob,
        )

    def _argv(self, request: EvalRequest, wl: Workload, workdir: Path) -> list[str]:
        """The ``evalscope eval`` command line, after checking the service and tasks."""
        served = request.endpoint_for(wl)
        if not isinstance(served, ServedEndpoint):
            raise ValueError("evalscope needs a served endpoint: set services.<name>.engine.url.")
        if not served.model:
            raise ValueError("evalscope needs the served model name: set services.<name>.engine.id.")
        if served.source:
            raise ValueError(
                f"evalscope runs against a served endpoint (--eval-type openai_api) and does not use "
                f"source={served.source!r}; remove services.<name>.engine.source / --model-source."
            )
        _check_tasks(wl.tasks)
        args = EvalScopeArgs.parse(wl)
        cache = _cache_dir(args, workdir)
        if cache is not None:
            args = args.model_copy(update={"use_cache": str(cache)})

        py = str(self.native_env().python)
        # Same default as the evalscope CLI.
        key_args = ["--api-key", served.api_key or "EMPTY"]

        # One run for all tasks: EvalScope checks every dataset before evaluating any (a
        # misspelled task fails at once) and runs them one after another in one process.
        # EvalScope reads a dataset name that exists as a path in its cwd as a local dataset, so
        # its work dir sits under runs/: `workdir` itself never holds a dir named like a dataset.
        return [
            py,
            "-m",
            _EVALSCOPE_MODULE,
            "eval",
            "--model",
            served.model,
            "--eval-type",
            "openai_api",
            "--api-url",
            served.url,
            *key_args,
            "--datasets",
            *wl.tasks,
            "--work-dir",
            str((workdir / _RUNS).resolve()),
            *args.flags(),
        ]

    def register_extensions(self, manifest: ExtensionManifest, inv: Invocation) -> Invocation:
        """No-op for now: ``quark_ext`` is not wired into EvalScope yet."""
        return inv

    def parse_output(self, request: EvalRequest, wl: Workload, run_dir: Path) -> BackendRun:
        results: list[TaskResult] = []
        per_task: dict[str, dict[str, Any]] = {}
        raw_refs: list[str] = []
        errors: list[str] = []
        version: str | None = None
        cache = _cache_dir(EvalScopeArgs.parse(wl), run_dir)
        for task in wl.tasks:
            if cache is not None:
                # A resumed run is written back into the cached dir, not a new <timestamp>/.
                where = cache
                found = glob.glob(str(cache / "reports" / "*" / f"{task}.json"))
            else:
                # EvalScope nests each run in a <timestamp>/ dir; the newest is this run's.
                where = run_dir / _RUNS
                found = glob.glob(str(where / "*" / "reports" / "*" / f"{task}.json"))
            # A task without a usable report is recorded and skipped, so the tasks that did
            # finish are still returned together with the error.
            if not found:
                errors.append(f"no evalscope report for {task!r} under {where}")
                continue
            report_path, error = _pick_report(found, request.endpoint_for(wl))
            if report_path is None:
                errors.append(f"{error} for {task!r}")
                continue
            try:
                report = json.loads(report_path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                errors.append(f"cannot read evalscope report {report_path}: {exc}")
                continue
            metrics = report.get("metrics") or []
            if not metrics:
                errors.append(f"evalscope report {report_path} has no metrics")
                continue
            out_dir = report_path.parents[2]  # <work_dir>/<timestamp>
            version = version or _version(out_dir)
            primary = _primary(report)
            ordered = metrics if primary is None else [primary] + [m for m in metrics if m is not primary]
            n_effective = (
                int((report.get("execution_summary") or {}).get("succeeded") or 0)
                if primary is None
                else int(primary.get("num") or 0)
            )
            results.append(
                TaskResult(
                    task=task,
                    request_type="generate_until",
                    n_samples={"effective": n_effective},
                    metrics=[_metric(m, metrics) for m in ordered],
                )
            )
            samples = sorted(glob.glob(str(out_dir / "reviews" / report_path.parent.name / f"{task}_*.jsonl")))
            summary = report.get("execution_summary") or {}
            if summary.get("incomplete"):
                _warn(
                    f"evalscope reports an incomplete run for {task!r} ({summary}); the score covers only "
                    "the samples that succeeded."
                )
            per_task[task] = {
                "primary_metric": None if primary is None else _metric_key(primary, metrics),
                "primary_metric_unavailable_reason": report.get("primary_metric_unavailable_reason")
                if primary is None
                else None,
                "aggregations": {
                    _metric_key(m, metrics): (m.get("identity") or {}).get("aggregation") for m in metrics
                },
                "samples": samples,
                "categories": {} if primary is None else _categories(primary),
                "execution_summary": summary,
                "incomplete": bool(summary.get("incomplete")),
                "perf_summary": (report.get("perf_metrics") or {}).get("summary"),
                "native_output_dir": str(out_dir),
            }
            raw_dir = run_dir / "_raw"
            raw_dir.mkdir(exist_ok=True)
            raw_copy = raw_dir / f"{task}.json"
            shutil.copy2(report_path, raw_copy)
            raw_refs.append(str(raw_copy))

        raw_ref = None
        if raw_refs:
            # One task: its report. Several: the folder holding every task's copy, as bfcl does.
            raw_ref = raw_refs[0] if len(wl.tasks) == 1 else str(run_dir / "_raw")
        return BackendRun(
            backend={"name": self.name, "version": version or "?"},
            status="failed" if errors else "completed",
            error="; ".join(errors) or None,
            results=results,
            extensions={"evalscope": per_task},
            raw_backend_output_ref=raw_ref,
        )


def _task_config(out_dir: Path) -> dict[str, Any]:
    """The ``configs/task_config.yaml`` EvalScope writes into a run's <timestamp>/ dir; a
    resumed run writes its own over it. Empty when it cannot be read."""
    try:
        config = yaml.safe_load((out_dir / "configs" / "task_config.yaml").read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return config if isinstance(config, dict) else {}


def _version(out_dir: Path) -> str | None:
    value = _task_config(out_dir).get("evalscope_version")
    return str(value) if value else None


def _pick_report(found: list[str], endpoint: Endpoint | None) -> tuple[Path | None, str]:
    """The report of the newest <timestamp>/ dir. One timestamp (a resumed ``use-cache`` run)
    can hold reports of several models, each under the name EvalScope gave its model
    (``Qwen3-0.6B`` for ``Qwen/Qwen3-0.6B``). That name is read from the dir's task config,
    which this run wrote, rather than derived here; anything not unique is an error rather
    than a guess."""
    newest = max(Path(p).parents[2].name for p in found)
    latest = [Path(p) for p in found if Path(p).parents[2].name == newest]
    if len(latest) > 1:
        config = _task_config(latest[0].parents[2])
        if config.get("model") == getattr(endpoint, "model", None):
            latest = [p for p in latest if p.parent.name == config.get("model_id")]
        if len(latest) != 1:
            return None, f"cannot tell which of the models' reports in {newest}/ is this run's"
    return latest[0], ""


def _primary(report: dict[str, Any]) -> dict[str, Any] | None:
    """The metric EvalScope itself marks as primary. ``None`` when it says there is none
    (``primary_metric_unavailable_reason``): no other metric is promoted in its place. A
    report that names nothing at all (older EvalScope) falls back to its first metric."""
    metrics: list[dict[str, Any]] = report["metrics"]
    wanted = report.get("primary_metric_identity")
    if wanted is None and report.get("primary_metric_unavailable_reason"):
        return None
    for metric in metrics:
        if metric.get("identity") == wanted:
            return metric
    return metrics[0]


def _metric_name(metric: dict[str, Any]) -> str:
    return (metric.get("identity") or {}).get("name") or metric.get("name") or "score"


def _metric_key(metric: dict[str, Any], metrics: list[dict[str, Any]]) -> str:
    """The metric's name, qualified with its aggregation (and dimensions) only when
    another metric shares that name — e.g. ``acc`` as both mean and pass@k under
    ``repeats`` — so neither overwrites the other."""
    name = _metric_name(metric)
    if sum(_metric_name(m) == name for m in metrics) <= 1:
        return name
    identity = metric.get("identity") or {}
    parts = [name, str(identity.get("aggregation") or "")]
    parts += [f"{k}={v}" for k, v in sorted((identity.get("dimensions") or {}).items())]
    return ":".join(p for p in parts if p)


def _metric(metric: dict[str, Any], metrics: list[dict[str, Any]]) -> Metric:
    direction = (metric.get("semantics") or {}).get("direction") or ""
    return Metric(
        name=_metric_key(metric, metrics),
        value=float(metric["score"]),
        higher_is_better={"higher_is_better": True, "lower_is_better": False}.get(direction),
    )


def _categories(metric: dict[str, Any]) -> dict[str, Any]:
    """Per-subset score and sample count of the primary metric. Empty when there is only
    one subset (e.g. gpqa_diamond's lone ``default``): it would repeat the headline."""
    entries = {
        subset["name"]: {"score": round(float(subset["score"]), 4), "num": int(subset["num"])}
        for category in metric.get("categories") or []
        for subset in category.get("subsets") or []
        if not subset.get("is_aggregate")
    }
    return entries if len(entries) > 1 else {}
