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
import os
import re
import shutil
import sys
from collections import deque
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, ClassVar

import yaml
from pydantic import Field, field_validator, model_validator

from ...backend import BackendAdapter, BackendArgs, BackendInfo, Capabilities, Invocation, NativeSchema, Phase
from ...command import Command
from ...config import DockerRuntimeSpec, EvalRequest, ServiceConfig, Workload
from ...endpoint import Endpoint, ServedEndpoint
from ...extensions import ExtensionManifest
from ...overrides import Secrets
from ...pins import Layer, Pin
from ...result import BackendRun, Metric, TaskResult
from ...upstream import PydanticModel, Upstream

_EVALSCOPE_MODULE = "evalscope.cli.cli"

# Under the workdir, EvalScope's output dir goes here (see build_invocation).
_RUNS = "runs"

_SET_BY_QUARK = "is set by quark-eval from {}."
_SET_AS_SANDBOX = "is deprecated in EvalScope for --sandbox: set args.sandbox."
_SET_AS_JUDGE = "is deprecated in EvalScope for --judge: set args.judge."


class EvalScopeSandbox(NativeSchema):
    """``args.sandbox``: EvalScope's ``--sandbox``, the sandbox its code benchmarks (SciCode-Verified, HumanEval,
    LiveCodeBench, ...) run the model's code in, as ``SandboxTaskConfig`` of the pinned release declares it.
    It also owns what quark-eval does around a sandboxed run: a check that the Docker daemon answers before
    it, and a check of EvalScope's log after it (see ``_SandboxLog``)."""

    upstream: ClassVar[tuple[Upstream, ...]] = (PydanticModel("evalscope.config", "SandboxTaskConfig"),)

    enabled: bool | None = None
    """Run the benchmarks' code in the sandbox (EvalScope's default: false)."""
    engine: str | None = None
    """docker (EvalScope's default: the daemon the evalscope process reaches), volcengine or e2b."""
    default_config: dict[str, Any] | None = None
    """Settings merged over each benchmark's own sandbox config, such as network_enabled."""
    manager_config: dict[str, Any] | None = None
    """Arguments of ms-enclave's sandbox manager; base_url is a remote ms-enclave server (no local Docker)."""
    pool_size: int | None = None
    """Sandboxes kept warm (EvalScope's default: eval-batch-size)."""

    DOCKER_PROBE: ClassVar[str] = """\
import os, sys
try:
    import docker
    docker.from_env().ping()
except Exception as exc:
    sys.exit(
        "evalscope's sandbox runs code in Docker, and the Docker daemon this process reaches "
        f"(DOCKER_HOST={os.environ.get('DOCKER_HOST', 'unset')}) does not answer: {type(exc).__name__}: {exc}. "
        "Start Docker or point DOCKER_HOST at a daemon this user can use; nothing was sent to the model."
    )
"""
    """Run in the evalscope venv before ``evalscope eval`` when the sandbox is Docker's: without a daemon, EvalScope
    would generate every answer, fail every step's grading and exit 0 (see ``_SandboxLog``)."""

    @property
    def in_docker(self) -> bool:
        """The sandbox runs on the Docker daemon this process reaches: EvalScope's default engine, with no remote
        ms-enclave server (``manager_config.base_url``, which ms-enclave's manager factory talks to over HTTP)."""
        local = not (self.manager_config or {}).get("base_url")
        return bool(self.enabled) and (self.engine or "docker").strip().lower() == "docker" and local

    def flags(self) -> list[str]:
        """``--sandbox`` with the keys set, as EvalScope reads it (JSON)."""
        return ["--sandbox", self.model_dump_json(exclude_none=True)]

    def phases(self, python: str) -> list[Phase]:
        """What runs before ``evalscope eval``: the Docker check, when the sandbox is Docker's."""
        # TODO(QUARK-1936): the core checks the daemon for every backend that declares it needs one.
        # TODO(QUARK-1950): an e2e case of a sandboxed run whose daemon does not answer.
        return [Phase(argv=[python, "-c", self.DOCKER_PROBE])] if self.in_docker else []

    def problems(self, out_dirs: Iterable[Path]) -> list[str]:
        """Why EvalScope's runs in ``out_dirs`` did not grade every step, from its own log (see ``_SandboxLog``);
        none for a run with the sandbox off, which grades nothing in it."""
        if not self.enabled:
            return []
        return [problem for problem in (_SandboxLog(out_dir).problem() for out_dir in out_dirs) if problem]


class EvalScopeJudgeModel(NativeSchema):
    """One model of ``args.judge.models``: EvalScope's ``JudgeModelConfig`` of the pinned release, but for its
    ``api_key``. A key is never in the config, the command line or a file: ``api_key_env`` names the environment
    variable that holds it, and quark-eval hands its value to EvalScope in the environment of ``evalscope eval``."""

    upstream: ClassVar[tuple[Upstream, ...]] = (PydanticModel("evalscope.config", "JudgeModelConfig"),)
    refused: ClassVar[dict[str, str]] = {
        "api_key": "is never written in the config: name the environment variable that holds the key in api_key_env."
    }

    model_id: str
    """The judge model's name, as its server knows it."""
    judge_id: str | None = None
    """This judge's id in the report (EvalScope's default: model_id)."""
    api_url: str | None = None
    """The judge's OpenAI-compatible base URL. Without one EvalScope sends the answers to ModelScope's hosted judge."""
    api_key_env: str | None = None
    """The environment variable that holds the judge's key, read by quark-eval when the run is planned. Unset: the
    judge gets no key (EvalScope's EMPTY), never the MODELSCOPE_SDK_TOKEN of quark-eval's environment."""
    eval_type: str | None = None
    """How EvalScope talks to the judge (its default: an OpenAI-compatible API)."""
    model_args: dict[str, Any] | None = None
    """Arguments of EvalScope's model client for the judge."""
    generation_config: dict[str, Any] | None = None
    """Sampling settings sent with every judge request (a gpt-5.x judge takes max_completion_tokens)."""

    @field_validator("api_key_env")
    @classmethod
    def _named_like_a_secret(cls, name: str | None) -> str | None:
        """The variable is masked wherever quark-eval records an environment (``provenance.environment``, the
        workload's ``environment.txt``) only when its name says it is a secret; evalscope inherits it."""
        if name is not None and not Secrets.env_name(name):
            raise ValueError(
                f"api_key_env {name!r} is not named like a secret ({', '.join(Secrets.ENV_MARKERS)} in its name), "
                "so quark-eval would record its value with the environment evalscope received: hold the key in a "
                "variable named like one, such as JUDGE_API_KEY."
            )
        return name


class EvalScopeJudge(NativeSchema):
    """``args.judge``: EvalScope's ``--judge``, the LLM judge of the benchmarks that have one (AA-LCR, ...), as
    ``JudgeConfig`` of the pinned release declares it. Each model's key comes from the environment variable its
    ``api_key_env`` names, never from the config (see ``EvalScopeJudgeModel``)."""

    upstream: ClassVar[tuple[Upstream, ...]] = (PydanticModel("evalscope.config", "JudgeConfig"),)

    strategy: str | None = None
    """auto (EvalScope's default), rule, llm (every answer goes to the judge) or llm_recall."""
    models: list[EvalScopeJudgeModel] | None = None
    """The judge models."""
    contract: dict[str, Any] | None = None
    """The judge prompt's semantics, shared by every model (system_prompt, prompt_template, score_mapping, ...)."""
    repeats: int | None = None
    """Times each answer is judged."""
    position_swap: str | None = None
    """auto, on or off: judge a pairwise comparison in both orders."""
    aggregation: str | None = None
    """mean, median or majority_vote, over the models and repeats."""
    min_valid_judges: int | None = None
    """Verdicts an answer needs to be scored."""

    KEY_VAR: ClassVar[str] = "MODELSCOPE_SDK_TOKEN"
    """The variable EvalScope's judge reads its key from when the --judge JSON has none (``LLMJudge``). Only the
    judge reads it (ModelScope's hub reads MODELSCOPE_API_TOKEN), so the key reaches nothing else."""

    @field_validator("models")
    @classmethod
    def _one_key_variable(cls, models: list[EvalScopeJudgeModel] | None) -> list[EvalScopeJudgeModel] | None:
        names = sorted({m.api_key_env for m in models or [] if m.api_key_env})
        if len(names) > 1:
            raise ValueError(
                f"the judge models name {names} in api_key_env, and EvalScope reads one judge key from the "
                "environment: give them the same variable, or run them as separate workloads."
            )
        return models

    @property
    def key_var(self) -> str | None:
        """The environment variable holding the judges' key; None when no model has one."""
        return next((m.api_key_env for m in self.models or [] if m.api_key_env), None)

    def flags(self) -> list[str]:
        """``--judge`` with the keys set, as EvalScope reads it (JSON). A model with a key gets none in the JSON
        (EvalScope then reads it from the environment, see ``env``); one without gets EMPTY, so EvalScope does
        not send it a MODELSCOPE_SDK_TOKEN from the environment."""
        judge = self.model_dump(exclude_none=True, exclude={"models"})
        if self.models is not None:
            judge["models"] = [
                {
                    **m.model_dump(exclude_none=True, exclude={"api_key_env"}),
                    **({} if m.api_key_env else {"api_key": "EMPTY"}),
                }
                for m in self.models
            ]
        return ["--judge", json.dumps(judge)]

    def env(self, environ: Mapping[str, str]) -> dict[str, str]:
        """What ``evalscope eval``'s environment gets: the judges' key, from the variable ``api_key_env`` names.

        Args:
            environ: quark-eval's environment.

        Returns:
            ``{"MODELSCOPE_SDK_TOKEN": <the key>}``, or nothing when no model has a key.

        Raises:
            ValueError: when the variable ``api_key_env`` names is not set, or is empty.
        """
        var = self.key_var
        if var is None:
            return {}
        if not environ.get(var):
            raise ValueError(
                f"args.judge: api_key_env names {var}, which is not set in quark-eval's environment: export the "
                "judge's key in it before the run."
            )
        return {self.KEY_VAR: environ[var]}

    def problems(self, out_dirs: Iterable[Path]) -> list[str]:
        """Why EvalScope's runs in ``out_dirs`` did not reach their judge for every answer, from its own reviews
        (see ``_JudgeReviews``)."""
        return [problem for problem in (_JudgeReviews(out_dir).problem() for out_dir in out_dirs) if problem]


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
        "use-sandbox": _SET_AS_SANDBOX,
        "sandbox-type": _SET_AS_SANDBOX,
        "sandbox-manager-config": _SET_AS_SANDBOX,
        "judge-strategy": _SET_AS_JUDGE,
        "judge-model-args": _SET_AS_JUDGE,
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
    sandbox: EvalScopeSandbox | None = None
    """The sandbox code benchmarks grade in: {enabled, engine, default_config, manager_config, pool_size}."""
    judge: EvalScopeJudge | None = None
    """The LLM judge of the benchmarks that have one: {strategy, models, contract, repeats, ...}; each model's key
    from the environment variable its api_key_env names."""

    @field_validator("use_cache")
    @classmethod
    def _use_cache_is_a_path(cls, value: str | None) -> str | None:
        if value is not None and not value:
            raise ValueError("must be the path of an earlier run's <timestamp>/ directory.")
        return value

    def problems(self, out_dirs: Iterable[Path]) -> list[str]:
        """Why EvalScope's runs in ``out_dirs`` cannot be trusted though it exited 0 and reported scores: code its
        sandbox never ran (its log says so), answers its judge never judged (its reviews say so)."""
        dirs = list(out_dirs)
        sandbox = self.sandbox.problems(dirs) if self.sandbox else []
        return [*sandbox, *(self.judge.problems(dirs) if self.judge else [])]

    @model_validator(mode="after")
    def _a_sandboxed_resume_grades_again(self) -> EvalScopeArgs:
        """A sandboxed ``use-cache`` run sets ``rerun-review``. Without it EvalScope keeps the cached reviews,
        0.0 scores from a sandbox that never ran included, grades nothing, and truncates its log, so the log
        check after the run (``_SandboxLog``) would find nothing and pass them."""
        if self.use_cache and self.sandbox and self.sandbox.enabled and not self.rerun_review:
            raise ValueError(
                "use-cache with the sandbox on needs rerun-review: true. Without it EvalScope reuses the cached "
                "grades, those of steps a broken sandbox never graded included, and its log of the resumed run no "
                "longer shows them, so quark-eval cannot check them. rerun-review grades the cached answers again; "
                "nothing is sent to the model twice."
            )
        return self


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


class _JudgeReviews:
    """The judge attempts EvalScope recorded in a run's reviews (``reviews/<model>/*.jsonl``: each answer's
    ``sample_score.score.metadata.judge_attempts``), read for the one judge failure EvalScope does not report in its
    exit status or its report: a request its judge never answered (a judge that is down, a key it refuses). EvalScope
    records that attempt as ``transport_error`` with the exception, scores the answer without a verdict and exits 0,
    so a metric reads 0 that no judge gave. Nothing here re-scores: a run is failed when EvalScope's own records say a
    request was not answered, and its errors are relayed as it wrote them. An answer the judge did answer, in a form
    its contract cannot parse (``parse_error``), is EvalScope's to score."""

    FAILED: ClassVar[str] = "transport_error"
    """EvalScope's status (``ScoreStatus.TRANSPORT_ERROR``) of a judge request that raised instead of answering."""
    TAIL: ClassVar[int] = 3
    """How many of the last errors the problem quotes."""

    def __init__(self, out_dir: Path) -> None:
        self.reviews = out_dir / "reviews"

    def problem(self) -> str | None:
        """Why some of this run's judge requests went unanswered, quoting EvalScope's errors; None when every
        request was answered (or the run sent none). A review that cannot be read is a problem too: without it the
        run cannot be checked."""
        failed = total = 0
        errors: deque[str] = deque(maxlen=self.TAIL)
        for path in sorted(self.reviews.glob("*/*.jsonl")):
            try:
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                reviews = [json.loads(line) for line in lines if line.strip()]
            except (OSError, ValueError) as exc:
                return f"cannot read evalscope's review {path} to check that its judge answered: {exc}"
            for review in reviews:
                score = (review.get("sample_score") or {}).get("score") or {}
                for attempt in (score.get("metadata") or {}).get("judge_attempts") or []:
                    total += 1
                    if attempt.get("status") == self.FAILED:
                        failed += 1
                        errors.append(str(attempt.get("error") or "(no error recorded)"))
        if not failed:
            return None
        quoted = "\n".join(errors)
        return (
            f"evalscope's judge did not answer {failed} of {total} judge request(s), so the scores cannot be trusted: "
            f"its reviews in {self.reviews} record them as '{self.FAILED}'. Check that the judge at args.judge's "
            f"api_url is up and accepts its key (api_key_env). EvalScope's errors:\n{quoted}"
        )


class _SandboxLog:
    """EvalScope's own log of a run (``logs/eval_log.log`` of its ``<timestamp>/`` directory), read for
    the one failure EvalScope does not report in its exit status or its report: code it was to
    grade in a sandbox that never ran (Docker unreachable, no container started). EvalScope logs
    ``Code execution in sandbox failed``, scores the step as failed and exits 0, so the report
    holds 0.0 scores and ``errored: 0``. Nothing here re-scores or interprets a result: a run is
    failed when EvalScope's own lines say a step was not graded, and those lines are relayed as
    EvalScope wrote them. It keys on that evidence, not on a task: every benchmark that runs
    code in EvalScope's sandbox logs the first line, and SciCode-Verified also logs the second."""

    FAILED: ClassVar[str] = "Code execution in sandbox failed"
    """EvalScope's line for a step whose code the sandbox could not run (any sandboxed benchmark)."""
    NO_VERDICT: ClassVar[re.Pattern[str]] = re.compile(r"\bGraded .*\bper_env \{\}")
    """SciCode-Verified's line for a graded step with no verdict from any grading environment
    (``Graded subproblem 5.1: FAIL, per_env {}``; healthy: ``per_env {'2024': False, '2025': False}``).
    It also covers a step whose sandbox call timed out, which logs no ``FAILED`` line."""
    CAUSE: ClassVar[str] = "Unable to query docker images"
    """EvalScope's warning when it cannot reach the Docker daemon; relayed, never a failure alone."""
    EXPLANATION: ClassVar[re.Pattern[str]] = re.compile(r'(An error occurred during code execution: (?:[^"\\]|\\.)*)')
    """What EvalScope records, in the run's ``reviews/<model>/*.jsonl``, for a step whose sandbox call raised
    (a refused image build, a daemon that went away). The log does not carry it; relayed, never a failure alone."""
    TAIL: ClassVar[int] = 3
    """How many of the last evidence lines the error quotes."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.path = out_dir / "logs" / "eval_log.log"

    def explanation(self) -> str | None:
        """The first sandbox error EvalScope recorded in the run's reviews, as it wrote it; None when none
        (or unreadable: the log's own lines are the evidence, this only says why)."""
        for review in sorted(self.out_dir.glob("reviews/*/*.jsonl")):
            try:
                found = self.EXPLANATION.search(review.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                continue
            if found:
                return str(json.loads(f'"{found.group(1)}"'))  # the JSON string's own escapes, undone
        return None

    def problem(self) -> str | None:
        """Why this run's steps were not all graded, quoting EvalScope's lines; None when the log
        shows none that were not. A log that cannot be read is a problem too: without it the run
        cannot be checked."""
        failed = unverdicted = 0
        tail: deque[str] = deque(maxlen=self.TAIL)
        cause = None
        try:
            with self.path.open(encoding="utf-8", errors="replace") as log:
                for line in log:
                    line = line.rstrip("\n")
                    is_failed = self.FAILED in line
                    is_unverdicted = self.NO_VERDICT.search(line) is not None
                    failed += is_failed
                    unverdicted += is_unverdicted
                    if is_failed or is_unverdicted:
                        tail.append(line)
                    elif cause is None and self.CAUSE in line:
                        cause = line
        except OSError as exc:
            return f"cannot read evalscope's log {self.path} to check that its sandbox graded the run: {exc}"
        if not (failed or unverdicted):
            return None
        explanation = self.explanation()
        quoted = "\n".join([*([cause] if cause else []), *tail, *([explanation] if explanation else [])])
        return (
            f"evalscope's sandbox did not grade every step, so its scores cannot be trusted: its log {self.path} "
            f"has {failed} '{self.FAILED}' and {unverdicted} graded step(s) with no verdict ('per_env {{}}'). "
            f"Check that the Docker daemon the evalscope process reaches (DOCKER_HOST) is up and can build "
            f"and start the sandbox image. EvalScope's own lines:\n{quoted}"
        )


class EvalScopeBackend(BackendAdapter):
    name = "evalscope"
    result_env = ("EVALSCOPE_*",)  # EvalScope's own settings go by its name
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
        return Capabilities(creates_containers=False, needs_url=True)

    def check(self, wl: Workload, svc: ServiceConfig | None) -> None:
        _check_tasks(wl.tasks)
        super().check(wl, svc)
        self._check_in_container(wl)

    @staticmethod
    def _check_in_container(wl: Workload) -> None:
        """For a backend in a container: each absolute ``dataset-args.<task>.local_path`` must be in
        the container where this machine has it (``DockerRuntimeSpec.missing_volume``), or the run is
        refused naming the volume to add. A relative one is under the work directory, which is."""
        runtime = wl.runtime
        if not isinstance(runtime, DockerRuntimeSpec):
            return
        for task, options in (EvalScopeArgs.parse(wl).dataset_args or {}).items():
            path = options.get("local_path") if isinstance(options, dict) else None
            if not isinstance(path, str) or not Path(path).expanduser().is_absolute():
                continue
            if entry := runtime.missing_volume(Path(path).expanduser()):
                raise ValueError(
                    f"workload '{wl.id}': args.dataset-args.{task}.local_path {path} is not in the backend's "
                    f"container; add {entry!r} to runtime.volumes."
                )

    def build_invocation(self, request: EvalRequest, wl: Workload, workdir: Path) -> Invocation:
        argv = self._argv(request, wl, workdir)
        output_glob = f"{_RUNS}/*/reports/*/*.json"
        sandbox = EvalScopeArgs.parse(wl).sandbox
        before = sandbox.phases(argv[0]) if sandbox else []
        judge = EvalScopeArgs.parse(wl).judge
        env = judge.env(os.environ) if judge else {}  # the judge's key: never in argv or a file
        phases = [*before, Phase(argv=argv, output_glob=output_glob, takes_extra_args=True, env=env)]
        return Invocation(
            phases=phases,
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
            *args.flags("sandbox", "judge"),
            *(args.sandbox.flags() if args.sandbox else []),
            *(args.judge.flags() if args.judge else []),
        ]

    def register_extensions(self, manifest: ExtensionManifest, inv: Invocation) -> Invocation:
        """No-op for now: ``quark_ext`` is not wired into EvalScope yet."""
        return inv

    def parse_output(self, request: EvalRequest, wl: Workload, run_dir: Path) -> BackendRun:
        results: list[TaskResult] = []
        per_task: dict[str, dict[str, Any]] = {}
        raw_refs: list[str] = []
        errors: list[str] = []
        out_dirs: dict[Path, None] = {}  # the <timestamp>/ dirs this run's reports are in, once each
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
            out_dirs[out_dir] = None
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

        errors += EvalScopeArgs.parse(wl).problems(out_dirs)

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
