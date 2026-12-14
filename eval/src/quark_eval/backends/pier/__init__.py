# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Pier backend: DeepSWE's own harness, ``pier run``, driving mini-swe-agent against a served endpoint.

Pier (``datacurve-pier``) is a Harbor fork: it writes the same job directory (``result.json``,
``lock.json``, one ``result.json`` per trial), which this backend reads with Harbor's own parsing.
DeepSWE tasks are air-gapped, and Pier adds the per-agent network allowlist that lets the agent in
the task container reach the model server. The workload's service (``engine.type: api``) is a server
the user already runs; its url must be reachable from inside a task container (the docker0 address,
not loopback) and use port 80 or 443, the only ports Pier's egress proxy allows. One workload runs
one command::

    pier run --path <tasks> --agent mini-swe-agent --model openai/<engine.id> \\
        --agent-env OPENAI_BASE_URL=<engine.url> --agent-env OPENAI_API_KEY=${OPENAI_API_KEY} \\
        --jobs-dir jobs --job-name pier ...

The key travels in the process environment; Pier resolves the ``${OPENAI_API_KEY}`` template itself.
With ``args.agent: oracle`` the command has no model and no endpoint: each task's reference solution
is applied. Pier owns the tasks, prompts, agent run and grading (each task's own verifier writes
``reward.json``). quark-eval reports Pier's aggregate from ``jobs/pier/result.json`` unchanged: it
never drops a trial or re-scores. ``tasks`` is one local dataset directory (a DeepSWE checkout's
``tasks/``), because Pier cannot download datasets; Pier's ``lock.json`` records every task's
content digest, which identifies the task files that ran.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal
from urllib.parse import urlparse

import yaml
from pydantic import Field, field_validator, model_validator

from ...backend import BackendAdapter, BackendArgs, BackendInfo, Capabilities, Invocation, Phase, RepeatFlag
from ...config import EvalRequest, ServiceConfig, Workload
from ...endpoint import LiteLLM, Loopback, ServedEndpoint
from ...envs import LockedPackage
from ...errors import PartialResultWarning
from ...pins import Layer, Pin, PinKind
from ...result import BackendRun
from ...upstream import ClickCommand, Upstream
from ..harbor import HarborDataset, HarborJobResult

_SET_BY_QUARK = "is set by quark-eval: results go under output_dir."
_ALIAS = "is an alias of --{0}: set args.{0}."
_NO_FORM = "is the negative form of --{0}: set args.{0}: false."


class PierArgs(BackendArgs):
    """``pier run`` options at the pinned Pier commit (``pier/cli/jobs.py``): each key is the long
    option without ``--``. Agent kwargs and environment are ``KEY=VALUE`` strings, as Pier takes them."""

    upstream: ClassVar[tuple[Upstream, ...]] = (ClickCommand("pier.cli.main", "app", ("run",), prog="pier"),)
    checked_against: ClassVar[str] = "0.3.1 @ b26211ed2bbe"
    refused: ClassVar[dict[str, str]] = {
        "config": "is not allowed: quark-eval builds the job from args, and a job file would bypass them.",
        "path": "is set by quark-eval from the workload's tasks.",
        "agent-import-path": "is not allowed: the agent is mini-swe-agent or oracle, set as args.agent.",
        "model": "is set by quark-eval from services.<name>.engine.id (sent as openai/<id>); the oracle takes none.",
        "jobs-dir": _SET_BY_QUARK,
        "job-name": _SET_BY_QUARK,
        "env-file": "is not allowed: it loads variables over the endpoint and key quark-eval sets.",
        "environment-import-path": "is not allowed: quark-eval runs Pier's own environments.",
        "disable-verification": "is not allowed: the task verifier is the score.",
        "enable-verification": "is not allowed: the task verifier is the score.",
        "silent": _ALIAS.format("quiet"),
        "ak": _ALIAS.format("agent-kwarg"),
        "ae": _ALIAS.format("agent-env"),
        "ve": _ALIAS.format("verifier-env"),
        "ek": _ALIAS.format("environment-kwarg"),
        "no-delete": _NO_FORM.format("delete"),
        "no-force-build": _NO_FORM.format("force-build"),
        "yes": "is not allowed: it auto-confirms tasks that read variables from the host, and Pier's process "
        "carries the host environment, keys included.",
    }
    short_options: ClassVar[dict[str, str]] = {
        "c": "config",
        "o": "jobs-dir",
        "k": "n-attempts",
        "q": "quiet",
        "n": "n-concurrent",
        "r": "max-retries",
        "a": "agent",
        "m": "model",
        "e": "env",
        "y": "yes",
        "p": "path",
        "i": "include-task-name",
        "x": "exclude-task-name",
        "l": "n-tasks",
    }

    # An agent env var with one of these suffixes sets the model endpoint or key: both are quark-eval's.
    OWNED_ENV_SUFFIXES: ClassVar[tuple[str, ...]] = ("_BASE_URL", "_API_BASE", "_API_KEY")
    # Keys mini-swe-agent's config_yaml may not set anywhere: the model and where it is reached.
    OWNED_CONFIG_KEYS: ClassVar[frozenset[str]] = frozenset({"model_name", "api_base", "api_key", "base_url"})

    agent: Literal["mini-swe-agent", "oracle"] | None = None
    """The agent: mini-swe-agent (the default) calls the service's model; oracle applies each task's reference
    solution, calls no model and needs none."""
    n_attempts: int | None = Field(None, alias="n-attempts")
    """Number of attempts per trial (Pier's default: 1)."""
    timeout_multiplier: float | None = Field(None, alias="timeout-multiplier")
    """Multiplier for task timeouts (Pier's default: 1.0)."""
    agent_timeout_multiplier: float | None = Field(None, alias="agent-timeout-multiplier")
    """Multiplier for agent execution timeout (overrides timeout-multiplier)."""
    verifier_timeout_multiplier: float | None = Field(None, alias="verifier-timeout-multiplier")
    """Multiplier for verifier timeout (overrides timeout-multiplier)."""
    agent_setup_timeout_multiplier: float | None = Field(None, alias="agent-setup-timeout-multiplier")
    """Multiplier for agent setup timeout (overrides timeout-multiplier)."""
    environment_build_timeout_multiplier: float | None = Field(None, alias="environment-build-timeout-multiplier")
    """Multiplier for environment build timeout (overrides timeout-multiplier)."""
    quiet: bool | None = None
    """Suppress individual trial progress displays."""
    debug: bool | None = None
    """Enable debug logging."""
    n_concurrent: int | None = Field(None, alias="n-concurrent")
    """Number of concurrent trials to run (Pier's default: 4)."""
    max_retries: int | None = Field(None, alias="max-retries")
    """Maximum number of retry attempts (Pier's default: 0)."""
    retry_include: Annotated[list[str] | None, RepeatFlag()] = Field(None, alias="retry-include")
    """Exception types to retry on. If not specified, all exceptions except those in retry-exclude are retried."""
    retry_exclude: Annotated[list[str] | None, RepeatFlag()] = Field(None, alias="retry-exclude")
    """Exception types to NOT retry on."""
    artifact: Annotated[list[str] | None, RepeatFlag()] = None
    """Environment path to download as an artifact after the trial."""
    verifier_env: Annotated[list[str] | None, RepeatFlag()] = Field(None, alias="verifier-env")
    """Environment variable to pass to the verifier, as KEY=VALUE."""
    agent_kwarg: Annotated[list[str] | None, RepeatFlag()] = Field(None, alias="agent-kwarg")
    """Additional mini-swe-agent kwarg as key=value (for example version=2.4.6 or reasoning_effort=high); refused
    with the oracle, which ignores it."""
    agent_env: Annotated[list[str] | None, RepeatFlag()] = Field(None, alias="agent-env")
    """Environment variable to pass to the agent, as KEY=VALUE. The endpoint and key are quark-eval's."""
    env: Literal["docker"] | None = None
    """Environment type (Pier's default: docker, the only one that reaches a model server on this host)."""
    force_build: bool | None = Field(None, alias="force-build")
    """Force rebuild of the environment; local Docker builds use --no-cache."""
    delete: bool | None = None
    """Delete the environment after completion. Only false is accepted: Pier's default is true."""
    cpus: Literal["auto", "limit", "request", "guarantee", "ignore"] | None = None
    """How to apply task CPU resources."""
    memory: Literal["auto", "limit", "request", "guarantee", "ignore"] | None = None
    """How to apply task memory resources."""
    override_cpus: int | None = Field(None, alias="override-cpus")
    """Override the number of CPUs for the environment."""
    override_memory_mb: int | None = Field(None, alias="override-memory-mb")
    """Override the memory (in MB) for the environment."""
    override_storage_mb: int | None = Field(None, alias="override-storage-mb")
    """Override the storage (in MB) for the environment."""
    override_gpus: int | None = Field(None, alias="override-gpus")
    """Override the number of GPUs for the environment."""
    mounts_json: str | None = Field(None, alias="mounts-json")
    """JSON array of volume mounts for the environment container (Docker Compose service volume format).
    Host paths you choose are mounted into every task container."""
    environment_kwarg: Annotated[list[str] | None, RepeatFlag()] = Field(None, alias="environment-kwarg")
    """Environment kwarg in key=value format."""
    include_task_name: Annotated[list[str] | None, RepeatFlag()] = Field(None, alias="include-task-name")
    """Task name to include from the dataset (supports glob patterns)."""
    exclude_task_name: Annotated[list[str] | None, RepeatFlag()] = Field(None, alias="exclude-task-name")
    """Task name to exclude from the dataset (supports glob patterns)."""
    n_tasks: int | None = Field(None, alias="n-tasks")
    """Maximum number of tasks to run (applied after other filters)."""
    sample_seed: int | None = Field(None, alias="sample-seed")
    """Seed for deterministic random task sampling/order, applied after include/exclude filters and before n-tasks."""

    @field_validator("delete")
    @classmethod
    def _only_keeping_is_an_option(cls, value: bool | None) -> bool | None:
        if value:
            raise ValueError("true is Pier's default and would add nothing: leave delete unset, or set it to false.")
        return value

    @field_validator("agent_env", "verifier_env", "agent_kwarg", "environment_kwarg")
    @classmethod
    def _key_value(cls, items: list[str] | None) -> list[str] | None:
        for item in items or []:
            if "=" not in item or not item.split("=", 1)[0].strip():
                raise ValueError(f"{item!r} is not KEY=VALUE.")
        return items

    @field_validator("agent_env")
    @classmethod
    def _env_is_not_the_endpoint(cls, items: list[str] | None) -> list[str] | None:
        for item in items or []:
            name = item.split("=", 1)[0].strip()
            if name == "MSWEA_API_KEY" or name.endswith(cls.OWNED_ENV_SUFFIXES):
                raise ValueError(
                    f"{name} would set the model endpoint or key, which quark-eval sets from "
                    "services.<name>.engine.url and api_key."
                )
        return items

    @field_validator("agent_kwarg")
    @classmethod
    def _kwarg_is_not_the_model(cls, items: list[str] | None) -> list[str] | None:
        for item in items or []:
            key, value = (part.strip() for part in item.split("=", 1))
            if key == "config_file":
                raise ValueError("config_file reads a file outside the run's record: inline it as config_yaml.")
            if key == "config_yaml":
                owned = sorted(cls.owned_config_keys(value))
                if owned:
                    raise ValueError(f"config_yaml sets {owned}: the model and endpoint are quark-eval's.")
        return items

    @model_validator(mode="after")
    def _the_oracle_takes_no_agent_kwargs(self) -> PierArgs:
        # Pier's OracleAgent takes **kwargs and drops them: an agent-kwarg would change nothing.
        if self.agent == "oracle" and self.agent_kwarg:
            raise ValueError(
                "agent-kwarg configures mini-swe-agent; the oracle runs no agent and Pier ignores it: "
                "drop agent-kwarg, or set agent: mini-swe-agent."
            )
        return self

    @classmethod
    def owned_config_keys(cls, config_yaml: str) -> set[str]:
        """The model and endpoint keys ``config_yaml`` sets at any depth; none when it does not parse
        (mini-swe-agent rejects that itself)."""
        try:
            parsed = yaml.safe_load(config_yaml)
        except yaml.YAMLError:
            return set()
        found: set[str] = set()
        pending = [parsed]
        while pending:
            node = pending.pop()
            if isinstance(node, dict):
                found.update(key for key in node if key in cls.OWNED_CONFIG_KEYS)
                pending.extend(node.values())
            elif isinstance(node, list):
                pending.extend(node)
        return found


class PierProxy:
    """Whether a task container can reach the model server: Pier's agent runs inside it, behind an
    egress proxy that only lets it reach ports 80 and 443."""

    # TODO(QUARK-1933): once upstream Pier's proxy allows the model URL's own port and resolves
    # host.docker.internal, declare client_networks as Harbor does (the core then builds the workload
    # against the endpoint as a task container reaches it) and drop this check, the loopback refusal
    # and the launched-server refusal.

    PORTS: ClassVar[frozenset[int]] = frozenset({80, 443})
    LAUNCHED: ClassVar[str] = (
        "pier: a server quark-eval launches is not supported: Pier's egress proxy lets a task container reach "
        "only ports 80 and 443, and quark-eval does not launch servers there. Run the server yourself on an "
        "address the containers reach (the docker0 address, usually 172.17.0.1) on port 80 or 443, and use "
        "engine.type: api."
    )

    @classmethod
    def check(cls, url: str) -> None:
        if Loopback.is_this_machine(urlparse(url).hostname or ""):
            raise ValueError(
                f"pier: service url {url!r} is loopback, which a task container cannot reach; "
                "use the host's docker0 address (usually 172.17.0.1)."
            )
        parsed = urlparse(url)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if port not in cls.PORTS:
            raise ValueError(
                f"pier: service url {url!r} uses port {port}; Pier's egress proxy only lets an agent reach "
                "ports 80 and 443, so serve the model on one of them."
            )


class PierJob:
    """The one ``pier run`` a workload runs, in its workdir: its command line, and where Pier writes the job."""

    MODULE: ClassVar[str] = "pier.cli.main"
    JOBS_DIR: ClassVar[str] = "jobs"
    JOB_NAME: ClassVar[str] = "pier"
    DEFAULT_AGENT: ClassVar[str] = "mini-swe-agent"
    ORACLE: ClassVar[str] = "oracle"
    KEY_VAR: ClassVar[str] = "OPENAI_API_KEY"

    def __init__(self, wl: Workload, workdir: Path, python: Path, served: ServedEndpoint | None = None) -> None:
        self.workdir = workdir
        self.python = python
        self.args = PierArgs.parse(wl)
        self.dataset = HarborDataset(wl.tasks[0])
        self.served = served

    @property
    def agent(self) -> str:
        return self.args.agent or self.DEFAULT_AGENT

    @property
    def calls_a_model(self) -> bool:
        """The oracle applies each task's reference solution: no model, no endpoint, no key."""
        return self.agent != self.ORACLE

    @property
    def job_dir(self) -> Path:
        return self.workdir / self.JOBS_DIR / self.JOB_NAME

    @property
    def result_glob(self) -> str:
        return f"{self.JOBS_DIR}/{self.JOB_NAME}/result.json"

    def argv(self) -> list[str]:
        argv = [
            str(self.python),
            "-m",
            self.MODULE,
            "run",
            "--path",
            self.dataset.path(self.workdir),
            "--agent",
            self.agent,
        ]
        if self.calls_a_model:
            served = self.served
            if served is None or not served.model:
                raise ValueError("pier: needs a service with engine.type: api, a url and the served model name as id.")
            PierProxy.check(served.url)
            argv += [
                "--model",
                f"openai/{served.model}",
                "--agent-env",
                f"OPENAI_BASE_URL={LiteLLM(served).api_base}",
                "--agent-env",
                f"{self.KEY_VAR}=${{{self.KEY_VAR}}}",
            ]
        argv += ["--jobs-dir", self.JOBS_DIR, "--job-name", self.JOB_NAME]
        argv += self.args.flags("agent", "delete", "agent_env")
        for item in self.args.agent_env or []:
            argv += ["--agent-env", item]
        if self.args.delete is False:
            argv.append("--no-delete")  # Pier deletes by default, so only false is spelled
        return argv

    def env(self) -> dict[str, str]:
        """The key, for Pier to resolve ``${OPENAI_API_KEY}``; ``EMPTY`` for a server that needs none."""
        if not self.calls_a_model or self.served is None:
            return {}
        return {self.KEY_VAR: self.served.api_key or "EMPTY"}

    @classmethod
    def dataset_of(cls, wl: Workload) -> HarborDataset:
        """The workload's one dataset, which must be a local directory: Pier cannot download datasets."""
        if len(wl.tasks) != 1:
            raise ValueError(f"pier: tasks must be one local dataset directory, got {len(wl.tasks)}: {wl.tasks}.")
        dataset = HarborDataset(wl.tasks[0])
        if not (dataset.is_local and Path(dataset.task).expanduser().is_dir()):
            raise ValueError(
                f"pier: task {dataset.task!r} is not an existing dataset directory (absolute, ~/..., ./... or "
                "../...). Pier cannot download datasets: tasks is one local directory, for DeepSWE the tasks/ "
                "folder of a checkout of github.com/datacurve-ai/deep-swe."
            )
        return dataset

    @staticmethod
    def endpoint(request: EvalRequest, wl: Workload) -> ServedEndpoint:
        """The model's endpoint, from the workload's service."""
        endpoint = request.endpoint_for(wl)
        if not isinstance(endpoint, ServedEndpoint):
            raise ValueError("pier: needs a service with engine.type: api, a url and the served model name as id.")
        return endpoint


class PierPins:
    """How a workload's benchmark, agent and images are pinned (``PierBackend.pins``), and what a
    finished job observed of them (``BackendRun.observed_pins``), from Pier's ``lock.json``.

    - **benchmark**: ``digest`` of the one dataset directory, over the task digests Pier records;
      each task that ran is in ``detail.tasks``.
    - **agent**: ``unpinned`` for mini-swe-agent, which Pier installs in each task container; ``lock``
      (the backend's venv) for the oracle, which runs in Pier's own process.
    - **images**: ``unpinned``; Pier does not record the digests of the images it builds or pulls.
    """

    NO_DIGEST: ClassVar[str] = "Pier's lock.json records no task digest for the dataset directory"
    USERS_INTERPRETER: ClassVar[str] = "the agent runs from an interpreter of the user's own"
    INSTALLED: ClassVar[str] = (
        "Pier installs mini-swe-agent and its packages in each task container; only its version is recorded "
        "(QUARK-1704)"
    )
    IMAGES: ClassVar[str] = "Pier builds or pulls each task's images on this host; their digests are not recorded"

    def __init__(self, args: PierArgs, venv_lock: str | None = None) -> None:
        self.args = args
        self.venv_lock = venv_lock

    @property
    def installs_the_agent(self) -> bool:
        return self.args.agent != PierJob.ORACLE

    def agent(self) -> Pin:
        if self.installs_the_agent:
            kwargs = dict(item.split("=", 1) for item in self.args.agent_kwarg or [])
            return Pin.unpinned(self.INSTALLED, version_requested=kwargs.get("version"))
        if not self.venv_lock:
            return Pin.unpinned(self.USERS_INTERPRETER)
        # The oracle runs in Pier's own process, from the backend's lock, as Harbor's in-lock agents do.
        version = PierJobResult.version({})
        return Pin.lock(
            self.venv_lock, agent=PierJob.ORACLE, package="datacurve-pier", **({"version": version} if version else {})
        )

    def declared(self) -> dict[Layer, Pin]:
        return {Layer.BENCHMARK: Pin.digest(), Layer.AGENT: self.agent(), Layer.IMAGES: Pin.unpinned(self.IMAGES)}

    def observed(self, job_lock: dict[str, Any], trials: list[dict[str, Any]]) -> dict[Layer, Pin]:
        tasks = HarborJobResult.task_locks(job_lock)
        digests = {task["name"]: task["digest"] for task in tasks}
        found = {
            Layer.BENCHMARK: Pin.combined(PinKind.DIGEST, digests, tasks=tasks)
            if digests
            else Pin.recorded(self.NO_DIGEST, tasks=tasks)
        }
        if self.installs_the_agent:
            # The version Pier found installed in each task container, once each.
            installed = sorted({str(v) for t in trials if (v := (t.get("agent_info") or {}).get("version"))})
            found[Layer.AGENT] = Pin.unpinned(self.INSTALLED, version_installed=installed)
        return found


class PierJobResult:
    """A finished Pier job, read from its directory: Pier's score for the dataset (through Harbor's
    parsing of the shared job layout), and the Pier build and task versions of the run (``lock.json``)."""

    COMPARABLE_NOTE: ClassVar[str] = "no reproduction against a published DeepSWE entry has passed"
    NEGATIVE_NOTE: ClassVar[str] = (
        "pier: {0} trial(s) have a negative reward, which a task verifier writes when its own grader "
        "crashed; Pier's mean counts each as that value, and so does the reported score: {1}"
    )
    JOB_KEYS: ClassVar[tuple[str, ...]] = ("id", "started_at", "finished_at", "n_total_trials")
    STATS_KEYS: ClassVar[tuple[str, ...]] = (
        "n_completed_trials",
        "n_errored_trials",
        "n_cancelled_trials",
        "n_pending_trials",
        "n_retries",
        "n_input_tokens",
        "n_cache_tokens",
        "n_output_tokens",
        "cost_usd",
    )
    EVAL_KEYS: ClassVar[tuple[str, ...]] = (
        "n_trials",
        "n_errors",
        "metrics",
        "pass_at_k",
        "reward_stats",
        "exception_stats",
    )

    def __init__(self, job: PierJob) -> None:
        self.job = job

    def backend_run(self) -> BackendRun:
        job, job_dir = self.job, self.job.job_dir
        try:
            result = HarborJobResult.read(job_dir)
            if isinstance(result, str):
                return self.failed(result)
            lock_path = job_dir / "lock.json"
            job_lock: dict[str, Any] = json.loads(lock_path.read_text()) if lock_path.is_file() else {}
            # Path.glob, not a glob of the whole path: a job dir named ``run[1]`` is a literal name.
            trials = [json.loads(path.read_text()) for path in sorted(job_dir.glob("*/result.json"))]
        except (OSError, ValueError) as exc:
            return self.failed(f"unreadable pier job at {job_dir}: {exc}")
        dataset = job.dataset
        parsed = HarborJobResult.dataset(
            result,
            [t for t in trials if t.get("source") == dataset.source],
            dataset.source,
            dataset.n_tasks(job.workdir),
        )
        if isinstance(parsed, str):
            return self.failed(f"{dataset.task}: {parsed}")
        task_result, detail = parsed
        task_result.task = dataset.task
        stats = result.get("stats") or {}
        evals: dict[str, dict[str, Any]] = stats.get("evals") or {}
        pier_lock = job_lock.get("pier") or {}
        version = self.version(pier_lock)
        negative = self.negative_reward_trials(evals)
        if negative:
            warnings.warn(PartialResultWarning(self.NEGATIVE_NOTE.format(len(negative), negative)), stacklevel=2)
        extension: dict[str, Any] = {
            "leaderboard_comparable": False,
            "comparable_note": self.COMPARABLE_NOTE,
            "agent": job.agent,
            "job_dir": str(job_dir),
            "job": {key: result.get(key) for key in self.JOB_KEYS},
            "stats": {key: stats.get(key) for key in self.STATS_KEYS},
            "evals": {key: {name: s.get(name) for name in self.EVAL_KEYS} for key, s in evals.items()},
            "dataset": detail,
            "negative_reward_trials": negative,
        }
        return BackendRun(
            backend={"name": PierBackend.name, "version": version},
            status="completed",
            results=[task_result],
            observed_pins=PierPins(job.args).observed(job_lock, trials),
            extensions={PierBackend.name: extension},
            raw_backend_output_ref=str(job_dir / "result.json"),
        )

    @staticmethod
    def failed(error: str) -> BackendRun:
        return BackendRun(backend={"name": PierBackend.name}, status="failed", error=error)

    @staticmethod
    def build(pier_lock: dict[str, Any]) -> tuple[str, str]:
        """Pier's version and the git commit it was built from, each empty when unknown: from the job's
        ``lock.json``, else from the pin in the backend's ``uv.lock``. A pip-installed commit leaves
        ``git_commit_hash`` null in the job's lock, so the pin is the usual source of the commit."""
        pinned = LockedPackage.find(PierBackend.lock, PierBackend.info.package or "") if PierBackend.lock else None
        pin_version, _, pin_commit = pinned.pin.partition(" @ ") if pinned else ("", "", "")
        return str(pier_lock.get("version") or pin_version), str(pier_lock.get("git_commit_hash") or pin_commit)

    @classmethod
    def version(cls, pier_lock: dict[str, Any]) -> str | None:
        """Pier's version with the commit it was built from (``0.3.1+gb26211e``): the pin is a git commit,
        which the package's own version (0.3.1) does not tell apart."""
        version, commit = cls.build(pier_lock)
        if version and commit:
            return f"{version}+g{commit[:7]}"
        return version or None

    @staticmethod
    def negative_reward_trials(evals: dict[str, dict[str, Any]]) -> list[str]:
        """Trials whose ``reward`` is negative. A task verifier writes -1 when its own grader crashed;
        Pier counts it as -1 in the mean, and quark-eval reports Pier's number and lists the trials."""
        trials: list[str] = []
        for stats in evals.values():
            for value, names in (stats.get("reward_stats") or {}).get("reward", {}).items():
                if float(value) < 0:
                    trials += names
        return sorted(trials)


class PierBackend(BackendAdapter):
    name = "pier"
    result_env = ("PIER_*",)  # Pier's own settings go by its name
    unsupported_hosts = {
        "Windows": "Pier runs every trial as Linux containers through docker compose, and quark-eval's "
        "Pier backend is validated on Linux only.",
    }
    unsupported_runtimes = {
        "docker": "Pier starts each trial's containers through docker compose on the host's Docker daemon, "
        "which a backend's own container does not reach.",
    }
    lock = Path(__file__).parent
    args_model = PierArgs
    layers = frozenset({Layer.BENCHMARK, Layer.AGENT, Layer.IMAGES})
    info = BackendInfo(
        summary="DeepSWE's own harness: sandboxed coding-agent evaluation, graded by each task's verifier.",
        homepage="https://github.com/datacurve-ai/pier",
        docs="https://github.com/datacurve-ai/deep-swe#quickstart",
        license="Apache-2.0",
        package="datacurve-pier",
        command="pier run (python -m pier.cli.main run)",
        notes=(
            "Runs mini-swe-agent in Docker task containers (args.agent: oracle applies the reference "
            "solutions instead); tasks is one local dataset directory, for DeepSWE the tasks/ folder of a "
            "checkout of github.com/datacurve-ai/deep-swe.",
            "The service url must be reachable from a task container (the docker0 address, not "
            "loopback) and use port 80 or 443: Pier's egress proxy allows no other port. A server "
            "quark-eval launches is refused: it does not listen on port 80 or 443.",
            "The score is Pier's own mean over all trials in the job's result.json; an errored "
            "trial counts as 0. Run three jobs of n-attempts: 1 for a mean@3.",
            "leaderboard_comparable is false: no reproduction against a published DeepSWE entry has passed.",
            "A service's api_key reaches Pier through its environment, never its command line; none "
            "configured sends EMPTY.",
        ),
    )

    def capabilities(self) -> Capabilities:
        # Pier starts each trial's containers (and its egress proxy) through docker compose, without
        # the run's containers.labels: a run that sets them refuses this backend rather than leave
        # containers a scheduler (Spur's) would remove mid-run, as for Harbor.
        return Capabilities(creates_containers=True, needs_url=True)

    def pins(self, request: EvalRequest, wl: Workload) -> dict[Layer, Pin]:
        venv = self.native_env().managed_venv
        return PierPins(PierArgs.parse(wl), venv.lock_digest if venv else None).declared()

    def check(self, wl: Workload, svc: ServiceConfig | None) -> None:
        super().check(wl, svc)
        PierJob.dataset_of(wl)
        if PierArgs.parse(wl).agent == PierJob.ORACLE or svc is None:
            return
        if svc.managed:
            raise ValueError(PierProxy.LAUNCHED)
        if svc.url:
            PierProxy.check(svc.url)

    def build_invocation(self, request: EvalRequest, wl: Workload, workdir: Path) -> Invocation:
        oracle = PierArgs.parse(wl).agent == PierJob.ORACLE
        job = PierJob(wl, workdir, self.native_env().python, None if oracle else PierJob.endpoint(request, wl))
        phase = Phase(argv=job.argv(), output_glob=job.result_glob, takes_extra_args=True)
        return Invocation(phases=[phase], cwd=workdir, output_glob=job.result_glob, env=job.env())

    def parse_output(self, request: EvalRequest, wl: Workload, run_dir: Path) -> BackendRun:
        return PierJobResult(PierJob(wl, run_dir, self.native_env().python)).backend_run()
