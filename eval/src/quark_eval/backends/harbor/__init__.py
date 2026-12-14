# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Harbor backend — v2, one Harbor job per workload. Validated for Terminal-Bench: 2.x with
Terminus-2, and 4.0 with mini-swe-agent.

Each workload task is a Harbor dataset: a registry ID such as
``terminal-bench/terminal-bench-2-1`` (optionally ``@ref``) or a local dataset directory.
A workload runs as:

1. **download** — ``harbor download <dataset> --output-dir datasets``, per registry dataset, fetches
   the task files before any model time is spent (the version ``@ref`` names, else the registry's latest).
2. **run** — ``harbor run --config job.yaml [extra_args]``: one job over every dataset, with one
   concurrency pool, written to ``jobs/<workload id>/``. Harbor starts the task containers on the
   Docker daemon the user already provides; the agent (Terminus-2 by default) drives the served
   endpoint through litellm.

The model is reached at the endpoint ``request.endpoint_for(wl)`` gives (``ServedEndpoint``): an
``engine.type: api`` service's URL, or the server quark-eval launches for the service
(``runtime.kind: docker`` or ``subprocess``). Agents that run in Harbor's own process (Terminus-2,
oracle) use it as it is. An installed agent (mini-swe-agent) runs inside each trial container, on
Docker's bridge network (``client_networks``): the core builds the workload against the endpoint
as that network reaches it, and launches the server beyond loopback for it.

quark-eval owns the fields it already has a name for (model, URL, key, tasks, output
dir, extensions, dry-run). ``args`` holds Harbor settings under their ``JobConfig`` names; the
dataset filters take their ``DatasetConfig`` names and apply to every dataset. The generated
job.yaml is the full record of the run; ``extra_args`` go to ``harbor run`` after it. quark-eval
rewrites no path in ``args``: Harbor resolves a relative one from its working directory, the
workdir, ``<output_dir>/workloads/<id>/``. The score is Harbor's own (``stats.evals``); trials
without a reward are reported.

Harbor runs every trial as Linux containers through ``docker compose``; quark-eval refuses the
backend on Windows.
"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import Field, model_validator

from ...backend import BackendAdapter, BackendArgs, BackendInfo, Capabilities, Invocation, NativeSchema, Phase
from ...config import EvalRequest, ServiceConfig, Workload
from ...endpoint import ClientNetwork, DockerBridgeNetwork, LiteLLM, ServedEndpoint
from ...envs import LockedPackage
from ...errors import PartialResultWarning, UnvalidatedDatasetWarning
from ...pins import Layer, Pin, PinKind
from ...result import BackendRun, Metric, TaskResult
from ...upstream import ClickCommand, PydanticModel, Upstream


class Refusals:
    """Why quark-eval refuses a key, in the words the sections and ``HarborArgs.refused`` share."""

    MODEL_ID_FIELD: ClassVar[str] = (
        "services.<name>.engine.id (engine.served_model_name for a server quark-eval launches)"
    )
    FROM_SERVICE: ClassVar[str] = "is set by quark-eval from the workload's service."
    FROM_TASKS: ClassVar[str] = "is set by quark-eval from the workload's tasks."
    FROM_EXT: ClassVar[str] = (
        "loads custom code by import path; quark-eval's Harbor backend does not support it, "
        "and a quark_ext bundle cannot supply it."
    )
    HUB: ClassVar[str] = "is a Harbor Hub setting; quark-eval keeps results local."
    NOTHING_TO_SCORE: ClassVar[str] = "would leave nothing to score."
    NOT_SUPPORTED: ClassVar[str] = "quark-eval's Harbor backend does not support it."
    OTHER_SESSION: ClassVar[str] = "starts the agent from another run's session; " + NOT_SUPPORTED
    TOOLS: ClassVar[str] = "gives the agent tools the benchmark does not define; " + NOT_SUPPORTED
    ONE_AGENT: ClassVar[str] = "caps one agent among several; a workload runs one agent: set n_concurrent_trials."
    OUTSIDE_CONFIG: ClassVar[str] = (
        "is a file outside the run's config, so the result could not reproduce it: inline it."
    )

    @staticmethod
    def in_args(name: str) -> str:
        """The refusal of a ``harbor run`` flag that the ``args`` key ``name`` sets."""
        return f"is args.{name} here: set it there."


class _Section(NativeSchema):
    """A part of Harbor's job.yaml: its own key names, closed and strict, checked against the
    Harbor model it mirrors (``upstream``)."""

    # Keys that point the agent at a model or an endpoint: quark-eval sets them from the service.
    OWNED_LLM_KWARGS: ClassVar[tuple[str, ...]] = (
        "model",
        "model_name",
        "api_base",
        "api_key",
        "base_url",
        "custom_llm_provider",
    )
    # Harbor's own test for a secret-named variable (harbor.utils.env.is_sensitive_env_key).
    SECRET_NAME: ClassVar[re.Pattern[str]] = re.compile(
        r"(KEY|SECRET|TOKEN(?!S)|PASSWORD|CREDENTIAL|AUTH)", re.IGNORECASE
    )
    # A reference Harbor resolves from the environment of the run, with no literal default.
    ENV_REFERENCE: ClassVar[re.Pattern[str]] = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_]*\}")

    @classmethod
    def refuse_literal_secrets(cls, section: str, env: dict[str, str] | None) -> None:
        """Fail when a secret-named variable holds a value: job.yaml and the dry run print it."""
        for key, value in (env or {}).items():
            if cls.SECRET_NAME.search(key) and not cls.ENV_REFERENCE.fullmatch(value):
                raise ValueError(
                    f"{section}.{key} is named like a secret, and job.yaml and the dry run would print its "
                    f"value: set it to the reference '${{{key}}}' and export {key} where quark-eval runs."
                )

    @classmethod
    def refuse_owned_llm_kwargs(cls, section: str, kwargs: dict[str, Any] | None) -> None:
        """Fail when litellm ``kwargs`` (or their ``extra_body``) name a model or an endpoint."""
        for key in cls.OWNED_LLM_KWARGS:
            if key in (kwargs or {}) or key in ((kwargs or {}).get("extra_body") or {}):
                raise ValueError(f"{section}.{key} {Refusals.FROM_SERVICE}")


class HarborRetry(_Section):
    """Harbor's ``RetryConfig``: which failed trials Harbor runs again, and how long it waits."""

    upstream: ClassVar[tuple[Upstream, ...]] = (PydanticModel("harbor.models.job.config", "RetryConfig"),)

    max_retries: int | None = None
    """Retries of a failed trial (Harbor's default: 0)."""
    include_exceptions: list[str] | None = None
    """Retry only on these exception types (default: all but exclude_exceptions)."""
    exclude_exceptions: list[str] | None = None
    """Never retry on these exception types; wins over include_exceptions."""
    wait_multiplier: float | None = None
    """Multiplier of the exponential backoff between retries."""
    min_wait_sec: float | None = None
    """Shortest wait between retries, in seconds."""
    max_wait_sec: float | None = None
    """Longest wait between retries, in seconds."""


class HarborEnvironment(_Section):
    """Harbor's ``EnvironmentConfig``: the Docker containers each trial runs in."""

    upstream: ClassVar[tuple[Upstream, ...]] = (PydanticModel("harbor.models.trial.config", "EnvironmentConfig"),)
    refused: ClassVar[dict[str, str]] = {
        "import_path": Refusals.FROM_EXT,
        "kwargs": "configures another environment than Docker's; " + Refusals.NOT_SUPPORTED,
        "stream": "opens an editor into a running trial; quark-eval runs unattended.",
        "override_tpu": "is a cloud environment's; quark-eval runs Harbor on the local Docker daemon.",
        "suppress_override_warnings": "is deprecated in Harbor and has no effect.",
    }
    type: Literal["docker"] | None = None
    """The environment: docker, the only one quark-eval runs (the backend needs a Docker daemon)."""
    force_build: bool | None = None
    """Rebuild each task image even when it exists."""
    delete: bool | None = None
    """Remove each trial's containers and images after it (Harbor's default: true)."""
    cpu_enforcement_policy: Literal["auto", "limit", "request", "guarantee", "ignore"] | None = None
    """How a task's CPU limit is enforced."""
    memory_enforcement_policy: Literal["auto", "limit", "request", "guarantee", "ignore"] | None = None
    """How a task's memory limit is enforced."""
    override_cpus: float | None = None
    """Replaces each task's CPU count."""
    override_memory_mb: int | None = None
    """Replaces each task's memory, in MB."""
    override_storage_mb: int | None = None
    """Replaces each task's storage, in MB."""
    override_gpus: int | None = None
    """Replaces each task's GPU count."""
    mounts: list[dict[str, Any]] | None = None
    """Extra volumes of the agent's container, in Docker Compose's service volume format."""
    extra_docker_compose: list[str] | None = None
    """Docker Compose overlays of the agent's container."""
    env: dict[str, str] | None = None
    """Environment variables of the trial containers; a secret-named one is a ${VAR} reference."""
    extra_allowed_hosts: list[str] | None = None
    """Hosts added to each task's network allowlist."""

    @model_validator(mode="after")
    def _no_literal_secret(self) -> HarborEnvironment:
        self.refuse_literal_secrets("environment.env", self.env)
        return self


class HarborVerifier(_Section):
    """Harbor's ``VerifierConfig``: how each task's tests are run on the agent's result."""

    upstream: ClassVar[tuple[Upstream, ...]] = (PydanticModel("harbor.models.trial.config", "VerifierConfig"),)
    refused: ClassVar[dict[str, str]] = {
        "import_path": Refusals.FROM_EXT,
        "kwargs": "configures a custom verifier; " + Refusals.NOT_SUPPORTED,
        "disable": Refusals.NOTHING_TO_SCORE,
    }

    override_timeout_sec: float | None = None
    """Replaces each task's verifier timeout, in seconds."""
    max_timeout_sec: float | None = None
    """Caps each task's verifier timeout, in seconds."""
    include_logs: list[str] | None = None
    """Verifier log files to keep (globs); default: all."""
    exclude_logs: list[str] | None = None
    """Verifier log files to drop (globs), after include_logs."""
    env: dict[str, str] | None = None
    """Environment variables of the verifier; a secret-named one is a ${VAR} reference."""
    extra_allowed_hosts: list[str] | None = None
    """Hosts added to the verifier's network allowlist."""

    @model_validator(mode="after")
    def _no_literal_secret(self) -> HarborVerifier:
        self.refuse_literal_secrets("verifier.env", self.env)
        return self


class Terminus2Kwargs(_Section):
    """Terminus-2's options (``agents[0].kwargs``), Harbor's ``Terminus2Options``. Terminus-2 runs in
    Harbor's own process on this host and calls the model through litellm."""

    upstream: ClassVar[tuple[Upstream, ...]] = (
        PydanticModel("harbor.agents.terminus_2.terminus_2", "Terminus2Options"),
    )
    refused: ClassVar[dict[str, str]] = {
        "base_url": Refusals.FROM_SERVICE,
        "api_base": Refusals.FROM_SERVICE,
        "llm_backend": "is litellm, which reaches the workload's service; the tinker backend does not.",
    }

    max_turns: int | None = None
    """Agent turns at most (default: no practical limit)."""
    parser_name: Literal["json", "xml"] | None = None
    """The format of the model's answers (Harbor's default: json)."""
    temperature: float | None = None
    """Sampling temperature (default: the server's)."""
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high", "xhigh", "max", "default"] | None = None
    """Reasoning effort the model is asked for."""
    max_thinking_tokens: int | None = None
    """Thinking tokens at most (at least 1024)."""
    model_info: dict[str, Any] | None = None
    """litellm's model info for the served model; hosted_vllm needs max_input_tokens, max_output_tokens,
    input_cost_per_token and output_cost_per_token (0.0 for a self-hosted model)."""
    llm_kwargs: dict[str, Any] | None = None
    """litellm constructor kwargs (seed, top_p, ...); never the model or endpoint. Its keys are passed
    as given: quark-eval checks none but those (litellm has no closed set to check them against)."""
    llm_call_kwargs: dict[str, Any] | None = None
    """litellm call kwargs (extra_body, ...); never the model or endpoint. Its keys are passed as given:
    quark-eval checks none but those (litellm has no closed set to check them against)."""
    use_responses_api: bool | None = None
    """Call the OpenAI Responses API instead of chat completions."""
    enable_summarize: bool | None = None
    """Summarize the context when it fills up (Harbor's default: true)."""
    proactive_summarization_threshold: int | None = None
    """Free tokens below which Terminus-2 summarizes; 0 disables it."""
    interleaved_thinking: bool | None = None
    """Send the model's reasoning back in later turns."""
    disable_web_search: bool | None = None
    """Disable native web search and fetch tools."""
    collect_rollout_details: bool | None = None
    """Keep token ids and logprobs, which adds them to the model requests (Harbor's default: false)."""
    store_all_messages: bool | None = None
    """Keep the full chat in the trial's metadata."""
    record_terminal_session: bool | None = None
    """Record the terminal with asciinema (Harbor's default: true)."""
    trajectory_config: dict[str, bool] | None = None
    """Trajectory options (raw_content, linear_history)."""
    tmux_pane_width: int | None = None
    """Starting tmux pane width."""
    tmux_pane_height: int | None = None
    """Starting tmux pane height."""
    suppress_max_turns_warning: bool | None = None
    """Suppress the max_turns warning."""
    session_id: str | None = None
    """The agent's session id."""
    session_id_headers: list[str] | None = None
    """HTTP headers that carry the session id."""

    @model_validator(mode="after")
    def _endpoint_is_the_services(self) -> Terminus2Kwargs:
        self.refuse_owned_llm_kwargs("agents[0].kwargs.llm_kwargs", self.llm_kwargs)
        self.refuse_owned_llm_kwargs("agents[0].kwargs.llm_call_kwargs", self.llm_call_kwargs)
        return self


class MiniSweAgentKwargs(_Section):
    """mini-swe-agent's options (``agents[0].kwargs``), Harbor's ``MiniSweAgentOptions``. Harbor
    installs mini-swe-agent in each trial container and runs it there."""

    upstream: ClassVar[tuple[Upstream, ...]] = (
        PydanticModel("harbor.agents.installed.mini_swe_agent", "MiniSweAgentOptions"),
    )
    refused: ClassVar[dict[str, str]] = {
        "base_url": Refusals.FROM_SERVICE,
        "skip_install": "would run whatever mini-swe-agent the image has, not the release kwargs.version names.",
        "config_file": Refusals.OUTSIDE_CONFIG.replace("inline it", "inline it as kwargs.config"),
        "prompt_template_path": Refusals.OUTSIDE_CONFIG,
        "litellm_model_registry_file": Refusals.OUTSIDE_CONFIG.replace(
            "inline it", "inline it as litellm_model_registry"
        ),
    }
    # mini-swe-agent's model classes that call the service's endpoint through litellm.
    MODEL_CLASSES: ClassVar[frozenset[str]] = frozenset({"litellm", "litellm_response"})

    version: str
    """The mini-swe-agent release Harbor installs (required; unset, Harbor installs the latest). The
    packages it installs with it are not pinned (``provenance.pins.agent``)."""
    config: dict[str, Any] | None = None
    """mini-swe-agent's own config (its YAML, inline): limits and sampling, never the model or endpoint.
    Its keys are passed as given: quark-eval checks only the model and endpoint keys."""
    cost_limit: str | None = None
    """Cost limit, as mini-swe-agent's --cost-limit (Harbor's default: "0", none)."""
    max_tokens: int | None = None
    """Completion tokens at most."""
    reasoning_effort: str | None = None
    """Reasoning effort the model is asked for."""
    disable_web_search: bool | None = None
    """Disable native web search and fetch tools."""
    litellm_model_registry: dict[str, Any] | None = None
    """litellm's model registry entries for the served model, inline."""
    session_id_headers: list[str] | None = None
    """HTTP headers that carry the session id."""

    @model_validator(mode="after")
    def _model_is_the_services(self) -> MiniSweAgentKwargs:
        model = (self.config or {}).get("model") or {}
        if "model_name" in model:
            raise ValueError(
                f"agents[0].kwargs.config.model.model_name is set by quark-eval from {Refusals.MODEL_ID_FIELD}."
            )
        if model.get("model_class", "litellm") not in self.MODEL_CLASSES:
            raise ValueError(f"agents[0].kwargs.config.model.model_class must be one of {sorted(self.MODEL_CLASSES)}.")
        self.refuse_owned_llm_kwargs("agents[0].kwargs.config.model.model_kwargs", model.get("model_kwargs"))
        return self


class _Agent(_Section):
    """The one entry of Harbor's ``agents`` (``AgentConfig``); quark-eval sets its model and endpoint."""

    upstream: ClassVar[tuple[Upstream, ...]] = (PydanticModel("harbor.models.trial.config", "AgentConfig"),)
    refused: ClassVar[dict[str, str]] = {
        "model_name": f"is set by quark-eval from {Refusals.MODEL_ID_FIELD} and engine.source.",
        "import_path": Refusals.FROM_EXT,
        **dict.fromkeys(("base_url", "model_api_key_name", "skip_model_parsing"), Refusals.FROM_SERVICE),
        **dict.fromkeys(("n_concurrent", "concurrency_group"), Refusals.ONE_AGENT),
        **dict.fromkeys(("skills", "mcp_servers"), Refusals.TOOLS),
        **dict.fromkeys(("resume_trajectory", "load_trajectory"), Refusals.OTHER_SESSION),
    }
    runs_on_host: ClassVar[bool] = True
    """The agent runs in Harbor's own process on this host; an installed agent runs inside each trial
    container, on Docker's bridge network."""
    api_base_kwarg: ClassVar[bool] = False
    """The agent reads the endpoint from ``kwargs.api_base`` (Terminus-2); others take it from their
    env (OPENAI_* plus litellm's HOSTED_VLLM_API_BASE)."""
    # The agent env variables quark-eval sets from the service: endpoint and key.
    OWNED_ENV: ClassVar[re.Pattern[str]] = re.compile(r".*_(API_KEY|API_BASE|BASE_URL)")
    # AgentConfig timeouts in seconds; override_timeout_sec replaces each task's own agent timeout.
    TIMEOUT_KEYS: ClassVar[tuple[str, ...]] = ("override_timeout_sec", "override_setup_timeout_sec", "max_timeout_sec")

    env: dict[str, str] | None = None
    """Environment of the agent; the endpoint and key variables (*_API_KEY, *_API_BASE, *_BASE_URL) are quark-eval's,
    and any other secret-named one is a ${VAR} reference."""
    override_timeout_sec: float | None = None
    """Replaces each task's own agent timeout, in seconds."""
    override_setup_timeout_sec: float | None = None
    """Replaces each task's agent setup timeout, in seconds."""
    max_timeout_sec: float | None = None
    """Caps each task's agent timeout, in seconds."""
    model_api_format: (
        Literal[
            "openai_chat_completions",
            "openai_responses",
            "anthropic_messages",
            "google_generate_content",
            "bedrock_converse",
        ]
        | None
    ) = None
    """Inference API format of the endpoint."""
    include_logs: list[str] | None = None
    """Agent log files to keep (globs); default: all."""
    exclude_logs: list[str] | None = None
    """Agent log files to drop (globs), after include_logs."""
    extra_allowed_hosts: list[str] | None = None
    """Hosts added to the agent's network allowlist while it runs."""

    @model_validator(mode="after")
    def _env_endpoint_is_the_services(self) -> _Agent:
        for key in self.env or {}:
            if self.OWNED_ENV.fullmatch(key):
                raise ValueError(f"agents[0].env.{key} {Refusals.FROM_SERVICE}")
        self.refuse_literal_secrets("agents[0].env", self.env)
        return self

    def kwargs_dump(self) -> dict[str, Any]:
        """The agent's kwargs as job.yaml takes them: the ones set."""
        kwargs = getattr(self, "kwargs", None)
        return kwargs.model_dump(exclude_none=True) if kwargs is not None else {}


class Terminus2Agent(_Agent):
    """Terminus-2, Terminal-Bench's reference agent (the default)."""

    api_base_kwarg: ClassVar[bool] = True
    name: Literal["terminus-2"]
    """terminus-2."""
    kwargs: Terminus2Kwargs | None = None
    """Terminus-2's options."""


class MiniSweAgent(_Agent):
    """mini-swe-agent, installed in each trial container (Terminal-Bench 4.0's protocol)."""

    runs_on_host: ClassVar[bool] = False
    name: Literal["mini-swe-agent"]
    """mini-swe-agent."""
    kwargs: MiniSweAgentKwargs
    """mini-swe-agent's options; version is required."""


class OracleAgent(_Agent):
    """Harbor's oracle: applies each task's reference solution, with no model (checks the setup)."""

    refused: ClassVar[dict[str, str]] = {
        **_Agent.refused,
        "kwargs": "the oracle takes none: it calls no model.",
        "model_api_format": "is the API format of a model, and the oracle calls no model.",
    }
    name: Literal["oracle"]
    """oracle."""


HarborAgent = Annotated[Terminus2Agent | MiniSweAgent | OracleAgent, Field(discriminator="name")]
"""``agents[0]``: an agent quark-eval has a section for. Another Harbor agent is refused until it has one."""


class HarborArgs(BackendArgs):
    """``harbor run -c job.yaml``: every key is a ``JobConfig`` name at the pinned Harbor, except
    the dataset filters, which are ``DatasetConfig`` names applied to each dataset of the
    workload, and ``yes``, a ``harbor run`` flag. The ``harbor run`` flags that set something
    job.yaml covers are refused, each naming the key that sets it."""

    upstream: ClassVar[tuple[Upstream, ...]] = (
        ClickCommand("harbor.cli.main", "app", ("run",), prog="harbor"),
        PydanticModel("harbor.models.job.config", "JobConfig"),
        PydanticModel("harbor.models.job.config", "DatasetConfig"),
    )
    checked_against: ClassVar[str] = "0.25.0 @ 00dc6a7003be"
    TIMEOUT_MULTIPLIERS: ClassVar[tuple[str, ...]] = (
        "timeout_multiplier",
        "agent_timeout_multiplier",
        "verifier_timeout_multiplier",
        "agent_setup_timeout_multiplier",
        "environment_build_timeout_multiplier",
    )
    # The fields that are JobConfig sections; the dataset filters are DatasetConfig's, applied to
    # each dataset, and `yes` is a `harbor run` flag.
    JOB_FIELDS: ClassVar[tuple[str, ...]] = (
        "n_attempts",
        "n_concurrent_trials",
        "quiet",
        "debug",
        "skip_credential_checks",
        *TIMEOUT_MULTIPLIERS,
        "retry",
        "environment",
        "verifier",
        "agents",
    )
    DATASET_FIELDS: ClassVar[tuple[str, ...]] = ("n_tasks", "task_names", "exclude_task_names")
    refused: ClassVar[dict[str, str]] = {
        # Set by quark-eval.
        "config": "is the job.yaml quark-eval generates.",
        **dict.fromkeys(("job_name", "job-name"), "is set by quark-eval: one job per workload."),
        **dict.fromkeys(("jobs_dir", "jobs-dir"), "is set by quark-eval: results go under output_dir."),
        **dict.fromkeys(
            (
                "datasets", "tasks", "path", "name", "version", "ref", "registry_url", "registry_path", "repo",
                "dataset", "task", "registry-url", "registry-path", "task-git-url", "task-git-commit",
            ),
            Refusals.FROM_TASKS,
        ),
        **dict.fromkeys(("overwrite", "download_dir"), "is set by quark-eval: datasets go under the workdir."),
        **dict.fromkeys(
            ("model", "base-url", "api-key-name", "skip-model-parsing-and-provider-mapping", "sm"),
            Refusals.FROM_SERVICE,
        ),
        **dict.fromkeys(
            ("agent", "agent-import-path"), "replaces the generated agent and drops its endpoint; set agents[0].name."
        ),
        **dict.fromkeys(
            ("environment-import-path", "verifier-import-path", "plugin", "pk", "plugin-kwarg"), Refusals.FROM_EXT
        ),
        **dict.fromkeys(("dry-run", "print-config"), "is quark-eval's own: run quark-eval with --dry-run."),
        **dict.fromkeys(("disable-verification", "install-only", "install_only"), Refusals.NOTHING_TO_SCORE),
        **dict.fromkeys(
            (
                "upload", "launch", "public", "private", "share", "share-user", "org", "use-static-ip",
                "credential-mode", "one-off-secret", "stored-secret", "no-secrets", "registry-secret",
            ),
            Refusals.HUB,
        ),
        # Changes the task, the agent, or the score.
        **dict.fromkeys(
            ("extra_instructions", "extra_instruction_paths", "extra-instruction", "extra-instruction-path"),
            "changes every task's instruction; " + Refusals.NOT_SUPPORTED,
        ),
        "metrics": "replaces Harbor's score; quark-eval reports Harbor's own.",
        **dict.fromkeys(("diff", "source_jobs"), "derives the job from another job; " + Refusals.NOT_SUPPORTED),
        **dict.fromkeys(
            (
                "user_agent", "user-agent", "user-model", "uk", "user-agent-kwarg", "user-persona-path",
                "user-prompt-template-path", "bridge", "bridge-prompt-path", "bk", "bridge-kwarg",
            ),
            "runs a simulated user, which Terminal-Bench does not use; " + Refusals.NOT_SUPPORTED,
        ),
        **dict.fromkeys(("resume-trajectory", "load-trajectory"), Refusals.OTHER_SESSION),
        **dict.fromkeys(("mcp-config", "skill", "skills"), Refusals.TOOLS),
        "n-concurrent-agents": Refusals.ONE_AGENT,
        **dict.fromkeys(
            ("artifacts", "artifact"), "copies files out of the trial containers; " + Refusals.NOT_SUPPORTED
        ),
        **dict.fromkeys(
            (
                "export-traces", "no-export-traces", "export-sharegpt", "no-export-sharegpt", "export-episodes",
                "export-push", "no-export-push", "export-repo", "export-instruction-metadata",
                "no-export-instruction-metadata", "export-verifier-metadata", "no-export-verifier-metadata",
            ),
            "exports the job's traces as a dataset; " + Refusals.NOT_SUPPORTED,
        ),
        "env-file": Refusals.OUTSIDE_CONFIG.replace("inline it", "set args.environment.env"),
        **dict.fromkeys(("stream", "no-stream"), HarborEnvironment.refused["stream"]),
        **dict.fromkeys(("ek", "environment-kwarg"), HarborEnvironment.refused["kwargs"]),
        "override-tpu": HarborEnvironment.refused["override_tpu"],
        "verifier-kwarg": HarborVerifier.refused["kwargs"],
        # Set in job.yaml through args.
        "n-attempts": Refusals.in_args("n_attempts"),
        "n-concurrent": Refusals.in_args("n_concurrent_trials"),
        "silent": Refusals.in_args("quiet"),
        "skip-credential-checks": Refusals.in_args("skip_credential_checks"),
        **{name.replace("_", "-"): Refusals.in_args(name) for name in TIMEOUT_MULTIPLIERS},
        "max-retries": Refusals.in_args("retry.max_retries"),
        "retry-include": Refusals.in_args("retry.include_exceptions"),
        "retry-exclude": Refusals.in_args("retry.exclude_exceptions"),
        **dict.fromkeys(("ak", "agent-kwarg"), Refusals.in_args("agents[0].kwargs")),
        "effort": Refusals.in_args("agents[0].kwargs.reasoning_effort"),
        "api-format": Refusals.in_args("agents[0].model_api_format"),
        **dict.fromkeys(("ae", "agent-env"), Refusals.in_args("agents[0].env")),
        "allow-agent-host": Refusals.in_args("agents[0].extra_allowed_hosts"),
        "agent-include-logs": Refusals.in_args("agents[0].include_logs"),
        "agent-exclude-logs": Refusals.in_args("agents[0].exclude_logs"),
        "env": Refusals.in_args("environment.type"),
        "allow-environment-host": Refusals.in_args("environment.extra_allowed_hosts"),
        **dict.fromkeys(("force-build", "no-force-build"), Refusals.in_args("environment.force_build")),
        **dict.fromkeys(("delete", "no-delete"), Refusals.in_args("environment.delete")),
        "cpus": Refusals.in_args("environment.cpu_enforcement_policy"),
        "memory": Refusals.in_args("environment.memory_enforcement_policy"),
        **{f"override-{key}": Refusals.in_args(f"environment.override_{key.replace('-', '_')}")
           for key in ("cpus", "memory-mb", "storage-mb", "gpus")},
        **dict.fromkeys(("mounts", "mounts-json"), Refusals.in_args("environment.mounts")),
        "extra-docker-compose": Refusals.in_args("environment.extra_docker_compose"),
        **dict.fromkeys(("ve", "verifier-env"), Refusals.in_args("verifier.env")),
        "verifier-include-logs": Refusals.in_args("verifier.include_logs"),
        "verifier-exclude-logs": Refusals.in_args("verifier.exclude_logs"),
        "allow-verifier-host": Refusals.in_args("verifier.extra_allowed_hosts"),
        "enable-verification": "is Harbor's default; verification always runs.",
        "n-tasks": Refusals.in_args("n_tasks"),
        "include-task-name": Refusals.in_args("task_names"),
        "exclude-task-name": Refusals.in_args("exclude_task_names"),
    }  # fmt: skip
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
        "d": "dataset",
        "t": "task",
        "i": "include-task-name",
        "x": "exclude-task-name",
        "l": "n-tasks",
    }

    n_attempts: int | None = Field(None, ge=1)
    """Trials per task (at least 1)."""
    n_concurrent_trials: int | None = Field(None, ge=1)
    """Trials run at once (at least 1); each task's CPU/memory limits times this must fit the host."""
    quiet: bool | None = None
    """Suppress Harbor's per-trial progress output."""
    debug: bool | None = None
    """Harbor debug logging."""
    skip_credential_checks: bool | None = None
    """Defer the agent's credential checks to when it runs."""
    timeout_multiplier: float | None = None
    """Scales every task timeout."""
    agent_timeout_multiplier: float | None = None
    """Scales the agent timeout only."""
    verifier_timeout_multiplier: float | None = None
    """Scales the verifier timeout only."""
    agent_setup_timeout_multiplier: float | None = None
    """Scales the agent setup timeout only."""
    environment_build_timeout_multiplier: float | None = None
    """Scales the environment build timeout only."""
    retry: HarborRetry | None = None
    """Harbor's RetryConfig."""
    environment: HarborEnvironment | None = None
    """Harbor's EnvironmentConfig."""
    verifier: HarborVerifier | None = None
    """Harbor's VerifierConfig."""
    agents: list[HarborAgent] | None = None
    """Exactly one agent: terminus-2 (the default), mini-swe-agent or oracle, with its options."""
    n_tasks: int | None = Field(None, ge=1)
    """Run only the first this many tasks of each dataset (at least 1)."""
    task_names: list[str] | None = None
    """Run only the tasks matching these names (globs), in each dataset."""
    exclude_task_names: list[str] | None = None
    """Skip the tasks matching these names (globs), in each dataset."""
    yes: bool | None = None
    """Answer Harbor's prompts with yes (harbor run --yes), e.g. to pass a task's host variables in."""

    @model_validator(mode="after")
    def _one_agent(self) -> HarborArgs:
        if self.agents is not None and len(self.agents) != 1:
            raise ValueError("agents takes exactly one agent; a workload binds one service.")
        return self

    @property
    def agent(self) -> Terminus2Agent | MiniSweAgent | OracleAgent:
        return self.agents[0] if self.agents else Terminus2Agent(name="terminus-2")

    def job_fields(self) -> dict[str, Any]:
        """The job.yaml sections set, in JobConfig shape; agents are written by the adapter."""
        return self.model_dump(include=set(self.JOB_FIELDS) - {"agents"}, exclude_none=True)

    def dataset_fields(self) -> dict[str, Any]:
        """The filters set, in DatasetConfig shape, for each ``datasets[]`` entry."""
        return self.model_dump(include=set(self.DATASET_FIELDS), exclude_none=True)


@dataclass(frozen=True)
class HarborDataset:
    """One entry of a workload's ``tasks``: a Harbor dataset, a local directory or a registry name."""

    task: str

    TERMINAL_BENCH: ClassVar[str] = "terminal-bench/"
    EXAMPLE: ClassVar[str] = "terminal-bench/terminal-bench-2-1"
    # A registry dataset: ``name`` or ``org/name``, optionally ``@ref`` (a version or git ref).
    REGISTRY_NAME: ClassVar[re.Pattern[str]] = re.compile(
        r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)?(@[A-Za-z0-9._+-]+)?"
    )
    OTHER_NOTE: ClassVar[str] = (
        "harbor: quark-eval is validated only for Terminal-Bench (terminal-bench/*), 2.x with terminus-2 "
        "and 4.0 with mini-swe-agent. {dataset!r} runs, "
        "but its score depends on that dataset's verifier, and Harbor adapters of other benchmarks are "
        "not comparable to their native harnesses."
    )

    @property
    def is_local(self) -> bool:
        """A dataset directory, told by the shape of the name alone, never by what exists: absolute,
        ``~/...``, or starting with ``./`` or ``../``. Anything else is a registry name. So the
        answer does not depend on the working directory, and is the same when the result is parsed."""
        return Path(self.task).expanduser().is_absolute() or self.task.split("/", 1)[0] in {".", ".."}

    @property
    def source(self) -> str:
        """The dataset name Harbor records on each trial (``source``): the dataset directory's name."""
        if self.is_local:
            return Path(self.task).expanduser().resolve().name
        # harbor download (export mode) writes <out>/<last name component>/<task>/.
        return self.task.split("@", 1)[0].split("/")[-1]

    @property
    def note(self) -> str | None:
        """Why the dataset's score may not compare with Terminal-Bench's; None for Terminal-Bench."""
        return None if self.task.startswith(self.TERMINAL_BENCH) else self.OTHER_NOTE.format(dataset=self.task)

    def path(self, workdir: Path) -> str:
        """Where Harbor reads the dataset: the directory, or where ``harbor download`` put it."""
        if self.is_local:
            return str(Path(self.task).expanduser().absolute())
        return str((workdir / HarborJob.DATASETS_DIR / self.source).absolute())

    def n_tasks(self, workdir: Path) -> int | None:
        """The dataset's tasks (directories with a ``task.toml``); None when it cannot be read."""
        path = Path(self.path(workdir))
        if not path.is_dir():
            return None
        return sum(1 for child in path.iterdir() if (child / "task.toml").is_file())

    def check(self) -> None:
        if self.is_local and not Path(self.task).expanduser().is_dir():
            raise ValueError(f"harbor: task {self.task!r} names a dataset directory that does not exist.")
        if self.is_local:
            return
        if not self.REGISTRY_NAME.fullmatch(self.task):
            raise ValueError(
                f"harbor: task {self.task!r} is neither a dataset directory (absolute, ~/..., ./... or ../...) "
                f"nor a Harbor registry name such as {self.EXAMPLE!r} (org/name[@ref])."
            )
        if Path(self.task).is_dir():
            raise ValueError(
                f"harbor: task {self.task!r} is a Harbor registry name, and a directory of that name exists here: "
                f"write ./{self.task} for the directory."
            )

    @classmethod
    def all_of(cls, wl: Workload) -> list[HarborDataset]:
        """The workload's datasets, each checked, and none sharing the name Harbor reports results by."""
        datasets = [cls(task) for task in wl.tasks]
        for dataset in datasets:
            dataset.check()
        sources = [d.source for d in datasets]
        shared = sorted({s for s in sources if sources.count(s) > 1})
        if shared:
            raise ValueError(
                f"harbor: tasks {wl.tasks} share the Harbor dataset name(s) {shared}, which Harbor reports "
                "results by; run them as separate workloads."
            )
        return datasets


class HarborJob:
    """The one Harbor job a workload runs, in its workdir: the ``job.yaml`` quark-eval writes from the
    workload's args and the model's endpoint, and the ``harbor`` commands that run it."""

    # The code the ``harbor`` console script runs (entry point harbor.cli.main:app, a typer app).
    MAIN: ClassVar[str] = "from harbor.cli.main import app; app()"
    CONFIG: ClassVar[str] = "job.yaml"
    DATASETS_DIR: ClassVar[str] = "datasets"
    JOBS_DIR: ClassVar[str] = "jobs"
    # Harbor's EnvironmentConfig has no extra_hosts, so an installed agent's container is told the
    # host's name (DockerBridgeNetwork.HOSTS_ENTRY) by a compose overlay on Harbor's ``main`` service.
    HOST_GATEWAY_COMPOSE: ClassVar[str] = "compose_host_gateway.yaml"
    # Harbor rejects hosted_vllm agents that break these at trial start, after Docker setup
    # (harbor.llms.utils.validate_hosted_vllm_model_config); checked here before any trial runs.
    HOSTED_VLLM_ID: ClassVar[re.Pattern[str]] = re.compile(r"[A-Za-z0-9._-]{1,64}")
    HOSTED_VLLM_MODEL_INFO: ClassVar[tuple[str, ...]] = (
        "max_input_tokens",
        "max_output_tokens",
        "input_cost_per_token",
        "output_cost_per_token",
    )

    def __init__(self, wl: Workload, workdir: Path, python: Path) -> None:
        self.wl = wl
        self.workdir = workdir
        self.python = python
        self.args = HarborArgs.parse(wl)
        self.datasets = [HarborDataset(task) for task in wl.tasks]

    @property
    def config_path(self) -> Path:
        # Absolute: the broker writes it from its own cwd; Harbor reads it from the workdir.
        return (self.workdir / self.CONFIG).absolute()

    @property
    def host_gateway_path(self) -> Path:
        return (self.workdir / self.HOST_GATEWAY_COMPOSE).absolute()

    @property
    def job_dir(self) -> Path:
        return self.workdir / self.JOBS_DIR / self.wl.name

    @property
    def harbor_cli(self) -> Path:
        return self.python.parent / "harbor"

    def argvs(self) -> list[list[str]]:
        """One ``harbor download`` per registry dataset, then the one ``harbor run``."""
        harbor = [str(self.python), "-c", self.MAIN]
        downloads = [
            [*harbor, "download", d.task, "--output-dir", self.DATASETS_DIR] for d in self.datasets if not d.is_local
        ]
        yes = ["--yes"] if self.args.yes else []
        return [*downloads, [*harbor, "run", "--config", str(self.config_path), *yes]]

    def config(self, served: ServedEndpoint) -> str:
        """The Harbor JobConfig for the workload: quark-eval-owned fields plus the args."""
        if not served.model:
            raise ValueError(f"harbor: set {Refusals.MODEL_ID_FIELD} to the served model name.")
        if LiteLLM(served).provider == "hosted_vllm":
            self.check_hosted_vllm(served.model, self.args.agent)
        filters = self.args.dataset_fields()
        job: dict[str, Any] = {
            "job_name": self.wl.name,
            "jobs_dir": self.JOBS_DIR,
            **self.args.job_fields(),
            "datasets": [{"path": d.path(self.workdir), **filters} for d in self.datasets],
            "agents": [self.agent_block(served)],
        }
        if not self.args.agent.runs_on_host:
            environment = job.setdefault("environment", {})
            environment["extra_docker_compose"] = [
                *environment.get("extra_docker_compose", []),
                str(self.host_gateway_path),
            ]
        return str(yaml.safe_dump(job, sort_keys=False))

    def generated_files(self, served: ServedEndpoint) -> dict[Path, str]:
        """The files quark-eval writes for the run phase: job.yaml, and an installed agent's host-gateway overlay."""
        files = {self.config_path: self.config(served)}
        if not self.args.agent.runs_on_host:
            overlay = {"services": {"main": {"extra_hosts": [DockerBridgeNetwork.HOSTS_ENTRY]}}}
            files[self.host_gateway_path] = str(yaml.safe_dump(overlay, sort_keys=False))
        return files

    def agent_block(self, served: ServedEndpoint) -> dict[str, Any]:
        agent = self.args.agent
        block: dict[str, Any] = {
            "name": agent.name,
            "model_name": LiteLLM(served).model,
            "kwargs": self.agent_kwargs(served),
        }
        if agent.model_api_format is not None:
            block["model_api_format"] = agent.model_api_format
        for field in (*agent.TIMEOUT_KEYS, "include_logs", "exclude_logs"):
            if getattr(agent, field) is not None:
                block[field] = getattr(agent, field)
        hosts = list(agent.extra_allowed_hosts or [])
        host = urlsplit(served.url).hostname
        # Harbor merges these into the agent phase's allowlist, which a task's network policy may restrict.
        if not agent.runs_on_host and host and host not in hosts:
            hosts.append(host)
        if hosts:
            block["extra_allowed_hosts"] = hosts
        env = dict(agent.env or {})
        if not agent.api_base_kwarg:
            base = LiteLLM(served).api_base
            if base:
                env["OPENAI_BASE_URL"] = base
                env["OPENAI_API_BASE"] = base
                # litellm hosted_vllm ignores OPENAI_*; without this, requests go to api.openai.com.
                env["HOSTED_VLLM_API_BASE"] = base
            # A real key stays out of job.yaml (and dry-run output): Harbor resolves ``${VAR}``
            # from the run phase's environment, where the key is set.
            key_env = LiteLLM(served).key_env
            key = f"${{{key_env}}}" if served.api_key else "EMPTY"
            env[key_env] = key
            env.setdefault("OPENAI_API_KEY", key)
            env.setdefault("MSWEA_API_KEY", key)
        if env:
            block["env"] = env
        return block

    def agent_kwargs(self, served: ServedEndpoint) -> dict[str, Any]:
        agent = self.args.agent
        kwargs = agent.kwargs_dump()
        if agent.api_base_kwarg:
            kwargs.setdefault("api_base", LiteLLM(served).api_base)
        return kwargs

    @staticmethod
    def served(request: EvalRequest, wl: Workload) -> ServedEndpoint:
        """The model's endpoint: an api service's URL, or the server quark-eval launched for it."""
        endpoint = request.endpoint_for(wl)
        if not isinstance(endpoint, ServedEndpoint):
            raise ValueError(
                "harbor: needs a service that serves the model over an OpenAI-compatible API: engine.type: api, "
                "or a server quark-eval launches (engine.type: vllm)."
            )
        return endpoint

    @classmethod
    def check_hosted_vllm(cls, model_id: str, agent: Terminus2Agent | MiniSweAgent | OracleAgent) -> None:
        if not cls.HOSTED_VLLM_ID.fullmatch(model_id):
            raise ValueError(
                f"harbor: served model name {model_id!r} is not a valid Harbor hosted_vllm model name "
                "(1-64 letters, digits, '.', '-', '_'; no '/'). Serve the model under such a name "
                "(vllm --served-model-name Qwen3-8B) and set it as engine.id."
            )
        if not isinstance(agent, Terminus2Agent):
            return
        model_info = agent.kwargs_dump().get("model_info") or {}
        missing = [field for field in cls.HOSTED_VLLM_MODEL_INFO if model_info.get(field) is None]
        if missing:
            raise ValueError(
                f"harbor: terminus-2 with hosted_vllm needs model_info fields {missing} "
                f"(all of {list(cls.HOSTED_VLLM_MODEL_INFO)}) in args.agents[0].kwargs.model_info; "
                "use 0.0 for the costs of a self-hosted model."
            )


class HarborPins:
    """How a workload's benchmark, agent and images are pinned (``HarborBackend.pins``), and what a
    finished job observed of them (``BackendRun.observed_pins``), from Harbor's ``lock.json``.

    - **benchmark**: ``ref`` for a registry dataset with ``@ref``, ``digest`` for a dataset directory
      (over its task digests, known after the run), ``unpinned`` for a registry dataset without
      ``@ref``; each task Harbor ran is in ``detail.tasks``.
    - **agent**: ``lock`` for an agent in Harbor's own process (the backend's venv: the harness's
      digest, with the agent's name and the ``harbor`` package's version, as every agent benchmark
      says which agent ran), ``unpinned`` for mini-swe-agent, which Harbor installs in each trial
      container.
    - **images**: ``unpinned``; Harbor does not record the digests of the images it builds or pulls.
    """

    NO_REF: ClassVar[str] = "no @ref on {datasets}: Harbor runs the version the registry serves"
    MIXED: ClassVar[str] = "the workload's datasets are pinned in different ways"
    NO_DIGEST: ClassVar[str] = "Harbor's lock.json records no task digest for the dataset directories"
    USERS_INTERPRETER: ClassVar[str] = "the agent runs from an interpreter of the user's own"
    INSTALLED: ClassVar[str] = (
        "Harbor installs mini-swe-agent in each trial container, with the latest litellm, uv and Python 3.12 "
        "patch; only its version is recorded (QUARK-1704)"
    )
    IMAGES: ClassVar[str] = "Harbor builds or pulls each task's images on this host; their digests are not recorded"

    def __init__(
        self,
        args: HarborArgs,
        datasets: list[HarborDataset],
        venv_lock: str | None = None,
        harbor_version: str | None = None,
    ) -> None:
        self.args = args
        self.datasets = datasets
        self.venv_lock = venv_lock
        self.harbor_version = harbor_version

    @staticmethod
    def dataset(dataset: HarborDataset) -> Pin:
        if dataset.is_local:
            return Pin.digest()
        if "@" in dataset.task:
            return Pin.ref(dataset.task)
        return Pin.unpinned(HarborPins.NO_REF.format(datasets=[dataset.task]))

    def benchmark(self) -> Pin:
        pins = {d.task: self.dataset(d) for d in self.datasets}
        unpinned = [task for task, pin in pins.items() if pin.kind is PinKind.UNPINNED]
        if unpinned:
            return Pin.unpinned(self.NO_REF.format(datasets=unpinned))
        kinds = {pin.kind for pin in pins.values()}
        if len(kinds) > 1:
            return Pin.recorded(self.MIXED, kinds={task: pin.kind.value for task, pin in pins.items()})
        if len(pins) == 1:
            return next(iter(pins.values()))
        if kinds == {PinKind.REF}:
            return Pin.combined(PinKind.REF, {task: str(pin.value) for task, pin in pins.items()})
        return Pin.digest()

    def agent(self) -> Pin:
        agent = self.args.agent
        if isinstance(agent, MiniSweAgent):
            return Pin.unpinned(self.INSTALLED, version_requested=agent.kwargs.version)
        if not self.venv_lock:
            return Pin.unpinned(self.USERS_INTERPRETER)
        version = {"version": self.harbor_version} if self.harbor_version else {}
        return Pin.lock(self.venv_lock, agent=agent.name, package="harbor", **version)

    def declared(self) -> dict[Layer, Pin]:
        return {Layer.BENCHMARK: self.benchmark(), Layer.AGENT: self.agent(), Layer.IMAGES: Pin.unpinned(self.IMAGES)}

    def observed(self, job_lock: dict[str, Any], trials: list[dict[str, Any]]) -> dict[Layer, Pin]:
        tasks = HarborJobResult.task_locks(job_lock)
        declared = self.benchmark()
        if declared.kind is PinKind.DIGEST:
            digests = {f"{t['source']}/{t['name']}" if t.get("source") else t["name"]: t["digest"] for t in tasks}
            benchmark = (
                Pin.combined(PinKind.DIGEST, digests, tasks=tasks)
                if digests
                else Pin.recorded(self.NO_DIGEST, tasks=tasks)
            )
        else:
            benchmark = Pin(kind=declared.kind, reason=declared.reason, detail={"tasks": tasks})
        found = {Layer.BENCHMARK: benchmark}
        if isinstance(self.args.agent, MiniSweAgent):
            # The version Harbor found installed in each trial container (``uv tool list``), once each.
            installed = sorted({str((t.get("agent_info") or {}).get("version")) for t in trials})
            found[Layer.AGENT] = Pin.unpinned(self.INSTALLED, version_installed=installed)
        return found


class LeaderboardPolicy:
    """Whether a dataset's score may be compared with a leaderboard: an allowlist, since a score is
    comparable only to the setup a published one was reproduced with.

    Only a dataset ref whose Harbor numbers were reproduced against a published model card
    (``REPRODUCED``, with ``@<ref>``, none yet), run by Terminus-2 with nothing changed: no
    ``extra_args``, and no args but the trial count, the concurrency and Harbor's output, with at
    least ``MIN_ATTEMPTS`` trials per task. Anything else, including a key added later, is not
    comparable. ``resolved`` is Harbor's ``config.json`` when the job wrote one, else the
    workload's job.yaml fields.
    """

    REPRODUCED: ClassVar[frozenset[str]] = frozenset()
    """The registry dataset refs (``org/name@ref``) reproduced against a model card; each needs that
    run cited where it is added."""
    FREE_ARGS: ClassVar[frozenset[str]] = frozenset({"n_attempts", "n_concurrent_trials", "quiet", "debug", "yes"})
    """The args a comparable run may set: they change neither the task, the agent nor its budget."""
    # Terminus-2's kwargs that only describe the served model. collect_rollout_details is not one:
    # it adds token ids and logprobs to the model requests.
    FREE_KWARGS: ClassVar[frozenset[str]] = frozenset({"model_info"})
    MIN_ATTEMPTS: ClassVar[int] = 5

    def __init__(self, resolved: dict[str, Any], args: HarborArgs, extra_args: list[str]) -> None:
        self.resolved = resolved
        self.args = args
        self.extra_args = extra_args

    @classmethod
    def of(cls, job: HarborJob) -> LeaderboardPolicy:
        """The policy for a finished ``job``: Harbor's resolved ``config.json``, or the args if absent."""
        path = job.job_dir / "config.json"
        resolved = (
            dict(json.loads(path.read_text(encoding="utf-8")))
            if path.is_file()
            else job.args.model_dump(include=set(HarborArgs.JOB_FIELDS), exclude_none=True)
        )
        return cls(resolved, job.args, job.wl.extra_args)

    @property
    def agent(self) -> dict[str, Any]:
        agents = self.resolved.get("agents") or [{}]
        return dict(agents[0])

    @property
    def n_attempts(self) -> int:
        return int(self.resolved.get("n_attempts", 1))

    def comparable(self, dataset: HarborDataset) -> bool:
        if dataset.task not in self.REPRODUCED or self.extra_args:
            return False
        if set(self.args.model_dump(exclude_none=True)) - self.FREE_ARGS - {"agents"}:
            return False
        agent = self.args.agent
        if not isinstance(agent, Terminus2Agent) or agent.model_dump(exclude_none=True).keys() - {"name", "kwargs"}:
            return False
        if agent.kwargs_dump().keys() - self.FREE_KWARGS:
            return False
        return self.agent.get("name", "terminus-2") == "terminus-2" and self.n_attempts >= self.MIN_ATTEMPTS


class HarborJobResult:
    """A finished Harbor job, read from its directory: Harbor's score per dataset, each trial's
    outcome, and the Harbor build and task versions of the run (Harbor's ``lock.json``)."""

    # Trial outcomes. A trial with a reward counts by it, as in Harbor's score; one without a
    # reward counts as 0 there. Without a reward, a timeout or a model error is the model's
    # outcome; anything else (environment start, setup, cancellation) is the host's.
    TIMEOUTS: ClassVar[frozenset[str]] = frozenset({"AgentTimeoutError", "VerifierTimeoutError"})
    MODEL_ERRORS: ClassVar[frozenset[str]] = frozenset({"ContextLengthExceededError", "OutputLengthExceededError"})
    OUTCOMES: ClassVar[tuple[str, ...]] = ("pass", "fail", "timeout", "model_error", "not_scorable")

    def __init__(self, job: HarborJob) -> None:
        self.job = job

    def backend_run(self) -> BackendRun:
        job, job_dir = self.job, self.job.job_dir
        result = self.read(job.job_dir)
        if isinstance(result, str):
            return BackendRun(backend={"name": HarborBackend.name}, status="failed", error=result)
        # extra_args may change these settings, so prefer the config Harbor resolved.
        policy = LeaderboardPolicy.of(job)
        job_lock: dict[str, Any] = {}
        if (job_dir / "lock.json").is_file():
            job_lock = json.loads((job_dir / "lock.json").read_text(encoding="utf-8"))
        lock = job_lock.get("harbor") or {}
        # Path.glob, not a glob of the whole path: a job dir named ``run[1]`` is a literal name.
        trials = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(job_dir.glob("*/result.json"))]
        results: list[TaskResult] = []
        datasets: dict[str, dict[str, Any]] = {}
        errors: list[str] = []
        uncounted: list[str] = []
        for dataset in job.datasets:
            n_tasks = dataset.n_tasks(job.workdir)
            parsed = self.dataset(
                result, [t for t in trials if t.get("source") == dataset.source], dataset.source, n_tasks
            )
            if isinstance(parsed, str):
                errors.append(f"{dataset.task}: {parsed}")
                continue
            if not n_tasks:
                uncounted.append(f"{dataset.task} (read from {dataset.path(job.workdir)})")
            task_result, detail = parsed
            task_result.task = dataset.task
            results.append(task_result)
            detail["leaderboard_comparable"] = policy.comparable(dataset)
            if dataset.note:
                detail["note"] = dataset.note
            datasets[dataset.task] = detail
        jobs_dir = job_dir.parent
        stats = result.get("stats") or {}
        extension: dict[str, Any] = {
            "agent": policy.agent.get("name", "terminus-2"),
            "n_attempts": policy.n_attempts,
            "job_dir": str(job_dir),
            "viewer": {
                "jobs_dir": str(jobs_dir),
                "job_name": job_dir.name,
                "command": HarborBackend.viewer_command(jobs_dir, job.harbor_cli),
            },
            "tokens": {k: stats.get(k) for k in ("n_input_tokens", "n_cache_tokens", "n_output_tokens", "cost_usd")},
            "datasets": datasets,
        }
        notes = self._notes(datasets, uncounted)
        if notes:
            extension["warning"] = " ".join(notes)
            for note in notes:
                warnings.warn(PartialResultWarning(note), stacklevel=2)
        return BackendRun(
            backend={"name": HarborBackend.name, "version": lock.get("version")},
            status="failed" if errors else "completed",
            error="; ".join(errors) or None,
            results=results,
            extensions={HarborBackend.name: extension},
            raw_backend_output_ref=str(job_dir / "result.json"),
            observed_pins=HarborPins(job.args, job.datasets).observed(job_lock, trials),
        )

    @staticmethod
    def _notes(datasets: dict[str, dict[str, Any]], uncounted: list[str]) -> list[str]:
        """What the result stands for less than it looks: trials that failed on the host before a
        reward, which Harbor's score counts as 0, and datasets whose tasks could not be counted."""
        notes: list[str] = []
        host_failures = {name: exc for d in datasets.values() for name, exc in d["not_scorable"].items()}
        if host_failures:
            notes.append(
                f"harbor: {len(host_failures)} trial(s) failed on the host before a reward "
                f"({sorted(set(host_failures.values()))}); Harbor's score counts them as 0. "
                "See extensions.harbor.datasets.<task>.not_scorable."
            )
        if uncounted:
            notes.append(
                f"harbor: could not count the tasks of {uncounted}, so n_samples.original is the number of "
                "tasks that ran, not the dataset's."
            )
        return notes

    @staticmethod
    def read(job_dir: Path) -> dict[str, Any] | str:
        """A finished job's ``result.json`` (the same file in Harbor's and Pier's job directory, Pier
        being a Harbor fork), or an error string."""
        result_path = job_dir / "result.json"
        if not result_path.is_file():
            return f"no result.json at {result_path}"
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not result.get("finished_at"):
            return f"the job did not finish ({result_path} has no finished_at)"
        return dict(result)

    @classmethod
    def dataset(
        cls, result: dict[str, Any], trials: list[dict[str, Any]], source: str, n_tasks: int | None
    ) -> tuple[TaskResult, dict[str, Any]] | str:
        """One dataset of the job → its TaskResult (Harbor's metrics) and extension detail, or an error.
        ``n_samples``: the dataset's tasks (``n_tasks``), and those of them that ran, each once,
        whatever ``n_attempts``. When the directory cannot be read (``n_tasks`` None or 0),
        ``original`` is the number that ran, and the caller says so."""
        if not trials:
            return f"no trials of dataset {source!r} in the job"
        outcomes = {t["trial_name"]: cls.outcome(t) for t in trials}
        counts = {cls_: sum(1 for o in outcomes.values() if o == cls_) for cls_ in cls.OUTCOMES}
        not_scorable = {
            t["trial_name"]: (t.get("exception_info") or {}).get("exception_type") or "no verifier result"
            for t in trials
            if outcomes[t["trial_name"]] == "not_scorable"
        }
        if counts["not_scorable"] == len(trials):
            return f"every trial failed on the host before a reward: {not_scorable}"
        # Harbor keys each eval ``<agent>__<model>__<dataset>`` (``harbor/job.py``).
        evals = [
            s for key, s in ((result.get("stats") or {}).get("evals") or {}).items() if key.split("__")[-1] == source
        ]
        metrics = [Metric(name=n, value=float(v)) for s in evals for m in s.get("metrics") or [] for n, v in m.items()]
        for s in evals:
            for k, value in sorted((s.get("pass_at_k") or {}).items(), key=lambda kv: int(kv[0])):
                metrics.append(Metric(name=f"pass@{k}", value=float(value)))
        if not metrics:
            return f"Harbor reported no metrics for dataset {source!r}"
        exception_stats: dict[str, list[str]] = {}
        for s in evals:
            for exc, names in (s.get("exception_stats") or {}).items():
                exception_stats.setdefault(exc, []).extend(names)
        summarizations = [
            ((t.get("agent_result") or {}).get("metadata") or {}).get("summarization_count") for t in trials
        ]
        detail: dict[str, Any] = {
            "counts": counts,
            "passed_trials": sorted(n for n, o in outcomes.items() if o == "pass"),
            "not_scorable": not_scorable,
            "exception_stats": exception_stats,
        }
        if any(s is not None for s in summarizations):
            detail["summarization_count"] = sum(s or 0 for s in summarizations)
        ran = {t.get("task_name") or t["trial_name"] for t in trials}
        task_result = TaskResult(
            task="",
            request_type="executable_test",
            n_samples={"original": n_tasks or len(ran), "effective": len(ran)},
            metrics=metrics,
        )
        return task_result, detail

    @classmethod
    def outcome(cls, trial: dict[str, Any]) -> str:
        exception = (trial.get("exception_info") or {}).get("exception_type")
        reward = ((trial.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        if reward is not None:
            return "pass" if reward == 1 else "fail"
        if exception in cls.TIMEOUTS:
            return "timeout"
        if exception in cls.MODEL_ERRORS:
            return "model_error"
        return "not_scorable"

    @staticmethod
    def task_locks(job_lock: dict[str, Any]) -> list[dict[str, Any]]:
        """The task versions that ran, from Harbor's ``lock.json`` (``TaskLock``), once per task digest.

        A registry dataset without ``@ref`` resolves to its latest version, so this is the record
        of which task files a run used.
        """
        keys = ("name", "source", "version", "type", "digest", "git_url", "git_commit_id")
        tasks: dict[str, dict[str, Any]] = {}
        for trial in job_lock.get("trials") or []:
            task = trial.get("task") or {}
            if task.get("digest"):
                tasks.setdefault(task["digest"], {k: task[k] for k in keys if task.get(k) is not None})
        return sorted(tasks.values(), key=lambda t: (t.get("source") or "", t["name"]))


class HarborBackend(BackendAdapter):
    name = "harbor"
    result_env = ("HARBOR_*",)  # Harbor's own settings go by its name
    unsupported_hosts = {
        "Windows": "Harbor runs every trial as Linux containers through docker compose, and quark-eval's "
        "Harbor backend is validated on Linux only.",
    }
    unsupported_runtimes = {
        "docker": "Harbor starts each trial's containers through docker compose on the host's Docker daemon, "
        "which a backend's own container does not reach.",
    }
    # Harbor requires Python >= 3.12; the lock next to this file pins the Harbor build.
    lock = Path(__file__).parent
    layers = frozenset({Layer.BENCHMARK, Layer.AGENT, Layer.IMAGES})
    args_model = HarborArgs
    info = BackendInfo(
        summary="Harbor: agentic benchmarks (Terminal-Bench 2.x and 4.0) where an agent drives a served model inside "
        "per-task Docker containers.",
        homepage="https://github.com/harbor-framework/harbor",
        docs="https://harborframework.com/docs",
        license="Apache-2.0",
        package="harbor",
        command="harbor download <dataset> per registry dataset, then one harbor run --config <job.yaml>",
        notes=(
            "Validated for Terminal-Bench (terminal-bench/*): 2.x with terminus-2, 4.0 with mini-swe-agent. "
            "Other datasets run, but Harbor adapters of other benchmarks are not comparable to their native "
            "harnesses.",
            "Needs a Docker daemon on this host; Harbor starts one container per trial.",
            "The score is Harbor's: a trial without a reward counts as 0; one that failed on the host is reported "
            "under extensions.harbor.datasets.<task>.not_scorable.",
        ),
    )

    def capabilities(self) -> Capabilities:
        # Harbor starts the trial containers through docker compose, without the run's
        # containers.labels: a run that sets them refuses this backend rather than leave containers
        # a scheduler (Spur's) would remove mid-run.
        # TODO(QUARK-1930): pass the labels to the trial containers.
        return Capabilities(creates_containers=True, needs_url=True)

    def pins(self, request: EvalRequest, wl: Workload) -> dict[Layer, Pin]:
        venv = self.native_env().managed_venv
        datasets = [HarborDataset(task) for task in wl.tasks]
        locked = LockedPackage.find(self.lock, "harbor")
        return HarborPins(
            HarborArgs.parse(wl), datasets, venv.lock_digest if venv else None, locked.version if locked else None
        ).declared()

    def check(self, wl: Workload, svc: ServiceConfig | None) -> None:
        super().check(wl, svc)
        HarborDataset.all_of(wl)

    def client_networks(self, wl: Workload) -> tuple[ClientNetwork, ...]:
        if HarborArgs.parse(wl).agent.runs_on_host:
            return super().client_networks(wl)
        return (DockerBridgeNetwork(),)

    def build_invocation(self, request: EvalRequest, wl: Workload, workdir: Path) -> Invocation:
        job = HarborJob(wl, workdir, self.native_env().python)
        served = HarborJob.served(request, wl)
        *downloads, run = job.argvs()
        phases = [Phase(argv=argv) for argv in downloads]
        phases.append(
            Phase(
                argv=run,
                generated_files=job.generated_files(served),
                env={LiteLLM(served).key_env: served.api_key} if served.api_key else {},
                output_glob=f"{HarborJob.JOBS_DIR}/*/result.json",
                takes_extra_args=True,
            )
        )
        return Invocation(
            phases=phases,
            services=[],
            cwd=workdir,
            output_glob=f"{HarborJob.JOBS_DIR}/*/result.json",
            warnings=[UnvalidatedDatasetWarning(d.note) for d in job.datasets if d.note],
        )

    def parse_output(self, request: EvalRequest, wl: Workload, run_dir: Path) -> BackendRun:
        return HarborJobResult(HarborJob(wl, run_dir, self.native_env().python)).backend_run()

    @staticmethod
    def viewer_command(
        jobs_dir: Path,
        harbor_cli: Path | str = "harbor",
        *,
        port: int = 8080,
        host: str = "127.0.0.1",
    ) -> str:
        """Shell command to browse trajectories for every job under ``jobs_dir``."""
        exe = f'"{harbor_cli}"' if isinstance(harbor_cli, Path) else harbor_cli
        return f"{exe} view {jobs_dir!s} --jobs -p {port} --host {host}"
