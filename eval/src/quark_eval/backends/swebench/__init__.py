# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""SWE-bench backend: mini-swe-agent writes the patches, the official harness grades them.

One task (``lite``, ``verified``, ``full``, ``multimodal``, ``multilingual``) runs these
phases, with each workload's directory as their working directory. Everything a task makes is
under ``runs/<task>/``, a fixed folder: a folder named after the task in the working directory
could shadow a dataset id.

1. **guard**: records the run's inputs in ``runs/<task>/inputs.json``. Both tools reuse what an
   earlier run left in the directory, so ``build_invocation`` refuses a rerun with other inputs
   before anything runs; with ``redo-existing``, this step clears the earlier grades instead.
2. **dataset**: the task's SWE-bench dataset at the commit pinned below, through the Hugging
   Face cache, linked as ``runs/<task>/dataset``. Both tools read that copy, so the instances the
   agent works on and the ones the harness grades are the same rows at the same revision.
3. **agent**: ``python -m minisweagent.run.benchmarks.swebench`` (mini-swe-agent's own
   SWE-bench runner) drives the served endpoint and writes ``runs/<task>/agent/preds.json``. It
   starts one container per instance on the Docker daemon the user provides.
4. **check-agent**: finds the instances the agent ended on an exception (a server that dropped a
   connection or died, a wrong model name or key, a container that did not start) instead of its
   own work: the runner writes an empty patch for each, which would grade as a model that resolves
   nothing. It takes them out of ``preds.json`` and the agent runs once more, on them only
   (``agent/retried.json`` lists them); what fails again fails the workload before grading, and
   stays out of ``preds.json``, so a rerun runs only those instances.
5. **eval**: ``swebench eval``, the official SWE-bench harness, grades that file and writes
   ``runs/<task>/grade/<model>.<run id>.json``. ``eval.gold`` or ``eval.predictions`` grade the
   reference patches or an existing file instead, and the agent phase is left out.
6. **images**: records the digest of every graded instance's image (``runs/<task>/images.json``),
   since the dataset names them by tag.

The steps quark-eval adds (1, 2, 4, 6) are ``_steps.py``, run by the backend's own interpreter.

The headline metric is the harness report's resolved rate: resolved instances over the
instances in the report. The broker does not re-score it. ``Invocation.services`` stays
empty: the containers both tools start are theirs (backend-internal). The model is the
workload's service, an ``api`` endpoint or a server quark-eval launches; the agent runs on this
host, so a server on ``127.0.0.1`` is reachable.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any, ClassVar, Literal

import yaml
from pydantic import Field, ValidationError, model_validator

from ...backend import (
    BackendAdapter,
    BackendArgs,
    BackendInfo,
    Capabilities,
    Invocation,
    NativeSchema,
    Phase,
)
from ...config import EvalRequest, ServiceConfig, Workload
from ...endpoint import LiteLLM, ServedEndpoint
from ...envs import LockedPackage, override_var
from ...errors import ConfigError
from ...overrides import Secrets
from ...pins import Layer, Pin, PinKind
from ...result import BackendRun, Metric, TaskResult
from ...upstream import ClickCommand, PydanticModel, SourceLiterals, Upstream

_NAME = "swe-bench"
_AGENT_MAIN = "minisweagent.run.benchmarks.swebench"
# What the ``swebench`` console script runs (entry point swebench.cli.cli:main), through the
# venv's interpreter; ``python -m swebench.cli.cli`` cannot be used: the module has no
# ``__main__`` guard.
_HARNESS_MAIN = "import sys; from swebench.cli.cli import main; sys.exit(main())"
_DEFAULT_CONFIG = "swebench.yaml"  # mini-swe-agent's built-in SWE-bench config
# The built-in configs of mini-swe-agent 2.4.6 that a ``config`` entry may name: the SWE-bench ones
# whose effective settings are what quark-eval allows (a Docker environment, no model class, no
# ``run`` section). The others set swerex_modal and portkey (swebench_modal), openrouter
# (swebench_xml), another benchmark (programbench), or an agent.mode the batch runner's agent does
# not take (mini, mini_textbased); default is no SWE-bench config. Each is found by its name and
# under benchmarks/. Check them again when the lock moves mini-swe-agent.
_BUILTIN_CONFIGS = ("swebench.yaml", "swebench_backticks.yaml")

# Each task's Hugging Face dataset and the commit quark-eval pins it to. Neither tool takes a
# revision, so the download phase fetches this commit and both tools read the local copy. To
# move a pin, see "Pinning" in docs/source/getting_started_swebench.md.
_DATASETS: dict[str, tuple[str, str]] = {
    "lite": ("SWE-bench/SWE-bench_Lite", "b0dde1093fe417d83b7184254edf8199c1f0dff5"),
    "verified": ("SWE-bench/SWE-bench_Verified", "78f471bf655a3137b2e8a75af1501690ec009ec3"),
    "full": ("SWE-bench/SWE-bench", "c6fe717fd7a4c3ac1daa4055a4fd082c6a1d28a2"),
    "multimodal": ("SWE-bench/SWE-bench_Multimodal", "4e6662d51c48e475f7f346e4fa09a6f8b31fcaa5"),
    "multilingual": ("SWE-bench/SWE-bench_Multilingual", "846e647b9f33c0b51b739d005d13d85493c9af09"),
}
_BUILT_IMAGES = "built from {} instead of pulled; each image's digest is recorded"
_STEPS = Path(__file__).with_name("_steps.py")
# mini-swe-agent reads these from the environment; set to its defaults, so the shell a run
# starts from cannot change it (a workload's env, which is in the config, still wins).
_AGENT_DEFAULTS = {
    "MSWEA_GLOBAL_COST_LIMIT": "0",
    "MSWEA_GLOBAL_CALL_LIMIT": "0",
    "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT": "10",
}

_FROM_TASKS = "is set by quark-eval from the workload's tasks."
_FROM_SERVICE = "is set by quark-eval from the workload's service."
_IMPORT_PATH = "loads custom code by import path; quark-eval's swe-bench backend does not support it."
_OUTPUT = "is set by quark-eval: results go under output_dir."
_SELECT = (
    "would make the agent and the grader see different instances; select instances with `instance`, "
    "which both get, so the report counts exactly what ran."
)
_NOT_SWE_BENCH = "is not a SWE-bench option; select instances with `instance`."
_MINI = "minisweagent"
_DOCKER_ONLY = "is not supported: the agent's commands run in Docker, on this host's daemon."


class MiniAgentConfig(NativeSchema):
    """The ``agent`` section of mini-swe-agent's config (``AgentConfig``)."""

    upstream: ClassVar[tuple[Upstream, ...]] = (PydanticModel(f"{_MINI}.agents.default", "AgentConfig"),)
    refused: ClassVar[dict[str, str]] = {
        "output_path": "is set by mini-swe-agent's runner, per instance.",
        "agent_class": _IMPORT_PATH,
    }

    system_template: str | None = None
    """The system prompt (a Jinja template)."""
    instance_template: str | None = None
    """The task prompt for each instance (a Jinja template)."""
    step_limit: int | None = None
    """Model calls per instance before the agent stops (0: no limit)."""
    cost_limit: float | None = None
    """Cost per instance before the agent stops (a self-hosted model costs nothing)."""
    wall_time_limit_seconds: int | None = None
    """Seconds per instance before the agent stops (0: no limit)."""
    max_consecutive_format_errors: int | None = None
    """Malformed answers in a row before the agent stops."""


class MiniModelConfig(NativeSchema):
    """The ``model`` section of mini-swe-agent's config (its litellm model classes' config)."""

    upstream: ClassVar[tuple[Upstream, ...]] = (
        PydanticModel(f"{_MINI}.models.litellm_model", "LitellmModelConfig"),
        PydanticModel(f"{_MINI}.models.litellm_textbased_model", "LitellmTextbasedModelConfig"),
        PydanticModel(f"{_MINI}.models.litellm_response_model", "LitellmResponseModelConfig"),
    )
    refused: ClassVar[dict[str, str]] = {
        "model_name": _FROM_SERVICE,
        "model_class": "is args.model-class.",
        "cost_tracking": "is set by quark-eval to ignore_errors: a served model has no price, and mini-swe-agent "
        "would stop at its first call.",
    }
    # model_kwargs keys that pick where requests go: quark-eval sets them from the service.
    owned_kwargs: ClassVar[tuple[str, ...]] = ("api_base", "base_url", "api_key")

    model_kwargs: dict[str, Any] | None = None
    """Arguments of every litellm call: temperature, top_p, seed, max_tokens, timeout, ..."""
    litellm_model_registry: str | None = None
    """A litellm model registry file (context sizes, costs)."""
    set_cache_control: Literal["default_end"] | None = None
    """Explicit cache-control markers (for providers that need them)."""
    format_error_template: str | None = None
    """What the agent tells the model after a malformed answer."""
    observation_template: str | None = None
    """How a command's output is shown to the model."""
    multimodal_regex: str | None = None
    """Regex of the multimodal content to expand (empty: none)."""
    action_regex: str | None = None
    """How a command is found in the answer; model-class litellm_textbased only."""

    @model_validator(mode="after")
    def _owned_kwargs(self) -> MiniModelConfig:
        for key in self.owned_kwargs:
            if key in (self.model_kwargs or {}):
                raise ValueError(f"model_kwargs.{key} {_FROM_SERVICE}")
        return self


class MiniEnvironmentConfig(NativeSchema):
    """The ``environment`` section of mini-swe-agent's config (its docker environment's config)."""

    upstream: ClassVar[tuple[Upstream, ...]] = (
        PydanticModel(f"{_MINI}.environments.docker", "DockerEnvironmentConfig"),
    )
    refused: ClassVar[dict[str, str]] = {
        "image": "is the instance's image, which mini-swe-agent's runner takes from the dataset.",
        "environment_class": _DOCKER_ONLY,
    }

    cwd: str | None = None
    """Working directory of the agent's commands (swebench.yaml: /testbed)."""
    env: dict[str, str] | None = None
    """Environment variables of the agent's commands."""
    forward_env: list[str] | None = None
    """Variables passed through from this host's environment."""
    timeout: int | None = None
    """Seconds per command."""
    executable: str | None = None
    """The container CLI (docker)."""
    run_args: list[str] | None = None
    """Extra `docker run` arguments."""
    container_timeout: str | None = None
    """How long the container may live."""
    pull_timeout: int | None = None
    """Seconds to pull the image."""
    interpreter: list[str] | None = None
    """The shell commands run in."""


# mini-swe-agent's config sections a config entry or file may set, and what each one means.
_SECTIONS: dict[str, type[NativeSchema]] = {
    "agent": MiniAgentConfig,
    "model": MiniModelConfig,
    "environment": MiniEnvironmentConfig,
}
_REFUSED_SECTIONS = {
    "run": "runs a command in the instance's container before the agent starts (env_startup_command), so "
    "the task would not be the dataset's.",
}


class MiniConfig:
    """The ``config`` of a workload's args: mini-swe-agent's ``-c`` entries, a config file of the
    user's or ``key=value`` overrides, checked against the sections above."""

    def __init__(self, args: SweBenchArgs) -> None:
        self.args = args

    @property
    def entries(self) -> list[str]:
        """The ``-c`` entries the agent gets: ``config``, or mini-swe-agent's default config file
        when it is not set. That name is looked up in the workload's directory before the
        built-in one, so a file of the user's there is the config, and is checked like one."""
        return self.args.config or ([_DEFAULT_CONFIG] if self.args.runs_agent else [])

    def check_entries(self) -> None:
        """The ``key=value`` entries; a config file's content needs the workload's directory
        (``check_files``)."""
        if self.entries and "=" in self.entries[0]:
            raise ValueError(
                f"config replaces mini-swe-agent's default config; start it with a config file such as "
                f"{_DEFAULT_CONFIG!r}, then the key=value overrides."
            )
        for entry in self.entries:
            if "=" in entry:
                self.check_tree(self.entry_tree(entry), f"config {entry!r}")

    def user_files(self, workdir: Path) -> dict[str, Path]:
        """The config files of the user's that ``config`` names, resolved as mini-swe-agent's
        ``get_config_path`` does: ``.yaml`` replaces any other suffix, and the file is looked for
        relative to the workload's directory (where the agent runs, with MSWEA_CONFIG_DIR pointed
        there). A spec that is no file there names one of mini-swe-agent's built-in configs, which
        the lock pins."""
        files: dict[str, Path] = {}
        for entry in self.entries:
            if "=" in entry or not entry:
                continue
            spec = Path(entry)
            if spec.suffix != ".yaml":
                spec = spec.with_suffix(".yaml")
            path = spec if spec.is_absolute() else workdir / spec
            if path.is_file():
                files[entry] = path
        return files

    def check_files(self, workdir: Path) -> None:
        """A config file of the user's is checked like the key=value entries; a spec that is no
        file of theirs must be one of the built-in configs above, whose settings are known."""
        files = self.user_files(workdir)
        for entry, path in files.items():
            self.check_tree(yaml.safe_load(path.read_text(encoding="utf-8")) or {}, f"swe-bench: config file {entry}")
        for entry in self.entries:
            if "=" not in entry and entry not in files and not self.is_builtin(entry):
                raise ValueError(
                    f"swe-bench: config {entry!r} is no file in the workload's directory, and no built-in "
                    f"config of mini-swe-agent that quark-eval takes ({', '.join(_BUILTIN_CONFIGS)}): the "
                    "others would select another environment or model class (swebench_modal.yaml: swerex_modal "
                    "and portkey; swebench_xml.yaml: openrouter), or are not for SWE-bench."
                )

    @staticmethod
    def is_builtin(entry: str) -> bool:
        """Whether mini-swe-agent's ``get_config_path`` would resolve ``entry`` to one of
        ``_BUILTIN_CONFIGS``, which it looks up in its config directory and under ``benchmarks/``."""
        spec = PurePosixPath(entry)
        if spec.suffix != ".yaml":
            spec = spec.with_suffix(".yaml")
        return spec.as_posix() in (*_BUILTIN_CONFIGS, *(f"benchmarks/{name}" for name in _BUILTIN_CONFIGS))

    def check_tree(self, tree: Any, where: str) -> None:
        """A mini-swe-agent config (a file's content, or one ``key=value`` entry as a tree) sets
        only what its sections take, and nothing the service, the args or the dataset decide."""
        if not isinstance(tree, dict):
            raise ValueError(f"{where}: a mini-swe-agent config is a mapping of sections, not {tree!r}.")
        for section, values in tree.items():
            if section in _REFUSED_SECTIONS:
                raise ValueError(f"{where}: {section} {_REFUSED_SECTIONS[section]}")
            schema = _SECTIONS.get(section)
            if schema is None:
                raise ValueError(
                    f"{where}: {section!r} is not a mini-swe-agent config section; sections: {sorted(_SECTIONS)}."
                )
            try:
                schema.model_validate(values)
            except ValidationError as exc:
                raise ValueError(f"{where}: {self.describe(section, schema, exc)}") from None
            self._check_class_keys(section, values, where)

    def _check_class_keys(self, section: str, values: dict[str, Any], where: str) -> None:
        """A key only another model class reads would be ignored."""
        if section == "model" and "action_regex" in values and self.args.model_class != "litellm_textbased":
            raise ValueError(f"{where}: model.action_regex is read only with args.model-class litellm_textbased.")

    @staticmethod
    def entry_tree(entry: str) -> dict[str, Any]:
        """A ``key=value`` entry as the nested mapping mini-swe-agent makes of it (the value read
        as JSON when it is, else as a string)."""
        key, raw = entry.split("=", 1)
        value: Any
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = raw
        parts = key.split(".")  # as mini-swe-agent does: a space stays in the key
        if any(not part for part in parts):
            raise ValueError(f"config {entry!r}: an empty key.")
        tree: dict[str, Any] = {}
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
        return tree

    @staticmethod
    def describe(section: str, schema: type[NativeSchema], exc: ValidationError) -> str:
        """The first problem in ``exc``, named by its dotted key."""
        err = exc.errors()[0]
        key = ".".join([section, *(str(part) for part in err["loc"])])
        if err["type"] == "extra_forbidden":
            return f"{key} is not a key of mini-swe-agent's {section} config; keys: {', '.join(schema.native_names())}."
        return f"{key}: {err['msg'].removeprefix('Value error, ')}"


class SweBenchEval(NativeSchema):
    """``swebench eval`` options (``swebench/cli/evaluate.py`` of the pinned release)."""

    upstream: ClassVar[tuple[Upstream, ...]] = (
        ClickCommand("swebench.cli.cli", "app", ("eval",), main=False, prog="swebench"),
    )
    refused: ClassVar[dict[str, str]] = {
        "run-id": "is set by quark-eval: one run per task.",
        "report-dir": _OUTPUT,
        "dataset": _FROM_TASKS,
        "split": "is the workload's args.split, which the agent and the grader share.",
        "instance": "is the workload's args.instance, which the agent and the grader share.",
        "modal": "is not supported: the grade runs in Docker, on this host's daemon.",
    }

    workers: int | None = None
    """Instances graded in parallel (-j; the harness's default: 4)."""
    timeout: int | None = None
    """Seconds per instance (-t; the harness's default: 1800)."""
    task_repo: str | None = Field(None, alias="task-repo")
    """Build the instance images from this task repo instead of pulling them (the builds are not pinned)."""
    open_file_limit: int | None = Field(None, alias="open-file-limit")
    """The harness's open-file limit (default 4096)."""
    gold: bool | None = None
    """Grade the reference patches; the agent phase is left out."""
    predictions: str | None = None
    """Grade this predictions .json/.jsonl (relative to the workload's directory); the agent phase is left out."""

    @model_validator(mode="after")
    def _one_source(self) -> SweBenchEval:
        if self.gold and self.predictions:
            raise ValueError("eval: set gold or predictions, not both.")
        return self

    def describe(self) -> dict[str, str]:
        """Where the grade's images came from, which the result says."""
        return {
            "images": f"built from {self.task_repo} (not pinned)"
            if self.task_repo
            else "pulled by tag; see provenance.pins.images",
        }

    def flags(self) -> list[str]:
        """The set options as ``swebench eval`` flags, except the patch source."""
        argv: list[str] = []
        for name, info in type(self).model_fields.items():
            value = getattr(self, name)
            if name in ("gold", "predictions") or value is None or value is False:
                continue
            flag = f"--{info.alias or name}"
            argv += [flag] if value is True else [flag, str(value)]
        return argv


class SweBenchArgs(BackendArgs):
    """``python -m minisweagent.run.benchmarks.swebench`` options (mini-swe-agent's runner, the
    command ``extra_args`` go to), the ``instance`` selection both tools get, and ``swebench
    eval``'s own options under ``eval``, all at the pinned releases. ``config`` entries are
    checked against mini-swe-agent's own config sections (``sections``)."""

    refused: ClassVar[dict[str, str]] = {
        "subset": _FROM_TASKS,
        "output": _OUTPUT,
        "model": _FROM_SERVICE,
        "filter": _SELECT,
        "slice": _SELECT,
        "limit": _NOT_SWE_BENCH,
        "num_fewshot": _NOT_SWE_BENCH,
        "environment-class": _DOCKER_ONLY,
    }
    short_options: ClassVar[dict[str, str]] = {"o": "output", "w": "workers", "m": "model", "c": "config"}
    upstream: ClassVar[tuple[Upstream, ...]] = (
        ClickCommand(_AGENT_MAIN, "app", prog="mini-extra swebench"),
        # Not runner options: `instance` is the grader's --instance (the runner gets it as a
        # --filter), and `eval` groups the options of the harness's `eval` command.
        SourceLiterals("swebench", {"instance": "--instance", "eval": "eval"}),
    )
    checked_against: ClassVar[str] = "swebench 5.0.2 + mini-swe-agent 2.4.6"
    sections: ClassVar[tuple[type[NativeSchema], ...]] = tuple(_SECTIONS.values())

    split: str | None = None
    """Dataset split, for the agent and the grader alike (default test)."""
    instance: list[str] | None = None
    """Run and grade only these instance ids (the agent's --filter, the grader's --instance)."""
    workers: int | None = None
    """Agent containers run in parallel (mini-swe-agent's default: 1)."""
    config: list[str] | None = None
    """mini-swe-agent configs (-c), merged in order: a config file first (swebench.yaml), then key=value entries."""
    shuffle: bool | None = None
    """Shuffle the order instances are run in."""
    redo_existing: bool | None = Field(None, alias="redo-existing")
    """Run and grade every selected instance again, over an earlier run in the same directory."""
    model_class: Literal["litellm", "litellm_textbased", "litellm_response"] | None = Field(None, alias="model-class")
    """mini-swe-agent model class: one that calls the service's endpoint (default litellm)."""
    eval: SweBenchEval | None = None
    """swebench eval options: workers, timeout, task-repo, open-file-limit, gold, predictions."""

    @model_validator(mode="after")
    def _check_config(self) -> SweBenchArgs:
        MiniConfig(self).check_entries()
        return self

    @model_validator(mode="after")
    def _agent_options_need_the_agent(self) -> SweBenchArgs:
        if self.runs_agent:
            return self
        source = "eval.gold" if self.grader.gold else "eval.predictions"
        for name, value in (
            ("workers", self.workers),
            ("shuffle", self.shuffle),
            ("model-class", self.model_class),
            ("config", self.config),
        ):
            if value is not None:
                raise ValueError(
                    f"args.{name} is ignored: {source} leaves the agent out, and {name} only configures the agent."
                )
        return self

    @property
    def grader(self) -> SweBenchEval:
        return self.eval or SweBenchEval()

    @property
    def runs_agent(self) -> bool:
        return not (self.grader.gold or self.grader.predictions)

    @property
    def patch_source(self) -> str:
        """Where the graded patches come from."""
        if self.runs_agent:
            return "mini-swe-agent"
        return "gold" if self.grader.gold else "predictions"


class RerunGuard:
    """Both tools reuse what an earlier run left in a task's directory (mini-swe-agent skips
    instances already in preds.json, the harness reuses an instance's report), so a rerun with
    other inputs would credit the earlier patches and grades to this config. ``check`` refuses it
    before anything runs; with ``redo-existing`` every selected instance runs and is graded
    again instead. ``record`` is what the run's guard step writes for the next run to compare."""

    def __init__(self, wl: Workload, svc: ServiceConfig | None, lock: Path, redo: bool, files: dict[str, Path]) -> None:
        self.redo = redo
        self.inputs = self._inputs(wl, svc, lock, files)

    @staticmethod
    def _inputs(wl: Workload, svc: ServiceConfig | None, lock: Path, files: dict[str, Path]) -> dict[str, Any]:
        """What makes two runs of a workload the same run, as JSON reads it back: the whole
        service config (a launched server's model, image and arguments included; not its port,
        which each run picks), the workload's args, extra_args and runtime.env, the datasets and the lock.
        ``files`` (the user's config files and the predictions to grade) count by content, so
        editing one in place is another run. Secrets are left out, so a new key is the same run."""
        service = svc.model_dump(mode="json", by_alias=True, exclude_none=True) if svc else None
        workload = {"args": wl.args, "extra_args": wl.extra_args, "env": wl.backend_env}
        Secrets.drop(service)
        Secrets.drop(workload)
        pinned = b"".join((lock / name).read_bytes() for name in ("pyproject.toml", "uv.lock"))
        inputs = {
            "service": service,
            **workload,
            "tasks": {task: _DATASETS[task] for task in wl.tasks},
            "files": {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in sorted(files.items())},
            "lock": hashlib.sha256(pinned).hexdigest(),
        }
        result: dict[str, Any] = json.loads(json.dumps(inputs, sort_keys=True))
        return result

    @property
    def record(self) -> str:
        return json.dumps(self.inputs, sort_keys=True)

    def check(self, task_dir: Path) -> None:
        record = task_dir / "inputs.json"
        if self.redo or not record.is_file():
            return
        before = json.loads(record.read_text(encoding="utf-8"))
        changed = sorted(key for key in self.inputs.keys() | before.keys() if self.inputs.get(key) != before.get(key))
        if changed:
            raise ConfigError(
                f"swe-bench: {task_dir} holds a run with other inputs ({', '.join(changed)} changed), whose "
                "patches and grades both tools would reuse. Use another output_dir or workload id, delete that "
                "directory, or set args.redo-existing: true to run and grade every selected instance again."
            )


class SweBenchRun:
    """One workload's run: the phases each task goes through, and the model the agent reaches.
    ``served`` is None when the agent is left out (``eval.gold``, ``eval.predictions``)."""

    def __init__(self, request: EvalRequest, wl: Workload, args: SweBenchArgs, workdir: Path) -> None:
        self.args = args
        self.workdir = workdir
        self.served = self._served(request, wl) if args.runs_agent else None

    @staticmethod
    def check_tasks(tasks: list[str]) -> None:
        unknown = [task for task in tasks if task not in _DATASETS]
        if unknown:
            raise ValueError(f"swe-bench: unknown task(s) {unknown}; supported: {sorted(_DATASETS)}.")

    @staticmethod
    def task_dir(task: str) -> str:
        """Where a task's files are, relative to the workload's directory: under the fixed
        ``runs`` folder, never a folder named after the task."""
        return f"runs/{task}"

    @staticmethod
    def run_id(task: str, workdir: Path) -> str:
        """The harness's run id for a task of the workload in ``workdir``. The harness names each
        instance's container ``sweb.eval.<instance>.<run id>`` and force-removes one of that name
        before it starts its own, so two runs of a task on one Docker daemon with the same id would
        kill each other's containers. The id carries a digest of the workload's directory: unique
        to the workload, and the same on every run in that directory, which is how the harness
        finds the grades it kept (``logs/run_evaluation/<run id>/``) and ``redo-existing`` clears
        them. A directory that is moved is graded again."""
        where = hashlib.sha256(str(workdir.resolve()).encode()).hexdigest()[:8]
        return f"quark-{task}-{where}"

    @classmethod
    def eval_logs(cls, task: str, workdir: Path) -> str:
        """The harness's per-instance logs, which it writes under this fixed path of the working
        directory (the run id names the task's)."""
        return f"logs/run_evaluation/{cls.run_id(task, workdir)}"

    @staticmethod
    def _served(request: EvalRequest, wl: Workload) -> ServedEndpoint:
        """Where the agent reaches the model: the service's own endpoint, or the one quark-eval's
        launched server hands over."""
        endpoint = request.endpoint_for(wl)
        if not isinstance(endpoint, ServedEndpoint):
            raise ValueError("swe-bench: needs a served model: an api service, or a server quark-eval launches.")
        if not endpoint.model:
            raise ValueError(
                "swe-bench: set the served model name (engine.id for an api service, engine.served_model_name "
                "for a server quark-eval launches)."
            )
        return endpoint

    def phases(self, task: str, python: str, rerun: RerunGuard) -> list[Phase]:
        """The task's phases: guard, dataset, the agent and its check (unless left out), eval, images."""
        steps = [python, str(_STEPS)]
        repo, revision = _DATASETS[task]
        task_dir = self.task_dir(task)
        dataset = f"{task_dir}/dataset"
        split = self.args.split or "test"
        run_id = self.run_id(task, self.workdir)
        phases = [
            Phase(
                argv=[
                    *steps,
                    "guard",
                    task_dir,
                    rerun.record,
                    self.eval_logs(task, self.workdir),
                    "1" if rerun.redo else "0",
                ]
            ),
            Phase(argv=[*steps, "dataset", repo, revision, dataset, split], output_glob=f"{task_dir}/dataset.json"),
        ]
        if self.served is not None:
            # The agent, then once more for the instances it ended on an exception (a server that
            # dropped a connection, a container that did not start): the first check takes them
            # out of preds.json, so the second run, which skips every instance already there, runs
            # only them. The second check fails the workload for what failed again.
            for retry in (False, True):
                phases.append(
                    Phase(
                        argv=self.agent_argv(python, task, self.served, retry=retry),
                        env=self.agent_env(self.served),
                        output_glob=f"{task_dir}/agent/preds.json",
                        takes_extra_args=True,
                    )
                )
                phases.append(Phase(argv=[*steps, "check-agent", task_dir, "final" if retry else "retry"]))
        phases.append(Phase(argv=self.eval_argv(python, task), output_glob=f"{task_dir}/grade/*.json"))
        phases.append(Phase(argv=[*steps, "images", task_dir, dataset, split, run_id]))
        return phases

    def agent_argv(self, python: str, task: str, served: ServedEndpoint, retry: bool = False) -> list[str]:
        """mini-swe-agent's runner for the task. The ``retry`` run never redoes what is in preds.json
        (``redo-existing`` applies to the first run only), so it runs only what the check took out."""
        args = self.args
        argv = [
            python,
            "-m",
            _AGENT_MAIN,
            "--subset",
            f"{self.task_dir(task)}/dataset",
            "--split",
            args.split or "test",
            "--output",
            f"{self.task_dir(task)}/agent",
            "--model",
            LiteLLM(served).model,
        ]
        if args.instance:
            argv += ["--filter", "^(" + "|".join(re.escape(i) for i in args.instance) + ")$"]
        argv += args.flags("split", "instance", "config", "eval", *(("redo_existing",) if retry else ()))
        for entry in [
            *MiniConfig(args).entries,
            f"model.model_kwargs.api_base={LiteLLM(served).api_base}",
            # A served model has no price; without this mini-swe-agent stops on the first call.
            "model.cost_tracking=ignore_errors",
        ]:
            argv += ["-c", entry]
        return argv

    @staticmethod
    def agent_env(served: ServedEndpoint) -> dict[str, str]:
        """litellm reads the key from ``<PROVIDER>_API_KEY``; a served model with no key takes any."""
        return {LiteLLM(served).key_env: served.api_key or "EMPTY"}

    def eval_argv(self, python: str, task: str) -> list[str]:
        grader = self.args.grader
        task_dir = self.task_dir(task)
        argv = [python, "-c", _HARNESS_MAIN, "eval", f"{task_dir}/dataset", "--split", self.args.split or "test"]
        if grader.gold:
            argv.append("--gold")
        else:
            argv += ["--predictions", grader.predictions or f"{task_dir}/agent/preds.json"]
        argv += ["--run-id", self.run_id(task, self.workdir), "--report-dir", f"{task_dir}/grade", *grader.flags()]
        for instance in self.args.instance or []:
            argv += ["--instance", instance]
        return argv


# Harness report fields copied into the result as they are.
_REPORT_KEYS = (
    "total_instances",
    "submitted_instances",
    "completed_instances",
    "resolved_instances",
    "unresolved_instances",
    "infra_failure_instances",
    "empty_patch_instances",
    "error_instances",
    "resolved_ids",
    "unresolved_ids",
    "infra_failure_ids",
    "empty_patch_ids",
    "error_ids",
)


class RunOutput:
    """What a run left in its directory: each task's harness report, dataset size and image digests."""

    def __init__(self, run_dir: Path, args: SweBenchArgs) -> None:
        self.run_dir = run_dir
        self.args = args

    def report(self, task: str) -> Path | None:
        # Path.glob, not a glob of the whole path, so brackets in output_dir are literal.
        found = sorted(
            (self.run_dir / SweBenchRun.task_dir(task) / "grade").glob(
                f"*.{SweBenchRun.run_id(task, self.run_dir)}.json"
            )
        )
        return found[-1] if found else None

    def split_size(self, task: str) -> int | None:
        """The instances in the task's split, as the dataset step counted them."""
        path = self.run_dir / SweBenchRun.task_dir(task) / "dataset.json"
        if not path.is_file():
            return None
        size = json.loads(path.read_text(encoding="utf-8")).get("instances")
        return int(size) if size is not None else None

    def read(self, task: str) -> tuple[TaskResult, dict[str, Any]] | None:
        """The task's result and the record of how it was graded; None when the harness wrote no report."""
        report_path = self.report(task)
        if report_path is None:
            return None
        report = json.loads(report_path.read_text(encoding="utf-8"))
        total = int(report.get("total_instances") or 0)
        resolved = int(report.get("resolved_instances") or 0)
        split_size = self.split_size(task)
        result = TaskResult(
            task=task,
            request_type="executable_test",
            n_samples={"original": split_size if split_size is not None else total, "effective": total},
            metrics=[Metric(name="resolved", value=resolved / total if total else 0.0, higher_is_better=True)],
        )
        record: dict[str, Any] = {
            **{key: report.get(key) for key in _REPORT_KEYS if key in report},
            "grader": self.args.grader.describe(),
            "report": str(report_path),
            "logs": str(self.run_dir / SweBenchRun.eval_logs(task, self.run_dir)),
        }
        # The instances the agent ended on an exception and ran once more, with how they ended first.
        retried = self.run_dir / SweBenchRun.task_dir(task) / "agent" / "retried.json"
        if self.args.runs_agent and retried.is_file():
            record["agent_retried"] = json.loads(retried.read_text(encoding="utf-8"))
        return result, record

    def images_pin(self, tasks: list[str]) -> Pin:
        """The images the graded instances ran in (``images.json``), for ``Layer.IMAGES``: their
        digests, or a weaker kind with the reason when some are unknown."""
        found: dict[str, str | None] = {}
        for task in tasks:
            path = self.run_dir / SweBenchRun.task_dir(task) / "images.json"
            if path.is_file():
                found.update(
                    {name: entry["digest"] for name, entry in json.loads(path.read_text(encoding="utf-8")).items()}
                )
        digests = {name: digest for name, digest in found.items() if digest}
        missing = sorted(set(found) - set(digests))
        if self.args.grader.task_repo:
            return Pin.recorded(_BUILT_IMAGES.format(self.args.grader.task_repo), items=digests, missing=missing)
        if not found:
            return Pin.unpinned("no graded instance recorded an image")
        if missing:
            return Pin.recorded("not every graded instance's image was found locally", items=digests, missing=missing)
        return Pin.combined(PinKind.DIGEST, digests)


class SweBenchBackend(BackendAdapter):
    name = _NAME
    result_env = ("SWEBENCH_*",)  # SWE-bench's own settings go by its name
    lock = Path(__file__).parent
    args_model = SweBenchArgs
    unsupported_hosts = {
        "Windows": "the SWE-bench harness imports the POSIX-only resource module (swebench/harness/run_evaluation.py)."
    }
    unsupported_runtimes = {
        "docker": "the agent and the harness start one container per instance on the host's Docker daemon, which a "
        "backend's own container does not reach.",
    }
    info = BackendInfo(
        summary="SWE-bench: does the model's patch resolve a real GitHub issue. mini-swe-agent writes the "
        "patches, the official SWE-bench harness grades them.",
        homepage="https://github.com/SWE-bench/SWE-bench",
        docs="https://www.swebench.com/",
        license="MIT",
        packages=("swebench", "mini-swe-agent"),
        command="hf snapshot of the dataset, python -m minisweagent.run.benchmarks.swebench, then swebench eval",
        notes=(
            "Needs a Docker daemon on this host: the agent and the harness start one container per instance.",
            "tasks: lite, verified, full, multimodal, multilingual; each dataset is pinned to a commit.",
            "The agent needs a served model: an api service, or a server quark-eval launches (runtime.kind: "
            "docker), with tool calling (vLLM: --enable-auto-tool-choice --tool-call-parser <parser>).",
            "eval.gold grades the reference patches and eval.predictions an existing file, with no agent and no "
            "service; a workload that names a service, or sets an agent option, with either is refused.",
            "The resolved rate is the harness's own: resolved instances over the instances in its report.",
            "A service's api_key reaches mini-swe-agent through its environment, never its command line.",
            "A rerun into the same directory must have the same inputs; args.redo-existing runs and grades again.",
            "An instance the agent ends on an exception (server down, wrong model name or key) runs once more; "
            "one that fails again fails the workload before grading and leaves preds.json, so a rerun runs only "
            "those instances.",
            "QUARK_EVAL_SWE_BENCH_PYTHON is checked for both swebench and mini-swe-agent, which the lock pins.",
            "leaderboard_comparable stays false until a reproduction run matches a published score.",
        ),
    )

    layers = frozenset({Layer.BENCHMARK, Layer.AGENT, Layer.IMAGES})
    AGENT_PACKAGE: ClassVar[str] = "mini-swe-agent"

    def pins(self, request: EvalRequest, wl: Workload) -> dict[Layer, Pin | None]:
        args = SweBenchArgs.parse(wl)
        unknown = [task for task in wl.tasks if task not in _DATASETS]
        datasets = {task: "{}@{}".format(*_DATASETS[task]) for task in wl.tasks if task in _DATASETS}
        if unknown or not datasets:
            benchmark = Pin.unpinned(f"no dataset for task(s) {unknown}; check refuses them")
        elif len(datasets) == 1:
            benchmark = Pin.ref(*datasets.values())
        else:
            benchmark = Pin.combined(PinKind.REF, datasets)
        # The dataset names each image by tag; the digests come back from parse_output.
        task_repo = args.grader.task_repo
        images = Pin.recorded(_BUILT_IMAGES.format(task_repo)) if task_repo else Pin.digest()
        return {
            Layer.BENCHMARK: benchmark,
            Layer.AGENT: self.agent_pin() if args.runs_agent else None,
            Layer.IMAGES: images,
        }

    def agent_pin(self) -> Pin:
        """mini-swe-agent comes from the backend's lock, as the harness does: the same lock, with
        the agent's package and version, so every agent benchmark's result says which agent ran."""
        venv = self.native_env().managed_venv
        if venv is None or not venv.lock_digest:
            return Pin.unpinned(f"the agent runs from an interpreter of the user's own ({override_var(self.name)})")
        locked = LockedPackage.find(self.lock, self.AGENT_PACKAGE)
        version = {"version": locked.version} if locked else {}
        return Pin.lock(venv.lock_digest, package=self.AGENT_PACKAGE, **version)

    def capabilities(self) -> Capabilities:
        # Not needs_url: only the agent needs a served model, and eval.gold and eval.predictions
        # leave it out, so check() asks for the service itself. The agent and the harness start a
        # container per instance, without the run's containers.labels: a run that sets them refuses
        # this backend rather than leave containers a scheduler (Spur's) would remove mid-run.
        # TODO(QUARK-1930): pass the labels to both tools' containers.
        return Capabilities(creates_containers=True, needs_url=False)

    def check(self, wl: Workload, svc: ServiceConfig | None) -> None:
        SweBenchRun.check_tasks(wl.tasks)
        super().check(wl, svc)
        args = SweBenchArgs.parse(wl)
        if args.runs_agent:
            if svc is None or svc.in_process:
                raise ConfigError(
                    f"backend '{wl.backend}' requires a served endpoint for the agent "
                    f"(services['{wl.service or '<default>'}'] must be an api service or a server quark-eval "
                    "launches, e.g. runtime.kind: docker), or set eval.gold or eval.predictions to grade without "
                    "one; none provided."
                )
            return
        source = "eval.gold" if args.grader.gold else "eval.predictions"
        if svc is not None:  # also the sole service a workload that names none would get
            raise ConfigError(
                f"{wl.backend}: service {wl.service or '(the only one defined)'!r} is ignored: {source} leaves "
                f"the agent out, "
                "and the agent is the only part that uses a model."
            )
        if wl.extra_args:
            raise ConfigError(
                f"{wl.backend}: extra_args are ignored: {source} leaves the agent out, "
                "and they go to the agent's command only."
            )

    def build_invocation(self, request: EvalRequest, wl: Workload, workdir: Path) -> Invocation:
        SweBenchRun.check_tasks(wl.tasks)
        args = SweBenchArgs.parse(wl)
        run = SweBenchRun(request, wl, args, workdir)
        mini = MiniConfig(args)
        mini.check_files(workdir)
        files = mini.user_files(workdir)
        if args.grader.predictions:
            predictions = Path(args.grader.predictions)
            files[f"eval.predictions {args.grader.predictions}"] = (
                predictions if predictions.is_absolute() else workdir / predictions
            )
        # A file that is not there yet is the run's own to fail on, not a fingerprint.
        rerun = RerunGuard(
            wl,
            request.service_for(wl),
            self.lock,
            bool(args.redo_existing),
            {n: p for n, p in files.items() if p.is_file()},
        )
        python = str(self.native_env().python)
        phases: list[Phase] = []
        for task in wl.tasks:
            rerun.check(workdir / SweBenchRun.task_dir(task))
            phases += run.phases(task, python, rerun)
        return Invocation(
            phases=phases,
            services=[],
            cwd=workdir,
            output_glob="runs/*/grade/*.json",
            env={
                # mini-swe-agent loads ~/.config/mini-swe-agent/.env, which can set its model, keys
                # and limits; a directory of the run's own keeps the config the only input.
                "MSWEA_GLOBAL_CONFIG_DIR": str((workdir / ".mini-swe-agent").absolute()),
                # Config specs are looked up here (and in mini-swe-agent's own directories), which
                # is where MiniConfig.user_files checks them, not in a directory the shell names.
                "MSWEA_CONFIG_DIR": str(workdir.absolute()),
                **_AGENT_DEFAULTS,
                # Both tools prepare the dataset with `datasets`; keep that copy with the run, not
                # in a shared Hugging Face cache.
                "HF_DATASETS_CACHE": str((workdir / ".hf-datasets").absolute()),
            },
        )

    def parse_output(self, request: EvalRequest, wl: Workload, run_dir: Path) -> BackendRun:
        args = SweBenchArgs.parse(wl)
        output = RunOutput(run_dir, args)
        results: list[TaskResult] = []
        per_task: dict[str, dict[str, Any]] = {}
        missing: list[str] = []
        for task in wl.tasks:
            read = output.read(task)
            if read is None:
                missing.append(task)
                continue
            results.append(read[0])
            per_task[task] = read[1]
        error = f"no swebench report for {', '.join(missing)}; see the run's _logs" if missing else None
        if not results:
            return BackendRun(backend={"name": _NAME}, status="failed", error=error)
        extension: dict[str, Any] = {
            "patches": args.patch_source,
            # Not until a reproduction run (full design §9.4) shows which setup matches a
            # published leaderboard score within tolerance.
            "leaderboard_comparable": False,
            "tasks": per_task,
        }
        if args.runs_agent:
            extension["agent"] = {"model_class": args.model_class or "litellm"}
        return BackendRun(
            backend={"name": _NAME},  # the core records what it ran from, and swebench's version as its own
            status="failed" if missing else "completed",
            error=error,
            results=results,
            extensions={_NAME: extension},
            observed_pins={Layer.IMAGES: output.images_pin(list(per_task))},
            raw_backend_output_ref=per_task[results[0].task]["report"] if len(results) == 1 else str(run_dir),
        )
