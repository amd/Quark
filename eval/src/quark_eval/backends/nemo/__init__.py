# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""NeMo Evaluator backend — real run against a served endpoint + native-output parsing.

``nel eval run`` has two modes, and so does this backend:

* **config mode** (default): quark-eval writes NeMo's own config file (``EvalConfig``:
  services, one benchmark per task, output) from the workload and the NeMo sections in its
  ``args``, or layers the workload's endpoint onto the user's own NeMo config file, and
  runs ``nel eval run <file>`` once for every task. ``--override`` works here.
* **quick mode** (``args.bench``): ``nel eval run --bench <name>`` with nel's few flags.

parse_output reads each benchmark's ``eval-*.json`` bundle
(``benchmark.scores.<metric>.value``) into a BackendRun.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Annotated, Any, ClassVar

import yaml
from pydantic import ConfigDict, Field, ValidationInfo, model_validator

from ...backend import (
    BackendAdapter,
    BackendArgs,
    BackendInfo,
    Capabilities,
    Invocation,
    NativeSchema,
    Phase,
    RepeatFlag,
)
from ...config import DockerRuntimeSpec, EvalRequest, ServiceConfig, Workload
from ...endpoint import ServedEndpoint
from ...extensions import ExtensionManifest
from ...pins import Layer, Pin
from ...result import BackendRun, Metric, TaskResult
from ...upstream import ClickCommand, PydanticModel, Upstream

_NEMO_MODULE = "nemo_evaluator.cli.main"
_CONFIG_NAME = "nemo_eval.yaml"
_KEY_VAR = "QUARK_EVAL_NEMO_API_KEY"
_SERVICE = "model"
_ROUTES = {"/chat/completions": "chat_completions", "/completions": "completions", "/responses": "responses"}

_FROM_SERVICE = "is set by quark-eval from the workload's service."
_OUTSIDE = "would run nemo outside quark-eval, which waits for it and then reads its results."

# Quick-mode flag (field name) → where the same setting lives in config mode.
_QUICK_ONLY = {
    "repeats": "benchmarks[].repeats",
    "max_problems": "benchmarks[].max_problems",
    "system_prompt": "benchmarks[].solver.system_prompt",
    "temperature": "services.model.generation.temperature",
    "max_tokens": "services.model.generation.max_tokens",
}
_CONFIG_ONLY = ("config_file", "services", "benchmarks", "sandboxes", "output")

# Over a config_file, NeMo deep-merges quark-eval's layer, and a null deletes an inherited key:
# these are the fields of NeMo's server services and of its docker/slurm clusters (pinned
# nemo_evaluator/config/services.py, clusters.py) that its api service and local cluster reject.
_SERVER_ONLY = (
    "served_model_name", "port", "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
    "num_nodes", "gpus", "image", "startup_timeout", "extra_env", "extra_args", "setup_commands",
    "container_mounts", "pre_cmd", "ray_binary", "reasoning_pattern", "depends_on", "node_pool",
    "engine", "prefill", "decode",
)  # fmt: skip
_NOT_LOCAL = (
    "image", "container_mounts", "mount_home", "shm_size", "account", "walltime", "node_pools", "conda_env",
    "eval_image", "auto_resume", "max_retries", "max_walltime", "shards", "sbatch_comment",
    "sbatch_extra_flags", "hostname", "username",
)  # fmt: skip
_NO_SERVICE_SOLVERS = ("oracle",)


_CONFIG = "nemo_evaluator.config"


class _Section(NativeSchema):
    """A part of NeMo's config file: its own key names, closed and strict."""


class NemoGeneration(_Section):
    """NeMo's ``GenerationConfig``."""

    upstream: ClassVar[tuple[Upstream, ...]] = (PydanticModel(f"{_CONFIG}.services", "GenerationConfig"),)

    temperature: float | None = Field(None, ge=0.0, le=2.0)
    """Sampling temperature."""
    top_p: float | None = Field(None, ge=0.0, le=1.0)
    """Nucleus sampling."""
    max_tokens: int | None = Field(None, gt=0)
    """Maximum tokens to generate per response."""
    seed: int | None = None
    """Sampling seed."""
    stop: list[str] | None = None
    """Stop strings."""
    frequency_penalty: float | None = Field(None, ge=-2.0, le=2.0)
    presence_penalty: float | None = Field(None, ge=-2.0, le=2.0)


class NemoModelService(_Section):
    """What a user may set on NeMo's ``model`` service; quark-eval sets its endpoint."""

    upstream: ClassVar[tuple[Upstream, ...]] = (PydanticModel(f"{_CONFIG}.services", "ExternalApiService"),)
    refused: ClassVar[dict[str, str]] = dict.fromkeys(("type", "url", "protocol", "model", "api_key"), _FROM_SERVICE)

    generation: NemoGeneration | None = None
    """Generation parameters for every request to the model."""
    max_input_tokens: int | None = None
    max_output_tokens: int | None = None
    tokenizer: str | None = None
    health_path: str | None = None
    proxy: dict[str, Any] | None = None
    """NeMo's request proxy (interceptors, extra_body, retries, ...); checked by NeMo."""


class NemoServices(_Section):
    """NeMo's ``services``: ``model`` is the workload's endpoint; other names (a judge, ...)
    are passed to NeMo as written."""

    model_config = ConfigDict(extra="allow", strict=True, frozen=True, use_attribute_docstrings=True)

    model: NemoModelService | None = None


class NemoBenchmark(_Section):
    """One entry of NeMo's ``benchmarks`` list, matched to a task by ``name``."""

    upstream: ClassVar[tuple[Upstream, ...]] = (PydanticModel(f"{_CONFIG}.benchmarks", "BenchmarkConfig"),)

    name: str
    repeats: int | None = None
    max_problems: int | None = None
    max_concurrent: int | None = None
    fewshot: int | None = None
    context_window: int | None = None
    timeout: float | None = None
    skip_failed: bool | None = None
    max_system_retries: int | None = None
    instruction_template: str | None = None
    verifier: str | None = None
    shuffle_seed: int | None = None
    solver: dict[str, Any] | None = None
    """NeMo's solver; quark-eval defaults it to {type: simple, service: model}. Checked by NeMo."""
    sandbox: str | dict[str, Any] | None = None
    """A sandbox, or the name of one under sandboxes. Checked by NeMo."""
    scoring: dict[str, Any] | None = None
    """NeMo's scoring config. Checked by NeMo."""
    params: dict[str, Any] | None = None
    """Keyword arguments for the benchmark environment. Checked by NeMo."""


class NemoOutput(_Section):
    """What a user may set on NeMo's ``output``; quark-eval sets its ``dir``."""

    upstream: ClassVar[tuple[Upstream, ...]] = (PydanticModel(f"{_CONFIG}.output", "OutputConfig"),)
    refused: ClassVar[dict[str, str]] = {"dir": "is set by quark-eval: results go under output_dir."}

    timestamped: bool | None = None
    progress_interval: float | None = None
    report: list[str] | None = None
    export: list[str] | None = None
    export_config: dict[str, Any] | None = None
    trajectories: dict[str, Any] | None = None


class NemoArgs(BackendArgs):
    """``nel eval run``, as declared in ``nemo_evaluator/cli/eval.py`` and its config models
    (``nemo_evaluator/config/``) at the pinned NeMo Evaluator commit. Without ``bench`` it
    runs in config mode, whose sections use NeMo's config-file key names; with ``bench``,
    in quick mode, whose flags use nel's command-line names."""

    refused: ClassVar[dict[str, str]] = {
        "model-url": _FROM_SERVICE,
        "model-id": _FROM_SERVICE,
        "api-key": _FROM_SERVICE,
        "output-dir": "is set by quark-eval: results go under output_dir.",
        "dry-run": "is quark-eval's own: run quark-eval with --dry-run.",
        "submit": _OUTSIDE,
        "background": _OUTSIDE,
        "cluster": "is set by quark-eval: nemo runs locally (NEL_INNER_EXECUTION=1).",
    }
    upstream: ClassVar[tuple[Upstream, ...]] = (
        ClickCommand("nemo_evaluator.cli.main", "cli", ("eval", "run"), prog="nel"),
        PydanticModel(f"{_CONFIG}.eval_config", "EvalConfig"),
    )
    checked_against: ClassVar[str] = "0.4.0 @ b48eea3d6dab"
    short_options: ClassVar[dict[str, str]] = {
        "b": "bench",
        "n": "repeats",
        "o": "output-dir",
        "O": "override",
        "v": "verbose",
    }

    bench: str | None = None
    """Quick mode: run this one benchmark with nel's --bench flags. Leave out for config mode."""
    repeats: int | None = None
    """Quick mode: number of times each problem is run."""
    max_problems: int | None = Field(None, alias="max-problems")
    """Quick mode: run at most this many problems."""
    system_prompt: str | None = Field(None, alias="system-prompt")
    """Quick mode: system prompt sent with every problem."""
    temperature: float | None = None
    """Quick mode: sampling temperature (nemo's default: 0.0)."""
    max_tokens: int | None = Field(None, alias="max-tokens")
    """Quick mode: maximum tokens to generate per response."""
    config_file: str | None = None
    """Config mode: your own NeMo config file; quark-eval points its model service at the workload's endpoint."""
    services: NemoServices | None = None
    """Config mode: NeMo's services; services.model is the workload's endpoint (set generation, proxy, ...)."""
    benchmarks: list[NemoBenchmark] | None = None
    """Config mode: per-task NeMo benchmark settings, matched to tasks by name."""
    sandboxes: dict[str, Any] | None = None
    """Config mode: NeMo's named sandboxes. Checked by NeMo."""
    output: NemoOutput | None = None
    """Config mode: NeMo's output settings (report, export, trajectories, ...)."""
    override: Annotated[list[str] | None, RepeatFlag()] = None
    """Config mode: NeMo config overrides in dot notation, key=value; each item becomes one --override."""
    resume: bool | None = None
    """Resume a partially completed evaluation."""
    verbose: bool | None = None
    """Verbose output."""

    @model_validator(mode="after")
    def _check_mode(self, info: ValidationInfo) -> NemoArgs:
        tasks = (info.context or {}).get("tasks", [])
        if self.bench is not None:
            self._check_quick(tasks)
        else:
            self._check_config(tasks)
        return self

    def _check_quick(self, tasks: list[str]) -> None:
        if self.override is not None:
            raise ValueError("'override': nel eval run ignores --override with --bench; remove bench for config mode.")
        given = [name for name in _CONFIG_ONLY if getattr(self, name) is not None]
        if given:
            raise ValueError(f"{given} are config-mode settings; remove bench to use config mode.")
        if tasks and tasks != [self.bench]:
            raise ValueError(
                f"bench {self.bench!r} runs that one benchmark: set tasks to [{self.bench}] or leave them out."
            )

    def _check_config(self, tasks: list[str]) -> None:
        for field, where in _QUICK_ONLY.items():
            if getattr(self, field) is not None:
                native = type(self).model_fields[field].alias or field
                raise ValueError(f"{native!r} is a quick-mode option (set bench); in config mode use {where}.")
        if not tasks:
            raise ValueError("set tasks to the NeMo benchmarks to run, or bench for quick mode.")
        if self.config_file is not None and not Path(self.config_file).is_file():
            raise ValueError(f"config_file {self.config_file!r} does not exist.")
        if self.benchmarks is None:
            return
        if self.config_file is not None:
            raise ValueError(
                "benchmarks cannot be combined with config_file: NeMo replaces the file's benchmarks list; "
                "change one value with override (benchmarks.<i>.<key>=<value>)."
            )
        names = [b.name for b in self.benchmarks]
        if len(set(names)) != len(names):
            raise ValueError(f"benchmarks names must be unique: {names}.")
        outside = sorted(set(names) - set(tasks))
        if outside:
            raise ValueError(f"benchmarks {outside} are not in tasks {tasks}; each entry configures one task.")


class NemoBackend(BackendAdapter):
    name = "nemo"
    result_env = ("NEMO_*",)  # NeMo Evaluator's own settings go by its name
    layers = frozenset({Layer.BENCHMARK})
    lock = Path(__file__).parent
    args_model = NemoArgs
    tasks_required = False  # quick mode runs args.bench; config mode checks its tasks itself
    unsupported_hosts = {
        "Windows": "NeMo Evaluator imports the POSIX-only fcntl module (nemo_evaluator/engine/checkpoint.py)."
    }
    info = BackendInfo(
        summary="NVIDIA NeMo Evaluator: benchmarks run against an OpenAI-compatible endpoint.",
        homepage="https://github.com/NVIDIA-NeMo/Evaluator",
        docs="https://docs.nvidia.com/nemo/evaluator/latest/",
        license="Apache-2.0",
        package="nemo-evaluator",
        command="nel eval run <config file> (config mode, default), or nel eval run --bench <name> (quick mode)",
        notes=(
            "Pinned to a fork, https://github.com/thiagocrepaldi/NVIDIA-Nemo-Evaluator, that adds an "
            "entry-point plugin system, until that lands upstream.",
            "Config mode (default): quark-eval writes NeMo's config file (nemo_eval.yaml in the workdir) "
            "with one benchmark per task and runs every task in one nel eval run; override, per-benchmark "
            "settings, solvers, scoring and sandboxes all work. args.config_file uses your own NeMo file.",
            "Quick mode (args.bench): one benchmark and nel's five quick flags; nel ignores --override there.",
            "Needs a served model, an api service or a server quark-eval launches; a url ending in /v1 gets "
            "/chat/completions appended. The api_key reaches "
            "nel through its environment, never its command line or the config file.",
            "Runs nemo's local executor (NEL_INNER_EXECUTION=1): no cluster, no SSH.",
        ),
    )

    def pins(self, request: EvalRequest, wl: Workload) -> dict[Layer, Pin]:
        return {Layer.BENCHMARK: Pin.unpinned("benchmark datasets are loaded without a revision when the run starts")}

    def capabilities(self) -> Capabilities:
        # TODO(QUARK-1930): a NeMo config with a `type: docker` sandbox starts containers, without
        # labels (NeMo's DockerSandbox takes none); declared per workload once the Invocation says it.
        return Capabilities(creates_containers=False, needs_url=True)

    def check(self, wl: Workload, svc: ServiceConfig | None) -> None:
        """Also refuse a sandbox for a backend that runs in a container: NeMo starts a sandbox's
        containers on the host's Docker daemon, which the backend's own container does not reach."""
        super().check(wl, svc)
        self._check_in_container(wl)
        if getattr(wl.runtime, "kind", None) == "docker" and (where := self._sandbox(NemoArgs.parse(wl))):
            raise ValueError(
                f"nemo: {where} selects a sandbox, whose containers NeMo starts on the host's Docker daemon, which a "
                "backend's own container does not reach. Use runtime: {kind: subprocess} to run NeMo with its managed "
                "venv."
            )

    @staticmethod
    def _check_in_container(wl: Workload) -> None:
        """For a backend in a container: ``args.config_file`` and the ``conf/`` beside it, which its
        fragments come from, must be in the container where this machine has them
        (``DockerRuntimeSpec.missing_volume``), or the run is refused naming the volume to add."""
        runtime, config_file = wl.runtime, NemoArgs.parse(wl).config_file
        if not isinstance(runtime, DockerRuntimeSpec) or config_file is None or not Path(config_file).is_file():
            return
        directory = Path(config_file).resolve().parent
        for path in (Path(config_file).resolve(), directory / "conf"):
            if path.exists() and runtime.missing_volume(path):
                raise ValueError(
                    f"workload '{wl.id}': args.config_file {config_file} is not in the backend's container "
                    f'({path} is not mounted); add "{directory}:{directory}:ro" to runtime.volumes.'
                )

    @staticmethod
    def _sandbox(args: NemoArgs) -> str | None:
        """Where ``args`` select a sandbox, if they do: their own sandboxes, a benchmark's, an
        override that sets one, or the user's config file."""
        if args.sandboxes:
            return "args.sandboxes"
        for benchmark in args.benchmarks or []:
            if benchmark.sandbox:
                return f"args.benchmarks[{benchmark.name}].sandbox"
        for item in args.override or []:
            if "sandbox" in item.split("=", 1)[0]:
                return f"args.override {item.split('=', 1)[0]!r}"
        if args.config_file is not None and Path(args.config_file).is_file():
            config = yaml.safe_load(Path(args.config_file).read_text(encoding="utf-8"))
            config = config if isinstance(config, dict) else {}
            benchmarks = config.get("benchmarks")
            listed = benchmarks if isinstance(benchmarks, list) else []
            if config.get("sandboxes") or any(isinstance(b, dict) and b.get("sandbox") for b in listed):
                return f"config_file {args.config_file}"
        return None

    def build_invocation(self, request: EvalRequest, wl: Workload, workdir: Path) -> Invocation:
        args = NemoArgs.parse(wl)
        endpoint = request.endpoint_for(wl)
        if not isinstance(endpoint, ServedEndpoint):
            raise ValueError("nemo needs a served endpoint: set the workload's service engine.url.")
        url, protocol = _route(endpoint.url)
        run = [str(self.native_env().python), "-m", _NEMO_MODULE, "eval", "run"]
        # NEL_INNER_EXECUTION=1 forces the local executor (no cluster/SSH) for a direct run.
        env = {"NEL_INNER_EXECUTION": "1", "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "0")}
        files: dict[Path, str] = {}
        if args.bench is not None:
            argv = [*run, "--model-url", url, "--model-id", endpoint.model or _SERVICE, "-o", ".", *args.flags()]
            if endpoint.api_key:
                env["NEMO_API_KEY"] = endpoint.api_key
        else:
            config = _config_file(args, wl.tasks, endpoint, url, protocol)
            files[workdir / _CONFIG_NAME] = yaml.safe_dump(config, sort_keys=False)
            argv = [*run, _CONFIG_NAME, *args.flags(*_CONFIG_ONLY)]
            if endpoint.api_key:
                env[_KEY_VAR] = endpoint.api_key
        links = {}
        if args.config_file is not None:
            _check_no_file_benchmarks(request, wl.tasks)
            # NeMo looks for a config's defaults: fragments in conf/ next to the file it runs.
            fragments = Path(args.config_file).resolve().parent / "conf"
            if fragments.is_dir():
                links[workdir / "conf"] = fragments
        phase = Phase(
            argv=argv, generated_files=files, links=links, output_glob="**/eval-*.json", takes_extra_args=True
        )
        return Invocation(phases=[phase], cwd=workdir, env=env, output_glob="**/eval-*.json")

    def register_extensions(self, manifest: ExtensionManifest, inv: Invocation) -> Invocation:
        """Wire a quark_ext bundle into NeMo via the fork's plugin system (PR #1).

        A custom ``@benchmark`` file whose manifest name is one of the tasks runs as NeMo's
        file benchmark ``<file>:<name>``: the ``--bench`` value in quick mode, the
        benchmark's ``name`` in the config file. Custom scorers/environments need no wiring:
        once the bundle is installed they auto-register through the
        ``nemo_evaluator.scorers`` / ``nemo_evaluator.environments`` entry-point groups.
        """
        files = _file_benchmarks(manifest)
        if not files:
            return inv
        for phase in inv.phases:
            if "--bench" in phase.argv:
                i = phase.argv.index("--bench") + 1
                phase.argv[i] = files.get(phase.argv[i], phase.argv[i])
            for path, text in phase.generated_files.items():
                config = yaml.safe_load(text)
                for bench in config.get("benchmarks", []):
                    bench["name"] = files.get(bench["name"], bench["name"])
                phase.generated_files[path] = yaml.safe_dump(config, sort_keys=False)
        return inv

    def parse_output(self, request: EvalRequest, wl: Workload, run_dir: Path) -> BackendRun:
        args = NemoArgs.parse(wl)
        tasks = wl.tasks or ([args.bench] if args.bench else [])
        results: list[TaskResult] = []
        raw_refs: list[str] = []
        extras: dict[str, dict[str, Any]] = {}
        for task in tasks:
            native = _bundle(run_dir, task)
            if native is None:
                continue
            raw_refs.append(str(native))
            data = json.loads(native.read_text(encoding="utf-8"))
            bench = data.get("benchmark", {})
            scores = bench.get("scores", {})
            metrics = []
            for mname, mval in scores.items():
                if mname in ("summary", "breakdowns", "runtime", "categories"):
                    continue
                if isinstance(mval, dict) and "value" in mval:
                    metrics.append(Metric(name=mname, value=float(mval["value"]), stderr=_ci_halfwidth(mval)))
                elif isinstance(mval, int | float):
                    metrics.append(Metric(name=mname, value=float(mval)))
            results.append(
                TaskResult(
                    task=task,
                    request_type="generate_until",
                    n_samples={
                        "original": data.get("config", {}).get("shuffle", {}).get("ds_full_size", 0),
                        "effective": bench.get("samples", 0),
                    },
                    metrics=metrics,
                )
            )
            extras[task] = {
                "run_id": data.get("run_id"),
                "config_hash": data.get("config_hash"),
                "sdk_version": data.get("sdk_version"),
            }

        if not results:
            return BackendRun(backend={"name": "nemo"}, status="failed", error=f"no eval-*.json under {run_dir}")

        return BackendRun(
            backend={
                "name": "nemo",
                "version": extras.get(tasks[0], {}).get("sdk_version", "?"),
            },
            status="completed",
            results=results,
            extensions={"nemo": extras},
            raw_backend_output_ref=raw_refs[0] if raw_refs else None,
        )


def _route(url: str) -> tuple[str, str]:
    """NeMo wants the full route; a bare base URL gets /chat/completions."""
    for route, protocol in _ROUTES.items():
        if url.endswith(route):
            return url, protocol
    return url.rstrip("/") + "/chat/completions", "chat_completions"


def _config_file(args: NemoArgs, tasks: list[str], served: ServedEndpoint, url: str, protocol: str) -> dict[str, Any]:
    """NeMo's config file: quark-eval's endpoint, benchmarks and output, with the user's
    NeMo sections merged in (or layered over the user's own file through ``defaults``)."""
    endpoint: dict[str, Any] = {"type": "api", "url": url, "protocol": protocol, "model": served.model or _SERVICE}
    if served.api_key:
        endpoint["api_key"] = f"${{{_KEY_VAR}}}"  # NeMo expands it from the environment
    # exclude_unset, not exclude_none: an explicit null is the user's, with NeMo's meaning
    # (it deletes an inherited key; benchmarks[].shuffle_seed: null keeps dataset order).
    services = args.services.model_dump(exclude_unset=True) if args.services else {}
    cluster: dict[str, Any] = {"type": "local"}
    config: dict[str, Any] = {}
    if args.config_file is not None:
        config["defaults"] = [{"_base_": str(Path(args.config_file).resolve())}, "_self_"]
        endpoint.update(dict.fromkeys(_SERVER_ONLY))
        cluster.update(dict.fromkeys(_NOT_LOCAL))
    services[_SERVICE] = {**services.get(_SERVICE, {}), **endpoint}
    config["services"] = services
    if args.sandboxes is not None:
        config["sandboxes"] = args.sandboxes
    if args.config_file is None:
        mine = {b.name: b.model_dump(exclude_unset=True) for b in args.benchmarks or []}
        config["benchmarks"] = [_benchmark(task, mine.get(task, {})) for task in tasks]
    output = args.output.model_dump(exclude_unset=True) if args.output else {}
    config["output"] = {**output, "dir": "."}
    config["cluster"] = cluster
    return config


def _benchmark(task: str, mine: dict[str, Any]) -> dict[str, Any]:
    solver = {"type": "simple", **mine.pop("solver", {})}
    if solver["type"] not in _NO_SERVICE_SOLVERS:
        solver.setdefault("service", _SERVICE)
    return {"name": task, **mine, "solver": solver}


def _file_benchmarks(manifest: ExtensionManifest) -> dict[str, str]:
    """The bundle's custom ``@benchmark`` files for nemo: manifest name → ``<file>:<name>``."""
    return {
        e.name: f"{(manifest.root / e.path).resolve()}:{e.name}"
        for e in manifest.for_backend("nemo")
        if e.kind == "benchmark" and e.path
    }


def _check_no_file_benchmarks(request: EvalRequest, tasks: list[str]) -> None:
    """quark-eval renames a custom benchmark to ``<file>:<name>`` only in the benchmarks it
    writes; a config_file's own benchmarks are NeMo's to compose, out of its reach."""
    if request.ext is None:
        return
    custom = sorted(set(_file_benchmarks(ExtensionManifest.load(request.ext))) & set(tasks))
    if custom:
        raise ValueError(
            f"nemo: custom benchmarks {custom} cannot run from config_file, whose benchmarks quark-eval does "
            "not rewrite; name each one <file>:<name> in that file, or leave config_file out."
        )


def _bundle(run_dir: Path, task: str) -> Path | None:
    """The newest ``eval-*.json`` NeMo wrote for ``task``: NeMo writes each benchmark's bundle
    into a directory named after its environment (``_safe_name``), which for a custom
    benchmark file ``<file>:<task>`` is ``task`` too."""
    safe = re.sub(r"[^a-zA-Z0-9_.-]", "_", task)
    found = [path for path in run_dir.glob("**/eval-*.json") if path.parent.name == safe]
    return max(found, key=lambda path: path.name) if found else None


def _ci_halfwidth(mval: dict[str, Any]) -> float | None:
    lo = mval.get("bootstrap_ci_lower")
    hi = mval.get("bootstrap_ci_upper")
    if lo is None or hi is None:
        return None
    return round((float(hi) - float(lo)) / 2, 6)
