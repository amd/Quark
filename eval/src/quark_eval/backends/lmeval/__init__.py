# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""lm-eval backend — real translation + execution + native-output parsing.

Two model paths, chosen by the workload's service engine:
  • in-process: lm-eval loads the model in the backend's own venv. An ``engine.type:
    pytorch`` service, or no service at all, runs ``--model hf`` (with no service, a tiny
    CPU model — real numbers, no server); an ``engine.type: onnxruntime`` or
    ``onnxruntime-genai`` service runs ``--model onnxruntime`` or ``--model onnxruntime-genai``
    on a Model Builder export.
  • served: an ``engine.type: api`` service runs ``--model local-completions`` (or the
    engine's ``source``) against that endpoint.

build_invocation emits the real ``python -m lm_eval run`` argv; parse_output reads the
real ``results_*.json`` (the ``"metric,filter"`` key shape) into a BackendRun. This is a
genuine backend, not a stub.
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

from ...backend import BackendAdapter, BackendArgs, BackendInfo, BoolValue, Capabilities, Invocation, Phase
from ...config import EvalRequest, OnnxRuntimeEngine, ServiceConfig, Workload
from ...endpoint import Endpoint, InProcessEndpoint, ServedEndpoint
from ...envs import Accelerator
from ...extensions import ExtensionManifest
from ...host import Host
from ...pins import Layer, Pin
from ...result import BackendRun, Metric, TaskResult
from ...upstream import ArgparseCommand, Upstream
from .models import CompletionsModel, LmEvalModel, default_model_name, model_class, model_for

# Demo/validation default: a tiny CPU model so real runs finish in seconds.
_DEFAULT_HF_MODEL = "EleutherAI/pythia-14m"


class LmEvalArgs(BackendArgs):
    """``lm_eval run`` options, as declared in ``lm_eval/_cli/run.py`` at the pinned
    lm-evaluation-harness commit (see this backend's ``pyproject.toml``)."""

    refused: ClassVar[dict[str, str]] = {
        "tasks": "is set by quark-eval from the workload's tasks.",
        "output_path": "is set by quark-eval: results go under output_dir.",
        "config": "is lm-eval's own config file; quark-eval builds the lm_eval command from its "
        "own config, so put those settings in args.",
    }
    short_options: ClassVar[dict[str, str]] = {
        "C": "config",
        "t": "tasks",
        "M": "model",
        "a": "model_args",
        "L": "limit",
        "c": "use_cache",
        "f": "num_fewshot",
        "b": "batch_size",
        "o": "output_path",
        "s": "log_samples",
        "E": "samples",
        "v": "verbosity",
        "w": "write_out",
        "x": "predict_only",
    }
    abbreviations: ClassVar[bool] = True
    upstream: ClassVar[tuple[Upstream, ...]] = (
        ArgparseCommand("lm_eval._cli.harness", "HarnessCLI()._parser", ("run",)),
    )
    checked_against: ClassVar[str] = "0.4.14.dev0 @ d6de81643928"

    model: str | None = None
    """Model name (default: hf); quark-eval picks it from the service engine when unset."""
    model_args: dict[str, Any] | None = None
    """Model arguments, merged over what the service supplies (base_url and model, or pretrained)."""
    apply_chat_template: bool | str | None = None
    """Apply chat template to prompts (optional template name)."""
    limit: int | float | None = None
    """Limit examples per task (integer count or fraction)."""
    use_cache: str | None = None
    """Path to cache model responses (skips repeated inference)."""
    num_fewshot: int | None = None
    """Number of examples in few-shot context."""
    batch_size: int | str | None = None
    """Batch size: 'auto', 'auto:N' (auto-tune N times), or integer (default: 1)."""
    max_batch_size: int | None = None
    """Maximum batch size when using batch_size auto."""
    device: str | None = None
    """Device to use (e.g. cuda, cuda:0, cpu, mps); quark-eval sets cpu for an in-process model when unset."""
    gen_kwargs: dict[str, Any] | None = None
    """Generation arguments (temperature, max_gen_toks, until, ...)."""
    log_samples: bool | None = None
    """Save all model outputs and documents for post-hoc analysis."""
    samples: dict[str, list[int]] | str | None = None
    """Task names mapped to sample indices, e.g. {task1: [0, 1, 2]}. Incompatible with limit."""
    cache_requests: bool | Literal["true", "refresh", "delete"] | None = None
    """Cache preprocessed prompts: true, refresh or delete."""
    check_integrity: bool | None = None
    """Run task test suite validation."""
    system_instruction: str | None = None
    """Add custom system instruction."""
    fewshot_as_multiturn: Annotated[bool | None, BoolValue()] = None
    """Use fewshot as multi-turn conversation. Auto-enabled with apply_chat_template; false disables it."""
    include_path: str | None = None
    """Additional directory for external tasks."""
    plugins: list[str] | None = None
    """Plugin modules to import before evaluation so their @register_* decorators run."""
    verbosity: str | None = None
    """(Deprecated) Log level. Use the LMEVAL_LOG_LEVEL environment variable instead."""
    write_out: bool | None = None
    """Print prompts for first few documents."""
    show_config: bool | None = None
    """Display full task configuration after evaluation."""
    wandb_args: dict[str, Any] | None = None
    """Weights & Biases init arguments."""
    wandb_config_args: dict[str, Any] | None = None
    """Weights & Biases config arguments."""
    trackio_args: dict[str, Any] | None = None
    """Trackio init arguments (e.g. project: my-evals)."""
    hf_hub_log_args: dict[str, Any] | None = None
    """Hugging Face Hub logging arguments."""
    predict_only: bool | None = None
    """Save predictions only, skip metric computation."""
    seed: int | str | None = None
    """Random seeds: one integer for all four, or 'python,numpy,torch,fewshot' with None to leave one unset."""
    trust_remote_code: bool | None = None
    """Allow executing remote code from Hugging Face Hub."""
    confirm_run_unsafe_code: bool | None = None
    """Confirm understanding of unsafe code execution risks."""
    metadata: dict[str, Any] | None = None
    """Arguments merged with model_args; required for some tasks such as RULER."""


class LmEvalBackend(BackendAdapter):
    name = "lm-eval"
    result_env = ("LMEVAL_*",)  # lm-eval's own settings go by its name
    layers = frozenset({Layer.BENCHMARK})
    lock = Path(__file__).parent
    accelerated = True  # in-process models run on the machine's GPU
    args_model = LmEvalArgs
    info = BackendInfo(
        summary="EleutherAI's LM Evaluation Harness: few-shot evaluation of language models on hundreds of tasks.",
        homepage="https://github.com/EleutherAI/lm-evaluation-harness",
        docs="https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/interface.md",
        license="MIT",
        package="lm-eval",
        command="python -m lm_eval run",
        notes=(
            "An api service runs served (--model local-completions, or the engine's source); a base URL "
            "(.../v1) gets the model's route (/completions, /chat/completions). Its api_key reaches lm-eval "
            "as OPENAI_API_KEY, never on its command line. A pytorch "
            "service runs in-process (--model hf); no service runs the tiny CPU demo model "
            f"{_DEFAULT_HF_MODEL}.",
            "Its virtualenv gets the PyTorch build for the machine's accelerator (cpu, cuda or rocm), or cuda12 "
            "(CUDA 12, for GPUs CUDA 13 dropped) when QUARK_EVAL_ACCELERATOR says so.",
            "An in-process model runs with --device cpu unless args.device is set.",
            "Its own task list: `lm-eval ls tasks`, run with this backend's python.",
        ),
    )

    def pins(self, request: EvalRequest, wl: Workload) -> dict[Layer, Pin]:
        return {
            Layer.BENCHMARK: Pin.unpinned(
                "datasets are downloaded from the Hugging Face hub by name when the run starts; no revision is set"
            )
        }

    def capabilities(self) -> Capabilities:
        # in-process hf (no URL) OR served local-completions; a URL is never required.
        return Capabilities(creates_containers=False, needs_url=False)

    def accelerator_for(self, wl: Workload, svc: ServiceConfig | None) -> Accelerator:
        model = _model(svc, svc.endpoint if svc else None, LmEvalArgs.parse(wl))
        return model.accelerator(super().accelerator_for(wl, svc))

    def check(self, wl: Workload, svc: ServiceConfig | None) -> None:
        super().check(wl, svc)
        env = self.native_env(wl, svc)
        if env.accelerator is not None:
            _model(svc, svc.endpoint if svc else None, LmEvalArgs.parse(wl)).check(env.accelerator, env.managed)

    def build_invocation(self, request: EvalRequest, wl: Workload, workdir: Path) -> Invocation:
        args = LmEvalArgs.parse(wl)
        svc = request.service_for(wl)
        endpoint = request.endpoint_for(wl)
        native = self.native_env(wl, svc)
        model_type, margs = _model_args(svc, endpoint, args)

        argv = [
            *_model(svc, endpoint, args).command(native),
            "run",
            "--model",
            model_type,
            "--model_args",
            ",".join(margs),
            "--tasks",
            ",".join(wl.tasks),
            "--output_path",
            "results",  # F2: relative to cwd(=workdir); avoids doubled path
        ]
        # The no-service demo model runs on CPU. A model the workload's service names gets
        # lm-eval's own default: the GPU when there is one.
        if svc is None and args.device is None:
            argv += ["--device", "cpu"]
        argv += args.flags("model", "model_args")

        env = {"HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "0")}
        # lm-eval bootstraps its stderr in a pool of one process per CPU, which deadlocks when the host
        # cannot run that many (a Windows machine with more than 61 logical CPUs): bootstrap serially.
        pool_limit = Host.current().max_pool_processes
        if pool_limit is not None and (os.cpu_count() or 1) > pool_limit:
            env["DISABLE_MULTIPROC"] = "1"
        if isinstance(endpoint, ServedEndpoint) and endpoint.api_key:
            env["OPENAI_API_KEY"] = endpoint.api_key  # lm-eval's API models send it as a bearer token
        phase = Phase(argv=argv, env=env, output_glob="**/results_*.json", takes_extra_args=True)
        return Invocation(phases=[phase], cwd=workdir, output_glob="**/results_*.json")

    def register_extensions(self, manifest: ExtensionManifest, inv: Invocation) -> Invocation:
        """Wire a quark_ext bundle into lm-eval's own plugin surface.

        Custom task YAMLs → ``--include_path <bundle>/lm-eval/tasks``; custom
        model/filter/metric/aggregation modules → ``--plugins <module>`` so their
        ``@register_*`` decorators run in-process. An installed bundle would auto-register
        via the ``lm_eval.*`` entry-point groups and need neither flag; these are the
        explicit escape hatches for the in-process dev path.
        """
        entries = manifest.for_backend("lm-eval")
        if not entries:
            return inv
        argv = list(inv.phases[0].argv)
        for entry in entries:
            if entry.kind == "task" and entry.path:
                argv += ["--include_path", str((manifest.root / entry.path).resolve())]
        plugin_mods = [e.module for e in entries if e.kind != "task" and e.module]
        if plugin_mods:
            argv += ["--plugins", *plugin_mods]
        inv.phases[0].argv = argv
        return inv

    def parse_output(self, request: EvalRequest, wl: Workload, run_dir: Path) -> BackendRun:
        matches = sorted(glob.glob(str(run_dir / "**" / "results_*.json"), recursive=True))
        if not matches:
            return BackendRun(backend={"name": "lm-eval"}, status="failed", error=f"no results_*.json under {run_dir}")
        native = Path(matches[-1])
        data = json.loads(native.read_text(encoding="utf-8"))

        results = []
        for task, block in data.get("results", {}).items():
            hib = data.get("higher_is_better", {}).get(task, {})
            nsamp = data.get("n-samples", {}).get(task, {})
            metrics = _metrics_from_block(block, hib)
            results.append(
                TaskResult(
                    task=task,
                    request_type="loglikelihood",
                    n_shot=(data.get("n-shot", {}) or {}).get(task),
                    n_samples={"original": nsamp.get("original", 0), "effective": nsamp.get("effective", 0)},
                    metrics=metrics,
                )
            )

        return BackendRun(
            backend={"name": "lm-eval", "version": data.get("lm_eval_version", "?")},
            status="completed",
            results=results,
            provenance={
                "model_source": data.get("model_source"),
                "total_evaluation_time_seconds": data.get("total_evaluation_time_seconds"),
            },
            extensions={
                "lm-eval": {
                    "model_name": data.get("model_name"),
                    "task_hashes": data.get("task_hashes", {}),
                    "versions": data.get("versions", {}),
                }
            },
            raw_backend_output_ref=str(native),
        )


def _model_args(svc: ServiceConfig | None, endpoint: Endpoint | None, args: LmEvalArgs) -> tuple[str, list[str]]:
    """Resolve lm-eval's ``--model`` type and ``--model_args`` from the service, where its model
    is reached (``endpoint``) and the workload.

    Served → ``local-completions`` against the endpoint's URL; in-process → the model of the
    engine; ``args.model`` overrides any of them. ``--model_args`` is ``_resolved_model_args``
    in lm-eval's ``key=value`` form.
    """
    margs = _resolved_model_args(svc, endpoint, args)
    return _model_type(svc, endpoint, args), [f"{k}={v}" for k, v in margs.items()]


def _resolved_model_args(svc: ServiceConfig | None, endpoint: Endpoint | None, args: LmEvalArgs) -> dict[str, Any]:
    """``args.model_args`` over what the endpoint fills in: ``base_url`` (the full route lm-eval
    posts to) / ``model`` when served;
    ``pretrained``, an onnx engine's ``execution_provider``, then the engine's
    ``load_options`` in-process; or the CPU demo model in float32 when there is no service.
    ``endpoint`` is None for a launched server not up yet: its address is left out."""
    if svc is None:
        defaults: dict[str, Any] = {"pretrained": _DEFAULT_HF_MODEL, "dtype": "float32"}
    elif isinstance(endpoint, InProcessEndpoint):
        engine = endpoint.engine
        defaults = {"pretrained": engine.model}
        if isinstance(engine, OnnxRuntimeEngine):
            defaults["execution_provider"] = engine.provider
        defaults |= engine.load_options
    elif isinstance(endpoint, ServedEndpoint):
        route = model_class(_model_type(svc, endpoint, args)).route
        defaults = {"base_url": endpoint.route(route) if route else endpoint.url, "model": endpoint.model}
    else:
        defaults = {"model": svc.id}
    merged = {k: v for k, v in defaults.items() if v is not None}
    merged.update(args.model_args or {})  # what the user writes wins
    return merged


def _model(svc: ServiceConfig | None, endpoint: Endpoint | None, args: LmEvalArgs) -> LmEvalModel:
    """The lm-eval model this workload runs, on the ``--model_args`` its command gets."""
    return model_for(_model_type(svc, endpoint, args), _resolved_model_args(svc, endpoint, args))


def _model_type(svc: ServiceConfig | None, endpoint: Endpoint | None, args: LmEvalArgs) -> str:
    """lm-eval's ``--model``: the workload's ``args.model``, else the one for where its model is
    (``endpoint``): ``hf`` for the demo model when there is no service, an in-process engine's own,
    a served endpoint's ``source``, else ``local-completions``."""
    if args.model:
        return args.model
    if svc is None:
        return "hf"
    if isinstance(endpoint, InProcessEndpoint):
        return default_model_name(endpoint.engine)
    if isinstance(endpoint, ServedEndpoint) and endpoint.source:
        return endpoint.source
    return CompletionsModel.name


def _metrics_from_block(block: dict[str, Any], higher_is_better: dict[str, bool]) -> list[Metric]:
    """Turn lm-eval's ``"metric,filter"`` keys into typed Metric objects.

    Pairs ``<m>,<f>`` values with ``<m>_stderr,<f>``; skips the fixed name/alias/sample_len.
    """
    values: dict[tuple[str, str], float] = {}
    stderrs: dict[tuple[str, str], float] = {}
    for key, val in block.items():
        if key in ("name", "alias", "sample_len") or "," not in key:
            continue
        metric_part, _, flt = key.partition(",")
        if metric_part.endswith("_stderr"):
            # lm-eval writes "N/A" when it cannot estimate one (a single sample, limit: 1).
            if isinstance(val, int | float):
                stderrs[(metric_part[:-7], flt)] = float(val)
        else:
            if isinstance(val, int | float):
                values[(metric_part, flt)] = float(val)
    out = []
    for (m, flt), v in values.items():
        out.append(
            Metric(
                name=m,
                value=v,
                filter=flt or None,
                stderr=stderrs.get((m, flt)),
                higher_is_better=higher_is_better.get(m),
            )
        )
    return out
