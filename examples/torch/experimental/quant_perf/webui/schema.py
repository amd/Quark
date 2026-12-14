#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Form schema derived from the ``quark-quant-perf`` argparse parser, and form -> command conversion.

The Quant-Perf parser is the single source of truth for options, defaults and choices. This module
adds UI hints (grouping, widgets, bounds), the GPU selection (``--gpu-id`` + tensor parallelism), and
the agent settings. It also builds the equivalent ``quark-quant-perf`` command shown in the UI and
used by the permission policy to recognise the run's own launch.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .cli_schema import KV_CACHE_MODES, QP_COMMAND, QuarkBindings

GSM8K_MAX_SAMPLES = 1319
DEFAULT_MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-1"]
AUTONOMY_LEVELS = ["full", "assisted", "strict"]
NARRATION_MODES = ["milestones", "final"]
MAX_EXTRA_INSTRUCTIONS = 4000
SESSION_SUBDIR = "session"
GFX_TO_GPU_TYPE = {"mi300": "mi300x", "mi325": "mi325x", "mi355": "mi355x"}

GROUPS = [
    {"id": "model", "title": "Model & target"},
    {"id": "support", "title": "Day-0 model support"},
    {"id": "accuracy", "title": "Accuracy & search"},
    {"id": "performance", "title": "Performance"},
    {"id": "runtime", "title": "Runtime (GPUs and vLLM)"},
    {"id": "agent", "title": "Agent"},
    {"id": "eval", "title": "Evaluation profile", "advanced": True},
    {"id": "backends", "title": "Backends & sources", "advanced": True},
    {"id": "optimization", "title": "Optimization & tuning", "advanced": True},
    {"id": "recovery", "title": "Recovery & resume", "advanced": True},
]

# UI hints keyed by argparse dest. Every CLI option must appear here (enforced by tests).
# "hidden" options are set by the server from other fields.
FIELD_UI: dict[str, dict[str, Any]] = {
    "model_dir": {"group": "model", "label": "Model", "widget": "path", "placeholder": "/models/Qwen3.5-35B-A3B"},
    "base_model": {
        "group": "model",
        "label": "Baseline model",
        "widget": "path",
        "placeholder": "defaults to the model",
    },
    "framework": {"group": "model", "label": "Framework"},
    "gpu_type": {"group": "model", "label": "GPU type"},
    "quant_strategy": {
        "group": "model",
        "label": "Fixed quantization recipe",
        "placeholder": "empty = mixed-precision search",
        "note": "Set this for direct PTQ; leave empty to search mixed-precision configurations.",
    },
    "layer_precision_candidates": {"group": "model", "label": "Layer precision modes", "widget": "layer_modes"},
    "kv_cache_precision_candidates": {"group": "model", "label": "KV cache modes", "widget": "kv_modes"},
    "kv_cache_scheme": {"group": "model", "label": "KV cache scheme"},
    "exclude_layers": {"group": "model", "label": "Exclude layers", "widget": "list", "placeholder": "*lm_head*"},
    "file2file_export": {"group": "model", "label": "File-to-file export"},
    "skip_quantization": {"group": "model", "label": "Skip quantization (model is already quantized)"},
    "hf_trust_remote_code": {"group": "model", "label": "Trust model-repository code (Transformers)"},
    "accuracy_gap": {"group": "accuracy", "label": "Max relative accuracy loss", "min": 0.0, "max": 1.0, "step": 0.005},
    "max_search_candidates": {"group": "accuracy", "label": "Max search candidates", "min": 0, "note": "0 = all"},
    "search_gsm8k_num_samples": {
        "group": "accuracy",
        "label": "GSM8K samples per search candidate",
        "min": 1,
        "max": GSM8K_MAX_SAMPLES,
        "placeholder": "same as the accuracy gate",
    },
    "gsm8k_num_samples": {
        "group": "accuracy",
        "label": "GSM8K samples for the accuracy gate",
        "min": 1,
        "max": GSM8K_MAX_SAMPLES,
    },
    "baseline_floor": {"group": "accuracy", "label": "Baseline GSM8K floor", "min": 0.0, "max": 1.0, "step": 0.01},
    "search_timeout": {"group": "accuracy", "label": "Search timeout (s)", "min": 1},
    "search_gpu_memory_utilization": {
        "group": "accuracy",
        "label": "Search GPU memory utilization",
        "min": 0.05,
        "max": 1.0,
        "step": 0.05,
        "placeholder": "vLLM default",
    },
    "calib_dataset": {"group": "accuracy", "label": "Calibration dataset"},
    "num_calib_data": {"group": "accuracy", "label": "Calibration samples", "min": 1},
    "calib_seqlen": {"group": "accuracy", "label": "Calibration seq len", "min": 1},
    "performance_mode": {"group": "performance", "label": "Performance mode", "placeholder": "off"},
    "target_gain": {
        "group": "performance",
        "label": "Target throughput gain (x)",
        "min": 1.0,
        "step": 0.05,
        "note": "Setting a target implies optimize.",
    },
    "isl": {"group": "performance", "label": "Input length", "min": 1},
    "osl": {"group": "performance", "label": "Output length", "min": 1},
    "bench_concurrency": {"group": "performance", "label": "Benchmark concurrency", "min": 1},
    "eval_discovery": {"group": "eval", "label": "Eval profile discovery"},
    "eval_no_llm": {"group": "eval", "label": "Disable LLM extraction from eval docs"},
    "eval_task": {"group": "eval", "label": "Eval task"},
    "eval_num_fewshot": {"group": "eval", "label": "Few-shot examples", "min": 0},
    "eval_prompting_strategy": {"group": "eval", "label": "Prompting strategy"},
    "eval_thinking_mode": {"group": "eval", "label": "Thinking mode"},
    "eval_max_gen_toks": {"group": "eval", "label": "Max generated tokens", "min": 1},
    "search_moe_backend": {"group": "backends", "label": "Search MoE backend"},
    "inference_moe_backend": {"group": "backends", "label": "Inference MoE backend"},
    "mxfp4_moe_backend": {"group": "backends", "label": "MXFP4 MoE backend"},
    "w4a8_gemm_backend": {"group": "backends", "label": "W4A8 GEMM backend"},
    "mxfp4_gemm_backend": {"group": "backends", "label": "MXFP4 GEMM backend"},
    "aiter_config_fmoe": {"group": "backends", "label": "AITER FMoE config CSV", "widget": "path"},
    "workspace_source": {"group": "backends", "label": "Workspace source policy"},
    "framework_repo": {"group": "backends", "label": "Framework repo", "widget": "path"},
    "kernel_repo": {"group": "backends", "label": "Kernel repo", "widget": "path"},
    "top_kernels": {"group": "optimization", "label": "Top kernels", "min": 1},
    "bottleneck_mode": {"group": "optimization", "label": "Bottleneck mode"},
    "tracelens_gpu_arch_json": {"group": "optimization", "label": "TraceLens GPU arch JSON", "widget": "path"},
    "keep_floor": {"group": "optimization", "label": "Retention floor", "min": 0.0, "step": 0.005},
    "geak_model": {"group": "optimization", "label": "GEAK model"},
    "geak_direction_budget": {"group": "optimization", "label": "GEAK direction budget", "min": 1},
    "geak_timeout": {"group": "optimization", "label": "GEAK timeout (s)", "min": 1},
    "geak_mode": {"group": "optimization", "label": "GEAK mode"},
    "geak_e2e_timeout": {"group": "optimization", "label": "GEAK e2e timeout (s)", "min": 1},
    "fix_base_framework": {"group": "recovery", "label": "Fix base framework"},
    "recheck_baseline": {"group": "recovery", "label": "Recheck baseline"},
    "retry_accuracy_gate": {"group": "recovery", "label": "Retry accuracy gate"},
    "retry_perfopt": {"group": "recovery", "label": "Retry PerfOpt"},
    "retry_compatibility": {"group": "recovery", "label": "Retry model support"},
    "day0_support": {
        "group": "support",
        "label": "Enable Day-0 support",
        "note": "Off by default. Enable for new-model support exploration: runtime discovery, managed repair, "
        "and compatibility-driven export fallback. This choice controls the later recovery workflow.",
    },
    "server_port": {"group": "runtime", "label": "vLLM server port", "min": 1, "max": 65535},
    "server_extra_args": {
        "group": "runtime",
        "label": "Atom server options",
        "widget": "lines",
        "placeholder": "-tp 8",
        "note": "One --server-extra-arg per line (framework atom only).",
    },
    "gpu_id": {"group": "runtime", "hidden": True},
    "vllm_extra_args": {"group": "runtime", "hidden": True},
    "session_dir": {"group": "runtime", "hidden": True},
}

RUNTIME_FIELDS: list[dict[str, Any]] = [
    {
        "dest": "gpus",
        "label": "GPUs",
        "kind": "gpus",
        "help": "Consecutive GPUs: the first becomes --gpu-id, the count becomes the tensor-parallel size.",
    },
    {
        "dest": "tensor_parallel",
        "label": "Tensor parallel",
        "kind": "int",
        "min": 1,
        "help": 'Passed as --vllm-extra-arg "--tensor-parallel-size N".',
    },
    {
        "dest": "extra_args",
        "label": "Extra vLLM args",
        "kind": "str",
        "default": "",
        "help": "Appended to --vllm-extra-arg (shell-style quoting).",
    },
]


def agent_fields(settings: AgentSettings) -> list[dict[str, Any]]:
    fields: list[dict[str, Any]] = [
        {
            "dest": "model",
            "label": "Model",
            "kind": "str",
            "choices": settings.models,
            "default": settings.default_model,
            "help": "Claude model driving the run. It can be switched mid-run.",
        },
        {
            "dest": "autonomy",
            "label": "Autonomy",
            "kind": "str",
            "choices": AUTONOMY_LEVELS,
            "default": "full",
            "help": "full: never waits for approval (any command, tool or relaunch). assisted: asks outside the "
            "policy, resumes on its own up to 3 times. strict: also asks before any relaunch.",
        },
        {
            "dest": "narration",
            "label": "Narration",
            "kind": "str",
            "choices": NARRATION_MODES,
            "default": "milestones",
            "help": "milestones: comment on each stage and candidate. final: wake only on failure and completion.",
        },
        {
            "dest": "max_turns",
            "label": "Max turns",
            "kind": "int",
            "min": 1,
            "default": None,
            "placeholder": "no limit",
        },
        {
            "dest": "extra_instructions",
            "label": "Extra instructions",
            "kind": "text",
            "default": "",
            "help": "Appended to the prompt.",
        },
    ]
    if settings.mock:
        fields += [
            {
                "dest": "scenario",
                "label": "Mock scenario",
                "kind": "str",
                "choices": sorted(settings.scenarios),
                "default": "done" if "done" in settings.scenarios else sorted(settings.scenarios)[0],
                "descriptions": settings.scenarios,
                "help": "MOCK server: a scripted quark-quant-perf replaces the real pipeline.",
            },
            {"dest": "mock_speed", "label": "Mock speed", "kind": "float", "min": 0.1, "max": 100.0, "default": 1.0},
        ]
    return fields


_RESERVED_VLLM_FLAGS = {"-tp", "--tensor-parallel-size", "--tensor_parallel_size", "--port", "--host"}
_HF_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


class FormError(ValueError):
    """Raised when a submitted form is invalid. ``errors`` maps field dest -> message."""

    def __init__(self, errors: dict[str, str]) -> None:
        super().__init__("; ".join(f"{k}: {v}" for k, v in errors.items()))
        self.errors = errors


@dataclass
class AgentSettings:
    """Server-level agent configuration (from ``python -m webui`` options)."""

    models: list[str] = field(default_factory=lambda: list(DEFAULT_MODELS))
    default_model: str = DEFAULT_MODELS[0]
    mock: bool = False
    scenarios: dict[str, str] = field(default_factory=dict)


@dataclass
class AgentSpec:
    model: str
    autonomy: str
    narration: str
    max_turns: int | None
    extra_instructions: str
    scenario: str | None = None
    mock_speed: float = 1.0


@dataclass
class CommandSpec:
    """A validated form: the equivalent quark-quant-perf command plus the agent settings."""

    options: list[str]  # quark-quant-perf options except --session-dir
    gpus: list[int]
    tp: int
    agent: AgentSpec
    values: dict[str, Any] = field(default_factory=dict)

    @property
    def mock(self) -> bool:
        return self.agent.scenario is not None

    @property
    def gpu_id(self) -> int:
        return self.gpus[0]

    @staticmethod
    def session_dir(run_dir: Path | str) -> str:
        return str(Path(run_dir) / SESSION_SUBDIR)

    def argv(self, run_dir: Path | str) -> list[str]:
        return [QP_COMMAND, *self.options, "--session-dir", self.session_dir(run_dir)]

    def command_str(self, run_dir: Path | str) -> str:
        """The equivalent command, one option per line (the agent builds its own from the prompt)."""
        lines: list[str] = []
        argv = self.argv(run_dir)[1:]
        for i, token in enumerate(argv):
            if token.startswith("--") and not (i and argv[i - 1] == "--vllm-extra-arg"):
                lines.append(shlex.quote(token))
            elif lines:
                lines[-1] += " " + shlex.quote(token)
        return " \\\n  ".join([QP_COMMAND, *lines])


def validate_options(bindings: QuarkBindings, options: list[str]) -> argparse.Namespace:
    """Parse ``options`` with quark-quant-perf's parser and build its run spec, as the CLI does at startup.

    :raises FormError: With the parser's or the spec's own message.
    """
    stderr = io.StringIO()
    try:
        with contextlib.redirect_stderr(stderr):
            args = bindings.parser.parse_args([*options, "--session-dir", "/tmp/x"])
    except SystemExit as exc:  # argparse reports errors by exiting
        message = stderr.getvalue().strip().splitlines()[-1:] or [f"exit {exc.code}"]
        raise FormError({"form": f"quark-quant-perf rejected the generated arguments: {message[0]}"}) from exc
    if bindings.build_spec is not None:
        try:
            bindings.build_spec(args)
        except (ValueError, TypeError) as exc:
            raise FormError({"form": f"quark-quant-perf rejected the configuration: {exc}"}) from exc
    return args


def is_hf_repo_id(value: str) -> bool:
    """True when ``value`` looks like a Hub repo id rather than a filesystem path."""
    return bool(_HF_REPO_ID.match(value)) and not value.startswith((".", "~")) and not Path(value).exists()


def cli_actions(parser: argparse.ArgumentParser) -> list[argparse.Action]:
    return [a for a in parser._actions if a.dest != "help"]


def _action_kind(action: argparse.Action) -> str:
    if isinstance(action, argparse._StoreTrueAction | argparse.BooleanOptionalAction):
        return "bool"
    if action.type is int:
        return "int"
    if action.type is float:
        return "float"
    return "str"


def _appends(action: argparse.Action) -> bool:
    """A repeatable option (``action="append"``, not ``"extend"``): one flag per value."""
    return isinstance(action, argparse._AppendAction) and action.nargs is None


def _multiple(action: argparse.Action) -> bool:
    return action.nargs in ("+", "*") or _appends(action)


def build_schema(bindings: QuarkBindings, settings: AgentSettings) -> dict[str, Any]:
    """Return the JSON form schema consumed by the frontend."""
    fields = []
    for action in cli_actions(bindings.parser):
        ui = FIELD_UI.get(action.dest, {"group": "backends"})
        if ui.get("hidden"):
            continue
        choices = [c for c in action.choices if c is not None] if action.choices else None
        fields.append(
            {
                "dest": action.dest,
                "flags": list(action.option_strings),
                "kind": _action_kind(action),
                "multiple": _multiple(action),
                "default": action.default,
                "choices": choices,
                "required": bool(action.required),
                "help": (action.help or "").replace("%%", "%"),
                **ui,
            }
        )
    return {
        "groups": GROUPS,
        "fields": fields,
        "runtime": RUNTIME_FIELDS,
        "agent": agent_fields(settings),
        "gpu_types": bindings.gpu_types,
        "layer_modes": bindings.layer_modes,
        "default_layer_modes": bindings.default_layer_modes,
        "kv_cache_modes": KV_CACHE_MODES,
        "gsm8k_max_samples": GSM8K_MAX_SAMPLES,
        "mock": settings.mock,
    }


def _coerce(action: argparse.Action, raw: Any, errors: dict[str, str]) -> Any:
    """Convert a JSON form value into the Python value argparse would produce, or None if unset."""
    kind = _action_kind(action)
    dest = action.dest
    if kind == "bool":
        if raw in (None, ""):
            return action.default  # None stays "unset" for tri-state BooleanOptionalAction flags
        if not isinstance(raw, bool):
            errors[dest] = "must be true or false"
            return None
        return raw
    if _multiple(action):
        if raw in (None, "", []):
            return None
        if isinstance(raw, str):  # appended values may contain spaces ("-tp 8"): one per line
            raw = raw.splitlines() if _appends(action) else raw.split()
        items = raw
        if not isinstance(items, list) or not all(isinstance(i, str) and i.strip() for i in items):
            errors[dest] = "must be a list of non-empty strings"
            return None
        return [i.strip() for i in items]
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    try:
        value: Any
        if kind == "int":
            if isinstance(raw, float) and not raw.is_integer():
                raise ValueError
            value = int(raw)
        elif kind == "float":
            value = float(raw)
        else:
            value = str(raw).strip()
    except (TypeError, ValueError):
        errors[dest] = f"must be a valid {kind}"
        return None
    if action.choices and value not in action.choices:
        errors[dest] = f"must be one of {', '.join(str(c) for c in action.choices if c is not None)}"
    return value


def _check_bounds(dest: str, value: Any, errors: dict[str, str]) -> None:
    ui = FIELD_UI.get(dest, {})
    if value is None or isinstance(value, bool | list | str):
        return
    if "min" in ui and value < ui["min"]:
        errors[dest] = f"must be >= {ui['min']}"
    elif "max" in ui and value > ui["max"]:
        errors[dest] = f"must be <= {ui['max']}"


def _within_roots(path: Path, roots: list[Path]) -> bool:
    resolved = path.expanduser().resolve()
    return any(resolved == root or root in resolved.parents for root in roots)


def _build_agent(raw: Any, settings: AgentSettings, errors: dict[str, str]) -> AgentSpec:
    raw = raw if isinstance(raw, dict) else {}
    model = raw.get("model") or settings.default_model
    if model not in settings.models:
        errors["model"] = f"must be one of {', '.join(settings.models)}"
    autonomy = raw.get("autonomy") or "full"
    if autonomy not in AUTONOMY_LEVELS:
        errors["autonomy"] = f"must be one of {', '.join(AUTONOMY_LEVELS)}"
    narration = raw.get("narration") or "milestones"
    if narration not in NARRATION_MODES:
        errors["narration"] = f"must be one of {', '.join(NARRATION_MODES)}"
    max_turns = raw.get("max_turns")
    if max_turns in ("", None):
        max_turns = None
    elif not isinstance(max_turns, int) or isinstance(max_turns, bool) or max_turns < 1:
        errors["max_turns"] = "must be a positive integer or empty"
        max_turns = None
    extra = raw.get("extra_instructions") or ""
    if not isinstance(extra, str) or len(extra) > MAX_EXTRA_INSTRUCTIONS:
        errors["extra_instructions"] = f"must be text of at most {MAX_EXTRA_INSTRUCTIONS} characters"
        extra = ""
    scenario: str | None = None
    speed = 1.0
    if settings.mock:
        scenario = raw.get("scenario") or ("done" if "done" in settings.scenarios else None)
        if scenario not in settings.scenarios:
            errors["scenario"] = f"must be one of {', '.join(sorted(settings.scenarios))}"
        try:
            raw_speed = raw.get("mock_speed")
            speed = 1.0 if raw_speed in (None, "") else float(raw_speed)
            if not 0.1 <= speed <= 100:
                raise ValueError
        except (TypeError, ValueError):
            errors["mock_speed"] = "must be between 0.1 and 100"
            speed = 1.0
    elif raw.get("scenario"):
        errors["scenario"] = "mock runs are only available when the server is started with --mock"
    return AgentSpec(model, autonomy, narration, max_turns, extra.strip(), scenario, speed)


def build_command(
    form: dict[str, Any],
    bindings: QuarkBindings,
    *,
    allowed_roots: list[Path] | None = None,
    agent_settings: AgentSettings | None = None,
) -> CommandSpec:
    """Validate a submitted form and translate it to quark-quant-perf options and agent settings.

    :param form: ``{"args": {dest: value}, "runtime": {...}, "agent": {...}}`` as posted by the frontend.
    :param bindings: Quark bindings (Quant-Perf parser, precision modes).
    :param allowed_roots: When given, local model/repo paths must live under one of these.
    :param agent_settings: Server agent settings; defaults to the built-in model list, no mock.
    :raises FormError: On any validation error.
    """
    settings = agent_settings or AgentSettings()
    parser = bindings.parser
    errors: dict[str, str] = {}
    raw_args = form.get("args") or {}
    raw_runtime = form.get("runtime") or {}
    if not isinstance(raw_args, dict) or not isinstance(raw_runtime, dict):
        raise FormError({"form": "args and runtime must be objects"})

    actions = {a.dest: a for a in cli_actions(parser) if not FIELD_UI.get(a.dest, {}).get("hidden")}
    unknown = sorted(set(raw_args) - set(actions))
    if unknown:
        errors["form"] = f"unknown option(s): {', '.join(unknown)}"
    values = {dest: _coerce(action, raw_args.get(dest), errors) for dest, action in actions.items()}
    for dest, value in values.items():
        if dest not in errors:
            _check_bounds(dest, value, errors)

    model_dir = values.get("model_dir")
    if not model_dir:
        errors["model_dir"] = "required"
    roots = [r.expanduser().resolve() for r in allowed_roots] if allowed_roots is not None else None
    path_fields = (
        "model_dir",
        "base_model",
        "framework_repo",
        "kernel_repo",
        "tracelens_gpu_arch_json",
        "aiter_config_fmoe",
    )
    for dest in path_fields:
        path_value = values.get(dest)
        if not path_value or dest in errors or (dest in ("model_dir", "base_model") and is_hf_repo_id(path_value)):
            continue
        if roots is not None and not _within_roots(Path(path_value), roots):
            errors[dest] = "path is outside the allowed roots: " + ", ".join(map(str, roots))

    gpu_type = values.get("gpu_type") or "mi355x"
    layer = values.get("layer_precision_candidates")
    if layer:
        allowed = set(bindings.layer_modes.get(gpu_type, [])) | {"native"}
        bad = [m for m in layer if m not in allowed]
        if bad:
            errors["layer_precision_candidates"] = f"not available on {gpu_type}: {', '.join(bad)}"
        values["layer_precision_candidates"] = [m for m in layer if m != "native"] or None
    kv = values.get("kv_cache_precision_candidates")
    if kv:
        bad = [m for m in kv if m not in KV_CACHE_MODES]
        if bad:
            errors["kv_cache_precision_candidates"] = f"must be among {', '.join(KV_CACHE_MODES)}"
        elif "native" not in kv:  # quant_perf's search cannot express an fp8-only KV cache search
            errors["kv_cache_precision_candidates"] = "select native or native + fp8"
        elif sorted(kv) == sorted(KV_CACHE_MODES):
            values["kv_cache_precision_candidates"] = None  # same as the CLI default
    if values.get("quant_strategy") and values.get("layer_precision_candidates"):
        errors["quant_strategy"] = "a fixed recipe and layer precision modes are mutually exclusive"
    if values.get("target_gain") is not None and values.get("performance_mode") in ("off", "measure"):
        errors["target_gain"] = "a throughput target needs performance mode 'optimize' (or leave the mode empty)"

    # GPUs: quant-perf uses --gpu-id .. --gpu-id + TP - 1 (ROCR_VISIBLE_DEVICES), so they must be consecutive.
    gpus_raw = raw_runtime.get("gpus") or []
    gpus: list[int] = []
    if not isinstance(gpus_raw, list) or not all(isinstance(g, int) and not isinstance(g, bool) for g in gpus_raw):
        errors["gpus"] = "must be a list of GPU indices"
    else:
        gpus = sorted(set(gpus_raw))
        if not gpus:
            errors["gpus"] = "select at least one GPU"
        elif gpus[0] < 0:
            errors["gpus"] = "GPU indices must be >= 0"
        elif gpus != list(range(gpus[0], gpus[0] + len(gpus))):
            errors["gpus"] = "select consecutive GPUs (quark-quant-perf uses --gpu-id .. --gpu-id + TP - 1)"
    tp_raw = raw_runtime.get("tensor_parallel")
    tp = len(gpus) if tp_raw in (None, "") else tp_raw
    if not isinstance(tp, int) or isinstance(tp, bool) or tp < 1:
        errors["tensor_parallel"] = "must be a positive integer"
        tp = 1
    elif gpus and tp != len(gpus):
        errors["tensor_parallel"] = f"must equal the number of selected GPUs ({len(gpus)})"
    try:
        extra = shlex.split(str(raw_runtime.get("extra_args") or ""))
    except ValueError as exc:
        errors["extra_args"] = f"cannot parse: {exc}"
        extra = []
    clashes = sorted({t.split("=", 1)[0] for t in extra} & _RESERVED_VLLM_FLAGS)
    if clashes:
        errors["extra_args"] = f"not allowed here: {', '.join(clashes)} (use the GPU selection / server port)"

    agent = _build_agent(form.get("agent"), settings, errors)

    if errors:
        raise FormError(errors)

    options: list[str] = []
    for dest, action in actions.items():
        value = values[dest]
        flag = next((f for f in action.option_strings if f.startswith("--")), action.option_strings[0])
        if dest == "model_dir":
            options += [flag, str(value)]
        elif isinstance(action, argparse._StoreTrueAction):
            if value and not action.default:
                options.append(flag)
        elif isinstance(action, argparse.BooleanOptionalAction):
            if value and not action.default:
                options.append(flag)
            elif value is False and action.default:
                options.append("--no-" + flag[2:])
        elif value is None:
            continue
        elif _appends(action):
            options += [f"{flag}={item}" for item in value]  # "=": values may start with "-"
        elif isinstance(value, list):
            options += [flag, *value]
        elif value != action.default:
            options += [flag, str(value)]
    options += ["--gpu-id", str(gpus[0])]
    options += ["--vllm-extra-arg", shlex.join(["--tensor-parallel-size", str(tp), *extra])]

    # Round-trip through the real parser and run spec so quark-quant-perf accepts exactly what we generated.
    validate_options(bindings, options)

    return CommandSpec(
        options=options,
        gpus=gpus,
        tp=tp,
        agent=agent,
        values={**values, "gpu_id": gpus[0], "tensor_parallel": tp, "extra_vllm_args": extra},
    )
