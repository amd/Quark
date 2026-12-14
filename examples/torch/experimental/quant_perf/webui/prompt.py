#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Compose the agent prompt from a validated form, in the style of the Quant-Perf QUICKSTART.

The prompt is the short natural-language request the QUICKSTART uses ("Quantize <model> with vLLM on
MI350X GPU 0 ..."). The agent turns it into a ``quark-quant-perf`` command through the repository's
quark-torch-quant-perf skill. Options without a natural phrasing are listed verbatim so nothing set
in the form is lost.

How to work with the web UI's tools (and, in mock mode, that the CLI is a mock) is not part of that
request: :func:`ui_directives` returns it, and the agent host appends it to the task prompt only when
sending it, so the Prompt tab, the transcript and ``prompt.md`` show the user's request alone.
"""

from __future__ import annotations

import shlex
from dataclasses import dataclass
from pathlib import Path
from string import Template
from typing import Any

from .environment import GpuInfo
from .schema import FIELD_UI, CommandSpec

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
TEMPLATE_VERSION = "quant_perf/2"
LOG_NAME = "quant_perf.log"
MODE_NAMES = {"mxfp4": "MXFP4", "ptpc_fp8": "PTPC-FP8", "fp8": "FP8", "mxfp4_fp8": "MXFP4-FP8 (W4A8)",
              "mxfp6_e2m3": "MXFP6-E2M3", "native": "native"}  # fmt: skip
# Options rendered as sentences; everything else non-default is listed verbatim.
_PHRASED = {
    "model_dir", "framework", "gpu_type", "quant_strategy", "layer_precision_candidates", "kv_cache_precision_candidates",
    "max_search_candidates", "search_gsm8k_num_samples", "gsm8k_num_samples", "accuracy_gap", "performance_mode",
    "target_gain", "isl", "osl", "bench_concurrency",
}  # fmt: skip


@dataclass
class ComposedPrompt:
    system_append: str
    task_prompt: str
    template_version: str = TEMPLATE_VERSION

    def to_markdown(self) -> str:
        if not self.system_append:
            return f"<!-- {self.template_version} -->\n{self.task_prompt}"
        return (
            f"<!-- {self.template_version} -->\n# System appendix\n\n{self.system_append}\n\n---\n\n{self.task_prompt}"
        )


def _modes(modes: list[str]) -> str:
    names = [MODE_NAMES.get(m, m) for m in modes]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _percent(ratio: float) -> str:
    return f"{ratio * 100:g}%"


def request_text(spec: CommandSpec) -> str:
    """The QUICKSTART-style request (without the session line)."""
    v = spec.values
    gpu_type = str(v.get("gpu_type") or "mi355x").upper()
    gpus = f"GPU {spec.gpus[0]}" if spec.tp == 1 else f"GPUs {spec.gpus[0]}-{spec.gpus[-1]}"
    framework = "vLLM" if (v.get("framework") or "vllm") == "vllm" else str(v["framework"]).upper()
    lines = [f"Quantize {v['model_dir']} with {framework} on {gpu_type} {gpus} and tensor parallelism {spec.tp}."]
    kv = v.get("kv_cache_precision_candidates")
    kv_text = "native or FP8 KV cache" if not kv else f"{' or '.join(MODE_NAMES.get(m, m) for m in kv)} KV cache"
    if v.get("quant_strategy"):
        lines.append(f"Use this fixed quantization recipe instead of a search: {v['quant_strategy']}.")
    else:
        count = v.get("max_search_candidates")
        limit = "all configurations" if count == 0 else f"at most {count if count is not None else 20} configurations"
        modes = v.get("layer_precision_candidates")
        using = f"using {_modes(modes)}" if modes else f"using the default precision modes for {gpu_type}"
        lines.append(f"Search {limit} {using} with {kv_text}.")
    search_samples, gate_samples = v.get("search_gsm8k_num_samples"), v.get("gsm8k_num_samples") or 1319
    gate = "all 1319" if gate_samples >= 1319 else str(gate_samples)
    gap = _percent(float(v["accuracy_gap"] if v.get("accuracy_gap") is not None else 0.02))
    if search_samples:
        lines.append(
            f"Screen each configuration on {search_samples} GSM8K samples; evaluate the original and exported\n"
            f"models on {gate} samples and require no more than {gap} relative accuracy loss."
        )
    else:
        lines.append(f"Evaluate the original and exported models on {gate} GSM8K samples and require no more than {gap} "
                     "relative accuracy loss.")  # fmt: skip
    workload = f"input/output length {v.get('isl') or 1024}/{v.get('osl') or 1024} and concurrency {v.get('bench_concurrency') or 64}"
    mode = v.get("performance_mode")
    if v.get("target_gain") is not None:
        lines.append(f"Target at least {v['target_gain']:g}x throughput at {workload}.")
    elif mode == "optimize":
        lines.append(f"Optimize throughput at {workload}.")
    elif mode == "measure":
        lines.append(f"Measure throughput at {workload}.")
    extra = _verbatim_options(spec)
    if extra:
        lines.append(f"Also use these quark-quant-perf options: `{extra}`.")
    return "\n".join(lines)


_FLAG_DESTS = {"model": "model_dir", "vllm_extra_arg": "vllm_extra_args", "server_extra_arg": "server_extra_args"}


def dest_of_flag(flag: str) -> str:
    """The form field of a generated option: ``--no-x`` (BooleanOptionalAction) and ``--x=value`` map to ``x``."""
    dest = flag.split("=", 1)[0][2:].replace("-", "_")
    if dest.startswith("no_") and dest not in FIELD_UI and dest[3:] in FIELD_UI:
        dest = dest[3:]
    return _FLAG_DESTS.get(dest, dest)


def _verbatim_options(spec: CommandSpec) -> str:
    """Non-default options without a sentence above, plus extra vLLM arguments, as CLI flags."""
    parts: list[str] = []
    options = spec.options
    i = 0
    while i < len(options):
        flag = options[i]
        values = []
        j = i + 1
        while j < len(options) and not options[j].startswith("--"):
            values.append(options[j])
            j += 1
        if dest_of_flag(flag) not in _PHRASED | {"gpu_id", "vllm_extra_args"} and dest_of_flag(flag) in FIELD_UI:
            parts.append(" ".join([shlex.quote(flag) if "=" in flag else flag, *values]))
        i = j
    if spec.values.get("extra_vllm_args"):
        parts.append(
            "--vllm-extra-arg "
            + repr(" ".join(spec.values["extra_vllm_args"]))
            + " (in addition to the tensor-parallel size)"
        )
    return " ".join(parts)


def compose_prompt(
    spec: CommandSpec,
    *,
    run_dir: Path | str,
    gpus: list[GpuInfo] | None = None,
    detected_hardware: str | None = None,
    versions: dict[str, Any] | None = None,
    findings: list[str] | None = None,
) -> ComposedPrompt:
    notes = spec.agent.extra_instructions
    task = Template((PROMPT_DIR / "quant_perf.md").read_text(encoding="utf-8")).substitute(
        request=request_text(spec),
        session_dir=spec.session_dir(run_dir),
        user_notes=f"\n{notes}" if notes else "",
    )
    return ComposedPrompt("", task.strip())


def ui_directives(spec: CommandSpec, run_dir: Path | str) -> str:
    """Instructions appended to the task prompt when it is sent to the agent; never shown in the UI."""
    log_path = Path(spec.session_dir(run_dir)) / LOG_NAME
    text = (
        f"This run is driven from a web UI: run quark-quant-perf in a background shell with its output teed to "
        f"{log_path}, then call mcp__quarkui__register_launch; wait with mcp__quarkui__wait_for_run instead of "
        "polling, use mcp__quarkui__ask_user for decisions, and call mcp__quarkui__report_summary once the session "
        "is terminal."
    )
    if spec.agent.autonomy == "full":
        text += (
            "\n\nFull autonomy: every command is approved, and the user expects the run to finish without "
            "interruption. Make decisions yourself (resume or relaunch as needed, pick the option that best meets "
            "the request) and explain them in the summary; call mcp__quarkui__ask_user only if the run cannot "
            "continue otherwise."
        )
    if spec.mock:  # say it up front; otherwise the agent spends its summary discovering the mock
        text += (
            f"\n\nNote: this is a mock run for testing the web UI. The quark-quant-perf on PATH is a scripted mock "
            f"(scenario {spec.agent.scenario}) that does no GPU work; run the workflow exactly as for a real run."
        )
    return text
