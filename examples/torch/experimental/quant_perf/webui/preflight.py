#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Advisory pre-flight checks shown in the form.

Only hard blockers disable Start: an invalid form, a missing local model or repo, a vLLM server port
that collides with the UI, an unavailable agent, or another active run. GPU findings are warnings:
quark-quant-perf and the agent handle runtime memory themselves.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .cli_schema import QuarkBindings
from .environment import GpuInfo
from .schema import AgentSettings, CommandSpec, FormError, build_command, is_hf_repo_id

_GIB = 1024**3
BLOCKER = "blocker"
WARNING = "warning"
INFO = "info"
BUSY_UTILIZATION = 50
LOW_FREE_FRACTION = 0.5


@dataclass
class Check:
    id: str
    level: str
    message: str
    suggestion: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_preflight(
    form: dict[str, Any],
    bindings: QuarkBindings,
    *,
    gpus: list[GpuInfo],
    gpu_error: str | None = None,
    active_run: str | None = None,
    allowed_roots: list[Path] | None = None,
    agent_settings: AgentSettings | None = None,
    agent_health: dict[str, Any] | None = None,
    ui_port: int | None = None,
) -> list[Check]:
    """Return all checks for ``form``. The run may start only when no check is a blocker."""
    checks: list[Check] = []
    if agent_health is not None and not agent_health.get("ok"):
        checks.append(Check("agent", BLOCKER, f"Agent unavailable: {agent_health.get('error')}"))
    if active_run:
        checks.append(Check("busy", BLOCKER, f"Run {active_run} is still active; one run at a time."))
    try:
        spec = build_command(form, bindings, allowed_roots=allowed_roots, agent_settings=agent_settings)
    except FormError as exc:
        return checks + [Check("form", BLOCKER, f"{dest}: {msg}") for dest, msg in exc.errors.items()]
    return checks + environment_checks(spec, gpus=gpus, gpu_error=gpu_error, ui_port=ui_port)


def environment_checks(
    spec: CommandSpec, *, gpus: list[GpuInfo], gpu_error: str | None = None, ui_port: int | None = None
) -> list[Check]:
    values = spec.values
    checks: list[Check] = []
    if spec.mock:
        checks.append(
            Check(
                "mock",
                INFO,
                f"MOCK run: a scripted quark-quant-perf (scenario '{spec.agent.scenario}') replaces "
                "the real pipeline; no GPU work.",
            )  # fmt: skip
        )

    for dest in ("model_dir", "base_model"):
        raw = values.get(dest)
        if not raw:
            continue
        if is_hf_repo_id(str(raw)):
            checks.append(Check(dest, INFO, f"{raw} will be resolved from the Hugging Face Hub; local checks skipped."))
            continue
        path = Path(str(raw)).expanduser()
        if not path.is_dir():
            checks.append(Check(dest, BLOCKER, f"Model directory does not exist: {path}"))
        elif not (path / "config.json").is_file():
            checks.append(Check(dest, BLOCKER, f"No config.json in {path}"))
    for dest in ("framework_repo", "kernel_repo"):
        raw = values.get(dest)
        if raw and not Path(str(raw)).expanduser().is_dir():
            checks.append(Check(dest, BLOCKER, f"Repository does not exist: {raw}"))

    port = values.get("server_port") or 8080
    if ui_port is not None and int(port) == int(ui_port):
        checks.append(
            Check(
                "server_port",
                BLOCKER,
                f"quark-quant-perf's vLLM server port {port} is this web UI's port.",
                "Pick another vLLM server port (or start the UI on a different port).",
            )  # fmt: skip
        )

    by_index = {g.index: g for g in gpus}
    if gpu_error:
        checks.append(Check("gpus", WARNING, f"Cannot verify GPUs: {gpu_error}"))
    missing = [i for i in spec.gpus if i not in by_index]
    if missing and not gpu_error:
        checks.append(Check("gpus", WARNING, f"GPU(s) not reported by rocm-smi: {', '.join(map(str, missing))}"))
    for index in spec.gpus:
        gpu = by_index.get(index)
        if gpu is None:
            continue
        if gpu.utilization and gpu.utilization >= BUSY_UTILIZATION:
            checks.append(Check("gpu_busy", WARNING, f"GPU {index} is {gpu.utilization:g}% busy (another process)."))
        if gpu.free_bytes < LOW_FREE_FRACTION * gpu.total_bytes:
            checks.append(
                Check(
                    "gpu_memory",
                    WARNING,
                    f"GPU {index}: only {gpu.free_bytes / _GIB:.1f} GiB of "
                    f"{gpu.total_bytes / _GIB:.0f} GiB free; vLLM may refuse to start.",
                )  # fmt: skip
            )
    detected = _gpu_type_for(gpus[0].gfx, gpus[0].total_bytes) if gpus else None
    if (
        detected
        and values.get("gpu_type")
        and detected != values["gpu_type"]
        and not ({detected, values["gpu_type"]} <= {"mi350x", "mi355x"})
    ):
        checks.append(
            Check("gpu_type", WARNING, f"GPU type is {values['gpu_type']}, but this node looks like {detected}.")
        )
    checks.append(
        Check(
            "session",
            INFO,
            "quark-quant-perf runs attached to the agent; if it stops, the agent resumes the same "
            "session (it is resumable from state.json).",
        )  # fmt: skip
    )
    return checks


def _gpu_type_for(gfx: str, total_bytes: int) -> str | None:
    if gfx.startswith("gfx950"):
        return "mi355x"
    if gfx.startswith("gfx942"):
        return "mi325x" if total_bytes >= 240 * _GIB else "mi300x"
    return None


def advisory_findings(checks: Iterable[Check]) -> list[str]:
    """Warnings worth recording with the run."""
    return [c.message + (f" ({c.suggestion})" if c.suggestion else "") for c in checks if c.level == WARNING]
