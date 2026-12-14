#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""In-process MCP tools the agent uses to report to the UI and to wait for the search.

The tool bodies are plain async functions over a :class:`ToolContext`, so they are unit-testable
without an agent; :func:`build_tool_server` wraps them for claude-agent-sdk.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .runs import RunStore, now_iso, read_json, tail_lines, write_json_atomic

PHASES = ["preflight", "launching", "monitoring", "diagnosing", "retrying", "summarizing"]
# quark-quant-perf terminal stages, plus outcomes the UI adds.
TERMINAL_VERDICTS = ["done", "perf_failed", "failed", "base_unhealthy"]
VERDICTS = [*TERMINAL_VERDICTS, "cancelled", "stopped"]
LOG_TAIL_LINES = 30
DEFAULT_WAIT_S = 270
MAX_WAIT_S = 600
REGISTER_TIMEOUT_S = 60.0
POLL_S = 1.0


@dataclass
class ToolContext:
    run_id: str
    run_dir: Path
    store: RunStore
    narration: str
    form_fields: set[str]
    on_phase: Callable[[str, str], None]
    on_launch: Callable[[dict[str, Any]], None]
    ask: Callable[[str, list[str], bool], Awaitable[str]]
    on_summary: Callable[[dict[str, Any]], None]
    poll_s: float = POLL_S
    register_timeout_s: float = REGISTER_TIMEOUT_S
    registered_pid: int | None = None
    last_seen: dict[str, Any] = field(default_factory=dict)
    wake: asyncio.Event = field(default_factory=asyncio.Event)  # set when the user sends a message


def _text(payload: Any, *, error: bool = False) -> dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    result: dict[str, Any] = {"content": [{"type": "text", "text": text}]}
    if error:
        result["is_error"] = True
    return result


def _snapshot(ctx: ToolContext) -> dict[str, Any]:
    status = ctx.store.status(ctx.run_id)
    results = ctx.store.results(ctx.run_id) or {}
    rows = results.get("all_results") or []
    latest = rows[-1] if rows else None
    snap: dict[str, Any] = {
        "stage": status.get("phase"),
        "stage_detail": status.get("stage_detail"),
        "running": status.get("alive"),
        "terminal": status.get("terminal"),
        "best_so_far": status.get("best_so_far"),
        "search": {
            "evaluated": status.get("evaluated"),
            "total": status.get("total"),
            "baseline": status.get("baseline"),
            "best_config": results.get("best_config"),
            "accepted_config": results.get("accepted_config"),
            "latest": None if latest is None else {k: latest.get(k) for k in ("rank", "metrics", "is_valid", "config")},
        },
        "recent_warnings": (status.get("warnings") or [])[-5:],
        "reports": status.get("reports"),
        "quant_ckpt_dir": status.get("quant_ckpt_dir"),
    }
    if status.get("stopped"):
        log = ctx.run_dir / "session" / "quant_perf.log"
        snap["log_tail"] = tail_lines(log, LOG_TAIL_LINES)
    return snap


# --- tool bodies -----------------------------------------------------------------------------------


async def report_phase(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    phase = str(args.get("phase", ""))
    if phase not in PHASES:
        return _text(f"phase must be one of {', '.join(PHASES)}", error=True)
    ctx.on_phase(phase, str(args.get("message", ""))[:2000])
    return _text("recorded")


async def register_launch(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    """Wait for this run's quark-quant-perf process (found by --session-dir) and record it."""
    deadline = time.monotonic() + ctx.register_timeout_s
    floor = ctx.last_seen.get("launch_floor", "")
    status: dict[str, Any] = {}
    while True:
        status = ctx.store.status(ctx.run_id)
        newer_terminal = status.get("terminal") and (status.get("updated_at") or "") > floor
        if status.get("alive") or newer_terminal:
            break
        if time.monotonic() >= deadline:
            log = ctx.run_dir / "session" / "quant_perf.log"
            tail = "\n".join(tail_lines(log, 20)) or "(no quant_perf.log yet)"
            return _text(
                f"No quark-quant-perf process for this session appeared within {ctx.register_timeout_s:.0f} s. "
                f"Log tail:\n{tail}",
                error=True,
            )
        await asyncio.sleep(ctx.poll_s)
    pids = status.get("pids") or []
    already = bool(pids) and pids[0] == ctx.registered_pid
    ctx.registered_pid = pids[0] if pids else ctx.registered_pid
    ctx.last_seen = {"launch_floor": status.get("updated_at") or "", "phase": None, "evaluated": -1}
    record = {
        "pids": pids,
        "registered_at": now_iso(),
        "stage": status.get("phase"),
        "terminal": status.get("terminal"),
    }
    if not already:
        ctx.on_launch(record)
    return _text({"registered": True, "already_registered": already, **record})


async def wait_for_run(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    if ctx.registered_pid is None and not ctx.store.status(ctx.run_id).get("terminal"):
        return _text("No quark-quant-perf run is registered. Launch it, then call register_launch.", error=True)
    try:
        timeout = min(max(int(args.get("timeout_s") or DEFAULT_WAIT_S), 1), MAX_WAIT_S)
    except (TypeError, ValueError):
        timeout = DEFAULT_WAIT_S
    deadline = time.monotonic() + timeout
    while True:
        if ctx.wake.is_set():
            ctx.wake.clear()
            return _text(
                {
                    **_snapshot(ctx),
                    "event": "user_message",
                    "message": "The user sent a message (shown after this result). Respond to it, then keep monitoring.",
                }
            )
        snap = _snapshot(ctx)
        stage, evaluated = snap["stage"], snap["search"]["evaluated"] or 0
        event = None
        if snap["terminal"] and not snap["running"]:
            event = "terminal"
        elif "log_tail" in snap:
            event = "stopped"  # exited without a terminal stage; quark-quant-perf can resume the same session
        elif ctx.narration == "milestones" and ctx.last_seen.get("phase") not in (None, stage):
            event = "stage_changed"
        elif ctx.narration == "milestones" and evaluated > ctx.last_seen.get("evaluated", -1) >= 0:
            event = "new_candidate"
        if ctx.last_seen.get("phase") is None:
            ctx.last_seen.update(phase=stage, evaluated=evaluated)
        if event is not None or time.monotonic() >= deadline:
            ctx.last_seen.update(phase=stage, evaluated=evaluated)
            return _text({"event": event or "timeout", **snap})
        await asyncio.sleep(ctx.poll_s)


async def ask_user(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    question = str(args.get("question", "")).strip()
    if not question:
        return _text("question is required", error=True)
    options = [str(o) for o in (args.get("options") or [])][:8]
    answer = await ctx.ask(question, options, bool(args.get("allow_free_text", True)))
    return _text(answer)


async def report_summary(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    verdict = args.get("verdict")
    if verdict not in VERDICTS:
        return _text(f"verdict must be one of {', '.join(VERDICTS)}", error=True)
    problem = _verdict_problem(ctx, str(verdict))
    if problem:
        return _text(problem, error=True)
    results = ctx.store.results(ctx.run_id) or {}
    accepted = results.get("accepted_config")
    best = args.get("best_config") or None
    if best is not None and best != accepted:
        return _text(
            "best_config must be the configuration of the accepted checkpoint (state.json best_candidate, which "
            "differs from the search winner when the winner failed the accuracy gate); report exactly "
            f"{json.dumps(accepted)} or null",
            error=True,
        )
    screening_winner = results.get("best_config")
    path = ctx.run_dir / "summary.json"
    summary = read_json(path) or {}
    summary.update(
        verdict=verdict,
        best_config=best,
        screening_winner=screening_winner if best is not None and screening_winner != best else None,
        observations=[str(o) for o in (args.get("observations") or [])][:20],
        analysis_markdown=str(args.get("analysis_markdown") or "")[:20000],
        reported_at=now_iso(),
    )
    summary.setdefault("suggestions", [])
    write_json_atomic(path, summary)
    ctx.on_summary(summary)
    return _text("summary recorded")


def _verdict_problem(ctx: ToolContext, verdict: str) -> str | None:
    """Why ``verdict`` contradicts the session and its processes, or None if the evidence supports it."""
    status = ctx.store.status(ctx.run_id)
    phase = status.get("phase")
    if status.get("alive"):
        return f"quark-quant-perf is still running (stage {phase!r}); wait for it to finish or stop it first"
    if verdict in TERMINAL_VERDICTS:
        if not status.get("terminal"):
            return (
                f"the session has not ended (stage {phase!r}); {verdict!r} needs a terminal stage in state.json. "
                "Report 'stopped' or 'cancelled' if it will not be resumed."
            )
        if verdict != phase:
            return f"the session ended with stage {phase!r}; report that verdict"
    elif verdict == "cancelled" and not (ctx.run_dir / "cancel_requested").exists():
        return "the user did not cancel this run; report its terminal stage or 'stopped'"
    elif verdict == "stopped" and status.get("terminal"):
        return f"the session ended with stage {phase!r}; report that verdict"
    return None


async def suggest_next_run(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    changes = args.get("changes")
    if not isinstance(changes, dict) or not changes:
        return _text("changes must be a non-empty object of form fields", error=True)
    unknown = sorted(set(changes) - ctx.form_fields)
    if unknown:
        return _text(
            f"unknown form fields: {', '.join(unknown)}; valid: {', '.join(sorted(ctx.form_fields))}", error=True
        )
    path = ctx.run_dir / "summary.json"
    summary = read_json(path) or {}
    suggestions = summary.setdefault("suggestions", [])
    suggestions.append({"changes": changes, "rationale": str(args.get("rationale") or "")[:4000], "at": now_iso()})
    write_json_atomic(path, summary)
    ctx.on_summary(summary)
    return _text(f"suggestion #{len(suggestions)} recorded; the user can apply it from the UI")


# --- SDK wrapper -----------------------------------------------------------------------------------

TOOL_SPECS: list[
    tuple[str, str, dict[str, Any], Callable[[ToolContext, dict[str, Any]], Awaitable[dict[str, Any]]]]
] = [
    (
        "report_phase",
        "Tell the UI what you are doing now. Call before each step.",
        {
            "type": "object",
            "properties": {"phase": {"type": "string", "enum": PHASES}, "message": {"type": "string"}},
            "required": ["phase", "message"],
        },
        report_phase,
    ),
    (
        "register_launch",
        "Call right after launching quark-quant-perf. Waits for its process for this session to appear and records it.",
        {"type": "object", "properties": {}},
        register_launch,
    ),
    (
        "wait_for_run",
        "Block until the quark-quant-perf session changes (new stage or search candidate in milestones mode), stops, "
        "finishes, or timeout_s passes; also returns early when the user sends a message. Returns compact JSON.",
        {
            "type": "object",
            "properties": {
                "timeout_s": {"type": "integer", "minimum": 1, "maximum": MAX_WAIT_S, "default": DEFAULT_WAIT_S}
            },
        },
        wait_for_run,
    ),
    (
        "ask_user",
        "Ask the user a question in the UI and wait for the answer.",
        {
            "type": "object",
            "properties": {
                "question": {"type": "string"},
                "options": {"type": "array", "items": {"type": "string"}},
                "allow_free_text": {"type": "boolean", "default": True},
            },
            "required": ["question"],
        },
        ask_user,
    ),
    (
        "report_summary",
        "Record the final verdict once quark-quant-perf is no longer running: its terminal stage, 'cancelled' after "
        "the user cancelled, or 'stopped' for a session left unfinished. best_config, if given, must equal the "
        "accepted checkpoint's configuration (wait_for_run's search.accepted_config).",
        {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": VERDICTS},
                "best_config": {"type": ["object", "null"]},
                "observations": {"type": "array", "items": {"type": "string"}},
                "analysis_markdown": {"type": "string"},
            },
            "required": ["verdict", "observations", "analysis_markdown"],
        },
        report_summary,
    ),
    (
        "suggest_next_run",
        "Propose a follow-up run as form changes (args/runtime/agent field names). The user decides whether to run it.",
        {
            "type": "object",
            "properties": {"changes": {"type": "object"}, "rationale": {"type": "string"}},
            "required": ["changes", "rationale"],
        },
        suggest_next_run,
    ),
]


def build_tool_server(ctx: ToolContext) -> Any:
    from claude_agent_sdk import create_sdk_mcp_server, tool

    def wrap(name: str, description: str, schema: dict[str, Any], body: Any) -> Any:
        @tool(name, description, schema)
        async def handler(args: dict[str, Any]) -> dict[str, Any]:
            return await body(ctx, args)  # type: ignore[no-any-return]

        return handler

    server = create_sdk_mcp_server(name="quarkui", version="1.0.0", tools=[wrap(*spec) for spec in TOOL_SPECS])
    # Lets test doubles call the real tool bodies. Not a dict key: the SDK forwards every key but "instance" to the CLI.
    server["instance"].quarkui_tool_context = ctx  # type: ignore[typeddict-item]
    return server
