#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Convert native LLM usage from Anthropic, Claude CLI/SDK, and GEAK into usage records.

Each record is a plain dict with ``usage_id``, ``kind`` (``request`` or ``summary``),
``provider``, ``model``, normalized ``tokens``, ``unpriced_charges``, ``usage_raw`` (native usage fields only,
never prompts, output, or thinking), and ``complete``. Unknown token counts are ``None``;
a missing usage object produces no record rather than zeros.
Adapters emit an empty ``unpriced_charges`` list when there are no extra charges;
missing fields in legacy records retain that default.

Several observations of one response share a ``usage_id``. Consumers keep the best one
with :func:`prefer_observation` and never sum copies.

Native runtimes pair decoding and recovery in a stateless ``UsageAdapter`` selected
by the durable ``source_ref.kind``. Direct API calls only need records.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
CACHE_TTL_VALUES = ("5m", "1h")


@dataclass(frozen=True)
class UsageEvent:
    """Decoded usage and lifecycle facts; source ownership is persisted for recovery."""

    records: list[dict[str, Any]]
    source_ref: dict[str, Any] = field(default_factory=dict)
    finished: bool = False


@dataclass(frozen=True)
class UsageAdapter:
    """Pair a runtime's decoder and optional recovery without storing invocation state.

    Register in ``USAGE_ADAPTERS`` to enable recovery after process restart.
    """

    kind: str
    decode: Callable[[Any], UsageEvent]
    recover: Callable[[dict[str, Any]], tuple[list[dict[str, Any]], list[str]]] | None = None


def _as_dict(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        return dict(value)
    if hasattr(value, "model_dump"):
        return dict(value.model_dump())
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    return None


def _field(source: Any, *names: str) -> Any:
    for name in names:
        value = source.get(name) if isinstance(source, Mapping) else getattr(source, name, None)
        if value is not None:
            return value
    return None


def _sum_known(*values: int | None) -> int | None:
    return None if any(value is None for value in values) else sum(values)  # type: ignore[arg-type]


def _tokens(
    uncached: int | None,
    cache_read: int | None,
    cache_write: int | None,
    output: int | None,
    write_5m: int | None,
    write_1h: int | None,
) -> dict[str, int | None]:
    uncached, cache_read, cache_write, output, write_5m, write_1h = (
        count if type(count) is int and count >= 0 else None
        for count in (uncached, cache_read, cache_write, output, write_5m, write_1h)
    )
    input_total = _sum_known(uncached, cache_read, cache_write)
    return {
        "input_tokens": input_total,
        "output_tokens": output,
        "total_tokens": _sum_known(input_total, output),
        "input_uncached_tokens": uncached,
        "cache_read_tokens": cache_read,
        "cache_write_tokens": cache_write,
        "cache_write_5m_tokens": write_5m,
        "cache_write_1h_tokens": write_1h,
    }


def _cache_write_split(raw: Mapping[str, Any], cache_write: int | None, cache_ttl: str | None) -> tuple[Any, Any]:
    split = _as_dict(raw.get("cache_creation"))
    if split and ("ephemeral_5m_input_tokens" in split or "ephemeral_1h_input_tokens" in split):
        return split.get("ephemeral_5m_input_tokens", 0), split.get("ephemeral_1h_input_tokens", 0)
    if cache_write == 0:
        return 0, 0
    if cache_write is not None and cache_ttl in CACHE_TTL_VALUES:
        return (cache_write, 0) if cache_ttl == "5m" else (0, cache_write)
    return None, None


def _anthropic_unpriced_charges(raw: Mapping[str, Any]) -> list[str]:
    tools = raw.get("server_tool_use")
    if isinstance(tools, dict) and any(value not in (None, 0) for value in tools.values()):
        return ["Server tool charges"]
    return ["Server tool charges"] if raw.get("webSearchRequests") not in (None, 0) else []


def normalize_legacy_usage(record: dict[str, Any]) -> dict[str, Any]:
    """Restore normalized charge evidence from old Anthropic ledgers without rewriting them."""
    if record.get("provider") == "anthropic" and "unpriced_charges" not in record:
        return {**record, "unpriced_charges": _anthropic_unpriced_charges(record.get("usage_raw", {}))}
    return record


def anthropic_usage(
    usage: Any,
    model: str | None,
    message_id: str | None,
    *,
    cache_ttl: str | None = None,
    complete: bool = True,
    native_session_id: str | None = None,
) -> dict[str, Any] | None:
    """Normalize native Messages usage with the served model and stable response ID.

    Set ``cache_ttl`` only when the request fixes it; otherwise unsplit writes stay
    unknown. Missing usage produces no record.
    """
    raw = _as_dict(usage)
    if raw is None or not any(
        name in raw
        for name in ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    ):
        return None
    raw = json.loads(json.dumps(raw, default=str))
    cache_write = raw.get("cache_creation_input_tokens")
    write_5m, write_1h = _cache_write_split(raw, cache_write, cache_ttl)
    record: dict[str, Any] = {
        "usage_id": f"anthropic:message:{message_id}" if message_id else None,
        "kind": "request",
        "provider": "anthropic",
        "model": model,
        "tokens": _tokens(
            raw.get("input_tokens"),
            raw.get("cache_read_input_tokens"),
            cache_write,
            raw.get("output_tokens"),
            write_5m,
            write_1h,
        ),
        "usage_raw": raw,
        "unpriced_charges": _anthropic_unpriced_charges(raw),
        "complete": bool(complete and message_id),
    }
    if native_session_id:
        record["native_session_id"] = native_session_id
    details = raw.get("output_tokens_details") or {}
    reasoning = details.get("thinking_tokens") if isinstance(details, dict) else None
    record["tokens"]["reasoning_tokens"] = reasoning if type(reasoning) is int and reasoning >= 0 else None
    return record


def _summary_records(session_id: str | None, model_usage: Mapping[str, Any], total_cost: Any) -> list[dict[str, Any]]:
    records = []
    for model, entry in model_usage.items():
        entry = json.loads(json.dumps(_as_dict(entry) or {}, default=str))
        cache_write = entry.get("cacheCreationInputTokens")
        record: dict[str, Any] = {
            "usage_id": f"claude:session:{session_id}:model:{model}" if session_id else None,
            "kind": "summary",
            "provider": "anthropic",
            "model": entry.get("canonicalModel") or model,
            "tokens": _tokens(
                entry.get("inputTokens"),
                entry.get("cacheReadInputTokens"),
                cache_write,
                entry.get("outputTokens"),
                0 if cache_write == 0 else None,
                0 if cache_write == 0 else None,
            ),
            "usage_raw": entry,
            "unpriced_charges": _anthropic_unpriced_charges(entry),
            "complete": bool(session_id),
        }
        if session_id:
            record["native_session_id"] = session_id
        cost = entry.get("costUSD")
        if cost is None and len(model_usage) == 1:
            cost = total_cost
        if cost is not None:
            record["reported_cost"] = {"currency": "USD", "amount": cost}
        records.append(record)
    return records


def claude_usage(message: Any) -> list[dict[str, Any]]:
    """Extract usage records from one Claude SDK message, stream-json event, or transcript row.

    Assistant responses become ``request`` records keyed by native message ID; a partial
    flush without ``stop_reason`` is marked incomplete. Result and ``cost-state`` rows with
    per-model usage become ``summary`` records. Other messages yield nothing.
    """
    kind = _field(message, "type")
    session_id = _field(message, "session_id", "sessionId")
    model_usage = _field(message, "model_usage", "modelUsage")
    if isinstance(model_usage, Mapping) and model_usage:
        return _summary_records(session_id, model_usage, _field(message, "total_cost_usd", "totalCostUSD"))
    if kind in ("result", "cost-state") or hasattr(message, "total_cost_usd"):
        return []
    inner = _field(message, "message") if isinstance(message, Mapping) else message
    if inner is None or (isinstance(message, Mapping) and kind != "assistant"):
        return []
    stop_reason = _field(inner, "stop_reason")
    record = anthropic_usage(
        _field(inner, "usage"),
        _field(inner, "model"),
        _field(inner, "id", "message_id"),
        complete=stop_reason is not None,
        native_session_id=session_id,
    )
    return [record] if record else []


def claude_event(message: Any) -> UsageEvent:
    """Decode Claude CLI/SDK usage, owned session identity, and the final result marker."""
    session_id = _field(message, "session_id", "sessionId") or _field(
        _field(message, "data"), "session_id", "sessionId"
    )
    source_ref = {}
    if isinstance(session_id, str) and session_id:
        source_ref["session_id"] = session_id
    return UsageEvent(
        records=claude_usage(message),
        source_ref=source_ref,
        finished=_field(message, "type") == "result" or type(message).__name__ == "ResultMessage",
    )


def prefer_observation(current: dict[str, Any] | None, candidate: dict[str, Any]) -> dict[str, Any]:
    """Return the better of two observations of the same response: final, then most output."""

    def rank(record: dict[str, Any]) -> tuple[bool, int]:
        output = record.get("tokens", {}).get("output_tokens")
        return bool(record.get("complete")), output if type(output) is int and output >= 0 else 0

    return candidate if current is None or rank(candidate) >= rank(current) else current


def _read_jsonl(path: Path, warnings: list[str]) -> Iterable[dict[str, Any]]:
    bad = 0
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    bad += 1
                    continue
                if isinstance(row, dict):
                    yield row
    except OSError as error:
        warnings.append(f"unreadable transcript {path}: {error}")
    if bad:
        warnings.append(f"{bad} unreadable line(s) in {path}")


def _session_transcripts(session_id: str, homes: Iterable[Path]) -> list[tuple[Path, Path]]:
    """Return ``(transcript, session_dir)`` pairs owned by one native Claude session."""
    found = []
    for home in homes:
        for main in sorted(home.glob(f"projects/*/{session_id}.jsonl")):
            session_dir = main.with_suffix("")
            found += [(path, session_dir) for path in [main, *sorted(session_dir.glob("subagents/**/*.jsonl"))]]
    return found


def _decode_transcripts(paths: Iterable[Path], warnings: list[str]) -> list[dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in _read_jsonl(path, warnings):
            try:
                records = claude_usage(row)
            except Exception as error:  # noqa: BLE001 - keep other native observations available
                warnings.append(f"Invalid native usage in {path}: {error}")
                continue
            for record in records:
                if record["usage_id"] is None:
                    warnings.append(f"response without native message ID in {path}; not counted")
                elif record["kind"] == "summary":
                    summaries[record["usage_id"]] = record
                else:
                    best[record["usage_id"]] = prefer_observation(best.get(record["usage_id"]), record)
    partial = sum(not record["complete"] for record in best.values())
    if partial:
        warnings.append(f"{partial} response(s) have only partial usage flushes")
    return [*best.values(), *summaries.values()]


def _default_homes(claude_homes: Iterable[str | Path] | None) -> list[Path]:
    return [Path(home) for home in (claude_homes or [os.getenv("CLAUDE_CONFIG_DIR") or Path.home() / ".claude"])]


def collect_session_usage(
    session_id: str, *, claude_homes: Iterable[str | Path] | None = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """Read only an owned session's transcript and subagents, keeping the best response usage.

    The caller must register native session ownership before collecting transcripts.
    """
    if not session_id:
        return [], ["Claude session_id was not captured; transcript usage is unavailable"]
    warnings: list[str] = []
    transcripts = _session_transcripts(session_id, _default_homes(claude_homes))
    if not transcripts:
        return [], [f"no transcript found for Claude session {session_id}; transcript usage is unavailable"]
    return _decode_transcripts([path for path, _ in transcripts], warnings), warnings


def _workflow_warnings(session_dirs: set[Path], eval_dir: str, workflow_id: str) -> list[str]:
    """Validate every workflow owned by the driver session and evaluation directory.

    Older callers stored a background task ID as ``workflow_id``. An unknown ID
    cannot override the durable session/directory identity; a known but conflicting
    receipt still leaves coverage unverified.
    """
    warnings, owned = [], 0
    for record_path in sorted(path for session_dir in session_dirs for path in session_dir.glob("workflows/wf_*.json")):
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            warnings.append(f"unreadable workflow record {record_path}: {error}")
            continue
        if not isinstance(record, dict):
            warnings.append(f"Invalid workflow record {record_path}")
            continue
        run_id = record.get("runId")
        holders = [record.get(key) for key in ("args", "result")]
        named = {
            str(holder["eval_dir"]).rstrip("/")
            for holder in holders
            if isinstance(holder, dict) and holder.get("eval_dir")
        }
        if eval_dir not in named:
            if workflow_id and workflow_id in (run_id, record.get("taskId")):
                warnings.append(f"workflow {run_id} names eval_dir {sorted(named)}, not {eval_dir}")
            continue
        owned += 1
        if named != {eval_dir}:
            warnings.append(f"workflow {run_id} has conflicting eval_dir evidence: {sorted(named)}")
        if record.get("status") != "completed":
            warnings.append(f"workflow {run_id} status is {record.get('status')}; background agents may be unfinished")
    if not owned:
        warnings.append(f"no workflow record confirms eval_dir {eval_dir}; workflow completion is unverified")
    return warnings


def collect_geak_usage(
    eval_dir: str,
    *,
    session_id: str,
    workflow_id: str = "",
    claude_homes: Iterable[str | Path] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Read an owned GEAK driver session and subagents, including its ``llm_trace`` mirror.

    Workflow metadata checks identity and completion; missing capabilities yield warnings.
    """
    if not session_id:
        return [], ["GEAK driver session_id was not captured; GEAK usage is unavailable"]
    homes = [*_default_homes(claude_homes), Path(eval_dir) / "llm_trace"]
    transcripts = _session_transcripts(session_id, homes)
    if not transcripts:
        return [], [f"no transcript found for GEAK driver session {session_id}; GEAK usage is unavailable"]
    warnings = _workflow_warnings(
        {session_dir for _, session_dir in transcripts}, str(eval_dir).rstrip("/"), workflow_id
    )
    return _decode_transcripts([path for path, _ in transcripts], warnings), warnings


def _launch_prompt(transcript: Path) -> str:
    """The first user message of a session: the prompt that launched it."""
    try:
        with transcript.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict) and row.get("type") == "user":
                    content = (row.get("message") or {}).get("content")
                    if isinstance(content, str):
                        return content
                    return " ".join(str(block.get("text") or "") for block in content or [] if isinstance(block, dict))
    except OSError:
        pass
    return ""


def _names_eval_dir(record_path: Path, eval_dir: str) -> bool:
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    holders = [record.get(key) for key in ("args", "result")] if isinstance(record, dict) else []
    return any(
        isinstance(holder, dict) and str(holder.get("eval_dir") or "").rstrip("/") == eval_dir for holder in holders
    )


def _driver_sessions(eval_dir: str, homes: Iterable[Path]) -> list[str]:
    """Claude sessions launched to run a workflow on ``eval_dir``, or holding its Workflow receipt.

    The receipt only appears once the workflow ends, so a running or stopped run is
    found by its launching prompt, which passes ``eval_dir`` as a workflow argument.
    """
    argument = re.compile(r'"eval_dir"\s*:\s*"' + re.escape(eval_dir) + r'/?"')
    sessions: set[str] = set()
    for home in homes:
        sessions.update(
            transcript.stem
            for transcript in home.glob("projects/*/*.jsonl")
            if argument.search(_launch_prompt(transcript))
        )
        sessions.update(
            record_path.parent.parent.name
            for record_path in home.glob("projects/*/*/workflows/wf_*.json")
            if _names_eval_dir(record_path, eval_dir)
        )
    return sorted(sessions)


def collect_geak_e2e_usage(
    eval_dir: str, *, claude_homes: Iterable[str | Path] | None = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """Read the GEAK driver sessions of the e2e workflow pinned to ``eval_dir``.

    ``run_e2e.py`` does not report its Claude session. The session it launches passes the
    evaluation directory Quant-Perf pinned to the workflow, which identifies it.
    """
    eval_dir = str(eval_dir).rstrip("/")
    sessions = _driver_sessions(eval_dir, _default_homes(claude_homes))
    if not sessions:
        return [], [f"no GEAK driver session ran the workflow on {eval_dir}; GEAK e2e usage is unavailable"]
    records: list[dict[str, Any]] = []
    warnings: list[str] = []
    for session_id in sessions:
        found, notes = collect_geak_usage(eval_dir, session_id=session_id, claude_homes=claude_homes)
        records += found
        warnings += notes
    return records, warnings


CLAUDE_ADAPTER = UsageAdapter(
    "claude_session",
    claude_event,
    lambda source: collect_session_usage(source.get("session_id", ""), claude_homes=source.get("claude_homes")),
)
GEAK_ADAPTER = UsageAdapter(
    "geak_session",
    claude_event,
    lambda source: collect_geak_usage(
        source["eval_dir"], session_id=source.get("session_id", ""), workflow_id=source.get("workflow_id", "")
    ),
)
GEAK_E2E_ADAPTER = UsageAdapter(
    "geak_e2e_session", claude_event, lambda source: collect_geak_e2e_usage(source["eval_dir"])
)
USAGE_ADAPTERS = {adapter.kind: adapter for adapter in (CLAUDE_ADAPTER, GEAK_ADAPTER, GEAK_E2E_ADAPTER)}


def scope_usage_records(records: list[dict[str, Any]], source_ref: dict[str, Any]) -> list[dict[str, Any]]:
    """Exclude completed historical responses and cumulative summaries on resumed calls.

    The durable source boundary applies to live observations and restart recovery.
    Partial responses remain eligible for later, more complete observations.
    """
    excluded = set(source_ref.get("exclude_usage_ids", []))
    return [
        record
        for record in records
        if (not isinstance(record.get("usage_id"), str) or record["usage_id"] not in excluded)
        and not (source_ref.get("exclude_summaries") and record.get("kind") == "summary")
    ]


def collect_native_usage(
    source_ref: dict[str, Any], *, adapter: UsageAdapter | None = None
) -> tuple[list[dict[str, Any]], list[str]]:
    """Recover an explicitly owned source; unknown sources retain incomplete usage."""
    kind = source_ref.get("kind")
    if kind is None:  # Ledgers written before source kinds were recorded.
        kind = (
            "geak_session" if source_ref.get("eval_dir") else "claude_session" if source_ref.get("session_id") else None
        )
    adapter = adapter or (USAGE_ADAPTERS.get(kind) if isinstance(kind, str) else None)
    if adapter is None or adapter.recover is None:
        return [], [f"Native usage source {kind!r} has no recovery adapter"]
    try:
        records, warnings = adapter.recover(source_ref)
        if not isinstance(records, list):
            raise ValueError("Recovery must return a records list")
        valid = [record for record in records if isinstance(record, dict)]
        if not isinstance(warnings, list):
            warnings = ["Invalid native recovery warnings"]
        if len(valid) != len(records):
            warnings = [*warnings, "Invalid native recovery records were omitted"]
        return scope_usage_records(valid, source_ref), [str(warning) for warning in warnings]
    except Exception as error:  # noqa: BLE001 - accounting cannot replace the business result
        return [], [f"Native usage collection failed: {error}"]


def run_claude(
    command: list[str],
    *,
    timeout: float | None,
    env: Mapping[str, str] | None,
    cwd: str | None,
    observe: Callable[[dict[str, Any]], Any],
) -> subprocess.CompletedProcess[str]:
    """Run Claude stream-json, observing each event immediately without altering output.

    Observation failures preserve execution. Exceptions kill the child and bound reader
    joins; timeouts retain partial stdout/stderr as with ``subprocess.run``.
    """
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, cwd=cwd)
    stdout: list[str] = []
    stderr: list[str] = []

    def read_stdout() -> None:
        for line in process.stdout:  # type: ignore[union-attr]
            stdout.append(line)
            try:
                event = json.loads(line)
            except ValueError:
                continue
            try:
                if isinstance(event, dict):
                    observe(event)
            except Exception as error:  # noqa: BLE001 - accounting must not stop the agent
                logger.warning("Claude usage observation failed: %s", error)

    readers = [
        threading.Thread(target=read_stdout, daemon=True),
        threading.Thread(target=lambda: stderr.extend(process.stderr), daemon=True),  # type: ignore[arg-type]
    ]
    for reader in readers:
        reader.start()
    try:
        process.wait(timeout=timeout)
    except BaseException as error:
        process.kill()
        process.wait()
        for reader in readers:
            reader.join(timeout=5)
        if isinstance(error, subprocess.TimeoutExpired):
            raise subprocess.TimeoutExpired(command, timeout, output="".join(stdout), stderr="".join(stderr)) from None
        raise
    for reader in readers:
        reader.join()
    return subprocess.CompletedProcess(command, process.returncode, "".join(stdout), "".join(stderr))
