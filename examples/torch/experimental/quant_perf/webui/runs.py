#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""On-disk run store. The server never starts a search; it only reads and writes these files.

Each run lives in ``<runs_dir>/<run_id>/``::

    request.json      submitted form, generated argv/env, agent settings, approved launch command
    command.sh        the equivalent quark-quant-perf command, for running by hand
    prompt.md         system appendix + task prompt sent to the agent
    agent.json        agent session state (owned by the server's AgentSession)
    transcript.jsonl  every agent message and policy decision
    summary.json      agent's final summary and suggestions
    session/          the quark-quant-perf session (owned by quark-quant-perf):
                      progress.json, state.json, reports/final.{json,md}, session_report.md,
                      quant_ckpt/, quant_perf.log (the agent tees the CLI output here)
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shutil
import signal
from datetime import datetime
from pathlib import Path
from typing import Any

RUN_ID_RE = re.compile(r"^\d{8}-\d{6}-[A-Za-z0-9._-]{1,64}-[0-9a-f]{4}$")
QP_TERMINAL = frozenset({"done", "perf_failed", "failed", "base_unhealthy"})
AGENT_ACTIVE = frozenset({"starting", "running"})
SESSION_SUBDIR = "session"
QP_LOG = "quant_perf.log"
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_ERROR_RE = re.compile(r"\b([A-Z]\w*(?:Error|Exception)): (.+)$")


DISPLAY_PHASES = frozenset({"baseline_health", "quantize", "accuracy", "perfopt", "land", "final"})
_PROGRESS_COUNT_RE = re.compile(r"(?P<completed>\d+)\s*/\s*(?P<total>\d+)\s*\[")
_PROGRESS_LINE_RE = re.compile(
    r"calibrat|evaluat|generating|processed prompts|loading checkpoint|compil|warmup|"
    r"candidate|benchmark|search|capturing.*graph",
    re.IGNORECASE,
)


def file_stamp(path: Path) -> tuple[int, int]:
    try:
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_size
    except OSError:
        return 0, 0


def runtime_progress(session: Path, since: int) -> dict[str, Any] | None:
    """Summarize the latest operation output; a fraction belongs to that operation only."""
    paths = [session / QP_LOG, session / "evaluation/requests/preparation.log"]
    paths.extend(session.glob("evaluation/*/attempt-*/*.log"))
    paths = sorted(paths, key=file_stamp, reverse=True)
    for path in paths:
        if file_stamp(path)[0] < since or not path.resolve().is_relative_to(session.resolve()):
            continue
        for line in reversed(tail_lines(path, 60, max_bytes=32 * 1024)):
            match = _PROGRESS_COUNT_RE.search(line)
            if (not match and not _PROGRESS_LINE_RE.search(line)) or re.search(
                r"warning|error|exception", line, re.IGNORECASE
            ):
                continue
            counts = {}
            if match and 0 <= int(match["completed"]) <= int(match["total"]) and int(match["total"]) > 0:
                counts = {"completed": int(match["completed"]), "total": int(match["total"])}
            return {"message": line.strip()[:600], "source": str(path.relative_to(session)), **counts}
    return None


class RunError(Exception):
    """A run-management failure with an HTTP-ish status code."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json_atomic(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def tail_lines(path: Path, n: int, *, max_bytes: int = 4 * 1024 * 1024) -> list[str]:
    """Return the last ``n`` lines of a text file without reading all of it."""
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(size - max_bytes, 0))
            data = handle.read()
    except OSError:
        return []
    lines = strip_ansi(data.decode("utf-8", errors="replace")).splitlines()
    return lines[-n:] if n > 0 else []


def extract_root_cause(lines: list[str]) -> str | None:
    """Find the most useful ``XxxError: message`` line in a log tail (EngineCore lines first)."""
    engine: str | None = None
    last: str | None = None
    for line in lines:
        match = _ERROR_RE.search(line)
        if not match:
            continue
        text = f"{match.group(1)}: {match.group(2).strip()}"
        last = text
        if "EngineCore" in line and engine is None:
            engine = text
    return engine or last


def make_run_id(model_dir: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(model_dir.rstrip("/")).name or "model")[:64]
    return f"{datetime.now():%Y%m%d-%H%M%S}-{name}-{secrets.token_hex(2)}"


def process_cmdline(pid: int) -> list[str] | None:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    return [part.decode("utf-8", errors="replace") for part in raw.split(b"\0") if part]


def _quant_perf_session(cmdline: list[str]) -> str | None:
    """The --session-dir of a quark-quant-perf main run, or None if this is not one."""
    is_qp = any(Path(arg).name == "quark-quant-perf" for arg in cmdline[:3]) or (
        "-m" in cmdline[:3] and "quark.experimental.torch.quant_perf.cli" in cmdline
    )
    if not is_qp:
        return None
    for i, arg in enumerate(cmdline):
        if arg == "--session-dir" and i + 1 < len(cmdline):
            return cmdline[i + 1]
        if arg.startswith("--session-dir="):
            return arg.split("=", 1)[1]
    return None


def _proc_ppids() -> dict[int, int]:
    ppids: dict[int, int] = {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            fields = Path(f"/proc/{entry}/stat").read_text().rsplit(")", 1)[1].split()
        except (OSError, IndexError):
            continue
        if fields[0] != "Z":
            ppids[int(entry)] = int(fields[1])
    return ppids


def quant_perf_pids(session_dir: Path) -> list[int]:
    """Live quark-quant-perf main processes writing to ``session_dir``."""
    target = session_dir.resolve()
    pids = []
    for pid in _proc_ppids():
        cmdline = process_cmdline(pid)
        session = _quant_perf_session(cmdline) if cmdline else None
        if session and Path(session).expanduser().resolve() == target:
            pids.append(pid)
    return sorted(pids)


def process_start_time(pid: int) -> int | None:
    """Start time of ``pid`` in clock ticks since boot (``/proc/<pid>/stat`` field 22); None if gone or a zombie."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    except (OSError, IndexError):
        return None
    return None if fields[0] == "Z" else int(fields[19])


def live_processes(processes: dict[int, int]) -> dict[int, int]:
    """The ``{pid: start_time}`` entries that are still the same running process (a reused pid is not)."""
    return {pid: start for pid, start in processes.items() if process_start_time(pid) == start}


def signal_processes(processes: dict[int, int], sig: int) -> list[int]:
    """Signal the still-running ``processes``; returns the pids signalled."""
    signalled = []
    for pid in live_processes(processes):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.kill(pid, sig)
            signalled.append(pid)
    return signalled


def process_tree(roots: list[int]) -> list[int]:
    """``roots`` and all their descendants (children of vLLM workers included)."""
    ppids = _proc_ppids()
    children: dict[int, list[int]] = {}
    for pid, ppid in ppids.items():
        children.setdefault(ppid, []).append(pid)
    seen: list[int] = []
    stack = [r for r in roots if r in ppids]
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.append(pid)
        stack.extend(children.get(pid, []))
    return seen


class RunStore:
    """Creates, reads, lists and deletes run directories."""

    def __init__(self, runs_dir: Path) -> None:
        self.runs_dir = runs_dir.expanduser().resolve()
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self._cost_cache: dict[str, tuple[Any, dict[str, Any]]] = {}

    # -- paths ---------------------------------------------------------------------------------

    def run_dir(self, run_id: str) -> Path:
        if not RUN_ID_RE.match(run_id):
            raise RunError(404, "invalid run id")
        path = self.runs_dir / run_id
        if not path.is_dir():
            raise RunError(404, f"run not found: {run_id}")
        return path

    def create(self, model_dir: str) -> tuple[str, Path]:
        run_id = make_run_id(model_dir)
        path = self.runs_dir / run_id
        path.mkdir()
        return run_id, path

    # -- files ---------------------------------------------------------------------------------

    def request(self, run_id: str) -> dict[str, Any] | None:
        data: dict[str, Any] | None = read_json(self.run_dir(run_id) / "request.json")
        return data

    def session_dir(self, run_id: str) -> Path:
        return self.run_dir(run_id) / SESSION_SUBDIR

    def final(self, run_id: str) -> dict[str, Any] | None:
        data: dict[str, Any] | None = read_json(self.session_dir(run_id) / "reports" / "final.json")
        return data

    def results(self, run_id: str) -> dict[str, Any] | None:
        """The live mixed-precision search result from quark-quant-perf's state.json (SearchResult shape)."""
        state = read_json(self.session_dir(run_id) / "state.json") or {}
        result = (state.get("mix_precision_search") or {}).get("result")
        if not isinstance(result, dict):
            return None
        threshold = (state.get("run_spec") or {}).get("accuracy_gap")
        # best_config is the search's screening winner. When it fails the real accuracy gate, quark-quant-perf
        # exports a fallback and records it as best_candidate: that is the accepted configuration.
        accepted = state.get("best_candidate") if isinstance(state.get("best_candidate"), dict) else None
        return {**result, "metric": next(iter(result.get("baseline_metrics") or {}), "gsm8k"), "accuracy_gap": threshold,
                "best": next((r for r in result.get("all_results") or [] if r.get("config") == result.get("best_config")), None),
                "accepted_config": accepted or result.get("best_config"),
                "final": (state.get("mix_precision_search") or {}).get("status") in ("completed", "partial_timeout")}  # fmt: skip

    def summary(self, run_id: str) -> dict[str, Any] | None:
        data: dict[str, Any] | None = read_json(self.run_dir(run_id) / "summary.json")
        return data

    def agent(self, run_id: str) -> dict[str, Any]:
        data: dict[str, Any] = read_json(self.run_dir(run_id) / "agent.json") or {}
        return data

    def llm_cost(self, run_id: str) -> dict[str, Any]:
        """Project the pipeline ledger separately from the supervising UI agent's cost."""
        session = self.session_dir(run_id)
        stamp = tuple(file_stamp(session / name) for name in ("llm_usage.jsonl", "llm_calls.jsonl", "llm_pricing.json"))
        cached = self._cost_cache.get(run_id)
        if cached and cached[0] == stamp:
            return cached[1]
        cost: dict[str, Any] = {"known_usd": None, "complete": False, "status": "unavailable"}
        if stamp[0][0] or stamp[1][0]:
            from quark.experimental.torch.quant_perf.llm.usage import summarize_usage

            usage = summarize_usage(session)
            total = usage["total"]
            usd = total["cost"].get("USD", {})
            cost = {
                "known_usd": float(usd["known_subtotal"]) if usd and total["cost_priced_usage_count"] else None,
                "complete": usd.get("complete_total") is not None and usage["status"] == "complete",
                "status": usage["status"],
                "tokens": total["total_tokens"]["known_subtotal"],
            }
        self._cost_cache[run_id] = (stamp, cost)
        return cost

    def status(self, run_id: str) -> dict[str, Any]:
        """The run's quark-quant-perf status, read from the session (quark-quant-perf owns those files)."""
        session = self.session_dir(run_id)
        progress: dict[str, Any] = read_json(session / "progress.json") or {}
        state: dict[str, Any] = read_json(session / "state.json") or {}
        pids = quant_perf_pids(session) if session.exists() else []
        phase = state.get("stage") or progress.get("stage") or ("starting" if pids else "not_started")
        terminal = phase in QP_TERMINAL
        search = (state.get("mix_precision_search") or {}).get("result") or {}
        progress_stamp = file_stamp(session / "progress.json")[0]
        state_stamp = file_stamp(session / "state.json")[0]
        display_phase = phase
        detail = progress.get("stage_detail")
        if (terminal and progress.get("stage") != phase) or (
            progress.get("stage") != phase and progress_stamp < state_stamp
        ):
            detail = None
        elif progress.get("stage") in DISPLAY_PHASES:
            display_phase = progress["stage"]
        if display_phase == "quantize" and "baseline framework health" in (detail or "").lower():
            display_phase = "baseline_health"
        live_progress = runtime_progress(session, max(progress_stamp, state_stamp)) if not terminal else None
        return {
            "phase": phase,
            "display_phase": display_phase,
            "runtime_progress": live_progress,
            "llm_cost": self.llm_cost(run_id),
            "terminal": terminal,
            "alive": bool(pids),
            "pids": pids,
            "stopped": bool(progress or state) and not pids and not terminal,  # resumable: rerun the same session
            "stage_detail": detail,
            "best_so_far": progress.get("best_so_far"),
            "warnings": progress.get("warnings") or [],
            "repair": progress.get("repair"),
            "started_at": progress.get("started_at"),
            "updated_at": progress.get("updated_at"),
            "elapsed_seconds": progress.get("elapsed_seconds"),
            "report_status": (state.get("reporting") or {}).get("status") or progress.get("report_status"),
            "reports": progress.get("reports") or (state.get("reporting") or {}).get("paths"),
            "quant_ckpt_dir": state.get("quant_ckpt_dir"),
            "path": state.get("path"),
            "evaluated": search.get("total_configs_evaluated"),
            "total": search.get("total_configs_available"),
            "baseline": search.get("baseline_metrics"),
            "accuracy_gap_threshold": (state.get("run_spec") or {}).get("accuracy_gap"),
        }

    def search_alive(self, run_id: str) -> bool:
        session = self.session_dir(run_id)
        return session.exists() and bool(quant_perf_pids(session))

    def is_active(self, run_id: str) -> bool:
        return self.agent(run_id).get("state") in AGENT_ACTIVE or self.search_alive(run_id)

    def active_runs(self) -> list[str]:
        return [path.name for path in self._run_paths() if self.is_active(path.name)]

    def search_processes(self, run_id: str) -> dict[int, int]:
        """``{pid: start_time}`` of this run's quark-quant-perf processes and all their descendants.

        Workers outlive their parent when they ignore SIGTERM (they are reparented), so callers that stop a
        run keep the result and recheck it with :func:`live_processes` instead of searching again.
        """
        session = self.session_dir(run_id)
        roots = quant_perf_pids(session) if session.exists() else []
        tree = {pid: process_start_time(pid) for pid in process_tree(roots)}
        return {pid: start for pid, start in tree.items() if start is not None}

    def kill_search(self, run_id: str, sig: int = signal.SIGTERM) -> bool:
        """Signal this run's quark-quant-perf processes and all their descendants (never a process group:
        the agent's shell may share it)."""
        return bool(signal_processes(self.search_processes(run_id), sig))

    def mark_detached(self) -> list[str]:
        """On server start no agent session is live: mark sessions that were live as detached (reattachable)."""
        detached = []
        for path in self._run_paths():
            agent = read_json(path / "agent.json")
            if agent and agent.get("state") in ("starting", "running", "idle"):
                agent.update(state="detached", activity=None, pending=[], updated_at=now_iso())
                write_json_atomic(path / "agent.json", agent)
                detached.append(path.name)
        return detached

    def delete(self, run_id: str) -> None:
        run_dir = self.run_dir(run_id)
        if self.is_active(run_id):
            raise RunError(409, "the run is still active; cancel it first")
        shutil.rmtree(run_dir)

    # -- listing -------------------------------------------------------------------------------

    def _run_paths(self) -> list[Path]:
        return [p for p in sorted(self.runs_dir.iterdir(), reverse=True) if p.is_dir() and RUN_ID_RE.match(p.name)]

    def list_runs(self) -> list[dict[str, Any]]:
        runs = []
        for path in self._run_paths():
            request = read_json(path / "request.json") or {}
            agent = read_json(path / "agent.json") or {}
            summary = read_json(path / "summary.json") or {}
            final = read_json(path / SESSION_SUBDIR / "reports" / "final.json") or {}
            args = (request.get("form") or {}).get("args") or {}
            status = self.status(path.name)
            accuracy = final.get("accuracy") or {}
            performance = final.get("performance") or {}
            runs.append(
                {
                    "id": path.name,
                    "model_dir": args.get("model_dir"),
                    "gpu_type": args.get("gpu_type"),
                    "gpus": request.get("gpus"),
                    "mock": (request.get("agent") or {}).get("scenario"),
                    "created_at": request.get("created_at"),
                    "status": status,
                    "agent": {
                        k: agent.get(k)
                        for k in ("state", "model", "total_cost_usd", "live_cost_usd", "cost_is_estimate", "num_turns")
                    },
                    "verdict": summary.get("verdict"),
                    "accuracy_gap": accuracy.get("gap")
                    if accuracy
                    else (status.get("best_so_far") or {}).get("accuracy_gap"),
                    "final_gain": performance.get("final_gain")
                    if performance
                    else (status.get("best_so_far") or {}).get("perf_gain"),
                    "evaluated": status.get("evaluated"),
                    "total": status.get("total"),
                }
            )
        return runs
