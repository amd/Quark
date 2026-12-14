#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Host one Claude Code agent session per run.

``AgentSession`` builds the SDK options (project skills, policy hook, MCP tools), pumps messages
into ``transcript.jsonl`` and the UI event bus, keeps ``agent.json`` current, and implements chat,
interrupt, model switch, cancel (with the 30 s safety net) and reattach. The SDK client is created
through ``client_factory`` so tests can inject a fake.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agent_tools import ToolContext, build_tool_server
from .cli_schema import MOCK_BIN
from .environment import AGENT_SETTING_SOURCES
from .policy import FULL_AUTONOMY, ApprovalRequest, Policy, PolicyConfig
from .prompt import ComposedPrompt, ui_directives
from .runs import RunStore, live_processes, now_iso, read_json, signal_processes, write_json_atomic
from .schema import CommandSpec

logger = logging.getLogger(__name__)

SAFETY_NET_S = 30.0  # the agent gets this long to stop the search after Cancel
KILL_GRACE_S = 30.0
IDLE_DISCONNECT_S = 300.0
APPROVAL_UNATTENDED_S = 600.0
QUESTION_UNATTENDED_S = 1800.0
UI_RESULT_LIMIT = 4096
DISALLOWED_TOOLS = ["WebFetch", "WebSearch", "Agent", "Task", "Edit", "MultiEdit", "NotebookEdit"]
LIVE_STATES = frozenset({"starting", "running", "idle", "finished"})


class EventBus:
    """Fan-out of run events to SSE subscribers; tracks whether anyone is watching a run."""

    def __init__(self) -> None:
        self._subscribers: dict[str, set[asyncio.Queue[tuple[str, Any]]]] = {}
        self._last_watched: dict[str, float] = {}

    def subscribe(self, run_id: str) -> asyncio.Queue[tuple[str, Any]]:
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=2000)
        self._subscribers.setdefault(run_id, set()).add(queue)
        self._last_watched[run_id] = time.monotonic()
        return queue

    def unsubscribe(self, run_id: str, queue: asyncio.Queue[tuple[str, Any]]) -> None:
        self._subscribers.get(run_id, set()).discard(queue)
        self._last_watched[run_id] = time.monotonic()

    def publish(self, run_id: str, event: str, data: Any) -> None:
        for queue in list(self._subscribers.get(run_id, ())):
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait((event, data))

    def unattended_for(self, run_id: str, since: float) -> float:
        """Seconds nobody has watched this run, counted from ``since`` at the earliest (0 while watched)."""
        if self._subscribers.get(run_id):
            return 0.0
        return time.monotonic() - max(self._last_watched.get(run_id, since), since)


@dataclass
class SessionDeps:
    store: RunStore
    bus: EventBus
    repo_dir: Path
    read_roots: list[Path]
    parser: Any
    form_fields: set[str]
    client_factory: Callable[[Any], Any] | None = None
    safety_net_s: float = SAFETY_NET_S
    kill_grace_s: float = KILL_GRACE_S
    idle_disconnect_s: float = IDLE_DISCONNECT_S
    tool_poll_s: float = 1.0


def default_client_factory(options: Any) -> Any:
    from claude_agent_sdk import ClaudeSDKClient

    return ClaudeSDKClient(options)


def _jsonable(obj: Any) -> Any:
    import dataclasses

    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            "_type": type(obj).__name__,
            **{f.name: _jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)},
        }
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, str | int | float | bool) or obj is None:
        return obj
    return repr(obj)


async def stop_run_processes(
    store: RunStore,
    run_id: str,
    *,
    delay: float,
    grace: float,
    emit: Callable[[str], None],
    tracked: dict[int, int] | None = None,
) -> None:
    """Safety net after Cancel: after ``delay`` s, SIGTERM whatever is left of the run, then SIGKILL survivors.

    The run's process tree is recorded every second (``tracked``, ``{pid: start_time}``), so workers
    that ignore SIGTERM are still stopped after their quark-quant-perf parent has exited.
    """
    tracked = {} if tracked is None else tracked

    async def track_for(seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while True:
            tracked.update(store.search_processes(run_id))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(1.0, remaining))

    await track_for(delay)
    if not live_processes(tracked):
        return
    emit(f"Search still running {delay:.0f} s after Cancel; the server sends SIGTERM.")
    signal_processes(tracked, signal.SIGTERM)
    await track_for(grace)
    survivors = live_processes(tracked)
    if survivors:
        emit(
            f"{len(survivors)} process(es) ignored SIGTERM ({', '.join(map(str, survivors))}); the server sends SIGKILL."
        )
        signal_processes(survivors, signal.SIGKILL)


def _result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(c.get("text", c)) if isinstance(c, dict) else str(c) for c in content)
    return "" if content is None else str(content)


def _failure_guidance(subtype: str, cause: str, api_status: int | None) -> tuple[str, str]:
    """Classify a failed agent turn as ``(kind, what the user can do)``."""
    lowered = cause.lower()
    if api_status in (401, 403) or any(k in lowered for k in ("not logged in", "/login", "api key", "authenticat")):
        return "auth", (
            "Claude Code is not authenticated for the agent. It loads only project settings, so a user-level "
            "apiKeyHelper is ignored: run `claude auth login`, set ANTHROPIC_API_KEY for the UI server, or "
            "configure apiKeyHelper in the repository's .claude/settings.json, then click Reattach agent."
        )
    if subtype == "error_max_turns":
        return "max_turns", "The agent reached the run's Max turns. Send a message or reattach to continue."
    if api_status == 429 or "rate limit" in lowered or "overloaded" in lowered:
        return "rate_limit", "The API is rate-limited or overloaded. Wait a moment, then send a message to retry."
    return "error", "Check the transcript, then send a message or reattach to continue."


@dataclass
class PendingCard:
    kind: str  # "approval" | "question"
    data: dict[str, Any]
    future: asyncio.Future[Any] = field(repr=False)


class AgentSession:
    def __init__(
        self,
        *,
        run_id: str,
        run_dir: Path,
        spec: CommandSpec,
        prompt: ComposedPrompt,
        deps: SessionDeps,
        resume_session_id: str | None = None,
    ) -> None:
        self.run_id = run_id
        self.run_dir = run_dir
        self.spec = spec
        self.prompt = prompt
        self.deps = deps
        self.resume_session_id = resume_session_id
        self.client: Any = None
        self.connected = False
        self.turn_running = False
        self.summary_reported = False
        self.cancel_requested = False
        self._interrupted = False
        self._tracked: dict[int, int] = {}  # {pid: start_time} of the run's processes seen since Cancel
        self._pump_task: asyncio.Task[None] | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._tasks: set[asyncio.Task[Any]] = set()
        self._cards: dict[str, PendingCard] = {}
        self._card_seq = 0
        self.agent: dict[str, Any] = read_json(run_dir / "agent.json") or {
            "state": "starting",
            "model": spec.agent.model,
            "model_history": [{"model": spec.agent.model, "at": now_iso()}],
            "session_id": None,
            "total_cost_usd": 0.0,
            "num_turns": 0,
            "launches": [],
            "timeline": [],
            "activity": None,
            "pending": [],
            "template_version": prompt.template_version,
            "autonomy": spec.agent.autonomy,
            "narration": spec.agent.narration,
            "mock": spec.agent.scenario,
            "created_at": now_iso(),
        }
        self.policy = Policy(
            PolicyConfig(
                run_id=run_id,
                run_dir=run_dir,
                repo_dir=deps.repo_dir,
                read_roots=deps.read_roots,
                session_dir=Path(spec.session_dir(run_dir)),
                approved_argv=spec.argv(run_dir)[1:],
                autonomy=spec.agent.autonomy,
                parser=deps.parser,
            ),
            deps.store,
            approver=self._approve,
            on_decision=self._on_policy,
        )
        saved = self.agent.get("launch_state") or {}
        for key, value in saved.items():
            setattr(self.policy.launch, key, value)
        self.tools = ToolContext(
            run_id=run_id,
            run_dir=run_dir,
            store=deps.store,
            narration=spec.agent.narration,
            form_fields=deps.form_fields,
            on_phase=self._on_phase,
            on_launch=self._on_launch,
            ask=self._ask,
            on_summary=self._on_summary,
            poll_s=deps.tool_poll_s,
        )
        if self.agent.get("launches"):
            last = self.agent["launches"][-1]
            self.tools.registered_pid = (last.get("pids") or [None])[0]
            self.tools.last_seen = {"launch_floor": "", "phase": None, "evaluated": -1}

    # ------------------------------------------------------------------------------------------
    # Persistence and events
    # ------------------------------------------------------------------------------------------

    def save(self) -> None:
        self.agent["pending"] = [card.data for card in self._cards.values()]
        self.agent["launch_state"] = {
            k: getattr(self.policy.launch, k) for k in ("launches", "auto_relaunches", "user_relaunches", "last_argv")
        }
        self.agent["updated_at"] = now_iso()
        write_json_atomic(self.run_dir / "agent.json", self.agent)
        self.deps.bus.publish(self.run_id, "agent_state", self.public_state())

    def public_state(self) -> dict[str, Any]:
        keys = ("state", "activity", "model", "model_history", "session_id", "total_cost_usd", "num_turns", "launches",
                "timeline", "pending", "autonomy", "narration", "mock", "error", "live_cost_usd",
                "cost_is_estimate", "cost_partial")  # fmt: skip
        return {k: self.agent.get(k) for k in keys} | {"connected": self.connected, "turn_running": self.turn_running}

    def _set(self, **fields: Any) -> None:
        self.agent.update(fields)
        self.save()

    def _emit(self, event: dict[str, Any]) -> None:
        event = {"ts": now_iso(), **event}
        with (self.run_dir / "transcript.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, default=str) + "\n")
        self.deps.bus.publish(self.run_id, "agent", event)

    def _on_policy(self, record: dict[str, Any]) -> None:
        self._emit(record)

    def _on_phase(self, phase: str, message: str) -> None:
        self.agent["timeline"].append({"phase": phase, "message": message, "at": now_iso()})
        self._set(activity=phase)

    def _on_launch(self, record: dict[str, Any]) -> None:
        self.agent["launches"].append(record)
        self.save()

    def _on_summary(self, summary: dict[str, Any]) -> None:
        if summary.get("verdict"):
            self.summary_reported = True
        self.deps.bus.publish(self.run_id, "summary", summary)

    # ------------------------------------------------------------------------------------------
    # SDK options and lifecycle
    # ------------------------------------------------------------------------------------------

    def options(self) -> Any:
        from claude_agent_sdk import ClaudeAgentOptions, HookMatcher

        add_dirs = [str(self.run_dir), *(str(r) for r in self.deps.read_roots)]
        return ClaudeAgentOptions(
            cwd=str(self.deps.repo_dir),
            setting_sources=AGENT_SETTING_SOURCES,
            model=self.agent.get("model") or self.spec.agent.model,
            system_prompt=(
                {"type": "preset", "preset": "claude_code", "append": self.prompt.system_append}
                if self.prompt.system_append
                else {"type": "preset", "preset": "claude_code"}
            ),
            add_dirs=add_dirs,
            mcp_servers={"quarkui": build_tool_server(self.tools)},
            # No allowed_tools: an allow rule would bypass can_use_tool; the PreToolUse hook allows them instead.
            disallowed_tools=[] if self.spec.agent.autonomy == FULL_AUTONOMY else DISALLOWED_TOOLS,
            permission_mode="default",
            can_use_tool=self.policy.can_use_tool,
            hooks={"PreToolUse": [HookMatcher(matcher=None, hooks=[self.policy.pre_tool_use])]},
            max_turns=self.spec.agent.max_turns,
            resume=self.resume_session_id,
            env=self._agent_env(),
            stderr=lambda line: logger.debug("[claude %s] %s", self.run_id, line),
        )

    def _agent_env(self) -> dict[str, str]:
        env = {"QUARK_MP_RUN_DIR": str(self.run_dir)}
        if self.spec.mock:  # a scripted quark-quant-perf shadows the real one on the agent's PATH
            env["PATH"] = os.pathsep.join([str(MOCK_BIN), os.environ.get("PATH", "")])
            env["QUARK_QP_MOCK_SCENARIO"] = str(self.spec.agent.scenario)
            env["QUARK_QP_MOCK_SPEED"] = f"{self.spec.agent.mock_speed:g}"
        return env

    async def start(self, first_message: str | None = None) -> None:
        factory = self.deps.client_factory or default_client_factory
        self._set(state="starting", error=None)
        try:
            self.client = factory(self.options())
            await self.client.connect()
        except Exception as exc:  # CLI missing, auth failure, ...
            self._set(state="error", error=f"{type(exc).__name__}: {exc}")
            self._emit({"type": "system", "text": f"Agent failed to start: {exc}"})
            return
        self.connected = True
        self._pump_task = self._spawn(self._pump())
        message = first_message or self.prompt.task_prompt
        if self.resume_session_id is None:
            self._emit({"type": "user", "text": message, "initial": True})
        else:
            self._emit({"type": "user", "text": message, "reattach": True})
        if first_message is None:  # the UI directives go to the agent only, never to the transcript
            message = f"{message}\n\n{ui_directives(self.spec, self.run_dir)}"
        await self._query(message)

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.get_running_loop().create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    async def _query(self, text: str) -> None:
        self.turn_running = True
        self._set(state="running", activity=self.agent.get("activity"))
        if self._idle_task is not None:
            self._idle_task.cancel()
        try:
            await self.client.query(text)
        except Exception as exc:
            self.turn_running = False
            self._set(state="error", error=f"{type(exc).__name__}: {exc}")

    async def _pump(self) -> None:
        from claude_agent_sdk import AssistantMessage, ResultMessage, SystemMessage, UserMessage

        try:
            async for message in self.client.receive_messages():
                if isinstance(message, AssistantMessage):
                    self._handle_assistant(message)
                elif isinstance(message, UserMessage):
                    self._handle_user(message)
                elif isinstance(message, ResultMessage):
                    await self._handle_result(message)
                elif isinstance(message, SystemMessage):
                    self._handle_system(message)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("agent pump failed for %s", self.run_id)
            self.connected = False
            self.turn_running = False
            self._set(state="error", error=f"{type(exc).__name__}: {exc}")
            self._emit({"type": "system", "text": f"Agent connection lost: {exc}"})

    def _handle_assistant(self, message: Any) -> None:
        from claude_agent_sdk import TextBlock, ThinkingBlock, ToolUseBlock

        self._observe_usage(message)
        for block in message.content:
            if isinstance(block, TextBlock) and block.text.strip():
                self._emit({"type": "text", "text": block.text, "model": message.model})
            elif isinstance(block, ToolUseBlock):
                self._emit({"type": "tool_use", "id": block.id, "name": block.name, "input": _jsonable(block.input)})
                activity = "waiting_on_run" if block.name.endswith("wait_for_run") else f"tool:{block.name}"
                if block.name.endswith("ask_user"):
                    activity = "awaiting_user"
                self._set(activity=activity)
            elif isinstance(block, ThinkingBlock):
                self._emit({"type": "thinking", "text": block.thinking[:UI_RESULT_LIMIT]})

    def _observe_usage(self, message: Any) -> None:
        from quark.experimental.torch.quant_perf.llm.pricing import calculate_cost, default_prices
        from quark.experimental.torch.quant_perf.llm.usage_adapters import claude_usage, prefer_observation

        observations = self.agent.setdefault("live_usage", {})
        for record in claude_usage(message):
            identity = record.get("usage_id")
            if identity:
                observations[identity] = prefer_observation(observations.get(identity), record)
        if not observations:
            return
        priced = [calculate_cost(record, default_prices()) for record in observations.values()]
        self._set(
            live_cost_usd=round(float(self.agent.get("total_cost_usd") or 0) + sum(float(p[0]) for p in priced), 6),
            cost_is_estimate=True,
            cost_partial=not all(p[1] for p in priced),
        )

    def _handle_user(self, message: Any) -> None:
        from claude_agent_sdk import ToolResultBlock

        if not isinstance(message.content, list):
            return
        for block in message.content:
            if isinstance(block, ToolResultBlock):
                text = _result_text(block.content)
                self._emit(
                    {
                        "type": "tool_result",
                        "tool_use_id": block.tool_use_id,
                        "is_error": bool(block.is_error),
                        "text": text[:UI_RESULT_LIMIT],
                        "truncated": len(text) > UI_RESULT_LIMIT,
                    }
                )

    def _handle_system(self, message: Any) -> None:
        if message.subtype == "init":
            data = message.data or {}
            self.agent["session_id"] = data.get("session_id") or self.agent.get("session_id")
            skills = [s for s in (data.get("skills") or []) if isinstance(s, str)]
            self._emit({"type": "system", "text": f"Session {self.agent['session_id']} · model {data.get('model')}",
                        "skills": skills[:50]})  # fmt: skip
            self.save()

    async def _handle_result(self, message: Any) -> None:
        self.turn_running = False
        self.agent["session_id"] = message.session_id or self.agent.get("session_id")
        self.agent["total_cost_usd"] = round(
            float(self.agent.get("total_cost_usd") or 0) + float(message.total_cost_usd or 0), 6
        )
        # The SDK result is authoritative for the entire turn, including previously observed requests.
        self.agent.update(
            live_usage={}, live_cost_usd=self.agent["total_cost_usd"], cost_is_estimate=False, cost_partial=False
        )
        self.agent["num_turns"] = int(self.agent.get("num_turns") or 0) + int(message.num_turns or 0)
        self._emit(
            {
                "type": "result",
                "subtype": message.subtype,
                "cost_usd": message.total_cost_usd,
                "num_turns": message.num_turns,
                "is_error": message.is_error,
            }
        )
        interrupted, self._interrupted = self._interrupted, False
        if message.is_error and not interrupted and self.connected:  # closing also ends the turn with an error
            await self._handle_failed_result(message)
            return
        status = self.deps.store.status(self.run_id)
        search_done = status.get("terminal") or status.get("phase") == "not_started" or status.get("stopped")
        state = "finished" if self.summary_reported and search_done else "idle"
        self._set(state=state, activity=None)
        if state == "finished":
            self._idle_task = self._spawn(self._disconnect_when_idle())

    async def _handle_failed_result(self, message: Any) -> None:
        """A turn that failed (not logged in, API error, max turns, ...): show why and what to do next."""
        cause = (message.result or "").strip() or "; ".join(message.errors or []) or message.subtype
        if message.api_error_status:
            cause = f"{cause} (HTTP {message.api_error_status})"
        kind, guidance = _failure_guidance(message.subtype, cause, message.api_error_status)
        self._emit({"type": "system", "text": f"The agent turn failed: {cause}. {guidance}", "error": kind})
        self._set(state="error", activity=None, error=f"{cause}. {guidance}")
        if kind == "auth":  # the CLI process keeps its credentials: reconnect after the user fixes them
            self._spawn(self.close())  # not awaited: close() cancels this pump task

    async def _disconnect_when_idle(self) -> None:
        await asyncio.sleep(self.deps.idle_disconnect_s)
        if not self.turn_running and not self._cards:
            await self.close()

    async def close(self) -> None:
        if self.client is not None and self.connected:
            self.connected = False
            with contextlib.suppress(Exception):
                await self.client.disconnect()
        if self._pump_task is not None:
            self._pump_task.cancel()
        for card in list(self._cards.values()):
            if not card.future.done():
                card.future.set_result((False, "session closed") if card.kind == "approval" else "no answer")
        self.save()

    # ------------------------------------------------------------------------------------------
    # User interaction
    # ------------------------------------------------------------------------------------------

    async def send_user_message(self, text: str) -> str:
        """Deliver immediately. Mid-turn messages are injected by Claude Code after the current tool call
        (verified in M2); wait_for_run returns early so the agent sees them within about a second."""
        self._emit({"type": "user", "text": text})
        if not self.connected:
            return "detached"
        mid_turn = self.turn_running
        if mid_turn:
            self.tools.wake.set()
        await self._query(text)
        return "injected" if mid_turn else "sent"

    async def interrupt(self) -> None:
        if self.connected and self.turn_running:
            self._interrupted = True  # the turn ends with an error result that is not a failure
            await self.client.interrupt()
            self._emit({"type": "system", "text": "Interrupted by the user."})

    async def set_model(self, model: str) -> None:
        if self.connected:
            await self.client.set_model(model)
        self.agent["model"] = model
        self.agent["model_history"].append({"model": model, "at": now_iso()})
        self._emit({"type": "system", "text": f"Model switched to {model}."})
        self.save()

    async def cancel(self) -> None:
        """Ask the agent to stop the search; the server steps in after SAFETY_NET_S."""
        self.cancel_requested = True
        self._tracked.update(self.deps.store.search_processes(self.run_id))  # before the agent stops anything
        (self.run_dir / "cancel_requested").write_text(now_iso(), encoding="utf-8")
        self._emit({"type": "system", "text": "Cancel requested by the user."})
        if self.connected:
            message = (
                "The user cancelled this run. Stop quark-quant-perf now (stop its background shell, or kill the "
                "quark-quant-perf process for this session), confirm with wait_for_run that it is no longer running, "
                "then call report_summary(verdict='cancelled', ...) and stop. Do not relaunch."
            )
            await self.send_user_message(message)
            self._spawn(self._safety_net(self.deps.safety_net_s))
        else:
            self._spawn(self._safety_net(0.0))

    async def _safety_net(self, delay: float) -> None:
        await stop_run_processes(
            self.deps.store,
            self.run_id,
            delay=delay,
            grace=self.deps.kill_grace_s,
            emit=lambda text: self._emit({"type": "system", "text": text}),
            tracked=self._tracked,
        )

    def _new_card(self, kind: str, data: dict[str, Any]) -> PendingCard:
        self._card_seq += 1
        card_id = f"{kind[0]}{int(time.time())}-{self._card_seq}"
        card = PendingCard(kind, {"id": card_id, "kind": kind, "created_at": now_iso(), **data},
                           asyncio.get_running_loop().create_future())  # fmt: skip
        self._cards[card_id] = card
        self.save()
        self.deps.bus.publish(self.run_id, kind, card.data)
        return card

    async def _await_card(self, card: PendingCard, unattended_s: float, default: Any) -> Any:
        created = time.monotonic()
        try:
            while True:
                try:
                    return await asyncio.wait_for(asyncio.shield(card.future), timeout=min(5.0, unattended_s))
                except TimeoutError:
                    if self.deps.bus.unattended_for(self.run_id, created) >= unattended_s:
                        return default
        finally:
            self._cards.pop(card.data["id"], None)
            self.save()
            self.deps.bus.publish(self.run_id, "card_closed", {"id": card.data["id"]})

    async def _approve(self, request: ApprovalRequest) -> tuple[bool, str | None]:
        card = self._new_card("approval", {"request": request.to_dict()})
        self._set(activity="awaiting_approval")
        result: tuple[bool, str | None] = await self._await_card(
            card, APPROVAL_UNATTENDED_S, (False, "No user responded within 10 minutes; the command was denied.")
        )
        return result

    async def _ask(self, question: str, options: list[str], allow_free_text: bool) -> str:
        card = self._new_card(
            "question", {"question": question, "options": options, "allow_free_text": allow_free_text}
        )
        answer: str = await self._await_card(
            card, QUESTION_UNATTENDED_S, "No answer from the user within 30 minutes; take the safest option."
        )
        self._emit({"type": "answer", "question": question, "answer": answer})
        return answer

    def resolve_card(self, card_id: str, payload: dict[str, Any]) -> bool:
        card = self._cards.get(card_id)
        if card is None or card.future.done():
            return False
        if card.kind == "approval":
            allowed = payload.get("decision") == "allow"
            card.future.set_result((allowed, payload.get("message") or ("approved by the user" if allowed else None)))
        else:
            choice, text = payload.get("choice"), (payload.get("text") or "").strip()
            card.future.set_result(" — ".join(p for p in (choice, text) if p) or "(empty answer)")
        return True


class AgentHost:
    """Creates and tracks sessions; one live session per run."""

    def __init__(self, deps: SessionDeps) -> None:
        self.deps = deps
        self.sessions: dict[str, AgentSession] = {}

    def get(self, run_id: str) -> AgentSession | None:
        return self.sessions.get(run_id)

    async def start(self, run_id: str, run_dir: Path, spec: CommandSpec, prompt: ComposedPrompt) -> AgentSession:
        session = AgentSession(run_id=run_id, run_dir=run_dir, spec=spec, prompt=prompt, deps=self.deps)
        self.sessions[run_id] = session
        await session.start()
        return session

    async def reattach(
        self, run_id: str, run_dir: Path, spec: CommandSpec, prompt: ComposedPrompt, *, model: str | None, message: str
    ) -> AgentSession:
        old = self.sessions.get(run_id)
        if old is not None and old.connected:
            raise RuntimeError("the agent session is still connected")
        agent = read_json(run_dir / "agent.json") or {}
        session_id = agent.get("session_id")
        if not session_id:
            raise RuntimeError("no session id recorded; the agent never started")
        session = AgentSession(
            run_id=run_id, run_dir=run_dir, spec=spec, prompt=prompt, deps=self.deps, resume_session_id=session_id
        )
        if model and model != session.agent.get("model"):
            session.agent["model"] = model
            session.agent["model_history"].append({"model": model, "at": now_iso(), "reattach": True})
        session.summary_reported = bool((read_json(run_dir / "summary.json") or {}).get("verdict"))
        self.sessions[run_id] = session
        await session.start(message)
        return session

    async def shutdown(self) -> None:
        for session in list(self.sessions.values()):
            await session.close()
