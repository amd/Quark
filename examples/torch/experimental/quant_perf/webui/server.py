#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""FastAPI application for the agent-driven quark-quant-perf web UI."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import shlex
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .agent_host import KILL_GRACE_S, AgentHost, EventBus, SessionDeps, stop_run_processes
from .cli_schema import REPO_DIR, WEBUI_DIR, BindingsLoader, QuarkBindings
from .environment import agent_health, detect_hardware, package_versions, query_gpus
from .preflight import BLOCKER, advisory_findings, run_preflight
from .prompt import TEMPLATE_VERSION, ComposedPrompt, compose_prompt
from .runs import RunError, RunStore, now_iso, read_json, strip_ansi, tail_lines, write_json_atomic
from .schema import (
    RUNTIME_FIELDS,
    AgentSettings,
    CommandSpec,
    FormError,
    agent_fields,
    build_command,
    build_schema,
    cli_actions,
)

logger = logging.getLogger(__name__)

STATIC_DIR = WEBUI_DIR / "static"
TOKEN_COOKIE = "quark_mp_token"
TOKEN_HEADER = "x-quark-token"
SSE_POLL_SECONDS = 1.0
SSE_MAX_LOG_CHUNK = 64 * 1024
TRANSCRIPT_REPLAY = 1000
# Downloadable files: name -> path relative to the run directory.
ARTIFACTS = {
    "request.json": "request.json", "command.sh": "command.sh", "prompt.md": "prompt.md",
    "prompt.generated.md": "prompt.generated.md", "transcript.jsonl": "transcript.jsonl", "agent.json": "agent.json",
    "summary.json": "summary.json", "final.md": "session/reports/final.md", "final.json": "session/reports/final.json",
    "session_report.md": "session/session_report.md", "session_breakdown.json": "session/session_breakdown.json",
    "progress.json": "session/progress.json", "state.json": "session/state.json", "quant_perf.log": "session/quant_perf.log",
}  # fmt: skip
RUN_DIR_PLACEHOLDER = "<run_dir>"
MAX_PROMPT_CHARS = 100_000


@dataclass
class Settings:
    runs_dir: Path
    model_roots: list[Path]
    token: str | None = None
    mock: bool = False
    agent_models: list[str] = field(default_factory=list)
    repo_dir: Path = REPO_DIR
    client_factory: Callable[[Any], Any] | None = None
    safety_net_s: float | None = None
    tool_poll_s: float = 1.0
    ui_port: int | None = None


def create_app(settings: Settings, *, bindings_loader: BindingsLoader | None = None) -> FastAPI:
    roots = [Path(r).expanduser().resolve() for r in settings.model_roots]
    store = RunStore(Path(settings.runs_dir))
    bus = EventBus()
    loader = bindings_loader or BindingsLoader(mock=settings.mock)
    agent_settings = AgentSettings(mock=settings.mock)
    if settings.agent_models:
        agent_settings.models = list(settings.agent_models)
        agent_settings.default_model = settings.agent_models[0]
    state: dict[str, Any] = {"host": None}
    background: set[asyncio.Task[None]] = set()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        loader.start()
        store.mark_detached()
        if settings.mock:
            agent_settings.scenarios = _mock_scenarios()
        try:
            yield
        finally:
            if state["host"] is not None:
                await state["host"].shutdown()

    app = FastAPI(title="Quark Quant-Perf UI", docs_url=None, redoc_url=None, lifespan=lifespan)
    app.state.store = store
    app.state.bus = bus
    app.state.settings = settings
    app.state.runtime = state

    def bindings() -> QuarkBindings:
        b = loader.get(timeout=0)
        if b is None:
            if loader.error:
                raise HTTPException(500, f"Loading Quark failed: {loader.error}")
            raise HTTPException(503, "Loading Quark… (about 25 s after server start)")
        return b

    def host() -> AgentHost:
        if state["host"] is None:
            b = bindings()
            form_fields = {a.dest for a in cli_actions(b.parser)} | {f["dest"] for f in RUNTIME_FIELDS}
            form_fields |= {f["dest"] for f in agent_fields(agent_settings)}
            deps = SessionDeps(
                store=store,
                bus=bus,
                repo_dir=settings.repo_dir,
                read_roots=roots,
                parser=b.parser,
                form_fields=form_fields,
                client_factory=settings.client_factory,
                tool_poll_s=settings.tool_poll_s,
            )
            if settings.safety_net_s is not None:
                deps.safety_net_s = settings.safety_net_s
                deps.kill_grace_s = settings.safety_net_s
            state["host"] = AgentHost(deps)
        h: AgentHost = state["host"]
        return h

    # -- auth ----------------------------------------------------------------------------------

    def _token_ok(request: Request) -> bool:
        if settings.token is None:
            return True
        supplied = request.headers.get(TOKEN_HEADER) or request.cookies.get(TOKEN_COOKIE) or ""
        return hmac.compare_digest(supplied, settings.token)

    @app.middleware("http")
    async def auth(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        if request.url.path.startswith("/api/") and not _token_ok(request):
            return JSONResponse({"detail": "missing or invalid token"}, status_code=401)
        return await call_next(request)

    @app.get("/", include_in_schema=False)
    async def index(request: Request, token: str | None = None) -> Response:
        if settings.token is not None and token is not None:
            if not hmac.compare_digest(token, settings.token):
                return HTMLResponse("Invalid token.", status_code=401)
            response = Response(status_code=303, headers={"location": "/"})
            response.set_cookie(TOKEN_COOKIE, settings.token, httponly=True, samesite="strict")
            return response
        if not _token_ok(request):
            return HTMLResponse(
                "<p>Open the URL printed in the terminal (it contains the access token).</p>", status_code=401
            )
        return HTMLResponse(_index_html(), headers={"cache-control": "no-cache"})

    @app.middleware("http")
    async def revalidate_static(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["cache-control"] = "no-cache"  # always revalidate (ETag → 304 when unchanged)
        return response

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # -- helpers -------------------------------------------------------------------------------

    def _run_call(fn: Callable[..., Any], *args: Any) -> Any:
        try:
            return fn(*args)
        except RunError as exc:
            raise HTTPException(exc.status, str(exc)) from exc

    async def _json_body(request: Request) -> dict[str, Any]:
        try:
            body = await request.json()
        except json.JSONDecodeError as exc:
            raise HTTPException(400, "body must be JSON") from exc
        if not isinstance(body, dict):
            raise HTTPException(400, "body must be a JSON object")
        return body

    def _spec(form: dict[str, Any]) -> CommandSpec:
        return build_command(form, bindings(), allowed_roots=roots, agent_settings=agent_settings)

    async def _checks(form: dict[str, Any], *, fresh: bool) -> tuple[list[dict[str, Any]], Any]:
        gpus, error = await asyncio.to_thread(query_gpus, use_cache=not fresh)
        health = await asyncio.to_thread(agent_health, cwd=settings.repo_dir)
        active = await asyncio.to_thread(store.active_runs)
        checks = await asyncio.to_thread(
            run_preflight,
            form,
            bindings(),
            gpus=gpus,
            gpu_error=error,
            active_run=active[0] if active else None,
            allowed_roots=roots,
            agent_settings=agent_settings,
            agent_health=health,
            ui_port=settings.ui_port,
        )
        return checks, gpus

    # -- config & environment ------------------------------------------------------------------

    @app.get("/api/schema")
    async def schema() -> dict[str, Any]:
        return build_schema(bindings(), agent_settings)

    @app.get("/api/env")
    async def env() -> dict[str, Any]:
        gpus, error = await asyncio.to_thread(query_gpus)
        active = await asyncio.to_thread(store.active_runs)
        return {
            "gpus": [g.to_dict() for g in gpus],
            "gpu_error": error,
            "detected_hardware": detect_hardware(gpus),
            "active_runs": active,
            "versions": package_versions(),
            "model_roots": [str(r) for r in roots],
            "runs_dir": str(store.runs_dir),
            "mock": settings.mock,
            "quark": {"ready": loader.ready, "error": loader.error},
        }

    @app.get("/api/agent/health")
    async def health() -> dict[str, Any]:
        info = await asyncio.to_thread(agent_health, cwd=settings.repo_dir)
        return {**info, "models": agent_settings.models, "default_model": agent_settings.default_model}

    @app.get("/api/fs")
    async def list_dir(path: str | None = None) -> dict[str, Any]:
        target = Path(path).expanduser().resolve() if path else None
        if target is None:
            entries = [{"name": str(r), "path": str(r), "is_model": (r / "config.json").is_file()} for r in roots]
            return {"path": None, "parent": None, "entries": entries}
        if not any(target == r or r in target.parents for r in roots):
            raise HTTPException(403, "path is outside the allowed roots")
        if not target.is_dir():
            raise HTTPException(404, "not a directory")
        entries = []
        try:
            children = sorted(target.iterdir(), key=lambda p: p.name.lower())
        except PermissionError as exc:
            raise HTTPException(403, "permission denied") from exc
        for child in children:
            if child.name.startswith(".") or not child.is_dir():
                continue
            entries.append({"name": child.name, "path": str(child), "is_model": (child / "config.json").is_file()})
        parent = str(target.parent) if target not in roots else None
        return {"path": str(target), "parent": parent, "entries": entries[:2000]}

    @app.post("/api/preview")
    async def preview(request: Request) -> dict[str, Any]:
        form = await _json_body(request)
        try:
            spec = _spec(form)
        except FormError as exc:
            return {"ok": False, "errors": exc.errors}
        return {
            "ok": True,
            "argv": spec.argv(RUN_DIR_PLACEHOLDER),
            "command": spec.command_str(RUN_DIR_PLACEHOLDER),
            "launch_command": spec.command_str(RUN_DIR_PLACEHOLDER),
            "mock": spec.agent.scenario,
        }

    @app.post("/api/prompt-preview")
    async def prompt_preview(request: Request) -> dict[str, Any]:
        form = await _json_body(request)
        try:
            spec = _spec(form)
        except FormError as exc:
            return {"ok": False, "errors": exc.errors}
        checks, gpus = await _checks(form, fresh=False)
        prompt = compose_prompt(
            spec,
            run_dir=RUN_DIR_PLACEHOLDER,
            gpus=gpus,
            detected_hardware=detect_hardware(gpus),
            versions=package_versions(),
            findings=advisory_findings(checks),
        )
        return {"ok": True, **asdict(prompt)}

    @app.post("/api/preflight")
    async def preflight(request: Request) -> dict[str, Any]:
        checks, _ = await _checks(await _json_body(request), fresh=False)
        return {"checks": [c.to_dict() for c in checks]}

    # -- runs ----------------------------------------------------------------------------------

    @app.post("/api/runs", status_code=201)
    async def create_run(request: Request) -> dict[str, Any]:
        form = await _json_body(request)
        override = form.pop("prompt_override", None)  # user-edited prompt from the Prompt tab (optional)
        if override is not None:
            _validate_prompt_override(override)
        checks, gpus = await _checks(form, fresh=True)  # re-check: shared GPUs change between edit and Start
        if any(c.level == BLOCKER for c in checks):
            raise HTTPException(422, {"message": "pre-flight checks failed", "checks": [c.to_dict() for c in checks]})
        spec = _spec(form)
        run_id, run_dir = store.create(str(spec.values["model_dir"]))
        prompt = compose_prompt(
            spec,
            run_dir=run_dir,
            gpus=gpus,
            detected_hardware=detect_hardware(gpus),
            versions=package_versions(),
            findings=advisory_findings(checks),
        )
        generated = prompt
        if override is not None:
            prompt = _apply_prompt_override(override, run_dir)
        launch = spec.command_str(run_dir)
        write_json_atomic(
            run_dir / "request.json",
            {
                "form": form,
                "argv": spec.argv(run_dir),
                "session_dir": spec.session_dir(run_dir),
                "gpus": spec.gpus,
                "tp": spec.tp,
                "agent": asdict(spec.agent),
                "launch_command": launch,
                "prompt_edited": override is not None,
                "prompt_mentions_session": spec.session_dir(run_dir) in prompt.task_prompt,
                "checks": [c.to_dict() for c in checks],
                "created_at": now_iso(),
            },
        )
        write_json_atomic(run_dir / "prompt.json", asdict(prompt))
        (run_dir / "prompt.md").write_text(prompt.to_markdown(), encoding="utf-8")
        if override is not None:  # keep what the UI generated next to what was actually sent
            (run_dir / "prompt.generated.md").write_text(generated.to_markdown(), encoding="utf-8")
        (run_dir / "command.sh").write_text(
            f"#!/bin/bash\n# Equivalent quark-quant-perf command (the agent builds its own from the prompt):\n{launch}\n",
            encoding="utf-8",
        )
        await host().start(run_id, run_dir, spec, prompt)
        return {"run_id": run_id}

    @app.get("/api/runs")
    async def list_runs() -> dict[str, Any]:
        return {"runs": await asyncio.to_thread(store.list_runs)}

    def _run_payload(run_id: str) -> dict[str, Any]:
        return {
            "id": run_id,
            "status": _run_call(store.status, run_id),
            "request": store.request(run_id),
            "results": store.results(run_id),
            "final": store.final(run_id),
            "agent": _agent_state(run_id),
            "summary": store.summary(run_id),
        }

    def _agent_state(run_id: str) -> dict[str, Any]:
        session = state["host"].get(run_id) if state["host"] else None
        if session is not None:
            return session.public_state()
        return {**store.agent(run_id), "connected": False, "turn_running": False}

    @app.get("/api/runs/{run_id}")
    async def get_run(run_id: str) -> dict[str, Any]:
        return await asyncio.to_thread(_run_payload, run_id)

    @app.get("/api/runs/{run_id}/log", response_class=PlainTextResponse)
    async def get_log(run_id: str, tail: int = 500) -> str:
        run_dir = _run_call(store.run_dir, run_id)
        return "\n".join(tail_lines(run_dir / "session" / "quant_perf.log", min(max(tail, 1), 20000)))

    @app.get("/api/runs/{run_id}/transcript")
    async def transcript(run_id: str, after: int = 0, limit: int = 500) -> dict[str, Any]:
        path = _run_call(store.run_dir, run_id) / "transcript.jsonl"
        events = _read_transcript(path)
        return {"events": events[after : after + min(max(limit, 1), 5000)], "total": len(events)}

    @app.get("/api/runs/{run_id}/artifacts/{name}")
    async def artifact(run_id: str, name: str) -> FileResponse:
        if name not in ARTIFACTS:
            raise HTTPException(404, "unknown artifact")
        path = _run_call(store.run_dir, run_id) / ARTIFACTS[name]
        if not path.is_file():
            raise HTTPException(404, "artifact not available yet")
        return FileResponse(path, filename=f"{run_id}-{name}")

    def _session(run_id: str) -> Any:
        _run_call(store.run_dir, run_id)
        session = state["host"].get(run_id) if state["host"] else None
        if session is None:
            raise HTTPException(409, "no agent session for this run; reattach first")
        return session

    def _rebuild(run_id: str) -> tuple[Path, CommandSpec, ComposedPrompt]:
        run_dir = _run_call(store.run_dir, run_id)
        request_data = read_json(run_dir / "request.json") or {}
        prompt_data = read_json(run_dir / "prompt.json") or {}
        try:
            spec = _spec(request_data.get("form") or {})
        except FormError as exc:
            raise HTTPException(409, f"the stored form is no longer valid: {exc}") from exc
        return run_dir, spec, ComposedPrompt(**prompt_data) if prompt_data else ComposedPrompt("", "")

    async def _reattach(run_id: str, message: str, model: str | None = None) -> Any:
        if model is not None and model not in agent_settings.models:
            raise HTTPException(422, f"model must be one of {', '.join(agent_settings.models)}")
        run_dir, spec, prompt = _rebuild(run_id)
        try:
            return await host().reattach(run_id, run_dir, spec, prompt, model=model, message=message)
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/runs/{run_id}/messages")
    async def send_message(run_id: str, request: Request) -> dict[str, Any]:
        text = str((await _json_body(request)).get("text") or "").strip()
        if not text:
            raise HTTPException(422, "text is required")
        session = state["host"].get(run_id) if state["host"] else None
        if session is None or not session.connected:
            await _reattach(run_id, text)
            return {"ok": True, "delivery": "reattached"}
        return {"ok": True, "delivery": await session.send_user_message(text)}

    @app.post("/api/runs/{run_id}/interrupt")
    async def interrupt(run_id: str) -> dict[str, Any]:
        await _session(run_id).interrupt()
        return {"ok": True}

    @app.post("/api/runs/{run_id}/model")
    async def set_model(run_id: str, request: Request) -> dict[str, Any]:
        model = (await _json_body(request)).get("model")
        if model not in agent_settings.models:
            raise HTTPException(422, f"model must be one of {', '.join(agent_settings.models)}")
        await _session(run_id).set_model(model)
        return {"ok": True}

    @app.post("/api/runs/{run_id}/approvals/{card_id}")
    async def approve(run_id: str, card_id: str, request: Request) -> dict[str, Any]:
        body = await _json_body(request)
        if body.get("decision") not in ("allow", "deny"):
            raise HTTPException(422, "decision must be allow or deny")
        if not _session(run_id).resolve_card(card_id, body):
            raise HTTPException(404, "no such pending approval")
        return {"ok": True}

    @app.post("/api/runs/{run_id}/answers/{card_id}")
    async def answer(run_id: str, card_id: str, request: Request) -> dict[str, Any]:
        if not _session(run_id).resolve_card(card_id, await _json_body(request)):
            raise HTTPException(404, "no such pending question")
        return {"ok": True}

    @app.post("/api/runs/{run_id}/reattach")
    async def reattach(run_id: str, request: Request) -> dict[str, Any]:
        body = await _json_body(request)
        message = (
            "The UI server restarted or your session was detached. Check the quark-quant-perf session (progress.json, "
            "state.json, or `quark-quant-perf status --session <session dir>`). If it is still running, call "
            "register_launch and keep waiting; if it stopped before a terminal stage, resume the same session; if it "
            "finished and you have not called report_summary yet, do it now."
        )
        await _reattach(run_id, message, body.get("model"))
        return {"ok": True}

    @app.post("/api/runs/{run_id}/cancel")
    async def cancel_run(run_id: str) -> dict[str, Any]:
        _run_call(store.run_dir, run_id)
        session = state["host"].get(run_id) if state["host"] else None
        if session is None:
            if not store.search_alive(run_id):
                raise HTTPException(409, "nothing to cancel")
            # No agent: the safety net applies immediately (SIGTERM, then SIGKILL for whatever ignores it).
            grace = settings.safety_net_s if settings.safety_net_s is not None else KILL_GRACE_S
            task = asyncio.create_task(stop_run_processes(store, run_id, delay=0.0, grace=grace, emit=logger.info))
            background.add(task)
            task.add_done_callback(background.discard)
            return {"ok": True, "by": "server"}
        await session.cancel()
        return {"ok": True, "by": "agent" if session.connected else "server"}

    @app.delete("/api/runs/{run_id}")
    async def delete_run(run_id: str) -> dict[str, Any]:
        session = state["host"].get(run_id) if state["host"] else None
        if session is not None:
            await session.close()
            state["host"].sessions.pop(run_id, None)
        _run_call(store.delete, run_id)
        return {"ok": True}

    @app.get("/api/runs/{run_id}/events")
    async def events(run_id: str, request: Request) -> StreamingResponse:
        run_dir = _run_call(store.run_dir, run_id)
        return StreamingResponse(
            _event_stream(store, bus, run_id, run_dir, request, _agent_state),
            media_type="text/event-stream",
            headers={"cache-control": "no-cache", "x-accel-buffering": "no"},
        )

    return app


def _index_html() -> str:
    """index.html with versioned asset URLs, so a changed app.js/style.css is never served from cache."""
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    for asset in ("app.js", "style.css"):
        version = int((STATIC_DIR / asset).stat().st_mtime)
        html = html.replace(f"/static/{asset}", f"/static/{asset}?v={version}")
    return html


def _validate_prompt_override(override: Any) -> None:
    if not isinstance(override, dict):
        raise HTTPException(422, "prompt_override must be an object with system_append and task_prompt")
    for key in ("system_append", "task_prompt"):
        value = override.get(key)
        if not isinstance(value, str) or len(value) > MAX_PROMPT_CHARS:
            raise HTTPException(422, f"prompt_override.{key} must be text of at most {MAX_PROMPT_CHARS} characters")
    if not override["task_prompt"].strip():
        raise HTTPException(422, "the task prompt must not be empty")


def _apply_prompt_override(override: dict[str, str], run_dir: Path) -> ComposedPrompt:
    """Use the user's edited prompt; the preview's run-dir placeholder becomes the real path."""

    quoted = {  # the preview may shell-quote the placeholder; requote exactly as command_str() would
        shlex.quote(f"{RUN_DIR_PLACEHOLDER}/session"): shlex.quote(str(run_dir / "session")),
        shlex.quote(RUN_DIR_PLACEHOLDER): shlex.quote(str(run_dir)),
    }

    def fill(text: str) -> str:
        for old, new in quoted.items():
            text = text.replace(old, new)
        return text.replace(RUN_DIR_PLACEHOLDER, str(run_dir))

    return ComposedPrompt(
        fill(override["system_append"]).strip(), fill(override["task_prompt"]).strip(), f"{TEMPLATE_VERSION}+edited"
    )


def _mock_scenarios() -> dict[str, str]:
    from .cli_schema import mock_scenarios

    return mock_scenarios()


def _read_transcript(path: Path) -> list[dict[str, Any]]:
    events = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                with contextlib.suppress(json.JSONDecodeError):
                    events.append(json.loads(line))
    except OSError:
        pass
    return events


def _sse(event: str, data: Any) -> str:
    payload = data if isinstance(data, str) else json.dumps(data, default=str)
    return f"event: {event}\n" + "".join(f"data: {line}\n" for line in payload.split("\n")) + "\n"


async def _event_stream(
    store: RunStore,
    bus: EventBus,
    run_id: str,
    run_dir: Path,
    request: Request,
    agent_state: Callable[[str], dict[str, Any]],
) -> AsyncIterator[str]:
    """Replay current state, then push file changes (polled, NFS-safe) and agent bus events."""

    queue = bus.subscribe(run_id)
    try:
        yield _sse("agent_state", agent_state(run_id))
        summary = read_json(run_dir / "summary.json")
        if summary:
            yield _sse("summary", summary)
        replay = _read_transcript(run_dir / "transcript.jsonl")[-TRANSCRIPT_REPLAY:]
        yield _sse("transcript", replay)
        log_path = run_dir / "session" / "quant_perf.log"
        initial = tail_lines(log_path, 300)
        if initial:
            yield _sse("log", "\n".join(initial))
        log_offset = 0
        with contextlib.suppress(OSError):
            log_offset = log_path.stat().st_size
        seen: dict[str, float] = {}
        previous_status = None
        while True:
            if await request.is_disconnected():
                return
            # Logs, costs and process liveness can change without a progress.json write.
            status = await asyncio.to_thread(store.status, run_id)
            if status != previous_status:
                previous_status = status
                yield _sse("status", status)
            for name, event in (
                ("session/progress.json", "result"),
                ("session/state.json", "result"),
                ("session/reports/final.json", "final"),
            ):
                try:
                    mtime = (run_dir / name).stat().st_mtime
                except OSError:
                    continue
                if seen.get(name) != mtime:
                    seen[name] = mtime
                    if name.endswith("progress.json"):
                        data = await asyncio.to_thread(store.results, run_id)  # search rows also change with progress
                        event = "result"
                    elif name.endswith("state.json"):
                        data = await asyncio.to_thread(store.results, run_id)
                    else:
                        data = read_json(run_dir / name)
                    if data is not None:
                        yield _sse(event, data)
            try:
                size = log_path.stat().st_size
            except OSError:
                size = log_offset
            if size < log_offset:
                log_offset = 0
            if size > log_offset:
                with log_path.open("rb") as handle:
                    handle.seek(max(log_offset, size - SSE_MAX_LOG_CHUNK))
                    chunk = handle.read(size - handle.tell())
                log_offset = size
                text = strip_ansi(chunk.decode("utf-8", errors="replace")).rstrip("\n")
                if text:
                    yield _sse("log", text)
            deadline = asyncio.get_running_loop().time() + SSE_POLL_SECONDS
            while (remaining := deadline - asyncio.get_running_loop().time()) > 0:
                try:
                    event_name, data = await asyncio.wait_for(queue.get(), timeout=remaining)
                except TimeoutError:
                    break
                yield _sse(event_name, data)
    finally:
        bus.unsubscribe(run_id, queue)


def default_runs_dir() -> Path:
    return Path(os.environ.get("QUARK_MP_RUNS_DIR", "~/.quark/mix_precision_runs")).expanduser()
