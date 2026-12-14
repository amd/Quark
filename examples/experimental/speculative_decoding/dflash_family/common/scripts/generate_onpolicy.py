#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Regenerate pool conversations on-policy with the target, keeping exact token ids.

Answers each ``--pool`` conversation turn by turn via ``/v1/chat/completions``; resumable output. Stdlib only."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import os
import queue
import re
import signal
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, TypeVar

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX
    fcntl = None  # type: ignore[assignment]

GENERATOR_VERSION = 1
# Qwen3 non-thinking recommendation (the CLI defaults); every field is sent so
# neither the server's generation_config.json (thinking defaults) nor vLLM
# defaults can fill a gap.
SAMPLING: dict[str, float] = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "frequency_penalty": 0.0,
    "repetition_penalty": 1.0,
}
CHAT_TEMPLATE_KWARGS: dict[str, bool] = {"enable_thinking": False}
SEED_SCHEME = "int.from_bytes(sha256(f'{seed_base}|{id}|{turn}').digest()[:8], 'big') >> 1"
THINK_TAGS = ("<think>", "</think>")
_SHARD = re.compile(r"^gen_(\d+)_(\d+)\.jsonl$")
_FAST_ID = re.compile(r'^\{"id":("(?:[^"\\]|\\.)*"),"rank":(-?\d+),"status":"(ok|error)"')

T = TypeVar("T")


class ConnectionFailure(Exception):
    """The server was unreachable or dropped the connection; safe to retry with the same seed."""


class HTTPStatusError(Exception):
    """The server answered with a non-200 status; never retried."""

    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}: {body}")
        self.status = status
        self.body = body


class ProtocolError(Exception):
    """The response breaks the data contract; every later row would too, so the run stops."""


class FatalError(Exception):
    """The run cannot continue (retries exhausted, too many errors, contract violation)."""


@dataclass(frozen=True)
class Server:
    host: str
    port: int

    @property
    def label(self) -> str:
        return f"{self.host}:{self.port}"


def parse_servers(value: str) -> list[Server]:
    """Parse ``host:port[,host:port...]`` (an ``http://`` prefix is accepted)."""
    servers: list[Server] = []
    for part in value.split(","):
        item = part.strip().removeprefix("http://").rstrip("/")
        if not item:
            continue
        host, sep, port = item.rpartition(":")
        if not sep or not host or not port.isdigit():
            raise ValueError(f"--servers expects host:port entries, got {part!r}")
        servers.append(Server(host.strip("[]"), int(port)))
    if not servers:
        raise ValueError("--servers is empty")
    if len(set(servers)) != len(servers):
        raise ValueError("--servers lists a server twice")
    return servers


def turn_seed(seed_base: int, conversation_id: str, turn: int) -> int:
    """Return the deterministic, non-negative 63-bit sampling seed of one turn."""
    digest = hashlib.sha256(f"{seed_base}|{conversation_id}|{turn}".encode()).digest()
    return int.from_bytes(digest[:8], "big") >> 1


def common_prefix_length(left: Sequence[int], right: Sequence[int]) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def history_span_start(
    previous_prompt: Sequence[int], next_prompt: Sequence[int], completion: Sequence[int]
) -> int | None:
    """Locate the previous turn's generated ids inside the next prompt, token-exactly.

    The answer must start right after the shared prefix; ``None`` means the template re-tokenized it differently."""
    start = common_prefix_length(previous_prompt, next_prompt)
    if list(next_prompt[start : start + len(completion)]) == list(completion):
        return start
    return None


def http_json(server: Server, method: str, path: str, payload: Any, timeout: float) -> Any:
    """Send one JSON request; connection-level failures become :class:`ConnectionFailure`."""
    connection = http.client.HTTPConnection(server.host, server.port, timeout=timeout)
    try:
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        status = response.status
        data = response.read()
    except (OSError, http.client.HTTPException) as exc:
        raise ConnectionFailure(f"{server.label}{path}: {type(exc).__name__}: {exc}") from exc
    finally:
        connection.close()
    if status != 200:
        raise HTTPStatusError(status, data.decode("utf-8", "replace")[:2000])
    try:
        return json.loads(data)
    except ValueError as exc:
        raise ProtocolError(f"{server.label}{path}: response is not JSON") from exc


def _int_list(value: Any) -> list[int] | None:
    if not isinstance(value, list) or any(isinstance(v, bool) or not isinstance(v, int) for v in value):
        return None
    return list(value)


@dataclass
class ChatResult:
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    text: str
    finish_reason: str | None
    stop_reason: int | str | None
    usage_prompt_tokens: int | None
    usage_completion_tokens: int | None


def parse_chat_response(response: Any) -> ChatResult:
    """Extract ids and text from a chat completion; fail loudly if the ids are missing.

    Reads vLLM's ``prompt_token_ids``/``token_ids`` (``return_token_ids``), with per-choice/message fallbacks."""
    if not isinstance(response, dict):
        raise ProtocolError("chat response is not a JSON object")
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ProtocolError("chat response must carry exactly one choice")
    choice: dict[str, Any] = choices[0]
    raw_message = choice.get("message")
    message: dict[str, Any] = raw_message if isinstance(raw_message, dict) else {}
    for name in ("reasoning_content", "reasoning"):
        if message.get(name):
            raise ProtocolError(
                f"the server returned message.{name}; it was started with a reasoning parser, so content no longer "
                "matches the generated token ids. Restart the generation servers without --reasoning-parser."
            )
    completion = _int_list(choice.get("token_ids"))
    if completion is None:
        completion = _int_list(message.get("token_ids"))
    prompt = _int_list(response.get("prompt_token_ids"))
    if prompt is None:
        prompt = _int_list(choice.get("prompt_token_ids"))
    if not prompt or completion is None:
        raise ProtocolError(
            "the chat response has no prompt_token_ids/token_ids although return_token_ids was requested; "
            "use a vLLM build that supports return_token_ids for chat completions"
        )
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise ProtocolError("message.content is not a string")
    raw_usage = response.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    stop_reason = choice.get("stop_reason")
    if stop_reason is not None and not isinstance(stop_reason, int | str):
        stop_reason = str(stop_reason)
    return ChatResult(
        prompt_token_ids=prompt,
        completion_token_ids=completion,
        text=content or "",
        finish_reason=choice.get("finish_reason"),
        stop_reason=stop_reason,
        usage_prompt_tokens=usage.get("prompt_tokens"),
        usage_completion_tokens=usage.get("completion_tokens"),
    )


def chat_payload(
    model: str,
    messages: list[dict[str, str]],
    seed: int,
    max_tokens: int,
    sampling: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Return the exact chat-completions body of one generation turn (``SAMPLING`` by default)."""
    return {
        "model": model,
        "messages": [dict(message) for message in messages],
        **(SAMPLING if sampling is None else sampling),
        "seed": seed,
        "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
        "return_token_ids": True,
        "max_tokens": max_tokens,
        "n": 1,
        "stream": False,
    }


def tokenize_payload(model: str, messages: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "model": model,
        "messages": [dict(message) for message in messages],
        "add_generation_prompt": True,
        "chat_template_kwargs": dict(CHAT_TEMPLATE_KWARGS),
    }


@dataclass
class Settings:
    served_model_name: str
    max_seq_length: int
    seed_base: int
    timeout: float
    retries: int
    backoff: float
    max_turns: int
    model_revision: str | None
    image_digest: str | None
    sampling: dict[str, float] = field(default_factory=lambda: dict(SAMPLING))
    stop_event: threading.Event = field(default_factory=threading.Event)


def with_retries(call: Callable[[], T], settings: Settings) -> tuple[T, int]:
    """Run ``call``; retry only :class:`ConnectionFailure`, with capped exponential backoff."""
    attempt = 0
    while True:
        attempt += 1
        try:
            return call(), attempt
        except ConnectionFailure as exc:
            if attempt > settings.retries or settings.stop_event.is_set():
                raise FatalError(f"giving up after {attempt} attempts: {exc}") from exc
            settings.stop_event.wait(min(60.0, settings.backoff * 2 ** (attempt - 1)))


def generate_conversation(row: dict[str, Any], server: Server, settings: Settings) -> dict[str, Any]:
    conversation_id = str(row["id"])
    messages: list[dict[str, str]] = []
    turns: list[dict[str, Any]] = []
    end_reason = "completed"
    status = "ok"
    error: str | None = None
    previous: tuple[list[int], list[int]] | None = None
    limit = settings.max_seq_length - 1
    try:
        for index, user_text in enumerate(row["user_turns"]):
            if settings.max_turns and index >= settings.max_turns:
                end_reason = "max_turns"
                break
            messages.append({"role": "user", "content": user_text})
            tokenized, _ = with_retries(
                lambda: http_json(
                    server,
                    "POST",
                    "/tokenize",
                    tokenize_payload(settings.served_model_name, messages),
                    settings.timeout,
                ),
                settings,
            )
            prompt_ids = _int_list(tokenized.get("tokens")) if isinstance(tokenized, dict) else None
            if not prompt_ids:
                raise ProtocolError("/tokenize returned no tokens for a chat request")
            if previous is not None and history_span_start(previous[0], prompt_ids, previous[1]) is None:
                end_reason = "history_mismatch"
                break
            room = limit - len(prompt_ids)
            if room < 1:
                end_reason = "prompt_too_long"
                break
            seed = turn_seed(settings.seed_base, conversation_id, index)
            started = time.monotonic()
            response, attempts = with_retries(
                lambda: http_json(
                    server,
                    "POST",
                    "/v1/chat/completions",
                    chat_payload(settings.served_model_name, messages, seed, room, settings.sampling),  # noqa: B023
                    settings.timeout,
                ),
                settings,
            )
            result = parse_chat_response(response)
            turn: dict[str, Any] = {
                "turn": index,
                "user": user_text,
                "seed": seed,
                "max_tokens": room,
                "prompt_token_ids": result.prompt_token_ids,
                "completion_token_ids": result.completion_token_ids,
                "text": result.text,
                "finish_reason": result.finish_reason,
                "stop_reason": result.stop_reason,
                "prompt_tokens": len(result.prompt_token_ids),
                "completion_tokens": len(result.completion_token_ids),
                "usage_prompt_tokens": result.usage_prompt_tokens,
                "usage_completion_tokens": result.usage_completion_tokens,
                "server": server.label,
                "attempts": attempts,
                "elapsed_s": round(time.monotonic() - started, 3),
            }
            turns.append(turn)
            if result.prompt_token_ids != prompt_ids:
                turn["tokenize_mismatch"] = True
                end_reason = "tokenize_mismatch"
                break
            if result.finish_reason != "stop":
                end_reason = f"finish_reason:{result.finish_reason}"
                break
            if result.stop_reason is not None:
                end_reason = "stop_reason"
                break
            if not result.text.strip():
                end_reason = "empty_answer"
                break
            if any(tag in result.text for tag in THINK_TAGS):
                end_reason = "think_tag"
                break
            messages.append({"role": "assistant", "content": result.text})
            previous = (result.prompt_token_ids, result.completion_token_ids)
    except HTTPStatusError as exc:
        status, end_reason, error = "error", "error", str(exc)
    return {
        "id": conversation_id,
        "rank": int(row["rank"]),
        "status": status,
        "end_reason": end_reason,
        "error": error,
        "source": row.get("source"),
        "dataset": row.get("dataset"),
        "source_revision": row.get("source_revision"),
        "source_row": row.get("source_row"),
        "domain": row.get("domain"),
        "dedup_key": row.get("dedup_key"),
        "num_user_turns": len(row["user_turns"]),
        "served_model_name": settings.served_model_name,
        "model_revision": settings.model_revision,
        "image_digest": settings.image_digest,
        "turns": turns,
    }


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def shard_name(start: int, end: int) -> str:
    return f"gen_{start:09d}_{end:09d}.jsonl"


def list_shards(out_dir: Path) -> list[Path]:
    return sorted(path for path in out_dir.iterdir() if _SHARD.match(path.name))


def _record_key(line: str) -> tuple[str, int, str]:
    match = _FAST_ID.match(line)
    if match:
        return json.loads(match.group(1)), int(match.group(2)), match.group(3)
    record = json.loads(line)
    return str(record["id"]), int(record["rank"]), str(record["status"])


def iter_shard_lines(path: Path) -> Iterator[str]:
    with open(path, encoding="utf-8", newline="\n") as handle:
        for line in handle:
            if line.strip():
                yield line


def repair_shard(path: Path) -> bool:
    """Cut a partial last line left by a crash; return whether the file changed."""
    size = path.stat().st_size
    if size == 0:
        return False
    with open(path, "rb+") as handle:
        handle.seek(size - 1)
        if handle.read(1) == b"\n":
            return False
        cut = 0
        position = size
        while position > 0:
            step = min(1 << 20, position)
            position -= step
            handle.seek(position)
            newline = handle.read(step).rfind(b"\n")
            if newline >= 0:
                cut = position + newline + 1
                break
        handle.truncate(cut)
    return True


def scan_done(out_dir: Path, *, drop_errors: bool) -> tuple[dict[str, str], list[str]]:
    """Return ``{id: status}`` over every shard (repairing partial tails) and repair notes."""
    done: dict[str, str] = {}
    notes: list[str] = []
    for path in list_shards(out_dir):
        if repair_shard(path):
            notes.append(f"cut a partial last line from {path.name}")
        errors = 0
        for number, line in enumerate(iter_shard_lines(path), 1):
            if not line.endswith("}\n"):
                raise FatalError(f"{path}:{number}: truncated record in the middle of a shard; move the file away")
            try:
                conversation_id, _, status = _record_key(line)
            except (ValueError, KeyError) as exc:
                raise FatalError(f"{path}:{number}: unreadable record ({exc}); move the file away") from exc
            if conversation_id in done:
                raise FatalError(f"{path}:{number}: id {conversation_id} appears twice in {out_dir}")
            done[conversation_id] = status
            errors += int(status == "error")
        if drop_errors and errors:
            tmp = path.with_name(f".{path.name}.tmp")
            with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
                for line in iter_shard_lines(path):
                    if _record_key(line)[2] != "error":
                        handle.write(line)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
            notes.append(f"removed {errors} error records from {path.name} for regeneration")
    if drop_errors:
        done = {key: status for key, status in done.items() if status != "error"}
    return done, notes


class ShardWriter:
    """Thread-safe append-only JSONL writer with periodic fsync."""

    def __init__(self, path: Path, *, fsync_every: int = 64) -> None:
        self._handle: IO[str] = open(path, "a", encoding="utf-8", newline="\n")  # noqa: SIM115
        self._lock = threading.Lock()
        self._pending = 0
        self._fsync_every = fsync_every

    def write(self, record: dict[str, Any]) -> bool:
        """Append one record; return ``False`` (record dropped) once the writer is closed."""
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        with self._lock:
            if self._handle.closed:
                return False
            self._handle.write(line)
            self._handle.flush()
            self._pending += 1
            if self._pending >= self._fsync_every:
                os.fsync(self._handle.fileno())
                self._pending = 0
            return True

    def close(self) -> None:
        with self._lock:
            if self._handle.closed:
                return
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()


def sampling_from_args(args: argparse.Namespace) -> dict[str, float]:
    """The sampling fields every request sends, in :data:`SAMPLING` order and types."""
    return {name: getattr(args, name) for name in SAMPLING}


def generation_identity(args: argparse.Namespace, pool_sha256: str) -> dict[str, Any]:
    return {
        "schema": "qsd_onpolicy_generation_v1",
        "generator_version": GENERATOR_VERSION,
        "pool_sha256": pool_sha256,
        "max_seq_length": args.max_seq_length,
        "seed_base": args.seed_base,
        "seed_scheme": SEED_SCHEME,
        "sampling": sampling_from_args(args),
        "chat_template_kwargs": CHAT_TEMPLATE_KWARGS,
        "request": {
            "endpoint": "/v1/chat/completions",
            "return_token_ids": True,
            "n": 1,
            "stream": False,
            "skip_special_tokens": "server default",
            "system_prompt": None,
            "max_tokens": "max_seq_length - 1 - prompt_len (prompt_len from /tokenize)",
        },
        "max_turns": args.max_turns,
        "model_revision": args.model_revision,
        "image_digest": args.image_digest,
    }


def ensure_identity(out_dir: Path, identity: dict[str, Any]) -> str:
    """Write the generation identity once and refuse to resume under a different one."""
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    path = out_dir / "generation_manifest.json"
    if path.exists():
        stored = json.loads(path.read_text(encoding="utf-8"))
        if stored.get("identity") != identity:
            before = stored.get("identity") or {}
            changed = sorted(key for key in set(before) | set(identity) if before.get(key) != identity.get(key))
            raise FatalError(
                f"{out_dir} was generated with different settings ({', '.join(changed)}); "
                "resume with the original arguments or use a new --out-dir"
            )
        return digest
    tmp = path.with_name(".generation_manifest.json.tmp")
    tmp.write_text(
        json.dumps({"identity": identity, "identity_sha256": digest}, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(tmp, path)
    return digest


def load_pool_rows(pool: Path, start: int, end: int, skip: set[str]) -> Iterator[dict[str, Any]]:
    """Yield pool rows with ``start <= rank < end`` that are not in ``skip``, in rank order."""
    with open(pool, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            rank = row.get("rank")
            turns = row.get("user_turns")
            if not isinstance(rank, int) or not isinstance(row.get("id"), str):
                raise FatalError(f"{pool}:{line_number}: pool rows need an integer rank and a string id")
            if not isinstance(turns, list) or not turns or any(not isinstance(t, str) for t in turns):
                raise FatalError(f"{pool}:{line_number}: user_turns must be a non-empty list of strings")
            if rank >= end:
                break
            if rank >= start and row["id"] not in skip:
                yield row


def summarize_shard(path: Path) -> dict[str, Any]:
    """Recompute the counters of one shard from its records (robust across resumes)."""
    conversations: Counter[str] = Counter()
    end_reasons: Counter[str] = Counter()
    finish: Counter[str] = Counter()
    turns = prompt_tokens = completion_tokens = 0
    for line in iter_shard_lines(path):
        record = json.loads(line)
        conversations[record["status"]] += 1
        end_reasons[record["end_reason"]] += 1
        for turn in record["turns"]:
            turns += 1
            finish[str(turn.get("finish_reason"))] += 1
            prompt_tokens += int(turn["prompt_tokens"])
            completion_tokens += int(turn["completion_tokens"])
    return {
        "conversations": dict(sorted(conversations.items())),
        "end_reasons": dict(sorted(end_reasons.items())),
        "turns": turns,
        "finish_reasons": dict(sorted(finish.items())),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
    }


def check_servers(servers: Sequence[Server], settings: Settings) -> list[dict[str, Any]]:
    """Require every server to serve ``--served-model-name`` with room for ``max_seq_length``."""
    reports: list[dict[str, Any]] = []
    for server in servers:
        models, _ = with_retries(lambda: http_json(server, "GET", "/v1/models", None, 30.0), settings)  # noqa: B023
        entries = models.get("data") if isinstance(models, dict) else None
        entry = next(
            (item for item in entries or [] if isinstance(item, dict) and item.get("id") == settings.served_model_name),
            None,
        )
        if entry is None:
            raise FatalError(
                f"{server.label} does not serve {settings.served_model_name!r}; it is not one of our generation servers"
            )
        max_model_len = entry.get("max_model_len")
        if isinstance(max_model_len, int) and max_model_len < settings.max_seq_length:
            raise FatalError(
                f"{server.label} has max_model_len {max_model_len} < --max-seq-length {settings.max_seq_length}"
            )
        reports.append({"server": server.label, "root": entry.get("root"), "max_model_len": max_model_len})
    return reports


@contextlib.contextmanager
def exclusive_lock(out_dir: Path) -> Iterator[None]:
    handle = open(out_dir / ".generate.lock", "w")  # noqa: SIM115
    try:
        if fcntl is not None:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise FatalError(f"another generate_onpolicy.py is writing to {out_dir}") from exc
        yield
    finally:
        handle.close()


@dataclass
class RunState:
    settings: Settings
    max_errors: int
    lock: threading.Lock = field(default_factory=threading.Lock)
    fatal: str | None = None
    ok: int = 0
    errors: int = 0
    turns: int = 0
    completion_tokens: int = 0
    end_reasons: Counter[str] = field(default_factory=Counter)

    def fail(self, message: str) -> None:
        with self.lock:
            if self.fatal is None:
                self.fatal = message
        self.settings.stop_event.set()


def _worker(server: Server, work: queue.Queue[dict[str, Any] | None], writer: ShardWriter, state: RunState) -> None:
    settings = state.settings
    while not settings.stop_event.is_set():
        row = work.get()
        if row is None:
            return
        try:
            record = generate_conversation(row, server, settings)
        except (ProtocolError, FatalError) as exc:
            state.fail(f"{row.get('id')}: {exc}")
            return
        except Exception as exc:  # noqa: BLE001 - surface any bug as a fatal run error
            state.fail(f"{row.get('id')}: unexpected {type(exc).__name__}: {exc}")
            return
        if not writer.write(record):
            return
        with state.lock:
            state.end_reasons[record["end_reason"]] += 1
            state.turns += len(record["turns"])
            state.completion_tokens += sum(int(turn["completion_tokens"]) for turn in record["turns"])
            if record["status"] == "error":
                state.errors += 1
                too_many = state.errors > state.max_errors
            else:
                state.ok += 1
                too_many = False
        if too_many:
            state.fail(f"more than --max-errors={state.max_errors} conversations failed; last: {record['error']}")
            return


def _raise_interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


def run(args: argparse.Namespace) -> int:
    servers = parse_servers(args.servers)
    if args.max_seq_length < 2:
        raise FatalError("--max-seq-length must be at least 2")
    if args.start < 0 or args.end <= args.start:
        raise FatalError("--start/--end must satisfy 0 <= start < end")
    if args.concurrency < 1:
        raise FatalError("--concurrency must be at least 1")
    pool = Path(args.pool)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    settings = Settings(
        served_model_name=args.served_model_name,
        max_seq_length=args.max_seq_length,
        seed_base=args.seed_base,
        timeout=args.request_timeout,
        retries=args.max_connection_retries,
        backoff=args.retry_backoff,
        max_turns=args.max_turns,
        model_revision=args.model_revision,
        image_digest=args.image_digest,
        sampling=sampling_from_args(args),
    )
    with exclusive_lock(out_dir):
        identity_sha256 = ensure_identity(out_dir, generation_identity(args, sha256_file(pool)))
        done, notes = scan_done(out_dir, drop_errors=args.retry_errors)
        for note in notes:
            logger.warning(f"[generate_onpolicy] {note}")
        rows = list(load_pool_rows(pool, args.start, args.end, set(done)))
        shard = out_dir / shard_name(args.start, args.end)
        started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        server_reports = check_servers(servers, settings) if rows else []
        logger.info(
            f"[generate_onpolicy] {len(rows)} conversations to generate in [{args.start}, {args.end}) "
            f"({len(done)} already in {out_dir}) on {len(servers)} servers x {args.concurrency}"
        )
        state = RunState(settings=settings, max_errors=args.max_errors)
        writer = ShardWriter(shard)
        work: queue.Queue[dict[str, Any] | None] = queue.Queue()
        for row in rows:
            work.put(row)
        threads: list[threading.Thread] = []
        for index in range(len(servers) * args.concurrency):
            work.put(None)
            thread = threading.Thread(
                target=_worker, args=(servers[index % len(servers)], work, writer, state), daemon=True
            )
            thread.start()
            threads.append(thread)
        last_report = time.monotonic()
        interrupted = False
        stopping_since: float | None = None
        previous_sigterm = None
        if threading.current_thread() is threading.main_thread():
            # `docker stop` sends SIGTERM: stop like Ctrl-C so the shard is flushed and summarized.
            previous_sigterm = signal.signal(signal.SIGTERM, _raise_interrupt)
        try:
            while any(thread.is_alive() for thread in threads):
                time.sleep(0.2)
                if settings.stop_event.is_set():
                    # In-flight requests cannot be cancelled; give them a grace period, then
                    # leave them to the daemon threads. Unwritten rows are redone on resume.
                    stopping_since = stopping_since or time.monotonic()
                    if time.monotonic() - stopping_since > args.shutdown_grace:
                        break
                if time.monotonic() - last_report >= args.progress_interval:
                    last_report = time.monotonic()
                    logger.info(
                        f"[generate_onpolicy] done {state.ok + state.errors}/{len(rows)} (errors {state.errors}) "
                        f"turns {state.turns} completion_tokens {state.completion_tokens}"
                    )
        except KeyboardInterrupt:
            interrupted = True
            state.fail("interrupted")
        finally:
            writer.close()
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)
        summary = summarize_shard(shard)
        summary_path = shard.with_name(shard.name.replace(".jsonl", ".summary.json"))
        summary_path.write_text(
            json.dumps({"shard": shard.name, "identity_sha256": identity_sha256, **summary}, indent=2, sort_keys=True)
            + "\n",
            encoding="utf-8",
        )
        invocation = {
            "started_at": started_at,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "start": args.start,
            "end": args.end,
            "servers": server_reports,
            "served_model_name": args.served_model_name,
            "concurrency": args.concurrency,
            "requested": len(rows),
            "written_ok": state.ok,
            "written_error": state.errors,
            "end_reasons": dict(sorted(state.end_reasons.items())),
            "fatal": state.fatal,
            "script_sha256": sha256_file(__file__),
        }
        with open(out_dir / "invocations.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(invocation, sort_keys=True) + "\n")
    if state.fatal is not None:
        logger.error(f"{state.fatal}")
        return 130 if interrupted else 1
    logger.info(
        f"[generate_onpolicy] wrote {state.ok} ok + {state.errors} error conversations to {shard} "
        f"(end reasons {dict(sorted(state.end_reasons.items()))})"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pool", required=True, help="pool.jsonl or dev.jsonl from prepare_pool.py")
    parser.add_argument("--start", type=int, required=True, help="first rank (inclusive)")
    parser.add_argument("--end", type=int, required=True, help="last rank (exclusive)")
    parser.add_argument("--servers", required=True, help="host:port,... of the generation servers")
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-seq-length", type=int, required=True, help="training length L; turns stop at L-1")
    parser.add_argument("--seed-base", type=int, required=True)
    parser.add_argument("--concurrency", type=int, required=True, help="conversations in flight per server")
    parser.add_argument("--model-revision", help="target model revision recorded with every row")
    parser.add_argument("--image-digest", help="serving image digest recorded with every row")
    parser.add_argument("--max-turns", type=int, default=0, help="cap on user turns per conversation (0: all)")
    for name, value in SAMPLING.items():
        parser.add_argument(
            f"--{name.replace('_', '-')}",
            dest=name,
            type=type(value),
            default=value,
            help=f"sent on every request (default {value}, Qwen3 non-thinking)",
        )
    parser.add_argument("--request-timeout", type=float, default=3600.0)
    parser.add_argument("--max-connection-retries", type=int, default=10)
    parser.add_argument("--retry-backoff", type=float, default=2.0, help="first retry delay in seconds (doubles)")
    parser.add_argument("--max-errors", type=int, default=20, help="abort after this many failed conversations")
    parser.add_argument("--retry-errors", action="store_true", help="regenerate conversations recorded as errors")
    parser.add_argument("--progress-interval", type=float, default=60.0)
    parser.add_argument("--shutdown-grace", type=float, default=30.0, help="seconds to wait for in-flight rows")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except (FatalError, ValueError, OSError) as exc:
        logger.error(f"{exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
