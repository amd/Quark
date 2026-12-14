# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A scripted OpenAI-compatible server for the agent e2e cases: a TEST FIXTURE, not a model. No
GPU, no weights: it answers an agent the way a model that solves the case's task would, so a case
runs the whole agent loop against an endpoint and has a known score.

- ``--patch <file>`` (swe_bench_scripted): every chat completion is one ``bash`` tool call
  (mini-swe-agent's only tool) that applies the patch in the instance's repository and submits it,
  as mini-swe-agent's ``swebench.yaml`` asks (``echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat
  patch.txt``). With the instance's reference patch, the harness resolves the instance.
- Without it (the Harbor cases), the answers solve ``tests/e2e/harbor_dataset/hello``:
  Terminus-2 (chat completions, no tools; its JSON format) runs ``echo hello > /app/hello.txt`` and
  marks the task complete, every turn (Terminus-2 asks to confirm completion once); mini-swe-agent
  (chat completions with a ``bash`` tool) gets that command as a tool call, then, once a tool
  result is in the conversation, ``echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT``, its way to finish.

``--key`` and ``--model`` make it answer only requests that carry ``Authorization: Bearer <key>``
and name ``<model>`` (401 and 404 otherwise), so a run also proves the agent sent the service's
key and model. Every answer reports token usage, so a harness's token counts are not zero. Each
request is appended, one JSON line, to ``--log``: its path, model, whether the key matched, and
the reply.

Usage: ``python scripted_openai_server.py [--host 0.0.0.0] [--port 0] [--key K] [--model M]
[--patch FILE] [--log requests.jsonl]``; it prints ``port=<n>`` once it listens. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class ScriptedAnswers:
    """What the scripted model says to a chat completions request."""

    SOLUTION = "echo hello > /app/hello.txt"
    SUBMIT = "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
    PATCH_COMMAND = """cd /testbed && cat > /tmp/quark-eval-scripted.patch <<'QUARK_EVAL_PATCH'
{patch}QUARK_EVAL_PATCH
git apply /tmp/quark-eval-scripted.patch && git diff > patch.txt && \
echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt"""

    def __init__(self, patch: str | None) -> None:
        self.patch = patch

    @staticmethod
    def _call(command: str, number: int) -> dict[str, Any]:
        return {
            "id": f"call_{number}",
            "type": "function",
            "function": {"name": "bash", "arguments": json.dumps({"command": command})},
        }

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """The assistant message for a chat completions ``request``."""
        messages = request.get("messages") or []
        if self.patch is not None:  # swe-bench: apply the patch and submit, in one call
            return {
                "role": "assistant",
                "content": "",
                "tool_calls": [self._call(self.PATCH_COMMAND.format(patch=self.patch), 0)],
            }
        if request.get("tools"):  # mini-swe-agent: one bash tool call per turn
            done = any(m.get("role") in ("tool", "assistant") for m in messages)  # it ran the solution
            command = self.SUBMIT if done else self.SOLUTION
            return {
                "role": "assistant",
                "content": f"I will run: {command}",
                "tool_calls": [self._call(command, len(messages))],
            }
        content = {
            "analysis": "The task asks for hello in /app/hello.txt.",
            "plan": "Write it with echo, then finish.",
            "commands": [{"keystrokes": self.SOLUTION + "\n", "duration": 0.5}],
            "task_complete": True,
        }
        return {"role": "assistant", "content": json.dumps(content)}


class ScriptedServer(ThreadingHTTPServer):
    """The HTTP server: the answers, the key and model it requires (if any) and the request log."""

    def __init__(
        self, address: tuple[str, int], answers: ScriptedAnswers, key: str | None, model: str | None, log: Path | None
    ) -> None:
        super().__init__(address, _Handler)
        self.answers, self.key, self.model, self.log = answers, key, model, log
        self.lock = threading.Lock()

    def record(self, entry: dict[str, Any]) -> None:
        if self.log is not None:
            with self.lock, self.log.open("a", encoding="utf-8") as out:
                out.write(json.dumps(entry) + "\n")


class _Handler(BaseHTTPRequestHandler):
    server: ScriptedServer

    def _send(self, status: int, body: dict[str, Any]) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802 (http.server's name)
        if self.path.rstrip("/").endswith("/models"):
            self._send(200, {"object": "list", "data": [{"id": self.server.model or "scripted", "object": "model"}]})
        else:
            self._send(404, {"error": {"message": f"no route {self.path}"}})

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        request = json.loads(self.rfile.read(length) or b"{}")
        server = self.server
        authorized = server.key is None or self.headers.get("Authorization", "") == f"Bearer {server.key}"
        entry: dict[str, Any] = {"path": self.path, "model": request.get("model"), "authorized": authorized}
        if not self.path.rstrip("/").endswith("/chat/completions"):
            server.record(entry)
            self._send(404, {"error": {"message": f"no route {self.path}"}})
            return
        if not authorized:
            server.record(entry)
            self._send(401, {"error": {"message": "missing or wrong API key", "type": "invalid_api_key"}})
            return
        if server.model is not None and request.get("model") != server.model:
            server.record(entry)
            self._send(404, {"error": {"message": f"model {request.get('model')!r} is not served"}})
            return
        message = server.answers.answer(request)
        server.record({**entry, "tools": bool(request.get("tools")), "reply": message})
        prompt_tokens = sum(len(str(m.get("content") or "")) // 4 + 1 for m in request.get("messages") or [])
        self._send(
            200,
            {
                "id": f"chatcmpl-{time.monotonic_ns()}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": request.get("model", "scripted"),
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                    }
                ],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 32, "total_tokens": prompt_tokens + 32},
            },
        )

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 (http.server's name)
        pass  # quiet: the JSON log is the record


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--key", help="answer only requests with this bearer key")
    parser.add_argument("--model", help="answer only requests that name this model")
    parser.add_argument("--patch", type=Path, help="answer with a tool call that applies and submits this patch")
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    answers = ScriptedAnswers(args.patch.read_text(encoding="utf-8") if args.patch else None)
    server = ScriptedServer((args.host, args.port), answers, args.key, args.model, args.log)
    print(f"port={server.server_address[1]}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
