#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""CPU contract tests for the DFlash-family data pipeline (prepare_pool, generate_onpolicy, finalize_parquet).
Optional real-data checks run only when QSD_TEST_OPB_DIR, QSD_TEST_TARGET_DIR or QSD_TEST_TORCHSPEC_DIR is set."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
import random
import socket
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

SCRIPTS = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "experimental"
    / "speculative_decoding"
    / "dflash_family"
    / "common"
    / "scripts"
)
REVISION = "0123456789abcdef0123456789abcdef01234567"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"qsd_dflash_data_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


prepare_pool = _load("prepare_pool")
generate_onpolicy = _load("generate_onpolicy")
finalize_parquet = _load("finalize_parquet")


# ============================================================================ toy tokenizer and template
# A Qwen3-shaped chat template over a character tokenizer: special tokens are atomic, "\n\n" and "ab"
# are merges, and the non-thinking generation prompt ends with an empty think block.
IM_START, IM_END, THINK_OPEN, THINK_CLOSE, END_OF_TEXT = 1, 2, 3, 4, 5
NEWLINE, DOUBLE_NEWLINE, MERGED_AB = 10, 11, 30
ROLE_IDS = {"user": 20, "assistant": 21, "system": 22}
GENERATION_SUFFIX = [IM_START, ROLE_IDS["assistant"], NEWLINE, THINK_OPEN, DOUBLE_NEWLINE, THINK_CLOSE, DOUBLE_NEWLINE]


def toy_encode(text: str) -> list[int]:
    ids: list[int] = []
    index = 0
    while index < len(text):
        if text.startswith("\n\n", index):
            ids.append(DOUBLE_NEWLINE)
            index += 2
        elif text[index] == "\n":
            ids.append(NEWLINE)
            index += 1
        elif text.startswith("ab", index):
            ids.append(MERGED_AB)
            index += 2
        else:
            ids.append(1000 + ord(text[index]))
            index += 1
    return ids


def toy_render(messages: list[dict[str, str]]) -> list[int]:
    ids: list[int] = []
    for message in messages:
        ids += [IM_START, ROLE_IDS[message["role"]], NEWLINE, *toy_encode(message["content"]), IM_END, NEWLINE]
    return ids + GENERATION_SUFFIX


class ToyHFTokenizer:
    """Stands in for ``AutoTokenizer`` in the parity check."""

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> list[int]:
        assert kwargs["add_generation_prompt"] is True and kwargs["enable_thinking"] is False
        return toy_render(messages)


@pytest.fixture
def toy_tokenizer_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "toy_tokenizer"
    directory.mkdir()
    added = {
        str(IM_START): {"content": "<|im_start|>", "special": True},
        str(IM_END): {"content": "<|im_end|>", "special": True},
        str(THINK_OPEN): {"content": "<think>", "special": False},
        str(THINK_CLOSE): {"content": "</think>", "special": False},
        str(END_OF_TEXT): {"content": "<|endoftext|>", "special": True},
    }
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>", "added_tokens_decoder": added}), encoding="utf-8"
    )
    return directory


def toy_info() -> Any:
    return finalize_parquet.TokenizerInfo(IM_END, THINK_OPEN, THINK_CLOSE, {})


# ============================================================================ fake vLLM server


@dataclass
class FakeModel:
    """How the fake target renders prompts and tokenizes the answers it 'samples'."""

    render: Callable[[list[dict[str, str]]], list[int]] = toy_render
    encode: Callable[[str], list[int]] = toy_encode
    eos: int = IM_END
    end_of_text: int = END_OF_TEXT

    def answer(self, user: str, turn: int, seed: int, max_tokens: int) -> tuple[str, list[int], str, int | None]:
        """Deterministic answer, steered by markers in the user turn."""
        if "[[LENGTH]]" in user:
            return "x" * max_tokens, self.encode("x") * max_tokens, "length", None
        if "[[EMPTY]]" in user:
            return "", [self.eos], "stop", None
        if "[[THINK]]" in user:
            text = "<think>plan</think> done"
            return text, self.encode(text) + [self.eos], "stop", None
        if "[[NONCANON]]" in user:
            # Sampled one character at a time: valid ids, but not how the template re-tokenizes the text.
            text = "Hello there, absolutely fine and more words to pass the loss floor"
            return text, [token for char in text for token in self.encode(char)] + [self.eos], "stop", None
        if "[[SHORT]]" in user:
            return "ok.", self.encode("ok.") + [self.eos], "stop", None
        text = f"Answer {turn} seed {seed % 100000}: " + " ".join(["word"] * (8 + seed % 5))
        ids = self.encode(text)
        stop: int | None = None
        if "[[ENDOFTEXT]]" in user:
            ids, stop = ids + [self.end_of_text], self.end_of_text
        elif "[[NOEOS]]" not in user:
            ids = ids + [self.eos]
        if len(ids) > max_tokens:
            return text[:max_tokens], ids[:max_tokens], "length", None
        return text, ids, "stop", stop


class FakeVLLM:
    """A minimal OpenAI-compatible server: /v1/models, /tokenize and /v1/chat/completions."""

    def __init__(
        self, served_name: str = "qsd-test-gen0", max_model_len: int = 16384, model: FakeModel | None = None
    ) -> None:
        self.served_name = served_name
        self.max_model_len = max_model_len
        self.model = model or FakeModel()
        self.requests: list[tuple[str, dict[str, Any]]] = []
        self.dropped: set[int] = set()
        self.lock = threading.Lock()
        self.port = 0

    def chat_requests(self) -> list[dict[str, Any]]:
        with self.lock:
            return [payload for path, payload in self.requests if path == "/v1/chat/completions"]

    def handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args: Any) -> None:
                pass

            def _send(self, status: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                if self.path == "/v1/models":
                    entry = {"id": fake.served_name, "root": "/models/toy", "max_model_len": fake.max_model_len}
                    self._send(200, {"object": "list", "data": [entry]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                with fake.lock:
                    fake.requests.append((self.path, payload))
                if payload.get("model") != fake.served_name:
                    self._send(404, {"error": "unknown model"})
                    return
                messages = payload["messages"]
                if self.path == "/tokenize":
                    ids = fake.model.render(messages)
                    self._send(200, {"count": len(ids), "max_model_len": fake.max_model_len, "tokens": ids})
                    return
                user = messages[-1]["content"]
                seed = payload["seed"]
                if "[[DROP]]" in user:
                    with fake.lock:
                        first = seed not in fake.dropped
                        fake.dropped.add(seed)
                    if first:
                        self.close_connection = True
                        return
                if "[[HTTP400]]" in user:
                    self._send(400, {"error": "bad request"})
                    return
                turn = sum(1 for message in messages if message["role"] == "user") - 1
                text, ids, finish, stop = fake.model.answer(user, turn, seed, payload["max_tokens"])
                prompt = fake.model.render(messages)
                choice: dict[str, Any] = {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": finish,
                    "stop_reason": stop,
                    "token_ids": ids,
                }
                body: dict[str, Any] = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": fake.served_name,
                    "choices": [choice],
                    "prompt_token_ids": prompt,
                    "usage": {"prompt_tokens": len(prompt), "completion_tokens": len(ids)},
                }
                if "[[REASONING]]" in user:
                    choice["message"]["reasoning_content"] = "hidden"
                if "[[NOIDS]]" in user:
                    del choice["token_ids"]
                    del body["prompt_token_ids"]
                self._send(200, body)

        return Handler


@contextlib.contextmanager
def serve(fake: FakeVLLM) -> Iterator[FakeVLLM]:
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    fake.port = server.server_address[1]
    try:
        yield fake
    finally:
        server.shutdown()
        server.server_close()


@pytest.fixture
def fake_vllm() -> Iterator[FakeVLLM]:
    with serve(FakeVLLM()) as fake:
        yield fake


def _pool_rows(turn_lists: list[list[str]], *, prefix: str = "src") -> list[dict[str, Any]]:
    rows = []
    for rank, turns in enumerate(turn_lists):
        rows.append(
            {
                "id": f"{prefix}:{rank}",
                "rank": rank,
                "source": f"{prefix}_{'ab'[rank % 2]}",
                "dataset": "test/fake",
                "source_revision": REVISION,
                "source_row": rank,
                "domain": "chat" if rank % 2 else "math",
                "dedup_key": hashlib.sha256(f"{prefix}|{rank}".encode()).hexdigest(),
                "user_turns": turns,
            }
        )
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def _generate(fake: FakeVLLM, pool: Path, out_dir: Path, *, start: int = 0, end: int = 1000, **extra: Any) -> int:
    argv = [
        "--pool",
        str(pool),
        "--start",
        str(start),
        "--end",
        str(end),
        "--servers",
        f"127.0.0.1:{fake.port}",
        "--served-model-name",
        fake.served_name,
        "--out-dir",
        str(out_dir),
        "--max-seq-length",
        str(extra.pop("max_seq_length", 400)),
        "--seed-base",
        str(extra.pop("seed_base", 11)),
        "--concurrency",
        str(extra.pop("concurrency", 2)),
        "--retry-backoff",
        "0.01",
        "--progress-interval",
        "1000",
        "--shutdown-grace",
        "5",
        "--model-revision",
        "toyrev",
        "--image-digest",
        "sha256:toy",
    ]
    for key, value in extra.items():
        flag = "--" + key.replace("_", "-")
        argv += [flag] if value is True else [flag, str(value)]
    return int(generate_onpolicy.main(argv))


def _records(out_dir: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(out_dir.glob("gen_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            assert record["id"] not in records
            records[record["id"]] = record
    return records


# ============================================================================ generate_onpolicy


def test_turn_seed_is_deterministic_distinct_and_63_bit() -> None:
    seeds = {generate_onpolicy.turn_seed(7, f"row:{row}", turn) for row in range(50) for turn in range(4)}
    assert len(seeds) == 200
    assert all(0 <= seed < 2**63 for seed in seeds)
    assert generate_onpolicy.turn_seed(7, "row:1", 0) == generate_onpolicy.turn_seed(7, "row:1", 0)
    assert generate_onpolicy.turn_seed(7, "row:1", 0) != generate_onpolicy.turn_seed(8, "row:1", 0)


def test_generation_regenerates_every_turn_with_its_own_history(tmp_path: Path, fake_vllm: FakeVLLM) -> None:
    pool = _write_jsonl(tmp_path / "pool.jsonl", _pool_rows([["Q1 first", "Q2 second", "Q3 third"]]))
    assert _generate(fake_vllm, pool, tmp_path / "gen") == 0

    record = _records(tmp_path / "gen")["src:0"]
    assert record["status"] == "ok" and record["end_reason"] == "completed"
    assert [turn["user"] for turn in record["turns"]] == ["Q1 first", "Q2 second", "Q3 third"]
    chats = fake_vllm.chat_requests()
    assert len(chats) == 3
    # Every later request carries the previously generated answers, never dataset text.
    assert chats[2]["messages"] == [
        {"role": "user", "content": "Q1 first"},
        {"role": "assistant", "content": record["turns"][0]["text"]},
        {"role": "user", "content": "Q2 second"},
        {"role": "assistant", "content": record["turns"][1]["text"]},
        {"role": "user", "content": "Q3 third"},
    ]
    for turn, request in zip(record["turns"], chats, strict=True):
        assert request["seed"] == turn["seed"] == generate_onpolicy.turn_seed(11, "src:0", turn["turn"])
        assert request["max_tokens"] == 400 - 1 - len(turn["prompt_token_ids"]) == turn["max_tokens"]
        assert turn["prompt_token_ids"] == toy_render(request["messages"])
        assert turn["finish_reason"] == "stop" and turn["completion_token_ids"][-1] == IM_END
    assert record["model_revision"] == "toyrev" and record["image_digest"] == "sha256:toy"


def test_chat_request_body_is_the_exact_sampling_contract(tmp_path: Path, fake_vllm: FakeVLLM) -> None:
    pool = _write_jsonl(tmp_path / "pool.jsonl", _pool_rows([["hello"]]))
    assert _generate(fake_vllm, pool, tmp_path / "gen") == 0
    (request,) = fake_vllm.chat_requests()
    seed, max_tokens = request.pop("seed"), request.pop("max_tokens")
    assert request == {
        "model": "qsd-test-gen0",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "return_token_ids": True,
        "n": 1,
        "stream": False,
    }
    assert isinstance(seed, int) and max_tokens == 400 - 1 - len(toy_render([{"role": "user", "content": "hello"}]))
    tokenize = [payload for path, payload in fake_vllm.requests if path == "/tokenize"]
    assert tokenize == [
        {
            "model": "qsd-test-gen0",
            "messages": [{"role": "user", "content": "hello"}],
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ]


@pytest.mark.parametrize(
    ("turns", "end_reason", "generated"),
    [
        (["[[LENGTH]] q", "never"], "finish_reason:length", 1),
        (["ok", "[[EMPTY]] q", "never"], "empty_answer", 2),
        (["[[THINK]] q", "never"], "think_tag", 1),
        (["[[ENDOFTEXT]] q", "never"], "stop_reason", 1),
        (["[[NONCANON]] q", "next"], "history_mismatch", 1),
        (["y" * 500], "prompt_too_long", 0),
    ],
)
def test_conversations_stop_at_the_first_unusable_turn(
    tmp_path: Path, fake_vllm: FakeVLLM, turns: list[str], end_reason: str, generated: int
) -> None:
    pool = _write_jsonl(tmp_path / "pool.jsonl", _pool_rows([turns]))
    assert _generate(fake_vllm, pool, tmp_path / "gen") == 0
    record = _records(tmp_path / "gen")["src:0"]
    assert record["end_reason"] == end_reason
    assert len(record["turns"]) == generated
    assert len(fake_vllm.chat_requests()) == generated


def test_recipe_sampling_overrides_reach_every_request_and_the_identity(tmp_path: Path, fake_vllm: FakeVLLM) -> None:
    pool = _write_jsonl(tmp_path / "pool.jsonl", _pool_rows([["hello"]]))
    assert _generate(fake_vllm, pool, tmp_path / "gen", presence_penalty=1.5) == 0
    (request,) = fake_vllm.chat_requests()
    assert (request["presence_penalty"], request["temperature"], request["top_k"]) == (1.5, 0.7, 20)
    identity = json.loads((tmp_path / "gen" / "generation_manifest.json").read_text(encoding="utf-8"))["identity"]
    assert identity["sampling"] == {**generate_onpolicy.SAMPLING, "presence_penalty": 1.5}
    # Other sampling is another identity: the directory refuses to mix them.
    assert _generate(fake_vllm, pool, tmp_path / "gen") != 0


def test_connection_failures_are_retried_with_the_same_seed(tmp_path: Path, fake_vllm: FakeVLLM) -> None:
    pool = _write_jsonl(tmp_path / "pool.jsonl", _pool_rows([["[[DROP]] q"]]))
    assert _generate(fake_vllm, pool, tmp_path / "gen") == 0
    record = _records(tmp_path / "gen")["src:0"]
    assert record["status"] == "ok" and record["turns"][0]["attempts"] == 2
    seeds = [request["seed"] for request in fake_vllm.chat_requests()]
    assert len(seeds) == 2 and seeds[0] == seeds[1] == record["turns"][0]["seed"]


def test_http_errors_are_recorded_and_never_retried(tmp_path: Path, fake_vllm: FakeVLLM) -> None:
    pool = _write_jsonl(tmp_path / "pool.jsonl", _pool_rows([["fine", "[[HTTP400]] q"], ["other"]]))
    assert _generate(fake_vllm, pool, tmp_path / "gen") == 0
    records = _records(tmp_path / "gen")
    assert records["src:0"]["status"] == "error" and "HTTP 400" in records["src:0"]["error"]
    assert len(records["src:0"]["turns"]) == 1  # the turn before the error is kept
    assert records["src:1"]["status"] == "ok"
    assert sum("[[HTTP400]]" in r["messages"][-1]["content"] for r in fake_vllm.chat_requests()) == 1

    # More failures than --max-errors abort the run.
    many = _write_jsonl(tmp_path / "many.jsonl", _pool_rows([["[[HTTP400]] a"], ["[[HTTP400]] b"], ["[[HTTP400]] c"]]))
    assert _generate(fake_vllm, many, tmp_path / "gen_many", max_errors=1, concurrency=1) == 1


@pytest.mark.parametrize("marker", ["[[NOIDS]]", "[[REASONING]]"])
def test_contract_violations_abort_the_run(
    tmp_path: Path, fake_vllm: FakeVLLM, marker: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(generate_onpolicy.logger.logger, "handlers", [caplog.handler])
    pool = _write_jsonl(tmp_path / "pool.jsonl", _pool_rows([[f"{marker} q"]]))
    assert _generate(fake_vllm, pool, tmp_path / "gen") == 1
    assert "return_token_ids" in caplog.text if marker == "[[NOIDS]]" else True
    assert _records(tmp_path / "gen") == {}


def test_generation_resumes_by_id_repairs_a_torn_tail_and_pins_its_identity(
    tmp_path: Path, fake_vllm: FakeVLLM
) -> None:
    pool = _write_jsonl(tmp_path / "pool.jsonl", _pool_rows([[f"q{index}"] for index in range(6)]))
    out_dir = tmp_path / "gen"
    assert _generate(fake_vllm, pool, out_dir, start=0, end=3) == 0
    shard = out_dir / "gen_000000000_000000003.jsonl"
    first = _records(out_dir)
    assert sorted(first) == ["src:0", "src:1", "src:2"]
    with open(shard, "a", encoding="utf-8") as handle:
        handle.write('{"id":"src:9","rank":9,"status":"ok","tur')  # crash mid-write
    before = len(fake_vllm.chat_requests())

    assert _generate(fake_vllm, pool, out_dir, start=0, end=6) == 0
    records = _records(out_dir)
    assert sorted(records) == [f"src:{index}" for index in range(6)]
    assert {key: records[key] for key in first} == first  # finished rows are never regenerated
    assert len(fake_vllm.chat_requests()) - before == 3
    assert shard.read_text(encoding="utf-8").endswith("}\n")

    # Same output directory, different sampling identity: refused.
    assert _generate(fake_vllm, pool, out_dir, start=0, end=6, seed_base=12) == 1


def test_retry_errors_regenerates_only_error_records(tmp_path: Path, fake_vllm: FakeVLLM) -> None:
    pool = _write_jsonl(tmp_path / "pool.jsonl", _pool_rows([["[[HTTP400]] q"], ["fine"]]))
    out_dir = tmp_path / "gen"
    assert _generate(fake_vllm, pool, out_dir) == 0
    assert _records(out_dir)["src:0"]["status"] == "error"
    before = len(fake_vllm.chat_requests())
    assert _generate(fake_vllm, pool, out_dir, retry_errors=True) == 0
    records = _records(out_dir)
    assert len(records) == 2 and records["src:0"]["status"] == "error"
    assert len(fake_vllm.chat_requests()) - before == 1


def test_generation_refuses_a_server_that_does_not_serve_our_model(tmp_path: Path, fake_vllm: FakeVLLM) -> None:
    pool = _write_jsonl(tmp_path / "pool.jsonl", _pool_rows([["q"]]))
    fake_vllm.served_name = "someone-elses-model"
    rc = generate_onpolicy.main(
        [
            "--pool",
            str(pool),
            "--start",
            "0",
            "--end",
            "1",
            "--servers",
            f"127.0.0.1:{fake_vllm.port}",
            "--served-model-name",
            "qsd-test-gen0",
            "--out-dir",
            str(tmp_path / "gen"),
            "--max-seq-length",
            "400",
            "--seed-base",
            "1",
            "--concurrency",
            "1",
        ]
    )
    assert rc == 1
    assert fake_vllm.chat_requests() == []


def test_an_unreachable_server_fails_the_run_after_its_retries(tmp_path: Path) -> None:
    pool = _write_jsonl(tmp_path / "pool.jsonl", _pool_rows([["q"]]))
    with socket.socket() as probe:  # a port nobody listens on
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    fake = FakeVLLM()
    fake.port = port
    assert _generate(fake, pool, tmp_path / "gen", max_connection_retries=2) == 1
    assert _records(tmp_path / "gen") == {}


def test_history_span_start_finds_the_previous_answer() -> None:
    first = toy_render([{"role": "user", "content": "hi"}])
    answer = toy_encode("yo ab") + [IM_END]
    second = toy_render(
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo ab"},
            {"role": "user", "content": "more"},
        ]
    )
    start = generate_onpolicy.history_span_start(first, second, answer)
    assert start == len(first) - 4  # right after "<|im_start|>assistant\n"
    assert second[start : start + len(answer)] == answer
    non_canonical = [1000 + ord(char) for char in "yo ab"] + [IM_END]
    assert generate_onpolicy.history_span_start(first, second, non_canonical) is None


# ============================================================================ finalize_parquet: rows


def _turn(messages: list[dict[str, str]], text: str, ids: list[int] | None = None, **extra: Any) -> dict[str, Any]:
    completion = toy_encode(text) + [IM_END] if ids is None else ids
    turn: dict[str, Any] = {
        "turn": sum(1 for message in messages if message["role"] == "user") - 1,
        "user": messages[-1]["content"],
        "prompt_token_ids": toy_render(messages),
        "completion_token_ids": completion,
        "text": text,
        "finish_reason": "stop",
        "stop_reason": None,
    }
    turn.update(extra)
    return turn


def _record(
    users: list[str], answers: list[str], *, ids: dict[int, list[int]] | None = None, **turn_extra: Any
) -> dict:
    messages: list[dict[str, str]] = []
    turns = []
    for index, (user, answer) in enumerate(zip(users, answers, strict=True)):
        messages.append({"role": "user", "content": user})
        extra = turn_extra.get(str(index), {})
        turns.append(_turn(list(messages), answer, (ids or {}).get(index), **extra))
        messages.append({"role": "assistant", "content": answer})
    return {
        "id": "row:0",
        "rank": 0,
        "status": "ok",
        "end_reason": "completed",
        "source": "s",
        "domain": "chat",
        "dedup_key": "k",
        "num_user_turns": len(users),
        "turns": turns,
    }


LONG = "the quick brown fox jumps over the lazy dog " * 2


def _build(record: dict[str, Any], max_seq_length: int = 1000, min_loss_tokens: int = 4) -> Any:
    return finalize_parquet.build_row(
        record, max_seq_length=max_seq_length, min_loss_tokens=min_loss_tokens, tokenizer=toy_info()
    )


def test_single_turn_row_is_served_prompt_plus_generated_ids() -> None:
    record = _record(["hello"], [LONG])
    result = _build(record)
    turn = record["turns"][0]
    row = result.row
    assert row["input_ids"] == turn["prompt_token_ids"] + turn["completion_token_ids"]
    assert row["loss_mask"] == [0] * len(turn["prompt_token_ids"]) + [1] * len(turn["completion_token_ids"])
    assert row["input_ids"][-1] == IM_END and row["loss_mask"][-1] == 1  # EOS is supervised
    assert row["seq_len"] == len(row["input_ids"]) and row["loss_tokens"] == sum(row["loss_mask"])
    assert row["num_turns"] == 1 and result.truncation is None


def test_multi_turn_row_supervises_every_generated_span_token_exactly() -> None:
    users = ["first question", "second question", "third"]
    answers = [LONG + "one", LONG + "two", LONG + "three"]
    record = _record(users, answers)
    row = _build(record).row
    ids, mask = row["input_ids"], row["loss_mask"]
    assert row["num_turns"] == 3
    expected = [toy_encode(answer) + [IM_END] for answer in answers]
    supervised: list[list[int]] = []
    current: list[int] = []
    for token, flag in zip(ids, mask, strict=True):
        if flag:
            current.append(token)
        elif current:
            supervised.append(current)
            current = []
    supervised.append(current)
    assert supervised == expected
    # Headers, the trailing newline after <|im_end|> and the final think block stay unsupervised.
    for position, token in enumerate(ids):
        if token in (IM_START, ROLE_IDS["assistant"], ROLE_IDS["user"], THINK_OPEN, THINK_CLOSE):
            assert mask[position] == 0
    assert ids[: len(record["turns"][2]["prompt_token_ids"])] == record["turns"][2]["prompt_token_ids"]


def test_missing_eos_is_appended_and_supervised() -> None:
    record = _record(["q1", "q2"], [LONG, LONG + "x"], ids={0: toy_encode(LONG), 1: toy_encode(LONG + "x")})
    result = _build(record)
    assert result.eos_appended == 2
    assert result.row["input_ids"][-1] == IM_END and result.row["num_turns"] == 2
    assert result.row["loss_tokens"] == 2 * (len(toy_encode(LONG)) + 1) + 1


def test_non_eos_stop_token_is_kept_and_ends_the_row() -> None:
    record = _record(
        ["q1", "q2"],
        [LONG, LONG],
        ids={0: toy_encode(LONG) + [END_OF_TEXT]},
        **{"0": {"stop_reason": END_OF_TEXT}},
    )
    result = _build(record)
    # The next prompt re-renders the answer with <|im_end|>, so only the first turn is consistent.
    assert result.row["num_turns"] == 1 and result.truncation == "span_mismatch"
    assert result.row["input_ids"][-1] == END_OF_TEXT and result.non_eos_stop == 1


def test_retokenized_history_truncates_at_the_last_consistent_turn() -> None:
    noncanonical = [1000 + ord(char) for char in "ab " + LONG] + [IM_END]
    record = _record(["q1", "q2", "q3"], ["ab " + LONG, LONG, LONG], ids={0: noncanonical})
    result = _build(record)
    assert result.truncation == "span_mismatch"
    assert result.row["num_turns"] == 1
    assert result.row["input_ids"] == record["turns"][0]["prompt_token_ids"] + noncanonical


def test_rows_are_truncated_at_turn_boundaries_to_fit_max_seq_length() -> None:
    record = _record(["q1", "q2"], [LONG, LONG])
    full = len(record["turns"][1]["prompt_token_ids"]) + len(record["turns"][1]["completion_token_ids"])
    first = len(record["turns"][0]["prompt_token_ids"]) + len(record["turns"][0]["completion_token_ids"])
    assert _build(record, max_seq_length=full + 1).row["num_turns"] == 2  # exactly L-1 fits
    shorter = _build(record, max_seq_length=full)
    assert shorter.row["num_turns"] == 1 and shorter.truncation == "max_seq_length"
    assert shorter.row["seq_len"] == first <= full - 1
    too_long = _build(record, max_seq_length=first)
    assert too_long.row is None and too_long.drop_reason == "too_long"


@pytest.mark.parametrize(
    ("turn_extra", "answers", "drop", "kept"),
    [
        ({"0": {"finish_reason": "length"}}, [LONG, LONG], "no_usable_turn", None),
        ({"1": {"finish_reason": "length"}}, [LONG, LONG], None, 1),
        ({}, [LONG, "   "], None, 1),
        ({}, [LONG, "x <think>y</think>"], None, 1),
        ({"0": {"stop_reason": "###"}}, [LONG, LONG], "no_usable_turn", None),
    ],
)
def test_unusable_turns_drop_themselves_and_every_later_turn(
    turn_extra: dict[str, Any], answers: list[str], drop: str | None, kept: int | None
) -> None:
    result = _build(_record(["q1", "q2"], answers, **turn_extra))
    assert result.drop_reason == drop
    if kept is not None:
        assert result.row["num_turns"] == kept and result.turn_stop is not None


def test_rows_below_min_loss_tokens_are_dropped() -> None:
    result = _build(_record(["q"], ["tiny"]), min_loss_tokens=32)
    assert result.row is None and result.drop_reason == "min_loss_tokens"


def test_a_thinking_mode_prompt_breaks_the_contract() -> None:
    record = _record(["q"], [LONG])
    record["turns"][0]["prompt_token_ids"] = record["turns"][0]["prompt_token_ids"][:-4]
    with pytest.raises(finalize_parquet.ContractError, match="enable_thinking=false"):
        _build(record)


def test_parity_check_compares_every_prompt_with_the_hf_template() -> None:
    record = _record(["q1", "q2"], [LONG, LONG])
    views = _build(record).views
    sample = finalize_parquet.ParitySample("row:0", views)
    report = finalize_parquet.run_parity_check("unused", [sample], load=lambda _: ToyHFTokenizer())
    assert report["status"] == "passed" and report["checked_prompts"] == 2
    views[1].prompt = views[1].prompt[:-1] + [999]
    report = finalize_parquet.run_parity_check("unused", [sample], load=lambda _: ToyHFTokenizer())
    assert report["status"] == "failed" and report["mismatches"][0]["turn"] == 1


def test_tokenizer_info_is_read_from_the_tokenizer_files(toy_tokenizer_dir: Path) -> None:
    info = finalize_parquet.load_tokenizer_info(toy_tokenizer_dir)
    assert (info.eos_id, info.think_open, info.think_close) == (IM_END, THINK_OPEN, THINK_CLOSE)
    assert set(info.files) == {"tokenizer_config.json"}


# ============================================================================ finalize_parquet: end to end


def _e2e_pool(tmp_path: Path) -> tuple[Path, Path]:
    turn_lists: list[list[str]] = []
    for index in range(24):
        if index == 3:
            turn_lists.append(["[[LENGTH]] long"])
        elif index == 5:
            turn_lists.append([f"multi {index}", "follow up", "[[EMPTY]] last"])
        elif index == 7:
            turn_lists.append(["[[SHORT]] tiny"])
        elif index == 9:
            turn_lists.append(["[[NONCANON]] start", "second"])
        else:
            turn_lists.append([f"question {index} " + "pad " * (index % 4)] + (["and then?"] if index % 3 == 0 else []))
    pool = _write_jsonl(tmp_path / "data" / "pool.jsonl", _pool_rows(turn_lists))
    dev = _write_jsonl(
        tmp_path / "data" / "dev.jsonl", _pool_rows([[f"dev question {index}"] for index in range(5)], prefix="dev")
    )
    return pool, dev


def _finalize(tmp_path: Path, tokenizer_dir: Path, out: str, **extra: Any) -> tuple[int, dict[str, Any]]:
    argv = [
        "--gen-dir",
        str(tmp_path / "gen"),
        "--pool",
        str(tmp_path / "data" / "pool.jsonl"),
        "--dev-gen-dir",
        str(tmp_path / "gen_dev"),
        "--prefix-sizes",
        "5,10,1000",
        "--max-seq-length",
        "400",
        "--min-loss-tokens",
        "20",
        "--tokenizer",
        str(tokenizer_dir),
        "--out-dir",
        str(tmp_path / out),
        "--parity-samples",
        "0",
    ]
    for key, value in extra.items():
        flag = "--" + key.replace("_", "-")
        argv += [flag] if value is True else [flag, str(value)]
    rc = finalize_parquet.main(argv)
    manifest_path = tmp_path / out / "data_manifest.json"
    return rc, json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}


def test_finalize_writes_nested_prefixes_dev_and_manifest(
    tmp_path: Path, fake_vllm: FakeVLLM, toy_tokenizer_dir: Path
) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    pool, dev = _e2e_pool(tmp_path)
    assert _generate(fake_vllm, pool, tmp_path / "gen") == 0
    assert _generate(fake_vllm, dev, tmp_path / "gen_dev") == 0

    rc, manifest = _finalize(tmp_path, toy_tokenizer_dir, "final")
    assert rc == 0
    out = tmp_path / "final"
    prefixes = manifest["prefixes"]
    assert prefixes["5"]["status"] == prefixes["10"]["status"] == "written"
    assert prefixes["1000"]["status"] == "unavailable"
    p5 = pq.read_table(out / prefixes["5"]["file"]).to_pylist()
    p10 = pq.read_table(out / prefixes["10"]["file"]).to_pylist()
    assert p10[:5] == p5 and len(p10) == 10
    assert pq.read_table(out / prefixes["10"]["file"]).schema.names == list(finalize_parquet.COLUMNS)
    ranks = [int(row["data_id"].split(":")[1]) for row in p10]
    assert ranks == sorted(ranks)
    # Rank 3 (length-capped) and rank 7 (below the loss floor) are dropped, not skipped over silently.
    assert "src:3" not in {row["data_id"] for row in p10} and "src:7" not in {row["data_id"] for row in p10}
    assert manifest["train"]["drop_reasons"] == {"min_loss_tokens": 1, "no_usable_turn": 1}
    assert manifest["train"]["truncation_reasons"].get("span_mismatch") is None  # the generator stopped early
    for row in p10:
        assert len(row["input_ids"]) == row["seq_len"] == len(row["loss_mask"]) <= 399
        assert sum(row["loss_mask"]) == row["loss_tokens"] >= 20
        assert row["input_ids"][-1] == IM_END and row["loss_mask"][-1] == 1
    multi = next(row for row in p10 if row["data_id"] == "src:5")
    assert multi["num_turns"] == 2  # the empty third answer and nothing after it is dropped
    dev_rows = pq.read_table(out / manifest["dev_file"]["file"]).to_pylist()
    assert {row["data_id"] for row in dev_rows} == {f"dev:{index}" for index in range(5)}
    for name in [prefixes["5"]["file"], prefixes["10"]["file"], manifest["dev_file"]["file"]]:
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() in {
            prefixes["5"].get("sha256"),
            prefixes["10"].get("sha256"),
            manifest["dev_file"]["sha256"],
        }
    assert manifest["frontier"]["contiguous_generated_ranks"] == 24
    assert manifest["parity_check"]["status"] == "skipped"
    assert manifest["settings"]["max_row_tokens"] == 399

    # Deterministic and content-addressed: a second run produces the same names.
    rc, again = _finalize(tmp_path, toy_tokenizer_dir, "final_again")
    assert rc == 0 and again["prefixes"]["10"]["file"] == prefixes["10"]["file"]
    assert again["dev_file"]["content_sha256"] == manifest["dev_file"]["content_sha256"]

    # A required prefix that is not available fails the step.
    rc, _ = _finalize(tmp_path, toy_tokenizer_dir, "final_req", require_prefix=1000)
    assert rc == 1


def test_finalize_prefixes_stop_at_the_first_generation_gap(
    tmp_path: Path, fake_vllm: FakeVLLM, toy_tokenizer_dir: Path
) -> None:
    pytest.importorskip("pyarrow")
    pool, dev = _e2e_pool(tmp_path)
    assert _generate(fake_vllm, pool, tmp_path / "gen", start=0, end=6) == 0
    assert _generate(fake_vllm, pool, tmp_path / "gen", start=8, end=24) == 0
    assert _generate(fake_vllm, dev, tmp_path / "gen_dev") == 0
    rc, manifest = _finalize(tmp_path, toy_tokenizer_dir, "final")
    assert rc == 0
    assert manifest["frontier"] == {
        "contiguous_generated_ranks": 6,
        "records_beyond_frontier": 16,
        "missing_dev_generations": 0,
    }
    assert manifest["prefixes"]["5"]["status"] == "written"
    assert manifest["prefixes"]["10"]["status"] == "unavailable"
    # Filling the gap later reproduces the same p5 content.
    assert _generate(fake_vllm, pool, tmp_path / "gen", start=6, end=8) == 0
    rc, full = _finalize(tmp_path, toy_tokenizer_dir, "final_full")
    assert rc == 0 and full["prefixes"]["5"]["content_sha256"] == manifest["prefixes"]["5"]["content_sha256"]
    assert full["prefixes"]["10"]["status"] == "written"


def test_finalize_whole_pool_is_written_once_every_rank_is_generated(
    tmp_path: Path, fake_vllm: FakeVLLM, toy_tokenizer_dir: Path
) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    pool, dev = _e2e_pool(tmp_path)
    assert _generate(fake_vllm, pool, tmp_path / "gen", start=0, end=20) == 0
    assert _generate(fake_vllm, dev, tmp_path / "gen_dev") == 0
    rc, partial = _finalize(tmp_path, toy_tokenizer_dir, "partial", whole_pool=True)
    assert rc == 0 and partial["whole_pool"]["status"] == "unavailable"
    assert partial["whole_pool"]["contiguous_generated_ranks"] == 20

    assert _generate(fake_vllm, pool, tmp_path / "gen", start=20, end=24) == 0
    rc, full = _finalize(tmp_path, toy_tokenizer_dir, "full", whole_pool=True)
    assert rc == 0
    kept = 22  # 24 ranks minus the length-capped and the below-floor row
    assert full["whole_pool"] == {"status": "written", "rows": kept, "prefix": str(kept)}
    entry = full["prefixes"][str(kept)]
    rows = pq.read_table(tmp_path / "full" / entry["file"]).to_pylist()
    p10 = pq.read_table(tmp_path / "full" / full["prefixes"]["10"]["file"]).to_pylist()
    assert entry["status"] == "written" and len(rows) == kept and rows[:10] == p10
    # Without the flag nothing changes: no whole-pool entry, the planned prefixes only.
    rc, plain = _finalize(tmp_path, toy_tokenizer_dir, "plain")
    assert rc == 0 and plain["whole_pool"] is None and set(plain["prefixes"]) == {"5", "10", "1000"}


def test_finalize_rejects_mismatched_inputs(tmp_path: Path, fake_vllm: FakeVLLM, toy_tokenizer_dir: Path) -> None:
    pytest.importorskip("pyarrow")
    pool, dev = _e2e_pool(tmp_path)
    assert _generate(fake_vllm, pool, tmp_path / "gen") == 0
    assert _generate(fake_vllm, dev, tmp_path / "gen_dev", max_seq_length=500) == 0
    rc, _ = _finalize(tmp_path, toy_tokenizer_dir, "final")
    assert rc == 1  # dev generated for another max_seq_length

    other = tmp_path / "other"
    _write_jsonl(other / "data" / "pool.jsonl", _pool_rows([["changed"]] * 3))
    _write_jsonl(other / "data" / "dev.jsonl", _pool_rows([["d"]], prefix="dev"))
    (other / "gen").symlink_to(tmp_path / "gen")
    (other / "gen_dev").symlink_to(tmp_path / "gen_dev")
    rc, _ = _finalize(other, toy_tokenizer_dir, "final")
    assert rc == 1  # generations come from a different pool


# ============================================================================ prepare_pool


def _source(name: str, rows: list[dict[str, Any]], directory: Path, **spec: Any) -> dict[str, Any]:
    _write_jsonl(directory / name / "rows.jsonl", rows)
    entry = {
        "name": name,
        "dataset": f"test/{name}",
        "revision": REVISION,
        "split": "train",
        "license": "mit",
        "files": [{"path": "rows.jsonl"}],
        "format": "messages",
        "messages_field": "messages",
    }
    entry.update(spec)
    return entry


def _manifest(tmp_path: Path, sources: list[dict[str, Any]], **top: Any) -> Path:
    document = {
        "version": 1,
        "name": "test_manifest",
        "algorithm": "dspark",
        "status": "draft",
        "quota_mode": "weights",
        "drop_rows_with_empty_message": True,
        "decontamination": {"mode": "record", "ngram": 13, "min_item_overlap": 0.5, "short_item_min_words": 8},
        "sources": sources,
    }
    document.update(top)
    path = tmp_path / f"manifest_{len(list(tmp_path.glob('manifest_*.yaml')))}.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path


def _prepare(
    tmp_path: Path, manifest: Path, out: str, *, pool_size: int, dev_size: int = 4, seed: int = 3, extra: tuple = ()
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    names = [source["name"] for source in yaml.safe_load(manifest.read_text(encoding="utf-8"))["sources"]]
    argv = [
        "--source-manifest",
        str(manifest),
        "--out-dir",
        str(tmp_path / out),
        "--pool-size",
        str(pool_size),
        "--dev-size",
        str(dev_size),
        "--seed",
        str(seed),
        *[f"--local-source={name}={tmp_path / 'sources' / name}" for name in names],
        *extra,
    ]
    rc = prepare_pool.main(argv)
    if rc != 0:
        return rc, [], [], {}

    def read(name: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (tmp_path / out / name).read_text(encoding="utf-8").splitlines()]

    report = json.loads((tmp_path / out / "pool_manifest.json").read_text(encoding="utf-8"))
    return rc, read("pool.jsonl"), read("dev.jsonl"), report


def _chat(*turns: str, system: str | None = None) -> dict[str, Any]:
    messages = [{"role": "system", "content": system}] if system else []
    for index, turn in enumerate(turns):
        messages.append({"role": "user", "content": turn})
        messages.append({"role": "assistant", "content": f"original answer {index}"})
    return {"messages": messages}


def _three_sources(tmp_path: Path, sizes: tuple[int, int, int] = (60, 40, 30)) -> list[dict[str, Any]]:
    directory = tmp_path / "sources"
    return [
        _source("alpha", [_chat(f"alpha prompt {i}") for i in range(sizes[0])], directory, domain="chat", weight=0.5),
        _source("beta", [_chat(f"beta prompt {i}") for i in range(sizes[1])], directory, domain="math", weight=0.3),
        _source("gamma", [_chat(f"gamma prompt {i}") for i in range(sizes[2])], directory, domain="code", weight=0.2),
    ]


def test_raw_turns_are_kept_and_only_the_dedup_key_is_normalized(tmp_path: Path) -> None:
    code = "def f(x):\n    return x²  # squared\n\n\tprint('done')"
    rows = [
        _chat(code, "and now\n  indented follow-up"),
        _chat("def f(x): return x2 # squared print('done')"),  # same NFKC/whitespace key as `code`
        _chat("Plain text"),
        _chat("Plain text  "),  # duplicate of the previous key
        _chat("third", system="be terse"),
    ]
    sources = [_source("only", rows, tmp_path / "sources", domain="chat", weight=1.0)]
    rc, pool, dev, report = _prepare(tmp_path, _manifest(tmp_path, sources), "out", pool_size=3, dev_size=0)
    assert rc == 0
    by_row = {row["source_row"]: row for row in pool}
    assert sorted(by_row) == [0, 2, 4]
    assert by_row[0]["user_turns"] == [code, "and now\n  indented follow-up"]  # raw, ordered, multi-turn
    assert by_row[2]["user_turns"] == ["Plain text"]
    assert by_row[4]["user_turns"] == ["third"]  # system turn skipped, never a user turn
    assert by_row[0]["dedup_key"] == prepare_pool.dedup_key("def f(x): return x2 # squared print('done')")
    assert report["drop_reasons"] == {"duplicate_first_turn": 2}
    assert report["sources"][0]["rows_with_system_turn_skipped"] == 1
    assert {row["id"] for row in pool} == {"only:0", "only:2", "only:4"}


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        ({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": ""}]}, "empty_message"),
        ({"messages": [{"role": "user", "content": "q"}, {"role": "user", "content": "   "}]}, "blank_user_turn"),
        (
            {"messages": [{"role": "assistant", "content": "hi"}, {"role": "user", "content": "q"}]},
            "first_message_not_user",
        ),
        ({"messages": [{"role": "user", "content": "q"}, {"role": "tool", "content": "x"}]}, "unsupported_role"),
        ({"messages": [{"role": "system", "content": "s"}]}, "no_user_turn"),
        ({"messages": []}, "no_messages"),
    ],
)
def test_malformed_rows_are_dropped_with_a_reason(tmp_path: Path, row: dict[str, Any], reason: str) -> None:
    sources = [_source("only", [row, _chat("good prompt")], tmp_path / "sources", domain="chat", weight=1.0)]
    rc, pool, _, report = _prepare(tmp_path, _manifest(tmp_path, sources), "out", pool_size=1, dev_size=0)
    assert rc == 0
    assert report["drop_reasons"] == {reason: 1}
    assert [row["source_row"] for row in pool] == [1]


def test_ranking_is_deterministic_seeded_and_independent_of_file_order(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, _three_sources(tmp_path))
    rc, pool_a, dev_a, _ = _prepare(tmp_path, manifest, "a", pool_size=50)
    assert rc == 0
    assert (tmp_path / "a" / "pool.jsonl").read_bytes() == _prepare_bytes(tmp_path, manifest, "a2", 50)
    rc, pool_seed, _, _ = _prepare(tmp_path, manifest, "seed", pool_size=50, seed=4)
    assert [row["id"] for row in pool_seed] != [row["id"] for row in pool_a]

    shuffled_dir = tmp_path / "shuffled"
    sources = []
    for entry in yaml.safe_load(manifest.read_text(encoding="utf-8"))["sources"]:
        rows = [
            json.loads(line) for line in (tmp_path / "sources" / entry["name"] / "rows.jsonl").read_text().splitlines()
        ]
        random.Random(0).shuffle(rows)
        _write_jsonl(shuffled_dir / "sources" / entry["name"] / "rows.jsonl", rows)
        sources.append(entry)
    rc, pool_b, dev_b, _ = _prepare(shuffled_dir, _manifest(shuffled_dir, sources), "b", pool_size=50)
    assert rc == 0
    assert [row["dedup_key"] for row in pool_b] == [row["dedup_key"] for row in pool_a]
    assert [row["dedup_key"] for row in dev_b] == [row["dedup_key"] for row in dev_a]


def _prepare_bytes(tmp_path: Path, manifest: Path, out: str, pool_size: int) -> bytes:
    assert _prepare(tmp_path, manifest, out, pool_size=pool_size)[0] == 0
    return (tmp_path / out / "pool.jsonl").read_bytes()


def test_dev_set_is_disjoint_and_does_not_depend_on_pool_size(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, _three_sources(tmp_path))
    _, pool_small, dev_small, _ = _prepare(tmp_path, manifest, "small", pool_size=40, dev_size=8)
    _, pool_large, dev_large, report = _prepare(tmp_path, manifest, "large", pool_size=100, dev_size=8)
    assert dev_small == dev_large
    assert not {row["dedup_key"] for row in dev_large} & {row["dedup_key"] for row in pool_large}
    assert Counter(row["source"] for row in dev_large) == {"alpha": 4, "beta": 2, "gamma": 2}
    assert [row["rank"] for row in pool_large] == list(range(100))
    assert report["counts"]["pool"] == 100 and report["settings"]["production"] is True


def test_every_pool_prefix_tracks_the_source_quotas(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, _three_sources(tmp_path, (300, 300, 300)))
    rc, pool, _, report = _prepare(tmp_path, manifest, "out", pool_size=400, dev_size=0)
    assert rc == 0
    weights = {"alpha": 0.5, "beta": 0.3, "gamma": 0.2}
    taken: Counter[str] = Counter()
    for size, row in enumerate(pool, 1):
        taken[row["source"]] += 1
        for name, weight in weights.items():
            assert abs(taken[name] - weight * size) <= 1.0, (size, name)
    assert report["strata"]["alpha"]["pool"] == 200
    assert report["prefixes"]["400"]["by_domain"] == {"chat": 200, "code": 80, "math": 120}


def test_proportional_quotas_follow_unique_availability(tmp_path: Path) -> None:
    directory = tmp_path / "sources"
    rows = [{"conv": [{"from": "human", "value": f"p{i}"}], "src": "A" if i % 4 else "B"} for i in range(200)]
    sources = [
        _source(
            "blend",
            rows,
            directory,
            messages_field="conv",
            role_key="from",
            content_key="value",
            stratify_field="src",
            strata={"A": {"domain": "chat"}, "B": {"domain": "math"}},
        )
    ]
    manifest = _manifest(tmp_path, sources, quota_mode="proportional", algorithm="dflash2", status="frozen")
    rc, pool, _, report = _prepare(tmp_path, manifest, "out", pool_size=100, dev_size=0)
    assert rc == 0
    assert Counter(row["source"] for row in pool) == {"A": 75, "B": 25}
    assert {row["domain"] for row in pool if row["source"] == "B"} == {"math"}

    rows.append({"conv": [{"from": "human", "value": "new"}], "src": "C"})
    _write_jsonl(directory / "blend" / "rows.jsonl", rows)
    rc, *_ = _prepare(tmp_path, manifest, "unmapped", pool_size=100, dev_size=0)
    assert rc == 1  # a stratum value the manifest does not map is an error, not a silent drop


def test_shortfalls_fail_unless_explicitly_allowed(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, _three_sources(tmp_path))
    rc, *_ = _prepare(tmp_path, manifest, "fail", pool_size=200)
    assert rc == 1
    rc, pool, dev, report = _prepare(tmp_path, manifest, "slice", pool_size=200, extra=("--allow-shortfall",))
    assert rc == 0 and report["settings"]["production"] is False
    assert len(pool) + len(dev) == 130 and report["shortfalls"]


def test_whole_pool_keeps_every_row_outside_the_dev_set(tmp_path: Path) -> None:
    directory = tmp_path / "sources"
    # 167 "A" and 67 "B" rows, 34 of them repeating an earlier first turn.
    rows = [{"conv": [{"from": "human", "value": f"p{i % 200}"}], "src": "A" if i % 3 else "B"} for i in range(234)]
    sources = [
        _source(
            "blend",
            rows,
            directory,
            messages_field="conv",
            role_key="from",
            content_key="value",
            stratify_field="src",
            strata={"A": {"domain": "chat"}, "B": {"domain": "math"}},
        )
    ]
    manifest = _manifest(tmp_path, sources, quota_mode="proportional", algorithm="dspark", status="frozen")
    rc, pool, dev, report = _prepare(tmp_path, manifest, "whole", pool_size=193, dev_size=7, extra=("--whole-pool",))
    assert rc == 0 and report["settings"]["whole_pool"] is True
    assert len(pool) + len(dev) == report["counts"]["candidates"] == 200
    assert [row["rank"] for row in pool] == list(range(193))
    assert not {row["dedup_key"] for row in dev} & {row["dedup_key"] for row in pool}
    # The recipe pins the count: a pool size that is not "everything but dev" fails.
    rc, *_ = _prepare(tmp_path, manifest, "short", pool_size=192, dev_size=7, extra=("--whole-pool",))
    assert rc == 1
    weighted = _manifest(tmp_path, _three_sources(tmp_path))
    rc, *_ = _prepare(tmp_path, weighted, "weights", pool_size=126, extra=("--whole-pool",))
    assert rc == 1  # whole pools take the data's own mix (quota_mode: proportional)


def test_outputs_record_hashes_and_are_never_overwritten_silently(tmp_path: Path) -> None:
    manifest = _manifest(tmp_path, _three_sources(tmp_path))
    rc, _, _, report = _prepare(tmp_path, manifest, "out", pool_size=20)
    assert rc == 0
    for name, entry in report["files"].items():
        assert hashlib.sha256((tmp_path / "out" / name).read_bytes()).hexdigest() == entry["sha256"]
    assert report["source_manifest"]["sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()
    assert (
        report["sources"][0]["files"][0]["sha256"]
        == hashlib.sha256((tmp_path / "sources" / "alpha" / "rows.jsonl").read_bytes()).hexdigest()
    )
    assert _prepare(tmp_path, manifest, "out", pool_size=20)[0] == 2
    assert _prepare(tmp_path, manifest, "out", pool_size=20, extra=("--overwrite",))[0] == 0


def test_pinned_file_hashes_are_enforced(tmp_path: Path) -> None:
    sources = _three_sources(tmp_path)
    sources[0]["files"] = [{"path": "rows.jsonl", "sha256": "0" * 64}]
    rc, *_ = _prepare(tmp_path, _manifest(tmp_path, sources), "out", pool_size=20)
    assert rc == 1


GATE_ITEM = (
    "Natalia sold clips to forty eight of her friends in April and then she sold half as many clips in May "
    "how many clips did Natalia sell altogether in April and May"
)


def _gate_suite(tmp_path: Path) -> Path:
    directory = tmp_path / "gate"
    _write_jsonl(directory / "gsm8k.jsonl", [{"turns": [GATE_ITEM]}, {"turns": ["What is the capital of France?"]}])
    _write_jsonl(directory / "mbpp.jsonl", [{"turns": ["Write a python function to find the volume of a prism."]}])
    return directory


def _contaminated_sources(tmp_path: Path) -> list[dict[str, Any]]:
    words = GATE_ITEM.split()
    rows = (
        [
            _chat(GATE_ITEM.upper()),  # exact (case-insensitive) copy
            _chat("Please solve: " + " ".join(words[:22]) + " thanks"),  # >= 50% of the item's 13-grams
            _chat("Task: Write a python function to find the volume of a prism. Use numpy."),  # short item contained
            _chat("What is the capital of France?"),  # short item below short_item_min_words: exact only
            _chat(" ".join(words[:14]) + " unrelated tail"),  # under the 50% overlap threshold
        ]
        + [_chat(f"clean prompt {i}") for i in range(20)]
    )
    return [_source("only", rows, tmp_path / "sources", domain="chat", weight=1.0)]


def test_gate_suite_hits_are_recorded_for_dspark(tmp_path: Path) -> None:
    sources = _contaminated_sources(tmp_path)
    manifest = _manifest(tmp_path, sources, algorithm="dspark")
    extra = ("--gate-suite-index", str(_gate_suite(tmp_path)))
    rc, pool, dev, report = _prepare(tmp_path, manifest, "out", pool_size=21, extra=extra)
    assert rc == 0
    assert len(pool) == 21 and report["drop_reasons"] == {}
    hits = [json.loads(line) for line in (tmp_path / "out" / "gate_hits.jsonl").read_text().splitlines()]
    kinds = {(hit["id"], hit["task"], hit["kind"]) for hit in hits}
    assert kinds == {
        ("only:0", "gsm8k", "exact"),
        ("only:1", "gsm8k", "ngram"),
        ("only:2", "mbpp", "contains"),
        ("only:3", "gsm8k", "exact"),
    }
    assert report["decontamination"]["status"] == "recorded"
    assert report["decontamination"]["items_hit_by_task"] == {"gsm8k": ["0", "1"], "mbpp": ["0"]}
    # The pool keeps contaminated rows (official-recipe comparability); dev never holds a gate prompt.
    assert {hit["split"] for hit in hits} == {"pool"}
    assert {row["source_row"] for row in dev}.isdisjoint({0, 1, 2, 3})
    for seed in range(1, 6):  # whichever rows rank first, dev stays clean
        rc, _, dev_rows, report = _prepare(tmp_path, manifest, f"seed{seed}", pool_size=21, seed=seed, extra=extra)
        assert rc == 0 and {row["source_row"] for row in dev_rows}.isdisjoint({0, 1, 2, 3})


def test_gate_suite_hits_are_removed_for_dflash2(tmp_path: Path) -> None:
    sources = _contaminated_sources(tmp_path)
    manifest = _manifest(tmp_path, sources, algorithm="dflash2", decontamination={"mode": "remove", "ngram": 13})
    rc, *_ = _prepare(tmp_path, manifest, "missing", pool_size=10)
    assert rc == 1  # remove mode needs the gate suite
    extra = ("--gate-suite-index", str(_gate_suite(tmp_path)))
    rc, pool, dev, report = _prepare(tmp_path, manifest, "out", pool_size=17, extra=extra)
    assert rc == 0
    assert report["drop_reasons"] == {"gate_suite_contamination": 4}
    kept_rows = {row["source_row"] for row in pool + dev}
    assert kept_rows.isdisjoint({0, 1, 2, 3}) and 4 in kept_rows


def test_gate_index_reads_the_gate_suite_file_of_a_gate_directory(tmp_path: Path) -> None:
    """``gate_suite.py`` writes row_id/task/messages rows next to its control and speed subsets."""
    spec = prepare_pool.DecontamSpec("record", 13, 0.5, 8)
    row = {"row_id": "gsm8k/00007", "task": "gsm8k", "messages": [{"role": "user", "content": GATE_ITEM}]}
    _write_jsonl(tmp_path / "gate" / "gate_suite.jsonl", [row])
    _write_jsonl(tmp_path / "gate" / "control_subset.jsonl", [row])
    index = prepare_pool.load_gate_index(tmp_path / "gate", spec)
    assert [(item.task, item.item) for item in index.items] == [("gsm8k", "gsm8k/00007")]
    assert index.match(["Please answer: " + GATE_ITEM]) == [(0, "ngram", 1.0)]
    assert index.match(["unrelated text about something else entirely"]) == []


SPEC_BENCH_ITEM = (
    "Compose an engaging travel blog post about a recent trip to Hawaii highlighting cultural experiences "
    "and must see attractions for every visitor"
)


def _spec_bench_source(tmp_path: Path) -> Path:
    """A fetched Spec-Bench directory: ``question.jsonl`` rows with ``question_id``, ``category`` and ``turns``."""
    directory = tmp_path / "spec-bench"
    _write_jsonl(
        directory / "question.jsonl",
        [
            {"question_id": 81, "category": "writing", "turns": [SPEC_BENCH_ITEM, "Rewrite your previous response."]},
            {"question_id": 321, "category": "qa", "turns": ["Who wrote the novel about the white whale?"]},
        ],
    )
    return directory


def test_gate_index_reads_spec_bench_rows_by_task_with_every_turn(tmp_path: Path) -> None:
    spec = prepare_pool.DecontamSpec("record", 13, 0.5, 8)
    index = prepare_pool.load_gate_index(_spec_bench_source(tmp_path), spec)
    assert [(item.task, item.item) for item in index.items] == [
        ("mt_bench", "mt_bench/00081"),
        ("mt_bench", "mt_bench/00081#turn1"),
        ("qa", "qa/00321"),
    ]
    assert index.match(["Please: " + SPEC_BENCH_ITEM]) == [(0, "ngram", 1.0)]


def test_gate_index_covers_several_suites_and_records_its_identity(tmp_path: Path) -> None:
    spec = prepare_pool.DecontamSpec("record", 13, 0.5, 8)
    deepspec, spec_bench = _gate_suite(tmp_path), _spec_bench_source(tmp_path)

    index = prepare_pool.load_gate_index([str(deepspec), str(spec_bench)], spec)

    assert {item.task for item in index.items} == {"gsm8k", "mbpp", "mt_bench", "qa"}
    binding = index.binding()
    assert sorted(binding["files"]) == ["gate/gsm8k.jsonl", "gate/mbpp.jsonl", "spec-bench/question.jsonl"]
    shas = sorted(
        prepare_pool.sha256_file(path) for path in (*sorted(deepspec.glob("*.jsonl")), spec_bench / "question.jsonl")
    )
    assert binding["sha256"] == hashlib.sha256("".join(f"{sha}\n" for sha in shas).encode()).hexdigest()
    # The identity is the indexed content: the same files in another order or place give the same sha256.
    moved = tmp_path / "elsewhere"
    moved.mkdir()
    (moved / "question.jsonl").write_bytes((spec_bench / "question.jsonl").read_bytes())
    again = prepare_pool.load_gate_index([moved, deepspec], spec)
    assert again.binding()["sha256"] == binding["sha256"]
    single = prepare_pool.load_gate_index(deepspec, spec)
    assert sorted(single.binding()["files"]) == ["gsm8k.jsonl", "mbpp.jsonl"]
    assert single.binding()["sha256"] != binding["sha256"]


def test_the_pool_manifest_records_every_indexed_suite(tmp_path: Path) -> None:
    manifest = _manifest(
        tmp_path, _contaminated_sources(tmp_path), algorithm="dflash2", decontamination={"mode": "remove", "ngram": 13}
    )
    extra = ("--gate-suite-index", str(_gate_suite(tmp_path)), "--gate-suite-index", str(_spec_bench_source(tmp_path)))
    rc, pool, dev, report = _prepare(tmp_path, manifest, "out", pool_size=17, extra=extra)
    assert rc == 0 and report["drop_reasons"] == {"gate_suite_contamination": 4}
    assert sorted(report["gate_index"]["files"]) == ["gate/gsm8k.jsonl", "gate/mbpp.jsonl", "spec-bench/question.jsonl"]
    assert len(report["gate_index"]["sha256"]) == 64
    rc, _, _, clean = _prepare(tmp_path, _manifest(tmp_path, _three_sources(tmp_path)), "plain", pool_size=20)
    assert rc == 0 and clean["gate_index"] is None


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda doc: doc["sources"][0].pop("revision"), "revision"),
        (lambda doc: doc["sources"][0].update(revision="abc123"), "revision"),
        (lambda doc: doc["sources"][0].update(license="cc-by-nc-4.0"), "non-commercial"),
        (
            lambda doc: doc["sources"][0].update(license_notes="One constituent is CC-BY-NC-4.0."),
            "license_notes",
        ),
        (lambda doc: doc["sources"][0].update(weight=0.9), "sum to 1"),
        (lambda doc: doc.update(quota_mode="proportional"), "proportional"),
        (lambda doc: doc["sources"][0].update(unexpected=1), "unknown fields"),
        (lambda doc: doc.update(status="final"), "status"),
        (lambda doc: doc["decontamination"].update(mode="drop"), "'record' or 'remove'"),
        (lambda doc: doc["sources"][0]["files"][0].update(path="../escape.jsonl"), "relative"),
    ],
)
def test_manifest_validation_rejects_unsafe_specs(tmp_path: Path, mutate: Any, message: str) -> None:
    document = yaml.safe_load(_manifest(tmp_path, _three_sources(tmp_path)).read_text(encoding="utf-8"))
    mutate(document)
    with pytest.raises(ValueError, match=message):
        prepare_pool.parse_source_manifest(document)


DATA_SOURCES = SCRIPTS / "data_sources"


def test_dspark_manifest_pins_open_perfectblend() -> None:
    manifest = prepare_pool.load_source_manifest(DATA_SOURCES / "dspark_open_perfectblend.yaml")
    assert (manifest.algorithm, manifest.status, manifest.quota_mode) == ("dspark", "frozen", "proportional")
    assert manifest.decontamination.mode == "record" and manifest.drop_rows_with_empty_message
    (source,) = manifest.sources
    assert (source.dataset, source.revision) == (
        "mlabonne/open-perfectblend",
        "af60f3c18201652a83a93f46fcfee1b646ba3df7",
    )
    assert len(source.files) == 6 and all(spec.sha256 for spec in source.files)
    assert (source.messages_field, source.role_key, source.content_key) == ("conversations", "from", "value")
    assert len(source.strata) == 8


def test_dflash2_manifest_is_a_licensed_draft_with_the_planned_domain_mix() -> None:
    manifest = prepare_pool.load_source_manifest(DATA_SOURCES / "dflash2_mixture.yaml")
    assert (manifest.algorithm, manifest.status, manifest.quota_mode) == ("dflash2", "draft", "weights")
    assert manifest.decontamination.mode == "remove" and manifest.decontamination.ngram == 13
    shares: Counter[str] = Counter()
    for stratum in manifest.strata:
        shares[stratum.domain] += stratum.weight
    assert {domain: round(share, 6) for domain, share in shares.items()} == {
        "chat": 0.18,
        "math": 0.39,
        "code": 0.39,
        "instruction_following": 0.04,
    }
    datasets = {source.dataset for source in manifest.sources}
    # No scraped ShareGPT prompts, also not inside another dataset (plan: no scraped sources).
    assert not datasets & {
        "mlabonne/open-perfectblend",
        "lmsys/lmsys-chat-1m",
        "HuggingFaceH4/no_robots",
        "HuggingFaceH4/ultrafeedback_binarized",
        "Post-training-Data-Flywheel/AutoIF-instruct-61k",
    }
    ultrafeedback = next(source for source in manifest.sources if source.dataset == "openbmb/UltraFeedback")
    assert {spec.path for spec in ultrafeedback.files}.isdisjoint({"sharegpt.jsonl", "false_qa.jsonl"})
    (kept,) = ultrafeedback.filters
    assert (kept.field, kept.op) == ("source", "in") and not kept.values & {"sharegpt", "false_qa"}
    for source in manifest.sources:
        assert all(spec.sha256 for spec in source.files), source.name
    tulu = next(source for source in manifest.sources if source.dataset == "allenai/tulu-3-sft-mixture")
    allowed = set().union(*(f.values for f in tulu.filters))
    assert not any(word in name for name in allowed for word in ("no_robots", "jailbreak", "wildguard", "hard_coded"))
    assert "draft" in (DATA_SOURCES / "dflash2_mixture.yaml").read_text(encoding="utf-8").lower()


def test_dflash2_frozen_manifest_is_the_reviewed_draft() -> None:
    draft = prepare_pool.load_source_manifest(DATA_SOURCES / "dflash2_mixture.yaml")
    frozen = prepare_pool.load_source_manifest(DATA_SOURCES / "dflash2_mixture_v1.yaml")
    assert (frozen.algorithm, frozen.status, frozen.name) == ("dflash2", "frozen", "dflash2_mixture_v1")
    # The freeze after the 20k pilot changes only status, name and description: training uses exactly the
    # sources, weights, filters and decontamination the pilot reviewed.
    assert frozen.sources == draft.sources
    assert (frozen.quota_mode, frozen.decontamination, frozen.drop_rows_with_empty_message) == (
        draft.quota_mode,
        draft.decontamination,
        draft.drop_rows_with_empty_message,
    )


def test_dspark_tulu3_manifest_pins_the_sft_mixture_without_no_robots() -> None:
    manifest = prepare_pool.load_source_manifest(DATA_SOURCES / "dspark_tulu3_sft_mixture.yaml")
    assert (manifest.algorithm, manifest.status, manifest.quota_mode) == ("dspark", "frozen", "proportional")
    assert manifest.decontamination.mode == "record" and manifest.drop_rows_with_empty_message
    (source,) = manifest.sources
    assert (source.dataset, source.revision) == (
        "allenai/tulu-3-sft-mixture",
        "b14afda60f1bbebe55d5d2fa1e4df5042f97f8be",
    )
    assert len(source.files) == 6 and all(spec.sha256 for spec in source.files)
    assert (source.messages_field, source.role_key, source.content_key) == ("messages", "role", "content")
    # 18 of the 19 subsets; CC-BY-NC No Robots is filtered out before anything is kept.
    no_robots = "ai2-adapt-dev/no_robots_converted"
    assert len(source.strata) == 18 and no_robots not in source.strata
    assert not any(row_filter.keeps({"source": no_robots}) for row_filter in source.filters)
    assert all(row_filter.keeps({"source": "ai2-adapt-dev/oasst1_converted"}) for row_filter in source.filters)


# ============================================================================ optional real-data checks


@pytest.mark.skipif(not os.environ.get("QSD_TEST_OPB_DIR"), reason="set QSD_TEST_OPB_DIR to the pinned OPB shards")
def test_open_perfectblend_slice_keeps_every_user_turn_in_order(tmp_path: Path) -> None:
    pq = pytest.importorskip("pyarrow.parquet")
    opb = Path(os.environ["QSD_TEST_OPB_DIR"])
    rc = prepare_pool.main(
        [
            "--source-manifest",
            str(DATA_SOURCES / "dspark_open_perfectblend.yaml"),
            "--out-dir",
            str(tmp_path / "out"),
            "--pool-size",
            "4000",
            "--dev-size",
            "64",
            "--seed",
            "5",
            f"--local-source=open-perfectblend={opb}",
            "--max-files-per-source",
            "1",
            "--max-rows-per-source",
            "20000",
        ]
    )
    assert rc == 0
    report = json.loads((tmp_path / "out" / "pool_manifest.json").read_text(encoding="utf-8"))
    shard = next(p for p in sorted(opb.rglob("*.parquet")) if p.name.startswith("train-00000-of-00006"))
    source = pq.read_table(shard, columns=["conversations"]).slice(0, 20000).column("conversations").to_pylist()
    empty_rows = sum(1 for conv in source if any(message["value"] == "" for message in conv))
    assert report["drop_reasons"].get("empty_message", 0) == empty_rows
    pool = [json.loads(line) for line in (tmp_path / "out" / "pool.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len({row["dedup_key"] for row in pool}) == len(pool) == 4000
    multi = [row for row in pool if len(row["user_turns"]) > 1]
    assert multi
    for row in multi[:50] + pool[:50]:
        original = [m["value"] for m in source[row["source_row"]] if m["from"] == "human"]
        assert row["user_turns"] == original


@pytest.mark.skipif(not os.environ.get("QSD_TEST_TARGET_DIR"), reason="set QSD_TEST_TARGET_DIR to local Qwen3-4B")
def test_real_qwen3_template_spans_and_parity() -> None:
    transformers = pytest.importorskip("transformers")
    target = os.environ["QSD_TEST_TARGET_DIR"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(target)
    info = finalize_parquet.load_tokenizer_info(target)
    assert (info.eos_id, info.think_open, info.think_close) == (151645, 151667, 151668)

    def render(messages: list[dict[str, str]]) -> list[int]:
        return finalize_parquet._render_prompt(tokenizer, messages)

    users = ["What is 2+2?", "def f(x):\n    return x  # explain this code", "Thanks! 谢谢"]
    answers = ["2 + 2 = **4**.", "It returns its argument:\n\n```python\nf(3)  # 3\n```", "You're welcome!"]
    messages: list[dict[str, str]] = []
    turns = []
    for index, (user, answer) in enumerate(zip(users, answers, strict=True)):
        messages.append({"role": "user", "content": user})
        prompt = render(messages)
        assert prompt[-4:] == [151667, 271, 151668, 271] and prompt[0] == 151644
        completion = tokenizer.encode(answer, add_special_tokens=False) + [info.eos_id]
        turns.append(
            {
                "turn": index,
                "user": user,
                "prompt_token_ids": prompt,
                "completion_token_ids": completion,
                "text": answer,
                "finish_reason": "stop",
                "stop_reason": None,
            }
        )
        messages.append({"role": "assistant", "content": answer})
    record = {"id": "real:0", "rank": 0, "status": "ok", "source": "s", "domain": "chat", "turns": turns}
    result = finalize_parquet.build_row(record, max_seq_length=4096, min_loss_tokens=4, tokenizer=info)
    assert result.row is not None and result.row["num_turns"] == 3 and result.truncation is None
    ids, mask = result.row["input_ids"], result.row["loss_mask"]
    supervised = tokenizer.decode([token for token, flag in zip(ids, mask, strict=True) if flag])
    assert supervised == "".join(answer + "<|im_end|>" for answer in answers)
    assert "<think>" not in supervised and "assistant" not in supervised
    report = finalize_parquet.run_parity_check(
        target, [finalize_parquet.ParitySample("real:0", result.views)], load=lambda _: tokenizer
    )
    assert report["status"] == "passed" and report["checked_prompts"] == 3
    result.views[0].prompt = result.views[0].prompt[:-2]
    assert (
        finalize_parquet.run_parity_check(
            target, [finalize_parquet.ParitySample("real:0", result.views)], load=lambda _: tokenizer
        )["status"]
        == "failed"
    )


@pytest.mark.skipif(not os.environ.get("QSD_TEST_TARGET_DIR"), reason="set QSD_TEST_TARGET_DIR to local Qwen3-4B")
def test_pipeline_end_to_end_with_the_real_qwen3_template(tmp_path: Path) -> None:
    """Generation and finalize on real Qwen3-4B token ids (CPU): spans, BPE re-tokenization and parity."""
    pq = pytest.importorskip("pyarrow.parquet")
    transformers = pytest.importorskip("transformers")
    target = os.environ["QSD_TEST_TARGET_DIR"]
    tokenizer = transformers.AutoTokenizer.from_pretrained(target)
    model = FakeModel(
        render=lambda messages: finalize_parquet._render_prompt(tokenizer, messages),
        encode=lambda text: tokenizer.encode(text, add_special_tokens=False),
        eos=151645,
        end_of_text=151643,
    )
    turn_lists = [
        ["What is 2+2?", "And 3+3?"],
        ["def f(x):\n    return x\n# explain this", "Thanks! 谢谢", "One more?"],
        ["[[NONCANON]] greet me", "again"],
        ["[[LENGTH]] go on"],
    ] + [[f"Question {index}: tell me about item {index}."] for index in range(12)]
    pool = _write_jsonl(tmp_path / "data" / "pool.jsonl", _pool_rows(turn_lists))
    dev = _write_jsonl(tmp_path / "data" / "dev.jsonl", _pool_rows([["dev q"], ["dev q2", "more"]], prefix="dev"))
    with serve(FakeVLLM(model=model)) as fake:
        assert _generate(fake, pool, tmp_path / "gen", max_seq_length=2048) == 0
        assert _generate(fake, dev, tmp_path / "gen_dev", max_seq_length=2048) == 0
    records = _records(tmp_path / "gen")
    assert records["src:1"]["end_reason"] == "completed" and len(records["src:1"]["turns"]) == 3
    assert records["src:2"]["end_reason"] == "history_mismatch"  # real BPE re-tokenizes the answer canonically
    for record in records.values():
        for turn in record["turns"]:
            assert turn["prompt_token_ids"][-4:] == [151667, 271, 151668, 271]

    rc = finalize_parquet.main(
        [
            "--gen-dir",
            str(tmp_path / "gen"),
            "--pool",
            str(pool),
            "--dev-gen-dir",
            str(tmp_path / "gen_dev"),
            "--prefix-sizes",
            "4,10",
            "--max-seq-length",
            "2048",
            "--min-loss-tokens",
            "8",
            "--tokenizer",
            target,
            "--out-dir",
            str(tmp_path / "final"),
            "--parity-samples",
            "64",
        ]
    )
    assert rc == 0
    manifest = json.loads((tmp_path / "final" / "data_manifest.json").read_text(encoding="utf-8"))
    assert manifest["parity_check"]["status"] == "passed"
    # Every kept turn of train (2 + 3 + 1 + 12; the mismatched row stops after its first turn) and dev (1 + 2).
    assert manifest["parity_check"]["checked_prompts"] == 18 + 3
    assert manifest["train"]["drop_reasons"] == {"no_usable_turn": 1}
    assert manifest["train"]["eos_appended_turns"] == 0
    rows = pq.read_table(tmp_path / "final" / manifest["prefixes"]["10"]["file"]).to_pylist()
    multi = next(row for row in rows if row["data_id"] == "src:1")
    assert multi["num_turns"] == 3
    supervised = tokenizer.decode(
        [token for token, flag in zip(multi["input_ids"], multi["loss_mask"], strict=True) if flag]
    )
    assert supervised == "".join(turn["text"] + "<|im_end|>" for turn in records["src:1"]["turns"])


@pytest.mark.skipif(not os.environ.get("QSD_TEST_TORCHSPEC_DIR"), reason="set QSD_TEST_TORCHSPEC_DIR to TorchSpec")
def test_parquet_rows_load_through_the_torchspec_pretokenized_contract(
    tmp_path: Path, fake_vllm: FakeVLLM, toy_tokenizer_dir: Path
) -> None:
    pytest.importorskip("torch")
    pytest.importorskip("datasets")
    sys.path.insert(0, os.environ["QSD_TEST_TORCHSPEC_DIR"])
    try:
        from torchspec.data import dataset as torchspec_dataset
        from torchspec.data.utils import load_hf_dataset, unpack_loss_mask
    finally:
        sys.path.pop(0)
    pool, dev = _e2e_pool(tmp_path)
    assert _generate(fake_vllm, pool, tmp_path / "gen") == 0
    assert _generate(fake_vllm, dev, tmp_path / "gen_dev") == 0
    rc, manifest = _finalize(tmp_path, toy_tokenizer_dir, "final")
    assert rc == 0
    path = tmp_path / "final" / manifest["prefixes"]["10"]["file"]
    loaded = load_hf_dataset(str(path))
    assert torchspec_dataset._is_pretokenized_dataset(loaded)
    prompts = torchspec_dataset._load_pretokenized_dataset(loaded, max_length=400)
    assert [prompt["data_id"] for prompt in prompts] == [prompt["data_id"] for prompt in prompts][:10]
    assert len(prompts) == 10 and len({prompt["data_id"] for prompt in prompts}) == 10
    import pyarrow.parquet as pq

    expected = pq.read_table(path).to_pylist()
    for prompt, row in zip(prompts, expected, strict=True):
        assert prompt["input_ids"].tolist() == row["input_ids"]
        assert unpack_loss_mask(prompt["packed_loss_mask"]).tolist() == row["loss_mask"]
        assert prompt["metadata"]["domain"] == row["domain"] and prompt["metadata"]["num_turns"] == row["num_turns"]
