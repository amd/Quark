#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Build pretokenized TorchSpec Parquet from on-policy generations, with token-exact loss masks.

One row per conversation: served prompt + completion ids, with a token-exact loss mask over generated answers.
Train files are nested prefixes of the pool ranking (or the whole pool with --whole-pool), parity-checked first."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import os
import re
import sys
from array import array
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

FINALIZE_VERSION = 1
THINK_TAGS = ("<think>", "</think>")
COLUMNS = ("data_id", "input_ids", "loss_mask", "seq_len", "loss_tokens", "source", "domain", "num_turns")
_SHARD = re.compile(r"^gen_(\d+)_(\d+)\.jsonl$")
_FAST_ID = re.compile(rb'^\{"id":("(?:[^"\\]|\\.)*"),"rank":(-?\d+),"status":"(ok|error)"')
_QUANTILES = (0.5, 0.9, 0.99)


class ContractError(Exception):
    """The inputs break the data contract; nothing is written."""


@dataclass(frozen=True)
class TokenizerInfo:
    """Special token ids read from the tokenizer files (no tokenizer library needed)."""

    eos_id: int
    think_open: int | None
    think_close: int | None
    files: dict[str, str]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_tokenizer_info(directory: str | Path) -> TokenizerInfo:
    root = Path(directory)
    config_path = root / "tokenizer_config.json"
    if not config_path.is_file():
        raise ContractError(f"{config_path} not found; --tokenizer must be the target model directory")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    by_content: dict[str, int] = {}
    for key, value in (config.get("added_tokens_decoder") or {}).items():
        if isinstance(value, Mapping) and isinstance(value.get("content"), str):
            by_content[value["content"]] = int(key)
    tokenizer_json = root / "tokenizer.json"
    if tokenizer_json.is_file():
        for entry in json.loads(tokenizer_json.read_text(encoding="utf-8")).get("added_tokens") or []:
            if isinstance(entry, Mapping) and isinstance(entry.get("content"), str):
                by_content.setdefault(entry["content"], int(entry["id"]))
    eos = config.get("eos_token")
    if isinstance(eos, Mapping):
        eos = eos.get("content")
    if not isinstance(eos, str) or eos not in by_content:
        raise ContractError(f"{config_path}: cannot resolve the id of eos_token {eos!r}")
    files = {
        name: sha256_file(root / name)
        for name in ("tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt")
        if (root / name).is_file()
    }
    return TokenizerInfo(by_content[eos], by_content.get("<think>"), by_content.get("</think>"), files)


def _int_list(value: Any) -> list[int] | None:
    if not isinstance(value, list) or any(isinstance(v, bool) or not isinstance(v, int) for v in value):
        return None
    return value


def common_prefix_length(left: Sequence[int], right: Sequence[int]) -> int:
    limit = min(len(left), len(right))
    index = 0
    while index < limit and left[index] == right[index]:
        index += 1
    return index


def is_non_thinking_prompt(prompt: Sequence[int], tokenizer: TokenizerInfo) -> bool:
    """Check the prompt ends with the empty think block of the non-thinking generation prompt."""
    if tokenizer.think_open is None or tokenizer.think_close is None:
        return True
    return len(prompt) >= 4 and prompt[-4] == tokenizer.think_open and prompt[-2] == tokenizer.think_close


@dataclass
class TurnView:
    prompt: list[int]
    completion: list[int]
    user: str | None
    text: str
    eos_appended: bool
    non_eos_stop: bool


@dataclass
class RowResult:
    """The finalized row of one generation record, or why it was dropped."""

    row: dict[str, Any] | None
    drop_reason: str | None
    turns_generated: int
    turns_usable: int
    turns_kept: int
    turn_stop: str | None
    truncation: str | None
    eos_appended: int
    non_eos_stop: int
    views: list[TurnView] = field(default_factory=list)


def usable_turns(record: Mapping[str, Any], tokenizer: TokenizerInfo) -> tuple[list[TurnView], str | None]:
    """Return the turns that may be trained on and why the list stops early (``None``: all usable)."""
    views: list[TurnView] = []
    for turn in record.get("turns") or []:
        prompt = _int_list(turn.get("prompt_token_ids"))
        completion = _int_list(turn.get("completion_token_ids"))
        if not prompt or completion is None:
            return views, "missing_token_ids"
        if not is_non_thinking_prompt(prompt, tokenizer):
            raise ContractError(
                f"{record.get('id')} turn {turn.get('turn')}: the prompt does not end with the empty think block; "
                "the generation servers did not apply enable_thinking=false"
            )
        finish = turn.get("finish_reason")
        if finish != "stop":
            return views, f"finish_reason:{finish}"
        stop_reason = turn.get("stop_reason")
        if isinstance(stop_reason, str | bool):
            return views, "stop_string"
        stop_token = stop_reason if isinstance(stop_reason, int) else tokenizer.eos_id
        ids = list(completion)
        appended = not ids or ids[-1] != stop_token
        if appended:
            ids.append(stop_token)
        text = turn.get("text") or ""
        if len(ids) < 2 or not str(text).strip():
            return views, "empty_answer"
        content_ids = ids[:-1]
        if any(tag in text for tag in THINK_TAGS) or any(
            token in (tokenizer.think_open, tokenizer.think_close) for token in content_ids
        ):
            return views, "think_tag"
        views.append(
            TurnView(
                prompt=prompt,
                completion=ids,
                user=turn.get("user") if isinstance(turn.get("user"), str) else None,
                text=str(text),
                eos_appended=appended,
                non_eos_stop=stop_token != tokenizer.eos_id,
            )
        )
    return views, None


def build_row(
    record: Mapping[str, Any], *, max_seq_length: int, min_loss_tokens: int, tokenizer: TokenizerInfo
) -> RowResult:
    generated = len(record.get("turns") or [])
    views, turn_stop = usable_turns(record, tokenizer)

    def dropped(reason: str, kept: int = 0, truncation: str | None = None) -> RowResult:
        return RowResult(None, reason, generated, len(views), kept, turn_stop, truncation, 0, 0, views)

    if not views:
        return dropped("generation_error" if record.get("status") == "error" and not generated else "no_usable_turn")

    # Where each earlier answer sits in every later prompt.
    starts: list[int] = []
    candidates = len(views)
    truncation: str | None = None
    for index in range(len(views) - 1):
        start = common_prefix_length(views[index].prompt, views[index + 1].prompt)
        span = views[index].completion
        if views[index + 1].prompt[start : start + len(span)] != span:
            candidates = index + 1
            truncation = "span_mismatch"
            break
        starts.append(start)

    limit = max_seq_length - 1
    final = -1
    for index in range(candidates - 1, -1, -1):
        view = views[index]
        if len(view.prompt) + len(view.completion) > limit:
            truncation = truncation or "max_seq_length"
            continue
        if all(
            view.prompt[starts[j] : starts[j] + len(views[j].completion)] == views[j].completion for j in range(index)
        ):
            final = index
            break
        truncation = truncation or "span_mismatch"
    if final < 0:
        return dropped("too_long" if truncation == "max_seq_length" else "span_mismatch", truncation=truncation)

    view = views[final]
    input_ids = view.prompt + view.completion
    loss_mask = [0] * len(view.prompt) + [1] * len(view.completion)
    for j in range(final):
        for position in range(starts[j], starts[j] + len(views[j].completion)):
            loss_mask[position] = 1
    loss_tokens = sum(loss_mask)
    kept = views[: final + 1]
    if loss_tokens < min_loss_tokens:
        return dropped("min_loss_tokens", kept=final + 1, truncation=truncation)
    row = {
        "data_id": str(record["id"]),
        "rank": int(record["rank"]),
        "input_ids": input_ids,
        "loss_mask": loss_mask,
        "seq_len": len(input_ids),
        "loss_tokens": loss_tokens,
        "source": str(record.get("source") or ""),
        "domain": str(record.get("domain") or ""),
        "num_turns": final + 1,
    }
    return RowResult(
        row=row,
        drop_reason=None,
        turns_generated=generated,
        turns_usable=len(views),
        turns_kept=final + 1,
        turn_stop=turn_stop,
        truncation=truncation,
        eos_appended=sum(int(v.eos_appended) for v in kept),
        non_eos_stop=sum(int(v.non_eos_stop) for v in kept),
        views=kept,
    )


@dataclass(frozen=True)
class PoolEntry:
    rank: int
    dedup_key: str
    source: str
    domain: str


def load_pool(path: Path) -> tuple[list[str], dict[str, PoolEntry]]:
    """Return pool ids in rank order and their entries; ranks must be 0..n-1."""
    entries: dict[str, PoolEntry] = {}
    ordered: list[str] = []
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("rank") != len(ordered):
                raise ContractError(f"{path}:{line_number}: ranks must run 0..n-1 in file order")
            conversation_id = str(row["id"])
            if conversation_id in entries:
                raise ContractError(f"{path}:{line_number}: duplicate id {conversation_id}")
            entries[conversation_id] = PoolEntry(
                row["rank"], str(row["dedup_key"]), str(row.get("source")), str(row.get("domain"))
            )
            ordered.append(conversation_id)
    return ordered, entries


@dataclass
class GenerationIndex:
    """Byte offsets of every generation record of one output directory."""

    directory: Path
    identity: dict[str, Any]
    offsets: dict[str, tuple[Path, int, int]]
    status: dict[str, str]
    shards: list[dict[str, Any]]

    def read(self, conversation_id: str) -> dict[str, Any]:
        path, offset, length = self.offsets[conversation_id]
        with open(path, "rb") as handle:
            handle.seek(offset)
            record: dict[str, Any] = json.loads(handle.read(length))
        if str(record.get("id")) != conversation_id:
            raise ContractError(f"{path}@{offset}: index points at {record.get('id')}, expected {conversation_id}")
        return record


def index_generations(directory: Path) -> GenerationIndex:
    manifest_path = directory / "generation_manifest.json"
    if not manifest_path.is_file():
        raise ContractError(f"{manifest_path} not found; --gen-dir must be a generate_onpolicy.py output directory")
    identity = json.loads(manifest_path.read_text(encoding="utf-8")).get("identity") or {}
    offsets: dict[str, tuple[Path, int, int]] = {}
    status: dict[str, str] = {}
    shards: list[dict[str, Any]] = []
    for path in sorted(p for p in directory.iterdir() if _SHARD.match(p.name)):
        offset = 0
        count = 0
        with open(path, "rb") as handle:
            for line in handle:
                length = len(line)
                if line.strip():
                    if not line.endswith(b"\n"):
                        raise ContractError(f"{path}: partial last record; rerun generate_onpolicy.py to repair it")
                    match = _FAST_ID.match(line)
                    if match:
                        conversation_id = json.loads(match.group(1))
                        state = match.group(3).decode()
                    else:
                        record = json.loads(line)
                        conversation_id, state = str(record["id"]), str(record["status"])
                    if conversation_id in offsets:
                        raise ContractError(f"{path}: id {conversation_id} appears twice in {directory}")
                    offsets[conversation_id] = (path, offset, length)
                    status[conversation_id] = state
                    count += 1
                offset += length
        shards.append({"name": path.name, "sha256": sha256_file(path), "records": count})
    return GenerationIndex(directory, identity, offsets, status, shards)


def _check_identities(train: GenerationIndex, dev: GenerationIndex, max_seq_length: int) -> None:
    for label, index in (("--gen-dir", train), ("--dev-gen-dir", dev)):
        generated_for = index.identity.get("max_seq_length")
        if generated_for != max_seq_length:
            raise ContractError(
                f"{label} was generated for max_seq_length {generated_for}, not {max_seq_length}; "
                "regenerate or pass the matching --max-seq-length"
            )
    shared = ("schema", "generator_version", "sampling", "chat_template_kwargs", "model_revision", "image_digest")
    differing = [key for key in shared if train.identity.get(key) != dev.identity.get(key)]
    if differing:
        raise ContractError(f"train and dev generations differ in {', '.join(differing)}")


def _quantiles(values: Sequence[int]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    result: dict[str, float] = {"mean": round(sum(ordered) / len(ordered), 3), "max": float(ordered[-1])}
    for q in _QUANTILES:
        result[f"p{int(q * 100)}"] = float(ordered[min(len(ordered) - 1, int(q * len(ordered)))])
    return result


@dataclass
class SplitStats:
    considered: int = 0
    kept: int = 0
    drops: Counter[str] = field(default_factory=Counter)
    generation_status: Counter[str] = field(default_factory=Counter)
    generator_end_reasons: Counter[str] = field(default_factory=Counter)
    turn_stops: Counter[str] = field(default_factory=Counter)
    truncations: Counter[str] = field(default_factory=Counter)
    truncated_conversations: int = 0
    eos_appended: int = 0
    non_eos_stop: int = 0
    seq_len: list[int] = field(default_factory=list)
    loss_tokens: list[int] = field(default_factory=list)
    num_turns: list[int] = field(default_factory=list)
    by_domain: Counter[str] = field(default_factory=Counter)
    by_source: Counter[str] = field(default_factory=Counter)

    def add(self, record: Mapping[str, Any], result: RowResult) -> None:
        self.considered += 1
        self.generation_status[str(record.get("status"))] += 1
        self.generator_end_reasons[str(record.get("end_reason"))] += 1
        if result.turn_stop is not None:
            self.turn_stops[result.turn_stop] += 1
        if result.truncation is not None:
            self.truncations[result.truncation] += 1
        if result.row is None:
            self.drops[str(result.drop_reason)] += 1
            return
        self.kept += 1
        row = result.row
        if result.turns_kept < int(record.get("num_user_turns") or result.turns_kept):
            self.truncated_conversations += 1
        self.eos_appended += result.eos_appended
        self.non_eos_stop += result.non_eos_stop
        self.seq_len.append(row["seq_len"])
        self.loss_tokens.append(row["loss_tokens"])
        self.num_turns.append(row["num_turns"])
        self.by_domain[row["domain"]] += 1
        self.by_source[row["source"]] += 1

    def report(self) -> dict[str, Any]:
        return {
            "conversations_considered": self.considered,
            "rows_kept": self.kept,
            "drop_reasons": dict(sorted(self.drops.items())),
            "generation_status": dict(sorted(self.generation_status.items())),
            "generator_end_reasons": dict(sorted(self.generator_end_reasons.items())),
            "turn_drop_reasons": dict(sorted(self.turn_stops.items())),
            "truncation_reasons": dict(sorted(self.truncations.items())),
            "truncated_kept_rows": self.truncated_conversations,
            "truncation_rate": round(self.truncated_conversations / self.kept, 6) if self.kept else 0.0,
            "eos_appended_turns": self.eos_appended,
            "non_eos_stop_turns": self.non_eos_stop,
            "seq_len": _quantiles(self.seq_len),
            "loss_tokens": _quantiles(self.loss_tokens),
            "num_turns": _quantiles(self.num_turns),
            "total_tokens": sum(self.seq_len),
            "total_loss_tokens": sum(self.loss_tokens),
            "by_domain": dict(sorted(self.by_domain.items())),
            "by_source": dict(sorted(self.by_source.items())),
        }


@dataclass
class ParitySample:
    data_id: str
    views: list[TurnView]


class ParitySampler:
    """Keep the ``limit`` rows with the smallest ``sha256('parity|id')`` (deterministic sample)."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._heap: list[tuple[int, str, ParitySample]] = []

    def offer(self, data_id: str, views: list[TurnView]) -> None:
        if self.limit <= 0:
            return
        key = -int.from_bytes(hashlib.sha256(f"parity|{data_id}".encode()).digest()[:8], "big")
        item = (key, data_id, ParitySample(data_id, views))
        if len(self._heap) < self.limit:
            heapq.heappush(self._heap, item)
        elif key > self._heap[0][0]:
            heapq.heapreplace(self._heap, item)

    def samples(self) -> list[ParitySample]:
        return [item[2] for item in sorted(self._heap, key=lambda entry: (-entry[0], entry[1]))]


def _render_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    try:
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=False
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
        )
    if isinstance(rendered, Mapping):
        rendered = rendered["input_ids"]
    return [int(token) for token in rendered]


def run_parity_check(tokenizer_dir: str, samples: Sequence[ParitySample], *, load: Any = None) -> dict[str, Any]:
    if load is None:
        try:
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise ContractError(
                "the chat-template parity check needs transformers; run inside the DFlash-family image "
                "(--parity-samples 0 skips it and is recorded as skipped)"
            ) from exc
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    else:
        tokenizer = load(tokenizer_dir)
    checked = 0
    mismatches: list[dict[str, Any]] = []
    for sample in samples:
        messages: list[dict[str, str]] = []
        for turn_index, view in enumerate(sample.views):
            if view.user is None:
                raise ContractError(f"{sample.data_id}: generation records lack the user text needed for parity")
            messages.append({"role": "user", "content": view.user})
            expected = _render_prompt(tokenizer, messages)
            checked += 1
            if expected != view.prompt:
                position = common_prefix_length(expected, view.prompt)
                mismatches.append(
                    {
                        "data_id": sample.data_id,
                        "turn": turn_index,
                        "first_difference": position,
                        "served": view.prompt[position : position + 8],
                        "template": expected[position : position + 8],
                    }
                )
            messages.append({"role": "assistant", "content": view.text})
    return {
        "status": "passed" if not mismatches else "failed",
        "renderer": "transformers.apply_chat_template(add_generation_prompt=True, enable_thinking=False)",
        "system_prompt": None,
        "sampled_conversations": len(samples),
        "checked_prompts": checked,
        "mismatches": mismatches[:20],
        "mismatch_count": len(mismatches),
    }


def _row_digest_bytes(row: Mapping[str, Any]) -> bytes:
    ids = array("i", row["input_ids"])
    mask = array("b", row["loss_mask"])
    if sys.byteorder != "little":
        ids.byteswap()
    header = json.dumps([row["data_id"], row["source"], row["domain"], row["num_turns"], len(ids)]).encode()
    return header + b"\0" + ids.tobytes() + mask.tobytes()


class ParquetSink:
    """Stream rows into one Parquet file and a content digest over the same rows."""

    def __init__(self, path: Path, row_group_size: int) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        self._pa = pa
        self.path = path
        self.schema = pa.schema(
            [
                ("data_id", pa.string()),
                ("input_ids", pa.list_(pa.int32())),
                ("loss_mask", pa.list_(pa.int8())),
                ("seq_len", pa.int32()),
                ("loss_tokens", pa.int32()),
                ("source", pa.string()),
                ("domain", pa.string()),
                ("num_turns", pa.int32()),
            ]
        )
        self._writer = pq.ParquetWriter(str(path), self.schema, compression="zstd", write_statistics=False)
        self._buffer: dict[str, list[Any]] = {name: [] for name in COLUMNS}
        self._row_group_size = row_group_size
        self.digest = hashlib.sha256()
        self.rows = 0
        self.tokens = 0
        self.loss_tokens = 0
        self.first_rank: int | None = None
        self.last_rank: int | None = None
        self.by_domain: Counter[str] = Counter()
        self._closed = False

    def add(self, row: Mapping[str, Any], digest_bytes: bytes) -> None:
        for name in COLUMNS:
            self._buffer[name].append(row[name])
        self.digest.update(digest_bytes)
        self.rows += 1
        self.tokens += row["seq_len"]
        self.loss_tokens += row["loss_tokens"]
        self.first_rank = row["rank"] if self.first_rank is None else self.first_rank
        self.last_rank = row["rank"]
        self.by_domain[row["domain"]] += 1
        if len(self._buffer["data_id"]) >= self._row_group_size:
            self._flush()

    def _flush(self) -> None:
        if not self._buffer["data_id"]:
            return
        table = self._pa.Table.from_pydict(self._buffer, schema=self.schema)
        self._writer.write_table(table)
        self._buffer = {name: [] for name in COLUMNS}

    def close(self) -> None:
        if not self._closed:
            self._flush()
            self._writer.close()
            self._closed = True

    def abort(self) -> None:
        if not self._closed:
            self._writer.close()
            self._closed = True
        self.path.unlink(missing_ok=True)


def _publish(sink: ParquetSink, out_dir: Path, stem: str) -> dict[str, Any]:
    sink.close()
    content = sink.digest.hexdigest()
    name = f"{stem}_{content[:12]}.parquet"
    os.replace(sink.path, out_dir / name)
    return {
        "file": name,
        "rows": sink.rows,
        "sha256": sha256_file(out_dir / name),
        "content_sha256": content,
        "tokens": sink.tokens,
        "loss_tokens": sink.loss_tokens,
        "first_rank": sink.first_rank,
        "last_rank": sink.last_rank,
        "by_domain": dict(sorted(sink.by_domain.items())),
    }


def _iter_results(
    ids: Iterable[str],
    index: GenerationIndex,
    pool: Mapping[str, PoolEntry],
    *,
    max_seq_length: int,
    min_loss_tokens: int,
    tokenizer: TokenizerInfo,
) -> Iterator[tuple[dict[str, Any], RowResult]]:
    for conversation_id in ids:
        record = index.read(conversation_id)
        entry = pool[conversation_id]
        if int(record.get("rank", -1)) != entry.rank or record.get("dedup_key") != entry.dedup_key:
            raise ContractError(
                f"{conversation_id}: generation record does not match the pool row (rank/dedup_key); "
                "the generations come from a different pool"
            )
        yield (
            record,
            build_row(record, max_seq_length=max_seq_length, min_loss_tokens=min_loss_tokens, tokenizer=tokenizer),
        )


def finalize(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob(".*.parquet.tmp"):
        stale.unlink()
    prefix_sizes = sorted({int(size) for size in args.prefix_sizes.split(",") if size.strip()})
    if prefix_sizes and prefix_sizes[0] <= 0:
        raise ContractError("--prefix-sizes must list positive sizes")
    if not prefix_sizes and not args.whole_pool:
        raise ContractError("give --prefix-sizes, or --whole-pool to write the whole pool as the training file")
    tokenizer = load_tokenizer_info(args.tokenizer)

    pool_path = Path(args.pool)
    dev_pool_path = Path(args.dev_pool) if args.dev_pool else pool_path.with_name("dev.jsonl")
    pool_ids, pool = load_pool(pool_path)
    dev_ids, dev_pool = load_pool(dev_pool_path)
    shared_ids = set(pool) & set(dev_pool)
    shared_keys = {entry.dedup_key for entry in pool.values()} & {entry.dedup_key for entry in dev_pool.values()}
    if shared_ids or shared_keys:
        raise ContractError(f"pool and dev overlap ({len(shared_ids)} ids, {len(shared_keys)} dedup keys)")

    train_index = index_generations(Path(args.gen_dir))
    dev_index = index_generations(Path(args.dev_gen_dir))
    _check_identities(train_index, dev_index, args.max_seq_length)
    pool_sha = sha256_file(pool_path)
    dev_pool_sha = sha256_file(dev_pool_path)
    if train_index.identity.get("pool_sha256") != pool_sha:
        raise ContractError("--gen-dir was generated from a different pool.jsonl (pool_sha256 mismatch)")
    if dev_index.identity.get("pool_sha256") != dev_pool_sha:
        raise ContractError("--dev-gen-dir was generated from a different dev.jsonl (pool_sha256 mismatch)")
    unknown = sorted(set(train_index.offsets) - set(pool))[:5] + sorted(set(dev_index.offsets) - set(dev_pool))[:5]
    if unknown:
        raise ContractError(f"generation records not in the pool: {unknown}")
    missing_dev = [conversation_id for conversation_id in dev_ids if conversation_id not in dev_index.offsets]
    if missing_dev and not args.allow_incomplete_dev:
        raise ContractError(
            f"{len(missing_dev)} dev rows have no generation (first {missing_dev[0]}); finish the dev generation"
        )

    # Only the contiguous generated prefix of the ranking may feed the nested training prefixes.
    frontier = next((rank for rank, cid in enumerate(pool_ids) if cid not in train_index.offsets), len(pool_ids))
    beyond = sum(1 for cid in train_index.offsets if pool[cid].rank >= frontier)

    sampler = ParitySampler(args.parity_samples)
    dev_samples: list[ParitySample] = []
    stats = {"train": SplitStats(), "dev": SplitStats()}
    open_sinks: dict[int, ParquetSink] = {}
    full_sinks: dict[str, ParquetSink] = {}
    published: dict[str, dict[str, Any]] = {}
    # The whole pool exists only once every rank was generated; otherwise its sink is dropped.
    whole_complete = args.whole_pool and frontier == len(pool_ids)
    whole_sink = ParquetSink(out_dir / ".train_all.parquet.tmp", args.row_group_size) if whole_complete else None
    try:
        kept = 0
        for record, result in _iter_results(
            pool_ids[:frontier],
            train_index,
            pool,
            max_seq_length=args.max_seq_length,
            min_loss_tokens=args.min_loss_tokens,
            tokenizer=tokenizer,
        ):
            stats["train"].add(record, result)
            if result.row is None:
                continue
            sampler.offer(result.row["data_id"], result.views)
            digest_bytes = _row_digest_bytes(result.row)
            for size in prefix_sizes:
                if kept >= size:
                    continue
                if size not in open_sinks:
                    open_sinks[size] = ParquetSink(out_dir / f".train_p{size}.parquet.tmp", args.row_group_size)
                open_sinks[size].add(result.row, digest_bytes)
                if open_sinks[size].rows == size:
                    sink = open_sinks.pop(size)
                    sink.close()
                    full_sinks[f"train_p{size}"] = sink
            if whole_sink is not None:
                whole_sink.add(result.row, digest_bytes)
            kept += 1
        if whole_sink is not None:
            whole_sink.close()
            if kept == 0:
                whole_sink.abort()
            elif f"train_p{kept}" in full_sinks:
                # The whole pool equals a planned prefix: publish that file once.
                whole_sink.abort()
            else:
                full_sinks[f"train_p{kept}"] = whole_sink

        dev_sink = ParquetSink(out_dir / ".dev.parquet.tmp", args.row_group_size)
        full_sinks["dev"] = dev_sink
        for record, result in _iter_results(
            [cid for cid in dev_ids if cid in dev_index.offsets],
            dev_index,
            dev_pool,
            max_seq_length=args.max_seq_length,
            min_loss_tokens=args.min_loss_tokens,
            tokenizer=tokenizer,
        ):
            stats["dev"].add(record, result)
            if result.row is not None:
                dev_samples.append(ParitySample(result.row["data_id"], result.views))
                dev_sink.add(result.row, _row_digest_bytes(result.row))
        dev_sink.close()
        if dev_sink.rows == 0:
            raise ContractError("no dev row survived finalize; inspect the dev generations")

        # Nothing is published before the served prompts are proven equal to the HF template render.
        if args.parity_samples > 0:
            parity = run_parity_check(args.tokenizer, sampler.samples() + dev_samples)
            if parity["status"] != "passed":
                return {"status": "failed", "parity_check": parity}
        else:
            parity = {"status": "skipped", "reason": "--parity-samples 0"}
        for stem, sink in full_sinks.items():
            published[stem] = _publish(sink, out_dir, stem)
    finally:
        for sink in list(open_sinks.values()) + [s for k, s in full_sinks.items() if k not in published]:
            sink.abort()
        if whole_sink is not None and all(sink is not whole_sink for sink in full_sinks.values()):
            whole_sink.abort()

    prefix_report: dict[str, Any] = {}
    for size in prefix_sizes:
        key = f"train_p{size}"
        if key in published:
            prefix_report[str(size)] = {"status": "written", **published[key]}
        else:
            prefix_report[str(size)] = {"status": "unavailable", "kept_rows": kept, "needed": size}
    whole_report: dict[str, Any] | None = None
    if args.whole_pool:
        if whole_complete and f"train_p{kept}" in published:
            prefix_report[str(kept)] = {"status": "written", **published[f"train_p{kept}"]}
            whole_report = {"status": "written", "rows": kept, "prefix": str(kept)}
        else:
            whole_report = {
                "status": "unavailable",
                "kept_rows": kept,
                "contiguous_generated_ranks": frontier,
                "pool_rows": len(pool_ids),
            }
    dev_report = published["dev"]

    return {
        "schema": "qsd_dflash_data_manifest_v1",
        "status": "ok",
        "finalize_version": FINALIZE_VERSION,
        "settings": {
            "max_seq_length": args.max_seq_length,
            "max_row_tokens": args.max_seq_length - 1,
            "min_loss_tokens": args.min_loss_tokens,
            "prefix_sizes": prefix_sizes,
            "eos_token_id": tokenizer.eos_id,
            "think_token_ids": [tokenizer.think_open, tokenizer.think_close],
            "loss_mask": "every generated assistant span incl. its stop token; headers/think block/newlines masked",
        },
        "inputs": {
            "pool": {"file": pool_path.name, "sha256": pool_sha, "rows": len(pool_ids)},
            "dev_pool": {"file": dev_pool_path.name, "sha256": dev_pool_sha, "rows": len(dev_ids)},
            "generations": {"identity": train_index.identity, "shards": train_index.shards},
            "dev_generations": {"identity": dev_index.identity, "shards": dev_index.shards},
            "tokenizer_files": tokenizer.files,
        },
        "frontier": {
            "contiguous_generated_ranks": frontier,
            "records_beyond_frontier": beyond,
            "missing_dev_generations": len(missing_dev),
        },
        "train": stats["train"].report(),
        "dev": stats["dev"].report(),
        "prefixes": prefix_report,
        "whole_pool": whole_report,
        "dev_file": dev_report,
        "disjointness": {"train_dev_id_overlap": 0, "train_dev_dedup_key_overlap": 0},
        "parity_check": parity,
        "script_sha256": sha256_file(__file__),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--gen-dir", required=True, help="generate_onpolicy.py output for pool.jsonl")
    parser.add_argument("--pool", required=True, help="pool.jsonl from prepare_pool.py")
    parser.add_argument("--dev-gen-dir", required=True, help="generate_onpolicy.py output for dev.jsonl")
    parser.add_argument("--dev-pool", help="dev.jsonl (default: next to --pool)")
    parser.add_argument("--prefix-sizes", default="", help="nested training prefixes, e.g. 2000,20000 (the pilot)")
    parser.add_argument("--max-seq-length", type=int, required=True, help="rows keep at most max_seq_length-1 tokens")
    parser.add_argument("--min-loss-tokens", type=int, default=32)
    parser.add_argument("--tokenizer", required=True, help="target model directory (tokenizer files)")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--parity-samples", type=int, default=256, help="train rows checked against the HF template")
    parser.add_argument(
        "--require-prefix", type=int, action="append", default=[], help="fail unless prefix N is written"
    )
    parser.add_argument(
        "--whole-pool",
        action="store_true",
        help="also write every kept row as one prefix once the whole pool is generated (recorded as whole_pool)",
    )
    parser.add_argument("--row-group-size", type=int, default=1024)
    parser.add_argument("--allow-incomplete-dev", action="store_true", help="development runs only")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = finalize(args)
    except ContractError as exc:
        logger.error(f"{exc}")
        return 1
    out_dir = Path(args.out_dir)
    if manifest.get("status") != "ok":
        failure = out_dir / "data_manifest.failed.json"
        failure.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        logger.error(f"chat-template parity check failed; details in {failure}")
        return 1
    missing = [
        size for size in args.require_prefix if manifest["prefixes"].get(str(size), {}).get("status") != "written"
    ]
    target = out_dir / "data_manifest.json"
    tmp = out_dir / ".data_manifest.json.tmp"
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    written = {size: report.get("file") for size, report in manifest["prefixes"].items()}
    logger.info(f"[finalize_parquet] prefixes {written} dev {manifest['dev_file']['file']} -> {target}")
    if missing:
        logger.error(f"required prefixes not available: {missing}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
