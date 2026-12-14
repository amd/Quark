#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Freeze the ranked prompt pool and the disjoint dev set of one DFlash-family algorithm.

Reads a revision-pinned ``data_sources/*.yaml`` manifest; writes ``dev.jsonl``, ``pool.jsonl``, ``pool_manifest.json`` and, with ``--gate-suite-index``, ``gate_hits.jsonl``."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

POOL_FORMAT_VERSION = 1
MANIFEST_VERSION = 1
DEFAULT_REPORT_PREFIXES: tuple[int, ...] = ()

# DeepSpec's role mapping (scripts/data/download_and_split.py) plus the OpenAI names.
USER_ROLES = frozenset({"user", "human"})
ASSISTANT_ROLES = frozenset({"assistant", "gpt", "chatgpt", "bing", "bard", "model"})
SYSTEM_ROLES = frozenset({"system"})

_WHITESPACE = re.compile(r"\s+")
_WORD = re.compile(r"[^\W_]+")
_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_DOMAIN = re.compile(r"^[a-z][a-z0-9_]*$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
# Non-commercial licences (e.g. CC-BY-NC) are rejected for training manifests.
_NON_COMMERCIAL = re.compile(r"(^|[^a-z])nc([^a-z]|$)|non[-_ ]?commercial", re.IGNORECASE)
_WEIGHT_SCALE = 10**9

_TOP_KEYS = frozenset(
    {
        "version",
        "name",
        "algorithm",
        "status",
        "description",
        "notes",
        "quota_mode",
        "drop_rows_with_empty_message",
        "decontamination",
        "sources",
        "excluded_sources",
    }
)
_SOURCE_KEYS = frozenset(
    {
        "name",
        "dataset",
        "revision",
        "split",
        "license",
        "license_notes",
        "notes",
        "files",
        "format",
        "messages_field",
        "role_key",
        "content_key",
        "prompt_fields",
        "prompt_joiner",
        "stratify_field",
        "strata",
        "domain",
        "weight",
        "filters",
    }
)
_DECONTAM_KEYS = frozenset({"mode", "ngram", "min_item_overlap", "short_item_min_words"})


@dataclass(frozen=True)
class FileSpec:
    path: str
    sha256: str | None


@dataclass(frozen=True)
class RowFilter:
    """Keep a row only if ``str(row[field])`` is (``in``) or is not (``not_in``) listed."""

    field: str
    op: str
    values: frozenset[str]

    def keeps(self, row: Mapping[str, Any]) -> bool:
        value = row.get(self.field)
        present = value is not None and str(value) in self.values
        return present if self.op == "in" else not present


@dataclass(frozen=True)
class Stratum:
    """A ranking/quota unit: a whole source, or one value of its ``stratify_field``."""

    name: str
    domain: str
    weight: float | None
    source: str


@dataclass(frozen=True)
class SourceSpec:
    name: str
    dataset: str
    revision: str
    split: str
    license: str
    files: tuple[FileSpec, ...]
    data_format: str
    messages_field: str
    role_key: str
    content_key: str
    prompt_fields: tuple[str, ...]
    prompt_joiner: str
    stratify_field: str | None
    strata: dict[str, Stratum]
    filters: tuple[RowFilter, ...]

    def stratum_for(self, row: Mapping[str, Any]) -> Stratum:
        if self.stratify_field is None:
            return self.strata[self.name]
        value = row.get(self.stratify_field)
        stratum = self.strata.get(str(value)) if value is not None else None
        if stratum is None:
            raise ValueError(
                f"source {self.name!r}: {self.stratify_field}={value!r} is not listed under strata; "
                "map it to a domain in the manifest or exclude it with a filter"
            )
        return stratum

    def columns(self) -> list[str]:
        names = [self.messages_field] if self.data_format == "messages" else list(self.prompt_fields)
        if self.stratify_field is not None:
            names.append(self.stratify_field)
        names.extend(row_filter.field for row_filter in self.filters)
        return list(dict.fromkeys(names))


@dataclass(frozen=True)
class DecontamSpec:
    """How gate-suite overlap is handled: ``record`` hits only, or ``remove`` rows."""

    mode: str
    ngram: int
    min_item_overlap: float
    short_item_min_words: int


@dataclass(frozen=True)
class SourceManifest:
    """Validated version-1 source manifest."""

    name: str
    algorithm: str
    status: str
    quota_mode: str
    drop_rows_with_empty_message: bool
    decontamination: DecontamSpec
    sources: tuple[SourceSpec, ...]
    sha256: str
    raw: dict[str, Any] = field(repr=False)

    @property
    def strata(self) -> list[Stratum]:
        return [stratum for source in self.sources for stratum in source.strata.values()]


def _mapping(value: object, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{context} must be a mapping with string keys")
    return value


def _check_keys(value: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ValueError(f"{context} has unknown fields: {', '.join(unknown)}")


def _string(value: object, context: str, *, pattern: re.Pattern[str] | None = None) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context} must be a non-empty string")
    if pattern is not None and pattern.fullmatch(value) is None:
        raise ValueError(f"{context}={value!r} does not match {pattern.pattern}")
    return value


def _weight(value: object, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{context} must be a positive number")
    return float(value)


def _parse_files(value: object, context: str) -> tuple[FileSpec, ...]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context} must be a non-empty list of {{path, sha256}}")
    files: list[FileSpec] = []
    for index, entry in enumerate(value):
        item = _mapping(entry, f"{context}[{index}]")
        _check_keys(item, frozenset({"path", "sha256"}), f"{context}[{index}]")
        path = _string(item.get("path"), f"{context}[{index}].path")
        pure = PurePosixPath(path)
        if pure.is_absolute() or ".." in pure.parts:
            raise ValueError(f"{context}[{index}].path must be relative to the dataset root")
        if not path.endswith((".parquet", ".jsonl", ".jsonl.gz", ".json")):
            raise ValueError(f"{context}[{index}].path must be a .parquet, .jsonl(.gz) or .json file")
        digest = item.get("sha256")
        files.append(
            FileSpec(path, None if digest is None else _string(digest, f"{context}[{index}].sha256", pattern=_HEX64))
        )
    if len({spec.path for spec in files}) != len(files):
        raise ValueError(f"{context} lists a file twice")
    return tuple(files)


def _parse_filters(value: object, context: str) -> tuple[RowFilter, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{context} must be a list")
    filters: list[RowFilter] = []
    for index, entry in enumerate(value):
        item = _mapping(entry, f"{context}[{index}]")
        _check_keys(item, frozenset({"field", "in", "not_in"}), f"{context}[{index}]")
        ops = [op for op in ("in", "not_in") if op in item]
        if len(ops) != 1:
            raise ValueError(f"{context}[{index}] needs exactly one of 'in' or 'not_in'")
        values = item[ops[0]]
        if not isinstance(values, list) or not values or any(not isinstance(v, str) for v in values):
            raise ValueError(f"{context}[{index}].{ops[0]} must be a non-empty list of strings")
        filters.append(RowFilter(_string(item.get("field"), f"{context}[{index}].field"), ops[0], frozenset(values)))
    return tuple(filters)


def _parse_source(value: object, context: str, quota_mode: str, *, scan_notes: bool = True) -> SourceSpec:
    item = _mapping(value, context)
    _check_keys(item, _SOURCE_KEYS, context)
    name = _string(item.get("name"), f"{context}.name", pattern=_NAME)
    license_name = _string(item.get("license"), f"{context}.license")
    if _NON_COMMERCIAL.search(license_name):
        raise ValueError(f"{context}.license={license_name!r} is non-commercial; such sources are excluded")
    # Constituent licences of a blended dataset are only recorded in the notes, so scan them too (a
    # DFlash2 manifest keeps a reviewed licence caveat there on purpose).
    notes = item.get("license_notes", "")
    if scan_notes and isinstance(notes, str) and _NON_COMMERCIAL.search(notes):
        raise ValueError(f"{context}.license_notes mention a non-commercial licence; such sources are excluded")
    data_format = item.get("format", "messages")
    if data_format not in ("messages", "prompt"):
        raise ValueError(f"{context}.format must be 'messages' or 'prompt'")
    prompt_fields: tuple[str, ...] = ()
    if data_format == "prompt":
        raw_fields = item.get("prompt_fields")
        if not isinstance(raw_fields, list) or not raw_fields:
            raise ValueError(f"{context}.prompt_fields must list the prompt columns of a 'prompt' source")
        prompt_fields = tuple(_string(f, f"{context}.prompt_fields") for f in raw_fields)
    elif "prompt_fields" in item:
        raise ValueError(f"{context}.prompt_fields is only valid for format: prompt")
    joiner = item.get("prompt_joiner", "\n\n")
    if not isinstance(joiner, str):
        raise ValueError(f"{context}.prompt_joiner must be a string")

    stratify_field = item.get("stratify_field")
    strata: dict[str, Stratum] = {}
    if stratify_field is not None:
        stratify_field = _string(stratify_field, f"{context}.stratify_field")
        if "domain" in item or "weight" in item:
            raise ValueError(f"{context}: with stratify_field, put domain/weight under strata")
        raw_strata = _mapping(item.get("strata"), f"{context}.strata")
        if not raw_strata:
            raise ValueError(f"{context}.strata must not be empty")
        for stratum_name, spec in raw_strata.items():
            spec_map = _mapping(spec, f"{context}.strata[{stratum_name!r}]")
            _check_keys(spec_map, frozenset({"domain", "weight"}), f"{context}.strata[{stratum_name!r}]")
            strata[stratum_name] = Stratum(
                name=_string(stratum_name, f"{context}.strata key"),
                domain=_string(spec_map.get("domain"), f"{context}.strata[{stratum_name!r}].domain", pattern=_DOMAIN),
                weight=None
                if "weight" not in spec_map
                else _weight(spec_map["weight"], f"{context}.strata[{stratum_name!r}].weight"),
                source=name,
            )
    else:
        if "strata" in item:
            raise ValueError(f"{context}.strata needs stratify_field")
        strata[name] = Stratum(
            name=name,
            domain=_string(item.get("domain"), f"{context}.domain", pattern=_DOMAIN),
            weight=None if "weight" not in item else _weight(item["weight"], f"{context}.weight"),
            source=name,
        )
    for stratum in strata.values():
        if quota_mode == "weights" and stratum.weight is None:
            raise ValueError(f"{context}: quota_mode weights needs a weight for stratum {stratum.name!r}")
        if quota_mode == "proportional" and stratum.weight is not None:
            raise ValueError(f"{context}: quota_mode proportional derives weights; remove weight from {stratum.name!r}")

    return SourceSpec(
        name=name,
        dataset=_string(item.get("dataset"), f"{context}.dataset"),
        revision=_string(item.get("revision"), f"{context}.revision (a full 40-hex commit)", pattern=_HEX40),
        split=_string(item.get("split", "train"), f"{context}.split"),
        license=license_name,
        files=_parse_files(item.get("files"), f"{context}.files"),
        data_format=data_format,
        messages_field=_string(item.get("messages_field", "messages"), f"{context}.messages_field"),
        role_key=_string(item.get("role_key", "role"), f"{context}.role_key"),
        content_key=_string(item.get("content_key", "content"), f"{context}.content_key"),
        prompt_fields=prompt_fields,
        prompt_joiner=joiner,
        stratify_field=stratify_field,
        strata=strata,
        filters=_parse_filters(item.get("filters"), f"{context}.filters"),
    )


def parse_source_manifest(value: object, *, sha256: str = "") -> SourceManifest:
    top = _mapping(value, "source manifest")
    _check_keys(top, _TOP_KEYS, "source manifest")
    if top.get("version") != MANIFEST_VERSION:
        raise ValueError(f"source manifest version must be {MANIFEST_VERSION}")
    algorithm = top.get("algorithm")
    if algorithm not in ("dspark", "dflash2"):
        raise ValueError("source manifest algorithm must be 'dspark' or 'dflash2'")
    status = top.get("status")
    if status not in ("frozen", "draft"):
        raise ValueError("source manifest status must be 'frozen' or 'draft'")
    quota_mode = top.get("quota_mode")
    if quota_mode not in ("proportional", "weights"):
        raise ValueError("source manifest quota_mode must be 'proportional' or 'weights'")
    drop_empty = top.get("drop_rows_with_empty_message", True)
    if not isinstance(drop_empty, bool):
        raise ValueError("drop_rows_with_empty_message must be a boolean")

    decontam = _mapping(top.get("decontamination"), "decontamination")
    _check_keys(decontam, _DECONTAM_KEYS, "decontamination")
    mode = decontam.get("mode")
    if mode not in ("record", "remove"):
        raise ValueError("decontamination.mode must be 'record' or 'remove'")
    ngram = decontam.get("ngram", 13)
    if isinstance(ngram, bool) or not isinstance(ngram, int) or ngram < 5:
        raise ValueError("decontamination.ngram must be an integer >= 5")
    overlap = decontam.get("min_item_overlap", 0.5)
    if isinstance(overlap, bool) or not isinstance(overlap, int | float) or not 0 < overlap <= 1:
        raise ValueError("decontamination.min_item_overlap must be in (0, 1]")
    short_words = decontam.get("short_item_min_words", 8)
    if isinstance(short_words, bool) or not isinstance(short_words, int) or not 1 <= short_words <= ngram:
        raise ValueError("decontamination.short_item_min_words must be an integer in [1, ngram]")

    raw_sources = top.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("source manifest sources must be a non-empty list")
    sources = tuple(
        _parse_source(entry, f"sources[{i}]", quota_mode, scan_notes=algorithm != "dflash2")
        for i, entry in enumerate(raw_sources)
    )
    if len({source.name for source in sources}) != len(sources):
        raise ValueError("source names must be unique")
    stratum_names = [stratum for source in sources for stratum in source.strata]
    duplicates = sorted(name for name, count in Counter(stratum_names).items() if count > 1)
    if duplicates:
        raise ValueError(f"stratum names must be unique across sources: {', '.join(duplicates)}")
    if quota_mode == "weights":
        total = sum(stratum.weight or 0.0 for source in sources for stratum in source.strata.values())
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError(f"stratum weights must sum to 1, got {total:.12g}")

    return SourceManifest(
        name=_string(top.get("name"), "name", pattern=_NAME),
        algorithm=str(algorithm),
        status=str(status),
        quota_mode=str(quota_mode),
        drop_rows_with_empty_message=drop_empty,
        decontamination=DecontamSpec(str(mode), ngram, float(overlap), short_words),
        sources=sources,
        sha256=sha256,
        raw=dict(top),
    )


def load_source_manifest(path: str | Path) -> SourceManifest:
    data = Path(path).read_bytes()
    try:
        value = yaml.safe_load(data.decode("utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: invalid YAML") from exc
    return parse_source_manifest(value, sha256=hashlib.sha256(data).hexdigest())


def normalize_text(text: str) -> str:
    """Return the NFKC, whitespace-folded form used only for dedup keys."""
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", text)).strip()


def dedup_key(first_user_turn: str) -> str:
    """Return the group key of a conversation: sha256 of its normalized first user turn."""
    return hashlib.sha256(normalize_text(first_user_turn).encode("utf-8")).hexdigest()


def rank_key(seed: int, stratum: str, key: str) -> str:
    """Return the within-stratum ranking key ``sha256(seed|stratum|dedup_key)``."""
    return hashlib.sha256(f"{seed}|{stratum}|{key}".encode()).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_user_turns(
    row: Mapping[str, Any], source: SourceSpec, *, drop_empty_message: bool
) -> tuple[list[str] | None, str | None, bool]:
    """Return ``(user_turns, drop_reason, had_system_turn)`` for one source row.

    User turns are verbatim; system turns are skipped (no system prompt is used) but flagged for counting."""
    if source.data_format == "prompt":
        parts = [row.get(name) for name in source.prompt_fields]
        if any(part is not None and not isinstance(part, str) for part in parts):
            return None, "non_text_content", False
        text = source.prompt_joiner.join(part for part in parts if isinstance(part, str) and part.strip())
        if not text.strip():
            return None, "blank_user_turn", False
        return [text], None, False

    messages = row.get(source.messages_field)
    if not isinstance(messages, list) or not messages:
        return None, "no_messages", False
    user_turns: list[str] = []
    had_system = False
    for message in messages:
        if not isinstance(message, Mapping):
            return None, "malformed_message", had_system
        role = str(message.get(source.role_key) or "").strip().lower()
        if role in SYSTEM_ROLES:
            had_system = True
            continue
        if role not in USER_ROLES and role not in ASSISTANT_ROLES:
            return None, "unsupported_role", had_system
        content = message.get(source.content_key)
        if content is None or content == "":
            if drop_empty_message:
                return None, "empty_message", had_system
            if role in USER_ROLES:
                return None, "blank_user_turn", had_system
            continue
        if not isinstance(content, str):
            return None, "non_text_content", had_system
        if role in USER_ROLES:
            if not content.strip():
                return None, "blank_user_turn", had_system
            user_turns.append(content)
        elif not user_turns:
            return None, "first_message_not_user", had_system
    if not user_turns:
        return None, "no_user_turn", had_system
    return user_turns, None, had_system


def _iter_parquet(path: Path, columns: Sequence[str]) -> Iterator[Mapping[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depends on the image
        raise ImportError("parquet sources need pyarrow; run inside the DFlash-family image") from exc
    parquet = pq.ParquetFile(str(path))
    available = set(parquet.schema_arrow.names)
    missing = [name for name in columns if name not in available]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}; available: {sorted(available)}")
    for batch in parquet.iter_batches(batch_size=8192, columns=list(columns)):
        yield from batch.to_pylist()


def _iter_jsonl(path: Path) -> Iterator[Mapping[str, Any]]:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number}: each row must be a JSON object")
            yield value


def _iter_json(path: Path) -> Iterator[Mapping[str, Any]]:
    with open(path, encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, list):
        raise ValueError(f"{path}: a .json source must hold a list of row objects")
    for index, row in enumerate(value):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: row {index} is not an object")
        yield row


def iter_file_rows(path: Path, columns: Sequence[str]) -> Iterator[Mapping[str, Any]]:
    """Yield the rows of one parquet, JSONL (optionally gzip) or JSON-array file in file order."""
    name = path.name
    if name.endswith(".parquet"):
        return _iter_parquet(path, columns)
    if name.endswith((".jsonl", ".jsonl.gz")):
        return _iter_jsonl(path)
    if name.endswith(".json"):
        return _iter_json(path)
    raise ValueError(f"{path}: unsupported data file type")


def resolve_source_file(
    source: SourceSpec,
    spec: FileSpec,
    *,
    local_roots: Mapping[str, Path],
    download_dir: str | None,
) -> Path:
    """Return a verified local copy of one pinned file (local root first, else the Hub)."""
    root = local_roots.get(source.name)
    if root is not None:
        candidates = [root / spec.path, root / PurePosixPath(spec.path).name]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
        if path is None:
            raise FileNotFoundError(f"{source.name}: {spec.path} not found under --local-source root {root}")
    else:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:  # pragma: no cover - depends on the image
            raise ImportError(
                "downloading sources needs huggingface_hub; run inside the DFlash-family image "
                "or pass --local-source NAME=DIR"
            ) from exc
        path = Path(
            hf_hub_download(
                repo_id=source.dataset,
                filename=spec.path,
                repo_type="dataset",
                revision=source.revision,
                cache_dir=download_dir,
            )
        )
    return path


@dataclass(frozen=True)
class GateItem:
    task: str
    item: str
    words: tuple[str, ...]
    exact: str


@dataclass
class GateIndex:
    """N-gram and exact-match index over the gate-suite prompts."""

    items: list[GateItem]
    ngram: int
    min_overlap: float
    short_min_words: int
    sha256: str
    files: list[dict[str, Any]]
    grams: dict[tuple[str, ...], list[int]] = field(default_factory=dict)
    gram_counts: dict[int, int] = field(default_factory=dict)
    short: dict[tuple[str, ...], list[int]] = field(default_factory=dict)
    short_first: dict[str, set[int]] = field(default_factory=dict)
    exact: dict[str, list[int]] = field(default_factory=dict)

    @property
    def content_sha256(self) -> str:
        """sha256 over the sorted per-file sha256 lines: the identity of the indexed prompts, wherever they sit."""
        return hashlib.sha256("".join(sorted(f"{entry['sha256']}\n" for entry in self.files)).encode()).hexdigest()

    def binding(self) -> dict[str, Any]:
        """The ``gate_index`` record of ``pool_manifest.json``."""
        return {"sha256": self.content_sha256, "files": {entry["path"]: entry["sha256"] for entry in self.files}}

    def __post_init__(self) -> None:
        n = self.ngram
        for index, item in enumerate(self.items):
            if item.exact:
                self.exact.setdefault(item.exact, []).append(index)
            words = item.words
            if len(words) >= n:
                distinct = {words[i : i + n] for i in range(len(words) - n + 1)}
                self.gram_counts[index] = len(distinct)
                for gram in distinct:
                    self.grams.setdefault(gram, []).append(index)
            elif len(words) >= self.short_min_words:
                self.short.setdefault(words, []).append(index)
                self.short_first.setdefault(words[0], set()).add(len(words))

    def match(self, texts: Sequence[str]) -> list[tuple[int, str, float]]:
        """Return ``(item_index, kind, overlap)`` for every gate item the texts hit."""
        n = self.ngram
        found: dict[int, set[tuple[str, ...]]] = defaultdict(set)
        hits: dict[int, tuple[str, float]] = {}
        for text in texts:
            exact = normalize_text(text).casefold()
            for index in self.exact.get(exact, ()):
                hits[index] = ("exact", 1.0)
            words = _WORD.findall(unicodedata.normalize("NFKC", text).casefold())
            for i in range(len(words) - n + 1):
                gram = tuple(words[i : i + n])
                for index in self.grams.get(gram, ()):
                    found[index].add(gram)
            if self.short:
                for i, word in enumerate(words):
                    for length in self.short_first.get(word, ()):
                        for index in self.short.get(tuple(words[i : i + length]), ()):
                            hits.setdefault(index, ("contains", 1.0))
        for index, grams in found.items():
            overlap = len(grams) / self.gram_counts[index]
            if overlap >= self.min_overlap and index not in hits:
                hits[index] = ("ngram", round(overlap, 6))
        return [(index, kind, overlap) for index, (kind, overlap) in sorted(hits.items())]


def _gate_texts(row: Mapping[str, Any]) -> list[str]:
    turns = row.get("turns")
    if isinstance(turns, list):
        return [turn for turn in turns if isinstance(turn, str) and turn.strip()]
    for key in ("prompt", "question", "text", "problem"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return [value]
    for key in ("messages", "conversations"):
        messages = row.get(key)
        if isinstance(messages, list):
            texts: list[str] = []
            for message in messages:
                if isinstance(message, Mapping):
                    role = str(message.get("role") or message.get("from") or "").lower()
                    content = message.get("content", message.get("value"))
                    if role in USER_ROLES and isinstance(content, str) and content.strip():
                        texts.append(content)
            return texts
    return []


# Spec-Bench rows (``question_id``, ``category``, ``turns``): the eight MT-bench categories form one task, as in
# gate_suite.py (kept in sync by hand: the scripts run standalone in their containers).
SPEC_BENCH_MT_BENCH = frozenset(
    {"writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"}
)
SPEC_BENCH_CATEGORIES = SPEC_BENCH_MT_BENCH | {"translation", "summarization", "qa", "math_reasoning", "rag"}


def _spec_bench_item(row: Mapping[str, Any]) -> tuple[str, str] | None:
    """``(task, item id)`` of a Spec-Bench question row, else ``None``."""
    category, question_id = row.get("category"), row.get("question_id")
    if category not in SPEC_BENCH_CATEGORIES or not isinstance(question_id, int) or isinstance(question_id, bool):
        return None
    task = "mt_bench" if category in SPEC_BENCH_MT_BENCH else str(category)
    return task, f"{task}/{question_id:05d}"


def _index_files(root: Path) -> list[Path]:
    if root.is_dir() and (root / "gate_suite.jsonl").is_file():
        return [root / "gate_suite.jsonl"]
    if root.is_dir():
        files = sorted(p for p in root.rglob("*.jsonl") if p.is_file())
    elif root.is_file():
        files = [root]
    else:
        raise FileNotFoundError(f"gate-suite index not found: {root}")
    if not files:
        raise ValueError(f"gate-suite index {root} contains no .jsonl files")
    return files


def load_gate_index(path: str | Path | Sequence[str | Path], spec: DecontamSpec) -> GateIndex:
    """Load evaluation-suite prompts from JSONL files or directories of fetched suite sources (one or several).

    Every registered suite can be indexed at once, so the pool stays clean for whichever suite evaluates it.
    Prompts come from ``turns``, ``prompt``/``question``/``text``/``problem`` or ``messages``/``conversations``; a
    Spec-Bench row is filed under its task (MT-bench categories -> ``mt_bench``) with every turn indexed."""
    roots = [Path(path)] if isinstance(path, str | Path) else [Path(item) for item in path]
    if not roots:
        raise ValueError("no gate-suite index given")
    items: list[GateItem] = []
    seen: set[tuple[str, str]] = set()
    file_records: list[dict[str, Any]] = []
    for root in roots:
        files = _index_files(root)
        walked = root.is_dir() and files != [root / "gate_suite.jsonl"]
        for file_path in files:
            relative = file_path.relative_to(root).as_posix() if walked else file_path.name
            if len(roots) > 1:
                relative = f"{root.name}/{relative}"
            default_task = Path(relative).name[: -len(".jsonl")]
            count = 0
            for line_number, row in enumerate(_iter_jsonl(file_path)):
                spec_bench = _spec_bench_item(row)
                if spec_bench is not None:
                    task, item_id = spec_bench
                else:
                    task = str(row.get("task") or default_task)
                    item_id = str(row.get("row_id", row.get("id", line_number)))
                for turn_index, text in enumerate(_gate_texts(row)):
                    label = item_id if turn_index == 0 else f"{item_id}#turn{turn_index}"
                    if (task, label) in seen:
                        continue
                    seen.add((task, label))
                    words = tuple(_WORD.findall(unicodedata.normalize("NFKC", text).casefold()))
                    items.append(GateItem(task, label, words, normalize_text(text).casefold()))
                    count += 1
            file_records.append({"path": relative, "sha256": sha256_file(file_path), "items": count})
    if not items:
        raise ValueError(f"gate-suite index {', '.join(map(str, roots))} has no prompt text")
    combined = hashlib.sha256(json.dumps(file_records, sort_keys=True).encode()).hexdigest()
    return GateIndex(
        items=items,
        ngram=spec.ngram,
        min_overlap=spec.min_item_overlap,
        short_min_words=spec.short_item_min_words,
        sha256=combined,
        files=file_records,
    )


@dataclass
class Candidate:
    stratum: str
    source: str
    source_row: int
    dedup_key: str
    user_turns: tuple[str, ...]


def _rank_key_of(seed: int, stratum: str) -> Callable[[Candidate], str]:
    def key(candidate: Candidate) -> str:
        return rank_key(seed, stratum, candidate.dedup_key)

    return key


def _integer_weights(weights: Mapping[str, float]) -> dict[str, int]:
    scaled = {name: round(weight * _WEIGHT_SCALE) for name, weight in weights.items()}
    if any(value <= 0 for value in scaled.values()):
        raise ValueError("every stratum weight must be at least 1e-9")
    return scaled


def largest_remainder(total: int, weights: Mapping[str, int]) -> dict[str, int]:
    """Split ``total`` over integer ``weights`` by the largest-remainder method (name breaks ties)."""
    weight_sum = sum(weights.values())
    if weight_sum <= 0:
        raise ValueError("cannot allocate quotas over zero weight")
    base = {name: total * weight // weight_sum for name, weight in weights.items()}
    remainders = {name: total * weight % weight_sum for name, weight in weights.items()}
    rest = total - sum(base.values())
    for name in sorted(weights, key=lambda key: (-remainders[key], key))[:rest]:
        base[name] += 1
    return base


def interleave(quotas: Mapping[str, int], weights: Mapping[str, int], order: Sequence[str]) -> list[str]:
    """Return the stratum of every rank so that every prefix tracks the target mix.

    Smooth weighted round-robin in exact integer arithmetic; manifest order breaks ties."""
    active = [name for name in order if quotas.get(name, 0) > 0]
    weight_sum = sum(weights[name] for name in active)
    taken = dict.fromkeys(active, 0)
    schedule: list[str] = []
    for rank in range(sum(quotas[name] for name in active)):
        best = ""
        best_deficit = 0
        for name in active:
            if taken[name] >= quotas[name]:
                continue
            deficit = weights[name] * (rank + 1) - taken[name] * weight_sum
            if not best or deficit > best_deficit:
                best, best_deficit = name, deficit
        taken[best] += 1
        schedule.append(best)
    return schedule


@dataclass
class BuildResult:
    pool: list[dict[str, Any]]
    dev: list[dict[str, Any]]
    manifest: dict[str, Any]
    gate_hits: list[dict[str, Any]]


def _row_record(candidate: Candidate, rank: int, sources: Mapping[str, SourceSpec]) -> dict[str, Any]:
    source = sources[candidate.source]
    return {
        "id": f"{candidate.source}:{candidate.source_row}",
        "rank": rank,
        "source": candidate.stratum,
        "dataset": source.dataset,
        "source_revision": source.revision,
        "source_row": candidate.source_row,
        "domain": source.strata[candidate.stratum].domain,
        "dedup_key": candidate.dedup_key,
        "user_turns": list(candidate.user_turns),
    }


def build_pool(
    manifest: SourceManifest,
    *,
    pool_size: int,
    dev_size: int,
    seed: int,
    local_roots: Mapping[str, Path] | None = None,
    download_dir: str | None = None,
    gate_index: GateIndex | None = None,
    max_rows_per_source: int | None = None,
    max_files_per_source: int | None = None,
    allow_shortfall: bool = False,
    allow_no_decontamination: bool = False,
    report_prefixes: Sequence[int] = DEFAULT_REPORT_PREFIXES,
    whole_pool: bool = False,
) -> BuildResult:
    """Read every pinned source, filter, dedup, decontaminate and rank; return rows and manifest.

    ``whole_pool`` puts every surviving non-dev row into the pool; fails unless that is exactly ``pool_size`` rows."""
    if pool_size <= 0 or dev_size < 0:
        raise ValueError("--pool-size must be positive and --dev-size non-negative")
    if manifest.decontamination.mode == "remove" and gate_index is None and not allow_no_decontamination:
        raise ValueError(
            f"{manifest.name} removes gate-suite near-duplicates (decontamination.mode: remove); "
            "pass --gate-suite-index with the frozen gate suite"
        )
    roots = dict(local_roots or {})

    candidates: list[Candidate] = []
    owner: dict[str, str] = {}
    source_reports: list[dict[str, Any]] = []
    drops_total: Counter[str] = Counter()
    for source in manifest.sources:
        drops: Counter[str] = Counter()
        file_reports: list[dict[str, Any]] = []
        rows_read = accepted = system_rows = 0
        cross_duplicates = 0
        files = source.files if max_files_per_source is None else source.files[:max_files_per_source]
        columns = source.columns()
        for spec in files:
            if max_rows_per_source is not None and rows_read >= max_rows_per_source:
                break
            path = resolve_source_file(source, spec, local_roots=roots, download_dir=download_dir)
            digest = sha256_file(path)
            if spec.sha256 is not None and digest != spec.sha256:
                raise ValueError(
                    f"{source.name}: {spec.path} has sha256 {digest}, but the manifest pins {spec.sha256}; "
                    "delete the cached copy and download the pinned revision again"
                )
            file_rows = 0
            for row in iter_file_rows(path, columns):
                if max_rows_per_source is not None and rows_read >= max_rows_per_source:
                    break
                source_row = rows_read
                rows_read += 1
                file_rows += 1
                if not all(row_filter.keeps(row) for row_filter in source.filters):
                    drops["filtered_out"] += 1
                    continue
                stratum = source.stratum_for(row)
                turns, reason, had_system = extract_user_turns(
                    row, source, drop_empty_message=manifest.drop_rows_with_empty_message
                )
                system_rows += int(had_system)
                if turns is None:
                    drops[str(reason)] += 1
                    continue
                key = dedup_key(turns[0])
                previous = owner.get(key)
                if previous is not None:
                    drops["duplicate_first_turn"] += 1
                    cross_duplicates += int(previous != stratum.name)
                    continue
                owner[key] = stratum.name
                candidates.append(Candidate(stratum.name, source.name, source_row, key, tuple(turns)))
                accepted += 1
            file_reports.append(
                {"path": spec.path, "sha256": digest, "pinned": spec.sha256 is not None, "rows": file_rows}
            )
            logger.info(f"[prepare_pool] {source.name}: {spec.path} rows={file_rows}")
        drops_total.update(drops)
        source_reports.append(
            {
                "name": source.name,
                "dataset": source.dataset,
                "revision": source.revision,
                "split": source.split,
                "license": source.license,
                "files": file_reports,
                "files_skipped": len(source.files) - len(files),
                "rows_read": rows_read,
                "accepted": accepted,
                "rows_with_system_turn_skipped": system_rows,
                "drops": dict(sorted(drops.items())),
                "duplicates_owned_by_other_stratum": cross_duplicates,
            }
        )

    decontam_report: dict[str, Any] = {
        "mode": manifest.decontamination.mode,
        "ngram": manifest.decontamination.ngram,
        "min_item_overlap": manifest.decontamination.min_item_overlap,
        "short_item_min_words": manifest.decontamination.short_item_min_words,
        "status": "not_run",
    }
    gate_hits: list[dict[str, Any]] = []
    if gate_index is not None and manifest.decontamination.mode == "remove":
        kept: list[Candidate] = []
        removed_by_task: Counter[str] = Counter()
        removed_by_stratum: Counter[str] = Counter()
        for candidate in candidates:
            hits = gate_index.match(candidate.user_turns)
            if hits:
                drops_total["gate_suite_contamination"] += 1
                removed_by_stratum[candidate.stratum] += 1
                for task in {gate_index.items[index].task for index, _, _ in hits}:
                    removed_by_task[task] += 1
                for index, kind, overlap in hits:
                    item = gate_index.items[index]
                    gate_hits.append(
                        {
                            "id": f"{candidate.source}:{candidate.source_row}",
                            "split": "removed",
                            "task": item.task,
                            "item": item.item,
                            "kind": kind,
                            "overlap": overlap,
                        }
                    )
                continue
            kept.append(candidate)
        candidates = kept
        decontam_report.update(
            {
                "status": "removed",
                "rows_removed": sum(removed_by_stratum.values()),
                "rows_removed_by_stratum": dict(sorted(removed_by_stratum.items())),
                "rows_removed_by_task": dict(sorted(removed_by_task.items())),
            }
        )
    elif manifest.decontamination.mode == "remove":
        decontam_report["status"] = "skipped_by_flag"

    order = [stratum.name for stratum in manifest.strata]
    ranked: dict[str, list[Candidate]] = {name: [] for name in order}
    for candidate in candidates:
        ranked[candidate.stratum].append(candidate)
    for name, members in ranked.items():
        members.sort(key=_rank_key_of(seed, name))
    available = {name: len(members) for name, members in ranked.items()}
    if manifest.quota_mode == "weights":
        weights = _integer_weights({s.name: float(s.weight or 0.0) for s in manifest.strata})
    else:
        weights = {name: count for name, count in available.items() if count > 0}
        if not weights:
            raise ValueError("no rows survived filtering; check the manifest and the data files")
    for name in order:
        weights.setdefault(name, 0)
    positive = {name: weight for name, weight in weights.items() if weight > 0}

    dev_quota = largest_remainder(dev_size, positive) if dev_size else dict.fromkeys(positive, 0)
    if whole_pool:
        if manifest.quota_mode != "proportional":
            raise ValueError("--whole-pool needs quota_mode: proportional (the pool mix is the data's own)")
        pool_quota = {name: available[name] - dev_quota.get(name, 0) for name in positive}
        if sum(pool_quota.values()) != pool_size:
            raise ValueError(
                f"--whole-pool: {sum(available.values())} rows survive filtering and dedup, so the pool outside the "
                f"{dev_size}-row dev set holds {sum(pool_quota.values())} rows, not --pool-size {pool_size}; the "
                "pinned source data or the filters changed"
            )
    else:
        pool_quota = largest_remainder(pool_size, positive)
    shortfalls = {
        name: dev_quota.get(name, 0) + pool_quota.get(name, 0) - available[name]
        for name in positive
        if dev_quota.get(name, 0) + pool_quota.get(name, 0) > available[name]
    }
    if shortfalls and not allow_shortfall:
        detail = ", ".join(
            f"{name}: needs {dev_quota.get(name, 0) + pool_quota.get(name, 0)}, has {available[name]}"
            for name in sorted(shortfalls)
        )
        raise ValueError(
            f"not enough rows for dev {dev_size} + pool {pool_size} ({detail}); lower --pool-size, "
            "rebalance the stratum weights or add sources"
        )
    if shortfalls:
        # Development runs on a slice: keep the dev quota whole and shrink the pool.
        for name in shortfalls:
            dev_quota[name] = min(dev_quota.get(name, 0), available[name])
            pool_quota[name] = available[name] - dev_quota[name]

    # Dev takes the top of every stratum. It must never contain a gate-suite prompt, even when the
    # pool only records overlap (mode "record"); a skipped row stays eligible for the pool.
    screen_dev = gate_index is not None and manifest.decontamination.mode == "record"
    dev_members: dict[str, list[Candidate]] = {}
    pool_members: dict[str, list[Candidate]] = {}
    dev_skipped: Counter[str] = Counter()
    for name in order:
        want = dev_quota.get(name, 0)
        picked: list[Candidate] = []
        rest: list[Candidate] = []
        for member in ranked[name]:
            if len(picked) < want:
                if screen_dev and gate_index is not None and gate_index.match(member.user_turns):
                    dev_skipped[name] += 1
                    rest.append(member)
                    continue
                picked.append(member)
            else:
                rest.append(member)
        if len(picked) < want:
            raise ValueError(f"stratum {name!r} has too few gate-suite-clean rows for its dev quota {want}")
        dev_members[name] = picked
        pool_members[name] = rest

    dev_schedule = interleave(dev_quota, positive, order)
    pool_schedule = interleave(pool_quota, positive, order)
    by_name = {source.name: source for source in manifest.sources}
    cursor = dict.fromkeys(order, 0)
    dev_rows: list[dict[str, Any]] = []
    for rank, name in enumerate(dev_schedule):
        dev_rows.append(_row_record(dev_members[name][cursor[name]], rank, by_name))
        cursor[name] += 1
    cursor = dict.fromkeys(order, 0)
    pool_rows: list[dict[str, Any]] = []
    for rank, name in enumerate(pool_schedule):
        pool_rows.append(_row_record(pool_members[name][cursor[name]], rank, by_name))
        cursor[name] += 1
    if {row["dedup_key"] for row in dev_rows} & {row["dedup_key"] for row in pool_rows}:
        raise AssertionError("dev and pool share a dedup key; this is a bug")

    if gate_index is not None and manifest.decontamination.mode == "record":
        hit_rows: Counter[str] = Counter()
        hit_items: dict[str, set[str]] = defaultdict(set)
        for split, split_rows in (("dev", dev_rows), ("pool", pool_rows)):
            for row in split_rows:
                hits = gate_index.match(row["user_turns"])
                if hits:
                    hit_rows[split] += 1
                for index, kind, overlap in hits:
                    item = gate_index.items[index]
                    hit_items[item.task].add(item.item)
                    gate_hits.append(
                        {
                            "id": row["id"],
                            "split": split,
                            "rank": row["rank"],
                            "task": item.task,
                            "item": item.item,
                            "kind": kind,
                            "overlap": overlap,
                        }
                    )
        decontam_report.update(
            {
                "status": "recorded",
                "dev_rows_skipped_for_gate_hits": dict(sorted(dev_skipped.items())),
                "rows_with_hits": dict(sorted(hit_rows.items())),
                "items_hit_by_task": {task: sorted(items) for task, items in sorted(hit_items.items())},
            }
        )
    if gate_index is not None:
        items_by_task = Counter(item.task for item in gate_index.items)
        decontam_report["index"] = {
            "sha256": gate_index.sha256,
            "files": gate_index.files,
            "items_by_task": dict(sorted(items_by_task.items())),
        }

    strata_report: dict[str, Any] = {}
    for stratum in manifest.strata:
        name = stratum.name
        strata_report[name] = {
            "source": stratum.source,
            "domain": stratum.domain,
            "weight": stratum.weight if manifest.quota_mode == "weights" else None,
            "available": available[name],
            "dev": dev_quota.get(name, 0),
            "pool": pool_quota.get(name, 0),
            "pool_share": round(pool_quota.get(name, 0) / max(len(pool_rows), 1), 6),
        }
    domains: dict[str, Counter[str]] = defaultdict(Counter)
    for split, split_rows in (("dev", dev_rows), ("pool", pool_rows)):
        for row in split_rows:
            domains[row["domain"]][split] += 1
    prefixes: dict[str, Any] = {}
    for size in sorted({size for size in report_prefixes if 0 < size <= len(pool_rows)} | {len(pool_rows)}):
        prefixes[str(size)] = {
            "by_source": dict(sorted(Counter(row["source"] for row in pool_rows[:size]).items())),
            "by_domain": dict(sorted(Counter(row["domain"] for row in pool_rows[:size]).items())),
            "multi_turn_rows": sum(1 for row in pool_rows[:size] if len(row["user_turns"]) > 1),
        }

    manifest_report: dict[str, Any] = {
        "schema": "qsd_dflash_pool_manifest_v1",
        "pool_format_version": POOL_FORMAT_VERSION,
        "source_manifest": {
            "name": manifest.name,
            "algorithm": manifest.algorithm,
            "status": manifest.status,
            "sha256": manifest.sha256,
            "quota_mode": manifest.quota_mode,
            "drop_rows_with_empty_message": manifest.drop_rows_with_empty_message,
        },
        "settings": {
            "seed": seed,
            "pool_size_requested": pool_size,
            "dev_size_requested": dev_size,
            "dedup_key": "sha256(NFKC + whitespace-folded first user turn)",
            "rank_key": "sha256(seed|source|dedup_key)",
            "max_rows_per_source": max_rows_per_source,
            "max_files_per_source": max_files_per_source,
            "allow_shortfall": allow_shortfall,
            "whole_pool": whole_pool,
            "production": max_rows_per_source is None and max_files_per_source is None and not shortfalls,
        },
        "counts": {
            "rows_read": sum(report["rows_read"] for report in source_reports),
            "candidates": len(candidates),
            "pool": len(pool_rows),
            "dev": len(dev_rows),
            "pool_multi_turn": sum(1 for row in pool_rows if len(row["user_turns"]) > 1),
            "pool_user_turns": sum(len(row["user_turns"]) for row in pool_rows),
        },
        "drop_reasons": dict(sorted(drops_total.items())),
        "shortfalls": dict(sorted(shortfalls.items())),
        "sources": source_reports,
        "strata": strata_report,
        "domains": {name: dict(sorted(counts.items())) for name, counts in sorted(domains.items())},
        "prefixes": prefixes,
        "decontamination": decontam_report,
        # What the pool was decontaminated against; the orchestrator refuses to reuse it for another index.
        "gate_index": None if gate_index is None else gate_index.binding(),
    }
    return BuildResult(pool=pool_rows, dev=dev_rows, manifest=manifest_report, gate_hits=gate_hits)


def _write_jsonl_atomic(path: Path, rows: Iterable[Mapping[str, Any]]) -> tuple[str, int]:
    tmp = path.with_name(f".{path.name}.tmp")
    digest = hashlib.sha256()
    count = 0
    with open(tmp, "wb") as handle:
        for row in rows:
            line = (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode("utf-8")
            handle.write(line)
            digest.update(line)
            count += 1
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return digest.hexdigest(), count


def write_outputs(result: BuildResult, out_dir: Path, *, script_sha256: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Any] = {}
    for name, rows in (("dev.jsonl", result.dev), ("pool.jsonl", result.pool)):
        digest, count = _write_jsonl_atomic(out_dir / name, rows)
        files[name] = {"sha256": digest, "rows": count}
    if result.gate_hits or result.manifest["decontamination"]["status"] in ("recorded", "removed"):
        digest, count = _write_jsonl_atomic(out_dir / "gate_hits.jsonl", result.gate_hits)
        files["gate_hits.jsonl"] = {"sha256": digest, "rows": count}
    manifest = dict(result.manifest)
    manifest["files"] = files
    manifest["script_sha256"] = script_sha256
    target = out_dir / "pool_manifest.json"
    tmp = target.with_name(".pool_manifest.json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, target)
    return target


def _parse_local_roots(values: Sequence[str]) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for value in values:
        name, sep, directory = value.partition("=")
        if not sep or not name or not directory:
            raise ValueError(f"--local-source expects NAME=DIR, got {value!r}")
        roots[name] = Path(directory).expanduser()
    return roots


def _parse_sizes(value: str) -> list[int]:
    sizes = [int(part) for part in value.split(",") if part.strip()]
    if any(size <= 0 for size in sizes):
        raise ValueError("prefix sizes must be positive")
    return sizes


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--source-manifest", required=True, help="data_sources/*.yaml")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--pool-size", type=int, required=True, help="ranked pool rows (600k + ~3%% = 618000)")
    parser.add_argument("--dev-size", type=int, default=512)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--gate-suite-index",
        action="append",
        default=[],
        help="evaluation-suite prompts: a JSONL file or a directory of fetched suite sources (repeat for several suites)",
    )
    parser.add_argument(
        "--local-source",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="read source NAME from DIR (same relative paths or basenames) instead of the Hub; sha256 still checked",
    )
    parser.add_argument("--download-dir", help="huggingface_hub cache_dir for downloads (default: HF_HOME)")
    parser.add_argument("--report-prefixes", default=",".join(str(size) for size in DEFAULT_REPORT_PREFIXES))
    parser.add_argument("--max-rows-per-source", type=int, help="development runs only: read at most N rows per source")
    parser.add_argument(
        "--max-files-per-source", type=int, help="development runs only: read the first N files per source"
    )
    parser.add_argument(
        "--allow-shortfall", action="store_true", help="development runs only: shrink the pool to the data"
    )
    parser.add_argument(
        "--allow-no-decontamination",
        action="store_true",
        help="pilot or development runs only: run a 'remove' manifest without a gate-suite index (recorded in the manifest)",
    )
    parser.add_argument(
        "--whole-pool",
        action="store_true",
        help="pool = every surviving row outside the dev set; --pool-size must equal that count",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace existing pool outputs in --out-dir")
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    existing = [name for name in ("pool.jsonl", "dev.jsonl", "pool_manifest.json") if (out_dir / name).exists()]
    if existing and not args.overwrite:
        logger.error(
            f"{out_dir} already holds {', '.join(existing)}; a frozen pool is never replaced silently. "
            "Use a new --out-dir or pass --overwrite."
        )
        return 2
    try:
        manifest = load_source_manifest(args.source_manifest)
        gate_index = load_gate_index(args.gate_suite_index, manifest.decontamination) if args.gate_suite_index else None
        result = build_pool(
            manifest,
            pool_size=args.pool_size,
            dev_size=args.dev_size,
            seed=args.seed,
            local_roots=_parse_local_roots(args.local_source),
            download_dir=args.download_dir,
            gate_index=gate_index,
            max_rows_per_source=args.max_rows_per_source,
            max_files_per_source=args.max_files_per_source,
            allow_shortfall=args.allow_shortfall,
            allow_no_decontamination=args.allow_no_decontamination,
            whole_pool=args.whole_pool,
            report_prefixes=_parse_sizes(args.report_prefixes),
        )
    except (ValueError, FileNotFoundError, ImportError) as exc:
        logger.error(f"{exc}")
        return 1
    target = write_outputs(result, out_dir, script_sha256=sha256_file(__file__))
    counts = result.manifest["counts"]
    logger.info(
        f"[prepare_pool] pool={counts['pool']} dev={counts['dev']} candidates={counts['candidates']} "
        f"drops={result.manifest['drop_reasons']} -> {target}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
