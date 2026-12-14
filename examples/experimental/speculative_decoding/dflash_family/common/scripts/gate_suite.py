#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Fetch and freeze an evaluation suite (Spec-Bench by default) from revision-pinned sources.

Subcommands: ``fetch`` (pinned source files), ``build`` (suite, subsets, manifest), ``verify`` (re-hash vs manifest).
``--suite`` picks a registered suite (:data:`SUITES`); adding a benchmark means adding one pinned entry."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

SCHEMA = "dflash_family_gate_suite_v2"
RAW_URL_TEMPLATE = "https://raw.githubusercontent.com/{repo}/{commit}/{path}"
SEED = 980406

# --- DeepSpec 005e03b: 9 task files, capped and shuffled per task, first turn only.
DEEPSPEC_REPO = "deepseek-ai/DeepSpec"
DEEPSPEC_COMMIT = "005e03b81cec38b7da6399833d609ee89a2587f2"
# (task, cap) in DeepSpec eval.py order.
TASKS: tuple[tuple[str, int], ...] = (
    ("gsm8k", 500),
    ("math500", 500),
    ("aime25", 30),
    ("humaneval", 164),
    ("mbpp", 256),
    ("livecodebench", 500),
    ("mt-bench", 80),
    ("alpaca", 500),
    ("arena-hard-v2", 500),
)
# HumanEval overlaps common training pools (13-gram contamination ~26%), so it
# is reported separately and never enters the gating macro average.
SEPARATE_TASKS = frozenset({"humaneval"})
TOTAL_ROWS = sum(cap for _, cap in TASKS)
# sha256 / non-empty row counts of eval_datasets/<task>.jsonl at DEEPSPEC_COMMIT.
SOURCE_SHA256 = {
    "gsm8k": "63330a20a17f416fdfca978ebcd5124f8da5546affb3a079b65a6e8daf42b41f",
    "math500": "4f530d9d3126dca41c12a96e78ec0dd460b7202052ba86101c4da159cea33aac",
    "aime25": "b8835996839caa1d982c5bb9ecaeca636424f0b8ed9f33a40b084feb1c1766d0",
    "humaneval": "7aaed6a3987007ecee4851ee4572fde214aa2a36ae83fa21be9c5f443aa71675",
    "mbpp": "019b981f7122e39ce58866cf93f4206511c72532cb537bbaf298753a0f128ba7",
    "livecodebench": "40ed536492f331ac27b3b68506072366ca1d3a304b92c31d822574e778c87318",
    "mt-bench": "df05defbcea350dff39f7d2996a7cba8a029e6e06069dfcdab11ceb998d743b0",
    "alpaca": "c1f1623ac08e4c4f024604bb2689a024963eb7eb9dbbc29e57dda5a11d87e07b",
    "arena-hard-v2": "e5fcce94ffb1a2ef2082b5c63ac36608f2b7faf00da13ecb94ce2adc649b7b91",
}
SOURCE_ROWS = {
    "gsm8k": 1319,
    "math500": 500,
    "aime25": 30,
    "humaneval": 164,
    "mbpp": 257,
    "livecodebench": 1055,
    "mt-bench": 80,
    "alpaca": 52002,
    "arena-hard-v2": 750,
}

# --- Spec-Bench: one question file, every row, all turns (MT-bench rows are two-turn conversations).
SPEC_BENCH_REPO = "hemingkx/Spec-Bench"
SPEC_BENCH_COMMIT = "fd2c1cd7d2201ef71db4c5f4e455008f017967bf"
SPEC_BENCH_PATH = "data/spec_bench/question.jsonl"
SPEC_BENCH_FILE = "question.jsonl"
SPEC_BENCH_SHA256 = "4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04"
SPEC_BENCH_ROWS = 480
# The eight MT-bench categories form one task, as in the Spec-Bench paper; the other five keep their names.
SPEC_BENCH_MT_BENCH = ("writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities")
SPEC_BENCH_TASKS: dict[str, str] = {
    **dict.fromkeys(SPEC_BENCH_MT_BENCH, "mt_bench"),
    **{name: name for name in ("translation", "summarization", "qa", "math_reasoning", "rag")},
}

CONTROL_SUBSET_SIZE = 300
SPEED_PROMPTS_SIZE = 320
SUITE_FILE = "gate_suite.jsonl"
CONTROL_FILE = "control_subset.jsonl"
SPEED_FILE = "speed_prompts.jsonl"
MANIFEST_FILE = "gate_suite_manifest.json"


class GateSuiteError(RuntimeError):
    """Raised when inputs do not match the pinned suite or outputs would change."""


@dataclass(frozen=True)
class SourceFile:
    """One pinned source file: its name in the fetched directory, its repo path, sha256 and non-empty rows."""

    name: str
    path: str
    sha256: str
    rows: int


@dataclass(frozen=True)
class SuiteSpec:
    """A registered evaluation suite, pinned by repository commit and file sha256."""

    name: str
    repo: str
    commit: str
    files: tuple[SourceFile, ...]
    # Every user turn of a row is evaluated (the reply to each is generated before the next turn).
    multi_turn: bool
    # Tasks reported separately and kept out of the task macro (and out of the control/speed subsets).
    separate_tasks: frozenset[str]
    total_rows: int


SUITES: dict[str, SuiteSpec] = {
    "spec-bench": SuiteSpec(
        name="spec-bench",
        repo=SPEC_BENCH_REPO,
        commit=SPEC_BENCH_COMMIT,
        files=(SourceFile(SPEC_BENCH_FILE, SPEC_BENCH_PATH, SPEC_BENCH_SHA256, SPEC_BENCH_ROWS),),
        multi_turn=True,
        separate_tasks=frozenset(),
        total_rows=SPEC_BENCH_ROWS,
    ),
    "deepspec": SuiteSpec(
        name="deepspec",
        repo=DEEPSPEC_REPO,
        commit=DEEPSPEC_COMMIT,
        files=tuple(
            SourceFile(f"{task}.jsonl", f"eval_datasets/{task}.jsonl", SOURCE_SHA256[task], SOURCE_ROWS[task])
            for task, _ in TASKS
        ),
        multi_turn=False,
        separate_tasks=SEPARATE_TASKS,
        total_rows=TOTAL_ROWS,
    ),
}
DEFAULT_SUITE = "spec-bench"


def suite_spec(name: str) -> SuiteSpec:
    try:
        return SUITES[name]
    except KeyError as error:
        raise GateSuiteError(f"unknown suite {name!r}; registered suites: {', '.join(sorted(SUITES))}") from error


@dataclass(frozen=True)
class SuiteRow:
    """One suite prompt, no system prompt: ``prompt`` is the first user turn, ``turns`` every evaluated user turn."""

    task: str
    source_index: int
    source_line: int
    sample_index: int
    prompt: str
    # Every evaluated user turn (first turn only for a single-turn suite); empty means ``(prompt,)``.
    turns: tuple[str, ...] = ()
    separate: bool = False

    @property
    def row_id(self) -> str:
        return f"{self.task}/{self.source_index:05d}"

    @property
    def all_turns(self) -> tuple[str, ...]:
        return self.turns or (self.prompt,)

    def to_json(self, *, first_turn_only: bool = False) -> dict[str, Any]:
        return {
            "row_id": self.row_id,
            "task": self.task,
            "sample_index": self.sample_index,
            "source_index": self.source_index,
            "source_line": self.source_line,
            "macro": not self.separate,
            "separate": self.separate,
            "messages": [{"role": "user", "content": self.prompt}],
            "turns": [self.prompt] if first_turn_only else list(self.all_turns),
            "prompt_sha256": sha256_text(self.prompt),
        }


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def canonical_line(row: Mapping[str, Any]) -> str:
    """One canonical JSONL line; ASCII-escaped so U+2028-style separators never split a row."""
    return json.dumps(row, sort_keys=True, ensure_ascii=True, separators=(",", ":")) + "\n"


def _identity_line(row_id: str, turns: Sequence[str]) -> str:
    """What ``rows_sha256`` hashes per row: the id and the first turn, plus every turn of a multi-turn row."""
    entry: dict[str, Any] = {"row_id": row_id, "prompt": turns[0]}
    if len(turns) > 1:
        entry["turns"] = list(turns)
    return canonical_line(entry)


def load_task_rows(path: Path) -> list[tuple[int, str]]:
    """Read one DeepSpec task file like ``load_and_process_dataset``.

    :return: ``(1-based source line, first turn)`` for every non-blank line.
    """
    rows: list[tuple[int, str]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            turns = row.get("turns") if isinstance(row, dict) else None
            if not isinstance(turns, list) or not turns or not all(isinstance(turn, str) for turn in turns):
                raise GateSuiteError(f"{path}:{line_number} must contain a non-empty string list field `turns`")
            rows.append((line_number, turns[0]))
    return rows


def sample_task(task: str, rows: Sequence[tuple[int, str]], cap: int | None, seed: int = SEED) -> list[SuiteRow]:
    """Reproduce DeepSpec ``run_dataset`` sampling for one task.

    Shuffling ``(index, row)`` pairs consumes the RNG like shuffling rows, so selection and order match."""
    indexed = list(enumerate(rows))
    if cap is not None and len(indexed) > cap:
        rng = random.Random(int(seed))
        rng.shuffle(indexed)
        indexed = indexed[:cap]
    return [
        SuiteRow(task, source_index, line_number, sample_index, prompt, separate=task in SEPARATE_TASKS)
        for sample_index, (source_index, (line_number, prompt)) in enumerate(indexed)
    ]


def allocate(available: Mapping[str, int], total: int) -> dict[str, int]:
    """Spread ``total`` rows as evenly as possible over tasks, capped by availability.

    Mirrors the unweighted task macro; small tasks give everything and others share the remainder."""
    if total > sum(available.values()):
        raise GateSuiteError(f"cannot draw {total} rows from {sum(available.values())} available")
    order = sorted(available, key=lambda task: (available[task], task))
    allocation: dict[str, int] = {}
    budget = total
    for position, task in enumerate(order):
        share = budget // (len(order) - position)
        allocation[task] = min(available[task], share)
        budget -= allocation[task]
    if budget:
        raise GateSuiteError(f"allocation left {budget} rows unassigned")
    return allocation


def stratified_subset(rows: Sequence[SuiteRow], total: int, purpose: str, seed: int = SEED) -> list[SuiteRow]:
    """Deterministic task-stratified subset of the macro tasks (separate tasks excluded)."""

    def rank(row: SuiteRow) -> str:
        return sha256_text(f"{purpose}|{seed}|{row.row_id}")

    by_task: dict[str, list[SuiteRow]] = {}
    for row in rows:
        if not row.separate:
            by_task.setdefault(row.task, []).append(row)
    allocation = allocate({task: len(items) for task, items in by_task.items()}, total)
    chosen = [row for task, items in by_task.items() for row in sorted(items, key=rank)[: allocation[task]]]
    return sorted(chosen, key=rank)


def _verified_source(eval_dir: Path, source: SourceFile, spec: SuiteSpec, verify_sources: bool) -> Path:
    path = Path(eval_dir) / source.name
    if not path.is_file():
        raise GateSuiteError(f"{path} missing; run `gate_suite.py fetch --suite {spec.name}` first")
    if verify_sources and sha256_file(path) != source.sha256:
        raise GateSuiteError(f"{path} does not match {spec.repo} {spec.commit[:7]} (sha256 mismatch)")
    return path


def build_deepspec(eval_dir: Path, *, verify_sources: bool = True, seed: int = SEED) -> list[SuiteRow]:
    """All 3,030 DeepSpec rows in its task order and sampled order (first turn only)."""
    suite: list[SuiteRow] = []
    spec = SUITES["deepspec"]
    for task, cap in TASKS:
        source = SourceFile(f"{task}.jsonl", f"eval_datasets/{task}.jsonl", SOURCE_SHA256.get(task, ""), 0)
        path = _verified_source(eval_dir, source, spec, verify_sources)
        rows = load_task_rows(path)
        if verify_sources and len(rows) != SOURCE_ROWS[task]:
            raise GateSuiteError(f"{path} has {len(rows)} rows, expected {SOURCE_ROWS[task]}")
        suite.extend(sample_task(task, rows, cap, seed))
    return suite


def build_spec_bench(eval_dir: Path, *, verify_sources: bool = True) -> list[SuiteRow]:
    """Every Spec-Bench row with all its user turns, grouped into tasks (MT-bench categories -> ``mt_bench``)."""
    spec = SUITES["spec-bench"]
    path = _verified_source(eval_dir, spec.files[0], spec, verify_sources)
    rows: list[SuiteRow] = []
    seen: set[int] = set()
    per_task: dict[str, int] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            question_id, category, turns = row.get("question_id"), row.get("category"), row.get("turns")
            if not isinstance(question_id, int) or isinstance(question_id, bool) or question_id in seen:
                raise GateSuiteError(f"{path}:{line_number} needs a unique integer question_id")
            if category not in SPEC_BENCH_TASKS:
                raise GateSuiteError(f"{path}:{line_number} has unknown category {category!r}")
            if not isinstance(turns, list) or not turns or not all(isinstance(t, str) and t for t in turns):
                raise GateSuiteError(f"{path}:{line_number} must contain a non-empty string list field `turns`")
            seen.add(question_id)
            task = SPEC_BENCH_TASKS[category]
            rows.append(SuiteRow(task, question_id, line_number, per_task.get(task, 0), turns[0], tuple(turns)))
            per_task[task] = per_task.get(task, 0) + 1
    if verify_sources and len(rows) != spec.total_rows:
        raise GateSuiteError(f"{path} has {len(rows)} rows, expected {spec.total_rows}")
    return rows


def build_suite(
    eval_dir: Path, *, suite: str = DEFAULT_SUITE, verify_sources: bool = True, seed: int = SEED
) -> list[SuiteRow]:
    """Every row of ``suite`` in its frozen order."""
    if suite_spec(suite).name == "deepspec":
        return build_deepspec(eval_dir, verify_sources=verify_sources, seed=seed)
    return build_spec_bench(eval_dir, verify_sources=verify_sources)


def _task_summary(rows: Sequence[SuiteRow]) -> dict[str, Any]:
    payload = "".join(_identity_line(row.row_id, row.all_turns) for row in rows)
    return {
        "rows": len(rows),
        "row_ids_sha256": sha256_text("".join(row.row_id + "\n" for row in rows)),
        "rows_sha256": sha256_text(payload),
    }


def _write_rows(
    path: Path, rows: Iterable[SuiteRow], extra: Mapping[str, Any] | None = None, *, first_turn_only: bool = False
) -> str:
    text = "".join(canonical_line({**row.to_json(first_turn_only=first_turn_only), **(extra or {})}) for row in rows)
    data = text.encode("utf-8")
    if path.exists() and path.read_bytes() != data:
        raise GateSuiteError(f"{path} exists with different content; the gate suite is frozen (use a new directory)")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def _packaged_assets_root() -> Path | None:
    """``examples/experimental/speculative_decoding`` above this script, if it is there.

    Present in a checkout or installed wheel; a runner container mounts only ``common/``, so it is absent there."""
    parents = Path(__file__).resolve().parents
    if len(parents) <= 3 or parents[2].name != "dflash_family":
        return None
    return parents[3]


def _refuse_source_tree(out_dir: Path) -> None:
    assets_root = _packaged_assets_root()
    if assets_root is None:
        return
    resolved = Path(out_dir).resolve()
    if resolved == assets_root or assets_root in resolved.parents:
        raise GateSuiteError(
            f"{resolved} is inside the packaged assets tree; gate-suite files must stay out of the wheel"
        )


def write_suite(
    eval_dir: Path,
    out_dir: Path,
    *,
    suite: str = DEFAULT_SUITE,
    control_size: int = CONTROL_SUBSET_SIZE,
    speed_size: int = SPEED_PROMPTS_SIZE,
    verify_sources: bool = True,
    seed: int = SEED,
) -> dict[str, Any]:
    """Build and write the frozen suite files; returns the manifest.

    The control and speed subsets are single-turn (first user turn) for every suite."""
    spec = suite_spec(suite)
    out_dir = Path(out_dir)
    _refuse_source_tree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = build_suite(eval_dir, suite=spec.name, verify_sources=verify_sources, seed=seed)
    control = stratified_subset(rows, control_size, "control", seed)
    speed = stratified_subset(rows, speed_size, "speed", seed)
    files = {
        SUITE_FILE: _write_rows(out_dir / SUITE_FILE, rows),
        CONTROL_FILE: _write_rows(out_dir / CONTROL_FILE, control, {"subset": "control"}, first_turn_only=True),
        SPEED_FILE: _write_rows(out_dir / SPEED_FILE, speed, {"subset": "speed"}, first_turn_only=True),
    }
    task_order = list(dict.fromkeys(row.task for row in rows))
    caps = dict(TASKS) if spec.name == "deepspec" else {}
    tasks = []
    for task in task_order:
        task_rows = [row for row in rows if row.task == task]
        if spec.name == "deepspec":
            source = Path(eval_dir) / f"{task}.jsonl"
            source_rows = len(load_task_rows(source))
        else:
            source = Path(eval_dir) / spec.files[0].name
            source_rows = len(task_rows)
        cap = caps.get(task)
        tasks.append(
            {
                "task": task,
                "cap": cap,
                "source_rows": source_rows,
                "source_sha256": sha256_file(source),
                "shuffled": cap is not None and source_rows > cap,
                "macro": task not in spec.separate_tasks,
                "separate": task in spec.separate_tasks,
                "max_turns": max(len(row.all_turns) for row in task_rows),
                **_task_summary(task_rows),
            }
        )

    def subset_summary(subset: Sequence[SuiteRow], name: str) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for row in subset:
            counts[row.task] = counts.get(row.task, 0) + 1
        return {
            "file": name,
            "rows": len(subset),
            "per_task": counts,
            "sha256": files[name],
            "selection": "sha256-rank",
            "turns": "first",
        }

    manifest: dict[str, Any] = {
        "schema": SCHEMA,
        "suite": spec.name,
        "multi_turn": spec.multi_turn,
        "source": {
            "repo": spec.repo,
            "commit": spec.commit,
            "url_template": RAW_URL_TEMPLATE,
            "files": {source.path: sha256_file(Path(eval_dir) / source.name) for source in spec.files},
        },
        "seed": seed,
        "request": {
            "first_turn_only": not spec.multi_turn,
            "turns": "all" if spec.multi_turn else "first",
            "system_prompt": None,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        "total_rows": len(rows),
        "macro_tasks": [task for task in task_order if task not in spec.separate_tasks],
        "separate_tasks": sorted(spec.separate_tasks),
        "tasks": tasks,
        "files": {name: {"sha256": digest} for name, digest in files.items()},
        "subsets": {
            "control": subset_summary(control, CONTROL_FILE),
            "speed": subset_summary(speed, SPEED_FILE),
        },
    }
    if verify_sources and len(rows) != spec.total_rows:
        raise GateSuiteError(f"built {len(rows)} rows, expected {spec.total_rows}")
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    manifest_path = out_dir / MANIFEST_FILE
    if manifest_path.exists() and manifest_path.read_text(encoding="utf-8") != text:
        raise GateSuiteError(f"{manifest_path} exists with different content; the gate suite is frozen")
    manifest_path.write_text(text, encoding="utf-8")
    return manifest


def verify_suite(gate_dir: Path) -> dict[str, Any]:
    """Check built files against their manifest; returns ``{"status", "problems"}``."""
    gate_dir = Path(gate_dir)
    manifest = json.loads((gate_dir / MANIFEST_FILE).read_text(encoding="utf-8"))
    problems: list[str] = []
    if manifest.get("schema") != SCHEMA:
        problems.append(f"manifest schema {manifest.get('schema')!r} != {SCHEMA!r}")
    for name, entry in sorted((manifest.get("files") or {}).items()):
        path = gate_dir / name
        if not path.is_file():
            problems.append(f"{name} missing")
        elif sha256_file(path) != entry.get("sha256"):
            problems.append(f"{name} sha256 mismatch")
    suite_path = gate_dir / SUITE_FILE
    if suite_path.is_file():
        rows = [json.loads(line) for line in suite_path.read_text(encoding="utf-8").split("\n") if line.strip()]
        by_task: dict[str, list[dict[str, Any]]] = {}
        for row in rows:
            by_task.setdefault(row["task"], []).append(row)
            if sha256_text(row["messages"][0]["content"]) != row["prompt_sha256"]:
                problems.append(f"{row['row_id']} prompt sha256 mismatch")
            turns = row.get("turns") or [row["messages"][0]["content"]]
            if turns[0] != row["messages"][0]["content"]:
                problems.append(f"{row['row_id']} first turn differs from its message")
        for entry in manifest.get("tasks", []):
            task_rows = by_task.get(entry["task"], [])
            payload = "".join(
                _identity_line(row["row_id"], row.get("turns") or [row["messages"][0]["content"]]) for row in task_rows
            )
            if sha256_text(payload) != entry.get("rows_sha256"):
                problems.append(f"task {entry['task']} rows_sha256 mismatch")
    return {"status": "pass" if not problems else "fail", "problems": problems}


def fetch_sources(
    out_dir: Path,
    *,
    suite: str = DEFAULT_SUITE,
    source_dir: Path | None = None,
    url_template: str = RAW_URL_TEMPLATE,
    timeout: float = 120.0,
) -> dict[str, str]:
    """Download (or copy from ``source_dir``) every pinned source file of ``suite`` and verify its sha256.

    :return: ``{file name: sha256}``."""
    spec = suite_spec(suite)
    out_dir = Path(out_dir)
    _refuse_source_tree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for source in spec.files:
        destination = out_dir / source.name
        if destination.is_file():
            if sha256_file(destination) != source.sha256:
                raise GateSuiteError(
                    f"{destination} exists but does not match the pinned sha256; remove it and refetch"
                )
            hashes[source.name] = source.sha256
            continue
        partial = destination.with_name(destination.name + ".partial")
        if source_dir is not None:
            shutil.copyfile(Path(source_dir) / source.name, partial)
        else:
            url = url_template.format(repo=spec.repo, commit=spec.commit, path=source.path)
            with urllib.request.urlopen(url, timeout=timeout) as response, partial.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        actual = sha256_file(partial)
        if actual != source.sha256:
            partial.unlink()
            raise GateSuiteError(
                f"{source.name} sha256 {actual} != pinned {source.sha256} ({spec.repo} {spec.commit[:7]})"
            )
        partial.replace(destination)
        hashes[source.name] = actual
    return hashes


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    suites = sorted(SUITES)
    fetch = sub.add_parser("fetch", help="download/copy and verify the pinned source files of a suite")
    fetch.add_argument("--suite", choices=suites, default=DEFAULT_SUITE)
    fetch.add_argument("--out-dir", required=True, type=Path, help="destination for the source files")
    fetch.add_argument("--source-dir", type=Path, help="copy from a local directory holding the source files instead")
    fetch.add_argument("--url-template", default=RAW_URL_TEMPLATE, help="{repo}, {commit} and {path} are filled in")
    build = sub.add_parser("build", help="write gate_suite.jsonl, subsets and the manifest")
    build.add_argument("--suite", choices=suites, default=DEFAULT_SUITE)
    build.add_argument("--eval-dir", required=True, type=Path, help="directory with the fetched source files")
    build.add_argument("--out-dir", required=True, type=Path, help="gate directory (e.g. RUN_ROOT/<method>/gate)")
    build.add_argument("--control-size", type=int, default=CONTROL_SUBSET_SIZE)
    build.add_argument("--speed-size", type=int, default=SPEED_PROMPTS_SIZE)
    verify = sub.add_parser("verify", help="re-hash a built suite against its manifest")
    verify.add_argument("--gate-dir", required=True, type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "fetch":
            result: dict[str, Any] = {
                "status": "ok",
                "suite": args.suite,
                "files": fetch_sources(
                    args.out_dir, suite=args.suite, source_dir=args.source_dir, url_template=args.url_template
                ),
            }
        elif args.command == "build":
            manifest = write_suite(
                args.eval_dir,
                args.out_dir,
                suite=args.suite,
                control_size=args.control_size,
                speed_size=args.speed_size,
            )
            result = {
                "status": "ok",
                "suite": manifest["suite"],
                "total_rows": manifest["total_rows"],
                "files": manifest["files"],
                "manifest_sha256": sha256_file(Path(args.out_dir) / MANIFEST_FILE),
            }
        else:
            result = verify_suite(args.gate_dir)
    except (GateSuiteError, OSError, ValueError) as exc:
        logger.error(f"[gate_suite] {exc}")
        sys.stdout.write(json.dumps({"status": "failed", "error": str(exc)}) + "\n")
        return 1
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0 if result.get("status") in ("ok", "pass") else 1


if __name__ == "__main__":
    sys.exit(main())
