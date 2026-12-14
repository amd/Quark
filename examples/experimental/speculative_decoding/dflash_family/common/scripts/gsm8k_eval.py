#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""GSM8K C-gate: paired exact McNemar of a spec server against its own baseline.

Subcommands ``fetch`` (pinned GSM8K test set), ``run`` (one arm at T=0) and ``compare`` (exact one-sided McNemar)."""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib.util
import json
import os
import re
import shutil
import statistics
import sys
import urllib.request
from collections import Counter
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from types import ModuleType
from typing import Any

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)


def _sibling(name: str) -> ModuleType:
    """Import a sibling script by path (the scripts directory is not a package)."""
    module_name = f"qsd_dflash_family_{name}"
    if module_name in sys.modules:
        return sys.modules[module_name]
    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


bench_spec = _sibling("bench_spec")

SCHEMA_RUN = "dflash_family_gsm8k_run_v1"
SCHEMA_COMPARE = "dflash_family_gsm8k_v1"
DATASET = "openai/gsm8k"
REVISION = "740312add88f781978c0658806c59bc2815b9866"
PARQUET_PATH = "main/test-00000-of-00001.parquet"
PARQUET_URL_TEMPLATE = "{endpoint}/datasets/{dataset}/resolve/{revision}/{path}"
PARQUET_SHA256 = "ee7b8da9e381df27b9e3f7758a159ab2bdaa4dbaa910546cbbc47e0cb44e4f59"
ROWS = 1319
# sha256 of the canonical JSONL (one ASCII-escaped, key-sorted, compact
# {"answer","question"} object per line, in dataset order).
CANONICAL_SHA256 = "176818e0349688ae3031a37f2fe8f454e7575635b88232abfc6b3387320e6605"
CANONICAL_FILE = "gsm8k_test.jsonl"
PROMPT_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
FORMAT_FAILURES = ("no_box", "truncated")


class Gsm8kError(RuntimeError):
    """Raised for unpinned data or unpaired result files."""


# ── data ────────────────────────────────────────────────────────────────────


def canonical_jsonl(rows: Sequence[Mapping[str, str]]) -> str:
    return "".join(
        json.dumps({"answer": row["answer"], "question": row["question"]}, sort_keys=True, separators=(",", ":")) + "\n"
        for row in rows
    )


def parse_label(answer: str) -> Fraction:
    """Gold answer after ``####`` (thousands separators removed)."""
    if "####" not in answer:
        raise Gsm8kError(f"GSM8K answer without '####': {answer[-80:]!r}")
    return Fraction(answer.split("####")[-1].strip().replace(",", ""))


def load_items(path: Path, *, verify: bool = True) -> list[dict[str, Any]]:
    """Canonical GSM8K test items with their index and parsed label."""
    data = Path(path).read_bytes()
    if verify and hashlib.sha256(data).hexdigest() != CANONICAL_SHA256:
        raise Gsm8kError(f"{path} is not the pinned GSM8K test set ({DATASET}@{REVISION[:7]}); rerun fetch")
    items = []
    for index, line in enumerate(data.decode("utf-8").split("\n")):
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(
            {"index": index, "question": row["question"], "answer": row["answer"], "label": parse_label(row["answer"])}
        )
    if verify and len(items) != ROWS:
        raise Gsm8kError(f"{path} has {len(items)} rows, expected {ROWS}")
    return items


def prompt_for(question: str) -> str:
    return question + PROMPT_SUFFIX


def parquet_url(endpoint: str | None = None) -> str:
    """Pinned parquet URL; ``HF_ENDPOINT`` selects a mirror (content is still hash-checked)."""
    base = (endpoint or os.environ.get("HF_ENDPOINT") or "https://huggingface.co").rstrip("/")
    return PARQUET_URL_TEMPLATE.format(endpoint=base, dataset=DATASET, revision=REVISION, path=PARQUET_PATH)


def fetch(out_dir: Path, *, parquet: Path | None = None, timeout: float = 120.0) -> dict[str, Any]:
    """Download/verify the pinned parquet and write the canonical JSONL."""
    out_dir = Path(out_dir)
    # A checkout or wheel keeps this script at <assets>/dflash_family/common/scripts/;
    # a runner container mounts only common/, so nothing sits above it.
    parents = Path(__file__).resolve().parents
    assets_root = parents[3] if len(parents) > 3 and parents[2].name == "dflash_family" else None
    if assets_root is not None and (out_dir.resolve() == assets_root or assets_root in out_dir.resolve().parents):
        raise Gsm8kError("GSM8K data must not be written into the packaged assets tree")
    out_dir.mkdir(parents=True, exist_ok=True)
    if parquet is None:
        parquet = out_dir / Path(PARQUET_PATH).name
        if not parquet.is_file():
            partial = parquet.with_suffix(".parquet.partial")
            with urllib.request.urlopen(parquet_url(), timeout=timeout) as response, partial.open("wb") as handle:
                shutil.copyfileobj(response, handle)
            # Verify before renaming, so a truncated download never keeps the final name.
            actual = bench_spec.sha256_file(partial)
            if actual != PARQUET_SHA256:
                partial.unlink()
                raise Gsm8kError(f"{parquet.name} sha256 {actual} != pinned {PARQUET_SHA256}")
            partial.replace(parquet)
    digest = bench_spec.sha256_file(parquet)
    if digest != PARQUET_SHA256:
        raise Gsm8kError(f"{parquet} sha256 {digest} != pinned {PARQUET_SHA256}")
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise Gsm8kError("pyarrow is required to read the parquet; run fetch inside the training image") from exc
    rows = pq.read_table(str(parquet), columns=["question", "answer"]).to_pylist()
    text = canonical_jsonl(rows)
    canonical = hashlib.sha256(text.encode("utf-8")).hexdigest()
    if len(rows) != ROWS or canonical != CANONICAL_SHA256:
        raise Gsm8kError(f"parquet content differs from the pinned GSM8K test set ({len(rows)} rows, {canonical})")
    target = out_dir / CANONICAL_FILE
    target.write_text(text, encoding="utf-8")
    return {"status": "ok", "data": str(target), "rows": len(rows), "sha256": canonical, "revision": REVISION}


# ── answer extraction ───────────────────────────────────────────────────────

_BOX_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_TEXT_MACRO_RE = re.compile(r"\\(?:text|textbf|textrm|mathrm|mbox|mathbf)\s*\{([^{}]*)\}")


def extract_boxed(text: str) -> str | None:
    """Content of the last balanced ``\\boxed{...}``/``\\fbox{...}``, or None."""
    last = None
    for match in _BOX_RE.finditer(text):
        depth, position = 1, match.end()
        while position < len(text) and depth:
            if text[position] == "{":
                depth += 1
            elif text[position] == "}":
                depth -= 1
            position += 1
        if depth == 0:
            last = text[match.end() : position - 1]
    return last


def normalize_answer(text: str) -> str:
    value = text.strip()
    for token in ("\\!", "\\,", "\\;", "\\:"):
        value = value.replace(token, "")
    value = value.replace("\\ ", " ")
    value = _TEXT_MACRO_RE.sub(r"\1", value)
    for token in ("\\$", "$", "\\%", "%"):
        value = value.replace(token, "")
    value = value.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    value = value.replace("\u2212", "-").replace("\u2013", "-")
    value = re.sub(r"(?<=\d),(?=\d)", "", value)
    return value.strip().rstrip(".").strip()


def parse_number(text: str) -> Fraction | None:
    """Exact numeric value of a boxed answer, or None when it is not one number."""
    value = normalize_answer(text)
    frac = re.fullmatch(r"(-?)\s*\\frac\s*\{\s*(-?\d+(?:\.\d+)?)\s*\}\s*\{\s*(-?\d+(?:\.\d+)?)\s*\}", value)
    if frac:
        denominator = Fraction(frac.group(3))
        if denominator == 0:
            return None
        result = Fraction(frac.group(2)) / denominator
        return -result if frac.group(1) else result
    ratio = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)", value)
    if ratio:
        denominator = Fraction(ratio.group(2))
        return Fraction(ratio.group(1)) / denominator if denominator else None
    numbers = _NUMBER_RE.findall(value)
    if len(numbers) == 1:
        return Fraction(numbers[0])
    return None


def lenient_last_integer(text: str) -> int | None:
    """vLLM-CI style score: last run of digits after removing commas (sign/decimals ignored)."""
    digits = re.findall(r"\d+", text.replace(",", ""))
    return int(digits[-1]) if digits else None


def grade(label: Fraction, result: Any) -> dict[str, Any]:
    """Classify one response: correct / wrong / no_box / truncated / error."""
    record: dict[str, Any] = {
        "status": result.status,
        "error": result.error,
        "finish_reason": result.finish_reason,
        "completion_tokens": result.completion_tokens,
        "response": result.text,
    }
    if not result.ok:
        return {**record, "class": "error", "correct": False, "extracted": None, "lenient_correct": False}
    boxed = extract_boxed(result.text)
    value = parse_number(boxed) if boxed is not None else None
    if boxed is None:
        klass = "truncated" if result.finish_reason == "length" else "no_box"
    else:
        klass = "correct" if value is not None and value == label else "wrong"
    lenient = lenient_last_integer(result.text)
    return {
        **record,
        "class": klass,
        "correct": klass == "correct",
        "extracted": boxed,
        "extracted_value": str(value) if value is not None else None,
        "lenient_correct": lenient is not None and label.denominator == 1 and lenient == abs(label.numerator),
    }


# ── run / compare ───────────────────────────────────────────────────────────


def run_arm(args: argparse.Namespace) -> dict[str, Any]:
    items = load_items(args.data, verify=not args.allow_unpinned_data)
    if args.limit:
        items = items[: args.limit]
    sampling = bench_spec.Sampling(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p)
    if sampling.greedy and args.samples != 1:
        raise Gsm8kError("T=0 is deterministic: use --samples 1")
    work = [(item, sample) for item in items for sample in range(args.samples)]

    def worker(entry: tuple[Mapping[str, Any], int]) -> dict[str, Any]:
        item, sample = entry
        payload = bench_spec.chat_payload(
            args.model,
            [{"role": "user", "content": prompt_for(item["question"])}],
            sampling,
            args.max_tokens,
            seed=args.seed + item["index"] * 1000 + sample,
        )
        result = bench_spec.post_chat(args.base_url, payload, f"{item['index']}:{sample}", args.timeout)
        return {"index": item["index"], "sample": sample, "label": str(item["label"]), **grade(item["label"], result)}

    records = bench_spec.run_concurrent(work, worker, args.concurrency)
    classes = Counter(record["class"] for record in records)
    summary = {
        "schema": SCHEMA_RUN,
        "created_utc": bench_spec.utc_now(),
        "arm": args.arm,
        "base_url": args.base_url,
        "model": args.model,
        "dataset": {
            "name": DATASET,
            "revision": REVISION,
            "sha256": bench_spec.sha256_file(args.data),
            "rows": len(items),
        },
        "sampling": {**dataclasses.asdict(sampling), "samples_per_question": args.samples},
        "max_tokens": args.max_tokens,
        "concurrency": args.concurrency,
        "items": len(records),
        "accuracy": classes["correct"] / len(records) if records else None,
        "lenient_accuracy": sum(1 for r in records if r["lenient_correct"]) / len(records) if records else None,
        "classes": dict(sorted(classes.items())),
        "errors": classes["error"],
    }
    # One JSON document with the per-item records (the orchestrator reads every --out file as JSON).
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w", encoding="utf-8") as handle:
        json.dump({**summary, "records": records}, handle, sort_keys=True)
        handle.write("\n")
    if args.summary_out:
        bench_spec.write_json(args.summary_out, {**summary, "records_sha256": bench_spec.sha256_file(args.out)})
    return summary


def _load_records(path: Path) -> dict[tuple[int, int], dict[str, Any]]:
    """Per-item records from a ``run`` output document (or a plain JSONL of records)."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        document = json.loads(text)
    except json.JSONDecodeError:
        document = None
    if isinstance(document, Mapping) and document.get("schema") == SCHEMA_RUN:
        rows = list(document.get("records") or [])
    else:
        rows = bench_spec.read_jsonl(path)
    records = {}
    for row in rows:
        key = (int(row["index"]), int(row["sample"]))
        if key in records:
            raise Gsm8kError(f"{path}: duplicate item {key}")
        records[key] = row
    return records


def compare_arms(
    baseline: Mapping[tuple[int, int], Mapping[str, Any]], spec: Mapping[tuple[int, int], Mapping[str, Any]]
) -> dict[str, Any]:
    """Paired comparison of two arms; multi-sample (T>0) runs are report-only."""
    problems: list[str] = []
    if set(baseline) != set(spec):
        problems.append(f"arms cover different items ({len(set(baseline) ^ set(spec))} unmatched)")
    keys = sorted(set(baseline) & set(spec))
    samples = {key[1] for key in keys}
    base_errors = sum(1 for key in keys if baseline[key]["class"] == "error")
    spec_errors = sum(1 for key in keys if spec[key]["class"] == "error")
    base_correct = sum(1 for key in keys if baseline[key]["correct"])
    spec_correct = sum(1 for key in keys if spec[key]["correct"])
    accuracy = {
        "baseline": base_correct / len(keys) if keys else None,
        "spec": spec_correct / len(keys) if keys else None,
        "diff_pp": 100.0 * (spec_correct - base_correct) / len(keys) if keys else None,
        "lenient_baseline": sum(1 for key in keys if baseline[key]["lenient_correct"]) / len(keys) if keys else None,
        "lenient_spec": sum(1 for key in keys if spec[key]["lenient_correct"]) / len(keys) if keys else None,
    }
    result: dict[str, Any] = {
        "schema": SCHEMA_COMPARE,
        "created_utc": bench_spec.utc_now(),
        "items": len(keys),
        "samples_per_question": len(samples),
        "errors": {"baseline": base_errors, "spec": spec_errors},
        "accuracy": accuracy,
        "classes": {
            "baseline": dict(Counter(baseline[key]["class"] for key in keys)),
            "spec": dict(Counter(spec[key]["class"] for key in keys)),
        },
    }
    if len(samples) > 1:
        # T>0 multi-sample accuracy is report-only.
        per_question = {}
        for index in sorted({key[0] for key in keys}):
            rows = [key for key in keys if key[0] == index]
            per_question[index] = (
                statistics.fmean(1.0 if baseline[key]["correct"] else 0.0 for key in rows),
                statistics.fmean(1.0 if spec[key]["correct"] else 0.0 for key in rows),
            )
        result["verdict"] = "report_only"
        result["mean_accuracy"] = {
            "baseline": statistics.fmean(value[0] for value in per_question.values()),
            "spec": statistics.fmean(value[1] for value in per_question.values()),
        }
        result["problems"] = problems
        return result
    worse = sum(1 for key in keys if baseline[key]["correct"] and not spec[key]["correct"])
    better = sum(1 for key in keys if spec[key]["correct"] and not baseline[key]["correct"])
    mcnemar = bench_spec.paired_degradation(worse, better, len(keys))
    base_format = {key for key in keys if baseline[key]["class"] in FORMAT_FAILURES}
    spec_format = {key for key in keys if spec[key]["class"] in FORMAT_FAILURES}
    fmt = bench_spec.paired_degradation(len(spec_format - base_format), len(base_format - spec_format), len(keys))
    fmt.update({"baseline": len(base_format), "spec": len(spec_format)})
    if len(keys) != ROWS:
        problems.append(f"{len(keys)} paired items, expected the full {ROWS}")
    if base_errors:
        problems.append(f"baseline arm has {base_errors} transport/empty error(s); rerun it")
    if spec_errors:
        verdict = "fail"
    elif problems:
        verdict = "invalid"
    elif "fail" in (mcnemar["verdict"], fmt["verdict"]):
        verdict = "fail"
    elif "warn" in (mcnemar["verdict"], fmt["verdict"]):
        verdict = "warn"
    else:
        verdict = "pass"
    result.update({"mcnemar": mcnemar, "format": fmt, "problems": problems, "verdict": verdict})
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fetch_cmd = sub.add_parser("fetch", help="download/verify the pinned parquet and write gsm8k_test.jsonl")
    fetch_cmd.add_argument("--out-dir", required=True, type=Path)
    fetch_cmd.add_argument("--parquet", type=Path, help="use this local copy of the pinned parquet")
    run = sub.add_parser("run", help="evaluate one arm")
    run.add_argument("--base-url", required=True)
    run.add_argument("--model", required=True, help="served model name")
    run.add_argument("--arm", required=True, choices=("baseline", "spec"))
    run.add_argument("--data", required=True, type=Path, help=f"canonical {CANONICAL_FILE}")
    run.add_argument("--allow-unpinned-data", action="store_true", help="skip the content pin (tests only)")
    run.add_argument("--limit", type=int)
    run.add_argument("--concurrency", type=int, default=32, help="same value for both arms")
    run.add_argument("--max-tokens", type=int, default=2048)
    run.add_argument("--temperature", type=float, default=0.0)
    run.add_argument("--top-p", type=float, default=1.0)
    run.add_argument("--top-k", type=int, default=-1)
    run.add_argument("--min-p", type=float, default=0.0)
    run.add_argument("--samples", type=int, default=1, help="samples per question (T>0 report-only runs)")
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--timeout", type=float, default=3600.0)
    run.add_argument("--out", required=True, type=Path, help="run document (summary + per-item records)")
    run.add_argument("--summary-out", type=Path, help="summary without the records")
    compare = sub.add_parser("compare", help="paired McNemar / format comparison of two arms")
    compare.add_argument("--baseline", required=True, type=Path)
    compare.add_argument("--spec", required=True, type=Path)
    compare.add_argument("--out", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "fetch":
            result = fetch(args.out_dir, parquet=args.parquet)
            ok = True
        elif args.command == "run":
            result = run_arm(args)
            ok = result["errors"] == 0
            sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
            return 0 if ok else 1
        else:
            result = compare_arms(_load_records(args.baseline), _load_records(args.spec))
            result["inputs"] = {
                "baseline": {"path": str(args.baseline), "sha256": bench_spec.sha256_file(args.baseline)},
                "spec": {"path": str(args.spec), "sha256": bench_spec.sha256_file(args.spec)},
            }
            ok = result["verdict"] in ("pass", "warn", "report_only")
            bench_spec.write_json(args.out, result)
            return 0 if ok else 1
    except (Gsm8kError, bench_spec.BenchError, OSError, ValueError) as exc:
        logger.error(f"[gsm8k_eval] {type(exc).__name__}: {exc}")
        return 2
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
