#!/usr/bin/env python3
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Method-neutral DSpark/DFlash2 benchmark client for vLLM (stdlib only).

Subcommands: quality, correctness-trace, correctness-check, speed-window, speed-compare, freeze-spec, aggregate."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import json
import math
import random
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, TypeVar

from quark.common.utils.log import ScreenLogger

logger = ScreenLogger(__name__)

SCHEMA_REPORT = "dflash_family_report_v1"
SCHEMA_QUALITY = "dflash_family_quality_v1"
SCHEMA_TRACE = "dflash_family_correctness_trace_v1"
SCHEMA_CORRECTNESS = "dflash_family_correctness_v1"
SCHEMA_SPEED_WINDOW = "dflash_family_speed_window_v1"
SCHEMA_SPEED = "dflash_family_speed_v1"
SCHEMA_GATE_SPEC = "dflash_family_gate_spec_v1"
#: ``gsm8k_eval.py compare`` output (report-only at T=1).
SCHEMA_GSM8K = "dflash_family_gsm8k_v1"
NUM_SPECULATIVE_TOKENS = 7
# EOS ids of Qwen3 (151645, 151643) and Qwen3.5/3.8 (248046, 248044); only ids in the reference top-k count.
QWEN3_EOS_TOKEN_IDS = (151645, 151643, 248046, 248044)
VLLM_METHOD = {"dspark": "dspark", "dflash2": "dflash"}

METRIC_DRAFTS = "vllm:spec_decode_num_drafts_total"
METRIC_DRAFT_TOKENS = "vllm:spec_decode_num_draft_tokens_total"
METRIC_ACCEPTED = "vllm:spec_decode_num_accepted_tokens_total"
METRIC_PER_POS = "vllm:spec_decode_num_accepted_tokens_per_pos_total"
METRIC_PREEMPTIONS = "vllm:num_preemptions_total"
METRIC_RUNNING = "vllm:num_requests_running"
METRIC_WAITING = "vllm:num_requests_waiting"
METRIC_GENERATION_TOKENS = "vllm:generation_tokens_total"
METRIC_PROMPT_TOKENS = "vllm:prompt_tokens_total"
METRIC_KV_USAGE = "vllm:kv_cache_usage_perc"
_COUNTER_KEYS = ("drafts", "draft_tokens", "accepted", "preemptions", "generation_tokens", "prompt_tokens")

# Plan thresholds.
CONTROL_TOLERANCE = 0.03
S_GATES = {1: 1.30, 8: 1.10, 32: 1.00}
S_C1_TARGET = 1.35
MIN_ROUNDS = {1: 3, 8: 5, 32: 5}
MARGIN_HARD_NATS = 1.0
TOP_K_HARD = 5
P95_WARN_RATIO = 2.0
P95_WARN_NATS = 0.25
MCNEMAR_HARD_P = 0.01
MCNEMAR_HARD_DROP_PP = 1.0
MCNEMAR_WARN_P = 0.05
MCNEMAR_WARN_DROP_PP = 0.5
LOAD_INVARIANCE_TOLERANCE = 0.05
AA_SIGMA_MULTIPLIER = 2.0
#: An inconclusive speed decision gets ABBA rounds this many at a time (one AB, one BA),
#: up to this multiple of the minimum rounds; frozen into the Gate Spec.
INCONCLUSIVE_ROUNDS_PER_EXTENSION = 2
INCONCLUSIVE_MAX_ROUNDS_FACTOR = 2

T = TypeVar("T")
R = TypeVar("R")


class BenchError(RuntimeError):
    """Raised for unusable inputs (bad sampling, foreign server, mismatched files)."""


def utc_now() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path | None, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path is None:
        sys.stdout.write(text)
        return
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """JSON lines split on ``\\n`` only (U+2028 inside strings must not split rows)."""
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8", newline="") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


# ── statistics ──────────────────────────────────────────────────────────────


def percentile(values: Iterable[float], q: float) -> float | None:
    """Linear-interpolation percentile (numpy's default), ``q`` in [0, 1]."""
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def median(values: Iterable[float]) -> float | None:
    items = list(values)
    return statistics.median(items) if items else None


def exact_binomial_upper_tail(successes: int, trials: int) -> float:
    """``P(X >= successes)`` for ``X ~ Binomial(trials, 1/2)``, computed exactly."""
    if trials <= 0 or successes <= 0:
        return 1.0
    if successes > trials:
        return 0.0
    tail = sum(math.comb(trials, k) for k in range(successes, trials + 1))
    return float(Fraction(tail, 2**trials))


def mcnemar_one_sided(worse_only: int, better_only: int) -> float:
    """Exact one-sided McNemar p-value that the candidate is worse.

    ``worse_only``/``better_only`` count discordant pairs; p = ``P(X >= worse_only)`` under Binomial(n, 1/2)."""
    return exact_binomial_upper_tail(worse_only, worse_only + better_only)


def paired_degradation(
    worse_only: int,
    better_only: int,
    total: int,
    *,
    hard_p: float = MCNEMAR_HARD_P,
    hard_drop_pp: float = MCNEMAR_HARD_DROP_PP,
    warn_p: float = MCNEMAR_WARN_P,
    warn_drop_pp: float = MCNEMAR_WARN_DROP_PP,
) -> dict[str, Any]:
    """Hard fail iff one-sided p < 0.01 AND net drop > 1.0pp; warn if drop > 0.5pp or p < 0.05."""
    p_value = mcnemar_one_sided(worse_only, better_only)
    drop_pp = 100.0 * (worse_only - better_only) / total if total else 0.0
    if p_value < hard_p and drop_pp > hard_drop_pp:
        verdict = "fail"
    elif drop_pp > warn_drop_pp or p_value < warn_p:
        verdict = "warn"
    else:
        verdict = "pass"
    return {
        "worse_only": worse_only,
        "better_only": better_only,
        "total": total,
        "net_drop_pp": drop_pp,
        "p_value_one_sided": p_value,
        "verdict": verdict,
        "rule": f"fail iff p<{hard_p} and drop>{hard_drop_pp}pp; warn if drop>{warn_drop_pp}pp or p<{warn_p}",
    }


def pooled_al(steps: float, accepted: float) -> float | None:
    return 1.0 + accepted / steps if steps > 0 else None


def bootstrap_macro_al(
    per_task: Mapping[str, Sequence[tuple[int, int]]],
    macro_tasks: Sequence[str],
    *,
    resamples: int = 2000,
    seed: int = 980406,
    level: float = 0.95,
) -> dict[str, Any]:
    """Seeded request-level bootstrap of per-task pooled AL and its task macro.

    ``per_task[task]`` holds ``(num_spec_steps, num_accepted_draft_tokens)`` per request; CI is percentile."""
    rng = random.Random(seed)
    tasks = sorted(per_task)
    task_draws: dict[str, list[float]] = {task: [] for task in tasks}
    macro_draws: list[float] = []
    for _ in range(resamples):
        values: dict[str, float] = {}
        for task in tasks:
            data = per_task[task]
            if not data:
                continue
            picks = rng.choices(data, k=len(data))
            al = pooled_al(sum(item[0] for item in picks), sum(item[1] for item in picks))
            if al is not None:
                values[task] = al
                task_draws[task].append(al)
        macro_values = [values[task] for task in macro_tasks if task in values]
        if macro_values and len(macro_values) == len([task for task in macro_tasks if per_task.get(task)]):
            macro_draws.append(sum(macro_values) / len(macro_values))
    tail = (1.0 - level) / 2.0

    def interval(draws: Sequence[float]) -> list[float] | None:
        if not draws:
            return None
        low, high = percentile(draws, tail), percentile(draws, 1.0 - tail)
        assert low is not None and high is not None
        return [low, high]

    return {
        "resamples": resamples,
        "seed": seed,
        "level": level,
        "macro_ci": interval(macro_draws),
        "task_ci": {task: interval(draws) for task, draws in task_draws.items()},
    }


def repeated_ngram_rate(text: str, n: int = 4) -> float:
    """Share of repeated word n-grams in a response (0 = no repetition)."""
    words = text.split()
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams) if grams else 0.0


# ── Prometheus ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Sample:
    """One Prometheus exposition sample."""

    name: str
    labels: tuple[tuple[str, str], ...]
    value: float

    def label(self, key: str) -> str | None:
        return dict(self.labels).get(key)


def _parse_labels(text: str, line: str) -> tuple[tuple[str, str], ...]:
    labels: list[tuple[str, str]] = []
    position = 0
    length = len(text)
    while position < length:
        while position < length and text[position] in " ,":
            position += 1
        if position >= length:
            break
        equals = text.find("=", position)
        if equals < 0 or equals + 1 >= length or text[equals + 1] != '"':
            raise BenchError(f"malformed label set in metrics line: {line[:200]}")
        key = text[position:equals].strip()
        cursor = equals + 2
        value_chars: list[str] = []
        while cursor < length and text[cursor] != '"':
            if text[cursor] == "\\" and cursor + 1 < length:
                escaped = text[cursor + 1]
                value_chars.append({"n": "\n", "\\": "\\", '"': '"'}.get(escaped, escaped))
                cursor += 2
            else:
                value_chars.append(text[cursor])
                cursor += 1
        if cursor >= length:
            raise BenchError(f"unterminated label value in metrics line: {line[:200]}")
        labels.append((key, "".join(value_chars)))
        position = cursor + 1
    return tuple(labels)


def parse_prometheus_text(text: str) -> list[Sample]:
    """Parse the Prometheus text exposition format (comments and timestamps skipped)."""
    samples: list[Sample] = []
    for raw in text.split("\n"):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        brace = line.find("{")
        space = line.find(" ")
        if brace >= 0 and (space < 0 or brace < space):
            name = line[:brace]
            depth_end = brace + 1
            in_quotes = False
            while depth_end < len(line):
                char = line[depth_end]
                if char == "\\" and in_quotes:
                    depth_end += 2
                    continue
                if char == '"':
                    in_quotes = not in_quotes
                elif char == "}" and not in_quotes:
                    break
                depth_end += 1
            if depth_end >= len(line):
                raise BenchError(f"unterminated label set in metrics line: {line[:200]}")
            labels = _parse_labels(line[brace + 1 : depth_end], line)
            rest = line[depth_end + 1 :].split()
        else:
            parts = line.split()
            name, labels, rest = parts[0], (), parts[1:]
        if not rest:
            raise BenchError(f"metrics line without a value: {line[:200]}")
        try:
            value = float(rest[0])
        except ValueError as exc:
            raise BenchError(f"non-numeric metrics value: {line[:200]}") from exc
        samples.append(Sample(name.strip(), labels, value))
    return samples


@dataclass
class MetricsSnapshot:
    """Parsed ``/metrics`` scrape restricted to one served model."""

    samples: list[Sample]
    model_name: str | None = None
    scraped_at: float = 0.0

    def _matching(self, name: str) -> list[Sample]:
        return [
            sample
            for sample in self.samples
            if sample.name == name and (self.model_name is None or sample.label("model_name") == self.model_name)
        ]

    def total(self, name: str) -> float | None:
        """Sum over every label series (engine, ...) of ``name``; None when absent."""
        matching = self._matching(name)
        return sum(sample.value for sample in matching) if matching else None

    def by_label(self, name: str, label: str) -> dict[str, float]:
        out: dict[str, float] = {}
        for sample in self._matching(name):
            key = sample.label(label)
            if key is not None:
                out[key] = out.get(key, 0.0) + sample.value
        return out


def snapshot_from_text(text: str, model_name: str | None = None) -> MetricsSnapshot:
    snapshot = MetricsSnapshot(parse_prometheus_text(text), model_name, time.time())
    if model_name is not None and snapshot.total(METRIC_RUNNING) is None:
        names = sorted({sample.label("model_name") or "" for sample in snapshot.samples} - {""})
        raise BenchError(
            f"/metrics exposes no series for model_name={model_name!r} (found {names}); refusing to measure a "
            "foreign or misnamed server"
        )
    return snapshot


def read_counters(snapshot: MetricsSnapshot, k: int = NUM_SPECULATIVE_TOKENS) -> dict[str, Any]:
    """Counters and gauges a measurement window needs."""
    per_pos = snapshot.by_label(METRIC_PER_POS, "position")
    return {
        "drafts": snapshot.total(METRIC_DRAFTS) or 0.0,
        "draft_tokens": snapshot.total(METRIC_DRAFT_TOKENS) or 0.0,
        "accepted": snapshot.total(METRIC_ACCEPTED) or 0.0,
        "per_pos": [per_pos.get(str(position), 0.0) for position in range(k)],
        "per_pos_positions": sorted(int(key) for key in per_pos if key.isdigit()),
        "preemptions": snapshot.total(METRIC_PREEMPTIONS) or 0.0,
        "generation_tokens": snapshot.total(METRIC_GENERATION_TOKENS) or 0.0,
        "prompt_tokens": snapshot.total(METRIC_PROMPT_TOKENS) or 0.0,
        "running": snapshot.total(METRIC_RUNNING) or 0.0,
        "waiting": snapshot.total(METRIC_WAITING) or 0.0,
        "kv_cache_usage_perc": snapshot.total(METRIC_KV_USAGE),
        "spec_series_present": snapshot.total(METRIC_DRAFTS) is not None,
    }


def counter_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    delta: dict[str, Any] = {key: after[key] - before[key] for key in _COUNTER_KEYS}
    delta["per_pos"] = [a - b for a, b in zip(after["per_pos"], before["per_pos"], strict=True)]
    return delta


def window_metrics(delta: Mapping[str, Any], k: int = NUM_SPECULATIVE_TOKENS) -> dict[str, Any]:
    """AL, derived acceptance rate and per-position rates of one window."""
    drafts, accepted = delta["drafts"], delta["accepted"]
    al = pooled_al(drafts, accepted)
    per_pos = list(delta["per_pos"])
    # per_pos[i] counts drafts with >= i+1 accepted: unconditional P(L >= i+1) after
    # dividing by drafts; the conditional rate divides by the previous position.
    previous = [drafts, *per_pos[:-1]]
    return {
        "al": al,
        "acceptance_rate": (accepted / delta["draft_tokens"]) if delta["draft_tokens"] > 0 else None,
        "acceptance_rate_from_al": ((al - 1.0) / k) if al is not None else None,
        "per_position": [value / drafts for value in per_pos] if drafts > 0 else None,
        "conditional_per_position": [
            (value / prior) if prior > 0 else None for value, prior in zip(per_pos, previous, strict=True)
        ]
        if drafts > 0
        else None,
    }


def _integral(value: float) -> bool:
    return math.isfinite(value) and float(value).is_integer()


def check_window(
    delta: Mapping[str, Any],
    *,
    k: int = NUM_SPECULATIVE_TOKENS,
    spec: bool,
    idle_before: bool = True,
    idle_after: bool = True,
    request_totals: Mapping[str, Any] | None = None,
    errors: int = 0,
) -> list[str]:
    """Window assertions; any violation invalidates the window."""
    violations: list[str] = []
    if not idle_before:
        violations.append("server was not idle (running/waiting > 0) before the window")
    if not idle_after:
        violations.append("server did not drain (running/waiting > 0) after the window")
    if errors:
        violations.append(f"{errors} request(s) failed (HTTP error, timeout, abort, empty response)")
    for key in _COUNTER_KEYS:
        if delta[key] < 0:
            violations.append(f"counter {key} decreased by {-delta[key]} (server restarted during the window?)")
    if delta["preemptions"] != 0:
        violations.append(f"Δpreemptions={delta['preemptions']:g} != 0")
    if not spec and delta["drafts"] > 0:
        violations.append("the baseline arm recorded speculative steps (Δdrafts > 0): wrong server")
    if spec:
        drafts, tokens, accepted = delta["drafts"], delta["draft_tokens"], delta["accepted"]
        per_pos = list(delta["per_pos"])
        if not all(_integral(value) for value in (drafts, tokens, accepted, *per_pos)):
            violations.append("spec-decode counter deltas are not integers")
        if drafts <= 0:
            violations.append("no speculative steps recorded (Δdrafts == 0); is this the spec server?")
        else:
            if tokens != k * drafts:
                violations.append(
                    f"Δdraft_tokens={tokens:g} != {k}×Δdrafts={k * drafts:g} (clipped or adaptive drafts)"
                )
            if sum(per_pos) != accepted:
                violations.append(f"Σ Δper_pos={sum(per_pos):g} != Δaccepted={accepted:g}")
            al = 1.0 + accepted / drafts
            if not 1.0 <= al <= k + 1:
                violations.append(f"AL={al:.4f} outside [1, {k + 1}]")
            if any(per_pos[i] < per_pos[i + 1] for i in range(len(per_pos) - 1)):
                violations.append(f"per-position counts increase with position: {per_pos}")
        if request_totals is not None:
            for request_key, prom_key in (
                ("num_spec_steps", "drafts"),
                ("num_draft_tokens", "draft_tokens"),
                ("num_accepted_draft_tokens", "accepted"),
            ):
                if request_totals.get(request_key) != delta[prom_key]:
                    violations.append(
                        f"Σ per-request {request_key}={request_totals.get(request_key)} != Prometheus "
                        f"Δ{prom_key}={delta[prom_key]:g}"
                    )
            if request_totals.get("missing"):
                violations.append(f"{request_totals['missing']} response(s) lacked metrics.speculative_decoding")
            if request_totals.get("non_k_steps"):
                violations.append(f"{request_totals['non_k_steps']} step(s) drafted != {k} tokens")
    return violations


# ── HTTP client ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Sampling:
    """Explicit sampling fields sent with every request."""

    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0

    def __post_init__(self) -> None:
        if self.min_p > 0:
            raise BenchError("min_p > 0 is rejected by vLLM speculative decoding (400 on the spec arm only)")
        if self.temperature < 0 or not 0 < self.top_p <= 1:
            raise BenchError(f"invalid sampling {self}")

    @property
    def greedy(self) -> bool:
        return self.temperature == 0.0


def chat_payload(
    model: str,
    messages: Sequence[Mapping[str, str]],
    sampling: Sampling,
    max_tokens: int,
    *,
    stream: bool = False,
    seed: int | None = None,
    top_logprobs: int | None = None,
) -> dict[str, Any]:
    """Chat-completions body: non-thinking, explicit sampling, n=1, no logit_bias/ignore_eos."""
    if any(message.get("role") == "system" for message in messages):
        raise BenchError("system prompts are not part of the DFlash-family evaluation contract")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [dict(message) for message in messages],
        "max_tokens": int(max_tokens),
        "n": 1,
        "temperature": sampling.temperature,
        "top_p": sampling.top_p,
        "top_k": sampling.top_k,
        "min_p": sampling.min_p,
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
        "repetition_penalty": 1.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if seed is not None and not sampling.greedy:
        payload["seed"] = int(seed)
    if stream:
        payload["stream"] = True
        payload["stream_options"] = {"include_usage": True}
    if top_logprobs is not None:
        payload.update(
            {
                "logprobs": True,
                "top_logprobs": int(top_logprobs),
                "return_token_ids": True,
                "return_tokens_as_token_ids": True,
            }
        )
    return payload


@dataclass
class RequestResult:
    """Outcome of one chat request (streaming or not)."""

    row_id: str
    task: str | None = None
    status: int | None = None
    error: str | None = None
    finish_reason: str | None = None
    text: str = ""
    completion_tokens: int | None = None
    prompt_tokens: int | None = None
    spec: dict[str, Any] | None = None
    t_send: float = 0.0
    t_first: float | None = None
    t_finish: float | None = None
    body: dict[str, Any] | None = field(default=None, repr=False)
    # Multi-turn rows: one record per turn (the fields above then sum or span every turn).
    turns: list[dict[str, Any]] | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    @property
    def ttft(self) -> float | None:
        return self.t_first - self.t_send if self.t_first is not None else None

    @property
    def e2e(self) -> float | None:
        return self.t_finish - self.t_send if self.t_finish is not None else None

    @property
    def tpot(self) -> float | None:
        if self.ttft is None or self.e2e is None or not self.completion_tokens or self.completion_tokens < 2:
            return None
        return (self.e2e - self.ttft) / (self.completion_tokens - 1)


def _request(url: str, payload: Mapping[str, Any]) -> urllib.request.Request:
    return urllib.request.Request(
        url, data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
    )


def _http_error(exc: urllib.error.HTTPError) -> str:
    try:
        detail = exc.read()[:400].decode("utf-8", errors="replace")
    except OSError:
        detail = ""
    return f"HTTP {exc.code}: {detail}".strip()


def _finalize(result: RequestResult, usage: Mapping[str, Any] | None) -> RequestResult:
    if usage:
        result.completion_tokens = usage.get("completion_tokens")
        result.prompt_tokens = usage.get("prompt_tokens")
    if result.error is None:
        if result.finish_reason is None:
            result.error = "no finish_reason (aborted response)"
        elif result.finish_reason == "abort":
            result.error = "request aborted"
        elif result.completion_tokens is None:
            result.error = "response carried no usage"
        elif not result.text.strip():
            result.error = "empty response"
    return result


def post_chat(base_url: str, payload: Mapping[str, Any], row_id: str, timeout: float) -> RequestResult:
    """Non-streaming chat completion; never raises for transport errors."""
    result = RequestResult(row_id=row_id, t_send=time.perf_counter())
    try:
        with urllib.request.urlopen(
            _request(base_url.rstrip("/") + "/v1/chat/completions", payload), timeout=timeout
        ) as resp:
            result.status = resp.status
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        result.status, result.error = exc.code, _http_error(exc)
        return result
    except (urllib.error.URLError, OSError, ValueError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        return result
    result.t_finish = time.perf_counter()
    if not isinstance(body, dict):
        result.error = "response body is not a JSON object"
        return result
    result.body = body
    choices = body.get("choices") or []
    if len(choices) != 1:
        result.error = f"expected one choice, got {len(choices)}"
        return result
    choice = choices[0]
    result.finish_reason = choice.get("finish_reason")
    result.text = (choice.get("message") or {}).get("content") or ""
    metrics = body.get("metrics") or {}
    result.spec = metrics.get("speculative_decoding") if isinstance(metrics, Mapping) else None
    return _finalize(result, body.get("usage"))


def stream_chat(base_url: str, payload: Mapping[str, Any], row_id: str, timeout: float) -> RequestResult:
    """Streaming chat completion with client-side TTFT/E2E timestamps.

    TTFT is the first delta carrying content or reasoning text (a role-only delta does not count); E2E is the
    ``finish_reason`` event; token counts come from the usage chunk."""
    result = RequestResult(row_id=row_id)
    parts: list[str] = []
    usage: Mapping[str, Any] | None = None
    done = False
    result.t_send = time.perf_counter()
    try:
        with urllib.request.urlopen(
            _request(base_url.rstrip("/") + "/v1/chat/completions", payload), timeout=timeout
        ) as resp:
            result.status = resp.status
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                now = time.perf_counter()
                if event.get("error"):
                    result.error = f"stream error: {json.dumps(event['error'])[:300]}"
                    break
                choices = event.get("choices") or []
                if choices:
                    choice = choices[0]
                    delta = choice.get("delta") or {}
                    content = delta.get("content")
                    # A role-only (or otherwise empty) delta can precede prefill; only generated text counts as first token.
                    if result.t_first is None and (content or delta.get("reasoning_content") or delta.get("reasoning")):
                        result.t_first = now
                    if content:
                        parts.append(content)
                    if choice.get("finish_reason") is not None:
                        result.finish_reason = choice["finish_reason"]
                        result.t_finish = now
                if event.get("usage"):
                    usage = event["usage"]
                metrics = event.get("metrics")
                if isinstance(metrics, Mapping) and metrics.get("speculative_decoding") is not None:
                    result.spec = metrics["speculative_decoding"]
    except urllib.error.HTTPError as exc:
        result.status, result.error = exc.code, _http_error(exc)
        return result
    except (urllib.error.URLError, OSError, ValueError) as exc:
        result.error = f"{type(exc).__name__}: {exc}"
        return result
    result.text = "".join(parts)
    if result.error is None and not done:
        result.error = "stream ended without [DONE]"
    return _finalize(result, usage)


def scrape(base_url: str, model_name: str | None, timeout: float = 30.0) -> MetricsSnapshot:
    with urllib.request.urlopen(base_url.rstrip("/") + "/metrics", timeout=timeout) as resp:
        text = resp.read().decode("utf-8")
    return snapshot_from_text(text, model_name)


def wait_idle(
    base_url: str,
    model_name: str | None,
    *,
    settle: float = 1.0,
    timeout: float = 120.0,
    poll: float = 0.25,
) -> tuple[bool, MetricsSnapshot]:
    """Sleep ``settle`` seconds, then poll until no request is running or waiting; returns ``(idle, last snapshot)``."""
    time.sleep(settle)
    deadline = time.monotonic() + timeout
    while True:
        snapshot = scrape(base_url, model_name)
        counters = read_counters(snapshot)
        if counters["running"] == 0 and counters["waiting"] == 0:
            return True, snapshot
        if time.monotonic() >= deadline:
            return False, snapshot
        time.sleep(poll)


def run_concurrent(items: Sequence[T], worker: Callable[[T], R], concurrency: int) -> list[R]:
    """Run ``worker`` over ``items`` with at most ``concurrency`` in flight; keeps input order."""
    if concurrency < 1:
        raise BenchError("concurrency must be >= 1")
    if concurrency == 1:
        return [worker(item) for item in items]
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        return list(pool.map(worker, items))


# ── prompts ─────────────────────────────────────────────────────────────────


def load_prompts(path: Path, tasks: Sequence[str] | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    """Rows with ``row_id``, ``task``, ``messages`` (gate-suite schema) or ``prompt``."""
    rows = []
    for index, row in enumerate(read_jsonl(path)):
        messages = row.get("messages")
        if messages is None and isinstance(row.get("prompt"), str):
            messages = [{"role": "user", "content": row["prompt"]}]
        if not isinstance(messages, list) or not messages:
            raise BenchError(f"{path}: row {index} has neither messages nor prompt")
        entry: dict[str, Any] = {
            "row_id": str(row.get("row_id", row.get("id", index))),
            "task": str(row.get("task", "default")),
            "macro": bool(row.get("macro", True)),
            "messages": messages,
        }
        turns = row.get("turns")
        if turns is not None:
            if not isinstance(turns, list) or not turns or not all(isinstance(t, str) and t for t in turns):
                raise BenchError(f"{path}: row {index} has a malformed `turns` list")
            entry["turns"] = list(turns)
        rows.append(entry)
    if len({row["row_id"] for row in rows}) != len(rows):
        raise BenchError(f"{path}: duplicate row ids")
    if tasks:
        rows = [row for row in rows if row["task"] in set(tasks)]
    return rows[:limit] if limit else rows


def _sampling_from_args(args: argparse.Namespace) -> Sampling:
    return Sampling(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, min_p=args.min_p)


# ── quality / AL pass ───────────────────────────────────────────────────────


def summarize_requests(results: Sequence[RequestResult], k: int = NUM_SPECULATIVE_TOKENS) -> dict[str, Any]:
    """Request-level AL summaries and diagnostics of one window."""
    ok = [result for result in results if result.ok]
    finish = Counter(result.finish_reason or "none" for result in ok)
    with_spec = [result for result in ok if isinstance(result.spec, Mapping)]
    histogram = [0] * (k + 1)
    non_k_steps = 0
    totals = {"num_spec_steps": 0, "num_draft_tokens": 0, "num_accepted_draft_tokens": 0}
    request_als: list[float] = []
    delivered_tokens = 0
    for result in with_spec:
        spec = result.spec or {}
        for key in totals:
            totals[key] += int(spec.get(key) or 0)
        for index, count in enumerate(spec.get("acceptance_histogram") or []):
            if index <= k:
                histogram[index] += int(count)
        drafted = spec.get("per_step_drafted")
        if isinstance(drafted, list):
            non_k_steps += sum(1 for value in drafted if value != k)
        if spec.get("num_spec_steps"):
            request_als.append(float(spec["mean_acceptance_length"]))
            delivered_tokens += max((result.completion_tokens or 0) - 1, 0)
    steps = sum(histogram)
    repetition = [repeated_ngram_rate(result.text) for result in ok]
    return {
        "requests": len(results),
        "errors": len(results) - len(ok),
        "error_samples": [f"{r.row_id}: {r.error}" for r in results if not r.ok][:5],
        "finish_reasons": dict(sorted(finish.items())),
        "truncation_rate": finish.get("length", 0) / len(ok) if ok else None,
        "completion_tokens": sum(result.completion_tokens or 0 for result in ok),
        "with_spec_metrics": len(with_spec),
        "totals": {**totals, "missing": len(ok) - len(with_spec), "non_k_steps": non_k_steps},
        "acceptance_histogram": histogram,
        "per_position_from_histogram": [sum(histogram[i + 1 :]) / steps for i in range(k)] if steps else None,
        "request_mean_al": statistics.fmean(request_als) if request_als else None,
        "delivered_al": (delivered_tokens / totals["num_spec_steps"]) if totals["num_spec_steps"] else None,
        "repeated_4gram_rate_mean": statistics.fmean(repetition) if repetition else None,
        "repeated_4gram_degenerate_share": (sum(1 for rate in repetition if rate >= 0.5) / len(repetition))
        if repetition
        else None,
    }


def _request_record(result: RequestResult) -> dict[str, Any]:
    record: dict[str, Any] = {
        "row_id": result.row_id,
        "task": result.task,
        "status": result.status,
        "error": result.error,
        "finish_reason": result.finish_reason,
        "completion_tokens": result.completion_tokens,
        "prompt_tokens": result.prompt_tokens,
        "spec": result.spec,
        "text": result.text,
    }
    if result.ttft is not None:
        record.update({"ttft": result.ttft, "e2e": result.e2e, "tpot": result.tpot})
    if result.turns is not None:
        record["turns"] = result.turns
    return record


_SPEC_SUMS = ("num_spec_steps", "num_draft_tokens", "num_accepted_draft_tokens")
_SPEC_LISTS = ("per_step_accepted", "per_step_drafted")


def sum_spec_metrics(specs: Sequence[Mapping[str, Any] | None]) -> dict[str, Any] | None:
    """Per-request speculative metrics of several turns as one request: counters and histograms summed, per-step
    lists concatenated, the means recomputed; ``None`` when any turn carried none."""
    turns = [spec for spec in specs if isinstance(spec, Mapping)]
    if not turns or len(turns) != len(specs):
        return None
    combined: dict[str, Any] = {key: sum(int(spec.get(key) or 0) for spec in turns) for key in _SPEC_SUMS}
    histogram = [0] * max(len(spec.get("acceptance_histogram") or []) for spec in turns)
    for spec in turns:
        for index, count in enumerate(spec.get("acceptance_histogram") or []):
            histogram[index] += int(count)
    combined["acceptance_histogram"] = histogram
    for key in _SPEC_LISTS:
        values = [spec.get(key) for spec in turns]
        if all(isinstance(value, list) for value in values):
            combined[key] = [item for value in values for item in value]
    if turns[0].get("num_spec_tokens") is not None:
        combined["num_spec_tokens"] = turns[0]["num_spec_tokens"]
    steps, accepted = combined["num_spec_steps"], combined["num_accepted_draft_tokens"]
    combined["mean_acceptance_length"] = 1.0 + accepted / steps if steps else 0.0
    combined["draft_acceptance_rate"] = accepted / combined["num_draft_tokens"] if combined["num_draft_tokens"] else 0.0
    return combined


def converse(
    base_url: str,
    model: str,
    row: Mapping[str, Any],
    sampling: Sampling,
    max_tokens: int,
    *,
    stream: bool,
    seed: int | None,
    timeout: float,
) -> RequestResult:
    """Run every user turn of ``row`` in order, each reply appended before the next turn (Spec-Bench multi-turn).

    The result spans the conversation: tokens and speculative counters summed, timings from the first send to the
    last finish, the first error kept; ``turns`` holds one record per turn."""
    call = stream_chat if stream else post_chat
    messages: list[dict[str, str]] = []
    results: list[RequestResult] = []
    for turn in row["turns"]:
        messages.append({"role": "user", "content": turn})
        payload = chat_payload(model, messages, sampling, max_tokens, stream=stream, seed=seed)
        result = call(base_url, payload, str(row["row_id"]), timeout)
        results.append(result)
        if not result.ok:
            break
        messages.append({"role": "assistant", "content": result.text})
    first, last = results[0], results[-1]
    combined = RequestResult(
        row_id=str(row["row_id"]),
        status=last.status,
        error=next((result.error for result in results if result.error is not None), None),
        finish_reason=last.finish_reason,
        text="\n\n".join(result.text for result in results),
        completion_tokens=(
            sum(r.completion_tokens or 0 for r in results)
            if all(r.completion_tokens is not None for r in results)
            else None
        ),
        prompt_tokens=(
            sum(r.prompt_tokens or 0 for r in results) if all(r.prompt_tokens is not None for r in results) else None
        ),
        spec=sum_spec_metrics([result.spec for result in results]),
        t_send=first.t_send,
        t_first=first.t_first,
        t_finish=last.t_finish,
    )
    if combined.error is None and len(results) != len(row["turns"]):
        combined.error = "conversation ended before its last turn"
    combined.turns = [{"turn": index, **_request_record(result)} for index, result in enumerate(results)]
    return combined


def measure_window(
    base_url: str,
    model: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    sampling: Sampling,
    max_tokens: int,
    concurrency: int,
    timeout: float,
    stream: bool,
    spec: bool,
    request_metrics: bool = False,
    k: int = NUM_SPECULATIVE_TOKENS,
    seed_base: int = 0,
    settle: float = 1.0,
    idle_timeout: float = 120.0,
    multi_turn: bool = False,
) -> tuple[dict[str, Any], list[RequestResult]]:
    """Scrape, run ``rows`` at fixed concurrency, wait for drain, scrape; returns window + results.

    With ``multi_turn`` a row with several ``turns`` is one conversation (:func:`converse`) inside the window."""
    idle_before, before_snapshot = wait_idle(base_url, model, settle=0.0, timeout=idle_timeout)
    before = read_counters(before_snapshot, k)

    def worker(item: tuple[int, Mapping[str, Any]]) -> RequestResult:
        index, row = item
        if multi_turn and len(row.get("turns") or ()) > 1:
            result = converse(
                base_url, model, row, sampling, max_tokens, stream=stream, seed=seed_base + index, timeout=timeout
            )
        else:
            payload = chat_payload(model, row["messages"], sampling, max_tokens, stream=stream, seed=seed_base + index)
            call = stream_chat if stream else post_chat
            result = call(base_url, payload, str(row["row_id"]), timeout)
        result.task = row.get("task")
        return result

    started = time.perf_counter()
    results = run_concurrent(list(enumerate(rows)), worker, concurrency)
    elapsed = time.perf_counter() - started
    idle_after, after_snapshot = wait_idle(base_url, model, settle=settle, timeout=idle_timeout)
    after = read_counters(after_snapshot, k)
    delta = counter_delta(before, after)
    summary = summarize_requests(results, k)
    request_totals = summary["totals"] if spec and request_metrics else None
    violations = check_window(
        delta,
        k=k,
        spec=spec,
        idle_before=idle_before,
        idle_after=idle_after,
        request_totals=request_totals,
        errors=summary["errors"],
    )
    window = {
        "seconds": elapsed,
        "before": before,
        "after": after,
        "delta": delta,
        "metrics": window_metrics(delta, k) if spec else None,
        "violations": violations,
        "valid": not violations,
    }
    return {"window": window, "requests": summary}, results


def run_quality(args: argparse.Namespace) -> dict[str, Any]:
    """AL/quality pass: one Prometheus window per task on the spec server."""
    sampling = _sampling_from_args(args)
    rows = load_prompts(args.prompts, args.tasks, args.limit)
    if not rows:
        raise BenchError(f"no prompts selected from {args.prompts}")
    k = args.num_spec_tokens
    task_order = list(dict.fromkeys(row["task"] for row in rows))
    macro_flags = {row["task"]: row["macro"] for row in rows}
    expect_request_metrics = args.request_metrics == "detailed"
    if args.warmup:
        warm = [rows[index % len(rows)] for index in range(args.warmup)]
        run_concurrent(
            warm,
            lambda row: post_chat(
                args.base_url,
                chat_payload(args.model, row["messages"], sampling, args.warmup_max_tokens),
                str(row["row_id"]),
                args.timeout,
            ),
            args.concurrency,
        )
    tasks: dict[str, Any] = {}
    per_task_requests: dict[str, list[tuple[int, int]]] = {}
    records: list[dict[str, Any]] = []
    for task in task_order:
        task_rows = [row for row in rows if row["task"] == task]
        measured, results = measure_window(
            args.base_url,
            args.model,
            task_rows,
            sampling=sampling,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            timeout=args.timeout,
            stream=False,
            spec=True,
            request_metrics=expect_request_metrics,
            k=k,
            seed_base=args.seed,
            settle=args.settle,
            multi_turn=args.multi_turn,
        )
        window, summary = measured["window"], measured["requests"]
        records.extend(_request_record(result) for result in results)
        per_task_requests[task] = [
            (int(result.spec["num_spec_steps"]), int(result.spec["num_accepted_draft_tokens"]))
            for result in results
            if result.ok and isinstance(result.spec, Mapping)
        ]
        metrics = window["metrics"] or {}
        tasks[task] = {
            "rows": len(task_rows),
            "macro": macro_flags[task],
            "pooled_al": metrics.get("al"),
            "acceptance_rate": metrics.get("acceptance_rate_from_al"),
            "per_position": metrics.get("per_position"),
            "window": window,
            "requests": summary,
        }
    macro_tasks = [task for task in task_order if macro_flags[task]]
    macro_values = [tasks[task]["pooled_al"] for task in macro_tasks]
    macro_al = statistics.fmean(macro_values) if macro_values and None not in macro_values else None
    bootstrap = (
        bootstrap_macro_al(per_task_requests, macro_tasks, resamples=args.bootstrap_resamples, seed=args.bootstrap_seed)
        if expect_request_metrics
        else None
    )
    if bootstrap is not None:
        for task, ci in bootstrap["task_ci"].items():
            tasks[task]["bootstrap_ci"] = ci
    pooled_steps = sum(tasks[task]["window"]["delta"]["drafts"] for task in task_order)
    pooled_accepted = sum(tasks[task]["window"]["delta"]["accepted"] for task in task_order)
    violations = [f"{task}: {v}" for task in task_order for v in tasks[task]["window"]["violations"]]
    report = {
        "schema": SCHEMA_QUALITY,
        "label": args.label,
        "created_utc": utc_now(),
        "base_url": args.base_url,
        "model": args.model,
        "prompts": {"path": str(args.prompts), "sha256": sha256_file(args.prompts), "rows": len(rows)},
        "sampling": asdict(sampling),
        "max_tokens": args.max_tokens,
        "concurrency": args.concurrency,
        "num_spec_tokens": k,
        "multi_turn": bool(args.multi_turn),
        "request_metrics": args.request_metrics,
        "warmup_requests": args.warmup,
        "limit": args.limit,
        "task_order": task_order,
        "tasks": tasks,
        "macro": {
            "tasks": macro_tasks,
            "al": macro_al,
            "acceptance_rate": ((macro_al - 1.0) / k) if macro_al is not None else None,
            "bootstrap": bootstrap,
        },
        "separate": {task: tasks[task]["pooled_al"] for task in task_order if not macro_flags[task]},
        "pooled_all_tasks_al": pooled_al(pooled_steps, pooled_accepted),
        "errors": sum(tasks[task]["requests"]["errors"] for task in task_order),
        "violations": violations,
        "valid": not violations,
    }
    if args.responses_out:
        Path(args.responses_out).parent.mkdir(parents=True, exist_ok=True)
        with Path(args.responses_out).open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    return report


# ── correctness pass ────────────────────────────────────────────────────────


def _token_id(token: Any) -> int | None:
    if isinstance(token, str) and token.startswith("token_id:"):
        try:
            return int(token.split(":", 1)[1])
        except ValueError:
            return None
    return None


def trace_from_response(result: RequestResult) -> dict[str, Any]:
    """Compact per-token trace (ids, sampled logprob, top-k) of one response."""
    record: dict[str, Any] = {
        "row_id": result.row_id,
        "task": result.task,
        "status": result.status,
        "error": result.error,
        "finish_reason": result.finish_reason,
        "completion_tokens": result.completion_tokens,
        "text_sha256": hashlib.sha256(result.text.encode("utf-8")).hexdigest(),
        "ids": [],
        "lp": [],
        "top": [],
        "nan_logprobs": 0,
    }
    if result.body is None:
        return record
    choice = (result.body.get("choices") or [{}])[0]
    content = ((choice.get("logprobs") or {}).get("content")) or []
    nan = 0
    for entry in content:
        token = _token_id(entry.get("token"))
        logprob = entry.get("logprob")
        if token is None:
            record["error"] = (
                record["error"] or "logprob tokens are not 'token_id:N' (return_tokens_as_token_ids ignored)"
            )
            break
        if not isinstance(logprob, int | float) or not math.isfinite(logprob):
            nan += 1
            logprob = None
        top: list[list[float]] = []
        for candidate in entry.get("top_logprobs") or []:
            candidate_id = _token_id(candidate.get("token"))
            candidate_lp = candidate.get("logprob")
            if candidate_id is None:
                continue
            if not isinstance(candidate_lp, int | float) or not math.isfinite(candidate_lp):
                nan += 1
                continue
            top.append([candidate_id, float(candidate_lp)])
        record["ids"].append(token)
        record["lp"].append(logprob)
        record["top"].append(top)
    record["nan_logprobs"] = nan
    if nan and record["error"] is None:
        record["error"] = f"{nan} NaN/missing logprob value(s)"
    token_ids = choice.get("token_ids")
    if isinstance(token_ids, list):
        record["token_ids_match"] = token_ids[: len(record["ids"])] == record["ids"]
    if result.ok and not content:
        record["error"] = record["error"] or "response carried no logprobs"
    return record


def run_correctness_trace(args: argparse.Namespace) -> dict[str, Any]:
    sampling = _sampling_from_args(args)
    if not sampling.greedy:
        raise BenchError("the correctness pass runs at temperature 0")
    rows = load_prompts(args.prompts, args.tasks, args.limit)

    def worker(row: Mapping[str, Any]) -> dict[str, Any]:
        payload = chat_payload(args.model, row["messages"], sampling, args.max_tokens, top_logprobs=args.top_logprobs)
        result = post_chat(args.base_url, payload, str(row["row_id"]), args.timeout)
        result.task = row.get("task")
        return trace_from_response(result)

    traces = run_concurrent(rows, worker, args.concurrency)
    meta = {
        "label": args.label,
        "arm": args.arm,
        "created_utc": utc_now(),
        "base_url": args.base_url,
        "model": args.model,
        "prompts": {"path": str(args.prompts), "sha256": sha256_file(args.prompts), "rows": len(rows)},
        "sampling": asdict(sampling),
        "max_tokens": args.max_tokens,
        "top_logprobs": args.top_logprobs,
        "concurrency": args.concurrency,
    }
    errors = sum(1 for trace in traces if trace["error"])
    # One JSON document (the orchestrator reads every --out file as JSON).
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.out).open("w", encoding="utf-8") as handle:
        json.dump({"schema": SCHEMA_TRACE, "meta": meta, "errors": errors, "records": traces}, handle, sort_keys=True)
        handle.write("\n")
    return {"schema": SCHEMA_TRACE, **meta, "errors": errors, "out": str(args.out)}


def load_trace(path: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    document = read_json(path)
    if not isinstance(document, Mapping) or document.get("schema") != SCHEMA_TRACE:
        raise BenchError(f"{path} is not a {SCHEMA_TRACE} trace")
    records = {str(row["row_id"]): row for row in document.get("records") or []}
    if len(records) != len(document.get("records") or []):
        raise BenchError(f"{path}: duplicate row ids in the trace")
    return dict(document.get("meta") or {}), records


def first_divergence(
    reference: Mapping[str, Any], other: Mapping[str, Any], eos_ids: Sequence[int] = QWEN3_EOS_TOKEN_IDS
) -> dict[str, Any] | None:
    """Locate the first differing token and the reference-side logit margin there.

    ``margin`` is the reference logprob gap in nats; a strict-prefix sequence uses the EOS id as its token."""
    ref_ids, other_ids = list(reference["ids"]), list(other["ids"])
    limit = min(len(ref_ids), len(other_ids))
    index = next((i for i in range(limit) if ref_ids[i] != other_ids[i]), None)
    if index is None:
        if len(ref_ids) == len(other_ids):
            return None
        index = limit
    ref_token = ref_ids[index] if index < len(ref_ids) else None
    other_token = other_ids[index] if index < len(other_ids) else None
    entry: dict[str, Any] = {"index": index, "ref_token": ref_token, "other_token": other_token, "kind": "token"}
    if ref_token is None:
        # The reference stopped here; its distribution at this position was not returned.
        entry.update({"kind": "reference_stopped", "margin": None, "in_ref_topk": None})
        return entry
    ref_top = {int(token): float(lp) for token, lp in reference["top"][index]}
    ref_lp = reference["lp"][index]
    candidates = [other_token] if other_token is not None else list(eos_ids)
    if other_token is None:
        entry["kind"] = "other_stopped"
    other_lp = max((ref_top[token] for token in candidates if token in ref_top), default=None)
    entry["in_ref_topk"] = other_lp is not None
    entry["margin"] = (ref_lp - other_lp) if (other_lp is not None and ref_lp is not None) else None
    if other_token is not None and index < len(other["top"]):
        other_top = {int(token): float(lp) for token, lp in other["top"][index]}
        own = other["lp"][index]
        entry["other_margin"] = (own - other_top[ref_token]) if (ref_token in other_top and own is not None) else None
    return entry


def compare_traces(
    reference: Mapping[str, Mapping[str, Any]],
    other: Mapping[str, Mapping[str, Any]],
    eos_ids: Sequence[int] = QWEN3_EOS_TOKEN_IDS,
) -> dict[str, Any]:
    """First-divergence statistics of ``other`` against ``reference`` (same prompts)."""
    common = sorted(set(reference) & set(other))
    unmatched = sorted(set(reference) ^ set(other))
    divergences: list[dict[str, Any]] = []
    errors: list[str] = []
    truncation = {"ref_only": 0, "other_only": 0}
    compared = 0
    for row_id in common:
        ref, oth = reference[row_id], other[row_id]
        if ref.get("error") or oth.get("error"):
            errors.append(f"{row_id}: ref={ref.get('error')} other={oth.get('error')}")
            continue
        compared += 1
        ref_trunc, oth_trunc = ref.get("finish_reason") == "length", oth.get("finish_reason") == "length"
        truncation["ref_only"] += int(ref_trunc and not oth_trunc)
        truncation["other_only"] += int(oth_trunc and not ref_trunc)
        divergence = first_divergence(ref, oth, eos_ids)
        if divergence is not None:
            divergences.append({"row_id": row_id, **divergence})
    margins = [entry["margin"] for entry in divergences if entry.get("margin") is not None]
    return {
        "rows": len(common),
        "compared": compared,
        "unmatched_rows": unmatched,
        "errors": errors,
        "diverged": len(divergences),
        "divergence_rate": len(divergences) / compared if compared else None,
        "margin_p95": percentile(margins, 0.95),
        "margin_max": max(margins) if margins else None,
        "not_in_topk": [entry["row_id"] for entry in divergences if entry.get("in_ref_topk") is False],
        "unmeasured": [entry["row_id"] for entry in divergences if entry.get("margin") is None],
        "truncation": {
            **truncation,
            "paired": paired_degradation(truncation["other_only"], truncation["ref_only"], compared)
            if compared
            else None,
        },
        "divergences": divergences,
    }


def correctness_verdict(
    baseline_floor: Mapping[str, Any] | None,
    spec_runs: Mapping[str, Mapping[str, Any]],
    *,
    margin_hard: float = MARGIN_HARD_NATS,
    p95_ratio: float = P95_WARN_RATIO,
    p95_abs: float = P95_WARN_NATS,
) -> dict[str, Any]:
    """C-gate: hard fail on any first-divergence margin > 1 nat or a spec token
    outside the baseline top-5 (or any transport/NaN error); warn when the spec p95
    margin exceeds 2x the baseline-restart p95 or 0.25 nat."""
    failures: list[str] = []
    warnings: list[str] = []
    floor_p95 = baseline_floor.get("margin_p95") if baseline_floor else None
    if baseline_floor is None:
        warnings.append("no baseline-vs-baseline restart floor supplied")
    elif baseline_floor["errors"] or baseline_floor["unmatched_rows"]:
        failures.append("baseline restart traces have errors or unmatched rows; the floor is unusable")
    for name, run in spec_runs.items():
        if run["errors"]:
            failures.append(f"{name}: {len(run['errors'])} request error(s) (HTTP/timeout/empty/NaN must be 0)")
        if run["unmatched_rows"]:
            failures.append(f"{name}: {len(run['unmatched_rows'])} prompt(s) missing in one trace")
        too_wide = [
            entry["row_id"]
            for entry in run["divergences"]
            if entry.get("margin") is not None and entry["margin"] > margin_hard
        ]
        if too_wide:
            failures.append(f"{name}: first-divergence margin > {margin_hard} nat at {too_wide[:10]}")
        if run["not_in_topk"]:
            failures.append(f"{name}: spec token outside the baseline top-{TOP_K_HARD} at {run['not_in_topk'][:10]}")
        if run["unmeasured"]:
            warnings.append(f"{name}: {len(run['unmeasured'])} divergence(s) without a measurable margin")
        p95 = run["margin_p95"]
        if p95 is not None:
            if p95 > p95_abs:
                warnings.append(f"{name}: margin p95 {p95:.4f} > {p95_abs} nat")
            if floor_p95 is not None and floor_p95 > 0 and p95 > p95_ratio * floor_p95:
                warnings.append(f"{name}: margin p95 {p95:.4f} > {p95_ratio}x baseline floor p95 {floor_p95:.4f}")
            if baseline_floor is not None and (floor_p95 is None or floor_p95 == 0) and run["diverged"]:
                warnings.append(f"{name}: spec diverges while the baseline restart never does")
        paired = (run.get("truncation") or {}).get("paired")
        if paired and paired["verdict"] == "fail":
            failures.append(f"{name}: truncation (format) failures rise significantly vs baseline")
        elif paired and paired["verdict"] == "warn":
            warnings.append(f"{name}: truncation (format) failures above baseline")
    return {
        "status": "fail" if failures else ("warn" if warnings else "pass"),
        "failures": failures,
        "warnings": warnings,
    }


def run_correctness_check(args: argparse.Namespace) -> dict[str, Any]:
    _, reference = load_trace(args.reference)
    floor = None
    if args.baseline_repeat:
        _, repeat = load_trace(args.baseline_repeat)
        floor = compare_traces(reference, repeat, args.eos_token_ids)
    spec_runs = {}
    for path in args.spec:
        _, spec = load_trace(path)
        spec_runs[Path(path).name] = compare_traces(reference, spec, args.eos_token_ids)
    verdict = correctness_verdict(floor, spec_runs, margin_hard=args.margin_hard)
    return {
        "schema": SCHEMA_CORRECTNESS,
        "created_utc": utc_now(),
        "reference": {"path": str(args.reference), "sha256": sha256_file(args.reference)},
        "baseline_floor": floor,
        "spec": spec_runs,
        **verdict,
    }


# ── speed ───────────────────────────────────────────────────────────────────


def run_speed_window(args: argparse.Namespace) -> dict[str, Any]:
    """One timed window on one server (one arm, one concurrency, one round)."""
    sampling = _sampling_from_args(args)
    rows = load_prompts(args.prompts, None, args.limit)
    concurrency = args.concurrency
    if args.warmup < 2 * concurrency:
        raise BenchError(f"--warmup must be >= 2*concurrency ({2 * concurrency})")
    warm = [rows[index % len(rows)] for index in range(args.warmup)]
    run_concurrent(
        warm,
        lambda row: stream_chat(
            args.base_url,
            chat_payload(args.model, row["messages"], sampling, args.warmup_max_tokens, stream=True),
            str(row["row_id"]),
            args.timeout,
        ),
        concurrency,
    )
    spec = args.arm == "spec"
    measured, results = measure_window(
        args.base_url,
        args.model,
        rows,
        sampling=sampling,
        max_tokens=args.max_tokens,
        concurrency=concurrency,
        timeout=args.timeout,
        stream=True,
        spec=spec,
        k=args.num_spec_tokens,
        seed_base=args.seed,
        settle=args.settle,
    )
    window = measured["window"]
    if any(result.spec is not None for result in results):
        window["violations"].append(
            "responses carry per-request spec metrics: timing runs must not use --per-request-spec-decode-metrics"
        )
        window["valid"] = False
    sends = [result.t_send for result in results]
    finishes = [result.t_finish for result in results if result.t_finish is not None]
    wall = (max(finishes) - min(sends)) if finishes else None
    tokens = sum(result.completion_tokens or 0 for result in results if result.ok)
    requests = [
        {
            "row_id": result.row_id,
            "task": result.task,
            "error": result.error,
            "finish_reason": result.finish_reason,
            "completion_tokens": result.completion_tokens,
            "ttft": result.ttft,
            "tpot": result.tpot,
            "e2e": result.e2e,
            "text_sha256": hashlib.sha256(result.text.encode("utf-8")).hexdigest(),
        }
        for result in results
    ]
    ok = [result for result in results if result.ok]
    return {
        "schema": SCHEMA_SPEED_WINDOW,
        "created_utc": utc_now(),
        "label": args.label,
        "arm": args.arm,
        "round": args.round,
        "concurrency": concurrency,
        "base_url": args.base_url,
        "model": args.model,
        "prompts": {"path": str(args.prompts), "sha256": sha256_file(args.prompts), "rows": len(rows)},
        "sampling": asdict(sampling),
        "max_tokens": args.max_tokens,
        "warmup": {"requests": args.warmup, "max_tokens": args.warmup_max_tokens},
        "wall_seconds": wall,
        "completion_tokens": tokens,
        "throughput_tokens_per_second": (tokens / wall) if wall else None,
        "median_ttft": median(r.ttft for r in ok if r.ttft is not None),
        "median_tpot": median(r.tpot for r in ok if r.tpot is not None),
        "median_e2e": median(r.e2e for r in ok if r.e2e is not None),
        "finish_reasons": dict(Counter(result.finish_reason or "none" for result in ok)),
        "al": (window["metrics"] or {}).get("al") if spec else None,
        "window": window,
        "violations": window["violations"],
        "valid": window["valid"],
        "requests": requests,
    }


def round_speedup(baseline: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Speedup of ``candidate`` over ``baseline`` for one paired round.

    C1: median per-prompt ``TPOT_baseline / TPOT_candidate``. C>1: ratio of ``Σ completion_tokens / wall time``."""
    concurrency = baseline["concurrency"]
    if candidate["concurrency"] != concurrency:
        raise BenchError("paired windows must use the same concurrency")
    if baseline["prompts"]["sha256"] != candidate["prompts"]["sha256"]:
        raise BenchError("paired windows must use the same prompt file")
    base_rows = {row["row_id"]: row for row in baseline["requests"] if not row["error"]}
    cand_rows = {row["row_id"]: row for row in candidate["requests"] if not row["error"]}
    common = sorted(set(base_rows) & set(cand_rows))
    tpot_ratios = [
        base_rows[row]["tpot"] / cand_rows[row]["tpot"]
        for row in common
        if base_rows[row]["tpot"] and cand_rows[row]["tpot"]
    ]
    ttft_ratios = [
        base_rows[row]["ttft"] / cand_rows[row]["ttft"]
        for row in common
        if base_rows[row]["ttft"] and cand_rows[row]["ttft"]
    ]
    e2e_identical = [
        base_rows[row]["e2e"] / cand_rows[row]["e2e"]
        for row in common
        if base_rows[row]["text_sha256"] == cand_rows[row]["text_sha256"]
        and base_rows[row]["e2e"]
        and cand_rows[row]["e2e"]
    ]
    throughput = (
        candidate["throughput_tokens_per_second"] / baseline["throughput_tokens_per_second"]
        if candidate["throughput_tokens_per_second"] and baseline["throughput_tokens_per_second"]
        else None
    )
    statistic = median(tpot_ratios) if concurrency == 1 else throughput
    return {
        "speedup": statistic,
        "statistic": "median_tpot_ratio" if concurrency == 1 else "throughput_ratio",
        "throughput_ratio": throughput,
        "median_tpot_ratio": median(tpot_ratios),
        "median_ttft_ratio": median(ttft_ratios),
        "median_e2e_ratio_identical_outputs": median(e2e_identical),
        "identical_outputs": len(e2e_identical),
        "paired_prompts": len(common),
    }


def noise_sigma(aa_ratios: Sequence[float]) -> float | None:
    """A/A noise: RMS deviation of A/A ratios from 1 (their expected value)."""
    if not aa_ratios:
        return None
    return math.sqrt(sum((ratio - 1.0) ** 2 for ratio in aa_ratios) / len(aa_ratios))


def speed_decision(
    statistic: float | None, threshold: float, sigma: float | None, k: float = AA_SIGMA_MULTIPLIER
) -> str:
    """pass / inconclusive (within k·sigma below the threshold: add rounds) / fail."""
    if statistic is None:
        return "invalid"
    if statistic >= threshold:
        return "pass"
    if sigma is None:
        return "incomplete"
    return "inconclusive" if statistic >= threshold - k * sigma else "fail"


def _by_round(windows: Sequence[Mapping[str, Any]]) -> dict[int, Mapping[str, Any]]:
    out: dict[int, Mapping[str, Any]] = {}
    for window in windows:
        if window.get("schema") != SCHEMA_SPEED_WINDOW:
            raise BenchError("speed-compare inputs must be speed-window outputs")
        if window["round"] in out:
            raise BenchError(f"duplicate round {window['round']}")
        out[window["round"]] = window
    return out


def compare_speed(
    baseline: Sequence[Mapping[str, Any]],
    spec: Sequence[Mapping[str, Any]],
    *,
    threshold: float,
    min_rounds: int,
    aa_first: Sequence[Mapping[str, Any]] = (),
    aa_second: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Paired-round speedup with the A/A noise band and the inconclusive rule."""
    base_rounds, spec_rounds = _by_round(baseline), _by_round(spec)
    if set(base_rounds) != set(spec_rounds):
        raise BenchError(f"baseline rounds {sorted(base_rounds)} != spec rounds {sorted(spec_rounds)}")
    every = (*baseline, *spec, *aa_first, *aa_second)
    concurrencies = {window["concurrency"] for window in every}
    if len(concurrencies) != 1:
        raise BenchError(f"mixed concurrency levels {sorted(concurrencies)}")
    protocol = {
        (window["prompts"]["sha256"], json.dumps(window["sampling"], sort_keys=True), window["max_tokens"])
        for window in every
    }
    if len(protocol) != 1:
        raise BenchError("all windows must share the prompt file, sampling and max_tokens")
    invalid = [
        f"{window['arm']} round {window['round']}: {'; '.join(window['window']['violations'])}"
        for window in every
        if not window["valid"]
    ]
    rounds = []
    for number in sorted(base_rounds):
        paired = round_speedup(base_rounds[number], spec_rounds[number])
        paired["round"] = number
        paired["al"] = spec_rounds[number].get("al")
        paired["rho"] = (paired["al"] / paired["speedup"]) if paired["al"] and paired["speedup"] else None
        rounds.append(paired)
    aa_ratios: list[float] = []
    aa_a, aa_b = _by_round(aa_first), _by_round(aa_second)
    if set(aa_a) != set(aa_b):
        raise BenchError("A/A windows must come in matching rounds")
    for number in sorted(aa_a):
        value = round_speedup(aa_a[number], aa_b[number])["speedup"]
        if value is not None:
            aa_ratios.append(value)
    speedups = [entry["speedup"] for entry in rounds if entry["speedup"] is not None]
    statistic = median(speedups)
    sigma = noise_sigma(aa_ratios)
    if invalid:
        decision = "invalid"
    elif len(speedups) < min_rounds:
        decision = "incomplete"
    else:
        decision = speed_decision(statistic, threshold, sigma)
    concurrency = next(iter(concurrencies))
    return {
        "schema": SCHEMA_SPEED,
        "concurrency": concurrency,
        "statistic": "median_tpot_ratio" if concurrency == 1 else "throughput_ratio",
        "threshold": threshold,
        "rounds": rounds,
        "median_speedup": statistic,
        "min_speedup": min(speedups) if speedups else None,
        "max_speedup": max(speedups) if speedups else None,
        "min_rounds": min_rounds,
        "aa": {"ratios": aa_ratios, "sigma": sigma, "band": [threshold - AA_SIGMA_MULTIPLIER * sigma, threshold]}
        if sigma is not None
        else {"ratios": aa_ratios, "sigma": None, "band": None},
        "invalid_windows": invalid,
        "sampling": dict(baseline[0]["sampling"]) if baseline else None,
        "max_tokens": baseline[0]["max_tokens"] if baseline else None,
        "decision": decision,
        "median_ttft_ratio": median(e["median_ttft_ratio"] for e in rounds if e["median_ttft_ratio"] is not None),
    }


# ── Gate Spec and aggregate ─────────────────────────────────────────────────


def build_gate_spec(
    *,
    method: str,
    suite_manifest: Mapping[str, Any],
    suite_manifest_sha256: str,
    control_al_reference: float | None = None,
    serving: Mapping[str, Any] | None = None,
    quality_concurrency: int = 16,
    speed_concurrency: Sequence[int] = (1, 8, 32),
    c32_report_only: str | None = None,
) -> dict[str, Any]:
    """The frozen Gate Spec (written once). AL is reported, never gated; C and S keep their thresholds.

    ``control_al_reference`` (DSpark with an official draft only) arms the per-session control re-measure."""
    if method not in VLLM_METHOD:
        raise BenchError(f"unknown method {method!r}")
    files = suite_manifest.get("files") or {}
    subsets = suite_manifest.get("subsets") or {}
    request = suite_manifest.get("request") or {}
    multi_turn = bool(suite_manifest.get("multi_turn"))
    control = None
    if control_al_reference is not None:
        if method != "dspark":
            raise BenchError(
                "there is no comparable public K=7 control to re-measure; do not pass --control-al-reference"
            )
        control = {
            "subset_file": (subsets.get("control") or {}).get("file"),
            "subset_sha256": (subsets.get("control") or {}).get("sha256"),
            "rows": (subsets.get("control") or {}).get("rows"),
            "statistic": "task_macro_pooled_al",
            "al_reference": control_al_reference,
            "tolerance": CONTROL_TOLERANCE,
            "rule": "every eval session re-measures the official control on the subset; |AL/ref-1| > 3% voids it",
        }
    s_gates: dict[str, dict[str, Any]] = {
        str(c): {"min_speedup": S_GATES[c], "min_rounds": MIN_ROUNDS[c]} for c in speed_concurrency
    }
    if "1" in s_gates:
        s_gates["1"]["recommended"] = S_C1_TARGET
    if c32_report_only:
        s_gates["32"]["report_only"] = True
        s_gates["32"]["approval"] = c32_report_only
    return {
        "schema": SCHEMA_GATE_SPEC,
        "method": method,
        "frozen_utc": utc_now(),
        "suite": {
            "name": suite_manifest.get("suite"),
            "manifest_sha256": suite_manifest_sha256,
            "source": suite_manifest.get("source"),
            "seed": suite_manifest.get("seed"),
            "gate_suite_sha256": (files.get("gate_suite.jsonl") or {}).get("sha256"),
            "total_rows": suite_manifest.get("total_rows"),
            "tasks": [
                {key: task.get(key) for key in ("task", "rows", "rows_sha256", "row_ids_sha256", "macro", "separate")}
                for task in suite_manifest.get("tasks", [])
            ],
            "macro_tasks": suite_manifest.get("macro_tasks"),
            "separate_tasks": suite_manifest.get("separate_tasks"),
            "multi_turn": multi_turn,
        },
        "request": {
            "endpoint": "/v1/chat/completions",
            "first_turn_only": bool(request.get("first_turn_only", not multi_turn)),
            "turns": request.get("turns", "all" if multi_turn else "first"),
            "system_prompt": None,
            "chat_template_kwargs": {"enable_thinking": False},
            "max_tokens": 2048,
            "n": 1,
        },
        "sampling": {
            "gate": {**asdict(Sampling()), "draft_sample_method": "greedy"},
            "report_only": [
                {"name": "qwen3_non_thinking_recommended", "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}
            ],
        },
        "speculative": {
            "vllm_method": VLLM_METHOD[method],
            "num_speculative_tokens": NUM_SPECULATIVE_TOKENS,
            "draft_attention_backend": "TRITON_ATTN",
            "prefix_caching": False,
            "rejection_sample_method": "standard",
            "adaptive_verification": False,
        },
        "serving": dict(serving or {}),
        "aggregation": {
            "statistic": "task_macro_of_pooled_al",
            "pooled_al": "1 + Δaccepted / Δdrafts per task window (Prometheus)",
            "macro_tasks": suite_manifest.get("macro_tasks"),
            "decision": "point_estimate",
            "bootstrap": {"resamples": 2000, "seed": 980406, "level": 0.95, "report_only": True},
            "verdict": "report_only",
        },
        "concurrency": {"quality": quality_concurrency, "speed": list(speed_concurrency)},
        "thresholds": {
            "s": s_gates,
            "c": {
                "errors": 0,
                "margin_hard_nats": MARGIN_HARD_NATS,
                "top_k_hard": TOP_K_HARD,
                "p95_warn_ratio": P95_WARN_RATIO,
                "p95_warn_nats": P95_WARN_NATS,
                "gsm8k": {
                    "rows": 1319,
                    "temperature": 0.0,
                    "hard": f"one-sided exact McNemar p<{MCNEMAR_HARD_P} and net drop>{MCNEMAR_HARD_DROP_PP}pp",
                    "warn": f"net drop>{MCNEMAR_WARN_DROP_PP}pp or p<{MCNEMAR_WARN_P}",
                },
                "load_invariance_tolerance": LOAD_INVARIANCE_TOLERANCE,
            },
        },
        "control": control,
        "speed": {
            "prompt_file": (subsets.get("speed") or {}).get("file"),
            "prompt_sha256": (subsets.get("speed") or {}).get("sha256"),
            "rows": (subsets.get("speed") or {}).get("rows"),
            "max_tokens": 1024,
            "sampling": asdict(Sampling()),
            "warmup": ">= 2 x concurrency",
            "aa_sigma_multiplier": AA_SIGMA_MULTIPLIER,
            "c1_statistic": "median per-prompt TPOT ratio",
            "cn_statistic": "Σcompletion_tokens / wall-time ratio",
            "inconclusive_extension": {
                "rounds_per_extension": INCONCLUSIVE_ROUNDS_PER_EXTENSION,
                "max_total_rounds_factor": INCONCLUSIVE_MAX_ROUNDS_FACTOR,
                "rule": "within k·sigma below a floor: add ABBA rounds and compare all windows again, up to the cap",
            },
        },
    }


def _macro_from_quality(quality: Mapping[str, Any], tasks: Sequence[str] | None = None) -> float | None:
    names = tasks if tasks is not None else quality["macro"]["tasks"]
    values = [quality["tasks"][task]["pooled_al"] for task in names if task in quality["tasks"]]
    if not values or None in values or len(values) != len(names):
        return None
    return statistics.fmean(values)


def summarize_report_only(document: Mapping[str, Any]) -> dict[str, Any]:
    """Compact view of a report-only quality, speed or GSM8K output."""
    schema = document.get("schema")
    if schema == SCHEMA_QUALITY:
        return {
            "kind": "quality",
            "sampling": document.get("sampling"),
            "al_macro": (document.get("macro") or {}).get("al"),
            "per_task_al": {task: entry.get("pooled_al") for task, entry in (document.get("tasks") or {}).items()},
            "valid": document.get("valid"),
        }
    if schema == SCHEMA_SPEED:
        return {
            "kind": "speed",
            "concurrency": document.get("concurrency"),
            "sampling": document.get("sampling"),
            "median_speedup": document.get("median_speedup"),
            "min_speedup": document.get("min_speedup"),
            "max_speedup": document.get("max_speedup"),
            "decision": document.get("decision"),
        }
    if schema == SCHEMA_GSM8K:
        return {
            "kind": "gsm8k",
            "verdict": document.get("verdict"),
            "items": document.get("items"),
            "samples_per_question": document.get("samples_per_question"),
            "mean_accuracy": document.get("mean_accuracy"),
            "accuracy": document.get("accuracy"),
            "errors": document.get("errors"),
        }
    raise BenchError(
        f"report-only inputs must be quality, speed-compare or GSM8K compare outputs, got schema {schema!r}"
    )


def aggregate(
    gate_spec: Mapping[str, Any],
    gate_spec_sha256: str,
    *,
    quality: Mapping[str, Any] | None = None,
    control: Mapping[str, Any] | None = None,
    correctness: Mapping[str, Any] | None = None,
    gsm8k: Mapping[str, Any] | None = None,
    speed: Sequence[Mapping[str, Any]] = (),
    load_invariance: Sequence[Mapping[str, Any]] = (),
    report_only: Mapping[str, Mapping[str, Any]] | None = None,
    speed_errors: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine pass outputs into the ``dflash_family_report_v1`` section.

    ``speed_errors`` are request errors on speculative-arm timing windows (including retried ones); any is a C failure."""
    if gate_spec.get("schema") != SCHEMA_GATE_SPEC:
        raise BenchError("not a Gate Spec")
    method = gate_spec["method"]
    k = gate_spec["speculative"]["num_speculative_tokens"]
    section: dict[str, Any] = {
        "schema": SCHEMA_REPORT,
        "method": method,
        "created_utc": utc_now(),
        "gate_spec_sha256": gate_spec_sha256,
    }

    # Session validity (positive control re-measure, when the Gate Spec carries a control).
    session: dict[str, Any] = {"valid": True, "reasons": []}
    control_spec = gate_spec.get("control")
    if control_spec:
        if control is None:
            session = {"valid": False, "reasons": ["control re-measure missing for this session"]}
        else:
            measured = _macro_from_quality(control, list(control["macro"]["tasks"]))
            reference = control_spec["al_reference"]
            deviation = (measured / reference - 1.0) if measured is not None else None
            session["control"] = {"al": measured, "reference": reference, "deviation": deviation}
            if control.get("prompts", {}).get("sha256") != control_spec.get("subset_sha256"):
                session["valid"] = False
                session["reasons"].append("control re-measure used a different prompt subset")
            if not control.get("valid"):
                session["valid"] = False
                session["reasons"].append("control window invalid")
            if deviation is None or abs(deviation) > control_spec["tolerance"]:
                session["valid"] = False
                session["reasons"].append(f"control AL deviates {deviation} from the frozen reference (> 3%)")
    section["session"] = session

    # Q: task macro of pooled AL (point estimate), separate tasks apart; reported, never pass/fail.
    q: dict[str, Any] = {"status": "missing"}
    if quality is not None:
        macro_tasks = list(gate_spec["suite"]["macro_tasks"] or quality["macro"]["tasks"])
        macro_al = _macro_from_quality(quality, macro_tasks)
        problems = []
        gate_sampling = {
            key: value for key, value in gate_spec["sampling"]["gate"].items() if key != "draft_sample_method"
        }
        if quality.get("prompts", {}).get("sha256") != gate_spec["suite"].get("gate_suite_sha256"):
            problems.append("quality pass did not use the frozen gate_suite.jsonl")
        elif quality.get("prompts", {}).get("rows") != gate_spec["suite"].get("total_rows"):
            problems.append(
                f"quality pass covered {quality.get('prompts', {}).get('rows')} of "
                f"{gate_spec['suite'].get('total_rows')} gate rows (a --limit run cannot gate)"
            )
        if quality["sampling"] != gate_sampling:
            problems.append(f"quality pass sampling {quality['sampling']} differs from the Gate Spec {gate_sampling}")
        if quality.get("concurrency") != gate_spec["concurrency"]["quality"]:
            problems.append("quality pass concurrency differs from the Gate Spec")
        if not quality.get("valid"):
            problems.append("invalid measurement window(s): " + "; ".join(quality.get("violations", [])[:5]))
        if quality.get("max_tokens") != gate_spec["request"]["max_tokens"]:
            problems.append("max_tokens differs from the Gate Spec")
        if quality.get("num_spec_tokens") != k:
            problems.append("K differs from the Gate Spec")
        if bool(quality.get("multi_turn")) != bool(gate_spec["suite"].get("multi_turn")):
            problems.append(
                "quality pass turns differ from the Gate Spec (multi-turn suites need --multi-turn, others must not)"
            )
        if macro_al is None and not problems:
            problems.append("no task macro AL (a macro task has no pooled AL)")
        q = {
            "status": "invalid" if problems else "reported",
            "problems": problems,
            "al_macro": macro_al,
            "acceptance_rate_derived": ((macro_al - 1.0) / k) if macro_al is not None else None,
            "bootstrap_ci_report_only": (quality["macro"].get("bootstrap") or {}).get("macro_ci"),
            "per_task": {
                task: {
                    "al": entry.get("pooled_al"),
                    "rows": entry.get("rows"),
                    "per_position": entry.get("per_position"),
                    "ci": entry.get("bootstrap_ci"),
                    "macro": entry.get("macro"),
                }
                for task, entry in quality["tasks"].items()
            },
            "separate": quality.get("separate"),
            "request_mean_al": {task: e["requests"].get("request_mean_al") for task, e in quality["tasks"].items()},
            "delivered_al": {task: e["requests"].get("delivered_al") for task, e in quality["tasks"].items()},
        }
    section["q"] = q

    # C: correctness, GSM8K, transport errors, load invariance.
    c_items: dict[str, Any] = {}
    if quality is not None:
        c_items["transport_errors"] = {
            "status": "pass" if quality.get("errors", 0) == 0 else "fail",
            "errors": quality.get("errors", 0),
        }
    if correctness is not None:
        c_items["divergence"] = {
            "status": correctness["status"],
            "failures": correctness["failures"],
            "warnings": correctness["warnings"],
        }
    if gsm8k is not None:
        c_items["gsm8k"] = {
            "status": gsm8k["verdict"],
            "accuracy": gsm8k.get("accuracy"),
            "mcnemar": gsm8k.get("mcnemar"),
            "format": gsm8k.get("format"),
            "problems": gsm8k.get("problems", []),
        }
    if load_invariance:
        speed_sha = (gate_spec.get("speed") or {}).get("prompt_sha256")
        voided = [
            f"C{entry.get('concurrency')}: " + ("; ".join(entry.get("violations") or []) or "window invalid")[:300]
            for entry in load_invariance
            if entry.get("valid") is not True
        ]
        voided += [
            f"C{entry.get('concurrency')}: prompts {entry.get('prompts', {}).get('sha256')} are not the frozen speed set"
            for entry in load_invariance
            if speed_sha and entry.get("prompts", {}).get("sha256") != speed_sha
        ]
        errors = sum(int(entry.get("errors") or 0) for entry in load_invariance)
        by_c = {
            entry["concurrency"]: _macro_from_quality(entry, list(entry["macro"]["tasks"])) for entry in load_invariance
        }
        base = by_c.get(1)
        ratios = {str(c): (value / base) if (base and value is not None) else None for c, value in sorted(by_c.items())}
        bad = [c for c, ratio in ratios.items() if ratio is not None and abs(ratio - 1.0) > LOAD_INVARIANCE_TOLERANCE]
        if errors:
            status = "fail"
        elif voided:
            status = "invalid"
        else:
            status = "warn" if bad or base is None else "pass"
        c_items["load_invariance"] = {
            "status": status,
            "al_by_concurrency": {str(c): value for c, value in sorted(by_c.items())},
            "ratio_to_c1": ratios,
            "tolerance": LOAD_INVARIANCE_TOLERANCE,
            "request_errors": errors,
            "invalid_windows": voided,
        }
    if speed_errors is not None:
        failed = [entry for entry in speed_errors.get("windows") or [] if int(entry.get("errors") or 0) > 0]
        c_items["speed_request_errors"] = {
            "status": "fail" if failed else "pass",
            "errors": sum(int(entry.get("errors") or 0) for entry in failed),
            "windows": failed[:20],
        }
    statuses = [item["status"] for item in c_items.values()]
    # A failed item fails C; an invalid one (a measurement that cannot judge) makes C invalid
    # -- re-measure -- never a spec failure.
    if not c_items:
        c_status = "missing"
    elif "fail" in statuses:
        c_status = "fail"
    elif "invalid" in statuses:
        c_status = "invalid"
    else:
        c_status = "warn" if "warn" in statuses else "pass"
    if correctness is None or gsm8k is None:
        c_status = "incomplete" if c_status in ("pass", "warn") else c_status
    section["c"] = {"status": c_status, "items": c_items}

    # S: per-concurrency speedups.
    s_items: dict[str, Any] = {}
    gates = gate_spec["thresholds"]["s"]
    for entry in speed:
        key = str(entry["concurrency"])
        gate = gates.get(key)
        if gate is None:
            continue
        decision = entry["decision"]
        if entry["threshold"] != gate["min_speedup"]:
            decision = "invalid"
        s_items[key] = {
            "decision": "report_only" if gate.get("report_only") else decision,
            "measured_decision": decision,
            "median_speedup": entry["median_speedup"],
            "min_speedup": entry["min_speedup"],
            "max_speedup": entry["max_speedup"],
            "threshold": gate["min_speedup"],
            "recommended": gate.get("recommended"),
            "aa_sigma": entry["aa"]["sigma"],
            "rounds": len(entry["rounds"]),
            "median_ttft_ratio": entry.get("median_ttft_ratio"),
        }
    gating = [s_items[key]["decision"] for key in gates if key in s_items and s_items[key]["decision"] != "report_only"]
    missing = [key for key in gates if key not in s_items and not gates[key].get("report_only")]
    if "fail" in gating or "invalid" in gating:
        s_status = "fail" if "fail" in gating else "invalid"
    elif missing or "incomplete" in gating:
        s_status = "incomplete"
    elif "inconclusive" in gating:
        s_status = "inconclusive"
    else:
        s_status = "pass"
    section["s"] = {"status": s_status, "missing": missing, "items": s_items}
    section["report_only"] = {name: summarize_report_only(doc) for name, doc in (report_only or {}).items()}
    overall = {"q": q["status"], "c": c_status, "s": s_status}
    if not session["valid"]:
        overall = dict.fromkeys(overall, "invalid_session")
    section["overall"] = overall
    return section


# ── CLI ─────────────────────────────────────────────────────────────────────


def _add_server(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-url", required=True, help="e.g. http://127.0.0.1:18001")
    parser.add_argument("--model", required=True, help="served model name (also the /metrics model_name label)")
    parser.add_argument("--timeout", type=float, default=3600.0, help="per-request timeout in seconds")


def _add_sampling(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--min-p", type=float, default=0.0, help="must stay 0 (vLLM spec decode rejects min_p>0)")
    parser.add_argument("--seed", type=int, default=0, help="per-request seed base (used only when T>0)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    quality = sub.add_parser("quality", help="per-task pooled AL from Prometheus windows (spec server)")
    _add_server(quality)
    _add_sampling(quality)
    quality.add_argument("--prompts", required=True, type=Path, help="gate_suite.jsonl or a subset")
    quality.add_argument("--tasks", nargs="*", help="restrict to these tasks")
    quality.add_argument("--limit", type=int)
    quality.add_argument("--concurrency", type=int, default=16)
    quality.add_argument("--max-tokens", type=int, default=2048)
    quality.add_argument("--num-spec-tokens", type=int, default=NUM_SPECULATIVE_TOKENS)
    quality.add_argument("--request-metrics", choices=("detailed", "none"), default="detailed")
    quality.add_argument("--warmup", type=int, default=32, help="untimed warmup requests before the first window")
    quality.add_argument("--warmup-max-tokens", type=int, default=128)
    quality.add_argument("--settle", type=float, default=1.0, help="seconds to wait before the closing scrape")
    quality.add_argument("--bootstrap-resamples", type=int, default=2000)
    quality.add_argument("--bootstrap-seed", type=int, default=980406)
    quality.add_argument("--responses-out", type=Path, help="per-request JSONL (text, finish reason, spec metrics)")
    quality.add_argument(
        "--multi-turn",
        action="store_true",
        help="run every user turn of a multi-turn row in order, each reply appended (Spec-Bench); one AL per row",
    )
    quality.add_argument("--label", default="")
    quality.add_argument("--out", type=Path)

    trace = sub.add_parser("correctness-trace", help="T=0 run with top-5 logprobs and token ids")
    _add_server(trace)
    _add_sampling(trace)
    trace.add_argument("--prompts", required=True, type=Path)
    trace.add_argument("--tasks", nargs="*")
    trace.add_argument("--limit", type=int)
    trace.add_argument("--arm", required=True, choices=("baseline", "spec"))
    trace.add_argument("--concurrency", type=int, default=16)
    trace.add_argument("--max-tokens", type=int, default=2048)
    trace.add_argument("--top-logprobs", type=int, default=TOP_K_HARD)
    trace.add_argument("--label", default="")
    trace.add_argument("--out", required=True, type=Path, help="trace JSONL (meta line + one record per prompt)")
    trace.add_argument("--summary-out", type=Path, help="run summary JSON (default: stdout)")

    check = sub.add_parser("correctness-check", help="first-divergence margins and the C-gate verdict")
    check.add_argument("--reference", required=True, type=Path, help="baseline trace (run A)")
    check.add_argument("--baseline-repeat", type=Path, help="baseline trace after a server restart (floor)")
    check.add_argument("--spec", required=True, nargs="+", type=Path, help="spec trace(s)")
    check.add_argument("--margin-hard", type=float, default=MARGIN_HARD_NATS)
    check.add_argument(
        "--eos-token-ids",
        type=lambda value: tuple(int(part) for part in value.split(",")),
        default=QWEN3_EOS_TOKEN_IDS,
        help="the target's stop token ids, comma-separated (default: Qwen3 and Qwen3.8's)",
    )
    check.add_argument("--out", type=Path)

    window = sub.add_parser("speed-window", help="one timed window (one arm, one concurrency, one round)")
    _add_server(window)
    _add_sampling(window)
    window.add_argument("--prompts", required=True, type=Path, help="speed_prompts.jsonl (same set for every C)")
    window.add_argument("--limit", type=int)
    window.add_argument("--arm", required=True, choices=("baseline", "spec"))
    window.add_argument("--round", required=True, type=int)
    window.add_argument("--concurrency", required=True, type=int)
    window.add_argument("--max-tokens", type=int, default=1024)
    window.add_argument("--warmup", type=int, required=True, help="warmup requests, >= 2*concurrency")
    window.add_argument("--warmup-max-tokens", type=int, default=256)
    window.add_argument("--num-spec-tokens", type=int, default=NUM_SPECULATIVE_TOKENS)
    window.add_argument("--settle", type=float, default=1.0)
    window.add_argument("--label", default="")
    window.add_argument("--out", type=Path)

    compare = sub.add_parser("speed-compare", help="paired speedup + A/A noise band for one concurrency")
    compare.add_argument("--baseline", required=True, nargs="+", type=Path)
    compare.add_argument("--spec", required=True, nargs="+", type=Path)
    compare.add_argument("--aa-first", nargs="*", type=Path, default=[], help="A/A calibration: first baseline windows")
    compare.add_argument(
        "--aa-second", nargs="*", type=Path, default=[], help="A/A calibration: second baseline windows"
    )
    compare.add_argument("--threshold", type=float, help="default: plan S gate for the concurrency")
    compare.add_argument("--min-rounds", type=int, help="default: 3 at C1, 5 otherwise")
    compare.add_argument("--out", type=Path)

    freeze = sub.add_parser("freeze-spec", help="write the frozen Gate Spec JSON (refuses to overwrite)")
    freeze.add_argument("--method", required=True, choices=sorted(VLLM_METHOD))
    freeze.add_argument("--suite-manifest", required=True, type=Path)
    freeze.add_argument(
        "--control-al-reference",
        type=float,
        help="DSpark with an official draft: its AL on the control subset (arms the per-session re-measure)",
    )
    freeze.add_argument("--serving-json", type=Path, help="JSON object with image/backends/max_num_seqs/... to record")
    freeze.add_argument("--quality-concurrency", type=int, default=16)
    freeze.add_argument("--c32-report-only", help="user approval note demoting C32 to report-only")
    freeze.add_argument("--out", required=True, type=Path)

    agg = sub.add_parser("aggregate", help="combine pass outputs into the dflash_family_report_v1 section")
    agg.add_argument("--gate-spec", required=True, type=Path)
    agg.add_argument("--quality", type=Path)
    agg.add_argument("--control", type=Path, help="this session's control re-measure (quality output)")
    agg.add_argument("--correctness", type=Path)
    agg.add_argument("--gsm8k", type=Path, help="gsm8k_eval.py compare output")
    agg.add_argument("--speed", nargs="*", type=Path, default=[])
    agg.add_argument("--load-invariance", nargs="*", type=Path, default=[], help="quality outputs at C1/C8/C32")
    agg.add_argument("--report-only", nargs="*", default=[], help="name=path of report-only quality/speed outputs")
    agg.add_argument("--speed-errors", type=Path, help="request errors on spec-arm timing windows (orchestrator)")
    agg.add_argument("--out", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_path = getattr(args, "out", None)
    try:
        if args.command == "quality":
            result = run_quality(args)
            ok = result["valid"]
        elif args.command == "correctness-trace":
            result = run_correctness_trace(args)
            out_path = args.summary_out  # --out holds the trace itself
            ok = result["errors"] == 0
        elif args.command == "correctness-check":
            result = run_correctness_check(args)
            ok = result["status"] != "fail"
        elif args.command == "speed-window":
            result = run_speed_window(args)
            ok = result["valid"]
        elif args.command == "speed-compare":
            baseline = [read_json(path) for path in args.baseline]
            spec = [read_json(path) for path in args.spec]
            concurrency = baseline[0]["concurrency"]
            result = compare_speed(
                baseline,
                spec,
                threshold=args.threshold if args.threshold is not None else S_GATES.get(concurrency, 1.0),
                min_rounds=args.min_rounds if args.min_rounds is not None else MIN_ROUNDS.get(concurrency, 5),
                aa_first=[read_json(path) for path in args.aa_first],
                aa_second=[read_json(path) for path in args.aa_second],
            )
            ok = result["decision"] in ("pass", "inconclusive")
        elif args.command == "freeze-spec":
            if args.out.exists():
                raise BenchError(f"{args.out} exists: the Gate Spec is frozen and is never overwritten")
            serving = read_json(args.serving_json) if args.serving_json else {}
            result = build_gate_spec(
                method=args.method,
                suite_manifest=read_json(args.suite_manifest),
                suite_manifest_sha256=sha256_file(args.suite_manifest),
                control_al_reference=args.control_al_reference,
                serving=serving,
                quality_concurrency=args.quality_concurrency,
                c32_report_only=args.c32_report_only,
            )
            write_json(args.out, result)
            sys.stdout.write(
                json.dumps({"status": "ok", "gate_spec": str(args.out), "sha256": sha256_file(args.out)}) + "\n"
            )
            return 0
        else:
            report_only = {}
            for item in args.report_only:
                name, _, path = item.partition("=")
                if not path:
                    raise BenchError(f"--report-only expects name=path, got {item!r}")
                report_only[name] = read_json(Path(path))
            result = aggregate(
                read_json(args.gate_spec),
                sha256_file(args.gate_spec),
                quality=read_json(args.quality) if args.quality else None,
                control=read_json(args.control) if args.control else None,
                correctness=read_json(args.correctness) if args.correctness else None,
                gsm8k=read_json(args.gsm8k) if args.gsm8k else None,
                speed=[read_json(path) for path in args.speed],
                load_invariance=[read_json(path) for path in args.load_invariance],
                report_only=report_only,
                speed_errors=read_json(args.speed_errors) if args.speed_errors else None,
            )
            ok = True
    except (BenchError, OSError, ValueError, KeyError) as exc:
        logger.error(f"[bench_spec] {type(exc).__name__}: {exc}")
        return 2
    write_json(out_path, result)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
