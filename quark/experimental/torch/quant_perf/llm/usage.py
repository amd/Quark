#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Session-local usage recording and deterministic accounting projections."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from threading import Event, RLock, Thread
from typing import IO, Any

from quark.experimental.torch.quant_perf.llm.pricing import (
    PRICED_TOKEN_FIELDS,
    calculate_cost_breakdown,
    default_prices,
)
from quark.experimental.torch.quant_perf.llm.usage_adapters import (
    UsageAdapter,
    collect_native_usage,
    normalize_legacy_usage,
    prefer_observation,
    scope_usage_records,
)

logger = logging.getLogger(__name__)
RUN_ID = uuid.uuid4().hex


def _lock_usage_file(stream: IO[Any], *, shared: bool = False) -> None:
    """Keep imports portable while requiring process-safe ledger access."""
    try:
        import fcntl
    except ImportError as error:
        raise OSError("POSIX file locking is unavailable") from error
    fcntl.flock(stream, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)


def _append(session_dir: Path, row: dict[str, Any]) -> bool:
    try:
        session_dir.mkdir(parents=True, exist_ok=True)
        with (session_dir / "llm_usage.jsonl").open("a+b") as stream:
            _lock_usage_file(stream)
            stream.seek(0, os.SEEK_END)
            if stream.tell():
                stream.seek(-1, os.SEEK_END)
                if stream.read(1) != b"\n":
                    stream.write(b"\n")
            stream.write(
                json.dumps(
                    {
                        "schema_version": 1,
                        "ts": datetime.now(UTC).isoformat(),
                        "session_id": str(session_dir.resolve()),
                        "run_id": RUN_ID,
                        **row,
                    },
                    sort_keys=True,
                ).encode()
                + b"\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
        return True
    except Exception as error:  # noqa: BLE001 - persistence must not change task behavior
        logger.warning("LLM usage persistence failed: %s", error)
        return False


def _read(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    if not path.exists():
        return rows, warnings
    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            _lock_usage_file(stream, shared=True)
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected an object")
                    identity = row.get("invocation_id")
                    if identity is not None and not isinstance(identity, str):
                        raise ValueError("invalid invocation identity")
                    if path.name == "llm_usage.jsonl":
                        if row.get("schema_version") != 1 or not isinstance(row.get("kind"), str):
                            raise ValueError("unsupported usage schema")
                        if row.get("kind") != "run" and (
                            not isinstance(identity, str) or not isinstance(row.get("source_ref", {}), dict)
                        ):
                            raise ValueError("invalid invocation identity/source")
                        if row["kind"] in {"request", "summary"} and (
                            not isinstance(row.get("tokens"), dict) or not isinstance(row.get("usage_raw", {}), dict)
                        ):
                            raise ValueError("invalid normalized usage")
                    notes = row.get("warnings", [])
                    if not isinstance(notes, list) or any(not isinstance(note, str) for note in notes):
                        row["warnings"] = (
                            [note for note in notes if isinstance(note, str)] if isinstance(notes, list) else []
                        )
                        row["complete"] = False
                        warnings.append(f"Invalid warning list at {path.name}:{number}")
                    rows.append(row)
                except (ValueError, TypeError):
                    warnings.append(f"Invalid usage/audit record at {path.name}:{number}")
    except OSError as error:
        warnings.append(f"Cannot read {path.name}: {error}")
    return rows, warnings


def _load_prices(path: Path) -> dict[str, Any]:
    try:
        prices = json.loads(path.read_text())
        if not isinstance(prices, dict) or not isinstance(prices.get("models"), dict):
            raise ValueError("pricing must contain a models object")
        if not isinstance(prices.get("currency"), str):
            raise ValueError("pricing must specify a currency")
        return prices
    except Exception as error:  # noqa: BLE001 - malformed price files leave costs unavailable
        return {
            "currency": "USD",
            "basis": "unavailable",
            "models": {},
            "warning": f"Frozen pricing unavailable: {error}",
        }


def _freeze_prices(session_dir: Path) -> None:
    path = session_dir / "llm_pricing.json"
    if path.exists():
        return
    try:
        configured = os.getenv("QUARK_QUANT_PERF_LLM_PRICING_FILE")
        prices = _load_prices(Path(configured)) if configured else default_prices()
        digest = hashlib.sha256(json.dumps(prices, sort_keys=True).encode()).hexdigest()
        with tempfile.NamedTemporaryFile(mode="w", dir=session_dir, encoding="utf-8") as stream:
            json.dump({**prices, "snapshot_id": digest}, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())
            os.link(stream.name, path)
    except FileExistsError:
        pass
    except (OSError, ValueError, TypeError) as error:
        logger.warning("LLM pricing snapshot unavailable: %s", error)


def initialize_usage(session_dir: str | Path) -> None:
    """Mark an instrumented launch and freeze its configured price basis."""
    path = Path(session_dir)
    rows, _ = _read(path / "llm_usage.jsonl")
    calls = {row["invocation_id"]: row for row in rows if row.get("kind") == "invocation"}
    for call in calls.values():
        if call.get("status") == "started" and call.get("source_ref"):
            records, warnings = collect_native_usage(call["source_ref"])
            for row in records:
                _append(path, {**call, **row})
            _append(path, {**call, "status": "interrupted", "complete": False, "warnings": warnings})
    _append(path, {"kind": "run", "scope": "quant_perf"})
    _freeze_prices(path)


class Invocation:
    """Record one invocation, with an optional native adapter and durable source ownership."""

    def __init__(
        self,
        session_dir: str | Path | None,
        *,
        stage: str,
        call_type: str,
        source: str,
        model: str = "",
        adapter: UsageAdapter | None = None,
    ):
        self.path = Path(session_dir) if session_dir else None
        self.metadata: dict[str, Any] = {
            "invocation_id": uuid.uuid4().hex,
            "stage": stage,
            "call_type": call_type,
            "source": source,
            "requested_model": model,
            "source_ref": {"kind": adapter.kind} if adapter else {},
        }
        self.finished = False
        self.persisted = True
        self.native_finished = False
        self.adapter = adapter
        self._lock = RLock()
        self._observations: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._record({"kind": "invocation", "status": "started"})
        if self.path:
            _freeze_prices(self.path)

    @property
    def invocation_id(self) -> str:
        return str(self.metadata["invocation_id"])

    def _record(self, row: dict[str, Any]) -> bool:
        with self._lock:
            recorded = _append(self.path, {**self.metadata, **row}) if self.path else True
            self.persisted = recorded and self.persisted
            return recorded

    def observe(self, records: dict[str, Any] | list[dict[str, Any]]) -> None:
        """Persist new or improved observations, without rewriting repeated snapshots."""
        with self._lock:
            for row in scope_usage_records(
                records if isinstance(records, list) else [records], self.metadata["source_ref"]
            ):
                key = (row.get("provider"), row.get("usage_id"), row.get("kind"))
                identified = all(isinstance(part, str) and part for part in key) and isinstance(row.get("tokens"), dict)
                previous = self._observations.get(key) if identified else None
                if previous is not None and prefer_observation(previous, row) == previous:
                    continue
                if self._record(row) and identified:
                    self._observations[key] = deepcopy(row)

    def bind_source(self, **source_ref: Any) -> None:
        """Save explicit source ownership before waiting for generation to finish."""
        with self._lock:
            if self.adapter:
                source_ref.pop("kind", None)
            self.metadata["source_ref"].update(source_ref)
            self._record({"kind": "invocation", "status": "started"})

    def observe_message(self, message: Any) -> None:
        """Persist a native event using the selected adapter; direct API calls use observe."""
        if self.adapter is None:
            return
        try:
            event = self.adapter.decode(message)
            unbound = {key: value for key, value in event.source_ref.items() if key not in self.metadata["source_ref"]}
            if unbound:
                self.bind_source(**unbound)
            self.native_finished = self.native_finished or event.finished
            self.observe(event.records)
        except Exception as error:  # noqa: BLE001 - SDK accounting must preserve the task result
            logger.warning("Cannot normalize LLM usage: %s", error)

    def refresh_native(self) -> list[str]:
        """Collect owned native usage without declaring the invocation complete."""
        with self._lock:
            source_ref = dict(self.metadata["source_ref"])
        records, warnings = (
            ([], [])
            if self.adapter and self.adapter.recover is None
            else collect_native_usage(source_ref, adapter=self.adapter)
        )
        self.observe(records)
        return warnings

    @contextmanager
    def track_native(self, interval: float = 30.0) -> Iterator[None]:
        """Periodically collect subagent usage; stop the reader before final recovery."""
        if not self.path or not self.adapter or self.adapter.recover is None:
            yield
            return
        stopped = Event()

        def collect() -> None:
            while not stopped.wait(interval):
                self.refresh_native()

        try:
            reader = Thread(target=collect, daemon=True)
            reader.start()
        except RuntimeError as error:
            logger.warning("Cannot start native usage reader: %s", error)
            yield
            return
        try:
            yield
        finally:
            stopped.set()
            reader.join()

    def finish_native(self, status: str) -> None:
        """Recover only this invocation's native transcripts, including subagents."""
        warnings = self.refresh_native()
        self.finish(status, complete=self.native_finished and not warnings, warnings=warnings)

    def finish(self, status: str, *, complete: bool = False, warnings: list[str] | None = None) -> None:
        """Finish generation; execution failure and usage completeness are independent."""
        if not self.finished:
            self._record(
                {
                    "kind": "invocation",
                    "status": status,
                    "complete": complete and self.persisted,
                    "warnings": warnings or [],
                }
            )
        self.finished = True


def _group(
    calls: list[dict[str, Any]], records: list[dict[str, Any]], prices: dict[str, Any], damaged: bool
) -> tuple[dict[str, Any], list[str]]:
    complete = not damaged and all(c.get("complete") for c in calls)
    result: dict[str, Any] = {
        "invocation_count": len(calls),
        "request_count": len(records) if complete and all(r.get("kind") == "request" for r in records) else None,
        "observed_request_count": sum(r.get("kind") == "request" for r in records),
        "selected_usage_count": len(records),
    }
    token_totals = {}
    for field in ("input_tokens", "total_tokens", *PRICED_TOKEN_FIELDS, "cache_write_tokens", "reasoning_tokens"):
        values = [r.get("tokens", {}).get(field) for r in records]
        valid = [v for v in values if type(v) is int and v >= 0]
        known_token_total = sum(valid)
        token_totals[field] = {
            "known_subtotal": known_token_total,
            "complete_total": known_token_total if complete and len(valid) == len(values) else None,
        }
    result.update({field: token_totals[field] for field in ("input_tokens", "output_tokens", "total_tokens")})
    result["token_breakdown"] = {
        field: token_totals[field] for field in (*PRICED_TOKEN_FIELDS, "cache_write_tokens", "reasoning_tokens")
    }
    priced, warnings = complete, []
    amounts_by_field: dict[str, list[Decimal | None]] = {field: [] for field in PRICED_TOKEN_FIELDS}
    result["cost_priced_usage_count"] = 0
    for row in records:
        amounts, available, notes = calculate_cost_breakdown(normalize_legacy_usage(row), prices)
        result["cost_priced_usage_count"] += any(value is not None for value in amounts.values())
        for field, value in amounts.items():
            amounts_by_field[field].append(value)
        priced = priced and available
        warnings.extend(notes)
    currency = prices.get("currency", "USD")
    cost_breakdown = {}
    for field, values in amounts_by_field.items():
        known_costs = [value for value in values if value is not None]
        subtotal = str(sum(known_costs, Decimal(0)).normalize())
        cost_breakdown[field] = {
            "known_subtotal": subtotal,
            "complete_total": subtotal if complete and len(known_costs) == len(values) else None,
            "priced_usage_count": len(known_costs),
        }
    result["cost_breakdown"] = {currency: cost_breakdown}
    amount = sum((Decimal(bucket["known_subtotal"]) for bucket in cost_breakdown.values()), Decimal(0))
    result["cost"] = {
        currency: {
            "known_subtotal": str(amount.normalize()),
            "complete_total": str(amount.normalize()) if priced else None,
        }
    }
    return result, warnings


def _usage_result(
    path: Path,
    prices: dict[str, Any],
    warnings: list[str],
    *,
    snapshot_id: str | None = None,
    total: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the shared report schema, defaulting to unavailable accounting."""
    path = path.resolve()
    return {
        "schema_version": 1,
        "accounting_snapshot_id": snapshot_id,
        "artifacts": {
            "ledger": str(path / "llm_usage.jsonl"),
            "pricing": str(path / "llm_pricing.json"),
            "json": str(path / "reports" / "llm_usage.json"),
            "markdown": str(path / "reports" / "llm_usage.md"),
        },
        "scope": "quant_perf",
        "status": "unavailable",
        "pricing": prices,
        "total": total if total is not None else _group([], [], prices, True)[0],
        **{f"by_{dimension}": {} for dimension in ("stage", "model", "source", "call_type")},
        "invocations": [],
        "usage": [],
        "reported_costs": [],
        "warnings": sorted(set(warnings)),
    }


def _project_usage(
    path: Path,
    rows: list[dict[str, Any]],
    audit: list[dict[str, Any]],
    prices: dict[str, Any],
    warnings: list[str],
) -> dict[str, Any]:
    """Aggregate validated records without reading or recovering native sources."""
    damaged = bool(warnings) or not rows
    if prices.get("warning"):
        warnings.append(prices["warning"])
    snapshot_id = hashlib.sha256(
        json.dumps({"ledger": rows, "audit": audit, "pricing": prices, "warnings": warnings}, sort_keys=True).encode()
    ).hexdigest()
    calls: dict[str, dict[str, Any]] = {}
    observations: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        identity = row.get("invocation_id")
        if row.get("kind") == "invocation":
            calls[identity] = dict(row)
        elif row.get("kind") in {"request", "summary"}:
            if not isinstance(row.get("usage_id"), str) or not isinstance(row.get("provider"), str):
                warnings.append("Native usage identity is unavailable; ambiguous observations are not aggregated")
                damaged = True
                continue
            observation_key = (row.get("provider"), row["usage_id"], row["kind"])
            prior = observations.get(observation_key)
            observation = prefer_observation(prior, row)
            if prior is not None:
                # A resumed transcript may improve an interrupted response, but
                # its cost still belongs to the invocation that first observed it.
                observation = {
                    **observation,
                    **{
                        key: prior[key]
                        for key in ("invocation_id", "stage", "call_type", "source", "requested_model", "source_ref")
                        if key in prior
                    },
                }
            observations[observation_key] = observation
    by_invocation: dict[str, list[dict[str, Any]]] = {}
    for row in observations.values():
        identity = row["invocation_id"]
        by_invocation.setdefault(identity, []).append(row)
        if identity not in calls:
            calls[identity] = {
                **{key: row[key] for key in ("invocation_id", "stage", "source", "call_type") if key in row},
                "complete": False,
            }
            warnings.append(f"Invocation metadata is unavailable for {identity}")
    for index, row in enumerate(audit):
        identity = row.get("invocation_id")
        if identity not in calls:
            calls[identity or f"legacy-{index}"] = {"stage": row.get("call_type", "legacy"), "complete": False}
    selected = []
    for identity, call in calls.items():
        candidates = by_invocation.get(identity, [])
        requests = [r for r in candidates if r["kind"] == "request"]
        summaries = [r for r in candidates if r["kind"] == "summary"]
        chosen = requests or summaries
        if chosen is requests:
            for field in ("input_uncached_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"):
                captured = [r["tokens"].get(field) for r in requests]
                reported = [r["tokens"].get(field) for r in summaries]
                if (
                    reported
                    and all(type(v) is int and v >= 0 for v in [*captured, *reported])
                    and sum(reported) > sum(captured)
                ):
                    call["complete"] = False
                    warnings.append(f"Native summary exceeds captured {field} for {identity}; coverage is unverified")
                    break
        if chosen and not requests:
            warnings.append("Session summary coverage is unverified")
            call["complete"] = False
        by_invocation[identity] = chosen
        selected.extend(chosen)
        if not chosen and call.get("status") != "not_sent":
            call["complete"] = False
        if any(not r.get("complete") for r in chosen):
            call["complete"] = False
        warnings.extend(call.get("warnings", []))
        call["totals"], _ = _group([call], chosen, prices, damaged)
    tracked = bool(rows)
    total, notes = _group(list(calls.values()), selected, prices, damaged)
    warnings.extend(notes)
    grouped: dict[str, Any] = {}
    for dimension in ("stage", "model", "source", "call_type"):
        group_calls: dict[str, dict[str, dict[str, Any]]] = {}
        group_rows: dict[str, list[dict[str, Any]]] = {}
        if dimension != "model":
            for identity, call in calls.items():
                key = str(call.get(dimension, "unknown"))
                group_calls.setdefault(key, {})[identity] = call
                group_rows.setdefault(key, []).extend(by_invocation[identity])
        else:
            for row in selected:
                key = f"{row.get('provider')}/{row.get('model')}"
                group_rows.setdefault(key, []).append(row)
                identity = row["invocation_id"]
                group_calls.setdefault(key, {})[identity] = calls[identity]
        grouped[f"by_{dimension}"] = {
            key: _group(list(group_calls[key].values()), group_rows[key], prices, damaged)[0]
            for key in sorted(group_calls)
        }
    return {
        **_usage_result(path, prices, warnings, snapshot_id=snapshot_id, total=total),
        "status": "unavailable"
        if not tracked
        else "complete"
        if total["total_tokens"]["complete_total"] is not None
        else "partial",
        **grouped,
        "invocations": list(calls.values()),
        "usage": selected,
        "reported_costs": [
            {
                **{key: row.get(key) for key in ("usage_id", "model", "provider", "invocation_id", "kind")},
                "reported_cost": row["reported_cost"],
            }
            for row in observations.values()
            if row.get("reported_cost")
        ],
    }


def summarize_usage(session_dir: str | Path) -> dict[str, Any]:
    """Project the saved ledger without letting accounting errors prevent reporting."""
    path = Path(session_dir)
    try:
        rows, warnings = _read(path / "llm_usage.jsonl")
        audit, audit_warnings = _read(path / "llm_calls.jsonl")
        return _project_usage(path, rows, audit, _load_prices(path / "llm_pricing.json"), warnings + audit_warnings)
    except Exception as error:  # noqa: BLE001 - accounting must preserve the main report
        warning = f"LLM usage aggregation failed: {error}"
        logger.warning("%s", warning)
        return _usage_result(path, {"currency": "USD", "basis": "unavailable", "models": {}}, [warning])
