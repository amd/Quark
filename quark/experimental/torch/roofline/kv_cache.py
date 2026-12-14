#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Evaluate source-described KV costs without framework or kernel-name rules.

An analysis supplies work expressions and dependency trees, never measured
target times or executable Python. Native timings remain owned by the trace
parser. Hardware capacities remain owned by the input manifest.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import re
from collections.abc import Callable
from typing import Any


def document_id(value: Any) -> str:
    """Return the identity of a JSON artifact."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def number(value: Any, *, positive: bool = False) -> float:
    """Validate finite nonnegative work, time, or capacity."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError("KV cost requires a finite number")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError("KV cost requires nonnegative work and positive capacity")
    return float(value)


def expression(value: int | float | str, variables: dict[str, Any]) -> float:
    """Evaluate arithmetic over recorded workload fields, without Python eval."""
    if not isinstance(value, str):
        return number(value)
    binary = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
    functions: dict[str, Callable[..., float]] = {"min": min, "max": max, "ceil": math.ceil}

    def visit(node: ast.AST, depth: int = 0) -> float:
        if depth > 32:
            raise ValueError("KV workload expression is too deep")
        if isinstance(node, ast.Constant):
            return number(node.value)
        if isinstance(node, ast.Name) and node.id in variables:
            return number(variables[node.id])
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            return binary[type(node.op)](visit(node.left, depth + 1), visit(node.right, depth + 1))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id in functions and node.args:
                return functions[node.func.id](*(visit(arg, depth + 1) for arg in node.args))
        raise ValueError(f"Unsupported KV workload expression: {value!r}")

    try:
        return number(visit(ast.parse(value, mode="eval").body))
    except (SyntaxError, ZeroDivisionError, TypeError, OverflowError) as exc:
        raise ValueError(f"Invalid KV workload expression: {value!r}") from exc


def ideal_time(model: dict[str, Any], workload: dict[str, Any], rates: dict[str, Any], *, depth: int = 0) -> float:
    """Evaluate service, dependency, repetition and prefetch costs in seconds.

    A service is work / hardware capacity. Sum describes serial dependencies,
    max describes overlap, and pipeline describes one-tile prefetch with its
    initial fill and final drain. Implementations choose their own tree.
    """
    if depth > 32 or not isinstance(model, dict):
        raise ValueError("Invalid KV dependency tree")
    op = model.get("op")
    if op == "service":
        rate = model["rate"]
        if rate not in rates:
            raise ValueError(f"Missing hardware capacity: {rate}")
        capacity = expression(model.get("capacity_fraction", 1), workload)
        if not 0 < capacity <= 1:
            raise ValueError("capacity_fraction must be in (0, 1]")
        return expression(model["work"], workload) / (number(rates[rate], positive=True) * capacity)
    if op in ("sum", "max"):
        terms = model.get("terms")
        if not isinstance(terms, list) or not terms:
            raise ValueError("KV sum/max requires cost terms")
        values = [ideal_time(term, workload, rates, depth=depth + 1) for term in terms]
        return sum(values) if op == "sum" else max(values)
    if op in ("repeat", "pipeline"):
        count = expression(model["count"], workload)
        if count < 1 or count != int(count):
            raise ValueError("KV repetition count must be a positive integer")
        if op == "repeat":
            return count * ideal_time(model["body"], workload, rates, depth=depth + 1)
        memory = ideal_time(model["memory"], workload, rates, depth=depth + 1)
        compute = ideal_time(model["execution"], workload, rates, depth=depth + 1)
        return memory + compute + (count - 1) * max(memory, compute)
    raise ValueError(f"Unsupported KV cost operation: {op!r}")


def validate_references(references: Any, sources: dict[str, str]) -> None:
    """Check source excerpts; JSON formatting outside strings is insignificant."""
    if not isinstance(references, list) or not references:
        raise ValueError("KV analysis requires source evidence")
    for ref in references:
        if not isinstance(ref, dict) or ref.get("path") not in sources:
            raise ValueError("KV analysis cites an unavailable source")
        quote = ref.get("quote")
        matches = isinstance(quote, str) and bool(quote.strip()) and quote in sources[ref["path"]]
        if isinstance(quote, str) and quote.strip() and ref["path"].endswith(".json"):

            def json_tokens(text: str) -> list[str] | None:
                tokens = []
                end = 0
                pattern = r'"(?:\\.|[^"\\])*"|true|false|null|-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?|[{}\[\],:]'
                for match in re.finditer(pattern, text):
                    if text[end : match.start()].strip():
                        return None
                    tokens.append(match[0])
                    end = match.end()
                return None if text[end:].strip() else tokens

            quoted_tokens = json_tokens(quote)
            source_tokens = json_tokens(sources[ref["path"]])
            if quoted_tokens and source_tokens:
                matches = any(
                    source_tokens[index : index + len(quoted_tokens)] == quoted_tokens
                    for index in range(len(source_tokens) - len(quoted_tokens) + 1)
                )
        if not matches:
            raise ValueError(f"KV analysis source quote does not match {ref['path']}: {str(quote)[:120]!r}")


def _event_ids(classification: dict[str, Any], events: dict[str, dict[str, Any]]) -> list[str]:
    """Resolve explicit IDs or selectors over recorded invocation facts."""
    if "event_selector" not in classification:
        ids = classification.get("event_ids")
        if not isinstance(ids, list) or not ids:
            raise ValueError("KV classification requires event IDs or an event selector")
        return ids
    if "event_ids" in classification:
        raise ValueError("KV classification cannot combine event IDs and a selector")
    selector = classification["event_selector"]
    allowed = {"kernel", "steps", "call_ordinals", "stream_call_ordinals", "geometry"}
    if not isinstance(selector, dict) or not selector or set(selector) - allowed:
        raise ValueError("Invalid KV event selector")
    if not isinstance(selector.get("kernel"), str) or not selector["kernel"]:
        raise ValueError("KV event selector requires an exact kernel name")
    for field in ("steps", "call_ordinals", "stream_call_ordinals"):
        if field in selector and (
            not isinstance(selector[field], list)
            or not selector[field]
            or any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in selector[field])
        ):
            raise ValueError(f"Invalid KV event selector {field}")
    geometry = selector.get("geometry", {})
    if not isinstance(geometry, dict) or set(geometry) - {"device", "stream", "grid", "block"}:
        raise ValueError("Invalid KV event selector geometry")
    selected = [
        event
        for event in events.values()
        if event["kernel"] == selector["kernel"]
        and ("steps" not in selector or event.get("step") in selector["steps"])
        and all(event.get("geometry", {}).get(key) == value for key, value in geometry.items())
    ]
    if "steps" in selector and set(selector["steps"]) - {event.get("step") for event in selected}:
        raise ValueError("KV event selector is missing requested decode steps")
    if (
        any(field in selector for field in ("call_ordinals", "stream_call_ordinals"))
        and len(
            {(event.get("geometry", {}).get("device"), event.get("geometry", {}).get("stream")) for event in selected}
        )
        > 1
    ):
        raise ValueError("KV ordinal mapping across streams requires a device/stream selector")
    for selector_field, event_field in (
        ("call_ordinals", "call_ordinal"),
        ("stream_call_ordinals", "stream_call_ordinal"),
    ):
        if selector_field in selector:
            for step in {event.get("step") for event in selected}:
                present = {event.get(event_field) for event in selected if event.get("step") == step}
                if set(selector[selector_field]) - present:
                    raise ValueError("KV event selector is missing requested call ordinals")
            selected = [event for event in selected if event.get(event_field) in selector[selector_field]]
    if not selected:
        raise ValueError("KV event selector matched no native calls")
    return [event["id"] for event in selected]


def _mapped_workload(mapping: dict[str, Any], recorded: dict[str, Any], constants: dict[str, Any]) -> dict[str, Any]:
    """Resolve source-derived fields without overwriting recorded native facts."""
    values = mapping.get("workload")
    if not isinstance(values, dict) or any(not isinstance(key, str) or not key.isidentifier() for key in values):
        raise ValueError("KV mapping requires named workload expressions")
    workload = {**constants, **recorded}
    variables = {**constants, **recorded}
    pending = dict(values)
    while pending:
        progress = False
        for key, value in list(pending.items()):
            if isinstance(value, str):
                try:
                    tree = ast.parse(value, mode="eval")
                except SyntaxError as exc:
                    raise ValueError(f"Invalid KV workload expression: {value!r}") from exc
                # Only postpone unresolved variables; expression() still
                # validates every operation, function and resulting number.
                names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)} - {"min", "max", "ceil"}
                if names - variables.keys():
                    continue
            resolved = expression(value, variables)
            if key in variables and variables[key] != resolved:
                raise ValueError(f"KV mapping conflicts with recorded workload field {key}")
            workload[key] = variables[key] = resolved
            del pending[key]
            progress = True
        if not progress:
            raise ValueError(f"Unresolved or cyclic KV workload expressions: {sorted(pending)}")
    return workload


def evaluate_analysis(analysis: dict[str, Any], packet: dict[str, Any]) -> dict[str, Any]:
    """Validate an analysis and apply its ideal ratios to native trace events.

    :param analysis: Structured source analysis, including target dispatch.
    :param packet: Exact native evidence, workloads, sources and hardware rates.
    :return: Per-region and overall predictions; no target measurement is read.
    :raises ValueError: On unknown dispatch, incomplete coverage or invalid costs.
    """
    version = packet.get("schema_version", 1)
    if version not in (1, 2) or analysis.get("schema_version") != version:
        raise ValueError(f"KV analysis must match native packet schema_version={version}")
    if analysis.get("status") != "complete":
        raise ValueError(f"Incomplete KV analysis: {analysis.get('reason', analysis.get('status'))}")
    if analysis.get("target_kv_dtype") != packet["target_kv_dtype"]:
        raise ValueError("KV analysis target dtype mismatch")

    def reject_timings(value: Any) -> None:
        if isinstance(value, dict):
            if any(
                "time_s" in key or "time_ms" in key or key.startswith(("measured_", "predicted_", "fitted_"))
                for key in value
            ):
                raise ValueError("Source analysis must not supply target times or fitted coefficients")
            for child in value.values():
                reject_timings(child)
        elif isinstance(value, list):
            for child in value:
                reject_timings(child)

    reject_timings(analysis)
    sources = packet["sources"]
    reference_errors = []

    def check_evidence(value: Any, location: str = "analysis") -> None:
        if isinstance(value, dict):
            if "evidence" in value:
                try:
                    validate_references(value["evidence"], sources)
                except ValueError as exc:
                    reference_errors.append(f"{location}: {exc}")
            for key, child in value.items():
                check_evidence(child, f"{location}.{key}")
        elif isinstance(value, list):
            for index, child in enumerate(value):
                check_evidence(child, f"{location}[{index}]")

    check_evidence(analysis)
    if reference_errors:
        raise ValueError("; ".join(dict.fromkeys(reference_errors)))
    events = {event["id"]: event for event in packet["events"]}
    if len(events) != len(packet["events"]):
        raise ValueError("Duplicate native trace event identity")
    if version == 2 and any(event.get("calls") != 1 for event in events.values()):
        raise ValueError("KV mapping requires individual native calls before aggregation")
    covered: set[str] = set()
    rows = []
    region_names: set[str] = set()

    def model_rates(model: dict[str, Any]) -> set[str]:
        rates = {model["rate"]} if model.get("op") == "service" else set()
        for value in model.values():
            if isinstance(value, dict) and "op" in value:
                rates.update(model_rates(value))
            elif isinstance(value, list):
                for child in value:
                    if isinstance(child, dict) and "op" in child:
                        rates.update(model_rates(child))
        return rates

    def model_evidence(model: dict[str, Any]) -> list[dict[str, Any]]:
        references = list(model.get("evidence", []))
        for value in model.values():
            if isinstance(value, dict) and "op" in value:
                references.extend(model_evidence(value))
            elif isinstance(value, list):
                for child in value:
                    if isinstance(child, dict) and "op" in child:
                        references.extend(model_evidence(child))
        return references

    def claim(classification: dict[str, Any]) -> list[dict[str, Any]]:
        selected = []
        for identity in _event_ids(classification, events):
            if identity not in events or identity in covered:
                raise ValueError(f"Unknown or duplicate KV event: {identity}")
            covered.add(identity)
            selected.append(events[identity])
        return selected

    for region in analysis.get("regions", []):
        name = region["name"]
        if not name or name in region_names:
            raise ValueError("Duplicate or empty KV region")
        region_names.add(name)
        dispatch = region["dispatch"]
        if dispatch.get("relationship") not in ("same_implementation", "different_implementation"):
            raise ValueError("Target attention dispatch must be confirmed")
        for precision in ("native", "target"):
            implementation = dispatch[precision]
            kernels = implementation.get("kernels")
            specialization = implementation.get("specialization")
            if (
                not isinstance(kernels, list)
                or not kernels
                or any(not isinstance(kernel, str) or not kernel for kernel in kernels)
                or not isinstance(specialization, str)
                or not specialization.strip()
            ):
                raise ValueError("KV dispatch requires kernel and specialization identity")
            validate_references(implementation.get("evidence"), sources)
            model = region[precision + "_model"]
            try:
                validate_references(model_evidence(model), sources)
            except ValueError as exc:
                raise ValueError(f"Region {name!r}, {precision}_model: {exc}") from exc
            required = {
                rate
                for kernel in dispatch["native"]["kernels"]
                for rate in packet.get("required_cost_rates", {}).get(kernel, [])
            }
            missing = required - model_rates(model)
            if missing:
                raise ValueError(
                    f"Region {name!r}, {precision}_model omits required work capacities: {sorted(missing)}"
                )
        if dispatch["relationship"] == "different_implementation":
            if dispatch["native"] == dispatch["target"]:
                raise ValueError("Changed KV dispatch requires target implementation evidence")
        selected = claim(region)
        if len({event["kernel"] for event in selected}) != 1:
            raise ValueError("KV region must select calls of one native kernel")
        if version == 2:
            mapping = region.get("mapping")
            if (
                not isinstance(mapping, dict)
                or not isinstance(mapping.get("reason"), str)
                or not mapping["reason"].strip()
            ):
                raise ValueError("KV region requires source-backed invocation mapping")
            validate_references(mapping.get("evidence"), sources)
            constants = {
                key: value
                for key, value in packet.get("scenario", {}).items()
                if isinstance(value, int | float) and not isinstance(value, bool)
            }
            constants.update(packet.get("workload_constants", {}))
            grouped = {}
            for event in selected:
                workload = _mapped_workload(mapping, event.get("workload", {}), constants)
                key = document_id([event["kernel"], event.get("geometry"), workload, event["timeline_weight"]])
                if key not in grouped:
                    grouped[key] = {**event, "workload": workload, "event_ids": [], "time_s": 0.0, "calls": 0}
                group = grouped[key]
                group["time_s"] += number(event["time_s"], positive=True)
                group["calls"] += 1
                group["event_ids"].append(event["id"])
            selected = list(grouped.values())
        raw_native = raw_target = native = target = 0.0
        predictions = []
        for event in selected:
            if event["kernel"] not in dispatch["native"]["kernels"]:
                raise ValueError("KV dispatch does not match the native trace kernel")
            workload = {**packet.get("workload_constants", {}), **event.get("workload", {})}
            native_ideal = ideal_time(region["native_model"], workload, packet["rates"])
            target_ideal = ideal_time(region["target_model"], workload, packet["rates"])
            number(native_ideal, positive=True)
            number(target_ideal, positive=True)
            measured = number(event["time_s"], positive=True)
            weight = number(event["timeline_weight"])
            predicted = measured * target_ideal / native_ideal
            raw_native += measured
            raw_target += predicted
            native += measured * weight
            target += predicted * weight
            predictions.append(
                {
                    "event_id": event["id"],
                    "native_ideal_time_s": native_ideal,
                    "target_ideal_time_s": target_ideal,
                    "ideal_ratio": target_ideal / native_ideal,
                    "native_time_s": measured,
                    "predicted_time_s": predicted,
                    "timeline_weight": weight,
                    **({"event_ids": event["event_ids"], "workload": event["workload"]} if version == 2 else {}),
                }
            )
        rows.append(
            {
                "name": name,
                "dispatch": dispatch,
                "stages": region.get("stages", []),
                "calls": sum(event.get("calls", 1) for event in selected),
                "raw_native_time_s": raw_native,
                "raw_predicted_time_s": raw_target,
                "native_time_s": native,
                "predicted_time_s": target,
                "events": predictions,
            }
        )
    modeled_kernels = {kernel for row in rows for kernel in row["dispatch"]["native"]["kernels"]}
    recurring = [
        identity
        for unchanged in analysis.get("unchanged", [])
        for identity in _event_ids(unchanged, events)
        if identity in events and events[identity]["kernel"] in modeled_kernels
    ]
    if recurring:
        raise ValueError(
            f"Recurring invocations of modeled cache kernels cannot be marked unchanged: {recurring}. "
            "Include them in their region; genuinely unaffected specializations need their own source-described region."
        )
    for unchanged in analysis.get("unchanged", []):
        if not unchanged.get("reason"):
            raise ValueError("Unchanged KV work requires a reason")
        validate_references(unchanged.get("evidence"), sources)
        claim(unchanged)
    if covered != set(events):
        raise ValueError(f"KV analysis left {len(set(events) - covered)} native events unclassified")
    if not rows:
        raise ValueError("KV analysis identified no cache execution regions")
    baseline = number(packet["baseline_time_s"], positive=True)
    native_cache = sum(row["native_time_s"] for row in rows)
    if native_cache > baseline * (1 + 1e-9):
        raise ValueError("KV attributable times exceed the native timeline")
    predicted = baseline + sum(row["predicted_time_s"] - row["native_time_s"] for row in rows)
    number(predicted, positive=True)
    return {
        "schema_version": version,
        "packet_id": document_id(packet),
        "profile_id": packet.get("profile_id", ""),
        "target_kv_dtype": packet["target_kv_dtype"],
        "status": "complete",
        "regions": rows,
        "baseline_time_s": baseline,
        "predicted_time_s": predicted,
        "predicted_speedup": baseline / predicted,
        "quant_config_patterns": packet.get("quant_config_patterns", []),
        "target_timings_used": False,
        "assumptions": analysis.get("assumptions", []),
        "overlap_policy": packet["overlap_policy"],
    }
