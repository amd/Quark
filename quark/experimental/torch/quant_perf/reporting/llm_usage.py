#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Render saved accounting projections without reading ledgers or running models."""

from __future__ import annotations

from typing import Any

TOKEN_LABELS = {
    "input_uncached_tokens": "Uncached input",
    "cache_read_tokens": "Cache read",
    "cache_write_5m_tokens": "Cache write (5m)",
    "cache_write_1h_tokens": "Cache write (1h)",
    "output_tokens": "Output",
}


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _total_or_known(value: dict[str, Any], *, known_count: int | None = None) -> str:
    total = value.get("complete_total")
    if total is not None:
        return _cell(total)
    if not value or known_count == 0:
        return "unavailable"
    return f"{_cell(value.get('known_subtotal', 0))} (partial)"


def _cost(group: dict[str, Any]) -> str:
    return (
        "; ".join(
            f"{_cell(currency)} {_total_or_known(value, known_count=group.get('cost_priced_usage_count'))}"
            for currency, value in group.get("cost", {}).items()
        )
        or "unavailable"
    )


def _group_table(groups: dict[str, Any], label: str) -> list[str]:
    lines = [
        "",
        f"| {label} | Invocations | Captured requests | Input tokens | Output tokens | Total tokens | Estimated cost |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, group in groups.items():
        counts = [
            _total_or_known(group.get(field, {}), known_count=group.get("selected_usage_count"))
            for field in ("input_tokens", "output_tokens", "total_tokens")
        ]
        lines.append(
            f"| {_cell(key)} | {group.get('invocation_count', 0)} | {group.get('observed_request_count', 'unknown')} | "
            f"{' | '.join(counts)} | {_cost(group)} |"
        )
    return lines


def render_usage_summary(usage: dict[str, Any]) -> list[str]:
    """Render compact totals with a link to the complete accounting details."""
    total = usage.get("total", {})
    prices = usage.get("pricing", {})
    lines = [
        "",
        "## LLM Usage",
        "",
        f"- Scope: Quant-Perf managed calls; token coverage: `{usage.get('status', 'unavailable')}`.",
        "- Parent interactive Agent usage and GPU inference costs are outside this scope.",
        f"- Cost basis: {_cell(prices.get('basis', 'unavailable'))}.",
        "- Costs below are frozen-rate estimates. Provider-reported charges are kept separately in the details.",
        f"- Task-level invocations: {total.get('invocation_count', 0)}; "
        f"API requests total: {total.get('request_count') if total.get('request_count') is not None else 'unknown'}; "
        f"captured request observations: {total.get('observed_request_count', 'unknown')}.",
    ]
    artifacts = usage.get("artifacts", {})
    if artifacts.get("markdown"):
        lines.append(
            f"- [LLM usage details](<{artifacts['markdown']}>) · [Machine-readable usage](<{artifacts['json']}>)"
        )
    lines.extend(_group_table({**usage.get("by_stage", {}), "TOTAL": total}, "Stage"))
    warnings = usage.get("warnings", [])
    if warnings:
        lines.extend(["", *[f"- {_cell(warning)}" for warning in warnings[:3]]])
        if len(warnings) > 3:
            lines.append(f"- {len(warnings) - 3} additional accounting warnings are listed in the usage details.")
    return lines


def render_usage_markdown(usage: dict[str, Any]) -> str:
    """Render all accounting views from the same aggregation snapshot as FINAL."""
    total = usage.get("total", {})
    prices = usage.get("pricing", {})
    formatted_tokens = {
        field: _total_or_known(value, known_count=total.get("selected_usage_count"))
        for field, value in total.get("token_breakdown", {}).items()
    }
    costs = total.get("cost_breakdown", {})
    lines = [
        "# Quant-Perf LLM Usage Details",
        *render_usage_summary(usage),
        "",
        "## Accounting basis",
        "",
        f"- Accounting snapshot: `{usage.get('accounting_snapshot_id') or 'unavailable'}` "
        "(SHA-256 of the parsed ledger, audit, pricing and read warnings).",
        f"- Frozen pricing snapshot: `{prices.get('snapshot_id', 'unavailable')}`; "
        f"as of: `{prices.get('as_of', 'unavailable')}`; source: {_cell(prices.get('source', 'unavailable'))}.",
        "- Native response IDs deduplicate streamed updates and recovered transcripts. "
        "Request observations take precedence over overlapping session summaries.",
        f"- Selected usage observations: {total.get('selected_usage_count', 0)}. "
        "Captured requests count only selected request records; a missing complete API request total remains unknown.",
        "- Partial values are known subtotals, not complete totals. Unavailable rates are not treated as free calls.",
        "- Input includes uncached input and cache reads/writes. Provider-normalized output includes reasoning where "
        "reported by the provider; reasoning detail is informational and is not added to output or cost again.",
    ]
    artifacts = usage.get("artifacts", {})
    for key, label in (("ledger", "Canonical usage ledger"), ("pricing", "Frozen rate file")):
        if artifacts.get(key):
            lines.append(f"- [{label}](<{artifacts[key]}>)")
    lines += [
        "",
        "## Token and estimated cost breakdown",
        "",
        "The five rows below are disjoint billing categories. Their known costs reconcile to the estimated subtotal.",
        "",
        "| Category | Tokens | Estimated cost |",
        "| --- | ---: | ---: |",
    ]
    for field, label in TOKEN_LABELS.items():
        amount = (
            "; ".join(
                f"{_cell(currency)} {_total_or_known(buckets.get(field, {}), known_count=buckets.get(field, {}).get('priced_usage_count'))}"
                for currency, buckets in costs.items()
            )
            or "unavailable"
        )
        lines.append(f"| {label} | {formatted_tokens.get(field, 'unavailable')} | {amount} |")
    lines.append(
        f"| TOTAL | {_total_or_known(total.get('total_tokens', {}), known_count=total.get('selected_usage_count'))} | {_cost(total)} |"
    )
    lines += [
        "",
        f"- Cache writes (all lifetimes): {formatted_tokens.get('cache_write_tokens', 'unavailable')}. "
        "Unclassified lifetimes can leave costs partial even when total input tokens are known.",
        f"- Observed reasoning tokens: {formatted_tokens.get('reasoning_tokens', 'unavailable')}; informational subset.",
    ]
    for dimension, label in (("model", "Model"), ("source", "Source"), ("call_type", "Call type")):
        lines.extend(["", f"## By {dimension.replace('_', ' ')}"])
        lines.extend(_group_table(usage.get(f"by_{dimension}", {}), label))
    lines += [
        "",
        "Source and call type come from saved invocation metadata. Model invocation counts may overlap "
        "when one invocation serves multiple models.",
        "",
        "## Frozen rates per million tokens",
        "",
        f"Currency: `{_cell(prices.get('currency', 'unavailable'))}`.",
        "",
        "| Served model | Rate-card key | Uncached input | Cache read | Cache write (5m) | Cache write (1h) | Output |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    aliases = prices.get("aliases", {})
    models = prices.get("models", {})
    for model in usage.get("by_model", {}):
        alias = aliases.get(model) if isinstance(aliases, dict) else None
        key = alias if isinstance(alias, str) else model
        card = models.get(key)
        card = card if isinstance(card, dict) else {}
        rates = [_cell(card.get(field, "unavailable")) for field in TOKEN_LABELS]
        lines.append(f"| {_cell(model)} | {_cell(key)} | {' | '.join(rates)} |")
    lines += [
        "",
        "## Invocations",
        "",
        "| Invocation | Stage | Source | Call type | Status | Usage complete | Captured requests | Estimated cost |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: |",
    ]
    for call in usage.get("invocations", []):
        group = call.get("totals", {})
        metadata = [
            _cell(call.get(key, "unknown")) for key in ("invocation_id", "stage", "source", "call_type", "status")
        ]
        lines.append(
            f"| {' | '.join(metadata)} | {bool(call.get('complete'))} | "
            f"{group.get('observed_request_count', 'unknown')} | {_cost(group)} |"
        )
    if not usage.get("invocations"):
        lines.extend(["", "No invocations recorded."])
    lines += [
        "",
        "## Provider-reported costs",
        "",
        "Native cost observations are shown separately from frozen-rate estimates. "
        "Request and summary scopes may overlap, so these amounts are not summed or added to the estimated subtotal.",
        "",
        "| Usage ID | Invocation | Kind | Model | Reported cost |",
        "| --- | --- | --- | --- | ---: |",
    ]
    for row in usage.get("reported_costs", []):
        metadata = [_cell(row.get(key, "unknown")) for key in ("usage_id", "invocation_id", "kind", "model")]
        lines.append(f"| {' | '.join(metadata)} | {_cell(row.get('reported_cost'))} |")
    if not usage.get("reported_costs"):
        lines.extend(["", "No provider-reported costs recorded."])
    lines.extend(["", "## Completeness warnings", ""])
    lines.extend(f"- {_cell(warning)}" for warning in usage.get("warnings", []))
    if not usage.get("warnings"):
        lines.append("No accounting warnings recorded.")
    return "\n".join(lines).rstrip() + "\n"
