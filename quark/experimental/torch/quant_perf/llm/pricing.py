#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Explicit, reproducible token pricing; returned amounts are estimates."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Any

PRICED_TOKEN_FIELDS = (
    "input_uncached_tokens",
    "cache_read_tokens",
    "cache_write_5m_tokens",
    "cache_write_1h_tokens",
    "output_tokens",
)


def default_prices() -> dict[str, Any]:
    """Return the public rate cards used by GEAK v4.2.0, without its fallback model."""
    cards = {
        "claude-haiku-4-5": (1, 5, 0.1),
        "claude-sonnet-4-5": (3, 15, 0.1),
        "claude-sonnet-4-6": (3, 15, 0.1),
        "claude-sonnet-5": (2, 10, 0.1),
        "claude-sonnet-5-5": (2, 10, 0.1),
        "claude-opus-4-6": (5, 25, 0.1),
        "claude-opus-4-7": (5, 25, 0.1),
        "claude-opus-4-8": (5, 25, 0.1),
        "claude-opus-5": (5, 25, 0.1),
        "claude-opus-5-5": (4, 20, 0.05),
    }
    return {
        "currency": "USD",
        "basis": "Public list-rate estimate; gateway contract charges may differ",
        "source": "https://github.com/AMD-AGI/GEAK/blob/v4.2.0/e2e_workflow/scripts/llm_ledger.py",
        "as_of": "2026-10-01",
        "aliases": {"anthropic/claude-haiku-4-5-20251001": "anthropic/claude-haiku-4-5"},
        "models": {
            f"anthropic/{model}": {
                "input_uncached_tokens": inp,
                "output_tokens": out,
                "cache_read_tokens": str(Decimal(inp) * Decimal(str(read))),
                "cache_write_5m_tokens": str(Decimal(inp) * Decimal("1.25")),
                "cache_write_1h_tokens": str(Decimal(inp) * 2),
            }
            for model, (inp, out, read) in cards.items()
        },
    }


def calculate_cost(record: dict[str, Any], prices: dict[str, Any]) -> tuple[Decimal, bool, list[str]]:
    """Price disjoint token buckets, retaining a subtotal when inputs are missing."""
    amounts, complete, warnings = calculate_cost_breakdown(record, prices)
    return sum((amount for amount in amounts.values() if amount is not None), Decimal(0)), complete, warnings


def calculate_cost_breakdown(
    record: dict[str, Any], prices: dict[str, Any]
) -> tuple[dict[str, Decimal | None], bool, list[str]]:
    """Price each disjoint bucket once; unknown usage or rates produce null amounts."""
    key = f"{record.get('provider')}/{record.get('model')}"
    aliases, models = prices.get("aliases"), prices.get("models")
    alias = aliases.get(key) if isinstance(aliases, dict) else None
    key = alias if isinstance(alias, str) else key
    card = models.get(key) if isinstance(models, dict) else None
    if not isinstance(card, dict):
        return dict.fromkeys(PRICED_TOKEN_FIELDS), False, [f"No frozen rate card for {key}"]
    tokens = {
        name: count if type(count) is int and count >= 0 else None for name, count in record.get("tokens", {}).items()
    }
    amounts: dict[str, Decimal | None] = dict.fromkeys(PRICED_TOKEN_FIELDS)
    complete, warnings = True, []
    for field in PRICED_TOKEN_FIELDS:
        count = tokens.get(field)
        if count == 0:
            amounts[field] = Decimal(0)
            continue
        try:
            rate = Decimal(str(card[field]))
            if count is None or rate < 0 or not rate.is_finite():
                raise ValueError(field)
            amounts[field] = Decimal(count) * rate / 1_000_000
        except (KeyError, ValueError, TypeError, InvalidOperation):
            complete = False
            warnings.append(f"Unavailable {field} usage/rate for {key}")
    writes = tokens.get("cache_write_tokens")
    classified = (tokens.get("cache_write_5m_tokens") or 0) + (tokens.get("cache_write_1h_tokens") or 0)
    if writes is None or writes != classified:
        complete = False
        warnings.append(f"Unclassified cache-write TTL for {key}")
    charges = record.get("unpriced_charges", [])
    if not isinstance(charges, list) or any(not isinstance(charge, str) for charge in charges):
        complete = False
        warnings.append(f"Invalid unpriced charge evidence for {key}")
    elif charges:
        complete = False
        warnings.append(f"{', '.join(charges)} are not priced for {key}")
    return amounts, complete, warnings
