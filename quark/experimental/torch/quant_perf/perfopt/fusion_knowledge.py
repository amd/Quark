#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Advisory fusion cards and campaign feedback, scoped to each author conversation."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from quark.experimental.torch.quant_perf.knowledge import KnowledgeBundle, KnowledgeRenderer
from quark.experimental.torch.quant_perf.perfopt.knowledge_context import build_optimization_knowledge
from quark.experimental.torch.quant_perf.session.persistence import write_json_atomic

if TYPE_CHECKING:
    from quark.experimental.torch.quant_perf.perfopt.fusion import FusionStage


def _read_optional(path: Path) -> dict[str, Any]:
    # An unfinished plan is repair input, not a prerequisite for knowledge retrieval.
    try:
        data = json.loads(path.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def _history(context: FusionStage, phase: str) -> list[dict[str, Any]]:
    rows = list(context.campaign.attempts) if context.campaign else []
    for revision in context.summary.get("revision_history", []):
        directory = Path(revision["directory"])
        rows.append({**_read_optional(directory / "decision.json"), "artifacts_dir": str(directory)})
    if context.previous_failure:
        rows.append(context.previous_failure)
    unique: dict[str, dict[str, Any]] = {}
    for row in reversed(rows):
        outcome = row.get("validation_outcome")
        if outcome not in {"valid_fail", "invalid_execution"}:
            continue
        if phase != "plan" and row.get("candidate_id") != context.summary.get("candidate_id"):
            continue
        entry = {
            "optimization_kind": "fusion",
            "candidate_id": row.get("candidate_id"),
            "revision": row.get("revision"),
            "validation_outcome": outcome,
            "failure_phase": row.get("failure_phase"),
            "reason": row.get("reason"),
            "artifacts_dir": row.get("artifacts_dir"),
            "interpretation": (
                "This implementation received a measured failure; retain the native evidence."
                if outcome == "valid_fail"
                else "Execution was incomplete; this does not reject the fusion mechanism."
            ),
        }
        unique.setdefault(_digest(entry), entry)
    return list(unique.values())


def prepare_fusion_knowledge(context: FusionStage, phase: str) -> str:
    """Retrieve role-specific cards and only inject new facts into a resumed session.

    :param context: Candidate state owning source bindings and immutable history.
    :param phase: Author phase: plan, fixture or implement.
    :return: Bounded advisory text for the next author prompt.
    """
    role = {"plan": "planner", "fixture": "fixture", "implement": "author"}[phase]
    session_id = _read_optional(context.root / "agent-state" / f"{role}.json").get("session_id")
    directory = context.root / "evidence/knowledge"
    seen = set()
    if session_id:
        for path in directory.glob(f"{phase}-revision-*.json"):
            previous = _read_optional(path)
            revision = previous.get("revision")
            if not isinstance(revision, int) or revision >= context.revision:
                continue
            receipt = _read_optional(
                context.root / "revisions" / f"revision-{revision:04d}" / f"{phase}.agent-result.json"
            )
            if receipt.get("status") == "completed" and receipt.get("session_id") == session_id:
                seen.update(previous.get("injected_digests", []))
    plan = _read_optional(context.root / "fusion-plan.json")
    bundle, _ = build_optimization_knowledge(
        experience_store=None,
        state=context.ckpt.state,
        spec=context.spec,
        optimization_kind="fusion",
        stage=phase,
        framework_commit=context.base,
        round_id=context.revision,
        optimization_context={
            "candidate_id": context.summary.get("candidate_id"),
            "approved_files": context.paths,
            "candidate": plan.get("candidate", {}),
            "production_scope": plan.get("production_scope", {}),
            "contract": plan.get("contract", {}),
            "fusion_history": _history(context, phase),
            "runtime_options": context.spec.vllm_engine_options,
            "profile": str(context.root / "before/trace-analysis.json"),
        },
    )
    # Add whole entries within the renderer's section limits and prompt budget.
    # A truncated card must never be marked as fully delivered to this session.
    fresh = KnowledgeBundle()
    renderer = KnowledgeRenderer(max_chars=sys.maxsize)
    injected = []
    for row in bundle.session_dead_ends:
        digest = _digest(row)
        if digest in seen or len(fresh.session_dead_ends) >= 5:
            continue
        fresh.session_dead_ends.append(row)
        if len(renderer.render(fresh)) > 6000:
            fresh.session_dead_ends.pop()
        else:
            injected.append(digest)
    for name, limit in (("exact_matches", 3), ("playbooks", 3), ("priors", 5)):
        matches = getattr(fresh, name)
        for match in getattr(bundle, name):
            digest = _digest(asdict(match.item))
            if digest in seen or len(matches) >= limit:
                continue
            checks = list(fresh.required_checks)
            matches.append(match)
            fresh.required_checks.extend(
                check for check in match.item.required_checks if check not in fresh.required_checks
            )
            if len(renderer.render(fresh)) > 6000:
                matches.pop()
                fresh.required_checks = checks
            else:
                injected.append(digest)
                fresh.source_ids.append(match.item.id)
    rendered = renderer.render(fresh)
    artifact = directory / f"{phase}-revision-{context.revision:04d}.json"
    write_json_atomic(
        artifact,
        {
            "revision": context.revision,
            "phase": phase,
            "baseline_commit": context.base,
            "source_ids": bundle.source_ids,
            "injected_source_ids": fresh.source_ids,
            "injected_digests": injected,
            "text": rendered,
        },
    )
    context.protect([artifact])
    return (
        ("\n" + rendered + "\nKnowledge is advisory; frozen contracts and current native evidence govern this run.\n")
        if rendered
        else ""
    )
