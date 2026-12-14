#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Validate frozen numerical cases from independently executed native arms."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_count_contract(value: Any, expected_tp: int = 1, *, require_reduction: bool = True) -> dict[str, Any]:
    """Extract exact counts from a plan without passing annotations to the comparer."""
    if expected_tp > 1:
        if not isinstance(value, dict) or set(value) - {"ranks", "window", "verification"} or "ranks" not in value:
            raise RuntimeError("multi-TP count contract requires explicit ranks")
        ranks = value["ranks"]
        if not isinstance(ranks, dict) or set(ranks) != {str(rank) for rank in range(expected_tp)}:
            raise RuntimeError("count contract must cover every TP rank exactly once")
        normalized_ranks = {
            rank: canonical_count_contract(contract, require_reduction=False) for rank, contract in ranks.items()
        }
        if not any(
            transition["after"] < transition["before"]
            for contract in normalized_ranks.values()
            for transition in contract["transitions"]
        ):
            raise RuntimeError("fusion count contract requires an exact target reduction")
        return {"ranks": normalized_ranks}
    required = {"transitions", "unchanged_others"}
    if not isinstance(value, dict) or not required.issubset(value):
        raise RuntimeError("count contract requires transitions and unchanged_others")
    if set(value) - required - {"window", "verification"}:
        raise RuntimeError("count contract has unsupported fields")
    if value["unchanged_others"] is not True:
        raise RuntimeError("fusion count contract requires unchanged_others=true")
    transitions = value["transitions"]
    if not isinstance(transitions, list) or not transitions:
        raise RuntimeError("count contract requires a nonempty transition list")
    normalized = []
    families = set()
    for transition in transitions:
        fields = {"family", "before", "after"}
        if not isinstance(transition, dict) or not fields.issubset(transition):
            raise RuntimeError("count transition requires family, before and after")
        if set(transition) - fields - {"delta"}:
            raise RuntimeError("count transition has unsupported fields")
        family = transition["family"]
        if not isinstance(family, str) or not family.strip() or family in families:
            raise RuntimeError("count contract families must be nonempty and unique")
        if any(type(transition[key]) is not int or transition[key] < 0 for key in ("before", "after")):
            raise RuntimeError("expected kernel counts must be nonnegative integers")
        if "delta" in transition and (
            type(transition["delta"]) is not int or transition["delta"] != transition["after"] - transition["before"]
        ):
            raise RuntimeError("count transition delta contradicts its before/after counts")
        families.add(family)
        normalized.append({key: transition[key] for key in ("family", "before", "after")})
    if require_reduction and not any(transition["after"] < transition["before"] for transition in normalized):
        raise RuntimeError("fusion count contract requires an exact target reduction")
    return {"transitions": normalized, "unchanged_others": True}


def validate_case_matrix(handoff: dict[str, Any]) -> None:
    """Freeze independently observable cases instead of hiding a sweep in one callable."""
    from quark.experimental.torch.quant_perf.runtime.fusion_verifier import declared_outputs, output_comparison

    cases = handoff.get("cases", [])
    if handoff.get("verifier_contract_version") != 2 or not cases:
        raise RuntimeError("handoff requires verifier contract 2 and explicit cases")
    identities = [case.get("id") for case in cases]
    if any(not isinstance(name, str) or not name for name in identities) or len(set(identities)) != len(cases):
        raise RuntimeError("numerical case IDs must be nonempty and unique")
    required = {
        "projection",
        "fallback",
        "zero_rows",
        "single_row",
        "odd_rows",
        "noncontiguous",
        "full_forward",
        "production_graph",
    }
    if not required.issubset({case.get("kind") for case in cases}):
        raise RuntimeError("case matrix lacks an independent production, shape, fallback or graph case")
    for case in cases:
        outputs = case.get("outputs", [])
        roles = case.get("tensor_roles", {})
        steps = case.get("steps", [])
        if not outputs or len(outputs) != len(set(outputs)) or set(roles) != set(outputs):
            raise RuntimeError("each case must declare unique tensors and their semantic roles")
        if set(case.get("output_comparisons", {})) - set(outputs):
            raise RuntimeError("comparison names an undeclared case output")
        for name in outputs:
            output_comparison(case, name)
        if not set(roles.values()) <= {"input", "output", "scale", "state_input", "state_output"} or not {
            "input",
            "output",
        }.issubset(roles.values()):
            raise RuntimeError("case must expose actual outputs and valid tensor roles")
        if not steps or any(not isinstance(step, str) or not step for step in steps) or len(set(steps)) != len(steps):
            raise RuntimeError("each case must declare unique execution steps")
        declared_outputs(case)
        if type(case.get("rows")) is not int or case["rows"] < 0:
            raise RuntimeError("case rows must be frozen nonnegative integers")
        kind = case["kind"]
        if (kind == "zero_rows" and case["rows"] != 0) or (kind == "single_row" and case["rows"] != 1):
            raise RuntimeError("edge-case row count does not match its obligation")
        if kind == "odd_rows" and (case["rows"] <= 1 or case["rows"] % 2 != 1):
            raise RuntimeError("odd-row case must exercise an odd tail")
        if case.get("layout") not in {"contiguous", "noncontiguous"} or (
            kind == "noncontiguous" and case["layout"] != kind
        ):
            raise RuntimeError("case must freeze its actual input layout")
        if case.get("expected_path") not in {"fused", "fallback"} or (
            kind == "fallback" and case["expected_path"] != kind
        ):
            raise RuntimeError("case must freeze fused or fallback engagement")
        if type(case.get("stateful")) is not bool:
            raise RuntimeError("case must explicitly declare whether production state is mutated")
        if case["stateful"] and not {"state_input", "state_output"}.issubset(roles.values()):
            raise RuntimeError("stateful case must expose input and mutated state")
        if kind == "production_graph" and (len(steps) < 2 or "input" not in roles.values()):
            raise RuntimeError("graph case requires multiple separately captured replays and input evidence")
        if case.get("expected_error_parity") and not (
            case.get("expected_error", {}).get("error_type") and case.get("expected_error", {}).get("error_message")
        ):
            raise RuntimeError("native error parity requires a frozen error type and message")


def validate_plan_observables(plan: dict[str, Any], handoff: dict[str, Any]) -> None:
    """Bind each quantized consumer input in every applicable native case before freezing."""
    from quark.experimental.torch.quant_perf.runtime.fusion_verifier import output_comparison

    cases = handoff.get("cases", [])
    observed_roles: dict[str, str] = {}
    consumers: set[str] = set()
    for boundary in plan.get("contract", {}).get("quantization", []):
        names = boundary.get("side_outputs", [])
        obligations = boundary.get("side_output_comparisons", {})
        if not isinstance(obligations, dict) or set(obligations) != set(names):
            raise RuntimeError("quantization side outputs require explicit side_output_comparisons")
        observations = boundary.get("native_observations")
        if not isinstance(observations, list) or not observations:
            raise RuntimeError("quantization requires native_observations for actual quantized tensors and scales")
        for observation in observations:
            fields = {"baseline_producer", "candidate_producer", "consumer", "quantized_tensor", "scale_tensor"}
            if (
                not isinstance(observation, dict)
                or set(observation) != fields
                or any(not isinstance(observation[key], str) or not observation[key].strip() for key in fields)
            ):
                raise RuntimeError("native observation requires producer/consumer bindings and actual tensor names")
            consumer = observation["consumer"]
            if consumer in consumers:
                raise RuntimeError("native observation duplicates a consumer: " + consumer)
            consumers.add(consumer)
            for field, role in (("quantized_tensor", "output"), ("scale_tensor", "scale")):
                name = observation[field]
                if name not in obligations or name in observed_roles:
                    raise RuntimeError("each consumer needs distinct declared quantized/scale tensor names: " + name)
                observed_roles[name] = role
        exemptions = boundary.get("case_exemptions", {})
        if not isinstance(exemptions, dict):
            raise RuntimeError("quantization case_exemptions must map fallback case IDs to source evidence")
        by_id = {case.get("id"): case for case in cases}
        for case_id, exemption in exemptions.items():
            case = by_id.get(case_id, {})
            if (
                case.get("expected_path") != "fallback"
                or not isinstance(exemption, dict)
                or set(exemption) != {"reason", "source"}
                or any(not isinstance(value, str) or not value.strip() for value in exemption.values())
            ):
                raise RuntimeError(
                    "only a source-proven fallback without this quantization boundary may be exempt: " + case_id
                )
        for name, obligation in obligations.items():
            if (
                not isinstance(obligation, dict)
                or not isinstance(obligation.get("rationale"), str)
                or not obligation["rationale"].strip()
            ):
                raise RuntimeError("side-output comparison requires a numerical rationale: " + name)
            policy = obligation.get("comparison")
            if not isinstance(policy, dict):
                raise RuntimeError("side-output comparison requires a structured policy: " + name)
            required = output_comparison({"output_comparisons": {name: policy}}, name)
            covered = False
            for case in cases:
                if case.get("expected_error_parity") or case.get("id") in exemptions:
                    continue
                if name not in case.get("outputs", []):
                    raise RuntimeError(
                        f"quantization observation {name} missing from native case {case.get('id')} "
                        f"({case.get('kind')}); every applicable shape and graph replay must expose it"
                    )
                if case.get("tensor_roles", {}).get(name) not in {"output", "scale", "state_output"}:
                    raise RuntimeError("side output must expose an actual output/scale/state tensor: " + name)
                if name in observed_roles and case["tensor_roles"][name] != observed_roles[name]:
                    raise RuntimeError("quantized tensor/scale has the wrong native role: " + name)
                actual = output_comparison(case, name)
                if any(actual.get(key, 0) > required.get(key, 0) for key in ("rtol", "atol")):
                    raise RuntimeError("native case comparison weakens the side-output contract: " + name)
                covered |= case.get("expected_path") == "fused" and case.get("rows", 0) > 0
            if not covered:
                raise RuntimeError("quantization side output lacks a successful fused native case: " + name)


def validate_no_candidate(ledger: dict[str, Any], attempts: list[dict[str, Any]]) -> None:
    """Unmeasured performance concerns cannot close a viable mechanism."""
    terminal = {
        entry.get("candidate_id")
        for entry in attempts
        if (entry.get("status"), entry.get("validation_outcome"))
        in {("retained", "valid_pass"), ("rejected", "valid_fail")}
    }
    for candidate in ledger.get("candidates", []):
        if candidate["id"] in terminal:
            continue
        if not (
            candidate.get("status") == "rejected"
            and candidate.get("rejection_basis") == "source_inapplicable"
            and candidate.get("source_evidence")
            and candidate.get("decision_reason")
        ):
            raise RuntimeError("no_candidate leaves an unmeasured mechanism unresolved: " + candidate["id"])


def baseline_verifier_failed(root: Path, handoff: dict[str, Any], result: dict[str, Any], source: Path) -> bool:
    """Classify a failed baseline as unavailable evidence, never as a candidate comparison."""

    def nonzero(value: Any) -> bool:
        return type(value) is int and value != 0

    if nonzero(result.get("arm_returncodes", {}).get("baseline")):
        return True
    if result.get("failure_arm") == "baseline" and result.get("failure_phase") == "worker_launch":
        return True
    required = {case["id"]: case for case in handoff.get("cases", [])}
    for case in [*result.get("cases", []), result.get("microbenchmark", {})]:
        case_id = case.get("id", "microbenchmark")
        if required.get(case_id, {}).get("expected_error_parity") is True:
            continue
        if nonzero(case.get("arm_status", {}).get("baseline", {}).get("returncode")):
            return True
        for reference in case.get("native_receipts", []):
            try:
                path = (root / reference["path"]).resolve()
                if not path.is_relative_to(root) or _sha(path) != reference["sha256"]:
                    continue
                receipt = json.loads(path.read_text())
                if (
                    receipt.get("arm") == "baseline"
                    and receipt.get("source_root") == str(source)
                    and receipt.get("case_id") == case_id
                    and nonzero(receipt.get("returncode"))
                ):
                    return True
            except (OSError, KeyError, ValueError, TypeError):
                # Invalid evidence still fails the normal validator; it cannot
                # establish which source arm failed to execute.
                continue
    return False


def validate_unit_evidence(
    root: Path,
    handoff: dict[str, Any],
    result: dict[str, Any],
    source_roots: dict[str, Path],
    source_paths: list[str],
    expected_tp: int = 1,
    expected_visibility: dict[str, str] | None = None,
) -> None:
    """Reject PASS without bound commands, native completion and output files."""
    from quark.experimental.torch.quant_perf.runtime.fusion_verifier import declared_outputs

    cases = {case["id"]: case for case in result.get("cases", [])}

    def native_receipt(reference: dict[str, str], case_id: str) -> dict[str, Any]:
        path = (root / reference["path"]).resolve()
        if not path.is_relative_to(root) or _sha(path) != reference["sha256"]:
            raise RuntimeError("native receipt missing, escaped run root or changed")
        receipt = json.loads(path.read_text())
        if expected_tp > 1:
            rank = receipt.get("rank")
            if (
                type(rank) is not int
                or not 0 <= rank < expected_tp
                or receipt.get("local_rank") != rank
                or receipt.get("tp") != expected_tp
                or receipt.get("device") != f"cuda:{rank}"
            ):
                raise RuntimeError("native receipt uses another TP rank, size or device")
            completion = json.loads((path.parent / "process.json").read_text())
            if any(completion.get(key) != receipt.get(key) for key in ("pid", "argv", "returncode")):
                raise RuntimeError("TP receipt disagrees with independent child completion")
            if expected_visibility is not None and receipt.get("visibility") != {
                key: expected_visibility.get(key)
                for key in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
            }:
                raise RuntimeError("TP verifier device allocation differs from the frozen environment")
        if receipt.get("case_id") != case_id:
            raise RuntimeError("native receipt belongs to another case")
        source = source_roots.get(receipt.get("arm"))
        if source is None or receipt.get("source_root") != str(source):
            raise RuntimeError("native receipt uses candidate source as baseline")
        if type(receipt.get("pid")) is not int or receipt["pid"] <= 0 or not receipt.get("start_ticks"):
            raise RuntimeError("native receipt lacks actual process identity")
        if not receipt.get("argv") or not all(isinstance(arg, str) for arg in receipt["argv"]):
            raise RuntimeError("native receipt lacks the executed command")
        for field in ("started_at", "finished_at"):
            if datetime.fromisoformat(receipt[field]).tzinfo is None:
                raise RuntimeError("native receipt timestamp is not timezone-aware")
        if datetime.fromisoformat(receipt["finished_at"]) < datetime.fromisoformat(receipt["started_at"]):
            raise RuntimeError("native completion precedes process start")
        for name in source_paths:
            if receipt.get("source_files", {}).get(name) != _sha(source / name):
                raise RuntimeError("native receipt source hash differs from the bound arm")
        if type(receipt.get("returncode")) is not int:
            raise RuntimeError("native receipt lacks actual child completion")
        if receipt["returncode"] == 0:
            if not receipt.get("outputs"):
                raise RuntimeError("native completion lacks hashed output evidence")
            for output in receipt["outputs"]:
                artifact = (root / output["path"]).resolve()
                if not artifact.is_relative_to(root) or _sha(artifact) != output["sha256"]:
                    raise RuntimeError("native output artifact missing or changed")
        elif not receipt.get("error_type") or not receipt.get("error_message"):
            raise RuntimeError("native failed case lacks exact error evidence")
        return receipt

    if result.get("passed") is not True or not handoff.get("cases"):
        raise RuntimeError("verifier did not pass the frozen case matrix")
    for required in handoff["cases"]:
        observed = cases.get(required["id"], {})
        if (
            observed.get("passed") is not True
            or observed.get("execution") != "completed"
            or set(declared_outputs(required)) != set(observed.get("outputs", []))
        ):
            raise RuntimeError("missing executed numerical/state evidence: " + required["id"])
        receipts = [native_receipt(reference, required["id"]) for reference in observed.get("native_receipts", [])]
        if len(receipts) != 2 * expected_tp or {(r["arm"], r.get("rank", 0)) for r in receipts} != {
            (arm, rank) for arm in ("baseline", "candidate") for rank in range(expected_tp)
        }:
            raise RuntimeError("case did not execute both independent source arms")
        identities = {(receipt["pid"], receipt["start_ticks"]) for receipt in receipts}
        if len(identities) != len(receipts):
            raise RuntimeError("baseline and candidate reused one native process identity")
        if not required.get("expected_error_parity"):
            for receipt in receipts:
                names = {output.get("name") for output in receipt.get("outputs", [])}
                if set(declared_outputs(required)) != names:
                    raise RuntimeError("native output files omit a required scale/output/state")
        if any(receipt["returncode"] != 0 for receipt in receipts):
            errors = {
                (receipt["returncode"], receipt.get("error_type"), receipt.get("error_message")) for receipt in receipts
            }
            if required.get("expected_error_parity") is not True or len(errors) != 1:
                raise RuntimeError("unapproved or unmatched native error parity")
    benchmark = result.get("microbenchmark", {})
    if benchmark.get("scope") != "diagnostic" or benchmark.get("segment") != "producer_quant_consumers":
        raise RuntimeError("microbenchmark did not measure the full declared segment")
    if benchmark.get("order") != ["A", "B", "B", "A"]:
        raise RuntimeError("local microbenchmark lacks frozen interleaving")
    for field in ("baseline_ms", "candidate_ms", "no_change_control_ms"):
        samples = benchmark.get(field, [])
        if len(samples) < 5 or any(
            type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in samples
        ):
            raise RuntimeError("local microbenchmark samples are incomplete or invalid")
    receipts = [native_receipt(reference, "microbenchmark") for reference in benchmark.get("native_receipts", [])]
    if {receipt["arm"] for receipt in receipts} != {"baseline", "candidate"} or any(r["returncode"] for r in receipts):
        raise RuntimeError("full-segment timing lacks valid native source receipts")
    if expected_tp > 1:
        if len(receipts) != 4 * expected_tp:
            raise RuntimeError("full-segment timing lacks every TP rank in each ABBA arm")
        identities = {(r["pid"], r["start_ticks"]) for r in receipts}
        if len(identities) != len(receipts):
            raise RuntimeError("TP ABBA arms reused a native process")
        aggregated: dict[str, list[float]] = {"baseline_ms": [], "candidate_ms": [], "no_change_control_ms": []}
        for slot, arm in enumerate(("baseline", "candidate", "candidate", "baseline")):
            group = receipts[slot * expected_tp : (slot + 1) * expected_tp]
            if {(r["arm"], r["rank"]) for r in group} != {(arm, rank) for rank in range(expected_tp)}:
                raise RuntimeError("TP ABBA receipt order or rank coverage differs")
            for receipt in group:
                samples = receipt.get("samples_ms", [])
                if len(samples) != 5 or any(
                    type(value) not in (int, float) or not math.isfinite(value) or value <= 0 for value in samples
                ):
                    raise RuntimeError("TP rank timing samples are incomplete or invalid")
            samples = [max(r["samples_ms"][sample] for r in group) for sample in range(5)]
            aggregated[arm + "_ms"].extend(samples)
            if slot == 3:
                aggregated["no_change_control_ms"] = samples
        if any(benchmark.get(key) != value for key, value in aggregated.items()):
            raise RuntimeError("TP timing does not use the slowest rank of each aligned iteration")
