#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import importlib
import importlib.metadata
import math
from collections.abc import Sequence
from dataclasses import replace
from types import ModuleType
from typing import Any, ClassVar

import numpy as np

from quark.common.utils.log import ScreenLogger

from .._serialization import sha256_json
from ..accounting.budget import resolve_budget_accounting
from ..candidates import AssignmentEntry, Candidate, Candidates, CandidatesPayload, SearchTerminationReason
from ..decision_space import DecisionSpace
from ..errors import (
    ArtifactCompatibilityError,
    InfeasibleBudgetError,
    SchemaValidationError,
    SearchError,
    SolverUnavailableError,
)
from ..mixed_precision_strategy import MixedPrecisionStrategy, SearchAlgorithm
from ..quantizable_modules import OUTSIDE_QUANTIZABLE_SCOPE, ModuleStatus
from ..sensitivity_profile import (
    SensitivityProfile,
    SensitivityRecord,
    _check_minimum_bits,
    _minimum_feasible_bits,
    _validate_profile_matrix,
)
from .base import SearchAlgorithmImpl

_LOSS_OBJECTIVE_SCALE = 10**15

logger = ScreenLogger(__name__)


# One constraint row: its non-zero coefficients by variable index, and its lower and upper bounds.
_Row = tuple[dict[int, float], float, float]


def _load_scipy() -> tuple[ModuleType, ModuleType]:
    """Return ``scipy.optimize`` and ``scipy.sparse``; ``milp`` (the HiGHS MILP solver) needs SciPy 1.9 or later."""
    try:
        optimize = importlib.import_module("scipy.optimize")
        sparse = importlib.import_module("scipy.sparse")
    except ImportError as exc:
        raise SolverUnavailableError("SciPy is required for mixed-precision search.") from exc
    if not hasattr(optimize, "milp"):
        raise SolverUnavailableError("Mixed-precision search needs scipy.optimize.milp (SciPy 1.9 or later).")
    return optimize, sparse


def _solve_milp(
    objective: Sequence[float], rows: Sequence[_Row], timeout_seconds: int, *, presolve: bool = True
) -> tuple[str, Any]:
    """Minimize ``objective`` over binary variables subject to ``rows`` with HiGHS.

    Returns ``("Optimal", values)``, ``("Infeasible", None)``, or HiGHS's message and ``None`` for any other outcome
    (a time limit included, even when HiGHS holds a feasible solution: it is not proven optimal). HiGHS is
    deterministic, and ``milp`` exposes no random seed.
    """
    optimize, sparse = _load_scipy()
    data: list[float] = []
    row_indices: list[int] = []
    column_indices: list[int] = []
    for row_index, (coefficients, _lower, _upper) in enumerate(rows):
        for column_index, coefficient in coefficients.items():
            data.append(coefficient)
            row_indices.append(row_index)
            column_indices.append(column_index)
    matrix = sparse.csr_matrix((data, (row_indices, column_indices)), shape=(len(rows), len(objective)))
    result = optimize.milp(
        c=np.asarray(objective, dtype=np.float64),
        integrality=np.ones(len(objective)),
        bounds=optimize.Bounds(0, 1),
        constraints=optimize.LinearConstraint(matrix, [row[1] for row in rows], [row[2] for row in rows]),
        # The default relative gap (1e-4) would accept a solution that is not loss-optimal.
        options={"disp": False, "time_limit": float(timeout_seconds), "mip_rel_gap": 0.0, "presolve": presolve},
    )
    if result.status == 0:
        return "Optimal", result.x
    if result.status == 2:
        return "Infeasible", None
    return str(result.message), None


def _validate_inputs(decision_space: DecisionSpace, profile: SensitivityProfile) -> None:
    decision_space.validate_integrity()
    profile.validate_integrity()
    if profile.payload.decision_space_id != decision_space.artifact_id:
        raise ArtifactCompatibilityError("Sensitivity Profile does not belong to this Decision Space.")
    if profile.artifact.model_fingerprint != decision_space.model_fingerprint:
        raise ArtifactCompatibilityError("Sensitivity Profile model does not match Decision Space.")
    if profile.payload.total_quantizable_params != decision_space.payload.total_quantizable_params:
        raise ArtifactCompatibilityError("Sensitivity Profile parameter denominator does not match Decision Space.")
    if profile.artifact.upstream != {"decision_space": decision_space.artifact_id}:
        raise ArtifactCompatibilityError("Sensitivity Profile upstream does not match Decision Space.")
    if not decision_space.payload.decision_units:
        raise SchemaValidationError("Decision Space has no searchable units.")
    _validate_profile_matrix(profile.payload.records, decision_space)
    expected_fixed = {
        module.storage_id
        for module in decision_space.payload.modules
        if module.status is not ModuleStatus.SEARCHABLE and module.status not in OUTSIDE_QUANTIZABLE_SCOPE
    }
    actual_fixed = {item.storage_id for item in profile.payload.fixed_native_costs}
    if actual_fixed != expected_fixed:
        raise ArtifactCompatibilityError("Sensitivity Profile fixed-native storage coverage is incomplete.")


def _record_map(profile: SensitivityProfile) -> dict[tuple[str, str], SensitivityRecord]:
    return {(record.unit_id, record.scheme): record for record in profile.payload.records}


def _diversity_unit_ids(
    decision_space: DecisionSpace,
    records: dict[tuple[str, str], SensitivityRecord],
    high_impact_fraction: float,
) -> tuple[str, ...]:
    """Select deterministic high-impact units by their available serialized-bit range.

    The count is ``high_impact_fraction`` of all units, taken only from units with at least two selectable
    schemes: a unit with one (a rule fixing it with ``allow_no_quant: false``, or shapes that leave only
    native) can never differ between candidates, so counting it would let a ``min_high_impact_differences``
    that no candidate can meet pass the pre-check. When no unit can change there is a single assignment and
    every unit stays eligible, so search returns that one candidate.
    """
    units = decision_space.payload.decision_units
    cutoff = max(1, int(round(len(units) * high_impact_fraction)))
    variable = [unit for unit in units if len(unit.selectable_schemes) > 1] or list(units)
    impacts = []
    for unit in variable:
        costs = [records[(unit.unit_id, scheme)].cost.total_bits for scheme in unit.selectable_schemes]
        impacts.append((unit.unit_id, max(costs) - min(costs)))
    impacts.sort(key=lambda item: (-item[1], item[0]))
    return tuple(sorted(unit_id for unit_id, _impact in impacts[:cutoff]))


def _fixed_assignment(decision_space: DecisionSpace) -> dict[str, str]:
    return {
        module.name: "native"
        for module in decision_space.payload.modules
        if module.status is not ModuleStatus.SEARCHABLE
    }


def _make_candidate(
    selected: dict[str, str],
    *,
    decision_space: DecisionSpace,
    records: dict[tuple[str, str], SensitivityRecord],
    fixed_native_bits: int,
    budget_param_count: int,
    rank: int,
) -> Candidate:
    assignment = _fixed_assignment(decision_space)
    units_by_id = {unit.unit_id: unit for unit in decision_space.payload.decision_units}
    for unit_id, scheme in selected.items():
        for member in units_by_id[unit_id].members:
            assignment[member] = scheme
    entries = tuple(
        AssignmentEntry(module_name=module_name, scheme=scheme) for module_name, scheme in sorted(assignment.items())
    )
    expected_modules = {module.name for module in decision_space.payload.modules}
    if set(assignment) != expected_modules:
        raise SchemaValidationError("Candidate assignment does not cover every Decision Space module.")

    predicted_loss = sum(records[(unit_id, scheme)].loss for unit_id, scheme in selected.items())
    total_bits = fixed_native_bits + sum(
        records[(unit_id, scheme)].cost.total_bits for unit_id, scheme in selected.items()
    )
    effective_bits = total_bits / budget_param_count
    candidate_id = sha256_json([entry.to_dict() for entry in entries])
    return Candidate(
        candidate_id=candidate_id,
        rank=rank,
        predicted_loss=predicted_loss,
        total_bits=total_bits,
        effective_bits=effective_bits,
        assignment=entries,
    )


def _read_assignment(
    decision_space: DecisionSpace, variables: dict[tuple[str, str], int], values: Any
) -> dict[str, str] | None:
    """Return the solved scheme per unit, or None if any unit does not have exactly one selected scheme."""
    selected: dict[str, str] = {}
    for unit in decision_space.payload.decision_units:
        chosen = [
            scheme for scheme in unit.selectable_schemes if float(values[variables[(unit.unit_id, scheme)]]) > 0.5
        ]
        if len(chosen) != 1:
            return None
        selected[unit.unit_id] = chosen[0]
    return selected


def _tie_break_rejection(
    tie_broken: dict[str, str] | None,
    loss_optimal: dict[str, str],
    *,
    loss_coefficients: dict[tuple[str, str], int],
    records: dict[tuple[str, str], SensitivityRecord],
    no_good_solutions: list[tuple[tuple[str, str], ...]],
    diversity_unit_set: set[str],
    min_diversity_differences: int,
) -> str | None:
    """Check the storage tie-break result exactly in Python; return why it is rejected, or None to accept it."""
    if tie_broken is None:
        return "invalid one-hot assignment"
    tie_broken_loss = sum(loss_coefficients[pair] for pair in tie_broken.items())
    optimal_loss = sum(loss_coefficients[pair] for pair in loss_optimal.items())
    if tie_broken_loss > optimal_loss:
        return f"integer loss {tie_broken_loss} > loss optimum {optimal_loss}"
    # A lower loss means the first step stopped short of the optimum (time limit or gap); accept it regardless of
    # storage. At equal loss the tie-break must not use more storage.
    tie_broken_bits = sum(records[pair].cost.total_bits for pair in tie_broken.items())
    optimal_bits = sum(records[pair].cost.total_bits for pair in loss_optimal.items())
    if tie_broken_loss == optimal_loss and tie_broken_bits > optimal_bits:
        return f"storage {tie_broken_bits} bits > loss-optimal assignment's {optimal_bits} bits"
    for solution in no_good_solutions:
        if all(tie_broken[unit_id] == scheme for unit_id, scheme in solution):
            return "repeats an earlier candidate"
        differences = sum(
            tie_broken[unit_id] != scheme for unit_id, scheme in solution if unit_id in diversity_unit_set
        )
        if differences < min_diversity_differences:
            return "violates the high-impact diversity constraint"
    return None


def _candidate_sort_key(candidate: Candidate) -> tuple[float, int, tuple[tuple[str, str], ...]]:
    return (
        candidate.predicted_loss,
        candidate.total_bits,
        tuple((entry.module_name, entry.scheme) for entry in candidate.assignment),
    )


def search_candidates(
    decision_space: DecisionSpace,
    profile: SensitivityProfile,
    strategy: MixedPrecisionStrategy,
    *,
    timeout_seconds: int = 60,
) -> Candidates:
    """Solve the fixed-budget one-hot problem with pairwise high-impact Top-K diversity."""
    _validate_inputs(decision_space, profile)
    decision_space.validate_compatibility(strategy)
    if profile.payload.method != strategy.sensitivity_profile.method:
        raise ArtifactCompatibilityError(
            f"Sensitivity Profile was built with {str(profile.payload.method)!r}, but the Strategy selects "
            f"{str(strategy.sensitivity_profile.method)!r}; rebuild the profile."
        )
    if timeout_seconds <= 0:
        raise SchemaValidationError("Solver timeout must be positive.")

    records = _record_map(profile)
    diversity_unit_ids = _diversity_unit_ids(
        decision_space,
        records,
        strategy.search.diversity.high_impact_fraction,
    )
    min_diversity_differences = strategy.search.diversity.min_high_impact_differences
    if min_diversity_differences > len(diversity_unit_ids):
        raise SchemaValidationError(
            f"min_high_impact_differences={min_diversity_differences} exceeds "
            f"the {len(diversity_unit_ids)} selected high-impact units "
            f"(high_impact_fraction={strategy.search.diversity.high_impact_fraction:g} of the units, counting only "
            "units with more than one selectable scheme). Lower min_high_impact_differences or search more modules."
        )
    diversity_unit_set = set(diversity_unit_ids)
    accounting = resolve_budget_accounting(decision_space, strategy.search.budget.scope)
    fixed_native_bits = (
        sum(item.cost.total_bits for item in profile.payload.fixed_native_costs)
        if accounting.counts_fixed_native
        else 0
    )
    minimum_feasible_bits = _minimum_feasible_bits(
        decision_space,
        fixed_native_bits,
        lambda unit, scheme: records[(unit.unit_id, scheme)].cost.total_bits,
    )
    budget_limit_bits = _check_minimum_bits(minimum_feasible_bits, accounting, strategy)

    _load_scipy()
    loss_coefficients = {pair: round(record.loss * _LOSS_OBJECTIVE_SCALE) for pair, record in records.items()}
    # One binary variable per (unit, selectable scheme); exactly one scheme per unit; storage within the budget.
    variables: dict[tuple[str, str], int] = {}
    base_rows: list[_Row] = []
    for unit in decision_space.payload.decision_units:
        unit_columns = []
        for scheme in unit.selectable_schemes:
            variables[(unit.unit_id, scheme)] = len(variables)
            unit_columns.append(variables[(unit.unit_id, scheme)])
        base_rows.append((dict.fromkeys(unit_columns, 1.0), 1.0, 1.0))
    loss_objective = [float(loss_coefficients[pair]) for pair in variables]
    storage_objective = [float(records[pair].cost.total_bits) for pair in variables]
    base_rows.append(
        (dict(enumerate(storage_objective)), -math.inf, float(budget_limit_bits) - float(fixed_native_bits))
    )

    candidates: list[Candidate] = []
    no_good_solutions: list[tuple[tuple[str, str], ...]] = []
    for _ in range(strategy.search.num_candidates):
        rows = list(base_rows)
        for solution in no_good_solutions:
            rows.append((dict.fromkeys((variables[pair] for pair in solution), 1.0), -math.inf, len(solution) - 1.0))
            diversity_pairs = [pair for pair in solution if pair[0] in diversity_unit_set]
            rows.append(
                (
                    dict.fromkeys((variables[pair] for pair in diversity_pairs), 1.0),
                    -math.inf,
                    float(len(diversity_pairs) - min_diversity_differences),
                )
            )

        try:
            status, values = _solve_milp(loss_objective, rows, timeout_seconds)
        except SolverUnavailableError:
            raise
        except Exception as exc:
            raise SearchError(f"HiGHS failed: {exc}") from exc
        if status == "Infeasible":
            if not candidates:
                raise InfeasibleBudgetError("HiGHS found no assignment satisfying the requested budget.")
            break
        if status != "Optimal":
            raise SearchError(f"HiGHS did not finish optimally: {status}.")

        loss_optimal = _read_assignment(decision_space, variables, values)
        if loss_optimal is None:
            raise SearchError("HiGHS returned an invalid one-hot assignment.")
        unit_loss_offsets = {unit_id: loss_coefficients[(unit_id, scheme)] for unit_id, scheme in loss_optimal.items()}
        # One-hot constraints make this row exactly loss - optimal_loss. Centering keeps the bound at 0.5, so the
        # solver never compares against a large integer optimum.
        centered_loss = {
            column: float(loss_coefficients[pair] - unit_loss_offsets[pair[0]]) for pair, column in variables.items()
        }
        rows.append(({column: value for column, value in centered_loss.items() if value}, -math.inf, 0.5))
        # The tie-break only saves storage; the loss-optimal assignment is already a valid candidate. Accept the
        # tie-break result only if it passes an exact integer check, otherwise keep the loss-optimal assignment.
        # Avoid a third exact canonical MILP here: it can time out on the 196 decision units in Qwen3-0.6B.
        # The centered-loss row has coefficients up to ~1e14. With them, HiGHS presolve makes this step run into the
        # time limit or fail on the 196 decision units of Qwen3-0.6B, so solve it without presolve.
        try:
            storage_status, storage_values = _solve_milp(storage_objective, rows, timeout_seconds, presolve=False)
        except Exception as exc:
            storage_status, storage_values = f"solver error: {exc}", None
        tie_broken = (
            _read_assignment(decision_space, variables, storage_values) if storage_status == "Optimal" else None
        )
        if storage_status != "Optimal":
            rejection: str | None = f"HiGHS status {storage_status}"
        else:
            rejection = _tie_break_rejection(
                tie_broken,
                loss_optimal,
                loss_coefficients=loss_coefficients,
                records=records,
                no_good_solutions=no_good_solutions,
                diversity_unit_set=diversity_unit_set,
                min_diversity_differences=min_diversity_differences,
            )
        selected = tie_broken if rejection is None and tie_broken is not None else loss_optimal

        candidate = _make_candidate(
            selected,
            decision_space=decision_space,
            records=records,
            fixed_native_bits=fixed_native_bits,
            budget_param_count=accounting.param_count,
            rank=len(candidates) + 1,
        )
        if candidate.total_bits > budget_limit_bits + 1e-6:
            raise SearchError("HiGHS candidate failed exact post-solve budget verification.")
        if rejection is not None:
            # Candidates are re-ranked after the search, so identify the candidate by its id, not its solve order.
            logger.warning(
                f"Storage tie-break for candidate {candidate.candidate_id} was not used ({rejection}); keeping the "
                "loss-optimal assignment, which may use more storage than an equal-loss alternative."
            )
        candidates.append(candidate)
        no_good_solutions.append(tuple(selected.items()))

    ordered = sorted(candidates, key=_candidate_sort_key)
    ranked = tuple(replace(candidate, rank=index) for index, candidate in enumerate(ordered, start=1))
    complete = len(ranked) == strategy.search.num_candidates
    payload = CandidatesPayload(
        decision_space_id=decision_space.artifact_id,
        sensitivity_profile_id=profile.artifact_id,
        model_state_fingerprint=profile.payload.model_state_fingerprint,
        model_behavior_fingerprint=profile.payload.model_behavior_fingerprint,
        solver_name="scipy_highs",
        solver_version=f"scipy-{importlib.metadata.version('scipy')}",
        termination_reason=(
            SearchTerminationReason.REQUESTED_CANDIDATE_COUNT_REACHED
            if complete
            else SearchTerminationReason.SEARCH_SPACE_EXHAUSTED
        ),
        requested_candidates=strategy.search.num_candidates,
        budget_effective_bits=strategy.search.budget.value,
        budget_scope=accounting.scope,
        budget_param_count=accounting.param_count,
        budget_limit_bits=budget_limit_bits,
        total_quantizable_params=decision_space.payload.total_quantizable_params,
        minimum_feasible_bits=minimum_feasible_bits,
        fixed_native_bits=fixed_native_bits,
        diversity_unit_ids=diversity_unit_ids,
        min_diversity_differences=min_diversity_differences,
        candidates=ranked,
    )
    if not ranked:
        raise SearchError("HiGHS returned no candidates.")
    if any(not math.isfinite(candidate.predicted_loss) for candidate in ranked):
        raise SearchError("HiGHS returned a non-finite objective.")
    return Candidates.create(
        payload,
        decision_space=decision_space,
        sensitivity_profile=profile,
        strategy=strategy,
    )


class LinearProgrammingSearch(SearchAlgorithmImpl):
    """Fixed-budget one-hot ILP solved with SciPy's HiGHS, with pairwise high-impact Top-K diversity."""

    name: ClassVar[SearchAlgorithm] = SearchAlgorithm.LINEAR_PROGRAMMING

    def search(
        self,
        decision_space: DecisionSpace,
        profile: SensitivityProfile,
        strategy: MixedPrecisionStrategy,
    ) -> Candidates:
        return search_candidates(decision_space, profile, strategy)


__all__ = ["search_candidates"]
