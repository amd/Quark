#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import importlib
import math
import os
import shutil
from dataclasses import replace
from types import ModuleType
from typing import Any, ClassVar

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


def _load_pulp() -> ModuleType:
    try:
        return importlib.import_module("pulp")
    except ImportError as exc:
        raise SolverUnavailableError("PuLP and CBC are required for mixed-precision search.") from exc


def _cbc_path() -> str | None:
    system_path = shutil.which("cbc")
    if system_path is not None:
        return system_path
    try:
        coin_api = importlib.import_module("pulp.apis.coin_api")
    except ImportError:
        return None
    bundled_path = getattr(coin_api, "pulp_cbc_path", None)
    if isinstance(bundled_path, str) and os.path.isfile(bundled_path) and os.access(bundled_path, os.X_OK):
        return bundled_path
    return None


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
    decision_space: DecisionSpace, variables: dict[tuple[str, str], Any], pulp: ModuleType
) -> dict[str, str] | None:
    """Return the solved scheme per unit, or None if any unit does not have exactly one selected scheme."""
    selected: dict[str, str] = {}
    for unit in decision_space.payload.decision_units:
        chosen = [
            scheme
            for scheme in unit.selectable_schemes
            if float(pulp.value(variables[(unit.unit_id, scheme)]) or 0.0) > 0.5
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

    pulp = _load_pulp()
    cbc_path = _cbc_path()
    if cbc_path is None:
        raise SolverUnavailableError("PuLP is installed but the CBC executable is unavailable.")
    solver = pulp.COIN_CMD(
        path=cbc_path,
        msg=False,
        timeLimit=timeout_seconds,
        # No `threads` option: CBC is serial by default, and passing it (even `threads=1`) makes
        # CBC 2.10.3 intermittently idle for 10 s of wall time on a solve that needs milliseconds.
        options=[f"randomSeed {strategy.seed}", f"randomCbcSeed {strategy.seed}"],
    )
    if not solver.available():
        raise SolverUnavailableError("PuLP is installed but the CBC executable is unavailable.")
    # The storage tie-break row `loss - optimal_loss <= 0.5` has coefficients up to ~1e13. CBC's MIP preprocessing
    # can derive an invalid cut from it and report a feasible problem Infeasible, so solve that step without it.
    tie_break_solver = pulp.COIN_CMD(
        path=cbc_path,
        msg=False,
        timeLimit=timeout_seconds,
        options=[f"randomSeed {strategy.seed}", f"randomCbcSeed {strategy.seed}", "preprocess off"],
    )

    loss_coefficients = {pair: round(record.loss * _LOSS_OBJECTIVE_SCALE) for pair, record in records.items()}
    candidates: list[Candidate] = []
    no_good_solutions: list[tuple[tuple[str, str], ...]] = []
    for _ in range(strategy.search.num_candidates):
        problem = pulp.LpProblem("quark_mixed_precision", pulp.LpMinimize)
        variables: dict[tuple[str, str], Any] = {}
        for unit_index, unit in enumerate(decision_space.payload.decision_units):
            unit_variables = []
            for scheme_index, scheme in enumerate(unit.selectable_schemes):
                variable = problem.add_variable(f"x_{unit_index}_{scheme_index}", lowBound=0, upBound=1, cat="Binary")
                variables[(unit.unit_id, scheme)] = variable
                unit_variables.append(variable)
            problem += pulp.lpSum(unit_variables) == 1

        loss_objective = pulp.lpSum(loss_coefficients[pair] * variable for pair, variable in variables.items())
        storage_objective = fixed_native_bits + pulp.lpSum(
            records[pair].cost.total_bits * variable for pair, variable in variables.items()
        )
        problem.setObjective(loss_objective)
        problem += storage_objective <= budget_limit_bits
        for solution in no_good_solutions:
            problem += pulp.lpSum(variables[pair] for pair in solution) <= len(solution) - 1
            diversity_pairs = [pair for pair in solution if pair[0] in diversity_unit_set]
            problem += (
                pulp.lpSum(variables[pair] for pair in diversity_pairs)
                <= len(diversity_pairs) - min_diversity_differences
            )

        try:
            problem.solve(solver)
        except Exception as exc:
            raise SearchError(f"CBC failed: {exc}") from exc
        status = str(pulp.LpStatus.get(problem.status, problem.status))
        if status == "Infeasible":
            if not candidates:
                raise InfeasibleBudgetError("CBC found no assignment satisfying the requested budget.")
            break
        if status != "Optimal":
            raise SearchError(f"CBC did not finish optimally: {status}.")

        loss_optimal = _read_assignment(decision_space, variables, pulp)
        if loss_optimal is None:
            raise SearchError("CBC returned an invalid one-hot assignment.")
        unit_loss_offsets = {unit_id: loss_coefficients[(unit_id, scheme)] for unit_id, scheme in loss_optimal.items()}
        # One-hot constraints make this exactly loss - optimal_loss. Centering keeps
        # the bound at 0.5, avoiding MPS rounding of a large integer optimum.
        centered_loss = loss_objective - pulp.lpSum(
            unit_loss_offsets[pair[0]] * variable for pair, variable in variables.items()
        )
        problem += centered_loss <= 0.5, f"lex_loss_{len(candidates)}"
        problem.setObjective(storage_objective)
        # The tie-break only saves storage; the loss-optimal assignment is already a valid candidate. Accept the
        # tie-break result only if it passes an exact integer check, otherwise keep the loss-optimal assignment.
        # A fixed seed makes the result reproducible. Avoid a third exact canonical MILP here: it can time out on
        # the 196 decision units in Qwen3-0.6B.
        try:
            problem.solve(tie_break_solver)
            storage_status = str(pulp.LpStatus.get(problem.status, problem.status))
        except Exception as exc:
            storage_status = f"solver error: {exc}"
        tie_broken = _read_assignment(decision_space, variables, pulp) if storage_status == "Optimal" else None
        if storage_status != "Optimal":
            rejection: str | None = f"CBC status {storage_status}"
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
            raise SearchError("CBC candidate failed exact post-solve budget verification.")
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
        solver_name="pulp_cbc",
        solver_version=f"pulp-{getattr(pulp, '__version__', 'unknown')}",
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
        raise SearchError("CBC returned no candidates.")
    if any(not math.isfinite(candidate.predicted_loss) for candidate in ranked):
        raise SearchError("CBC returned a non-finite objective.")
    return Candidates.create(
        payload,
        decision_space=decision_space,
        sensitivity_profile=profile,
        strategy=strategy,
    )


class LinearProgrammingSearch(SearchAlgorithmImpl):
    """Fixed-budget one-hot ILP solved with PuLP/CBC, with pairwise high-impact Top-K diversity."""

    name: ClassVar[SearchAlgorithm] = SearchAlgorithm.LINEAR_PROGRAMMING

    def search(
        self,
        decision_space: DecisionSpace,
        profile: SensitivityProfile,
        strategy: MixedPrecisionStrategy,
    ) -> Candidates:
        return search_candidates(decision_space, profile, strategy)


__all__ = ["search_candidates"]
