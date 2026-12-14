#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from torch import nn

from quark.torch.quantization.config.template import LLMTemplate
from quark.torch.utils.llm.model_preparation import preprocess_for_quantization

from ._artifact import Artifact
from ._serialization import StrictSchema
from .accounting.budget import BudgetAccounting, resolve_budget_accounting
from .accounting.cost import WeightStorageCost, calculate_weight_storage
from .data import TokenDataset, validate_calibration_tokens
from .decision_space import DecisionSpace, DecisionUnit
from .deployment_backends import apply_deployment_constraints
from .errors import ArtifactCompatibilityError, InfeasibleBudgetError, SchemaValidationError
from .fingerprints import model_behavior_fingerprint, model_state_fingerprint, model_structure_fingerprint
from .mixed_precision_strategy import MixedPrecisionStrategy, SensitivityMethod
from .quantizable_modules import (
    OUTSIDE_QUANTIZABLE_SCOPE,
    ModuleStatus,
    QuantizableModule,
    enumerate_linear_modules,
)
from .sensitivity_methods import SENSITIVITY_METHODS, ProfileContext, UnitView


@dataclass(frozen=True, slots=True)
class SensitivityRecord(StrictSchema):
    """Method-neutral sensitivity of one ``(unit, scheme)`` pair.

    ``loss`` is the only value search reads: it must be finite, non-negative and additive across units.
    ``diagnostics`` holds method-specific values for inspection and is ignored by search.
    """

    unit_id: str
    scheme: str
    loss: float
    diagnostics: dict[str, float]
    cost: WeightStorageCost

    def __post_init__(self) -> None:
        if not self.unit_id or not self.scheme:
            raise SchemaValidationError("Sensitivity record unit_id and scheme must not be empty.")
        if not math.isfinite(self.loss) or self.loss < 0:
            raise SchemaValidationError("Sensitivity record loss must be finite and non-negative.")
        if any(not key for key in self.diagnostics):
            raise SchemaValidationError("Sensitivity record diagnostic names must not be empty.")
        if any(not math.isfinite(value) for value in self.diagnostics.values()):
            raise SchemaValidationError("Sensitivity record diagnostics must be finite.")


@dataclass(frozen=True, slots=True)
class FixedNativeCost(StrictSchema):
    storage_id: str
    module_names: tuple[str, ...]
    cost: WeightStorageCost

    def __post_init__(self) -> None:
        if not self.storage_id or not self.module_names:
            raise SchemaValidationError("Fixed-native storage and module names must not be empty.")
        if self.module_names != tuple(sorted(set(self.module_names))):
            raise SchemaValidationError("Fixed-native module names must be sorted and unique.")


@dataclass(frozen=True, slots=True)
class SensitivityProfilePayload(StrictSchema):
    decision_space_id: str
    model_state_fingerprint: str
    model_behavior_fingerprint: str
    method: SensitivityMethod
    method_version: int
    records: tuple[SensitivityRecord, ...]
    fixed_native_costs: tuple[FixedNativeCost, ...]
    total_quantizable_params: int

    def __post_init__(self) -> None:
        if (
            not self.decision_space_id.startswith("sha256:")
            or not self.model_state_fingerprint.startswith("sha256:")
            or not self.model_behavior_fingerprint.startswith("sha256:")
        ):
            raise SchemaValidationError("Profile input ids must be SHA-256 values.")
        if isinstance(self.method_version, bool) or self.method_version <= 0:
            raise SchemaValidationError("Sensitivity method_version must be a positive integer.")
        pairs = [(record.unit_id, record.scheme) for record in self.records]
        if len(pairs) != len(set(pairs)):
            raise SchemaValidationError("Sensitivity Profile contains duplicate unit-scheme records.")
        fixed_storage_ids = [item.storage_id for item in self.fixed_native_costs]
        if len(fixed_storage_ids) != len(set(fixed_storage_ids)):
            raise SchemaValidationError("Sensitivity Profile contains duplicate fixed-native storage costs.")
        if self.total_quantizable_params <= 0:
            raise SchemaValidationError("Profile total_quantizable_params must be positive.")


@dataclass(frozen=True, slots=True)
class SensitivityProfile:
    artifact: Artifact
    payload: SensitivityProfilePayload

    def __post_init__(self) -> None:
        self.validate_integrity()

    def validate_integrity(self) -> None:
        self.artifact.validate_integrity()
        if self.artifact.artifact_type != "sensitivity_profile" or self.artifact.payload != self.payload.to_dict():
            raise SchemaValidationError("Sensitivity Profile payload does not match its Artifact envelope.")

    @property
    def artifact_id(self) -> str:
        return self.artifact.artifact_id

    @classmethod
    def create(
        cls,
        payload: SensitivityProfilePayload,
        *,
        decision_space: DecisionSpace,
        strategy: MixedPrecisionStrategy,
        calibration_token_hash: str | None = None,
    ) -> SensitivityProfile:
        artifact = Artifact.create(
            "sensitivity_profile",
            payload.to_dict(),
            model_fingerprint=decision_space.model_fingerprint,
            inputs={
                "sensitivity_profile": strategy.sensitivity_profile,
                "model_state_fingerprint": payload.model_state_fingerprint,
                "model_behavior_fingerprint": payload.model_behavior_fingerprint,
                "calibration_token_hash": calibration_token_hash,
            },
            upstream={"decision_space": decision_space.artifact_id},
        )
        return cls(artifact=artifact, payload=payload)

    @classmethod
    def load(cls, path: str | Path) -> SensitivityProfile:
        artifact = Artifact.load(path, expected_type="sensitivity_profile")
        return cls(artifact=artifact, payload=SensitivityProfilePayload.from_dict(artifact.payload))

    def save(self, path: str | Path) -> None:
        self.validate_integrity()
        self.artifact.save(path)


def _fixed_native_costs(
    modules: tuple[QuantizableModule, ...],
    *,
    model_type: str,
) -> tuple[FixedNativeCost, ...]:
    grouped: dict[str, list[QuantizableModule]] = {}
    for module in modules:
        if module.status is ModuleStatus.SEARCHABLE or module.status in OUTSIDE_QUANTIZABLE_SCOPE:
            continue
        grouped.setdefault(module.storage_id, []).append(module)

    result: list[FixedNativeCost] = []
    for storage_id, members in sorted(grouped.items()):
        representative = members[0]
        result.append(
            FixedNativeCost(
                storage_id=storage_id,
                module_names=tuple(sorted(module.name for module in members)),
                cost=calculate_weight_storage(
                    representative.weight_shape,
                    representative.source_dtype,
                    "native",
                    model_type=model_type,
                ),
            )
        )
    return tuple(result)


def _aggregate_cost(costs: list[WeightStorageCost]) -> WeightStorageCost:
    weight_bits = sum(cost.weight_bits for cost in costs)
    metadata_bits = sum(cost.metadata_bits for cost in costs)
    num_params = sum(cost.num_params for cost in costs)
    total_bits = weight_bits + metadata_bits
    return WeightStorageCost(
        weight_bits=weight_bits,
        metadata_bits=metadata_bits,
        total_bits=total_bits,
        num_params=num_params,
        effective_bits=total_bits / num_params,
    )


def _unit_storage_cost(
    unit: DecisionUnit,
    modules_by_name: Mapping[str, QuantizableModule],
    scheme: str,
    *,
    model_type: str,
) -> WeightStorageCost:
    """Serialized storage of one Decision Unit, computed from module shapes only.

    A fused unit is stored as one concatenated weight, so its cost is that of the concatenated shape;
    otherwise (including routed-expert units) the members are costed separately and summed.
    """
    members = unit.members
    modules = [modules_by_name[member] for member in members]
    if unit.fused:
        if (
            len({module.weight_shape[1] for module in modules}) != 1
            or len({module.source_dtype for module in modules}) != 1
        ):
            raise SchemaValidationError(f"Fused Decision Unit members have incompatible weights: {members}.")
        fused_shape = (sum(module.weight_shape[0] for module in modules), modules[0].weight_shape[1])
        return calculate_weight_storage(fused_shape, modules[0].source_dtype, scheme, model_type=model_type)
    return _aggregate_cost(
        [
            calculate_weight_storage(module.weight_shape, module.source_dtype, scheme, model_type=model_type)
            for module in modules
        ]
    )


def _minimum_feasible_bits(
    decision_space: DecisionSpace,
    fixed_native_bits: int,
    unit_cost_bits: Callable[[DecisionUnit, str], int],
) -> int:
    """Storage of the cheapest assignment: fixed-native storage plus each unit's cheapest selectable scheme."""
    return fixed_native_bits + sum(
        min(unit_cost_bits(unit, scheme) for scheme in unit.selectable_schemes)
        for unit in decision_space.payload.decision_units
    )


def _check_minimum_bits(
    minimum_feasible_bits: int,
    accounting: BudgetAccounting,
    strategy: MixedPrecisionStrategy,
) -> float:
    """Return the budget in bits, or raise when it is below ``minimum_feasible_bits``."""
    total_params = accounting.param_count
    budget_limit_bits = strategy.search.budget.value * total_params
    if budget_limit_bits + 1e-6 < minimum_feasible_bits:
        raise InfeasibleBudgetError(
            f"Budget {strategy.search.budget.value:.6g} effective bits is infeasible; "
            f"minimum is {_reported_minimum(minimum_feasible_bits, total_params):.6g}."
        )
    return budget_limit_bits


def _reported_minimum(minimum_feasible_bits: int, total_params: int, significant_digits: int = 6) -> float:
    """Round the minimum effective bits up so that the reported value passes when used as the budget."""
    value = minimum_feasible_bits / total_params
    scale = 10 ** (significant_digits - 1 - math.floor(math.log10(value)))
    steps = math.ceil(value * scale)
    # value * scale can round down onto a digit boundary; step up until the reported budget is feasible.
    while steps / scale * total_params + 1e-6 < minimum_feasible_bits:
        steps += 1
    return steps / scale


def _check_budget_feasibility(decision_space: DecisionSpace, strategy: MixedPrecisionStrategy) -> None:
    """Reject a budget no assignment can meet, using Decision Space shapes only.

    Units are costed with the same helpers as the profile records, so the minimum equals the bound that
    ``search_candidates`` enforces.
    """
    payload = decision_space.payload
    accounting = resolve_budget_accounting(decision_space, strategy.search.budget.scope)
    modules_by_name = {module.name: module for module in payload.modules}
    fixed_native_bits = (
        sum(item.cost.total_bits for item in _fixed_native_costs(payload.modules, model_type=payload.model_type))
        if accounting.counts_fixed_native
        else 0
    )
    minimum_feasible_bits = _minimum_feasible_bits(
        decision_space,
        fixed_native_bits,
        lambda unit, scheme: (
            _unit_storage_cost(unit, modules_by_name, scheme, model_type=payload.model_type).total_bits
        ),
    )
    _check_minimum_bits(minimum_feasible_bits, accounting, strategy)


def _validate_profile_matrix(records: tuple[SensitivityRecord, ...], decision_space: DecisionSpace) -> None:
    expected = {
        (unit.unit_id, scheme) for unit in decision_space.payload.decision_units for scheme in unit.allowed_schemes
    }
    actual = {(record.unit_id, record.scheme) for record in records}
    if actual != expected:
        missing = sorted(expected - actual)
        unknown = sorted(actual - expected)
        raise SchemaValidationError(f"Incomplete sensitivity matrix; missing={missing}, unknown={unknown}.")


def build_sensitivity_profile(
    model: nn.Module,
    decision_space: DecisionSpace,
    strategy: MixedPrecisionStrategy,
    calibration_tokens: TokenDataset | None = None,
) -> SensitivityProfile:
    """Measure sensitivity and serialized weight cost for every unit-scheme pair.

    The sensitivity method is selected by ``strategy.sensitivity_profile.method``. ``calibration_tokens`` is
    required by methods that run the model on data and ignored by the others.
    """
    decision_space.validate_compatibility(strategy)
    method_cls = SENSITIVITY_METHODS[strategy.sensitivity_profile.method]
    if method_cls.requires_calibration:
        if calibration_tokens is None:
            raise SchemaValidationError(f"Sensitivity method {method_cls.name.value!r} requires calibration tokens.")
        validate_calibration_tokens(calibration_tokens, strategy)
    else:
        # Unused tokens must not become a profile input, or they would invalidate reuse for no reason.
        calibration_tokens = None
    # The budget is not a Decision Space input; reject an unreachable one before the costly profiling.
    _check_budget_feasibility(decision_space, strategy)
    preprocess_for_quantization(model)
    template = LLMTemplate.get(decision_space.payload.model_type)
    inventory = enumerate_linear_modules(
        model,
        template_excludes=tuple(template.exclude_layers_name),
        user_excludes=strategy.decision_space.exclude_patterns,
    )
    resolved_modules, _ = apply_deployment_constraints(
        inventory.modules,
        backend=strategy.deployment_backend.name.value,
    )
    current_fingerprint = model_structure_fingerprint(decision_space.payload.model_type, inventory.modules)
    if current_fingerprint != decision_space.model_fingerprint or resolved_modules != decision_space.payload.modules:
        raise ArtifactCompatibilityError("Model structure does not match Decision Space.")

    module_map = {
        name: module for name, module in model.named_modules(remove_duplicate=False) if isinstance(module, nn.Linear)
    }
    unit_views = tuple(
        UnitView(
            unit=unit,
            modules=tuple(module_map[member] for member in unit.members),
        )
        for unit in decision_space.payload.decision_units
    )
    method = method_cls(
        ProfileContext(
            model=model,
            model_type=decision_space.payload.model_type,
            total_quantizable_params=decision_space.payload.total_quantizable_params,
            calibration_tokens=calibration_tokens,
            units=unit_views,
            batch_size=strategy.sensitivity_profile.batch_size,
        )
    )
    records: list[SensitivityRecord] = []
    modules_by_name = {module.name: module for module in inventory.modules}
    for unit_view in unit_views:
        unit = unit_view.unit
        for scheme in unit.allowed_schemes:
            score = method.score(unit_view, scheme)
            cost = _unit_storage_cost(unit, modules_by_name, scheme, model_type=decision_space.payload.model_type)
            records.append(
                SensitivityRecord(
                    unit_id=unit.unit_id,
                    scheme=scheme,
                    loss=score.loss,
                    diagnostics=dict(score.diagnostics),
                    cost=cost,
                )
            )

    resolved_records = tuple(records)
    _validate_profile_matrix(resolved_records, decision_space)
    payload = SensitivityProfilePayload(
        decision_space_id=decision_space.artifact_id,
        model_state_fingerprint=model_state_fingerprint(model),
        model_behavior_fingerprint=model_behavior_fingerprint(model),
        method=method_cls.name,
        method_version=method_cls.version,
        records=resolved_records,
        fixed_native_costs=_fixed_native_costs(
            resolved_modules,
            model_type=decision_space.payload.model_type,
        ),
        total_quantizable_params=decision_space.payload.total_quantizable_params,
    )
    return SensitivityProfile.create(
        payload,
        decision_space=decision_space,
        strategy=strategy,
        calibration_token_hash=None if calibration_tokens is None else calibration_tokens.token_hash,
    )


__all__ = [
    "FixedNativeCost",
    "SensitivityProfile",
    "SensitivityProfilePayload",
    "SensitivityRecord",
    "build_sensitivity_profile",
]
