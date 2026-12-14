#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from torch import nn

from quark.common.utils.log import ScreenLogger
from quark.torch.quantization.config.template import LLMTemplate
from quark.torch.utils.llm.model_preparation import preprocess_for_quantization

from ._artifact import Artifact
from ._serialization import StrictSchema
from .accounting.cost import supports_weight_shape
from .deployment_backends import DEPLOYMENT_BACKENDS, apply_deployment_constraints
from .errors import ArtifactCompatibilityError, SchemaValidationError
from .fingerprints import model_structure_fingerprint
from .hardware_capability import get_scheme_config, get_supported_schemes
from .mixed_precision_strategy import MixedPrecisionStrategy, ModuleSearchSpaceConfig
from .quantizable_modules import (
    OUTSIDE_QUANTIZABLE_SCOPE,
    ModuleStatus,
    QuantizableModule,
    enumerate_linear_modules,
)

logger = ScreenLogger(__name__)


@dataclass(frozen=True, slots=True)
class DecisionUnit(StrictSchema):
    unit_id: str
    members: tuple[str, ...]
    # Schemes the unit is profiled and costed with; native is always first, as the reference.
    allowed_schemes: tuple[str, ...]
    # True when the deployment backend serves the members as one concatenated weight with shared scales.
    # False for single-member units and for routed-expert units, whose members share only the scheme.
    fused: bool
    # False when a module_search_spaces rule forbids native: it is still profiled, but search cannot select it.
    allow_no_quant: bool = True

    def __post_init__(self) -> None:
        if not self.unit_id or not self.members:
            raise SchemaValidationError("Decision unit identity and members must not be empty.")
        if self.fused and len(self.members) < 2:
            raise SchemaValidationError("A fused decision unit must have at least two members.")
        if self.members != tuple(sorted(set(self.members))):
            raise SchemaValidationError("Decision unit members must be sorted and unique.")
        if not self.allowed_schemes or self.allowed_schemes[0] != "native":
            raise SchemaValidationError("Every decision unit must include native as its first scheme.")
        if not self.allow_no_quant and len(self.allowed_schemes) < 2:
            raise SchemaValidationError(
                f"Decision unit {self.unit_id!r} forbids native but has no other scheme to select."
            )

    @property
    def routed_experts(self) -> bool:
        """True for the routed experts of one MoE layer: several members that share only the scheme."""
        return not self.fused and len(self.members) > 1

    @property
    def selectable_schemes(self) -> tuple[str, ...]:
        """Schemes search may assign: ``allowed_schemes`` without native when ``allow_no_quant`` is false."""
        return self.allowed_schemes if self.allow_no_quant else self.allowed_schemes[1:]

    def to_dict(self) -> dict[str, object]:
        # Leave out the default, so a Decision Space built without module_search_spaces is unchanged.
        data = StrictSchema.to_dict(self)
        if self.allow_no_quant:
            del data["allow_no_quant"]
        return data


@dataclass(frozen=True, slots=True)
class ModuleSearchSpaceRecord(StrictSchema):
    """One ``module_search_spaces`` rule as the Decision Space applied it: its patterns, its candidate schemes
    resolved (hardware order, native first), whether native is selectable, and the units it decides."""

    module_name_patterns: tuple[str, ...]
    quantization_formats: tuple[str, ...]
    allow_no_quant: bool
    unit_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.module_name_patterns or not self.unit_ids:
            raise SchemaValidationError("A module_search_spaces record needs patterns and at least one unit.")
        if not self.quantization_formats or self.quantization_formats[0] != "native":
            raise SchemaValidationError("A module_search_spaces record must list native as its first scheme.")
        if self.unit_ids != tuple(sorted(set(self.unit_ids))):
            raise SchemaValidationError("A module_search_spaces record's unit ids must be sorted and unique.")


@dataclass(frozen=True, slots=True)
class DecisionSpacePayload(StrictSchema):
    model_type: str
    deployment_backend: str
    device_type: str
    modules: tuple[QuantizableModule, ...]
    decision_units: tuple[DecisionUnit, ...]
    supported_schemes: tuple[str, ...]
    template_excludes: tuple[str, ...]
    matched_user_patterns: dict[str, tuple[str, ...]]
    total_quantizable_params: int
    # The rules of decision_space.module_search_spaces, in Strategy order; None when there are none.
    module_search_spaces: tuple[ModuleSearchSpaceRecord, ...] | None = None

    def __post_init__(self) -> None:
        if not self.model_type or not self.device_type:
            raise SchemaValidationError("Decision Space model type and device type must not be empty.")
        if self.deployment_backend not in {backend.value for backend in DEPLOYMENT_BACKENDS}:
            raise SchemaValidationError(f"Unsupported Decision Space deployment backend: {self.deployment_backend!r}.")
        names = [module.name for module in self.modules]
        if names != sorted(set(names)):
            raise SchemaValidationError("Decision Space module names must be sorted and unique.")
        unit_ids = [unit.unit_id for unit in self.decision_units]
        if unit_ids != sorted(set(unit_ids)):
            raise SchemaValidationError("Decision unit ids must be sorted and unique.")
        searchable = {module.name for module in self.modules if module.status is ModuleStatus.SEARCHABLE}
        unit_members = {member for unit in self.decision_units for member in unit.members}
        if searchable != unit_members:
            raise SchemaValidationError("Every searchable module must belong to exactly one decision unit.")
        if len(unit_members) != sum(len(unit.members) for unit in self.decision_units):
            raise SchemaValidationError("A module belongs to more than one decision unit.")
        if any(
            unit.allowed_schemes != tuple(scheme for scheme in self.supported_schemes if scheme in unit.allowed_schemes)
            for unit in self.decision_units
        ):
            raise SchemaValidationError("Decision unit schemes must be an ordered subset of the supported schemes.")
        counted_storage: set[str] = set()
        expected_params = 0
        for module in self.modules:
            if module.status in OUTSIDE_QUANTIZABLE_SCOPE or module.storage_id in counted_storage:
                continue
            counted_storage.add(module.storage_id)
            expected_params += module.num_params
        if self.total_quantizable_params != expected_params or expected_params <= 0:
            raise SchemaValidationError("Decision Space total_quantizable_params does not match its module inventory.")
        if self.module_search_spaces is not None:
            self._validate_search_spaces(self.module_search_spaces)

    def _validate_search_spaces(self, records: tuple[ModuleSearchSpaceRecord, ...]) -> None:
        if not records:
            raise SchemaValidationError("Decision Space module_search_spaces must be omitted rather than empty.")
        units = {unit.unit_id: unit for unit in self.decision_units}
        claimed = [unit_id for record in records for unit_id in record.unit_ids]
        if len(claimed) != len(set(claimed)) or not set(claimed) <= set(units):
            raise SchemaValidationError("module_search_spaces records must decide distinct, existing units.")
        for record in records:
            if record.quantization_formats != tuple(
                scheme for scheme in self.supported_schemes if scheme in record.quantization_formats
            ):
                raise SchemaValidationError("A module_search_spaces record's schemes must be supported, in order.")
            for unit_id in record.unit_ids:
                unit = units[unit_id]
                if unit.allow_no_quant != record.allow_no_quant or not set(unit.allowed_schemes) <= set(
                    record.quantization_formats
                ):
                    raise SchemaValidationError(
                        f"Decision unit {unit_id!r} does not follow its module_search_spaces rule."
                    )
        if any(not unit.allow_no_quant for unit_id, unit in units.items() if unit_id not in set(claimed)):
            raise SchemaValidationError("Only a unit a module_search_spaces rule decides can forbid native.")

    def to_dict(self) -> dict[str, object]:
        # Leave out the absent rules, so a Decision Space built without module_search_spaces is unchanged.
        data = StrictSchema.to_dict(self)
        if self.module_search_spaces is None:
            del data["module_search_spaces"]
        return data


@dataclass(frozen=True, slots=True)
class DecisionSpace:
    artifact: Artifact
    payload: DecisionSpacePayload

    def __post_init__(self) -> None:
        self.validate_integrity()

    def validate_integrity(self) -> None:
        self.artifact.validate_integrity()
        if self.artifact.artifact_type != "decision_space" or self.artifact.payload != self.payload.to_dict():
            raise SchemaValidationError("Decision Space payload does not match its Artifact envelope.")

    @property
    def artifact_id(self) -> str:
        return self.artifact.artifact_id

    @property
    def model_fingerprint(self) -> str:
        assert self.artifact.model_fingerprint is not None
        return self.artifact.model_fingerprint

    @classmethod
    def create(
        cls,
        payload: DecisionSpacePayload,
        *,
        model_fingerprint: str,
        strategy: MixedPrecisionStrategy,
    ) -> DecisionSpace:
        artifact = Artifact.create(
            "decision_space",
            payload.to_dict(),
            model_fingerprint=model_fingerprint,
            inputs=_strategy_inputs(strategy, payload.model_type),
        )
        return cls(artifact=artifact, payload=payload)

    @classmethod
    def load(cls, path: str | Path) -> DecisionSpace:
        artifact = Artifact.load(path, expected_type="decision_space")
        return cls(artifact=artifact, payload=DecisionSpacePayload.from_dict(artifact.payload))

    def save(self, path: str | Path) -> None:
        self.validate_integrity()
        self.artifact.save(path)

    def validate_compatibility(self, strategy: MixedPrecisionStrategy) -> None:
        self.validate_integrity()
        try:
            self.artifact.validate_compatibility(
                model_fingerprint=self.artifact.model_fingerprint,
                inputs=_strategy_inputs(strategy, self.payload.model_type),
                upstream={},
            )
        except ArtifactCompatibilityError as exc:
            hint = self._candidate_change(strategy)
            if hint is None:
                raise
            raise ArtifactCompatibilityError(
                f"{exc} {hint} Regenerate the Decision Space and every artifact built from it."
            ) from exc

    def _candidate_change(self, strategy: MixedPrecisionStrategy) -> str | None:
        """Say how the Strategy's candidate schemes differ from the ones this Decision Space was built with, or
        None when they do not (another input changed)."""
        resolved = _resolve_all(strategy, self.payload.model_type)
        built = self.payload.module_search_spaces
        rules = strategy.decision_space.module_search_spaces
        if built is None and rules is None:
            if self.payload.supported_schemes == resolved.global_schemes:
                return None
            return (
                f"The candidate schemes changed: this Decision Space was built with "
                f"({', '.join(self.payload.supported_schemes)}), but the Strategy now resolves to "
                f"({', '.join(resolved.global_schemes)})."
            )
        if built is None:
            assert rules is not None
            return f"The Strategy now has {len(rules)} module_search_spaces rule(s); this Decision Space was built without."
        if rules is None:
            return f"The Strategy no longer has module_search_spaces; this Decision Space was built with {len(built)}."
        if [record.module_name_patterns for record in built] != [rule.module_name_patterns for rule in rules]:
            return (
                f"The module_search_spaces rules changed: this Decision Space was built with "
                f"{[list(record.module_name_patterns) for record in built]}, but the Strategy now has "
                f"{[list(rule.module_name_patterns) for rule in rules]}."
            )
        changes = []
        for index, (record, rule, schemes) in enumerate(zip(built, rules, resolved.rule_schemes, strict=True)):
            name = f"module_search_spaces[{index}] {list(rule.module_name_patterns)}"
            if record.quantization_formats != schemes:
                changes.append(
                    f"{name} changed its schemes from ({', '.join(record.quantization_formats)}) to "
                    f"({', '.join(schemes)})."
                )
            if record.allow_no_quant != rule.allow_no_quant:
                changes.append(f"{name} changed allow_no_quant from {record.allow_no_quant} to {rule.allow_no_quant}.")
        return " ".join(changes) or None


@dataclass(frozen=True, slots=True)
class _ResolvedSchemes:
    """The candidate sets of one Strategy and model type, each in hardware order with native first."""

    global_schemes: tuple[str, ...]
    rule_schemes: tuple[tuple[str, ...], ...]
    supported: tuple[str, ...]

    @property
    def union(self) -> tuple[str, ...]:
        return self.in_hardware_order(set(self.global_schemes).union(*self.rule_schemes))

    def in_hardware_order(self, schemes: set[str]) -> tuple[str, ...]:
        return tuple(scheme for scheme in self.supported if scheme in schemes)


def _resolve_all(strategy: MixedPrecisionStrategy, model_type: str) -> _ResolvedSchemes:
    supported = get_supported_schemes(strategy.hardware.target, model_type)
    config = strategy.decision_space
    return _ResolvedSchemes(
        global_schemes=_select_schemes(supported, config.quantization_formats),
        rule_schemes=tuple(
            _select_schemes(supported, space.quantization_formats) for space in config.module_search_spaces or ()
        ),
        supported=supported,
    )


def _strategy_inputs(strategy: MixedPrecisionStrategy, model_type: str) -> dict[str, object]:
    resolved = _resolve_all(strategy, model_type)
    # Fingerprint the resolved candidate sets, so order, an explicit native, or listing every default scheme
    # does not matter, while a change of the default set does invalidate the Decision Space.
    decision_space = {**strategy.decision_space.to_dict(), "quantization_formats": resolved.global_schemes}
    spaces = strategy.decision_space.module_search_spaces
    if spaces is None:
        # Absent rules leave the fingerprint of a Decision Space built before they existed unchanged.
        del decision_space["module_search_spaces"]
    else:
        decision_space["module_search_spaces"] = [
            {**space.to_dict(), "quantization_formats": schemes}
            for space, schemes in zip(spaces, resolved.rule_schemes, strict=True)
        ]
    return {
        "hardware": strategy.hardware,
        "deployment_backend": strategy.deployment_backend,
        "decision_space": decision_space,
        "granularity": strategy.search.granularity,
    }


def _model_type(model: nn.Module) -> str:
    config = getattr(model, "config", None)
    model_type = getattr(config, "model_type", None)
    if not isinstance(model_type, str):
        raise SchemaValidationError("The model must expose config.model_type.")
    return model_type


def _total_quantizable_params(modules: tuple[QuantizableModule, ...]) -> int:
    counted_storage: set[str] = set()
    total = 0
    for module in modules:
        if module.status in OUTSIDE_QUANTIZABLE_SCOPE or module.storage_id in counted_storage:
            continue
        counted_storage.add(module.storage_id)
        total += module.num_params
    return total


def _select_schemes(supported: tuple[str, ...], requested: tuple[str, ...] | None) -> tuple[str, ...]:
    """Keep the requested schemes in the hardware order; native is always a candidate.

    The Strategy already rejected unsupported schemes when it was loaded.
    """
    if requested is None:
        return supported
    return tuple(scheme for scheme in supported if scheme == "native" or scheme in requested)


def linear_weight_device_type(model: nn.Module) -> str:
    """Return the one device type (``cuda`` or ``cpu``) that holds every Linear weight.

    Only the type is pinned: a model sharded over several GPUs is still one placement, so artifacts stay valid
    when the number of visible GPUs changes. Mixing types (GPU + CPU, or offloaded ``meta`` weights) is rejected.
    """
    device_types = {
        module.weight.device.type
        for _, module in model.named_modules(remove_duplicate=False)
        if isinstance(module, nn.Linear)
    }
    if len(device_types) != 1:
        raise SchemaValidationError(f"MVP requires all Linear weights on one device type, got {sorted(device_types)}.")
    return next(iter(device_types))


def _offered_schemes(
    resolved: _ResolvedSchemes,
    spaces: tuple[ModuleSearchSpaceConfig, ...],
    search_space_index: Mapping[str, int],
    modules_by_name: Mapping[str, QuantizableModule],
    units: list[DecisionUnit],
) -> tuple[str, ...]:
    """Check every rule decides a unit and offers it a scheme, log the candidate sets, return ``supported_schemes``.

    Without rules this is the global set, as before rules existed. With rules it is the union of the sets some
    unit takes, so a global set that no unit uses (every unmatched module excluded) is not reported as searched.
    """
    if not spaces:
        logger.info(
            f"Decision Space candidate schemes: {', '.join(resolved.global_schemes)} "
            "(native, i.e. unquantized, is always a candidate)."
        )
        return resolved.global_schemes

    unit_rules = [search_space_index.get(unit.members[0]) for unit in units]
    for index, space in enumerate(spaces):
        matched = [name for name, rule in search_space_index.items() if rule == index]
        fixed = sorted(name for name in matched if modules_by_name[name].status is not ModuleStatus.SEARCHABLE)
        statuses = Counter(modules_by_name[name].status.value for name in fixed)
        if index in unit_rules:
            if fixed:
                # Exclusions win over rules, which is how a rule is narrowed; say so, in case it was not meant.
                logger.warning(
                    f"module_search_spaces[{index}] {list(space.module_name_patterns)} also matches {len(fixed)} "
                    f"module(s) that are excluded or forced native, which stay native and ignore the rule "
                    f"({dict(sorted(statuses.items()))}; first 5: {fixed[:5]})."
                )
            continue
        raise SchemaValidationError(
            f"module_search_spaces[{index}] {list(space.module_name_patterns)} decides no Decision Unit: the "
            f"{len(matched)} module(s) it matches are all excluded or forced native ({dict(sorted(statuses.items()))}). "
            "Exclusions win over rules; remove the rule or the exclusion."
        )
    for index, (space, rule_schemes) in enumerate(zip(spaces, resolved.rule_schemes, strict=True)):
        rule_units = [unit for unit, rule in zip(units, unit_rules, strict=True) if rule == index]
        # A scheme a unit's weight shapes cannot export is not offered to it (supports_weight_shape).
        dropped = Counter(
            scheme for unit in rule_units for scheme in rule_schemes if scheme not in unit.allowed_schemes
        )
        if all(unit.allowed_schemes == ("native",) for unit in rule_units):
            raise SchemaValidationError(
                f"module_search_spaces[{index}] {list(space.module_name_patterns)} offers none of its schemes "
                f"{list(rule_schemes[1:])} to any of its {len(rule_units)} Decision Unit(s): their weight shapes "
                "cannot be exported with them (for example, an MX scheme needs input dimensions divisible by its "
                "block size), so the rule would search nothing. Choose schemes the shapes support."
            )
        if dropped:
            shown = ", ".join(f"{scheme} to {count} unit(s)" for scheme, count in sorted(dropped.items()))
            logger.warning(
                f"module_search_spaces[{index}] {list(space.module_name_patterns)} cannot offer some of its schemes "
                f"to its {len(rule_units)} Decision Unit(s), whose weight shapes cannot be exported with them; "
                f"not offered: {shown}."
            )
    used = [resolved.rule_schemes[rule] if rule is not None else resolved.global_schemes for rule in unit_rules]
    if None in unit_rules:
        logger.info(
            f"Decision Space candidate schemes of modules no rule matches: {', '.join(resolved.global_schemes)} "
            "(native, i.e. unquantized, is always a candidate)."
        )
    for index, (space, rule_schemes) in enumerate(zip(spaces, resolved.rule_schemes, strict=True)):
        logger.info(
            f"module_search_spaces[{index}] {list(space.module_name_patterns)}: {', '.join(rule_schemes)}"
            f"{'' if space.allow_no_quant else ' (native not selectable)'}; "
            f"{unit_rules.count(index)} Decision Unit(s)."
        )
    return resolved.in_hardware_order(set().union(*used))


def build_decision_space(model: nn.Module, strategy: MixedPrecisionStrategy) -> DecisionSpace:
    """Build a Decision Space using deployment constraints only."""
    model_type = _model_type(model)
    resolved = _resolve_all(strategy, model_type)
    spaces = strategy.decision_space.module_search_spaces or ()

    preprocess_for_quantization(model)
    template = LLMTemplate.get(model_type)
    template_excludes = tuple(template.exclude_layers_name)
    inventory = enumerate_linear_modules(
        model,
        template_excludes=template_excludes,
        user_excludes=strategy.decision_space.exclude_patterns,
        search_space_patterns=tuple(space.module_name_patterns for space in spaces),
    )
    modules, deployment_groups = apply_deployment_constraints(
        inventory.modules,
        backend=strategy.deployment_backend.name.value,
        search_space_index=inventory.search_space_index,
    )

    device_type = linear_weight_device_type(model)

    # A unit only offers schemes that Quark can export and reload for every member's weight shape.
    scheme_configs = {scheme: get_scheme_config(model_type, scheme) for scheme in resolved.union}
    modules_by_name = {module.name: module for module in modules}
    units = []
    for group in deployment_groups:
        if any(modules_by_name[member].status is not ModuleStatus.SEARCHABLE for member in group.members):
            continue
        # apply_deployment_constraints made every member of a group share one rule, or none.
        rule = inventory.search_space_index.get(group.members[0])
        candidates = resolved.global_schemes if rule is None else resolved.rule_schemes[rule]
        allow_no_quant = rule is None or spaces[rule].allow_no_quant
        allowed = tuple(
            scheme
            for scheme in candidates
            if all(
                supports_weight_shape(modules_by_name[member].weight_shape, scheme_configs[scheme])
                for member in group.members
            )
        )
        if not allow_no_quant and allowed == ("native",):
            raise SchemaValidationError(
                f"Decision unit {group.unit_id!r} matches module_search_spaces[{rule}], which forbids native, but "
                f"none of its schemes {list(candidates[1:])} supports the unit's weight shapes. Allow native or add "
                "a scheme the shapes support."
            )
        units.append(
            DecisionUnit(
                unit_id=group.unit_id,
                members=group.members,
                allowed_schemes=allowed,
                fused=group.fused,
                allow_no_quant=allow_no_quant,
            )
        )
    schemes = _offered_schemes(resolved, spaces, inventory.search_space_index, modules_by_name, units)
    records = tuple(
        ModuleSearchSpaceRecord(
            module_name_patterns=space.module_name_patterns,
            quantization_formats=rule_schemes,
            allow_no_quant=space.allow_no_quant,
            unit_ids=tuple(
                sorted(unit.unit_id for unit in units if inventory.search_space_index.get(unit.members[0]) == index)
            ),
        )
        for index, (space, rule_schemes) in enumerate(zip(spaces, resolved.rule_schemes, strict=True))
    )
    payload = DecisionSpacePayload(
        model_type=model_type,
        deployment_backend=strategy.deployment_backend.name.value,
        device_type=device_type,
        modules=modules,
        decision_units=tuple(units),
        supported_schemes=schemes,
        template_excludes=template_excludes,
        matched_user_patterns=inventory.matched_user_patterns,
        total_quantizable_params=_total_quantizable_params(modules),
        module_search_spaces=records or None,
    )
    return DecisionSpace.create(
        payload,
        model_fingerprint=model_structure_fingerprint(model_type, modules),
        strategy=strategy,
    )


__all__ = [
    "DecisionSpace",
    "DecisionSpacePayload",
    "DecisionUnit",
    "ModuleSearchSpaceRecord",
    "build_decision_space",
    "linear_weight_device_type",
]
