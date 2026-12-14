#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#

from __future__ import annotations

import copy
import glob
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from torch import nn

from quark.torch.quantization.config.config import QConfig, QLayerConfig, QTensorConfig
from quark.torch.quantization.model_transformation import setup_config_per_layer
from quark.torch.quantization.utils import MOE_EXPERT_INPUT_QUANTIZER_PATTERN
from quark.torch.utils.llm.model_preparation import preprocess_for_quantization

from ._serialization import StrictSchema, sha256_json
from .candidates import Candidate, validate_assignment
from .decision_space import DecisionSpace, linear_weight_device_type
from .deployment_backends import apply_deployment_constraints
from .errors import SchemaValidationError
from .hardware_capability import get_scheme_config, static_input_spec
from .quantizable_modules import SOURCE_DTYPE_NAMES, enumerate_linear_modules


@dataclass(frozen=True, slots=True)
class QConfigAudit(StrictSchema):
    assignment_hash: str
    qconfig_hash: str
    resolved_quantized: tuple[str, ...]
    resolved_native: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.assignment_hash.startswith("sha256:") or not self.qconfig_hash.startswith("sha256:"):
            raise SchemaValidationError("QConfig audit hashes must be SHA-256 values.")


def build_qconfig(
    decision_space: DecisionSpace,
    candidate: Candidate,
    *,
    sync_moe_expert_input_amax: bool,
) -> QConfig:
    """Compile an exact module assignment into a Quark QConfig.

    ``sync_moe_expert_input_amax`` (``strategy.calibration.sync_moe_expert_input_amax``) gives the routed experts of one MoE layer one static input scale per projection
    (the max over the calibrated experts), which is what vLLM's FusedMoE deploys. Without it every expert keeps a
    scale calibrated on only the tokens routed to it; those scales are too small and clip activations, so the HF
    evaluator overstates the error of static-activation schemes (``fp8``, ``mxfp4_fp8``). Quark only syncs
    ``<...>.mlp.experts.<i>.<proj>`` input quantizers, so models without routed experts are unchanged.
    """
    decision_space.validate_integrity()
    validate_assignment(decision_space, candidate)
    assignment = {entry.module_name: entry.scheme for entry in candidate.assignment}
    layer_quant_config = {
        module_name: get_scheme_config(decision_space.payload.model_type, scheme)
        for module_name, scheme in sorted(assignment.items())
        if scheme != "native"
    }
    excludes = sorted(module_name for module_name, scheme in assignment.items() if scheme == "native")
    return QConfig(
        global_quant_config=QLayerConfig(),
        layer_quant_config=layer_quant_config,
        layer_type_quant_config={},
        exclude=excludes,
        kv_cache_quant_config={},
        kv_cache_group=[],
        shared_scale_groups=[],
        sync_moe_expert_input_amax=sync_moe_expert_input_amax,
    )


# Quark's ``QConfig.to_dict`` / ``from_dict`` do not serialize ``sync_moe_expert_input_amax``. The planner adds it to
# its own ``qconfig.json`` and QConfig hash, written only when set, so a QConfig without it serializes as Quark's does.
_SYNC_MOE_EXPERT_INPUT_AMAX = "sync_moe_expert_input_amax"


def qconfig_to_dict(qconfig: QConfig) -> dict[str, Any]:
    """``QConfig.to_dict`` plus ``sync_moe_expert_input_amax`` when it is set; what the planner writes to
    ``qconfig.json``. :func:`qconfig_from_dict` reads it back."""
    value = qconfig.to_dict()
    if qconfig.sync_moe_expert_input_amax:
        value[_SYNC_MOE_EXPERT_INPUT_AMAX] = True
    return value


def qconfig_from_dict(value: Mapping[str, Any]) -> QConfig:
    """The QConfig of a planner ``qconfig.json`` (:func:`qconfig_to_dict`), ``sync_moe_expert_input_amax`` included.

    Raises:
        SchemaValidationError: when ``sync_moe_expert_input_amax`` is not a boolean.
    """
    data = dict(value)
    sync = data.pop(_SYNC_MOE_EXPERT_INPUT_AMAX, False)
    if not isinstance(sync, bool):
        raise SchemaValidationError(f"QConfig {_SYNC_MOE_EXPERT_INPUT_AMAX} must be a boolean, got {sync!r}.")
    qconfig = QConfig.from_dict(data)
    qconfig.sync_moe_expert_input_amax = sync
    return qconfig


def qconfig_semantic_dict(qconfig: QConfig) -> dict[str, object]:
    value = qconfig_to_dict(qconfig)
    excludes = set(value["exclude"])
    value["exclude"] = sorted(
        pattern for pattern in excludes if not (pattern.endswith(".*") and pattern[:-2] in excludes)
    )
    return value


def qconfig_semantic_hash(qconfig: QConfig) -> str:
    return sha256_json(qconfig_semantic_dict(qconfig))


def _validate_model_binding(model: nn.Module, decision_space: DecisionSpace) -> dict[str, nn.Module]:
    preprocess_for_quantization(model)
    named_modules = dict(model.named_modules(remove_duplicate=False))
    device_type = linear_weight_device_type(model)
    if device_type != decision_space.payload.device_type:
        raise SchemaValidationError(
            f"Model device placement changed; expected {decision_space.payload.device_type!r}, got {device_type!r}."
        )
    inventory = enumerate_linear_modules(
        model,
        template_excludes=decision_space.payload.template_excludes,
        user_excludes=tuple(decision_space.payload.matched_user_patterns),
    )
    resolved_modules, _ = apply_deployment_constraints(
        inventory.modules,
        backend=decision_space.payload.deployment_backend,
    )
    if resolved_modules != decision_space.payload.modules:
        raise SchemaValidationError("Model module topology or storage aliases changed from Decision Space.")
    linear_names = {name for name, module in named_modules.items() if isinstance(module, nn.Linear)}
    expected_names = {module.name for module in decision_space.payload.modules}
    if linear_names != expected_names:
        raise SchemaValidationError(
            f"Model Linear inventory changed; missing={sorted(expected_names - linear_names)}, "
            f"unknown={sorted(linear_names - expected_names)}."
        )
    for module_info in decision_space.payload.modules:
        module = named_modules[module_info.name]
        assert isinstance(module, nn.Linear)
        dtype_name = SOURCE_DTYPE_NAMES.get(module.weight.dtype)
        if tuple(module.weight.shape) != module_info.weight_shape or dtype_name != module_info.source_dtype:
            raise SchemaValidationError(f"Model binding changed for {module_info.name!r}.")
    return named_modules


def _routed_experts_with_static_input(
    decision_space: DecisionSpace, candidate: Candidate
) -> tuple[tuple[str, str, QTensorConfig], ...]:
    """Return ``(member, scheme, input spec)`` of every routed expert the candidate gives a static input scale.

    Routed experts are the members of a ``DecisionUnit.routed_experts`` unit (one MoE layer with ``vllm``).
    """
    assignment = {entry.module_name: entry.scheme for entry in candidate.assignment}
    found: list[tuple[str, str, QTensorConfig]] = []
    for unit in decision_space.payload.decision_units:
        if not unit.routed_experts:
            continue
        for member in unit.members:
            scheme = assignment[member]
            if scheme == "native":
                continue
            input_spec = static_input_spec(get_scheme_config(decision_space.payload.model_type, scheme))
            if input_spec is not None:
                found.append((member, scheme, input_spec))
    return tuple(found)


def _validate_expert_input_sync(decision_space: DecisionSpace, candidate: Candidate) -> None:
    """Prove that Quark's input-amax sync covers every routed expert with a static input scale.

    Quark syncs only input quantizers named like ``MOE_EXPERT_INPUT_QUANTIZER_PATTERN`` and skips asymmetric
    ones without an error. Either case would leave per-expert scales that vLLM's FusedMoE does not deploy.
    """
    for member, scheme, input_spec in _routed_experts_with_static_input(decision_space, candidate):
        if MOE_EXPERT_INPUT_QUANTIZER_PATTERN.match(f"{member}._input_quantizer") is None:
            raise SchemaValidationError(
                f"Routed expert {member!r} uses static input scheme {scheme!r}, but Quark's MoE input-amax "
                "sync does not match its name, so its experts would keep separate input scales."
            )
        if input_spec.symmetric is False:
            raise SchemaValidationError(
                f"Routed expert {member!r} uses asymmetric static input scheme {scheme!r}, which Quark's MoE "
                "input-amax sync skips."
            )


def audit_qconfig(
    model: nn.Module,
    decision_space: DecisionSpace,
    candidate: Candidate,
    qconfig: QConfig,
) -> QConfigAudit:
    """Resolve QConfig through Quark and prove it matches the assignment exactly."""
    decision_space.validate_integrity()
    assignment_hash = validate_assignment(decision_space, candidate)
    if qconfig.global_quant_config != QLayerConfig():
        raise SchemaValidationError("Mixed-precision QConfig global_quant_config must be empty.")
    if qconfig.layer_type_quant_config or qconfig.kv_cache_quant_config:
        raise SchemaValidationError("Mixed-precision QConfig must not use layer-type or KV-cache fallback.")
    if any(glob.has_magic(name) for name in qconfig.layer_quant_config):
        raise SchemaValidationError("Mixed-precision layer_quant_config keys must be exact names.")
    if qconfig.sync_moe_expert_input_amax:
        _validate_expert_input_sync(decision_space, candidate)

    named_modules = _validate_model_binding(model, decision_space)
    resolved_config = copy.deepcopy(qconfig)
    module_configs: dict[str, object] = {}
    setup_config_per_layer(resolved_config, named_modules, module_configs)

    assignment = {entry.module_name: entry.scheme for entry in candidate.assignment}
    resolved_quantized: list[str] = []
    resolved_native: list[str] = []
    global_fallback: list[str] = []
    for module_name, scheme in sorted(assignment.items()):
        if scheme == "native":
            if module_name in module_configs or module_name not in resolved_config.exclude:
                raise SchemaValidationError(f"Native module {module_name!r} was not excluded exactly.")
            resolved_native.append(module_name)
            continue

        actual = module_configs.get(module_name)
        expected = get_scheme_config(decision_space.payload.model_type, scheme)
        if actual is None:
            raise SchemaValidationError(f"Quantized module {module_name!r} has no resolved QLayerConfig.")
        if actual == resolved_config.global_quant_config:
            global_fallback.append(module_name)
        if actual != expected:
            raise SchemaValidationError(f"Resolved QLayerConfig for {module_name!r} does not match {scheme!r}.")
        resolved_quantized.append(module_name)

    if global_fallback:
        raise SchemaValidationError(f"Modules depend on global fallback: {global_fallback}.")
    return QConfigAudit(
        assignment_hash=assignment_hash,
        qconfig_hash=qconfig_semantic_hash(qconfig),
        resolved_quantized=tuple(resolved_quantized),
        resolved_native=tuple(resolved_native),
    )


def compile_qconfig(
    model: nn.Module,
    decision_space: DecisionSpace,
    candidate: Candidate,
    *,
    sync_moe_expert_input_amax: bool,
) -> tuple[QConfig, QConfigAudit]:
    qconfig = build_qconfig(decision_space, candidate, sync_moe_expert_input_amax=sync_moe_expert_input_amax)
    return qconfig, audit_qconfig(model, decision_space, candidate, qconfig)


__all__ = [
    "QConfigAudit",
    "audit_qconfig",
    "build_qconfig",
    "compile_qconfig",
    "qconfig_from_dict",
    "qconfig_semantic_dict",
    "qconfig_to_dict",
    "qconfig_semantic_hash",
]
