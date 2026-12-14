#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from quark.experimental.torch.quant_perf.runtime.inference import get_backend
from quark.experimental.torch.quant_perf.session.spec import Checkpoint, Spec, option_value

from .evidence import extract_failure_evidence
from .types import RepairRequest

if TYPE_CHECKING:
    from quark.experimental.torch.quant_perf.runtime.recovery import FailureDiagnosis


def build_repair_request(
    spec: Spec,
    *,
    failure_class: str,
    error: object,
    quant_ckpt_dir: str,
    verifier_profile: str,
    quant_signature: str = "",
    metrics: dict[str, Any] | None = None,
    verifier: Callable[[], tuple[bool, str]] | None = None,
    diagnosis: FailureDiagnosis | None = None,
    search_preparation: dict[str, Any] | None = None,
    validate_search_bindings: bool = False,
) -> RepairRequest:
    verification_options = (
        {
            "runtime_python": spec.runtime_python,
            "runtime_env": spec.runtime_env,
            "trust_remote_code": spec.hf_trust_remote_code,
        }
        if verifier_profile == "structure"
        else get_backend(spec.framework).verification_options(spec)
    )
    # Search bindings belong to source-model verification, not exported-model acceptance.
    validate_search_bindings = bool(
        validate_search_bindings
        and verifier_profile == "load_inference"
        and spec.day0_support
        and spec.quant_strategy is None
        and not spec.skip_quantization
    )
    if not validate_search_bindings:
        search_preparation = None
    elif search_preparation is None:
        from quark.experimental.torch.quant_perf.quantize.search import load_search_preparation

        checkpoint = Checkpoint.load(Path(spec.session_dir))
        if checkpoint is not None:
            search_preparation = load_search_preparation(checkpoint.state)
    if search_preparation and spec.eval_profile is None:
        from quark.experimental.torch.mix_precision.moe_backend import split_moe_backend_args
        from quark.experimental.torch.mix_precision.vllm_args import parse_vllm_args

        options = parse_vllm_args(split_moe_backend_args(search_preparation["runtime_args"])[0])
        max_model_len = options.get("max_model_len")
        if isinstance(max_model_len, int) and max_model_len > 0:
            verification_options["max_model_len"] = max_model_len
    return RepairRequest(
        failure_class=failure_class,
        error=str(error),
        evidence=getattr(diagnosis, "evidence", None) or extract_failure_evidence(error),
        model_dir=spec.model_dir,
        quant_ckpt_dir=quant_ckpt_dir,
        framework=spec.framework,
        framework_repo=(spec.active_framework_repo if spec.can_modify_framework else ""),
        kernel_repo=(spec.active_kernel_repo if spec.can_modify_kernel else ""),
        source_repos=dict(spec.runtime.package_worktrees)
        if getattr(spec, "day0_support", False) and spec.workspace_source != "readonly"
        else {},
        stack_fingerprint={
            "arch_fingerprint": spec.arch_fingerprint,
            "framework_version": spec.framework_version,
            "kernel_version": spec.kernel_version,
            "framework_source_kind": spec.framework_source_kind,
            "kernel_source_kind": spec.kernel_source_kind,
        },
        quant_signature=quant_signature,
        workload={
            "gpu_id": spec.gpu_id,
            "tp": int(option_value(spec.expanded_vllm_args, "--tensor-parallel-size", "--tp") or 1)
            if verifier_profile == "structure"
            else spec.tp,
            "isl": spec.isl,
            "osl": spec.osl,
            "concurrency": spec.bench_concurrency,
        },
        immutable_constraints={
            "accuracy_gap": spec.accuracy_gap,
            "baseline_floor": spec.baseline_floor,
            "target_gain": spec.target_gain,
            "eval_profile": spec.eval_profile,
            **verification_options,
            "search_preparation": search_preparation,
            "day0_support": bool(getattr(spec, "day0_support", False)),
            "repair_scope": "new_model_support" if getattr(spec, "day0_support", False) else "fixed_runtime",
            "gsm8k_num_samples": spec.gsm8k_num_samples,
            "checkpoint_adapter_path": getattr(getattr(spec, "runtime", None), "checkpoint_adapter_path", ""),
            "validate_search_bindings": validate_search_bindings,
        },
        verifier_profile=verifier_profile,
        failure_code=str(getattr(diagnosis, "code", "") or ""),
        unsupported_reason=(
            "repair is not supported with --skip-quantization yet: it verifies fixes with vLLM, "
            "not on the Atom server that serves the run"
            if spec.skip_quantization
            else ""
        ),
        target_role=str(getattr(diagnosis, "target_role", "") or ""),
        evidence_signature=str(getattr(diagnosis, "evidence_signature", "") or ""),
        session_dir=spec.session_dir,
        metrics=dict(metrics or {}),
        verifier=verifier,
    )
