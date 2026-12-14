#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from .evidence import extract_failure_evidence, is_missing_flydsl_backend_failure
from .types import RepairRequest, RepairTarget


def resolve_repair_target(request: RepairRequest) -> RepairTarget:
    evidence = extract_failure_evidence(request)
    root_file = evidence.root_file.lower()
    if (
        request.target_role == "checkpoint_adapter"
        and request.immutable_constraints.get("day0_support")
        and request.allowed_files == ("checkpoint_adapter.json",)
        and request.source_repos.get("checkpoint_adapter")
    ):
        return RepairTarget("checkpoint_adapter", request.source_repos["checkpoint_adapter"], "declarative_data_only")
    if request.target_role == "quantizer" or any(
        marker in root_file for marker in ("/quark/torch/", "/quark/onnx/", "/quark/experimental/")
    ):
        return RepairTarget(role="", repo="", reason="quark_source_repair_prohibited")
    if request.immutable_constraints.get("day0_support"):
        for role, repo in request.source_repos.items():
            if role == "checkpoint_adapter":
                continue
            if repo and (request.target_role == role or root_file.startswith(repo.lower().rstrip("/") + "/")):
                return RepairTarget(role=role, repo=repo, reason="package_source")
    if request.target_role == "kernel" and request.kernel_repo:
        return RepairTarget(
            role="kernel",
            repo=request.kernel_repo,
            reason="failure_diagnosis",
        )
    if request.target_role == "framework" and request.framework_repo:
        return RepairTarget(
            role="framework",
            repo=request.framework_repo,
            reason="failure_diagnosis",
        )
    error = evidence.full_error.lower()
    kernel_repo = request.kernel_repo
    if kernel_repo and is_missing_flydsl_backend_failure(error):
        return RepairTarget(
            role="kernel",
            repo=kernel_repo,
            reason="backend_capability",
        )

    if evidence.exception_type and root_file:
        kernel_repo = request.kernel_repo
        if kernel_repo and (
            root_file.startswith(str(kernel_repo).lower().rstrip("/") + "/")
            or "/aiter/aiter/" in root_file
            or "/aiter/ops/" in root_file
        ):
            return RepairTarget(
                role="kernel",
                repo=kernel_repo,
                reason="root_file",
            )
        if request.framework_repo and (
            root_file.startswith(str(request.framework_repo).lower().rstrip("/") + "/") or "/vllm/" in root_file
        ):
            return RepairTarget(
                role="framework",
                repo=request.framework_repo,
                reason="root_file",
            )

    if kernel_repo:
        kernel_markers = (
            str(kernel_repo).lower(),
            "/aiter/",
            "aiter/ops/",
            "flydsl",
            "triton kernel",
        )
        if any(marker and marker in error for marker in kernel_markers):
            return RepairTarget(
                role="kernel",
                repo=kernel_repo,
                reason="error_path",
            )
    if request.failure_class == "accuracy_gap" and request.framework_repo:
        return RepairTarget(
            role="framework",
            repo=request.framework_repo,
            reason="framework_accuracy_gap",
        )
    return RepairTarget(
        role="",
        repo="",
        reason="target_unavailable",
    )
