#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from quark.experimental.torch.quant_perf.knowledge import (
    KnowledgeBundle,
    KnowledgeContext,
    build_knowledge_router,
    query_and_render,
)
from quark.experimental.torch.quant_perf.session.spec import Spec
from quark.experimental.torch.quant_perf.session.state import SessionState

if TYPE_CHECKING:
    from quark.experimental.torch.quant_perf.knowledge.store import ExperienceStore


def build_optimization_knowledge(
    *,
    experience_store: ExperienceStore | None,
    state: SessionState,
    spec: Spec,
    optimization_context: dict[str, Any],
    optimization_kind: Literal["kernel", "fusion"] = "kernel",
    stage: str = "optimize",
    framework_commit: str = "",
    round_id: int | None = None,
) -> tuple[KnowledgeBundle, str]:
    """Query the shared knowledge system for one optimization kind and phase.

    :param experience_store: Optional verified cross-session experience store.
    :param state: Current session state used for local execution history.
    :param spec: Runtime, model and workload context.
    :param optimization_context: Kernel bottleneck or fusion mechanism/ABI/history facts.
    :param optimization_kind: Select single-kernel or fusion knowledge.
    :param stage: Consumer phase, such as plan, fixture or implement.
    :param framework_commit: Exact bound source revision when available.
    :param round_id: Revision recorded in the shared query audit.
    :return: Matched records and their bounded advisory prompt text.
    """
    context = KnowledgeContext(
        domain="kernel_optimization",
        optimization_kind=optimization_kind,
        stage=stage,
        model_arch=getattr(spec, "model_arch", ""),
        arch_fingerprint=getattr(spec, "arch_fingerprint", ""),
        framework=spec.framework,
        framework_version=getattr(spec, "framework_version", ""),
        framework_commit=framework_commit or getattr(spec, "framework_version", ""),
        kernel_commit=getattr(spec, "kernel_version", ""),
        gpu_type=spec.gpu_type,
        quant_signature=getattr(spec, "quant_strategy", "") or "",
        workload={
            "tp": spec.tp,
            "isl": spec.isl,
            "osl": spec.osl,
            "concurrency": spec.bench_concurrency,
        },
        kernel_context={
            **optimization_context,
            "bound_type": optimization_context.get("roofline_bound", optimization_context.get("bound_type", "")),
        },
    )
    return query_and_render(
        router=build_knowledge_router(
            experience_store,
            state=state,
        ),
        context=context,
        session_dir=spec.session_dir,
        consumer="kernel_optimization" if optimization_kind == "kernel" else "kernel_fusion:" + stage,
        max_chars=6000,
        round_id=round_id,
    )
