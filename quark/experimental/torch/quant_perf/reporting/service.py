#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Deterministic FINAL-stage report generation.

``session_breakdown.json`` is the complete fact source. ``reports/final.json``
is its compact projection; both Markdown files are rendered from those JSON
objects without re-parsing console logs.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import json
import os
import platform
import shlex
import subprocess
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from quark.experimental.torch.quant_perf import __version__ as quant_perf_version
from quark.experimental.torch.quant_perf.evaluation.gate import has_finite_measurements
from quark.experimental.torch.quant_perf.llm.usage import summarize_usage
from quark.experimental.torch.quant_perf.perfopt.bottleneck_analysis import (
    bottleneck_analysis_from_state,
)
from quark.experimental.torch.quant_perf.reporting.evaluation import accuracy_diagnostics, render_accuracy_diagnostics
from quark.experimental.torch.quant_perf.reporting.llm_usage import render_usage_markdown, render_usage_summary
from quark.experimental.torch.quant_perf.runtime.backends import validation_runtime_env_for_spec
from quark.experimental.torch.quant_perf.runtime.compatibility import EXECUTION_PACKAGES
from quark.experimental.torch.quant_perf.runtime.resources import configure_gpu_visibility
from quark.experimental.torch.quant_perf.session.progress import read_progress
from quark.experimental.torch.quant_perf.session.spec import DeployPackage, Spec

BREAKDOWN_SCHEMA_VERSION = "quark.quant_perf.session_breakdown.v5"
FINAL_SCHEMA_VERSION = "quark.quant_perf.final.v5"
EXPORTER_VERSION = "quark-quant-perf-reporting-2.2.0"

_STOP_REASON_EXPLANATIONS = {
    "success": "The run completed successfully and satisfied its terminal criteria.",
    "fusion_pending": "Fusion validation needs further repair; the attempt and its consumed budget are preserved.",
    "performance_failed": "The run stopped because throughput measurement could not be completed.",
    "perf_below_target": "The run completed, but the validated final gain remained below the target.",
    "accuracy_failed": "The run stopped because the quantized model did not pass the accuracy gate.",
    "base_unhealthy": "The run stopped because the unquantized baseline was not healthy in the framework.",
    "compatibility_blocked": "The run stopped because required model support could not be verified.",
    "execution_failed": "The run stopped because a required execution stage failed.",
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp)
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise


def _repo_snapshot(path: str, state: dict[str, Any], prefix: str) -> dict[str, Any]:
    if not path:
        return {}
    role = "framework" if prefix == "fw" else "kernel"
    workspace = (state.get("repo_workspaces") or {}).get(role) or {}
    repo = Path(workspace.get("source_repo") or path)

    def _git(*args: str) -> str:
        if not repo.is_dir():
            return ""
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=repo,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except Exception:
            return ""
        return result.stdout.strip() if result.returncode == 0 else ""

    status = _git("status", "--porcelain")
    return {
        "path": str(repo),
        "source_kind": ((state.get("resolved_sources") or {}).get(role) or {}).get("kind", ""),
        "source_origin": ((state.get("resolved_sources") or {}).get(role) or {}).get("origin_path", ""),
        "original_branch": (workspace.get("original_branch") or state.get(f"{prefix}_original_branch") or ""),
        "work_branch": (
            workspace.get("work_branch") or state.get(f"{prefix}_branch") or _git("rev-parse", "--abbrev-ref", "HEAD")
        ),
        "head": workspace.get("final_sha") or _git("rev-parse", "HEAD"),
        "source_head": _git("rev-parse", "HEAD"),
        "branch_retained": workspace.get("branch_retained"),
        "integration_path": workspace.get("integration_path", ""),
        "workspace_status": workspace.get("status", ""),
        "worktree_dirty": bool(status),
        "worktree_change_count": len(status.splitlines()) if status else 0,
    }


def _model_info(model_dir: str) -> dict[str, Any]:
    path = Path(model_dir) / "config.json"
    if not path.is_file():
        return {}
    try:
        cfg = json.loads(path.read_text())
    except Exception:
        return {}
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    return {
        "model_type": text.get("model_type") or cfg.get("model_type"),
        "architectures": cfg.get("architectures") or [],
        "hidden_size": text.get("hidden_size"),
        "num_hidden_layers": text.get("num_hidden_layers"),
        "num_attention_heads": text.get("num_attention_heads"),
        "num_key_value_heads": text.get("num_key_value_heads"),
        "num_experts": text.get("num_experts") or text.get("num_local_experts") or text.get("n_routed_experts"),
        "num_experts_per_tok": text.get("num_experts_per_tok"),
        "torch_dtype": text.get("torch_dtype") or cfg.get("torch_dtype"),
    }


def _render_search_roofline_table(search: dict[str, Any]) -> list[str]:
    """Render persisted search accuracy and its selected roofline scoring method."""
    context = search.get("roofline_context") or {}
    baseline = search.get("baseline_roofline")
    if not context or not baseline:
        return []
    profile_guided = context.get("method") == "profile_roofline" or baseline.get("source") == "profile_roofline"
    speedup_field = "predicted_speedup" if profile_guided else "theoretical_speedup"
    description = "profile-guided predicted" if profile_guided else "theoretical"
    column = "Predicted speedup" if profile_guided else "Theo speedup"

    def speedup_text(metrics: dict[str, Any] | None) -> str:
        value = (metrics or {}).get(speedup_field)
        return f"{value:.3f}x" if isinstance(value, int | float) else "—"

    lines = [
        "",
        f"Search accuracy and {description} decode speedup (GPU `{context.get('gpu_type')}` x "
        f"`{context.get('num_gpus')}`, batch `{context.get('score_batch')}`, "
        f"ISL `{context.get('isl')}`, OSL `{context.get('osl')}`). "
        "Speedup is candidate roofline tok/s / original roofline tok/s, not measured throughput. "
        "Rank 0 is a reference and does not participate in candidate selection.",
        "",
        f"| Rank | Configuration | Search metrics | {column} | Selected |",
        "|---:|---|---|---:|---|",
        f"| 0 | native (original model) | `{search.get('baseline_metrics') or {}}` | "
        f"{speedup_text(baseline)} | reference |",
    ]
    for row in sorted(search.get("all_results") or [], key=lambda item: item.get("rank", 0)):
        selected = "YES" if row.get("config") == search.get("winner") else "NO"
        lines.append(
            f"| {row.get('rank')} | `{row.get('config')}` | `{row.get('metrics') or {}}` | "
            f"{speedup_text(row.get('roofline'))} | {selected} |"
        )
    if profile_guided:
        lines.extend(
            [
                "",
                "Profile scoring scales original measured GEMM times by target/native ideal-time ratios. "
                "Target-checkpoint measured times do not enter this prediction. "
                "Target backend dispatch and additional quantization overhead remain assumptions. "
                "Unattributed compiled work stays fixed. "
                "Rank is the original candidate number, not performance order.",
                f"Baseline profile: `{context.get('profile_path')}`; artifact ID: `{context.get('profile_id')}`.",
            ]
        )
    return lines


def _accepted_accuracy(attempts: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [a for a in attempts if has_finite_measurements(a.get("baseline"), a.get("quantized"))]
    passed = [a for a in measured if a.get("passed")]
    return dict((passed or measured)[-1]) if measured else {}


def _accuracy_status(attempt: dict[str, Any]) -> str:
    return "passed" if attempt.get("passed") else "failed" if attempt else "not_evaluated"


def _candidate_configs(search_state: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        dict(entry["config"])
        for entry in (search_state.get("candidate_queue") or [])
        if isinstance(entry, dict) and isinstance(entry.get("config"), dict)
    ]


def _reproduction(spec: Spec, state: dict[str, Any]) -> dict[str, Any]:
    """Build copy-ready commands from the persisted run specification."""
    if spec.quantize_only:
        return {"commands": {"original": list((state.get("invocation") or {}).get("argv") or spec.invocation_argv)}}
    from quark.experimental.torch.quant_perf.runtime.inference import get_backend

    session_dir = str(Path(spec.session_dir).resolve())
    quant_ckpt = str(state.get("quant_ckpt_dir") or spec.quant_ckpt_dir)
    # Reproduce with the validated environment: perfopt-only runs must not reuse
    # FlyDSL binaries cached before the retained patches were applied.
    runtime_env = validation_runtime_env_for_spec(
        spec,
        {
            **dict((state.get("invocation") or {}).get("env") or {}),
            **dict((state.get("performance_runtime") or {}).get("runtime_env") or {}),
            **dict(state.get("retained_runtime_env") or {}),
            **dict(spec.runtime_env),
            "VLLM_PLUGINS": "",
        },
    )
    configure_gpu_visibility(
        runtime_env, spec.gpu_id, int(get_backend(spec.framework).resources(spec)["local_gpu_count"])
    )
    runtime_python = spec.runtime_python or "python3"
    effective_utilization = float(
        (state.get("performance_runtime") or {}).get(
            "effective_gpu_memory_utilization",
            spec.inference_gpu_memory_utilization,
        )
    )
    scripts = get_backend(spec.framework).reproduction(
        spec,
        quant_ckpt,
        runtime_env=runtime_env,
        gpu_memory_utilization=effective_utilization,
    )
    return {
        "environment": runtime_env,
        "commands": {
            "original": list((state.get("invocation") or {}).get("argv") or spec.invocation_argv),
            "serve": [runtime_python, "-c", scripts["serve"]],
            "evaluate": [
                "quark-quant-perf",
                "eval",
                "--from-session",
                session_dir,
                "--session-dir",
                "<new-eval-session>",
            ],
            "benchmark": [runtime_python, "-c", scripts["benchmark"]],
        },
        "replace_before_running": [
            "`<new-eval-session>` with a writable output directory.",
            "Recorded model/repository paths if the session is copied to another host.",
            f"GPU IDs `{runtime_env['ROCR_VISIBLE_DEVICES']}` and port `{spec.server_port}` if unavailable.",
        ],
    }


def _final_performance(state: dict[str, Any]) -> dict[str, Any]:
    measurements = list(state.get("performance_measurements") or [])
    quant_only_rows = [row for row in measurements if row.get("role") == "quant_only"]
    quant_only = dict(quant_only_rows[-1]) if quant_only_rows else dict(measurements[-1]) if measurements else {}
    final_rows = [row for row in measurements if row.get("role") in {"final_abba", "final_fusion_abba"}]
    authoritative = dict(final_rows[-1]) if final_rows else quant_only
    baseline: Any = authoritative.get("baseline_tps")
    quantized: Any = quant_only.get("quantized_tps")
    final_tps: Any = authoritative.get("final_tps", authoritative.get("quantized_tps"))
    gain = quant_only_gain = None
    if has_finite_measurements(baseline, final_tps) and baseline > 0 and final_tps > 0:
        gain = authoritative.get("gain")
        gain = gain if has_finite_measurements(gain) else final_tps / baseline
    quant_baseline: Any = quant_only.get("baseline_tps")
    if has_finite_measurements(quant_baseline, quantized) and quant_baseline > 0 and quantized > 0:
        quant_only_gain = quant_only.get("quant_only_gain", quant_only.get("gain"))
        quant_only_gain = quant_only_gain if has_finite_measurements(quant_only_gain) else quantized / quant_baseline
    # A recorded final fusion-stack gate that did not pass leaves the final
    # gain unverified, even if an earlier cumulative receipt reported one.
    gate = state.get("final_fusion_gate") or {}
    final_stack_verification = (
        None
        if not gate
        else "passed"
        if gate.get("passed") is True
        else "failed"
        if gate.get("comparable") is True
        else "inconclusive"
    )
    return {
        "baseline_tps": baseline if has_finite_measurements(baseline) else None,
        "quantized_tps": quantized if has_finite_measurements(quantized) else None,
        "final_tps": final_tps if has_finite_measurements(final_tps) else None,
        "quant_only_gain": quant_only_gain,
        "final_gain": gain,
        "measurement_role": authoritative.get("role"),
        "measurement_attempt": authoritative.get("attempt"),
        "measured_multiplier": authoritative.get(
            "fusion_multiplier", final_tps / baseline if baseline and final_tps else None
        ),
        "aggregate_gain_is_product": authoritative.get("aggregate_gain_is_product", False),
        "measurement_attribution": authoritative.get("attribution", "session baseline -> final stack"),
        "final_stack_verification": final_stack_verification,
    }


def _performance_status(state: dict[str, Any]) -> str:
    status = state.get("performance_status")
    if status in {"not_requested", "measurement_failed"}:
        return status
    return "measured" if _final_performance(state)["final_gain"] is not None else "not_evaluated"


def _capability_summary(state: dict[str, Any]) -> dict[str, Any]:
    accuracy = list(state.get("accuracy_attempts") or [])
    perf = list(state.get("performance_measurements") or [])
    kernels = list(state.get("kernel_journey") or [])
    retained = [t for t in (state.get("retain_trials") or []) if t.get("decision") == "KEEP" and t.get("active", True)]
    repairs = list(state.get("repair_journey") or [])
    performance_status = str(state.get("performance_status") or "")
    search_state = state.get("mix_precision_search") or {}
    search_result = search_state.get("result") or {}
    return {
        "quantization_search": {
            "status": "completed" if search_state.get("status") == "completed" else "not_completed",
            "attempts": int(search_result.get("total_configs_evaluated") or 0),
        },
        "accuracy_gate": {
            "status": "not_requested"
            if (state.get("run_spec") or {}).get("quantize_only")
            else _accuracy_status(_accepted_accuracy(accuracy)),
            "attempts": len(accuracy),
        },
        "performance_benchmark": {
            "status": _performance_status(state),
            "attempts": len(perf),
        },
        "kernel_optimization": {
            "status": (
                "not_requested"
                if performance_status in {"not_requested", "measured"}
                else "incomplete"
                if any(row.get("status") == "incomplete" for row in state.get("geak_patches") or [])
                else "completed"
                if kernels or state.get("geak_patches")
                else "not_attempted"
            ),
            "attempts": len(state.get("geak_patches") or []),
            "retained": len(retained),
        },
        "runtime_repair": {
            "status": (
                "completed"
                if any(row.get("status") == "fixed" for row in repairs)
                and (state.get("baseline_runtime_health") or {}).get("status") == "healthy"
                else "stage_verified"
                if any(row.get("status") == "fixed" for row in repairs)
                else "not_fixed"
                if repairs
                else "not_attempted"
            ),
            "attempts": len(repairs),
        },
    }


def _active_retained_patches(
    state: dict[str, Any],
    package: DeployPackage,
) -> list[str]:
    stack = state.get("retention_stack")
    if isinstance(stack, list) and stack:
        paths = [
            str(entry.get("patch"))
            for entry in stack
            if (entry.get("kind") in {"patch", "fusion"} and entry.get("active") and entry.get("patch"))
        ]
    else:
        paths = list(package.applied_patches or [])
    return list(dict.fromkeys(path for path in paths if path))


def _source_files(session_dir: Path) -> dict[str, str]:
    candidates = {
        "state_json": session_dir / "state.json",
        "progress_json": session_dir / "progress.json",
        "quant_checkpoint": session_dir / "quant_ckpt",
        "quant_trace": session_dir / "trace",
        "baseline_trace": session_dir / "trace_baseline",
        "geak_runs": session_dir / "geak",
        "kernel_provenance": session_dir / "kernel_provenance.json",
        "kernel_source_resolution": (session_dir / "kernel_source_resolution.json"),
        "knowledge_audit": session_dir / "knowledge" / "query_audit.jsonl",
        "llm_calls": session_dir / "llm_calls.jsonl",
        "llm_usage": session_dir / "llm_usage.jsonl",
        "llm_pricing": session_dir / "llm_pricing.json",
        **{
            name: session_dir / name
            for name in (
                "model_analysis.json",
                "quant_plan.json",
                "run_manifest.yaml",
                "ptq_command.json",
                "ptq_result.json",
            )
            if (session_dir / name).is_file()
        },
    }
    return {key: str(path) for key, path in candidates.items()}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except ValueError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    return rows


def _data_provenance(source_files: dict[str, str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for name, value in source_files.items():
        path = Path(value)
        size = path.stat().st_size if path.is_file() else None
        digest = ""
        if size is not None and size <= 64 * 1024 * 1024:
            hasher = hashlib.sha256()
            with path.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
        out.append(
            {
                "source": name,
                "path": value,
                "found": path.exists(),
                "kind": "directory" if path.is_dir() else "file",
                "size_bytes": size,
                "snapshot_sha256": digest or None,
            }
        )
    return out


def build_session_breakdown(
    spec: Spec,
    state: dict[str, Any],
    package: DeployPackage,
) -> dict[str, Any]:
    """Build the complete, versioned machine-readable session record."""
    session_dir = Path(spec.session_dir).resolve()
    progress = read_progress(session_dir) or {}
    attempts = list(state.get("accuracy_attempts") or [])
    accepted_accuracy = _accepted_accuracy(attempts)
    final_accuracy = dict(accepted_accuracy)
    reference = state.get("baseline_reference") or {}
    if (
        final_accuracy.get("baseline") is None
        and reference.get("source") == "measured"
        and has_finite_measurements(reference.get("score"))
        and reference.get("profile_hash")
        and reference.get("profile_hash") == (state.get("eval_profile") or {}).get("profile_hash")
        and reference.get("gsm8k_num_samples") == spec.gsm8k_num_samples
    ):
        final_accuracy["baseline"] = reference["score"]
    final_perf = _final_performance(state)
    final_gain = final_perf.get("final_gain")
    quant_only_gain = final_perf.get("quant_only_gain")
    retained = _active_retained_patches(state, package)
    source_files = _source_files(session_dir)
    provenance = _data_provenance(source_files)
    warnings = list(progress.get("warnings") or [])
    warnings.extend(state.get("report_warnings") or [])
    runtime = dict(state.get("runtime_inventory") or {})
    identity = (state.get("day0") or {}).get("runtime_identity") or {}
    if identity.get("packages"):
        runtime = {
            **runtime,
            "packages": {
                **runtime.get("packages", {}),
                **{name: package for name, package in identity["packages"].items() if name in EXECUTION_PACKAGES},
            },
            "initial_inventory": runtime,
        }
    elif identity.get("probe_error"):
        warnings.append(f"Execution runtime identity unavailable; showing initial inventory: {identity['probe_error']}")
    try:
        tensor_parallel_size = None if spec.quantize_only else spec.tp
        reproduction = _reproduction(spec, state)
    except Exception as error:
        tensor_parallel_size = None
        reproduction = {
            "status": "unavailable",
            "reason": str(error),
            "commands": {"original": list((state.get("invocation") or {}).get("argv") or spec.invocation_argv)},
        }
        warnings.append(f"Runtime reproduction unavailable: {error}")
    terminal_stage = state.get("terminal_stage") or state.get("stage") or ""
    package_dict = asdict(package)
    knowledge_queries = list(state.get("knowledge_audit") or [])
    if not knowledge_queries:
        knowledge_queries = _load_jsonl(session_dir / "knowledge" / "query_audit.jsonl")
    llm_calls = list(state.get("llm_calls") or [])
    if not llm_calls:
        llm_calls = _load_jsonl(session_dir / "llm_calls.jsonl")

    search_state = state.get("mix_precision_search") or {}
    search_result = search_state.get("result") or {}
    simulation_status = (
        "evaluated"
        if any(
            has_finite_measurements(*(row.get("metrics") or {}).values())
            for row in search_result.get("all_results") or []
        )
        else "not_evaluated"
    )
    performance_mode = spec.effective_performance_mode
    policy = (state.get("runtime_context") or {}).get("performance_target") or {}
    target_gain = spec.effective_target_gain
    performance_target_met = (
        bool(
            final_gain is not None
            and final_gain >= target_gain
            and state.get("performance_status") != "measurement_failed"
            and final_perf.get("final_stack_verification") in (None, "passed")
        )
        if performance_mode == "optimize" and target_gain is not None
        else None
    )
    return {
        "schema_version": BREAKDOWN_SCHEMA_VERSION,
        "exporter_version": EXPORTER_VERSION,
        "exported_at_utc": _utc_now(),
        "session": {
            "session_id": state.get("session_id"),
            "session_dir": str(session_dir),
            "created_at_utc": progress.get("started_at"),
            "ended_at_utc": progress.get("updated_at"),
            "elapsed_seconds": progress.get("elapsed_seconds"),
            "terminal_stage": terminal_stage,
            "stop_reason": package.status,
            "stop_reason_explanation": _STOP_REASON_EXPLANATIONS.get(package.status, ""),
            "message": package.message,
        },
        "workload": {
            "model": spec.model_dir,
            "base_model": spec.base_model,
            "framework": spec.framework,
            "gpu_type": spec.gpu_type,
            "gpu_arch": spec.gpu_arch,
            "gpu_id": spec.gpu_id,
            "tp": tensor_parallel_size,
            "isl": spec.isl,
            "osl": spec.osl,
            "benchmark_concurrency": spec.bench_concurrency,
            "precision": state.get("best_candidate") or spec.quant_strategy,
            "objective": {
                "performance_mode": performance_mode,
                "target_gain": spec.target_gain,
                "accuracy_gap_threshold": spec.accuracy_gap,
            },
            "runtime": {
                "search_moe_backend": spec.effective_search_moe_backend,
                "inference_moe_backend": spec.effective_inference_moe_backend,
                "mxfp4_moe_backend": spec.mxfp4_moe_backend,
                "mxfp4_gemm_backend": spec.mxfp4_gemm_backend,
                "w4a8_gemm_backend": spec.w4a8_gemm_backend,
                "aiter_config_fmoe": spec.aiter_config_fmoe,
                "kv_cache_precision_candidates": spec.kv_cache_precision_candidates,
                "layer_precision_candidates": spec.layer_precision_candidates,
                "gsm8k_samples": spec.gsm8k_num_samples,
                "workspace_source": spec.workspace_source,
                "session_runtime": dict(state.get("session_runtime") or {}),
                "inference_engines": dict(spec.runtime.inference_engines),
                "runtime_origin_evidence": dict(state.get("runtime_origin_evidence") or {}),
            },
        },
        "model_info": _model_info(spec.base_model),
        "invocation": dict(state.get("invocation") or {"spec": spec.to_dict()}),
        "reproduction": reproduction,
        "day0": _compatibility_summary(state),
        "repositories": {
            "framework": _repo_snapshot(spec.framework_source_repo, state, "fw"),
            "kernel": _repo_snapshot(spec.kernel_source_repo, state, "kernel"),
        },
        "cleanup": dict(state.get("cleanup") or {}),
        "recovery_details": {
            "attempt_count": len(state.get("recovery_attempts") or []),
            "attempts": list(state.get("recovery_attempts") or []),
            "baseline_reference": dict(state.get("baseline_reference") or {}),
            "baseline_runtime_health": dict(state.get("baseline_runtime_health") or {}),
            "baseline_measurements": list(state.get("baseline_measurements") or []),
            "performance_runtime": dict(state.get("performance_runtime") or {}),
        },
        "quantization_search": {
            "simulation_status": simulation_status,
            "export_route": dict(search_state.get("export") or {}) if state.get("quant_ckpt_dir") else {},
            "path": state.get("path"),
            "winner": state.get("best_candidate"),
            "status": search_state.get("status"),
            "termination_reason": search_state.get("termination_reason"),
            "api": search_state.get("api"),
            "config": dict(search_state.get("config") or {}),
            "baseline_metrics": dict(search_result.get("baseline_metrics") or {}),
            "baseline_roofline": search_result.get("baseline_roofline"),
            "roofline_context": dict(search_result.get("roofline_context") or {}),
            "all_results": list(search_result.get("all_results") or []),
            "total_configs_evaluated": int(search_result.get("total_configs_evaluated") or 0),
            "total_configs_available": int(search_result.get("total_configs_available") or 0),
            "search_time_seconds": search_result.get("search_time_seconds"),
            "candidate_queue": list(search_state.get("candidate_queue") or []),
            "candidate_cursor": int(search_state.get("candidate_cursor") or 0),
            "candidate_order_source": search_state.get("candidate_order_source"),
            "quant_checkpoint": state.get("quant_ckpt_dir"),
        },
        "accuracy": {
            "status": "not_requested" if spec.quantize_only else _accuracy_status(accepted_accuracy),
            "attempts": attempts,
            "accepted": accepted_accuracy,
            "threshold": spec.accuracy_gap,
            "profile": dict(state.get("eval_profile") or {}),
            "diagnostics": accuracy_diagnostics(Path(spec.session_dir)),
        },
        "evaluation_protocols": {
            "search_eval": {
                "status": simulation_status,
                "evaluator": "quark_fakequant",
                "authoritative": False,
                "task": (
                    (search_state.get("config") or {}).get("eval_metrics", [None])[0]
                    if (search_state.get("config") or {}).get("eval_metrics")
                    else None
                ),
                "num_samples": (search_state.get("config") or {}).get("eval_num_samples"),
                "max_new_tokens": (search_state.get("config") or {}).get("eval_max_new_tokens"),
            },
            "real_accuracy_gate": {
                "status": _accuracy_status(accepted_accuracy),
                "evaluator": "lm_eval_vllm_exported_checkpoint",
                "authoritative": True,
                "task": (state.get("eval_profile") or {}).get("task"),
                "num_samples": spec.gsm8k_num_samples,
                "num_fewshot": (state.get("eval_profile") or {}).get("num_fewshot"),
                "prompting_strategy": (state.get("eval_profile") or {}).get("prompting_strategy"),
                "profile_hash": (state.get("eval_profile") or {}).get("profile_hash"),
            },
        },
        "performance": {
            "status": _performance_status(state),
            "measurements": list(state.get("performance_measurements") or []),
            "validation_policy": dict(state.get("performance_validation") or {}),
            "vendor_gemm_tuning": dict(state.get("vendor_gemm_tuning") or {}),
            "vendor_shape_evidence": dict(state.get("vendor_shape_evidence") or {}),
            "geak_e2e": dict(state.get("geak_e2e") or {}),
            "final": final_perf,
            "target_gain": target_gain,
            "target_source": policy.get("source", "user" if spec.target_gain is not None else "not_requested"),
            "roofline": policy.get("roofline"),
            "optimization_decision": policy.get("decision"),
            "optimization_reason": policy.get("reason"),
            "target_met": performance_target_met,
            "kernel_fusion": dict(state.get("kernel_fusion") or {}),
        },
        "capability_summary": _capability_summary(state),
        "phase_timeline": list(state.get("phase_timeline") or []),
        "bottleneck_analysis": bottleneck_analysis_from_state(state),
        "kernel_journey": list(state.get("kernel_journey") or []),
        "repair_journey": list(state.get("repair_journey") or []),
        "knowledge": {
            "queries": knowledge_queries,
            "experience_capture": dict(state.get("experience_capture") or {}),
        },
        "llm_calls": llm_calls,
        "llm_usage": summarize_usage(session_dir),
        "change_ledger": list(state.get("change_ledger") or []),
        "retain_trials": list(state.get("retain_trials") or []),
        "patch_bundle": dict(state.get("patch_bundle") or {}),
        "attribution": {
            "quantization_gain": final_perf.get("quant_only_gain"),
            "final_gain": final_gain,
            "kernel_incremental_multiplier": (
                float(final_gain) / float(quant_only_gain) if final_gain is not None and quant_only_gain else None
            ),
            "kernel_retained_count": len(retained),
            "method": "validated" if final_perf.get("final_gain") is not None else "missing",
        },
        "final": {
            "status": package.status,
            "terminal_stage": terminal_stage,
            "accuracy": final_accuracy,
            "performance": final_perf,
            "target_met": performance_target_met,
            "retained_patches": retained,
            "deploy_package": package_dict,
        },
        "reporting": dict(state.get("reporting") or {}),
        "versions": {
            "quant_perf": quant_perf_version,
            "reporting": EXPORTER_VERSION,
            "python": platform.python_version(),
            "runtime": runtime,
        },
        "warnings": list(dict.fromkeys(str(w) for w in warnings if w)),
        "source_files": source_files,
        "data_provenance": provenance,
        "artifact_manifest": {
            "found_count": sum(1 for item in provenance if item.get("found")),
            "missing_count": sum(1 for item in provenance if not item.get("found")),
            "found_sources": [item["source"] for item in provenance if item.get("found")],
            "missing_sources": [item["source"] for item in provenance if not item.get("found")],
            "known_file_bytes": sum(int(item.get("size_bytes") or 0) for item in provenance),
        },
    }


def build_final_summary(breakdown: dict[str, Any]) -> dict[str, Any]:
    """Project the breakdown into a compact dashboard/CLI result."""
    final = breakdown.get("final") or {}
    search = breakdown.get("quantization_search") or {}
    accuracy = final.get("accuracy") or {}
    performance = final.get("performance") or {}
    performance_summary = breakdown.get("performance") or {}
    capabilities = breakdown.get("capability_summary") or {}
    kernel_cap = capabilities.get("kernel_optimization") or {}
    bottleneck_analysis = breakdown.get("bottleneck_analysis") or {}
    profile = (breakdown.get("accuracy") or {}).get("profile") or {}
    return {
        "schema_version": FINAL_SCHEMA_VERSION,
        "generated_at_utc": _utc_now(),
        "session": breakdown.get("session") or {},
        "workload": breakdown.get("workload") or {},
        "day0": breakdown.get("day0") or {},
        "quantization": {
            "simulation_status": search.get("simulation_status", "not_evaluated"),
            "export_route": search.get("export_route") or {},
            "winner": search.get("winner"),
            "candidates": _candidate_configs(search),
            "checkpoint": search.get("quant_checkpoint"),
            "search_status": search.get("status"),
            "termination_reason": search.get("termination_reason"),
            "total_configs_evaluated": search.get("total_configs_evaluated"),
            "total_configs_available": search.get("total_configs_available"),
        },
        "accuracy": {
            "status": (breakdown.get("accuracy") or {}).get("status", "not_evaluated"),
            "baseline": accuracy.get("baseline"),
            "quantized": accuracy.get("quantized"),
            "gap": accuracy.get("gap"),
            "passed": accuracy.get("passed"),
            "threshold": (breakdown.get("accuracy") or {}).get("threshold"),
            "profile_id": ((breakdown.get("accuracy") or {}).get("profile") or {}).get("profile_id"),
            "profile_hash": (profile.get("profile_hash")),
            "evidence_hash": profile.get("evidence_hash"),
            "num_fewshot": profile.get("num_fewshot"),
            "prompting_strategy": profile.get("prompting_strategy"),
            "settings_source": profile.get("settings_source"),
            "source_reference": profile.get("source_reference"),
            "artifacts": dict(accuracy.get("artifacts") or {}),
            "diagnostics": (breakdown.get("accuracy") or {}).get("diagnostics", []),
            "baseline_measurements": (breakdown.get("recovery_details") or {}).get("baseline_measurements", []),
        },
        "evaluation_protocols": (breakdown.get("evaluation_protocols") or {}),
        "performance": {
            **performance,
            "status": performance_summary.get("status"),
            "target_gain": performance_summary.get("target_gain"),
            "target_source": performance_summary.get("target_source"),
            "roofline": performance_summary.get("roofline"),
            "optimization_decision": performance_summary.get("optimization_decision"),
            "optimization_reason": performance_summary.get("optimization_reason"),
            "target_met": performance_summary.get("target_met"),
            "kernel_fusion": performance_summary.get("kernel_fusion") or {},
        },
        "optimization": {
            "kernels_attempted": kernel_cap.get("attempts", 0),
            "patches_retained": len(final.get("retained_patches") or []),
            "requested_bottleneck_mode": bottleneck_analysis.get("requested_mode"),
            "effective_bottleneck_mode": bottleneck_analysis.get("effective_mode"),
            "bottleneck_analysis_status": bottleneck_analysis.get("status"),
            "bottleneck_analysis_reason": bottleneck_analysis.get("reason"),
        },
        "recovery": {
            "attempt_count": (breakdown.get("recovery_details") or {}).get("attempt_count", 0),
            "effective_gpu_memory_utilization": (
                (breakdown.get("recovery_details") or {}).get("performance_runtime") or {}
            ).get("effective_gpu_memory_utilization"),
            "runtime_env": dict(
                ((breakdown.get("recovery_details") or {}).get("performance_runtime") or {}).get("runtime_env") or {}
            ),
            "baseline_source": ((breakdown.get("recovery_details") or {}).get("baseline_reference") or {}).get(
                "source"
            ),
        },
        "llm_usage": {
            key: value
            for key, value in (breakdown.get("llm_usage") or {}).items()
            if key not in {"usage", "invocations", "reported_costs"}
        },
        "repositories": breakdown.get("repositories") or {},
        "reproduction": breakdown.get("reproduction") or {},
        "versions": breakdown.get("versions") or {},
        "warnings": breakdown.get("warnings") or [],
        "artifacts": {
            "patch_bundle": dict(breakdown.get("patch_bundle") or {}),
        },
    }


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _compatibility_summary(state: dict[str, Any]) -> dict[str, Any]:
    """Keep report facts compact; detailed preparation and manifests remain external."""
    day0 = state.get("day0") or {}

    def select_fields(record: dict[str, Any], *names: str) -> dict[str, Any]:
        return {name: record[name] for name in names if name in record}

    preparation = (state.get("mix_precision_search") or {}).get("preparation") or {}
    summary = {
        **select_fields(day0, "resolution", "independent_export_error"),
        "support": {
            name: select_fields(value, "status", "reason", "evidence")
            for name, value in (day0.get("support") or {}).items()
        },
        "enabled": bool((state.get("run_spec") or {}).get("day0_support", False)),
        "checkpoint_adaptation": dict(state.get("checkpoint_adaptation") or {}),
        "preparation": select_fields(preparation, "path", "sha256", "metadata_source", "export_route"),
        "attempts": [
            select_fields(
                attempt, "consumer", "implementation", "tag", "status", "reason", "manifest_path", "verification"
            )
            for attempt in day0.get("attempts") or []
        ],
        "artifacts": [
            select_fields(
                artifact,
                "path",
                "role",
                "selection_status",
                "simulation_score",
                "recipe",
                "validation",
                "export_route",
                "load_validation",
                "accuracy_validation",
            )
            for artifact in state.get("quantization_artifacts") or []
        ],
    }
    return {key: value for key, value in summary.items() if value}


def _render_day0(day0: dict[str, Any]) -> list[str]:
    if not day0:
        return []
    lines = ["", "## Model and Framework Compatibility", ""]
    lines.append(f"- Day 0 support enabled: `{bool(day0.get('enabled', False))}`.")
    for name, evidence in (day0.get("support") or {}).items():
        lines.append(
            f"- {name}: `{evidence.get('status', 'unknown')}` ({evidence.get('reason') or 'see structured evidence'})."
        )
    preparation_route = (day0.get("preparation") or {}).get("export_route")
    adaptation = day0.get("checkpoint_adaptation") or {}
    if adaptation:
        lines.append(
            f"- Checkpoint adaptation: `{adaptation.get('status')}`; data=`{adaptation.get('path') or 'not accepted'}`."
        )
    if preparation_route:
        lines.append(f"- Preparation export route: `{preparation_route}`.")
    artifacts = day0.get("artifacts") or []
    if artifacts:
        lines.extend(["", "Independent artifacts:", ""])
        for artifact in artifacts:
            lines.append(
                f"- `{artifact.get('path')}`: role=`{artifact.get('role')}`, "
                f"selection=`{artifact.get('selection_status')}`, "
                f"export route=`{artifact.get('export_route') or 'not_evaluated'}`, "
                f"load=`{(artifact.get('load_validation') or {}).get('status', 'not_evaluated')}`, "
                f"accuracy=`{(artifact.get('accuracy_validation') or {}).get('status', 'not_evaluated')}`, "
                f"simulation=`{'evaluated' if has_finite_measurements(artifact.get('simulation_score')) else 'not_evaluated'}`."
            )
    resolution = day0.get("resolution") or {}
    if resolution.get("status") in {"unsupported", "unknown"}:
        lines.extend(
            ["", "Resume the original session with `--retry-compatibility` after resolving the recorded failure."]
        )
    return lines


def _render_performance_target(performance: dict[str, Any]) -> list[str]:
    roofline = performance.get("roofline")
    estimate = f"`{roofline['gain']:.3f}x` ({roofline['method']} / {roofline['scope']})" if roofline else "Unavailable"
    lines = [f"- Roofline estimate: {estimate}."]
    if performance.get("target_gain") is not None:
        lines.append(f"- Effective target: `{performance['target_gain']:.3f}x` (`{performance.get('target_source')}`).")
    if performance.get("optimization_decision"):
        lines.append(
            f"- Kernel optimization: {performance['optimization_decision']}; {performance.get('optimization_reason')}."
        )
    gain = performance.get("final_gain", (performance.get("final") or {}).get("final_gain"))
    if performance.get("target_source") == "roofline_auto" and performance.get("target_met"):
        if roofline and gain is not None and gain < roofline["gain"]:
            lines.append("- Automatic stopping condition met; full roofline prediction has not been reached.")
    return lines


def render_final_markdown(final: dict[str, Any]) -> str:
    session = final.get("session") or {}
    accuracy = final.get("accuracy") or {}
    perf = final.get("performance") or {}
    opt = final.get("optimization") or {}
    quant = final.get("quantization") or {}
    runtime = (final.get("versions") or {}).get("runtime") or {}
    runtime_packages = runtime.get("packages") or {}
    accelerator = runtime.get("accelerator") or {}
    performance_status = perf.get("status") or "not_completed"

    def measured_metric(key: str, suffix: str = "") -> str:
        return "not_requested" if performance_status == "not_requested" else f"{_fmt(perf.get(key))}{suffix}"

    if performance_status == "not_requested":
        performance_summary = "- Performance: `not_requested`."
    elif performance_status == "measurement_failed":
        performance_summary = "- Performance: throughput measurement failed."
    elif performance_status == "not_evaluated":
        performance_summary = "- Performance: `not_evaluated`."
    else:
        performance_summary = (
            f"- Final gain: `{_fmt(perf.get('final_gain'))}x` "
            f"(target `{_fmt(perf.get('target_gain'))}x`, met={perf.get('target_met')})."
        )
        if perf.get("final_stack_verification") not in (None, "passed"):
            performance_summary += (
                f" Final fusion-stack verification: `{perf.get('final_stack_verification')}`; "
                "this gain comes from an earlier fusion receipt and is not verified for the final stack."
            )
    lines = [
        f"# Quark Quant-Perf Final Report — {session.get('session_id') or '(unknown)'}",
        "",
        "## Executive Summary",
        "",
        f"- Status: `{session.get('stop_reason') or 'unknown'}`.",
        f"- Winner: `{quant.get('winner')}`.",
        f"- Search: `{quant.get('search_status') or 'unknown'}` "
        f"(reason `{quant.get('termination_reason') or 'none'}`, "
        f"evaluated `{quant.get('total_configs_evaluated') or 0}`/"
        f"`{quant.get('total_configs_available') or 0}`).",
        f"- Simulation score: `{quant.get('simulation_status') or 'not_evaluated'}`.",
        f"- Real exported accuracy: `{accuracy.get('status') or 'not_evaluated'}`.",
        f"- Accuracy gap: `{_fmt(accuracy.get('gap'))}` "
        f"(threshold `{_fmt(accuracy.get('threshold'))}`, passed={accuracy.get('passed')}).",
        f"- Accuracy profile: `{accuracy.get('profile_id') or 'unknown'}` "
        f"(hash `{accuracy.get('profile_hash') or 'unknown'}`).",
        f"- Eval settings: `{accuracy.get('num_fewshot')}`-shot "
        f"`{accuracy.get('prompting_strategy') or 'unknown'}` "
        f"(source `{accuracy.get('settings_source') or 'unknown'}`).",
        performance_summary,
        *_render_performance_target(perf),
        *render_accuracy_diagnostics(accuracy.get("diagnostics", [])),
        f"- Winner export route: `{quant.get('export_route') or 'not_evaluated'}`.",
        f"- Retained kernel patches: `{opt.get('patches_retained', 0)}`.",
        f"- Recovery attempts: `{(final.get('recovery') or {}).get('attempt_count', 0)}`.",
        f"- Runtime: vLLM `{(runtime_packages.get('vllm') or {}).get('version') or 'unknown'}`, "
        f"PyTorch `{(runtime_packages.get('torch') or {}).get('version') or 'unknown'}`, "
        f"Transformers `{(runtime_packages.get('transformers') or {}).get('version') or 'unknown'}`, "
        f"ROCm `{accelerator.get('rocm') or 'unknown'}`.",
        "",
        "## Key Results",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Baseline GSM8K | {_fmt(accuracy.get('baseline'))} |",
        f"| Quantized GSM8K | {_fmt(accuracy.get('quantized'))} |",
        f"| Measurement baseline TPS | {measured_metric('baseline_tps')} |",
        f"| Final TPS | {measured_metric('final_tps')} |",
        f"| Direct measured multiplier | {measured_metric('measured_multiplier', 'x')} |",
        f"| Final gain | {measured_metric('final_gain', 'x')} |",
        f"| Quantization-only gain | {measured_metric('quant_only_gain', 'x')} |",
        f"| Kernel attempts | {opt.get('kernels_attempted', 0)} |",
        f"| Retained patches | {opt.get('patches_retained', 0)} |",
    ]
    lines.extend(_render_day0(final.get("day0") or {}))
    fusion = perf.get("kernel_fusion") or {}
    if fusion:
        lines.extend(["", f"Kernel fusion: **{fusion.get('status')}**. {fusion.get('reason', '')}"])
        if fusion.get("artifacts_dir"):
            lines.append(f"Fusion evidence directory: `{fusion['artifacts_dir']}`.")
    if perf.get("measurement_role") == "final_fusion_abba":
        lines.extend(
            [
                "",
                f"Measurement scope: {perf.get('measurement_attribution')}. "
                + (
                    "Aggregate final gain combines earlier-stage gain with the directly measured multiplier in this scope."
                    if perf.get("aggregate_gain_is_product")
                    else "Final gain is this directly measured fusion multiplier."
                ),
            ]
        )
    lines.extend(["", "## Repository Versions", ""])
    repositories = final.get("repositories") or {}
    if repositories:
        for role, repo in repositories.items():
            if repo:
                lines.append(f"- {role}: branch=`{repo.get('work_branch') or ''}`, commit=`{repo.get('head') or ''}`")
    else:
        lines.append("- No repository metadata recorded.")
    reproduction = final.get("reproduction") or {}
    commands = reproduction.get("commands") or {}
    lines.extend(["", "## Reproduce / Serve / Evaluate", ""])
    environment = reproduction.get("environment") or {}
    if environment:
        lines.append("Environment used by serving and benchmark commands:")
        lines.append("")
        lines.append("```bash")
        lines.extend(f"export {key}={shlex.quote(str(value))}" for key, value in sorted(environment.items()))
        lines.append("```")
    for label in ("original", "serve", "evaluate", "benchmark"):
        command = commands.get(label) or []
        if not command:
            continue
        lines.extend(
            [
                "",
                f"{label.capitalize()}:",
                "",
                "```bash",
                shlex.join(str(part) for part in command),
                "```",
            ]
        )
    replacements = reproduction.get("replace_before_running") or []
    if replacements:
        lines.extend(["", "Replace before running:", ""])
        lines.extend(f"- {item}" for item in replacements)
    patch_bundle = (final.get("artifacts") or {}).get("patch_bundle") or {}
    if patch_bundle:
        lines.extend(["", "Retained patch artifacts:", ""])
        lines.extend(f"- {role}: `{path}`" for role, path in patch_bundle.items())
    lines.extend(
        [
            "",
            "## Reports",
            "",
            "- Full structured breakdown: `../session_breakdown.json`",
            "- Full technical report: `../session_report.md`",
        ]
    )
    warnings = final.get("warnings") or []
    if warnings:
        lines.extend(["", "## Data Quality Notes", ""])
        lines.extend(f"- {w}" for w in warnings[:10])
    lines.extend(render_usage_summary(final.get("llm_usage") or {}))
    return "\n".join(lines).rstrip() + "\n"


def render_session_markdown(breakdown: dict[str, Any]) -> str:
    session = breakdown.get("session") or {}
    workload = breakdown.get("workload") or {}
    final = breakdown.get("final") or {}
    lines = [
        f"# Quark Quant-Perf Session Report — {session.get('session_id') or '(unknown)'}",
        "",
        "## Executive Summary",
        "",
        f"- Stop reason: `{session.get('stop_reason')}`.",
        f"- Terminal stage: `{session.get('terminal_stage')}`.",
        f"- Target met: `{final.get('target_met')}`.",
        "",
        "## Session & Workload",
        "",
        f"- Model: `{workload.get('model')}`",
        f"- Framework: `{workload.get('framework')}`",
        f"- GPU: `{workload.get('gpu_type')}` / `{workload.get('gpu_arch')}`",
        f"- Shape: TP={workload.get('tp')}, ISL={workload.get('isl')}, "
        f"OSL={workload.get('osl')}, concurrency={workload.get('benchmark_concurrency')}",
        "",
        "## Repositories & Versions",
        "",
        "| Role | Path | Original branch | Work branch | HEAD | Dirty |",
        "|---|---|---|---|---|---|",
    ]
    for role, repo in (breakdown.get("repositories") or {}).items():
        if not repo:
            continue
        lines.append(
            f"| {role} | `{repo.get('path') or ''}` | "
            f"`{repo.get('original_branch') or ''}` | "
            f"`{repo.get('work_branch') or ''}` | "
            f"`{repo.get('head') or ''}` | {repo.get('worktree_dirty')} |"
        )
    lines.extend(_render_day0(breakdown.get("day0") or {}))
    runtime = (breakdown.get("versions") or {}).get("runtime") or {}
    accelerator = runtime.get("accelerator") or {}
    lines.extend(
        [
            "",
            "## Runtime Environment",
            "",
            *(
                [
                    "Torch, Transformers, vLLM, Quark and AITER describe the execution runtime; "
                    "other host, tool and package details describe the initial process.",
                    "",
                ]
                if runtime.get("initial_inventory")
                else []
            ),
            f"- Python: `{runtime.get('python') or 'unknown'}`",
            f"- Platform: `{runtime.get('platform') or 'unknown'}`",
            f"- ROCm: `{accelerator.get('rocm') or 'unknown'}`",
            f"- CUDA: `{accelerator.get('cuda') or 'unknown'}`",
            f"- GPUs: `{', '.join(accelerator.get('gpu_models') or []) or 'unknown'}`",
            "",
            "| Package | Version | Import origin | Source revision |",
            "|---|---|---|---|",
        ]
    )
    for name, package in (runtime.get("packages") or {}).items():
        lines.append(
            f"| {name} | `{package.get('version') or 'not installed'}` | "
            f"`{package.get('origin') or ''}` | "
            f"`{package.get('git_description') or package.get('git_sha') or ''}` |"
        )
    lines.extend(
        [
            "",
            "## Quantization Search",
            "",
            f"- Winner export route: `{(breakdown.get('quantization_search') or {}).get('export_route') or 'not_evaluated'}`",
            f"- Winner: `{(breakdown.get('quantization_search') or {}).get('winner')}`",
            f"- Status: `{(breakdown.get('quantization_search') or {}).get('status') or 'unknown'}`",
            f"- Simulation score: `{(breakdown.get('quantization_search') or {}).get('simulation_status') or 'not_evaluated'}`",
            f"- Termination reason: "
            f"`{(breakdown.get('quantization_search') or {}).get('termination_reason') or 'none'}`",
            f"- Candidates evaluated: `{(breakdown.get('quantization_search') or {}).get('total_configs_evaluated') or 0}`",
            f"- Candidate order: `{(breakdown.get('quantization_search') or {}).get('candidate_order_source') or 'unknown'}`",
            f"- Candidate cursor: `{(breakdown.get('quantization_search') or {}).get('candidate_cursor') or 0}`",
            "",
            "| # | Configuration | Search metrics | Status |",
            "|---:|---|---|---|",
        ]
    )
    for index, entry in enumerate(
        (breakdown.get("quantization_search") or {}).get("candidate_queue") or [],
        1,
    ):
        lines.append(
            f"| {index} | `{entry.get('config')}` | "
            f"`{entry.get('search_metrics') or {}}` | "
            f"{entry.get('status') or 'unknown'} |"
        )
    lines.extend(_render_search_roofline_table(breakdown.get("quantization_search") or {}))
    lines.extend(
        [
            "",
            "## Accuracy",
            "",
            f"- Real exported accuracy: `{(breakdown.get('accuracy') or {}).get('status') or 'not_evaluated'}`",
            f"- Profile: `{((breakdown.get('accuracy') or {}).get('profile') or {}).get('profile_id') or 'unknown'}`",
            f"- Profile hash: `{((breakdown.get('accuracy') or {}).get('profile') or {}).get('profile_hash') or 'unknown'}`",
            *render_accuracy_diagnostics((breakdown.get("accuracy") or {}).get("diagnostics", [])),
            "",
            "| Attempt | Baseline | Quantized | Gap | Passed |",
            "|---:|---:|---:|---:|---|",
        ]
    )
    for i, attempt in enumerate((breakdown.get("accuracy") or {}).get("attempts") or [], 1):
        lines.append(
            f"| {i} | {_fmt(attempt.get('baseline'))} | "
            f"{_fmt(attempt.get('quantized'))} | {_fmt(attempt.get('gap'))} | "
            f"{attempt.get('passed')} |"
        )
    lines.extend(
        [
            "",
            "## Performance Results",
            "",
            f"- Status: `{(breakdown.get('performance') or {}).get('status') or 'not_completed'}`",
            *_render_performance_target(breakdown.get("performance") or {}),
            "",
            "| Role | Baseline TPS | Quantized/Final TPS | Gain |",
            "|---|---:|---:|---:|",
        ]
    )
    for measurement in (breakdown.get("performance") or {}).get("measurements") or []:
        lines.append(
            f"| {measurement.get('role') or 'measurement'} | "
            f"{_fmt(measurement.get('baseline_tps'))} | "
            f"{_fmt(measurement.get('final_tps', measurement.get('quantized_tps')))} | "
            f"{_fmt(measurement.get('gain'))}x |"
        )
    lines.extend(
        [
            "",
            "## Capability Summary",
            "",
            "| Capability | Status | Attempts | Retained |",
            "|---|---|---:|---:|",
        ]
    )
    for name, capability in (breakdown.get("capability_summary") or {}).items():
        lines.append(
            f"| {name} | {capability.get('status') or '—'} | "
            f"{capability.get('attempts', 0)} | "
            f"{capability.get('retained', '—')} |"
        )
    lines.extend(["", "## Repair Journey", ""])
    repairs = breakdown.get("repair_journey") or []
    if repairs:
        lines.extend(
            [
                "| Failure class | Target | Status | Candidate | Rounds | Generation (s) | Verification (s) | Total (s) |",
                "|---|---|---|---|---:|---:|---:|---:|",
            ]
        )
        for repair in repairs:
            attempts = repair.get("attempts") or []
            generation = [attempt["generation_seconds"] for attempt in attempts if "generation_seconds" in attempt]
            verification = [
                attempt["verification_seconds"] for attempt in attempts if "verification_seconds" in attempt
            ]
            lines.append(
                f"| {repair.get('failure_class') or '—'} | "
                f"{repair.get('target_role') or '—'} | "
                f"{repair.get('status') or '—'} | "
                f"`{repair.get('candidate_id') or ''}` | "
                f"{_fmt(repair.get('rounds'))} | "
                f"{_fmt(sum(generation) if generation else None, 2)} | "
                f"{_fmt(sum(verification) if verification else None, 2)} | "
                f"{_fmt(repair.get('elapsed_seconds'), 2)} |"
            )
    else:
        lines.append("_No repair journey recorded._")
    lines.extend(["", "## Knowledge and LLM Audit", ""])
    knowledge = breakdown.get("knowledge") or {}
    queries = knowledge.get("queries") or []
    experience = knowledge.get("experience_capture") or {}
    recorded = sum(
        int(experience.get(key) or 0)
        for key in (
            "quantization",
            "repair",
            "kernel_optimization",
        )
    )
    llm_calls = breakdown.get("llm_calls") or []
    lines.append(f"- Knowledge queries: `{len(queries)}`")
    lines.append(f"- Runtime experiences recorded: `{recorded}`")
    lines.append(f"- Reviewable experiences: `{int(experience.get('reviewable') or 0)}`")
    lines.append(f"- LLM calls recorded: `{len(llm_calls)}`")
    lines.extend(["", "## Kernel Optimization", ""])
    journeys = breakdown.get("kernel_journey") or []
    if journeys:
        lines.extend(
            [
                "| Kernel | Source | Resolution | Outcome | Execution | Compile | Correctness | Micro speedup | E2E decision |",
                "|---|---|---|---|---|---|---|---:|---|",
            ]
        )
        for item in journeys:
            attempts = item.get("backend_attempts") or []
            attempt = attempts[-1] if attempts else {}
            speedup = attempt.get("micro_speedup")
            mapping = item.get("source_mapping") or {}
            source = mapping.get("source_file") or mapping.get("generated_source_file") or ""
            resolution = " / ".join(
                value
                for value in (
                    str(mapping.get("method") or ""),
                    str(mapping.get("confidence") or ""),
                )
                if value
            )
            if mapping.get("retryable"):
                resolution = f"{resolution} (retryable)".strip()
            execution = attempt.get("execution_status") or "—"
            if attempt.get("error"):
                execution += ": " + str(attempt["error"]).replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| `{item.get('name') or item.get('kernel_id')}` | "
                f"`{source}` | "
                f"{resolution or '—'} | "
                f"{item.get('outcome') or '—'} | "
                f"{execution} | "
                f"{attempt.get('compile_passed')} | "
                f"{attempt.get('correctness_passed')} | "
                f"{_fmt(speedup) + 'x' if speedup is not None else '—'} | "
                f"{(item.get('e2e') or {}).get('decision') or '—'} |"
            )
    else:
        lines.append("_No kernel optimization journey recorded._")
    lines.extend(["", "## Retain Trials", ""])
    retain_trials = breakdown.get("retain_trials") or []
    if retain_trials:
        lines.extend(
            [
                "| Kernel | Mode | Accuracy gap | TPS | Gain | Incremental | Effective floor | "
                "Initial decision | Final decision | Reason |",
                "|---|---|---:|---:|---:|---:|---:|---|---|---|",
            ]
        )
        for trial in retain_trials:
            lines.append(
                f"| `{trial.get('kernel_id') or ''}` | "
                f"{trial.get('mode') or '—'} | "
                f"{_fmt(trial.get('accuracy_gap'))} | "
                f"{_fmt(trial.get('throughput_tps'))} | "
                f"{_fmt(trial.get('gain'))}x | "
                f"{_fmt(trial.get('incremental_multiplier'))}x | "
                f"{_fmt(trial.get('effective_keep_floor'))} | "
                f"{trial.get('decision') or '—'} | "
                f"{trial.get('final_decision') or trial.get('decision') or '—'} | "
                f"{trial.get('reason') or '—'} |"
            )
    else:
        lines.append("_No final retain trials recorded._")
    attribution = breakdown.get("attribution") or {}
    lines.extend(
        [
            "",
            "## Gain Attribution",
            "",
            f"- Method: `{attribution.get('method') or 'missing'}`",
            f"- Quantization gain: `{_fmt(attribution.get('quantization_gain'))}x`",
            f"- Final gain: `{_fmt(attribution.get('final_gain'))}x`",
            f"- Kernel incremental multiplier: `{_fmt(attribution.get('kernel_incremental_multiplier'))}x`",
            f"- Retained kernel patches: `{attribution.get('kernel_retained_count', 0)}`",
        ]
    )
    lines.extend(["", "## Phase Timeline", ""])
    for event in breakdown.get("phase_timeline") or []:
        lines.append(f"- `{event.get('ts') or ''}` `{event.get('action') or ''}`: {event.get('status') or ''}")
    lines.extend(["", "## Source Artifacts", ""])
    for key, value in (breakdown.get("source_files") or {}).items():
        lines.append(f"- {key}: `{value}`")
    lines.extend(["", "## Data Provenance", ""])
    provenance = breakdown.get("data_provenance") or []
    if provenance:
        lines.extend(
            [
                "| Source | Found | Kind | Size | Path |",
                "|---|---|---|---:|---|",
            ]
        )
        for item in provenance:
            lines.append(
                f"| {item.get('source')} | {item.get('found')} | "
                f"{item.get('kind')} | {_fmt(item.get('size_bytes'), 0)} | "
                f"`{item.get('path')}` |"
            )
    else:
        lines.append("_No provenance records._")
    warnings = breakdown.get("warnings") or []
    if warnings:
        lines.extend(["", "## Data Quality Notes", ""])
        lines.extend(f"- {w}" for w in warnings)
    lines.extend(render_usage_summary(breakdown.get("llm_usage") or {}))
    return "\n".join(lines).rstrip() + "\n"


def write_final_artifacts(
    spec: Spec,
    state: dict[str, Any],
    package: DeployPackage,
) -> dict[str, str]:
    """Atomically write FINAL-stage artifacts and return their paths."""
    session_dir = Path(spec.session_dir).resolve()
    reports_dir = session_dir / "reports"
    breakdown_path = session_dir / "session_breakdown.json"
    session_md_path = session_dir / "session_report.md"
    final_json_path = reports_dir / "final.json"
    final_md_path = reports_dir / "final.md"

    paths = {
        "final_json": str(final_json_path),
        "final_md": str(final_md_path),
        "llm_usage_json": str(reports_dir / "llm_usage.json"),
        "llm_usage_md": str(reports_dir / "llm_usage.md"),
        "session_breakdown_json": str(breakdown_path),
        "session_report_md": str(session_md_path),
    }
    kernel_provenance = Path(str(state.get("kernel_provenance_artifact") or session_dir / "kernel_provenance.json"))
    kernel_resolution = session_dir / "kernel_source_resolution.json"
    if kernel_provenance.is_file():
        paths["kernel_provenance_json"] = str(kernel_provenance.resolve())
    if kernel_resolution.is_file():
        paths["kernel_source_resolution_json"] = str(kernel_resolution.resolve())
    report_state = copy.deepcopy(state)
    terminal_stage = report_state.get("terminal_stage") or report_state.get("stage") or ""
    report_state["stage"] = terminal_stage
    report_state["reporting"] = {
        "status": "complete",
        "paths": dict(paths),
        "error": "",
    }
    timeline = report_state.setdefault("phase_timeline", [])
    if not timeline or not (timeline[-1].get("action") == "final" and timeline[-1].get("status") == "complete"):
        timeline.append(
            {
                "ts": _utc_now(),
                "action": "final",
                "status": "complete",
                "paths": dict(paths),
            }
        )
    report_package = copy.deepcopy(package)
    report_package.report_status = "complete"
    report_package.report_paths = dict(paths)
    breakdown = build_session_breakdown(spec, report_state, report_package)
    breakdown["report_artifacts"] = dict(paths)
    final = build_final_summary(breakdown)
    final["artifacts"] = paths

    _atomic_write_text(
        breakdown_path,
        json.dumps(breakdown, indent=2, sort_keys=True, default=str),
    )
    _atomic_write_text(
        final_json_path,
        json.dumps(final, indent=2, sort_keys=True, default=str),
    )
    _atomic_write_text(reports_dir / "llm_usage.json", json.dumps(breakdown["llm_usage"], indent=2, sort_keys=True))
    _atomic_write_text(reports_dir / "llm_usage.md", render_usage_markdown(breakdown["llm_usage"]))
    _atomic_write_text(final_md_path, render_final_markdown(final))
    _atomic_write_text(session_md_path, render_session_markdown(breakdown))
    return paths
