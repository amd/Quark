#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Quark public-API adapter for module-level mixed-precision search.

Quark owns candidate generation, Roofline traversal, fake-quant evaluation,
and winner selection.  Quark Quant-Perf owns durable session state, exported-model
accuracy validation, candidate fallback, and the rest of the managed pipeline.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import os
import shutil
import traceback
from copy import deepcopy
from dataclasses import asdict, is_dataclass, replace
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from quark.experimental.torch.mix_precision import get_default_search_modes, get_hardware_info
from quark.experimental.torch.mix_precision.checkpoint_metadata import checkpoint_source_stamp
from quark.experimental.torch.mix_precision.vllm_args import VLLM_ARGS_VERSION, decode_benchmark_args, parse_vllm_args
from quark.experimental.torch.quant_perf.evaluation.preparation import DEADLINE_ENV, prepared_executor_backend
from quark.experimental.torch.quant_perf.quantize.artifacts import validate_quant_checkpoint
from quark.experimental.torch.quant_perf.session.persistence import write_json_atomic
from quark.experimental.torch.quant_perf.session.progress import write_progress
from quark.experimental.torch.quant_perf.session.spec import Checkpoint, Spec, StageError

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from quark.experimental.torch.mix_precision.export_plan import ExportPlan

_SEARCH_STATE_VERSION = 2
_CANDIDATE_ORDER_SOURCE = "quark_reverse_evaluation_order"

_GEMMA4_NATIVE_EXCLUDES = (
    "*vision_tower*",
    "*embed_vision*",
    "*audio_tower*",
    "*embed_audio*",
    "*router*",
)


def _mix_precision_api() -> SimpleNamespace:
    """Load only Quark's supported mix-precision public surface."""
    module = importlib.import_module("quark.experimental.torch.mix_precision")
    missing = [name for name in ("MixPrecisionConfig", "MixPrecisionQuantizer") if not hasattr(module, name)]
    if missing:
        raise ImportError("Quark mix_precision public API is missing: " + ", ".join(missing))
    return SimpleNamespace(
        MixPrecisionConfig=module.MixPrecisionConfig,
        MixPrecisionQuantizer=module.MixPrecisionQuantizer,
    )


def _hardware_target(gpu_type: str) -> str:
    try:
        return get_hardware_info(gpu_type).quantization_target
    except ValueError as exc:
        raise ValueError(f"Unknown gpu_type {gpu_type!r}") from exc


def _resolve_layer_precision_candidates(
    explicit: list[str] | None,
    hardware: str | Enum,
) -> list[str]:
    if explicit:
        return list(explicit) if "native" in explicit else ["native", *explicit]
    try:
        return list(get_default_search_modes(hardware))
    except ValueError as exc:
        raise ValueError(f"Unsupported Quark hardware target {hardware!r}") from exc


def _search_runtime_args(spec: Spec | Any) -> list[str]:
    from quark.experimental.torch.mix_precision.run_helpers import resolve_search_memory_args

    args, memory = resolve_search_memory_args(
        spec.search_vllm_args, getattr(spec, "search_gpu_memory_utilization", None)
    )
    args.append(f"--gpu-memory-utilization={memory}")
    return args


def _search_context_args(spec: Spec, config: Any, args: list[str]) -> list[str]:
    """Size search for its actual requests, independently of formal evaluation."""
    from vllm.tokenizers import get_tokenizer

    from quark.experimental.torch.mix_precision.eval import _build_gsm8k_prompts
    from quark.experimental.torch.mix_precision.vllm_args import validate_context_length

    options = spec.vllm_engine_options
    tokenizer_revision = options.get("tokenizer_revision")
    if tokenizer_revision is None:
        tokenizer_revision = options.get("revision")
    tokenizer = get_tokenizer(
        options.get("tokenizer") or spec.base_model,
        trust_remote_code=bool(options.get("trust_remote_code", False)),
        revision=tokenizer_revision,
        tokenizer_mode=options.get("tokenizer_mode", "auto"),
    )
    prompts, _, _ = _build_gsm8k_prompts(min(config.eval_num_samples, 1319))
    minimum = max(
        config.calib_seq_len, max((len(tokenizer.encode(p)) for p in prompts), default=0) + config.eval_max_new_tokens
    )
    validate_context_length(options, minimum)
    return args if "max_model_len" in options else [*args, "--max-model-len", str(minimum)]


def search_prepared_executor(runtime_args: list[str]) -> str | None:
    """Wrap local execution while preserving explicit remote/custom executors."""
    # Keep runtime dependencies out of CLI/status imports.
    from quark.experimental.torch.mix_precision.moe_backend import split_moe_backend_args

    engine_args, _ = split_moe_backend_args(runtime_args)
    options = parse_vllm_args(engine_args)
    backend = options.get("distributed_executor_backend")
    if (
        backend not in {None, "mp", "uni"}
        or any(options.get(key, 1) != 1 for key in ("pipeline_parallel_size", "data_parallel_size", "nnodes"))
        or options.get("data_parallel_backend", "mp") != "mp"
    ):
        return None
    return prepared_executor_backend(options)


def _search_failure(error: Exception) -> StageError:
    """Preserve native errors; add conditional guidance only for an explicit OOM."""
    from quark.experimental.torch.mix_precision.run_helpers import is_out_of_memory

    oom = is_out_of_memory(error)
    message = f"{error}\nSearch stopped."
    if oom:
        message += (
            " Check GPU occupancy and the failing allocation in the traceback. "
            "For calibration/evaluation OOM, a new session with lower --search-gpu-memory-utilization "
            "may leave more room for temporary allocations. This does not reduce model-weight storage."
        )
    return StageError(
        "quantize",
        message,
        code="search_out_of_memory" if oom else "search_execution_failed",
        diagnostic=traceback.format_exc(),
    )


def _effective_exclude_patterns(
    spec: Spec | Any,
) -> list[str] | None:
    patterns = list(spec.exclude_layers or [])
    has_quant_perf_additions = bool(patterns) or spec.model_arch == "gemma4"
    if has_quant_perf_additions and "lm_head" not in patterns:
        patterns.append("lm_head")
    if spec.model_arch == "gemma4":
        for pattern in _GEMMA4_NATIVE_EXCLUDES:
            if pattern not in patterns:
                patterns.append(pattern)
    return patterns or None


def _kv_cache_quant(kv_cache_precision_candidates: list[str]) -> bool:
    modes = set(kv_cache_precision_candidates)
    if modes == {"native"}:
        return False
    if modes == {"native", "fp8"}:
        return True
    if modes == {"fp8"}:
        raise ValueError(
            "Quark's current public mix-precision API cannot express an "
            "fp8-only KV-cache search; use native or native+fp8"
        )
    raise ValueError("Unsupported KV-cache search modes: " + ", ".join(sorted(modes)))


def _build_mix_precision_config_kwargs(spec: Spec | Any) -> dict[str, Any]:
    hardware = _hardware_target(spec.gpu_type)
    profile_args = (
        list(spec.inference_vllm_args) if getattr(spec, "roofline_method", "op_roofline") == "profile_roofline" else []
    )
    profile_env = None
    if getattr(spec, "roofline_method", "op_roofline") == "profile_roofline":
        from quark.experimental.torch.quant_perf.landing.vllm_adapter import configure_serving_environment
        from quark.experimental.torch.quant_perf.runtime.backends import ROOFLINE_NATIVE_ENV

        env = dict(os.environ)
        for key, value in json.loads(env.pop(ROOFLINE_NATIVE_ENV, "{}")).items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
        options = parse_vllm_args(profile_args)
        moe_backend = str(options.get("moe_backend", ""))
        backend = configure_serving_environment(env, spec.base_model, moe_backend)
        profile_args = decode_benchmark_args(
            profile_args,
            isl=spec.isl,
            osl=spec.osl,
            tp=spec.tp,
            concurrency=spec.bench_concurrency,
            gpu_memory_utilization=spec.vllm_gpu_memory_utilization,
            max_num_seqs=spec.vllm_max_num_seqs,
            trust_remote_code=spec.vllm_trust_remote_code,
            kv_cache_dtype=spec.requested_vllm_kv_cache_dtype or "auto",
            moe_backend=(moe_backend or "aiter") if moe_backend or backend == "flydsl" else "",
        ).to_cli()
        profile_env = {key: env.get(key) for key in set(os.environ) | set(env) if env.get(key) != os.environ.get(key)}
    search_num_samples = getattr(spec, "search_gsm8k_num_samples", None)
    if search_num_samples is None:
        search_num_samples = spec.gsm8k_num_samples
    return {
        "granularity": "module",
        "hardware": hardware,
        # Preparation's first-decode signal requires this generating baseline.
        # Keep baseline evaluation enabled when changing search configuration.
        "eval_metrics": ["gsm8k"],
        "eval_threshold": 1.0 + float(spec.accuracy_gap),
        "eval_num_samples": int(search_num_samples),
        "eval_max_new_tokens": 256,
        "num_calib_samples": int(spec.num_calib_data),
        "calib_seq_len": int(spec.calib_seqlen),
        "exclude_patterns": _effective_exclude_patterns(spec),
        "max_configs": (None if int(spec.max_search_candidates) == 0 else int(spec.max_search_candidates)),
        **(
            {"initial_config": spec.initial_search_config}
            if getattr(spec, "initial_search_config", None) is not None
            else {}
        ),
        "early_stop": False,
        "search_modes": _resolve_layer_precision_candidates(
            spec.layer_precision_candidates,
            hardware,
        ),
        "kv_cache_quant": _kv_cache_quant(spec.kv_cache_precision_candidates),
        "file2file_quantization": bool(getattr(spec, "file2file_export", False)),
        "hf_trust_remote_code": bool(getattr(spec, "hf_trust_remote_code", True)),
        "checkpoint_adapter_path": getattr(getattr(spec, "runtime", None), "checkpoint_adapter_path", ""),
        "use_model_weight_name_mapper": bool(getattr(spec, "day0_support", False)),
        "roofline_method": getattr(spec, "roofline_method", "op_roofline"),
        "roofline_scenario": {
            "gpu_type": get_hardware_info(hardware).roofline_gpu_type,
            "num_gpus": spec.tp,
            "batch_size": spec.bench_concurrency,
            "isl": spec.isl,
            "osl": spec.osl,
            "include_prefill": False,
            "kv_cache_dtype": "auto",
        },
        **(
            {
                "roofline_profile_dir": str(Path(spec.session_dir) / "baseline_roofline"),
                "roofline_runtime_args": profile_args,
                "roofline_runtime_env": profile_env,
                **(
                    {
                        "roofline_kv_analysis_provider": "quark.experimental.torch.quant_perf.evaluation.kv_cache_analysis:analyze_profile_kv_cache",
                        "roofline_kv_analysis_options": {
                            "output_dir": str(Path(spec.session_dir) / "baseline_roofline" / "kv_cache"),
                            "model_path": spec.base_model,
                            "session_dir": spec.session_dir,
                            "framework_repo": getattr(
                                spec, "active_framework_repo", getattr(spec, "framework_repo", "")
                            ),
                            "kernel_repo": getattr(spec, "active_kernel_repo", getattr(spec, "kernel_repo", "")),
                        },
                    }
                    if _kv_cache_quant(spec.kv_cache_precision_candidates)
                    else {}
                ),
            }
            if getattr(spec, "roofline_method", "op_roofline") == "profile_roofline"
            else {}
        ),
    }


def _flydsl_dense_mxfp4_available() -> bool:
    try:
        import aiter
        from aiter.ops.flydsl.utils import is_flydsl_available
    except (ImportError, AttributeError):
        return False
    return bool(
        is_flydsl_available()
        and hasattr(aiter, "flydsl_gemm_a4w4_dynamic")
        and hasattr(aiter, "prepare_flydsl_gemm_mxfp4_weight")
    )


def _validate_runtime_capabilities(
    spec: Spec | Any,
    config_kwargs: dict[str, Any],
) -> None:
    modes = set(config_kwargs["search_modes"])
    if spec.mxfp4_gemm_backend == "flydsl" and "mxfp4" in modes and not _flydsl_dense_mxfp4_available():
        raise StageError(
            "quantize",
            "FlyDSL dense MXFP4 was requested but the active AITER runtime "
            "does not expose its required A4W4 entry points",
            code="missing_flydsl_dense_mxfp4",
        )


def _plain(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


def _serialize_search_result(result: Any) -> dict[str, Any]:
    return {
        "best_config": _plain(result.best_config),
        "all_results": [
            {
                "config": _plain(row.config),
                "metrics": _plain(row.metrics),
                "relative_change": _plain(row.relative_change),
                "is_valid": bool(row.is_valid),
                "rank": int(row.rank),
                "roofline": _plain(getattr(row, "roofline", None)),
            }
            for row in result.all_results
        ],
        "baseline_metrics": _plain(result.baseline_metrics),
        "baseline_roofline": _plain(getattr(result, "baseline_roofline", None)),
        "roofline_context": _plain(getattr(result, "roofline_context", {})),
        "total_configs_evaluated": int(result.total_configs_evaluated),
        "total_configs_available": int(result.total_configs_available),
        "search_time_seconds": float(result.search_time_seconds),
        "granularity": _plain(result.granularity),
        "hardware": _plain(result.hardware),
        "resolved_hf_trust_remote_code": getattr(result, "resolved_hf_trust_remote_code", None),
    }


def _candidate_queue_from_result(result: Any) -> list[dict[str, Any]]:
    best = _plain(result.best_config)
    if not isinstance(best, dict):
        return []

    from quark.experimental.torch.quant_perf.evaluation.gate import has_finite_measurements

    rows = [
        {
            "config": _plain(row.config),
            "search_metrics": _plain(row.metrics),
            "relative_change": _plain(row.relative_change),
            "quark_rank": int(row.rank),
            **(
                {"predicted_speedup": row.roofline.predicted_speedup}
                if getattr(row, "roofline", None) is not None
                and getattr(row.roofline, "source", "op_roofline") == "profile_roofline"
                else {}
            ),
            "status": "pending",
        }
        for row in result.all_results
        if row.is_valid and isinstance(_plain(row.config), dict) and has_finite_measurements(*row.metrics.values())
    ]
    by_config = {_config_key(row["config"]): row for row in rows}
    if rows and all(row.get("predicted_speedup") is not None for row in rows):
        rows.sort(key=lambda row: row["predicted_speedup"])
    best_row = by_config.get(_config_key(best))
    if best_row is None:
        return []
    queue = [best_row]
    seen = {_config_key(best)}
    for row in reversed(rows):
        key = _config_key(row["config"])
        if key in seen:
            continue
        seen.add(key)
        queue.append(row)
    return queue


def _persist_search_progress(
    spec: Spec | Any,
    ckpt: Checkpoint | Any,
    result: Any,
) -> None:
    search_state = _search_state(ckpt.state)
    search_state.update(
        {
            "schema_version": _SEARCH_STATE_VERSION,
            "status": "running",
            "termination_reason": "",
            "result": _serialize_search_result(result),
            "candidate_queue": _candidate_queue_from_result(result),
            "candidate_cursor": 0,
        }
    )
    ckpt.save()
    write_progress(
        spec.session_dir,
        stage="quantize",
        stage_detail=(
            "Quark public mixed-precision search "
            f"({result.total_configs_evaluated}/{result.total_configs_available} candidates evaluated)"
        ),
    )


def _config_key(config: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(config.items()))


def _new_search_state() -> dict[str, Any]:
    return {
        "schema_version": _SEARCH_STATE_VERSION,
        "status": "pending",
        "api": "quark.experimental.torch.mix_precision",
        "config": {},
        "result": {},
        "candidate_queue": [],
        "candidate_cursor": 0,
        "candidate_order_source": _CANDIDATE_ORDER_SOURCE,
        "termination_reason": "",
    }


def _search_state(state: dict[str, Any]) -> dict[str, Any]:
    current = state.get("mix_precision_search")
    if not isinstance(current, dict):
        current = _new_search_state()
        state["mix_precision_search"] = current
    for key, value in _new_search_state().items():
        current.setdefault(key, value)
    return current


def _current_candidate(
    search_state: dict[str, Any],
) -> dict[str, Any] | None:
    queue = search_state.get("candidate_queue") or []
    cursor = int(search_state.get("candidate_cursor") or 0)
    while 0 <= cursor < len(queue) and isinstance(queue[cursor], dict) and queue[cursor].get("status") == "skipped":
        cursor += 1
        search_state["candidate_cursor"] = cursor
    if cursor < 0 or cursor >= len(queue):
        return None
    entry = queue[cursor]
    return entry if isinstance(entry, dict) else None


def has_resumable_search_candidate(state: dict[str, Any]) -> bool:
    """Whether a finished screening budget has a persisted export candidate."""
    search_state = state.get("mix_precision_search") or {}
    result = search_state.get("result") or {}
    available = result.get("total_configs_available") or 0
    limit = (search_state.get("config") or {}).get("max_configs") or available
    exhausted_after_failure = (
        search_state.get("status") == "failed"
        and search_state.get("termination_reason") == "search_execution_failed"
        and min(limit, available) > 0
        and result.get("total_configs_evaluated", 0) >= min(limit, available)
    )
    if search_state.get("status") not in {"completed", "partial_timeout"} and not exhausted_after_failure:
        return False
    entry = _current_candidate(search_state)
    return entry is not None and isinstance(entry.get("config"), dict)


def can_resume_failed_search(spec: Spec, state: dict[str, Any]) -> bool:
    """Resume an exhausted failed search only under the same search request."""
    search = state.get("mix_precision_search") or {}
    return (
        search.get("status") == "failed"
        and has_resumable_search_candidate(state)
        and _same_search_request(search.get("config") or {}, _build_mix_precision_config_kwargs(spec))
        and search.get("runtime_args") == _search_runtime_args(spec)
    )


def restore_search_budget(spec: Spec, state: dict[str, Any], *, explicit: bool) -> Spec:
    """Keep the executed cap; changing an exportable search requires a new session."""
    search = state.get("mix_precision_search") or {}
    config = search.get("config") or {}
    executed = (
        config["max_configs"] if "max_configs" in config else (state.get("run_spec") or {}).get("max_search_candidates")
    )
    if executed is None and "max_configs" not in config:
        return spec
    executed = 0 if executed is None else executed
    exportable = search.get("status") == "completed" or has_resumable_search_candidate(
        {"mix_precision_search": dict(search)}
    )
    if explicit and spec.max_search_candidates != executed and exportable:
        raise ValueError("Changing the budget of a completed or exportable search requires a new session")
    return spec if explicit else replace(spec, max_search_candidates=executed)


def load_search_preparation(state: dict[str, Any]) -> dict[str, Any]:
    """Read immutable preparation facts, including the legacy inline representation."""
    reference = (state.get("mix_precision_search") or {}).get("preparation") or {}
    if not reference.get("sha256"):
        return reference
    preparation = json.loads(Path(reference["path"]).read_text())
    payload = json.dumps(_plain(preparation), sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(payload).hexdigest() != reference["sha256"]:
        raise ValueError("Persisted search preparation content does not match its hash")
    return preparation


def _persist_preparation(ckpt: Checkpoint, preparation: dict[str, Any], session_dir: str) -> None:
    payload = _plain(preparation)
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    path = (Path(session_dir) / "search" / f"preparation-{digest}.json").resolve()
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json_atomic(path, payload)
    ckpt.state.setdefault("mix_precision_search", {})["preparation"] = {
        "path": str(path),
        "sha256": digest,
        **{
            key: payload[key]
            for key in (
                "model_path",
                "source_stamp",
                "request",
                "input_runtime_args",
                "metadata_source",
                "export_route",
            )
            if key in payload
        },
    }
    ckpt.save()


def _prioritize_minimal_change_candidate(
    search_state: dict[str, Any],
    *,
    reference_config: dict[str, Any],
    start_index: int,
) -> None:
    queue = search_state.get("candidate_queue") or []
    pending = [
        (index, entry)
        for index, entry in enumerate(queue[start_index:], start=start_index)
        if isinstance(entry, dict) and entry.get("status") == "pending" and isinstance(entry.get("config"), dict)
    ]
    if not pending:
        return
    selected_index, _ = min(
        pending,
        key=lambda item: (
            sum(
                reference_config.get(key) != item[1]["config"].get(key)
                for key in reference_config.keys() | item[1]["config"].keys()
            ),
            item[0],
        ),
    )
    queue[start_index], queue[selected_index] = queue[selected_index], queue[start_index]


def advance_search_candidate(
    state: dict[str, Any],
    *,
    attempt: dict[str, Any],
    prefer_minimal_change: bool = False,
) -> dict[str, Any] | None:
    """Reject the exported candidate and return the next pending config.

    ``best_candidate`` continues to describe the checkpoint currently stored
    on disk. It is updated only after the next candidate exports successfully.
    """
    search_state = _search_state(state)
    entry = _current_candidate(search_state)
    if entry is None:
        return None
    rejected_config = entry.get("config")
    entry["status"] = "rejected"
    entry["real_gate"] = _plain(attempt)
    next_cursor = int(search_state.get("candidate_cursor") or 0) + 1
    if prefer_minimal_change and isinstance(rejected_config, dict):
        _prioritize_minimal_change_candidate(
            search_state,
            reference_config=rejected_config,
            start_index=next_cursor,
        )
    search_state["candidate_cursor"] = next_cursor
    next_entry = _current_candidate(search_state)
    if next_entry is None:
        return None
    next_config = next_entry.get("config")
    if isinstance(next_config, dict):
        return dict(next_config)
    return None


def _find_search_candidate(search: dict[str, Any], config: dict[str, Any]) -> tuple[int, dict[str, Any]] | None:
    return next(
        (
            (index, row)
            for index, row in enumerate(search.get("candidate_queue") or [])
            if isinstance(row, dict) and row.get("config") == config
        ),
        None,
    )


def accept_current_search_candidate(
    state: dict[str, Any],
    *,
    attempt: dict[str, Any],
) -> None:
    """Record acceptance for the evaluated recipe, including a repaired prior export."""
    search_state = _search_state(state)
    entry = _current_candidate(search_state)
    candidate = attempt.get("candidate")
    if isinstance(candidate, dict) and (entry is None or entry.get("config") != candidate):
        matched = _find_search_candidate(search_state, candidate)
        if matched is None:
            return
        search_state["candidate_cursor"], entry = matched
    if entry is None:
        return
    entry["status"] = "accepted"
    entry["real_gate"] = _plain(attempt)


def _accepted_archived_accuracy_attempt(archived: dict[str, Any]) -> dict[str, Any] | None:
    """Identify an archived export without reusing its runtime acceptance."""
    validation = archived.get("accuracy_validation")
    attempt = (archived.get("accuracy_attempts") or [{}])[-1]
    candidate = attempt.get("candidate")
    if (
        (validation is not None and validation.get("passed") is not True)
        or attempt.get("passed") is not True
        or not isinstance(candidate, dict)
        or _find_search_candidate(archived.get("mix_precision_search") or {}, candidate) is None
    ):
        return None
    return attempt


def _search_accuracy_gap(
    search_state: dict[str, Any],
    entry: dict[str, Any],
) -> float | None:
    baseline = search_state.get("result", {}).get("baseline_metrics", {}).get("gsm8k")
    quantized = (entry.get("search_metrics") or {}).get("gsm8k")
    if not isinstance(baseline, int | float):
        return None
    if not isinstance(quantized, int | float):
        return None
    return max(
        0.0,
        (float(baseline) - float(quantized))
        / max(
            float(baseline),
            1e-9,
        ),
    )


def _prepare_export_quantizer(
    search_state: dict[str, Any],
    *,
    model_path: str,
    candidate: dict[str, Any],
    quantizer: Any,
    file2file_export: bool = False,
) -> Any:
    resolved_trust = search_state.get("result", {}).get("resolved_hf_trust_remote_code")
    if resolved_trust is not None:
        quantizer.resolved_hf_trust_remote_code = resolved_trust
    quantizer.model_path = model_path
    required = quantizer.prepare_export(
        model_path,
        file2file_quantization=file2file_export,
        export_route=search_state.get("export"),
        best_config=candidate,
    )
    search_state["export"] = {"file2file": required, "reason": quantizer.export_reason}
    return quantizer


def _empty_all_cuda_caches() -> None:
    """Release vLLM search allocations before loading export weights."""
    import gc

    import torch

    gc.collect()
    for device_index in range(torch.cuda.device_count()):
        with torch.cuda.device(device_index):
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    gc.collect()


def _replace_export_directory(
    staging: Path,
    destination: Path,
) -> None:
    backup = destination.with_name(destination.name + ".previous")
    if backup.exists():
        shutil.rmtree(backup)
    if destination.exists():
        destination.replace(backup)
    try:
        staging.replace(destination)
    except Exception:
        if destination.exists():
            shutil.rmtree(destination)
        if backup.exists():
            backup.replace(destination)
        raise
    else:
        if backup.exists():
            shutil.rmtree(backup)


def _ensure_fallback_export_capacity(
    search_state: dict[str, Any],
    destination: Path,
) -> None:
    """Keep the rejected export unless an atomic fallback export can fit."""
    cursor = int(search_state.get("candidate_cursor") or 0)
    queue = search_state.get("candidate_queue") or []
    if cursor <= 0 or cursor >= len(queue):
        # A first export has no previous checkpoint to preserve and no reliable
        # output-size estimate. Let the exporter report ENOSPC and clean staging.
        return
    current_entry = queue[cursor]
    previous_entry = queue[cursor - 1]
    if (
        not isinstance(current_entry, dict)
        or current_entry.get("status") != "pending"
        or not isinstance(previous_entry, dict)
        or previous_entry.get("status") != "rejected"
    ):
        return
    if not destination.is_dir():
        return
    try:
        existing_bytes = sum(path.stat().st_size for path in destination.rglob("*") if path.is_file())
        free_bytes = shutil.disk_usage(destination.parent).free
    except OSError:
        return
    reserve_bytes = max(1024**3, existing_bytes // 100)
    required_bytes = existing_bytes + reserve_bytes
    if free_bytes < required_bytes:
        raise StageError(
            "quantize",
            "insufficient free space for atomic fallback export; "
            f"need about {required_bytes / 1024**3:.1f} GiB but only "
            f"{free_bytes / 1024**3:.1f} GiB is available. "
            "The rejected checkpoint was preserved.",
            code="insufficient_storage_for_candidate_fallback",
        )


def _export_binding(
    model_path: str, source_stamp: list[list[str | int]], recipe: dict[str, Any], adapter_hash: str = ""
) -> dict[str, Any]:
    binding = {"model_path": model_path, "source_stamp": source_stamp, "recipe": recipe}
    if adapter_hash:
        binding["checkpoint_adapter_hash"] = adapter_hash
    return binding


def _export_recipe(
    quantizer: Any,
    recipe: dict[str, Any],
    destination: Path,
    *,
    ckpt: Checkpoint | Any,
    binding: dict[str, Any],
    file2file: bool,
    export_route: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export an exact recipe through the shared validated, atomic staging path."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.with_name(destination.name + ".staging")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        quantizer.export_config(recipe, str(staging), file2file_quantization=file2file, export_route=export_route)
        validation = validate_quant_checkpoint(staging)
        if validation["status"] != "success":
            raise RuntimeError("Quark export produced an invalid checkpoint: " + ", ".join(validation["errors"]))
        _replace_export_directory(staging, destination)
        return validation
    except Exception as error:
        if staging.exists():
            shutil.rmtree(staging)
        ckpt.record_phase_event(
            "export",
            "failed",
            binding=deepcopy(binding),
            export_route=deepcopy(export_route),
            execution_bindings=deepcopy((ckpt.state.get("day0") or {}).get("bindings") or {}),
            fallback_allowed=not isinstance(error, OSError),
            reason=f"{type(error).__name__}: {error}",
            diagnostic=traceback.format_exc(),
        )
        ckpt.save()
        raise


def _export_current_candidate(
    spec: Spec | Any,
    ckpt: Checkpoint | Any,
    api: SimpleNamespace,
    *,
    quantizer: Any | None = None,
) -> str:
    search_state = _search_state(ckpt.state)
    entry = _current_candidate(search_state)
    if entry is None:
        raise StageError(
            "quantize",
            "all persisted mixed-precision candidates failed the real accuracy gate",
            code="mix_precision_candidates_exhausted",
        )
    candidate = entry.get("config")
    if not isinstance(candidate, dict):
        raise StageError(
            "quantize",
            "persisted mixed-precision candidate is malformed",
            code="invalid_mix_precision_candidate",
        )

    if quantizer is None:
        config = api.MixPrecisionConfig(**_search_preparation_config(spec, search_state))
        quantizer = api.MixPrecisionQuantizer(config)
    preparation = prepare_module_search(spec, ckpt, quantizer=quantizer, require_match=True)
    search_state.setdefault("export", preparation.get("export_route") or {})
    quantizer = _prepare_export_quantizer(
        search_state,
        model_path=spec.base_model,
        candidate=candidate,
        quantizer=quantizer,
        file2file_export=bool(getattr(spec, "file2file_export", False)),
    )
    if search_state["export"]["file2file"]:
        queue = search_state["candidate_queue"]
        cursor = int(search_state.get("candidate_cursor") or 0)
        try:
            compatible = quantizer.filter_export_configs([row["config"] for row in queue[cursor:]])
        except RuntimeError as error:
            raise StageError("quantize", str(error), code="no_file2file_candidate") from error
        for row in queue[cursor:]:
            if row["config"] not in compatible:
                row.update(status="skipped", skip_reason="incompatible_with_file2file")
        entry = _current_candidate(search_state)
        assert entry is not None
        candidate = entry["config"]
    ckpt.save()
    _empty_all_cuda_caches()
    destination = Path(spec.session_dir) / "quant_ckpt"
    _ensure_fallback_export_capacity(search_state, destination)
    binding = _export_binding(
        spec.base_model,
        preparation.get("source_stamp", []),
        candidate,
        (preparation.get("request") or {}).get("checkpoint_adapter_hash", ""),
    )
    for export_attempt in range(2):
        try:
            _export_recipe(
                quantizer,
                candidate,
                destination,
                ckpt=ckpt,
                binding=binding,
                file2file=bool(getattr(spec, "file2file_export", False)),
                export_route=search_state["export"],
            )
            break
        except Exception as error:
            from quark.experimental.torch.mix_precision.switcher import needs_calibration

            if (
                export_attempt
                or not getattr(spec, "day0_support", False)
                or isinstance(error, OSError)
                or search_state["export"]["file2file"]
                or needs_calibration(candidate)
            ):
                raise
            ckpt.record_phase_event("export", "fallback", reason=str(error), recipe=candidate)
            search_state["export"] = {"file2file": True, "reason": f"standard export failed: {type(error).__name__}"}
            ckpt.save()
    search_state["export"] = {"file2file": quantizer.export_file2file, "reason": quantizer.export_reason}

    entry["status"] = "exported"
    ckpt.state["best_candidate"] = dict(candidate)
    ckpt.state["best_accuracy_gap"] = _search_accuracy_gap(
        search_state,
        entry,
    )
    ckpt.state["quant_ckpt_dir"] = str(destination)
    ckpt.save()
    return str(destination)


def prepare_module_search(
    spec: Spec, ckpt: Checkpoint, *, quantizer: Any = None, require_match: bool = False
) -> dict[str, Any]:
    """Restore and prepare atomically, without keeping a failed restored export."""
    previous_search = deepcopy(ckpt.state.get("mix_precision_search") or {})
    previous_candidate = deepcopy(ckpt.state.get("best_candidate"))
    previous_checkpoint = ckpt.state.get("quant_ckpt_dir")
    restored = _restore_archived_search(spec, ckpt)
    try:
        return _prepare_module_search(spec, ckpt, quantizer=quantizer, require_match=require_match)
    except BaseException:
        if restored:
            ckpt.state["mix_precision_search"] = previous_search
            ckpt.state["best_candidate"] = previous_candidate
            ckpt.state["quant_ckpt_dir"] = previous_checkpoint
            ckpt.save()
        raise


def _prepare_module_search(
    spec: Spec, ckpt: Checkpoint, *, quantizer: Any = None, require_match: bool = False
) -> dict[str, Any]:
    """Persist one preparation plan, without constructing an inference engine."""
    runtime_args = _search_runtime_args(spec)
    search_state = ckpt.state.setdefault("mix_precision_search", {})
    preparation = load_search_preparation(ckpt.state)
    finished = search_state.get("status") in {"completed", "partial_timeout"} or can_resume_failed_search(
        spec, ckpt.state
    )
    config_kwargs = _search_preparation_config(spec, search_state)
    if quantizer is None:
        api = _mix_precision_api()
        quantizer = api.MixPrecisionQuantizer(api.MixPrecisionConfig(**config_kwargs))
    if finished:
        if getattr(spec, "roofline_method", "op_roofline") == "profile_roofline":
            _validate_profile_search_resume(spec, search_state)
        runtime_args = preparation["input_runtime_args"]
    else:
        runtime_args = _search_context_args(spec, quantizer.config, runtime_args)
    try:
        prepared = quantizer.prepare_search(
            preparation["model_path"] if finished else spec.base_model,
            runtime_args,
            prepared_search=preparation,
            require_match=require_match or finished,
            allow_checkpoint_metadata=bool(getattr(spec, "day0_support", False)),
        )
    except Exception as error:
        if getattr(quantizer, "structure_failure", None) is error:
            raise StageError(
                "quantize", str(error), code="structure_unavailable", diagnostic=traceback.format_exc()
            ) from error
        if (require_match or finished) and preparation and isinstance(error, ValueError):
            raise StageError("quantize", str(error), code="stale_search_preparation") from error
        raise
    if search_state.get("result") and preparation and not _same_preparation(preparation, prepared):
        raise StageError("quantize", "Finished search preparation request changed", code="stale_search_preparation")
    if prepared is not preparation or not (search_state.get("preparation") or {}).get("sha256"):
        preparation = prepared
        _persist_preparation(ckpt, preparation, spec.session_dir)
    else:
        ckpt.save()
    return preparation


def export_temporary_start(spec: Spec, ckpt: Checkpoint) -> str:
    """Preserve an independent start or scored artifact, never a completed request."""
    api = _mix_precision_api()
    quantizer = api.MixPrecisionQuantizer(api.MixPrecisionConfig(**_build_mix_precision_config_kwargs(spec)))
    from quark.experimental.torch.mix_precision.checkpoint_metadata import CheckpointMetadata
    from quark.experimental.torch.mix_precision.export_plan import ExportPlan

    search = ckpt.state.get("mix_precision_search") or {}
    best = (search.get("result") or {}).get("best_config")
    scored = next((row for row in search.get("candidate_queue", []) if row.get("config") == best), None)
    if scored is not None:
        preparation = load_search_preparation(ckpt.state)
        if not preparation:
            raise ValueError("Scored artifact requires its bound preparation")
        plan = ExportPlan(
            spec.base_model,
            preparation["source_stamp"],
            CheckpointMetadata.from_dict(preparation["metadata"]),
            scored["config"],
            search.get("export") or preparation["export_route"],
            "artifact_only",
            spec.runtime.checkpoint_adapter_path,
            (preparation["request"] or {}).get("checkpoint_adapter_hash", ""),
        )
        plan.bind(quantizer)
        try:
            return _export_artifact_plan(spec, ckpt, quantizer, plan, scored=scored)
        except Exception as error:
            if not spec.day0_support or isinstance(error, OSError):
                raise
            if plan.route.get("file2file") and not (
                isinstance(error, StageError) and error.code == "export_route_already_failed"
            ):
                raise
    if not spec.day0_support:
        raise ValueError("policy_disabled: unscored export requires Day 0 support")
    plan = ExportPlan.independent(
        spec.base_model, quantizer.config, prepared_search=load_search_preparation(ckpt.state)
    )
    plan.bind(quantizer)
    return _export_artifact_plan(spec, ckpt, quantizer, plan)


def _export_artifact_plan(
    spec: Spec, ckpt: Checkpoint, quantizer: Any, plan: ExportPlan, *, scored: dict[str, Any] | None = None
) -> str:
    """Export one bound plan, reusing artifacts and skipping identical Day 0 failures."""
    artifacts = ckpt.state.setdefault("quantization_artifacts", [])
    recipe, role = plan.recipe, plan.role
    binding = _export_binding(plan.source, plan.source_stamp, recipe, plan.adapter_hash)
    for artifact in artifacts:
        if artifact.get("role") == role and artifact.get("binding") == binding:
            if validate_quant_checkpoint(artifact["path"])["status"] == "success":
                return str(artifact["path"])
    if spec.day0_support:
        for event in ckpt.state.get("phase_timeline") or []:
            if (
                event.get("action") == "export"
                and event.get("status") == "failed"
                and event.get("fallback_allowed", True)
                and event.get("binding") == binding
                and bool((event.get("export_route") or {}).get("file2file")) == bool(plan.route.get("file2file"))
                and (event.get("execution_bindings") or {}) == ((ckpt.state.get("day0") or {}).get("bindings") or {})
            ):
                raise StageError(
                    "quantize",
                    str(event.get("reason") or "export route already failed"),
                    code="export_route_already_failed",
                    diagnostic=str(event.get("diagnostic") or ""),
                )
    artifact_name = role if not artifacts else f"{role}-{len(artifacts) + 1}"
    destination = Path(spec.session_dir) / "artifacts" / artifact_name
    destination.parent.mkdir(parents=True, exist_ok=True)
    from quark.torch.quantization.file2file_utils import estimate_model_weight_bytes

    known_bytes = estimate_model_weight_bytes(spec.base_model, storage_mode="stored")
    if shutil.disk_usage(destination.parent).free < known_bytes + max(1024**3, known_bytes // 100):
        raise OSError("insufficient storage for independent export and reserve")
    validation = _export_recipe(
        quantizer,
        recipe,
        destination,
        ckpt=ckpt,
        binding=binding,
        file2file=bool(getattr(spec, "file2file_export", False)),
        export_route=plan.route,
    )
    artifacts.append(
        {
            "role": role,
            "path": str(destination),
            "binding": binding,
            "selection_status": "not_selected",
            "simulation_score": (scored.get("search_metrics") or {}).get("gsm8k") if scored else None,
            "recipe": recipe,
            "validation": validation,
            "export_route": {"file2file": quantizer.export_file2file, "reason": quantizer.export_reason},
        }
    )
    ckpt.save()
    return str(destination)


def _same_search_request(saved: dict[str, Any], current: dict[str, Any]) -> bool:
    """Compare a finished recipe without its runtime evidence and generated paths."""

    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False

    def recipe(config: dict[str, Any]) -> dict[str, Any]:
        result = deepcopy(_plain(config))
        for key in ("roofline_runtime_env", "roofline_profile_dir"):
            result.pop(key, None)
        if result.get("roofline_kv_analysis_options"):
            result["roofline_kv_analysis_options"].pop("output_dir", None)
        return result

    return recipe(saved) == recipe(current)


def _same_preparation(previous: dict[str, Any], current: dict[str, Any]) -> bool:
    return (
        Path(previous["model_path"]).resolve() == Path(current["model_path"]).resolve()
        and ("source_stamp" not in previous or previous["source_stamp"] == current.get("source_stamp"))
        and ("request" not in previous or _same_search_request(previous["request"], current.get("request") or {}))
    )


def _search_preparation_config(spec: Spec, search: dict[str, Any]) -> dict[str, Any]:
    config = _build_mix_precision_config_kwargs(spec)
    finished = search.get("status") in {"completed", "partial_timeout"} or can_resume_failed_search(
        spec, {"mix_precision_search": search}
    )
    if finished:
        if search.get("vllm_args_version") != VLLM_ARGS_VERSION:
            raise StageError("quantize", "Saved search argument format changed", code="search_state_version_mismatch")
        if not _same_search_request(search.get("config") or {}, config) or search.get(
            "runtime_args"
        ) != _search_runtime_args(spec):
            raise StageError("quantize", "Finished search request changed", code="stale_search_preparation")
        preparation = load_search_preparation({"mix_precision_search": search})
        if not preparation:
            raise StageError("quantize", "Finished search preparation is missing", code="stale_search_preparation")
        if Path(preparation["model_path"]).resolve() != Path(spec.base_model).resolve():
            raise StageError("quantize", "Finished search source model changed", code="stale_search_preparation")
        # Bind historical scoring inputs, including sessions refreshed by older builds.
        # Only a new search consumes the current inference runtime for scoring.
        # Runtime repairs may change rankings or make previously filtered candidates viable.
        # Resume keeps the historical queue; evaluating those changes requires a new search.
        request = preparation.get("request") or {}
        for key in ("roofline_runtime_env", "roofline_profile_dir", "roofline_kv_analysis_options"):
            if key in request:
                config[key] = deepcopy(request[key])
    return config


def _restore_archived_search(spec: Spec, ckpt: Checkpoint) -> bool:
    """Restore matching finished evidence; historical gates identify weights only."""
    current = ckpt.state.get("mix_precision_search") or {}
    if (
        current.get("status") == "running"
        or not getattr(spec, "retry_accuracy_gate", False)
        or any(ckpt.state.get(key) for key in ("quant_ckpt_dir", "best_candidate", "accuracy_attempts"))
    ):
        return False
    config = _build_mix_precision_config_kwargs(spec)
    args = _search_runtime_args(spec)
    day0 = ckpt.state.get("day0") or {}
    binding = (day0.get("bindings") or {}).get("search")
    for archived in reversed(day0.get("history") or []):
        search = archived.get("mix_precision_search") or {}
        result = search.get("result") or {}
        if search.get("termination_reason") == "user_requested_winner_export":
            return False
        complete = bool(result.get("total_configs_evaluated")) and (
            len(result.get("all_results") or []) == result["total_configs_evaluated"]
        )
        if (
            search.get("vllm_args_version") != VLLM_ARGS_VERSION
            or not _same_search_request(search.get("config") or {}, config)
            or search.get("runtime_args") != args
            or (
                current.get("result")
                and any(
                    current.get(key) != search.get(key)
                    for key in ("result", "config", "runtime_args", "preparation", "status")
                )
            )
            or not (
                (search.get("status") == "completed" and complete)
                or (
                    search.get("status") == "failed"
                    and has_resumable_search_candidate(archived)
                    and (complete or (binding and archived.get("search_binding") == binding))
                )
            )
        ):
            continue
        previous = load_search_preparation(archived)
        if (
            not previous.get("model_path")
            or Path(previous["model_path"]).resolve() != Path(spec.base_model).resolve()
            or ("source_stamp" in previous and previous["source_stamp"] != checkpoint_source_stamp(spec.base_model))
        ):
            continue
        restored = deepcopy(search)
        attempt = _accepted_archived_accuracy_attempt(archived)
        matched = _find_search_candidate(restored, attempt["candidate"]) if attempt is not None else None
        candidate = matched[1] if matched is not None else _current_candidate(restored)
        checkpoint = str(archived.get("quant_ckpt_dir") or "")
        if (
            checkpoint
            and candidate
            and (candidate.get("status") in {"exported", "accepted"} or matched is not None)
            and validate_quant_checkpoint(checkpoint)["status"] == "success"
        ):
            if matched is not None:
                restored["candidate_cursor"] = matched[0]
            candidate["status"] = "exported"
            candidate.pop("real_gate", None)
            restored["checkpoint_reuse"] = {"path": checkpoint, "reason": "finished_search_export_restored"}
            ckpt.state["best_candidate"] = deepcopy(candidate["config"])
            ckpt.state["quant_ckpt_dir"] = checkpoint
        ckpt.state["mix_precision_search"] = restored
        ckpt.record_phase_event(
            "accuracy_resume",
            "finished_search_restored",
            screening_runtime_changed=archived.get("search_binding") != binding,
        )
        return True
    return False


def _reuse_finished_search_checkpoint(spec: Spec, ckpt: Checkpoint) -> str | None:
    """Restore finished screening or a selected export without reopening scoring."""
    previous_search = deepcopy(ckpt.state.get("mix_precision_search") or {})
    previous_candidate = deepcopy(ckpt.state.get("best_candidate"))
    previous_checkpoint = ckpt.state.get("quant_ckpt_dir")
    if _restore_archived_search(spec, ckpt):
        previous = load_search_preparation(ckpt.state)
        try:
            preparation = prepare_module_search(spec, ckpt)
        except BaseException:
            ckpt.state["mix_precision_search"] = previous_search
            ckpt.state["best_candidate"] = previous_candidate
            ckpt.state["quant_ckpt_dir"] = previous_checkpoint
            ckpt.save()
            raise
        if not _same_preparation(previous, preparation):
            ckpt.state["mix_precision_search"] = previous_search
            ckpt.state["best_candidate"] = previous_candidate
            ckpt.state["quant_ckpt_dir"] = previous_checkpoint
            return None
        return ckpt.state.get("quant_ckpt_dir") or None
    if not getattr(spec, "retry_accuracy_gate", False) or (ckpt.state.get("mix_precision_search") or {}).get("result"):
        return None
    day0 = ckpt.state.get("day0") or {}
    archived = next(
        (
            entry
            for entry in reversed(day0.get("history") or [])
            if (entry.get("mix_precision_search") or {}).get("termination_reason") == "user_requested_winner_export"
        ),
        None,
    )
    if archived is None:
        return None
    preparation = prepare_module_search(spec, ckpt)
    previous_preparation = archived.get("preparation") or {}
    previous_args = previous_preparation.get("input_runtime_args")
    current_args = preparation.get("input_runtime_args")
    runtime_arg_changes = {}
    runtime_args_match = previous_args == current_args
    if (
        not runtime_args_match
        and isinstance(previous_args, list)
        and isinstance(current_args, list)
        and getattr(spec, "eval_profile", None) is not None
        and "max_model_len" not in spec.vllm_engine_options
        and len(current_args) == len(previous_args) + 2
        and current_args[:-2] == previous_args
        and current_args[-2] == "--max-model-len"
    ):
        # Freezing the full Eval Profile adds the legacy screening context cap.
        # This engine-only default does not change the already exported weights.
        runtime_args_match = True
    if not runtime_args_match and isinstance(previous_args, list) and isinstance(current_args, list):
        previous_values = parse_vllm_args(previous_args, python_exe=spec.runtime_python, env=spec.runtime_env)
        current_values = parse_vllm_args(current_args, python_exe=spec.runtime_python, env=spec.runtime_env)
        # A closed search reuses weights, not screening scores for the new TP.
        # Inference fingerprints still require fresh accuracy and throughput.
        previous_tp = previous_values.pop("tensor_parallel_size", 1)
        current_tp = current_values.pop("tensor_parallel_size", 1)
        if previous_tp != current_tp:
            runtime_arg_changes["tensor_parallel_size"] = [previous_tp, current_tp]
        if (
            getattr(spec, "eval_profile", None) is not None
            and "max_model_len" not in spec.vllm_engine_options
            and "max_model_len" not in previous_values
            and len(current_args) >= 2
            and current_args[-2] == "--max-model-len"
        ):
            current_values.pop("max_model_len", None)
        runtime_args_match = previous_values == current_values
    if (
        any(
            key not in previous_preparation or previous_preparation[key] != preparation.get(key)
            for key in ("model_path", "source_stamp", "request")
        )
        or not runtime_args_match
    ):
        raise StageError(
            "quantize",
            "user-closed search cannot resume with a changed model or quantization request",
            code="closed_search_request_changed",
        )
    checkpoint = str(archived.get("quant_ckpt_dir") or "")
    attempts = archived.get("accuracy_attempts") or []
    candidate = attempts[-1].get("candidate") if attempts else None
    search = archived.get("mix_precision_search") or {}
    if (
        not checkpoint
        or not isinstance(candidate, dict)
        or not any(entry.get("config") == candidate for entry in search.get("candidate_queue") or [])
        or validate_quant_checkpoint(checkpoint)["status"] != "success"
    ):
        raise StageError(
            "quantize",
            "user-closed search requires its valid selected exported checkpoint; scoring remains closed",
            code="closed_search_checkpoint_unavailable",
        )
    restored_search = deepcopy(search)
    restored_search["checkpoint_reuse"] = {
        "path": checkpoint,
        "reason": "runtime_changed_after_user_closed_search",
        "screening_runtime_changed": True,
        "runtime_arg_changes": runtime_arg_changes,
    }
    ckpt.state["mix_precision_search"] = restored_search
    ckpt.state["best_candidate"] = deepcopy(candidate)
    ckpt.state["quant_ckpt_dir"] = checkpoint
    ckpt.record_phase_event("accuracy_resume", "closed_search_checkpoint_reused", quant_ckpt_dir=checkpoint)
    ckpt.save()
    return checkpoint


def _validate_profile_search_resume(spec: Spec, search_state: dict[str, Any]) -> None:
    """Validate historical scoring evidence without requiring the current inference runtime."""
    from quark.experimental.torch.roofline import RooflineScenario
    from quark.experimental.torch.roofline.profile import PerformanceProfile

    context = search_state.get("result", {}).get("roofline_context", {})
    try:
        if context.get("method") != "profile_roofline" or not context.get("profile_id"):
            raise ValueError("Saved search has no profile scoring identity")
        profile = PerformanceProfile.load(context["profile_path"])
        if profile.artifact_id != context["profile_id"]:
            raise ValueError("Saved search profile was replaced")
        saved = search_state["config"]
        if saved.get("roofline_kv_analysis_provider"):
            from quark.experimental.torch.roofline.kv_cache import document_id

            directory = Path(saved["roofline_kv_analysis_options"]["output_dir"])
            packet = json.loads((directory / "packet.json").read_text())
            if packet.get("profile_id") != profile.artifact_id or document_id(packet) != context.get(
                "kv_cache_analysis_packet_id"
            ):
                raise ValueError("Saved search KV source analysis was replaced")
            for name in ("native_trace", "native_annotations"):
                evidence = json.loads(Path(packet[f"{name}_path"]).read_text())
                if document_id(evidence) != packet[f"{name}_id"]:
                    raise ValueError("Saved search KV native evidence was replaced")
        profile.validate_compatibility(spec.base_model, RooflineScenario(**saved["roofline_scenario"]))
    except (KeyError, OSError, TypeError, ValueError) as error:
        raise StageError(
            "quantize",
            f"Saved profile scoring evidence is invalid: {error}",
            code="search_profile_changed",
        ) from error


def run_module_search(
    spec: Spec,
    ckpt: Checkpoint,
) -> str:
    """Run or resume Quark public-API mixed-precision search and export."""
    reused_checkpoint = _reuse_finished_search_checkpoint(spec, ckpt)
    if reused_checkpoint is not None:
        return reused_checkpoint
    runtime_args = _search_runtime_args(spec)
    search_state = _search_state(ckpt.state)
    resume_failed_search = can_resume_failed_search(spec, ckpt.state)
    if search_state.get("status") in {"completed", "partial_timeout"} or resume_failed_search:
        saved_version = search_state.get("vllm_args_version")
        if saved_version != VLLM_ARGS_VERSION:
            raise StageError(
                "quantize",
                f"search state was saved with vLLM argument format version {saved_version!r}, "
                f"but this Quant-Perf build uses version {VLLM_ARGS_VERSION}; start a new session",
                code="search_state_version_mismatch",
            )
        if (
            search_state.get("runtime_args") != runtime_args
            or search_state.get("config", {}).get("hf_trust_remote_code", True) != spec.hf_trust_remote_code
            or search_state.get("config", {}).get("roofline_method", "op_roofline")
            != getattr(spec, "roofline_method", "op_roofline")
        ):
            raise StageError(
                "quantize",
                "search backend or runtime arguments changed; use a new session for a new search",
                code="search_runtime_changed",
            )
        if resume_failed_search:
            # Screening finished before postprocessing failed. Preserve the saved
            # evidence and failure reason; do not spend the search budget again.
            search_state["status"] = "completed"
            ckpt.save()
    api = _mix_precision_api()

    if search_state.get("status") not in {"completed", "partial_timeout"}:
        search_state.pop("failure_phase", None)
        config_kwargs = _build_mix_precision_config_kwargs(spec)
        _validate_runtime_capabilities(spec, config_kwargs)
        search_state.update(
            {
                "schema_version": _SEARCH_STATE_VERSION,
                "vllm_args_version": VLLM_ARGS_VERSION,
                "status": "running",
                "api": "quark.experimental.torch.mix_precision",
                "config": _plain(config_kwargs),
                "runtime_args": runtime_args,
                "result": {},
                "candidate_queue": [],
                "candidate_cursor": 0,
                "candidate_order_source": _CANDIDATE_ORDER_SOURCE,
                "termination_reason": "",
            }
        )
        ckpt.save()

        config = api.MixPrecisionConfig(**config_kwargs)
        quantizer = api.MixPrecisionQuantizer(config)
        preparation = prepare_module_search(spec, ckpt, quantizer=quantizer)
        write_progress(
            spec.session_dir,
            stage="quantize",
            stage_detail="Quark public mixed-precision search",
        )

        previous_plugins = os.environ.get("VLLM_PLUGINS")
        os.environ["VLLM_PLUGINS"] = ""
        try:
            execution_args = list(preparation["input_runtime_args"])
            executor = search_prepared_executor(execution_args) if os.environ.get(DEADLINE_ENV) else None
            if executor:
                execution_args.extend(["--distributed-executor-backend", executor])
            result = quantizer.search(
                spec.base_model,
                execution_args,
                prepared_search=preparation,
                progress_callback=lambda snapshot: _persist_search_progress(
                    spec,
                    ckpt,
                    snapshot,
                ),
            )
        except Exception as error:
            failure = _search_failure(error)
            search_state.update(
                status="failed",
                termination_reason=failure.code,
                failure_phase=getattr(quantizer, "search_failure_phase", None),
            )
            ckpt.save()
            raise failure from error
        finally:
            if previous_plugins is None:
                os.environ.pop("VLLM_PLUGINS", None)
            else:
                os.environ["VLLM_PLUGINS"] = previous_plugins
            # Keep the available decision when search returns or raises. Engine
            # startup failures may leave it pending until a worker report arrives.
            # runtime_args above remain the user's resumable request.
            resolution = getattr(quantizer, "search_moe_backend_resolution", None)
            if resolution is not None:
                search_state["moe_backend_resolution"] = _plain(resolution)
                search_state["resolved_runtime_args"] = list(quantizer.search_runtime_args)
                ckpt.save()

        queue = _candidate_queue_from_result(result)
        search_state.update(
            {
                "status": "completed" if queue else "failed",
                "result": _serialize_search_result(result),
                "candidate_queue": queue,
                "candidate_cursor": 0,
                "termination_reason": "" if queue else "mix_precision_search_no_candidate",
            }
        )
        ckpt.save()
        if not queue:
            raise StageError(
                "quantize",
                "Quark mixed-precision search produced no valid candidate",
                code="mix_precision_search_no_candidate",
            )
        return _export_current_candidate(
            spec,
            ckpt,
            api,
            quantizer=quantizer,
        )

    cursor = int(search_state.get("candidate_cursor") or 0)
    queue = search_state.get("candidate_queue") or []
    if cursor > 0 and cursor < len(queue):
        previous_entry = queue[cursor - 1]
        previous_gate = previous_entry.get("real_gate") if isinstance(previous_entry, dict) else None
        if (
            isinstance(previous_entry, dict)
            and previous_entry.get("status") == "rejected"
            and isinstance(previous_entry.get("config"), dict)
            and isinstance(previous_gate, dict)
            and previous_gate.get("reason") == "quantized_accuracy_load_failed"
        ):
            _prioritize_minimal_change_candidate(
                search_state,
                reference_config=previous_entry["config"],
                start_index=cursor,
            )
    return _export_current_candidate(spec, ckpt, api)
