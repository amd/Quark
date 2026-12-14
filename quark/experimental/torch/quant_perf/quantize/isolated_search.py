#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Run mixed-precision search/export in a process-owned GPU lifetime."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

from quark.experimental.torch.mix_precision.vllm_args import RUNTIME_API_ERROR_TYPES
from quark.experimental.torch.quant_perf.evaluation.execution import (
    EvaluationTimeout,
    PreparationFailure,
    preparation_timeout_s,
    run_isolated_subprocess,
)
from quark.experimental.torch.quant_perf.evaluation.preparation import DEADLINE_ENV, STATUS_ENV
from quark.experimental.torch.quant_perf.quantize.search import (
    can_resume_failed_search,
    export_temporary_start,
    prepare_module_search,
    run_module_search,
    search_prepared_executor,
)
from quark.experimental.torch.quant_perf.runtime.backends import (
    ROOFLINE_NATIVE_ENV,
    SEARCH_BACKEND_ENV_KEYS,
    configure_search_runtime_env,
)
from quark.experimental.torch.quant_perf.runtime.resources import configure_gpu_visibility, single_engine_resources
from quark.experimental.torch.quant_perf.session.persistence import write_json_atomic
from quark.experimental.torch.quant_perf.session.spec import Checkpoint, Spec, StageError, option_value
from quark.experimental.torch.quant_perf.workspace.sources import activate_runtime

_RESULT_FILENAME = "module_search_worker_result.json"
logger = logging.getLogger(__name__)


def result_path(session_dir: str | Path) -> Path:
    return Path(session_dir) / "runtime" / _RESULT_FILENAME


def _reload_checkpoint(destination: Checkpoint) -> None:
    reloaded = Checkpoint.load(destination.session_dir)
    if reloaded is None:
        raise StageError(
            "quantize",
            "mixed-precision worker did not preserve session state",
            code="search_worker_missing_checkpoint",
        )
    destination.state = reloaded.state


def _worker_command(spec: Spec, mode: str = "search") -> list[str]:
    command = [
        spec.runtime_python or sys.executable,
        "-m",
        "quark.experimental.torch.quant_perf.quantize.isolated_search",
        "--session",
        str(Path(spec.session_dir).resolve()),
    ]
    if mode != "search":
        command.extend(["--mode", mode])
    return command


def _run_worker(
    spec: Spec, output: Path, *, prepare_search: bool = True, mode: str = "search"
) -> subprocess.CompletedProcess[str]:
    output.unlink(missing_ok=True)
    env = {**os.environ, **dict(spec.runtime_env)}
    if getattr(spec, "roofline_method", "op_roofline") == "profile_roofline":
        env[ROOFLINE_NATIVE_ENV] = json.dumps({key: env.get(key) for key in SEARCH_BACKEND_ENV_KEYS})
    configure_search_runtime_env(env, spec.effective_search_moe_backend)
    env.pop(DEADLINE_ENV, None)
    env.pop(STATUS_ENV, None)
    preparation: dict[str, Any] = {}
    try:
        resources = (
            {"local_gpu_count": int(option_value(spec.expanded_vllm_args, "--tensor-parallel-size", "--tp") or 1)}
            if mode in {"structure", "temporary"}
            else single_engine_resources(spec.vllm_engine_options)
        )
        configure_gpu_visibility(env, spec.gpu_id, resources["local_gpu_count"])
        executor = search_prepared_executor(spec.search_vllm_args) if prepare_search else None
        budget = (
            preparation_timeout_s(env, spec.base_model, engine_options=spec.vllm_engine_options) if executor else None
        )
    except ValueError as error:
        raise StageError("quantize", str(error), code="invalid_search_configuration") from error
    if executor:
        artifact_dir = Path(tempfile.mkdtemp(prefix="search-preparation-", dir=output.parent))
        preparation = {
            "preparation_timeout": budget,
            "preparation_status_path": artifact_dir / "preparation.json",
            "timeout_includes_preparation": True,
        }
        logger.info("Search preparation status: %s", preparation["preparation_status_path"])
    elif prepare_search:
        logger.info("Search preparation protection is disabled for this distributed configuration")
    try:
        return run_isolated_subprocess(
            _worker_command(spec, mode),
            cwd=Path.cwd(),
            env=env,
            timeout=spec.search_timeout_s,
            capture_output=False,
            **preparation,
        )
    except EvaluationTimeout as error:
        settings = ["--search-timeout"]
        if error.phase == "preparation" and budget is not None:
            settings = ["QUARK_QUANT_PERF_PREPARATION_TIMEOUT_S"] if budget <= spec.search_timeout_s else []
            if spec.search_timeout_s <= budget:
                settings.append("--search-timeout")
        hint = f"increase {' and '.join(settings)} (seconds) to allow more time"
        error.reason = "; ".join(filter(None, [error.reason, hint]))
        raise


def _prepare_timeout_salvage(ckpt: Checkpoint) -> bool:
    search_state = ckpt.state.get("mix_precision_search")
    if not isinstance(search_state, dict):
        return False
    result = search_state.get("result")
    queue = search_state.get("candidate_queue")
    if not isinstance(result, dict) or not isinstance(result.get("best_config"), dict) or not queue:
        return False
    if search_state.get("status") == "running":
        search_state["status"] = "partial_timeout"
        search_state["termination_reason"] = "search_timeout"
        ckpt.record_phase_event(
            "mix_precision_search",
            "partial_timeout",
            total_configs_evaluated=result.get("total_configs_evaluated"),
            total_configs_available=result.get("total_configs_available"),
        )
        ckpt.save()
    return search_state.get("status") in {"completed", "partial_timeout"}


def _worker_failure(payload: dict[str, Any]) -> StageError:
    return StageError(
        str(payload.get("stage") or "quantize"),
        str(payload.get("message") or "mixed-precision worker failed"),
        code=str(payload.get("code") or "search_worker_failed"),
        diagnostic=str(payload.get("diagnostic") or payload.get("message") or ""),
    )


def run_isolated_module_search(
    spec: Spec,
    ckpt: Checkpoint,
) -> str:
    """Run search/export in a subprocess so its GPU allocations die with it."""
    output = result_path(spec.session_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    search = ckpt.state.get("mix_precision_search") or {}
    resume_export = search.get("status") in {"completed", "partial_timeout"} or can_resume_failed_search(
        spec, ckpt.state
    )
    if not resume_export:
        if search.get("result"):
            day0 = ckpt.state.setdefault("day0", {})
            day0.setdefault("history", []).append(
                {
                    "mix_precision_search": dict(search),
                    "search_binding": (day0.get("bindings") or {}).get("search"),
                }
            )
        search.update(result={}, candidate_queue=[], failure_phase=None)
        ckpt.record_phase_event("mix_precision_search", "started")
        ckpt.save()
    try:
        completed = _run_worker(
            spec,
            output,
            prepare_search=not resume_export,
        )
    except PreparationFailure as error:
        _reload_checkpoint(ckpt)
        try:
            payload = json.loads(output.read_text())
        except (OSError, ValueError):
            payload = None
        if not error.timed_out and isinstance(payload, dict) and payload.get("status") == "failed":
            raise _worker_failure(payload) from error
        raise StageError(
            "quantize",
            f"mixed-precision search preparation failed: {error}",
            code="search_execution_failed",
        ) from error
    except subprocess.TimeoutExpired as error:
        _reload_checkpoint(ckpt)
        if getattr(error, "phase", None) == "preparation" or not _prepare_timeout_salvage(ckpt):
            raise StageError(
                "quantize",
                f"mixed-precision search worker {error}"
                if isinstance(error, EvaluationTimeout)
                else f"mixed-precision search worker timed out after {spec.search_timeout_s:g}s",
                code="search_worker_timeout",
            ) from error
        try:
            completed = _run_worker(spec, output, prepare_search=False)
        except subprocess.TimeoutExpired as export_error:
            _reload_checkpoint(ckpt)
            raise StageError(
                "quantize",
                f"mixed-precision export worker timed out after {spec.search_timeout_s:g}s",
                code="search_export_worker_timeout",
            ) from export_error
    _reload_checkpoint(ckpt)
    if not output.is_file():
        raise StageError(
            "quantize",
            f"mixed-precision worker exited with returncode={completed.returncode} without a result",
            code="search_worker_missing_result",
        )
    payload = json.loads(output.read_text())
    if completed.returncode != 0 or payload.get("status") != "success":
        raise _worker_failure(payload)
    quant_ckpt_dir = str(payload.get("quant_ckpt_dir") or "")
    if not quant_ckpt_dir:
        raise StageError(
            "quantize",
            "mixed-precision worker returned no quantized checkpoint",
            code="search_worker_missing_artifact",
        )
    return quant_ckpt_dir


def _run_isolated_mode(spec: Spec, ckpt: Checkpoint, mode: str) -> dict[str, Any]:
    output = result_path(spec.session_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        completed = _run_worker(spec, output, prepare_search=False, mode=mode)
    except subprocess.TimeoutExpired as error:
        _reload_checkpoint(ckpt)
        raise StageError("quantize", f"{mode} worker timed out", code=f"{mode}_worker_timeout") from error
    _reload_checkpoint(ckpt)
    if not output.is_file():
        raise StageError("quantize", f"{mode} worker returned no result", code="search_worker_missing_result")
    payload = json.loads(output.read_text())
    if completed.returncode != 0 or payload.get("status") != "success":
        raise _worker_failure(payload)
    return payload


def run_isolated_search_preparation(spec: Spec, ckpt: Checkpoint) -> dict[str, Any]:
    """Prepare source-bound search facts in the selected runtime process."""
    return _run_isolated_mode(spec, ckpt, "prepare")["preparation"]


def run_isolated_temporary_start(spec: Spec, ckpt: Checkpoint) -> str:
    """Export only the prepared starting recipe, preserving the original request."""
    return str(_run_isolated_mode(spec, ckpt, "temporary")["artifact_path"])


def run_isolated_structure_verification(spec: Spec, ckpt: Checkpoint) -> None:
    """Verify only the Transformers structure without EngineArgs or inference."""
    _run_isolated_mode(spec, ckpt, "structure")


def _worker_payload(session_dir: Path, mode: str = "search") -> dict[str, Any]:
    ckpt = Checkpoint.load(session_dir)
    if ckpt is None:
        raise StageError(
            "quantize",
            f"mixed-precision worker found no state.json under {session_dir}",
            code="search_worker_missing_checkpoint",
        )
    run_spec = ckpt.state.get("run_spec")
    if not isinstance(run_spec, dict):
        raise StageError(
            "quantize",
            "mixed-precision worker found no persisted run_spec",
            code="search_worker_missing_spec",
        )
    spec = Spec.from_dict(
        run_spec,
        runtime_context=dict(ckpt.state.get("runtime_context") or {}),
    )
    activate_runtime(spec)
    os.environ.update(spec.runtime_env)
    for key, value in (ckpt.state.get("retained_runtime_env") or {}).items():
        os.environ[str(key)] = str(value)
    if getattr(spec, "roofline_method", "op_roofline") == "profile_roofline":
        original = json.loads(os.environ.get(ROOFLINE_NATIVE_ENV, "{}"))
        overrides = {**spec.runtime_env, **(ckpt.state.get("retained_runtime_env") or {})}
        original.update({key: str(overrides[key]) for key in SEARCH_BACKEND_ENV_KEYS if key in overrides})
        os.environ[ROOFLINE_NATIVE_ENV] = json.dumps(original)
    configure_search_runtime_env(os.environ, spec.effective_search_moe_backend)
    if mode == "structure":
        from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
        from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer

        quantizer = MixPrecisionQuantizer(
            MixPrecisionConfig(
                hf_trust_remote_code=spec.hf_trust_remote_code,
                checkpoint_adapter_path=spec.runtime.checkpoint_adapter_path,
            )
        )
        quantizer._load_search_metadata(spec.base_model)
        return {"status": "success", "verification": "structure"}
    if mode == "prepare":
        prepare_module_search(spec, ckpt)
        return {"status": "success", "preparation": ckpt.state["mix_precision_search"]["preparation"]}
    if mode == "temporary":
        return {"status": "success", "artifact_path": export_temporary_start(spec, ckpt)}
    quant_ckpt_dir = run_module_search(spec, ckpt)
    return {
        "status": "success",
        "quant_ckpt_dir": quant_ckpt_dir,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--mode", choices=("search", "prepare", "temporary", "structure"), default="search")
    args = parser.parse_args(argv)
    session_dir = Path(args.session).resolve()
    output = result_path(session_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        payload = _worker_payload(session_dir, args.mode)
        returncode = 0
    except StageError as error:
        payload = {
            "status": "failed",
            "stage": error.stage,
            "message": error.message,
            "code": error.code,
            "diagnostic": error.diagnostic,
        }
        returncode = 1
    except Exception as error:
        payload = {
            "status": "failed",
            "stage": "quantize",
            "message": f"{type(error).__name__}: {error}",
            "code": "runtime_api_error"
            if type(error).__name__ in RUNTIME_API_ERROR_TYPES
            else "search_worker_exception",
            "diagnostic": traceback.format_exc(),
        }
        returncode = 1
    write_json_atomic(output, payload)
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
