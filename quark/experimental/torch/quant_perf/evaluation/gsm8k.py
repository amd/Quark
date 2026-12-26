#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""GSM8K evaluation helpers used by AccuracyGate.

Primary path: offline evaluation via lm_eval's vllm backend (vllm_causallms),
with --apply_chat_template.  This is critical for chat-tuned models (Qwen3,
Llama-3-Instruct, etc.): Quark's evaluate_gsm8k_offline() uses a bare
completion prompt format ("Question: ... Answer:") without chat template, which
produces artificially low and unstable scores on chat models -- a 12.6% gap was
observed on Qwen3-0.6B fp8 where the server-mode (chat-template) result showed
gap≈0.  Using lm_eval vllm backend ensures both baseline and quantized evals
apply the same chat template, making the comparison valid.

"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

from quark.experimental.torch.mix_precision.vllm_args import VllmArgs, validate_context_length
from quark.experimental.torch.quant_perf.runtime.backends import (
    configure_aiter_mxfp4_moe_ksplit,
    configure_mxfp4_runtime_env,
    effective_moe_backend,
    hidden_activation,
    is_moe_model,
    is_mxfp4_moe_model,
    model_requires_aiter_runtime,
    resolve_kv_cache_dtype,
)
from quark.experimental.torch.quant_perf.runtime.resources import configure_gpu_visibility, single_engine_resources
from quark.experimental.torch.quant_perf.session.spec import EvalProfile, Spec

from .execution import (
    PreparationFailure,
    configure_vllm_cache_env,
    preparation_timeout_s,
    run_isolated_subprocess,
    subprocess_text,
)
from .preparation import preparation_succeeded, prepared_executor_backend
from .profile import prepare_eval_context


class DependencyError(RuntimeError):
    """lm_eval subprocess failed due to a missing Python package, not a model
    or accuracy problem. Repair cannot install dependencies, so callers should
    surface the error directly rather than burning code-generation rounds."""


class EvaluationFailure(RuntimeError):
    """Structured lm_eval subprocess failure with preserved diagnostics."""

    def __init__(
        self,
        model_dir: str,
        *,
        returncode: int | None = None,
        stdout: str = "",
        stderr: str = "",
        timed_out: bool = False,
        phase: str = "",
        elapsed_s: float | None = None,
        timeout_s: float | None = None,
    ):
        self.model_dir = model_dir
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out
        self.phase = phase
        self.elapsed_s = elapsed_s
        self.timeout_s = timeout_s
        super().__init__(
            f"lm_eval failed for {model_dir} (phase={phase}, returncode={returncode}, "
            f"elapsed={elapsed_s}s, budget={timeout_s}s)\n"
            f"stdout tail:\n{stdout[-12000:]}\n"
            f"stderr tail:\n{stderr[-12000:]}"
        )


_CHAT_TEMPLATE_OPTION = "--default-chat-template-kwargs"


def _atom_accuracy_spec(
    spec: Spec,
    *,
    gpu_memory_utilization: float,
    runtime_env: dict[str, str],
) -> Spec:
    """Apply the evaluation memory budget and the profile's chat-template switch to the server."""
    from quark.experimental.torch.quant_perf.landing.atom_adapter import launch_spec

    profile = spec.eval_profile
    if profile is None:
        raise ValueError("Atom GSM8K evaluation requires a frozen EvalProfile")
    template_kwargs = profile.chat_template_kwargs or (
        {"enable_thinking": profile.enable_thinking} if profile.enable_thinking is not None else {}
    )
    extra_args: list[str] = []
    if profile.apply_chat_template and template_kwargs:
        native = spec.server_option(_CHAT_TEMPLATE_OPTION)
        try:
            native_kwargs = json.loads(native) if native else {}
        except ValueError:
            native_kwargs = None
        if not isinstance(native_kwargs, dict):
            raise ValueError(f"{_CHAT_TEMPLATE_OPTION} must be a JSON object, got {native!r}")
        conflicts = sorted(key for key, value in template_kwargs.items() if native_kwargs.get(key, value) != value)
        if conflicts:
            raise ValueError(
                f"{_CHAT_TEMPLATE_OPTION} sets {', '.join(conflicts)} differently from the frozen evaluation profile"
            )
        # Appended after the native options, so Atom's argparse takes this merged value.
        extra_args = [_CHAT_TEMPLATE_OPTION, json.dumps({**native_kwargs, **template_kwargs}, separators=(",", ":"))]
    return launch_spec(
        spec,
        runtime_env=runtime_env,
        gpu_memory_utilization=gpu_memory_utilization,
        extra_args=extra_args,
    )


def gsm8k_eval_atom(
    model_dir: str,
    spec: Spec,
    *,
    num_questions: int | None = None,
    gpu_memory_utilization: float | None = None,
    runtime_env: dict[str, str] | None = None,
    output_dir: str | Path | None = None,
) -> float:
    """Evaluate GSM8K through a real Atom OpenAI-compatible server."""
    from quark.experimental.torch.quant_perf.landing import atom_adapter

    active_spec = _atom_accuracy_spec(
        spec,
        gpu_memory_utilization=(
            spec.inference_gpu_memory_utilization if gpu_memory_utilization is None else gpu_memory_utilization
        ),
        runtime_env={**spec.runtime_env, **(runtime_env or {})},
    )
    handle = atom_adapter.serve(model_dir, active_spec)
    try:
        return gsm8k_eval_openai(
            model_dir,
            host=active_spec.server_host,
            port=handle.port,
            concurrency=active_spec.bench_concurrency,
            num_questions=spec.gsm8k_num_samples if num_questions is None else num_questions,
            profile=active_spec.eval_profile,
            runtime_python=active_spec.runtime_python,
            runtime_env=active_spec.runtime_env,
            output_dir=output_dir,
            served_model_name=active_spec.served_model_name,
            trust_remote_code=spec.hf_trust_remote_code,
        )
    finally:
        handle.stop()


def gsm8k_eval_openai(
    model_dir: str,
    *,
    host: str,
    port: int,
    concurrency: int,
    num_questions: int = 1319,
    profile: EvalProfile | None = None,
    runtime_python: str = "",
    runtime_env: dict[str, str] | None = None,
    output_dir: str | Path | None = None,
    served_model_name: str = "",
    trust_remote_code: bool = False,
) -> float:
    """Run lm_eval against an already-running OpenAI-compatible server."""
    if profile is None:
        raise ValueError("gsm8k_eval_openai requires a frozen EvalProfile")
    request_host = "127.0.0.1" if host in ("", "0.0.0.0") else host
    chat = profile.apply_chat_template
    endpoint = "chat/completions" if chat else "completions"
    model_type = "local-chat-completions" if chat else "local-completions"
    model_args = (
        f"model={served_model_name or model_dir},base_url=http://{request_host}:{port}/v1/{endpoint},"
        f"num_concurrent={max(1, concurrency)},max_retries=3,timeout=1800,"
        f"max_length={profile.max_model_len},max_gen_toks={profile.max_gen_toks},"
        f"tokenized_requests=False,trust_remote_code={trust_remote_code}"
    )
    if not chat:
        # Without it, lm_eval loads the completions tokenizer from model=, which may be the served alias.
        model_args += f",tokenizer={profile.tokenizer or model_dir}"
    command = [
        *([runtime_python, "-m", "lm_eval"] if runtime_python else ["lm_eval"]),
        "--model",
        model_type,
        "--model_args",
        model_args,
        "--tasks",
        profile.task,
        "--num_fewshot",
        str(profile.num_fewshot),
        "--gen_kwargs",
        ",".join(f"{key}={value}" for key, value in profile.gen_kwargs.items()),
    ]
    if chat:
        command.append("--apply_chat_template")
        if profile.num_fewshot:
            command.append("--fewshot_as_multiturn")
    if profile.system_instruction:
        command.extend(["--system_instruction", profile.system_instruction])
    if profile.batch_size and profile.batch_size != "auto":
        command.extend(["--batch_size", profile.batch_size])
    return _run_lm_eval(
        model_dir,
        command=command,
        env={**os.environ, **dict(runtime_env or {})},
        num_questions=num_questions,
        profile=profile,
        runtime_python=runtime_python,
        output_dir=output_dir,
    )


def gsm8k_eval_offline(
    model_dir: str,
    gpu_id: int = 0,
    num_questions: int = 1319,
    tp: int = 1,
    gpu_memory_utilization: float | None = None,
    moe_backend: str = "",
    profile: EvalProfile | None = None,
    *,
    trust_remote_code: bool = False,
    max_num_seqs: int | None = None,
    runtime_python: str = "",
    runtime_env: dict[str, str] | None = None,
    output_dir: str | Path | None = None,
    kv_cache_dtype: str | None = None,
    request_cache_dir: str | Path | None = None,
    vllm_args: list[str] | None = None,
) -> float:
    """Evaluate GSM8K accuracy using lm_eval's vllm offline backend.

    Uses vllm_causallms (lm_eval --model vllm) with the session's frozen
    EvalProfile. Chat templates and thinking controls are applied only when the
    profile requests them. No HTTP server is required.

    tp: tensor parallel size for large models that don't fit on a single GPU.
    Pass num_questions < 1319 for a lightweight spot-check (maps to --limit).
    """
    if profile is None:
        raise ValueError("gsm8k_eval_offline requires a frozen EvalProfile")
    options = VllmArgs(list(vllm_args or [])).resolve(
        required={"tensor_parallel_size": tp}, python_exe=runtime_python, env=runtime_env
    )
    resources = single_engine_resources(options)
    executor = prepared_executor_backend(options)
    # Direct API callers may supply a legacy explicit profile without a cache.
    # Managed callers prepare once, before baseline/result-cache decisions.
    if request_cache_dir is None or not profile.requests_hash:
        # Retain the TemporaryDirectory owner for the entire evaluation call.
        if output_dir is None:
            context_workspace = tempfile.TemporaryDirectory(prefix="quark-eval-context-")
            prepared_root = Path(context_workspace.name)
        else:
            prepared_root = Path(output_dir)
        profile = prepare_eval_context(
            model_dir,
            profile,
            num_samples=num_questions,
            artifact_dir=prepared_root,
            runtime_python=runtime_python,
            runtime_env=runtime_env,
            trust_remote_code=trust_remote_code,
        )
        request_cache_dir = prepared_root / "requests"
    cache_root = Path(request_cache_dir) / profile.requests_hash
    kv_cache_dtype = resolve_kv_cache_dtype(model_dir, kv_cache_dtype)
    env = {
        **os.environ,
        **dict(runtime_env or {}),
        "VLLM_PLUGINS": "",
        "LM_HARNESS_CACHE_PATH": str(cache_root),
        "QUARK_QUANT_PERF_EVAL_CONTEXT": str(cache_root / "context.json"),
    }
    configure_gpu_visibility(env, gpu_id, resources["local_gpu_count"])
    configure_vllm_cache_env(env, model_dir)
    # Enable AITER when required by either the quantization scheme or model
    # architecture. Runtime backend selection is independent of whether vLLM
    # executes eagerly or with CUDA graphs.
    uses_mxfp4_moe = is_mxfp4_moe_model(model_dir)
    requires_aiter_runtime = model_requires_aiter_runtime(model_dir)
    # Repair evaluation passes the backend only through vllm_args; configure for what vLLM will use.
    runtime_moe_backend = effective_moe_backend(moe_backend, options)
    backend = configure_mxfp4_runtime_env(
        env,
        enable_aiter_moe=uses_mxfp4_moe or requires_aiter_runtime,
        select_mxfp4_moe_backend=uses_mxfp4_moe,
        moe_backend=runtime_moe_backend,
        has_experts=is_moe_model(model_dir),
        expert_activation=hidden_activation(model_dir),
    )
    configure_aiter_mxfp4_moe_ksplit(env, model_dir, runtime_moe_backend or backend)
    engine_defaults: dict[str, Any] = {
        "gpu_memory_utilization": 0.85,
        "max_model_len": profile.max_model_len,
        "tensor_parallel_size": tp,
        "trust_remote_code": trust_remote_code,
        "kv_cache_dtype": kv_cache_dtype,
    }
    if max_num_seqs is not None:
        engine_defaults["max_num_seqs"] = max_num_seqs
    if moe_backend:
        engine_defaults["moe_backend"] = moe_backend
    elif backend == "flydsl":
        engine_defaults.update(moe_backend="aiter", enable_prefix_caching=False)
    request = VllmArgs(list(vllm_args or []), defaults=engine_defaults)
    validate_context_length(request.resolve(python_exe=runtime_python, env=runtime_env), profile.max_model_len)
    request = request.with_overrides(max_model_len=profile.max_model_len, distributed_executor_backend=executor)
    if gpu_memory_utilization is not None:
        request = request.with_overrides(gpu_memory_utilization=gpu_memory_utilization)
    model_args: dict[str, Any] = {
        "pretrained": model_dir,
        "max_gen_toks": profile.max_gen_toks,
        **engine_defaults,
        **request.overrides,
        "distributed_executor_backend": executor,
    }
    if profile.enable_thinking is not None:
        model_args["enable_thinking"] = profile.enable_thinking
    if profile.think_end_token:
        model_args["think_end_token"] = profile.think_end_token
    command = [
        runtime_python or sys.executable,
        "-m",
        "quark.experimental.torch.quant_perf.evaluation.lm_eval_launcher",
        "--model",
        "quark-prepared-vllm",
        "--model_args",
        json.dumps(model_args),
        "--tasks",
        profile.task,
        "--num_fewshot",
        str(profile.num_fewshot),
        "--gen_kwargs",
        ",".join(f"{key}={value}" for key, value in profile.gen_kwargs.items()),
        "--cache_requests",
        "true",
    ]
    if profile.apply_chat_template:
        command.append("--apply_chat_template")
    if profile.system_instruction:
        command.extend(["--system_instruction", profile.system_instruction])
    command.extend(["--batch_size", profile.batch_size])
    return _run_lm_eval(
        model_dir,
        command=command,
        env=env,
        num_questions=num_questions,
        profile=profile,
        runtime_python=runtime_python,
        output_dir=output_dir,
        vllm_request=request,
        vllm_required={"model": model_dir, "tensor_parallel_size": tp, "distributed_executor_backend": executor},
    )


def _run_lm_eval(
    model_dir: str,
    *,
    command: list[str],
    env: dict[str, str],
    num_questions: int,
    profile: EvalProfile,
    runtime_python: str,
    output_dir: str | Path | None,
    vllm_request: VllmArgs | None = None,
    vllm_required: dict[str, Any] | None = None,
) -> float:
    """Run lm_eval and read its GSM8K score.

    ``vllm_request`` marks the in-process vLLM evaluator, whose engine preparation
    has its own deadline, and ``vllm_required`` lists the engine arguments it must
    resolve. Without them lm_eval only queries a running server.
    """
    limit_args = ["--limit", str(num_questions)] if num_questions < 1319 else []
    output_context: AbstractContextManager[str]
    if output_dir is None:
        output_context = tempfile.TemporaryDirectory()
    else:
        persistent = Path(output_dir)
        persistent.mkdir(parents=True, exist_ok=True)
        output_context = nullcontext(str(persistent))

    with output_context as out_dir:
        eval_command = command + [
            "--output_path",
            out_dir,
            "--log_samples",
        ]
        artifact_root = Path(out_dir).resolve()
        preparation_timeout: float | None = None
        status_path: Path | None = None
        if vllm_request is not None:
            env["QUARK_QUANT_PERF_EVAL_DIAGNOSTICS"] = str(artifact_root / "context_diagnostics.json")

            request_path = artifact_root / "vllm_args.json"
            request_path.write_text(
                json.dumps(
                    {
                        "request": vllm_request.to_dict(),
                        "required": dict(vllm_required or {}),
                        "minimum_context": profile.max_model_len,
                    },
                    indent=2,
                )
            )
            env["QUARK_QUANT_PERF_VLLM_ARGS"] = str(request_path)
            try:
                preparation_timeout = preparation_timeout_s(
                    env, model_dir, engine_options=vllm_request.resolve(python_exe=runtime_python, env=env)
                )
            except ValueError as error:
                raise EvaluationFailure(model_dir, stderr=str(error), phase="preparation") from error
            status_path = artifact_root / "preparation.json"
        (artifact_root / "command.json").write_text(
            json.dumps(
                {
                    "argv": eval_command + limit_args,
                    "preparation_timeout_s": preparation_timeout,
                    "evaluation_timeout_s": 7200,
                    "evaluator": "lm_eval_vllm_offline" if vllm_request is not None else "lm_eval_openai_server",
                },
                indent=2,
            )
        )
        (artifact_root / "profile.json").write_text(json.dumps(profile.to_dict(), indent=2, sort_keys=True))
        try:
            proc = run_isolated_subprocess(
                eval_command + limit_args,
                capture_output=True,
                timeout=7200,
                env=env,
                preparation_timeout=preparation_timeout,
                preparation_status_path=status_path,
            )
        except subprocess.TimeoutExpired as exc:
            stderr = subprocess_text(exc.stderr)
            if getattr(exc, "phase", None) == "preparation":
                stderr = (
                    f"{exc}; increase QUARK_QUANT_PERF_PREPARATION_TIMEOUT_S (seconds) to allow more time\n{stderr}"
                )
            (artifact_root / "stdout.log").write_text(subprocess_text(exc.stdout or exc.output))
            (artifact_root / "stderr.log").write_text(stderr)
            raise EvaluationFailure(
                model_dir,
                stdout=subprocess_text(exc.stdout or exc.output),
                stderr=stderr,
                timed_out=True,
                phase=getattr(exc, "phase", "evaluation"),
                elapsed_s=getattr(exc, "elapsed", None),
                timeout_s=exc.timeout,
            ) from exc
        except PreparationFailure as exc:
            (artifact_root / "stdout.log").write_text(exc.stdout)
            (artifact_root / "stderr.log").write_text(exc.stderr)
            raise EvaluationFailure(
                model_dir,
                stdout=exc.stdout,
                stderr=f"{exc}\n{exc.stderr}",
                phase=exc.phase,
                elapsed_s=exc.elapsed,
            ) from exc
        (artifact_root / "stdout.log").write_text(subprocess_text(proc.stdout))
        (artifact_root / "stderr.log").write_text(subprocess_text(proc.stderr))
        phase = "evaluation" if status_path is None or preparation_succeeded(status_path) else "preparation"
        if proc.returncode != 0:
            _classify_lm_eval_failure(
                env,
                model_dir,
                runtime_python=runtime_python,
                returncode=proc.returncode,
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                phase=phase,
                dependency_probe="vllm" if vllm_request is not None else "api",
            )
        try:
            return read_gsm8k_score(Path(out_dir), profile=profile)
        except RuntimeError as exc:
            if "no results" not in str(exc):
                raise
            raise EvaluationFailure(
                model_dir,
                returncode=proc.returncode,
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
                phase=phase,
            ) from exc


def _classify_lm_eval_failure(
    lm_eval_env: dict[str, Any],
    model_dir: str,
    *,
    runtime_python: str = "",
    returncode: int | None = None,
    stdout: str = "",
    stderr: str = "",
    phase: str = "",
    dependency_probe: str = "vllm",
) -> None:
    """Called when lm_eval exits non-zero.

    Runs a targeted import probe **in the same environment lm_eval used** to
    distinguish a Python dependency error (ModuleNotFoundError/ImportError at
    import time) from a real model/accuracy failure.  Raises DependencyError
    for the former so AccuracyGate skips repair and surfaces an actionable
    message; raises a plain RuntimeError for the latter so repair can attempt a
    fix.
    """
    import sys as _sys

    # Probe using the same env as lm_eval so PYTHONPATH/ROCR_VISIBLE_DEVICES
    # match -- a probe against the bare system environment could give a false
    # negative if framework_repo was injected via PYTHONPATH.
    probe = (
        (
            "import vllm.model_executor.layers.quantization; "
            "import vllm.model_executor.layers.quantization.compressed_tensors"
        )
        if dependency_probe == "vllm"
        else "import lm_eval; import aiohttp; import requests; import tenacity; import tqdm"
    )
    probe_result = subprocess.run(
        [runtime_python or _sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        env=lm_eval_env,
    )
    if probe_result.returncode != 0:
        probe_stderr = probe_result.stderr
        missing = None
        for line in probe_stderr.splitlines():
            if "ModuleNotFoundError: No module named" in line:
                missing = line.split("No module named")[-1].strip().strip("'\"")
                break
            if "ImportError:" in line:
                missing = line.split("ImportError:")[-1].strip()
                break
        if missing:
            _pkg_map = {"compressed_tensors": "compressed-tensors"}
            pkg = next(
                (v for k, v in _pkg_map.items() if k in missing),
                missing.split(".")[0].replace("_", "-"),
            )
            raise DependencyError(
                f"lm_eval failed because a Python dependency is missing or incompatible: "
                f"'{missing}'. "
                f"Fix: pip install --upgrade '{pkg}' then re-run quark.experimental.torch.quant_perf. "
                f"(repair cannot fix dependency installation issues.)"
            )
    raise EvaluationFailure(
        model_dir,
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
        phase=phase,
    )


def read_gsm8k_score(
    out_dir: Path,
    profile: EvalProfile | None = None,
) -> float:
    result_files = list(out_dir.rglob("results*.json"))
    if not result_files:
        raise RuntimeError(f"lm_eval produced no results*.json under {out_dir}")
    result_path = max(
        result_files,
        key=lambda path: (path.stat().st_mtime_ns, str(path)),
    )
    data = json.loads(result_path.read_text())
    results = data["results"]
    if profile is not None:
        task = results.get(profile.task)
        if task is None:
            raise RuntimeError(f"task {profile.task!r} not found in results keys: {list(results)}")
        if profile.metric not in task:
            raise RuntimeError(f"metric {profile.metric!r} not found for task {profile.task!r}")
        return task[profile.metric]
    # Accept any gsm8k variant task name (gsm8k, gsm8k_cot_zeroshot, etc.)
    for key in results:
        if "gsm8k" in key:
            return results[key]["exact_match,flexible-extract"]
    raise RuntimeError(f"no gsm8k task found in results keys: {list(results)}")
