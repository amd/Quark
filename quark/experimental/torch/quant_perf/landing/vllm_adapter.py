#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Landing adapter for vLLM, Quark Quant-Perf's default inference framework.

Chosen for the MVP after a real E2E run repeatedly hit an Atom-specific NCCL
crash (`Cuda failure 'no kernel image is available for execution on the
device'` inside `torch.distributed.barrier()`, ATOM ModelRunner subprocess)
that a cross-validation run of raw vLLM, on the same GPU with the same
quantized checkpoint, did NOT reproduce -- confirmed via
tests/spikes/README.md's 2026-07-07 "cross-validated with native vLLM" entry. vLLM is
therefore the working landing path until the Atom-specific root cause is
found; both adapters share the same OpenAI-compatible readiness probe
(landing/base.py:wait_ready), so nothing downstream (AccuracyGate, PerfOpt)
needs to know which one is running.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from quark.experimental.torch.mix_precision.vllm_args import (
    VLLM_ARGS_VERSION,
    VllmArgs,
    parse_vllm_args,
    validate_context_length,
)
from quark.experimental.torch.quant_perf.evaluation.execution import configure_vllm_cache_env, preparation_timeout_s
from quark.experimental.torch.quant_perf.landing.base import ensure_port_available, wait_ready
from quark.experimental.torch.quant_perf.runtime.backends import (
    configure_aiter_mxfp4_moe_ksplit,
    configure_mxfp4_runtime_env,
    hidden_activation,
    is_moe_model,
    is_mxfp4_moe_model,
    model_requires_aiter_runtime,
    resolve_kv_cache_dtype,
)
from quark.experimental.torch.quant_perf.runtime.resources import configure_gpu_visibility, parallel_resources
from quark.experimental.torch.quant_perf.session.spec import DEFAULT_SERVER_HOST, ServerHandle, Spec, StageError

if TYPE_CHECKING:
    from quark.experimental.torch.quant_perf.evaluation.throughput import ThroughputMeasurement
    from quark.experimental.torch.quant_perf.repair.types import RepairRequest, VerificationResult


class VllmBackend:
    """Bind workflow requests to vLLM without exposing native flags to callers."""

    engines = {"accuracy": "vllm", "throughput": "vllm", "serve": "vllm", "verify": "vllm"}

    def execution_engines(self, spec: Spec) -> dict[str, str]:
        return dict(self.engines)

    def prepare(self, spec: Spec) -> None:
        try:
            spec.resolve_vllm_options()
            preparation_timeout_s(
                {**os.environ, **spec.runtime_env}, spec.base_model, engine_options=spec.vllm_engine_options
            )
        except ValueError as error:
            raise StageError(
                "land",
                str(error),
                code=getattr(error, "code", "invalid_runtime_configuration"),
                diagnostic=getattr(error, "diagnostic", ""),
            ) from error
        spec.runtime.inference_engines = self.execution_engines(spec)

    def resources(self, spec: Spec) -> dict[str, int | float]:
        return {
            **parallel_resources(spec.vllm_engine_options),
            "gpu_memory_utilization": spec.vllm_gpu_memory_utilization,
        }

    def describe(self, spec: Spec) -> dict[str, Any]:
        return {
            "engines": self.execution_engines(spec),
            "inference_moe_backend": spec.effective_inference_moe_backend,
            "vllm_trust_remote_code": spec.vllm_trust_remote_code,
            "kv_cache_dtype": spec.vllm_kv_cache_dtype,
        }

    def fingerprint(self, spec: Spec, model_dir: str, env: dict[str, str]) -> dict[str, Any]:
        configure_aiter_mxfp4_moe_ksplit(env, model_dir, spec.vllm_moe_backend or spec.mxfp4_moe_backend)
        # The runtime resolves KV-cache storage from the evaluated checkpoint, so key on that.
        return {
            **self.describe(spec),
            "kv_cache_dtype": resolve_kv_cache_dtype(model_dir, spec.requested_vllm_kv_cache_dtype),
            "args": spec.inference_vllm_args,
            "args_version": VLLM_ARGS_VERSION,
        }

    def shape_trace_spec(self, spec: Spec) -> Spec | None:
        return replace(spec, vllm_extra_args=[*spec.vllm_extra_args, "--enforce-eager"])

    @staticmethod
    def _runtime_options(spec: Spec) -> dict[str, Any]:
        return dict(
            gpu_id=spec.gpu_id,
            tp=spec.tp,
            gpu_memory_utilization=spec.vllm_gpu_memory_utilization,
            moe_backend=spec.vllm_moe_backend,
            max_num_seqs=spec.vllm_max_num_seqs,
            trust_remote_code=spec.vllm_trust_remote_code,
            kv_cache_dtype=spec.requested_vllm_kv_cache_dtype,
            runtime_python=spec.runtime_python,
            runtime_env=spec.runtime_env,
            vllm_args=spec.inference_vllm_args,
        )

    def evaluate(self, spec: Spec, model_dir: str, **options: Any) -> float:
        from quark.experimental.torch.quant_perf.evaluation.gsm8k import gsm8k_eval_offline

        kwargs = {
            **self._runtime_options(spec),
            "profile": spec.eval_profile,
            "num_questions": spec.gsm8k_num_samples,
            **{key: value for key, value in options.items() if value is not None},
        }
        return gsm8k_eval_offline(model_dir=model_dir, **kwargs)

    def _benchmark_options(self, spec: Spec, options: dict[str, Any]) -> dict[str, Any]:
        return {
            **self._runtime_options(spec),
            "isl": spec.isl,
            "osl": spec.osl,
            "concurrency": spec.bench_concurrency,
            **options,
        }

    def measure(self, spec: Spec, model_dir: str, **options: Any) -> ThroughputMeasurement:
        from quark.experimental.torch.quant_perf.evaluation.throughput import measure_throughput

        return measure_throughput(model_dir, **self._benchmark_options(spec, options))

    def benchmark(self, spec: Spec, model_dir: str, **options: Any) -> float:
        from quark.experimental.torch.quant_perf.evaluation.throughput import throughput_benchmark

        return throughput_benchmark(model_dir, **self._benchmark_options(spec, options))

    def profile(self, spec: Spec, model_dir: str, profiler_dir: str, **options: Any) -> Path:
        from quark.experimental.torch.quant_perf.evaluation.throughput import profile_throughput

        return profile_throughput(model_dir, profiler_dir, **self._benchmark_options(spec, options))

    def serve(self, model_dir: str, spec: Spec, **options: Any) -> ServerHandle:
        return serve(model_dir, spec, **options)

    def verification_options(self, spec: Spec) -> dict[str, Any]:
        options = self._runtime_options(spec)
        options.pop("moe_backend")  # Included in the original native arguments.
        options["max_model_len"] = getattr(spec.eval_profile, "max_model_len", 4096)
        options["original_enforce_eager"] = bool(spec.vllm_engine_options.get("enforce_eager", False))
        return options

    def evaluate_repair(self, request: RepairRequest, *, runtime_env: dict[str, str]) -> float:
        from quark.experimental.torch.quant_perf.evaluation.gsm8k import gsm8k_eval_offline

        return gsm8k_eval_offline(
            request.quant_ckpt_dir,
            gpu_id=int(request.workload.get("gpu_id") or 0),
            num_questions=int(request.immutable_constraints.get("gsm8k_num_samples", 1319)),
            tp=int(request.workload.get("tp") or 1),
            gpu_memory_utilization=float(request.immutable_constraints.get("gpu_memory_utilization", 0.85)),
            profile=request.immutable_constraints.get("eval_profile"),
            trust_remote_code=bool(request.immutable_constraints.get("trust_remote_code", False)),
            vllm_args=request.immutable_constraints.get("vllm_args"),
            max_num_seqs=request.immutable_constraints.get("max_num_seqs"),
            runtime_python=str(request.immutable_constraints.get("runtime_python") or ""),
            kv_cache_dtype=request.immutable_constraints.get("kv_cache_dtype"),
            runtime_env=runtime_env,
            output_dir=request.immutable_constraints.get("verification_artifact_dir"),
        )

    def verify_repair(
        self,
        request: RepairRequest,
        *,
        runtime_env: dict[str, str],
        timeout_s: int,
        diagnostic_dir: Path | None,
    ) -> VerificationResult:
        from quark.experimental.torch.quant_perf.repair.evidence import (
            extract_failure_evidence,
            render_failure_evidence,
        )
        from quark.experimental.torch.quant_perf.repair.types import VerificationResult
        from quark.experimental.torch.quant_perf.repair.verifiers import verify_load_and_inference

        gpu_memory_utilization = float(
            request.immutable_constraints.get(
                "gpu_memory_utilization",
                0.85,
            )
        )
        max_model_len = int(
            request.immutable_constraints.get(
                "max_model_len",
                4096,
            )
        )
        common = {
            "quant_ckpt_dir": request.quant_ckpt_dir,
            "gpu_id": int(request.workload.get("gpu_id") or 0),
            "tp": int(request.workload.get("tp") or 1),
            "max_model_len": max_model_len,
            "max_num_seqs": request.immutable_constraints.get("max_num_seqs"),
            "trust_remote_code": bool(request.immutable_constraints.get("trust_remote_code", False)),
            "vllm_args": request.immutable_constraints.get("vllm_args"),
            "timeout_s": timeout_s,
            "runtime_python": str(request.immutable_constraints.get("runtime_python") or ""),
            "kv_cache_dtype": request.immutable_constraints.get("kv_cache_dtype"),
            "runtime_env": runtime_env,
            "validate_search_bindings": bool(request.immutable_constraints.get("validate_search_bindings", False)),
            "source_model_dir": request.model_dir,
            "checkpoint_adapter_path": str(request.immutable_constraints.get("checkpoint_adapter_path") or ""),
        }
        search_preparation = request.immutable_constraints.get("search_preparation")
        if search_preparation:
            # Formal inference and search can have different context/backend budgets.
            common["validate_search_bindings"] = False
        original_enforce_eager = bool(
            request.immutable_constraints.get(
                "original_enforce_eager",
                False,
            )
        )
        # Eager mode still loads the same weights and needs KV cache space.
        # Preserve the runtime budget so large models can reach inference.
        eager_passed, eager_failure = verify_load_and_inference(
            **common,
            enforce_eager=True,
            gpu_memory_utilization=gpu_memory_utilization,
            diagnostic_dir=diagnostic_dir / "eager" if diagnostic_dir else None,
        )
        checks = [
            {
                "mode": "eager",
                "passed": eager_passed,
                "failure": render_failure_evidence(extract_failure_evidence(eager_failure)) if eager_failure else "",
            }
        ]
        if not eager_passed:
            return VerificationResult(
                verifier="load_inference",
                passed=False,
                metrics={"checks": checks},
                failure=f"eager runtime: {eager_failure}",
            )

        original_passed: bool
        original_failure: str
        if original_enforce_eager:
            original_passed, original_failure = (
                eager_passed,
                eager_failure,
            )
        else:
            original_passed, original_failure = verify_load_and_inference(
                **common,
                enforce_eager=False,
                gpu_memory_utilization=gpu_memory_utilization,
                diagnostic_dir=diagnostic_dir / "original" if diagnostic_dir else None,
            )
        checks.append(
            {
                "mode": "original",
                "passed": original_passed,
                "failure": render_failure_evidence(extract_failure_evidence(original_failure))
                if original_failure
                else "",
            }
        )
        failure_mode = "original"
        if original_passed and search_preparation and request.immutable_constraints.get("validate_search_bindings"):
            from quark.experimental.torch.mix_precision.moe_backend import split_moe_backend_args

            search_args = search_preparation["runtime_args"]
            options = parse_vllm_args(split_moe_backend_args(search_args)[0])
            source_model = search_preparation.get("model_path") or request.model_dir
            search_passed, search_failure = verify_load_and_inference(
                **{
                    **common,
                    # Search preparation and adapters belong to the source checkpoint.
                    "quant_ckpt_dir": source_model,
                    "source_model_dir": source_model,
                    "vllm_args": search_args,
                    "validate_search_bindings": True,
                    "source_metadata": search_preparation["metadata"],
                    "search_moe_policy": search_preparation["moe_backend_resolution"],
                },
                enforce_eager=True,
                gpu_memory_utilization=float(options.get("gpu_memory_utilization", 0.75)),
                diagnostic_dir=diagnostic_dir / "search" if diagnostic_dir else None,
            )
            checks.append({"mode": "search", "passed": search_passed, "failure": search_failure})
            original_passed, original_failure = search_passed, search_failure
            failure_mode = "search"
        return VerificationResult(
            verifier="load_inference",
            passed=original_passed,
            metrics={"checks": checks},
            failure=("" if original_passed else f"{failure_mode} runtime: {original_failure}"),
        )

    def reproduction(self, spec: Spec, model_dir: str, **options: Any) -> dict[str, str]:
        runtime_python = spec.runtime_python or "python3"
        runtime_env = options["runtime_env"]
        effective_utilization = options["gpu_memory_utilization"]
        quant_ckpt = model_dir
        serve_script = (
            "from quark.experimental.torch.quant_perf.landing.vllm_adapter "
            "import start_vllm_server; "
            "start_vllm_server("
            f"model_dir={quant_ckpt!r}, "
            f"tp={spec.tp!r}, "
            f"port={spec.server_port!r}, "
            f"kv_cache_scheme={spec.requested_vllm_kv_cache_dtype!r}, "
            f"extra_args={spec.vllm_passthrough_args!r}, "
            f"gpu_id={spec.gpu_id!r}, "
            f"python_exe={runtime_python!r}, "
            f"runtime_env={runtime_env!r}"
            ").wait()"
        )
        benchmark_script = (
            "import json; "
            "from quark.experimental.torch.quant_perf.evaluation.throughput "
            "import measure_throughput; "
            "result = measure_throughput("
            f"{quant_ckpt!r}, "
            f"gpu_id={spec.gpu_id!r}, "
            f"isl={spec.isl!r}, "
            f"osl={spec.osl!r}, "
            f"tp={spec.tp!r}, "
            f"concurrency={spec.bench_concurrency!r}, "
            f"gpu_memory_utilization={effective_utilization!r}, "
            f"moe_backend={spec.vllm_moe_backend!r}, "
            f"trust_remote_code={spec.vllm_trust_remote_code!r}, "
            f"max_num_seqs={spec.vllm_max_num_seqs!r}, "
            f"kv_cache_dtype={spec.requested_vllm_kv_cache_dtype!r}, "
            f"vllm_args={spec.inference_vllm_args!r}, "
            f"runtime_python={runtime_python!r}, "
            f"runtime_env={runtime_env!r}"
            "); "
            "print(json.dumps(result.to_dict(), indent=2))"
        )
        return {"serve": serve_script, "benchmark": benchmark_script}


def configure_serving_environment(env: dict[str, str], model_dir: str, moe_backend: str) -> str:
    """Apply the same model-aware environment for serving and baseline profiles."""
    env["VLLM_PLUGINS"] = ""
    configure_vllm_cache_env(env, model_dir)

    uses_mxfp4_moe = is_mxfp4_moe_model(model_dir)
    backend = configure_mxfp4_runtime_env(
        env,
        enable_aiter_moe=uses_mxfp4_moe or model_requires_aiter_runtime(model_dir),
        select_mxfp4_moe_backend=uses_mxfp4_moe,
        moe_backend=moe_backend,
        has_experts=is_moe_model(model_dir),
        expert_activation=hidden_activation(model_dir),
    )
    configure_aiter_mxfp4_moe_ksplit(env, model_dir, moe_backend or backend)
    return backend


def start_vllm_server(
    model_dir: str,
    tp: int,
    port: int,
    kv_cache_scheme: str | None,
    profiler_dir: str | None = None,
    extra_args: list[str] | None = None,
    gpu_id: int = 0,
    python_exe: str = "",
    runtime_env: dict[str, str] | None = None,
    host: str = DEFAULT_SERVER_HOST,
    engine_defaults: dict[str, Any] | None = None,
) -> subprocess.Popen[bytes]:
    """Starts vLLM's OpenAI-compatible server. vLLM's quantization config is
    auto-detected from the checkpoint's config.json ("quantization": "quark")
    -- no extra flag needed, unlike Atom's --kv_cache_dtype requirement.

    profiler_dir enables PyTorch trace collection via vLLM's built-in
    /start_profile and /stop_profile endpoints (vllm.entrypoints.serve.profile),
    which are always mounted by register_vllm_serve_api_routers(). Passing
    profiler_dir only enables the capability -- actual capture is driven by
    collect.py's explicit POST /start_profile / POST /stop_profile calls,
    matching the same pattern used for Atom."""
    cmd, env, _ = vllm_server_launch(
        model_dir,
        tp,
        port,
        kv_cache_scheme,
        profiler_dir=profiler_dir,
        extra_args=extra_args,
        gpu_id=gpu_id,
        python_exe=python_exe,
        runtime_env=runtime_env,
        host=host,
        engine_defaults=engine_defaults,
    )
    return subprocess.Popen(cmd, env=env, start_new_session=True)


def vllm_server_launch(
    model_dir: str,
    tp: int,
    port: int,
    kv_cache_scheme: str | None,
    profiler_dir: str | None = None,
    extra_args: list[str] | None = None,
    gpu_id: int = 0,
    python_exe: str = "",
    runtime_env: dict[str, str] | None = None,
    host: str = DEFAULT_SERVER_HOST,
    engine_defaults: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, str], list[str]]:
    """Return the server command, its environment, and the engine flags it passes."""
    options = parse_vllm_args(list(extra_args or []), python_exe=python_exe, env=runtime_env)
    requested_dtype = options.get("kv_cache_dtype", kv_cache_scheme)
    # Compare resolved values: the shared args may already carry the model-specific dtype
    # (for example fp8_ds_mla), while the scheme is the dtype the user requested.
    if kv_cache_scheme is not None and resolve_kv_cache_dtype(model_dir, requested_dtype) != resolve_kv_cache_dtype(
        model_dir, kv_cache_scheme
    ):
        raise ValueError("conflicting --kv-cache-scheme/--kv-cache-dtype settings")
    kv_cache_dtype = resolve_kv_cache_dtype(model_dir, requested_dtype)
    defaults = {"gpu_memory_utilization": 0.85, **dict(engine_defaults or {})}
    profiler_defaults = dict(defaults.pop("profiler_config", {}) or {}) if profiler_dir else {}
    request = VllmArgs(list(extra_args or []), defaults=defaults, overrides={"kv_cache_dtype": kv_cache_dtype})
    resources = parallel_resources(
        request.resolve(
            required={"model": model_dir, "tensor_parallel_size": tp}, python_exe=python_exe, env=runtime_env
        )
    )
    cmd = [
        python_exe or sys.executable,
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        model_dir,
        "--tensor-parallel-size",
        str(tp),
        "--host",
        host,
        "--port",
        str(port),
    ]
    if profiler_dir:
        requested_profiler = options.get("profiler_config") or {}
        if requested_profiler.get("max_iterations") == 0:
            # An explicit unlimited capture also disables the sampling delay.
            profiler_defaults["delay_iterations"] = 0
        request = request.with_overrides(
            profiler_config={
                "profiler": "torch",
                "ignore_frontend": True,
                "torch_profiler_record_shapes": True,
                **profiler_defaults,
                **requested_profiler,
                # Each managed capture owns its output directory, including baseline traces.
                "torch_profiler_dir": profiler_dir,
            }
        )

    env = {
        **os.environ,
        **dict(runtime_env or {}),
        # Atom registers itself as a global vLLM platform plugin (vLLM's
        # load_general_plugins() picks it up regardless of which landing
        # framework is chosen), and that plugin's code has been observed to
        # be incompatible with the installed vLLM version on this host
        # (ModuleNotFoundError on vllm.v1.attention.backends.mla.prefill,
        # see tests/spikes/README.md) -- disable plugin auto-discovery so
        # this adapter gets a clean vLLM, not a partially-broken Atom one.
        "VLLM_PLUGINS": "",
    }
    configure_gpu_visibility(env, gpu_id, resources["local_gpu_count"])
    moe_backend = str(options.get("moe_backend", ""))
    backend = configure_serving_environment(env, model_dir, moe_backend)
    if backend == "flydsl" and moe_backend in {"", "auto"}:
        request = request.with_defaults(moe_backend="aiter", enable_prefix_caching=False)

    flags = request.to_cli()
    return [*cmd, *flags], env, flags


def serve(
    quant_ckpt_dir: str,
    spec: Spec,
    profiler_dir: str | None = None,
    timeout_s: int = 600,
) -> ServerHandle:
    """Starts vLLM on the quantized checkpoint and waits for it to become
    ready. profiler_dir wires up PyTorch trace collection via vLLM's built-in
    /start_profile and /stop_profile endpoints -- same collect.py flow as
    Atom, no code changes needed downstream."""
    ensure_port_available(spec.server_port, host=spec.server_host)
    extra_args = spec.profiling_vllm_args if profiler_dir else spec.vllm_passthrough_args
    engine_defaults: dict[str, Any] = {}
    if profiler_dir:
        engine_defaults = dict(
            gpu_memory_utilization=spec.vllm_gpu_memory_utilization,
            max_model_len=spec.isl + spec.osl + 256,
            max_num_seqs=spec.bench_concurrency,
            enable_prefix_caching=False,
        )
        if spec.osl > 32:
            from quark.experimental.torch.quant_perf.runtime.profiling import fusion_profile_window

            delay, steps = fusion_profile_window(spec.osl)
            # Use the managed decode sampling policy, with room for mixed steps.
            # TraceLens must still verify the actual steady-state coverage.
            engine_defaults["profiler_config"] = {
                "delay_iterations": delay,
                "max_iterations": min(2 * steps, spec.osl - delay - 1),
            }
        validate_context_length(spec.vllm_engine_options, spec.isl + spec.osl)
    proc = start_vllm_server(
        model_dir=quant_ckpt_dir,
        tp=spec.tp,
        port=spec.server_port,
        kv_cache_scheme=spec.requested_vllm_kv_cache_dtype,
        host=spec.server_host,
        profiler_dir=profiler_dir,
        extra_args=extra_args,
        engine_defaults=engine_defaults,
        gpu_id=spec.gpu_id,
        python_exe=spec.runtime_python,
        runtime_env=spec.runtime_env,
    )
    handle = ServerHandle(port=spec.server_port, proc=proc, process_group_id=proc.pid)
    if not wait_ready(spec.server_port, timeout_s=timeout_s, proc=proc, host=spec.server_host):
        returncode = proc.poll()
        handle.stop()
        raise StageError(
            "land",
            f"vLLM server on {spec.server_host}:{spec.server_port} never became ready",
            code="server_start_failed",
            diagnostic=(
                f"vLLM server exited with return code {returncode}"
                if returncode is not None
                else "vLLM server did not become ready before timeout"
            ),
        )
    return handle
