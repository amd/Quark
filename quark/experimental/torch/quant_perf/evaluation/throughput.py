#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Comparable, noise-aware throughput measurement."""

from __future__ import annotations

import hashlib
import json
import os
import re
import statistics
import subprocess
import textwrap
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from quark.experimental.torch.mix_precision.vllm_args import VllmArgs, decode_benchmark_args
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

from .execution import configure_vllm_cache_env, run_isolated_subprocess, subprocess_text

# Fresh engines often run their first one or two generations about 10% slow
# (lazy kernel selection, allocator growth). Warm up until two consecutive
# generations agree, so the slow tail is not mistaken for a timed sample.
WARMUP_MIN_RUNS = 2
WARMUP_MAX_RUNS = 4
WARMUP_STABILITY_RELATIVE = 0.01


def throughput_warmup_protocol() -> dict[str, float]:
    """Identity of the warmup rule, for fingerprints of reusable throughput samples."""
    return {
        "min": WARMUP_MIN_RUNS,
        "max": WARMUP_MAX_RUNS,
        "consecutive_relative_agreement": WARMUP_STABILITY_RELATIVE,
    }


if TYPE_CHECKING:
    from quark.experimental.torch.quant_perf.session.spec import Spec


class BenchmarkFailure(RuntimeError):
    """Structured throughput subprocess failure with diagnostics."""

    def __init__(
        self,
        model_dir: str,
        *,
        stdout: str = "",
        stderr: str = "",
        timed_out: bool = False,
        bench_error: str = "",
    ):
        self.model_dir = model_dir
        self.stdout = stdout
        self.stderr = stderr
        self.timed_out = timed_out
        self.bench_error = bench_error
        super().__init__(
            f"throughput_benchmark failed for {model_dir}: {bench_error}\n"
            f"stdout tail:\n{stdout[-12000:]}\n"
            f"stderr tail:\n{stderr[-12000:]}"
        )


@dataclass(frozen=True)
class ThroughputMeasurement:
    """Robust warm-throughput evidence from one fresh model process."""

    samples_tps: tuple[float, ...]
    median_tps: float
    mad_tps: float
    relative_mad: float
    warmup_tps: float | None
    stable: bool
    discarded_samples_tps: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["samples_tps"] = list(self.samples_tps)
        value["discarded_samples_tps"] = list(self.discarded_samples_tps)
        return value

    @classmethod
    def from_dict(
        cls,
        value: dict[str, Any],
    ) -> ThroughputMeasurement:
        median_tps = float(value["median_tps"])
        samples = tuple(float(sample) for sample in value.get("samples_tps", []))
        discarded = tuple(float(sample) for sample in value.get("discarded_samples_tps", []))
        return cls(
            samples_tps=samples or (median_tps,),
            median_tps=median_tps,
            mad_tps=float(value.get("mad_tps") or 0.0),
            relative_mad=float(value.get("relative_mad") or 0.0),
            warmup_tps=(float(value["warmup_tps"]) if value.get("warmup_tps") is not None else None),
            stable=bool(value.get("stable", True)),
            discarded_samples_tps=discarded,
        )


def _sample_statistics(
    samples: tuple[float, ...],
) -> tuple[float, float, float]:
    median_tps = float(statistics.median(samples))
    deviations = tuple(abs(value - median_tps) for value in samples)
    mad_tps = float(statistics.median(deviations))
    relative_mad = mad_tps / median_tps if median_tps > 0 else 1.0
    return median_tps, mad_tps, relative_mad


def _stable_tail(
    samples: list[float],
    required_samples: int,
    *,
    relative_mad_limit: float,
    max_deviation_limit: float,
) -> tuple[float, ...] | None:
    """Return a consecutive warm suffix only when every sample is close."""
    if required_samples <= 0 or len(samples) < required_samples:
        return None
    window = tuple(samples[-required_samples:])
    median_tps, _, relative_mad = _sample_statistics(window)
    max_relative_deviation = max(abs(value - median_tps) for value in window) / median_tps if median_tps > 0 else 1.0
    if relative_mad <= relative_mad_limit and max_relative_deviation <= max_deviation_limit:
        return window
    return None


def num_prompts_for(concurrency: int, isl: int, osl: int) -> int:
    """Choose enough requests to amortize pipeline ramp-up and drain."""
    seq_cost = isl + osl
    if seq_cost <= 1024:
        factor = 10
    elif seq_cost <= 4096:
        factor = 5
    elif seq_cost <= 16384:
        factor = 3
    else:
        factor = 2
    return max(concurrency * factor, concurrency)


def throughput_gain(new_tps: float, base_tps: float) -> float:
    """Return a guarded new/base throughput ratio."""
    if base_tps <= 0.0 or new_tps <= 0.0:
        return 0.0
    return new_tps / base_tps


def _run_throughput(
    model_dir: str,
    gpu_id: int = 0,
    isl: int = 1024,
    osl: int = 1024,
    num_prompts: int | None = None,
    tp: int = 1,
    concurrency: int = 64,
    gpu_memory_utilization: float | None = None,
    timed_samples: int = 3,
    max_timed_samples: int = 4,
    moe_backend: str = "",
    runtime_python: str = "",
    runtime_env: dict[str, str] | None = None,
    trust_remote_code: bool = False,
    max_num_seqs: int | None = None,
    kv_cache_dtype: str | None = None,
    vllm_args: list[str] | None = None,
    profiler_dir: str | None = None,
    artifacts_dir: str | None = None,
    source_expected: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Measure output throughput in a fresh, warmed subprocess."""
    options = VllmArgs(list(vllm_args or [])).resolve(
        required={"tensor_parallel_size": tp}, python_exe=runtime_python, env=runtime_env
    )
    resources = single_engine_resources(options)
    kv_cache_dtype = resolve_kv_cache_dtype(model_dir, kv_cache_dtype)
    if num_prompts is None:
        num_prompts = num_prompts_for(concurrency, isl, osl)
    subprocess_env = {
        **os.environ,
        **dict(runtime_env or {}),
        "VLLM_PLUGINS": "",
    }
    configure_gpu_visibility(subprocess_env, gpu_id, resources["local_gpu_count"])
    configure_vllm_cache_env(subprocess_env, model_dir)
    uses_mxfp4_moe = is_mxfp4_moe_model(model_dir)
    runtime_moe_backend = effective_moe_backend(moe_backend, options)
    backend = configure_mxfp4_runtime_env(
        subprocess_env,
        enable_aiter_moe=uses_mxfp4_moe or model_requires_aiter_runtime(model_dir),
        select_mxfp4_moe_backend=uses_mxfp4_moe,
        moe_backend=runtime_moe_backend,
        has_experts=is_moe_model(model_dir),
        expert_activation=hidden_activation(model_dir),
    )
    configure_aiter_mxfp4_moe_ksplit(subprocess_env, model_dir, runtime_moe_backend or backend)
    if max_num_seqs is None:
        max_num_seqs = min(concurrency, num_prompts)
    request = decode_benchmark_args(
        list(vllm_args or []),
        isl=isl,
        osl=osl,
        tp=tp,
        concurrency=concurrency,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_seqs=max_num_seqs,
        trust_remote_code=trust_remote_code,
        kv_cache_dtype=kv_cache_dtype,
        moe_backend=(moe_backend or "aiter") if moe_backend or backend == "flydsl" else "",
    )
    if source_expected:
        request = request.with_overrides(
            worker_extension_cls="quark.experimental.torch.quant_perf.runtime.profiling.FusionSourceWorkerExtension"
        )
    if profiler_dir:
        from quark.experimental.torch.quant_perf.runtime.profiling import fusion_profile_window

        profile_delay, profile_steps = fusion_profile_window(osl)
        request = request.with_overrides(
            profiler_config={
                "profiler": "torch",
                "torch_profiler_dir": str(Path(profiler_dir).resolve()),
                "torch_profiler_record_shapes": True,
                "torch_profiler_with_stack": False,
                "ignore_frontend": True,
                "delay_iterations": profile_delay,
                "max_iterations": profile_steps,
            }
        )
    script = f"""
import os, time, sys, json, random, hashlib
os.environ["VLLM_PLUGINS"] = ""
from vllm import LLM, SamplingParams
from quark.experimental.torch.mix_precision.vllm_args import VllmArgs, validate_context_length
try:
    _cfg = json.load(open(os.path.join({model_dir!r}, "config.json")))
    _vocab = _cfg.get("vocab_size") or (_cfg.get("text_config") or {{}}).get("vocab_size") or 32000
except Exception:
    _vocab = 32000
_hi = max(100, min(int(_vocab) - 1, 30000))
random.seed(1234)
prompts = [{{"prompt_token_ids": [random.randint(5, _hi) for _ in range({isl})]}}
           for _ in range({num_prompts})]
params = SamplingParams(max_tokens={osl}, temperature=0.0, ignore_eos=True)
engine_args = VllmArgs.from_dict({request.to_dict()!r}).resolve(required={{"model": {model_dir!r}, "tensor_parallel_size": {tp}}})
validate_context_length(engine_args, {isl + osl})
llm = LLM(**engine_args)
workload = {{"prompt_sha256": hashlib.sha256(json.dumps(prompts, sort_keys=True).encode()).hexdigest(),
            "sampling": {{"max_tokens": {osl}, "temperature": 0.0, "ignore_eos": True}},
            "engine_args": {{key: value for key, value in engine_args.items() if key != "profiler_config"}}}}
print("WORKLOAD_RECEIPT=" + json.dumps(workload, default=str), flush=True)
def observe_source(phase):
    if {source_expected!r}:
        workers = llm.collective_rpc("quant_perf_source_receipt", args=({source_expected!r},))
        print("SOURCE_RECEIPT=" + json.dumps({{"phase": phase, "driver_pid": os.getpid(), "workers": workers}}), flush=True)
def run_once():
    t0 = time.monotonic()
    outputs = llm.generate(prompts, params)
    elapsed = time.monotonic() - t0
    n_done = len(outputs)
    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    if n_done != {num_prompts} or any(len(o.outputs[0].token_ids) != {osl} for o in outputs) or elapsed <= 0:
        print(f"BENCH_ERROR=completed={{n_done}}/{num_prompts} tokens={{total_tokens}} elapsed={{elapsed:.3f}}")
        sys.exit(2)
    return total_tokens / elapsed

warmup_samples = [run_once()]
while len(warmup_samples) < {WARMUP_MAX_RUNS} and (
    len(warmup_samples) < {WARMUP_MIN_RUNS}
    or abs(warmup_samples[-1] - warmup_samples[-2]) / max(warmup_samples[-1], warmup_samples[-2])
    > {WARMUP_STABILITY_RELATIVE}
):
    warmup_samples.append(run_once())
warmup_tps = warmup_samples[-1]
observe_source("before")
if {bool(profiler_dir)!r}:
    llm.start_profile()
    try:
        run_once()
    finally:
        llm.stop_profile()
    observe_source("after")
    print("PROFILE_RESULT=" + json.dumps({{"completed": True, "num_prompts": {num_prompts}, "output_tokens": {num_prompts * osl}}}))
    sys.exit(0)
samples = [run_once() for _ in range({timed_samples})]
median = sorted(samples)[len(samples) // 2]
mad = sorted(abs(value - median) for value in samples)[len(samples) // 2]
relative_mad = mad / median if median > 0 else 1.0
if relative_mad > 0.01 and len(samples) < {max_timed_samples}:
    samples.append(run_once())
    ordered = sorted(samples)
    mid = len(ordered) // 2
    median = (
        ordered[mid]
        if len(ordered) % 2
        else (ordered[mid - 1] + ordered[mid]) / 2.0
    )
    deviations = sorted(abs(value - median) for value in samples)
    dmid = len(deviations) // 2
    mad = (
        deviations[dmid]
        if len(deviations) % 2
        else (deviations[dmid - 1] + deviations[dmid]) / 2.0
    )
    relative_mad = mad / median if median > 0 else 1.0
observe_source("after")
print("THROUGHPUT_RESULT=" + json.dumps({{
    "samples_tps": samples,
    "warmup_tps": warmup_tps,
    "warmup_samples_tps": warmup_samples,
    "stable": relative_mad <= 0.015,
}}))
"""
    script = "def main():\n" + textwrap.indent(script, "    ") + "\nif __name__ == '__main__':\n    main()\n"
    evidence = Path(artifacts_dir or profiler_dir) if artifacts_dir or profiler_dir else None
    if evidence:
        from quark.experimental.torch.quant_perf.session.persistence import write_json_atomic

        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "run.py").write_text(script)
        subprocess_env["PYTHONPYCACHEPREFIX"] = str((evidence / "pycache").resolve())
        write_json_atomic(
            evidence / "invocation.json",
            {
                "argv": [runtime_python or "python3", str(evidence / "run.py")],
                "model": model_dir,
                "isl": isl,
                "osl": osl,
                "num_prompts": num_prompts,
                "concurrency": concurrency,
                "seed": 1234,
                "warmup_generations": throughput_warmup_protocol(),
                "engine_request": request.to_dict(),
                "source_expected": source_expected,
                "profile_delay_iterations": profile_delay if profiler_dir else None,
                "profile_max_iterations": profile_steps if profiler_dir else None,
                "script_sha256": hashlib.sha256(script.encode()).hexdigest(),
                "python_pycache_prefix": subprocess_env["PYTHONPYCACHEPREFIX"],
            },
        )
    try:
        result = run_isolated_subprocess(
            [runtime_python or "python3", str(evidence / "run.py")]
            if evidence
            else [runtime_python or "python3", "-c", script],
            capture_output=True,
            timeout=3600,
            env=subprocess_env,
        )
    except subprocess.TimeoutExpired as exc:
        if evidence:
            (evidence / "stdout.log").write_text(subprocess_text(exc.stdout or exc.output))
            (evidence / "stderr.log").write_text(subprocess_text(exc.stderr))
            write_json_atomic(
                evidence / "completion.json", {"returncode": None, "error": "TimeoutExpired", "timed_out": True}
            )
        raise BenchmarkFailure(
            model_dir,
            stdout=subprocess_text(exc.stdout or exc.output),
            stderr=subprocess_text(exc.stderr),
            timed_out=True,
            bench_error="timeout",
        ) from exc
    if evidence:
        (evidence / "stdout.log").write_text(result.stdout)
        (evidence / "stderr.log").write_text(result.stderr)
        write_json_atomic(evidence / "completion.json", {"returncode": result.returncode})
    if result.returncode != 0:
        raise BenchmarkFailure(model_dir, stdout=result.stdout, stderr=result.stderr)
    return result


def measure_throughput(
    model_dir: str,
    gpu_id: int = 0,
    isl: int = 1024,
    osl: int = 1024,
    num_prompts: int | None = None,
    tp: int = 1,
    concurrency: int = 64,
    gpu_memory_utilization: float | None = None,
    timed_samples: int = 3,
    max_timed_samples: int = 4,
    moe_backend: str = "",
    runtime_python: str = "",
    runtime_env: dict[str, str] | None = None,
    trust_remote_code: bool = False,
    max_num_seqs: int | None = None,
    kv_cache_dtype: str | None = None,
    vllm_args: list[str] | None = None,
    *,
    artifacts_dir: str | None = None,
    source_expected: dict[str, str] | None = None,
) -> ThroughputMeasurement:
    """Measure the shared offline workload in a fresh warmed process."""
    result = _run_throughput(
        model_dir,
        gpu_id,
        isl,
        osl,
        num_prompts,
        tp,
        concurrency,
        gpu_memory_utilization,
        timed_samples,
        max_timed_samples,
        moe_backend,
        runtime_python,
        runtime_env,
        trust_remote_code,
        max_num_seqs,
        kv_cache_dtype,
        vllm_args,
        artifacts_dir=artifacts_dir,
        source_expected=source_expected,
    )
    for line in result.stdout.splitlines():
        if line.startswith("THROUGHPUT_RESULT="):
            payload = json.loads(line.split("=", 1)[1])
            samples = tuple(float(value) for value in payload["samples_tps"])
            median_tps = float(statistics.median(samples))
            deviations = tuple(abs(value - median_tps) for value in samples)
            mad_tps = float(statistics.median(deviations))
            relative_mad = mad_tps / median_tps if median_tps > 0 else 1.0
            return ThroughputMeasurement(
                samples_tps=samples,
                median_tps=median_tps,
                mad_tps=mad_tps,
                relative_mad=relative_mad,
                warmup_tps=(float(payload["warmup_tps"]) if payload.get("warmup_tps") is not None else None),
                stable=bool(
                    payload.get(
                        "stable",
                        relative_mad <= 0.015,
                    )
                ),
            )
        if line.startswith("THROUGHPUT="):
            value = float(line.split("=", 1)[1])
            return ThroughputMeasurement(
                samples_tps=(value,),
                median_tps=value,
                mad_tps=0.0,
                relative_mad=0.0,
                warmup_tps=None,
                stable=True,
            )
    bench_error = next(
        (line for line in result.stdout.splitlines() if line.startswith("BENCH_ERROR=")),
        "",
    )
    raise BenchmarkFailure(
        model_dir,
        stdout=result.stdout,
        stderr=result.stderr,
        bench_error=bench_error,
    )


def profile_throughput(model_dir: str, profiler_dir: str, **options: Any) -> Path:
    """Profile the timing workload; profiler timing is never a TPS result."""
    from quark.experimental.torch.quant_perf.perfopt.collect import select_engine_rank0_trace

    directory = Path(profiler_dir).resolve()
    if directory.exists() and any(directory.rglob("*.pt.trace.json*")):
        raise ValueError("profile output directory already contains a trace")
    result = _run_throughput(model_dir, profiler_dir=str(directory), **options)
    completed = any(line.startswith("PROFILE_RESULT=") for line in result.stdout.splitlines())
    trace = select_engine_rank0_trace(list(directory.rglob("*.pt.trace.json.gz")))
    if not completed or trace is None:
        raise BenchmarkFailure(
            model_dir, stdout=result.stdout, stderr=result.stderr, bench_error="missing complete rank-0 profile"
        )
    return trace


def atom_benchmark_command(
    spec: Spec,
    model_dir: str,
    *,
    num_prompts: int,
    num_warmups: int,
    seed: int = 42,
) -> list[str]:
    """Return Atom's online benchmark command for the server launched from ``spec``."""
    request_host = "127.0.0.1" if spec.server_host in ("", "0.0.0.0") else spec.server_host
    return [
        spec.runtime_python or "python3",
        "-m",
        "atom.benchmarks.benchmark_serving",
        "--backend",
        "openai",
        "--base-url",
        f"http://{request_host}:{spec.server_port}",
        "--endpoint",
        "/v1/completions",
        "--model",
        spec.served_model_name or model_dir,
        "--tokenizer",
        model_dir,
        "--dataset-name",
        "random",
        "--random-input-len",
        str(spec.isl),
        "--random-output-len",
        str(spec.osl),
        "--random-range-ratio",
        "1.0",
        "--max-concurrency",
        str(spec.bench_concurrency),
        "--num-prompts",
        str(num_prompts),
        "--num-warmups",
        str(num_warmups),
        "--ignore-eos",
        "--seed",
        str(seed),
        "--trust-remote-code",
        "--disable-tqdm",
    ]


def measure_atom_throughput(
    model_dir: str,
    spec: Spec,
    *,
    runtime_env: dict[str, str] | None = None,
    num_prompts: int | None = None,
    timed_samples: int | None = None,
    max_timed_samples: int | None = None,
    gpu_memory_utilization: float | None = None,
) -> ThroughputMeasurement:
    """Measure an Atom server launched with the run's full server arguments.

    Rounds repeat until the last ``timed_samples`` agree, so the cold rounds
    after server start are discarded rather than averaged in.
    """
    from quark.experimental.torch.quant_perf.landing import atom_adapter
    from quark.experimental.torch.quant_perf.session.spec import performance_validation_policy

    policy = performance_validation_policy(spec)
    timed_samples = int(policy["timed_samples"]) if timed_samples is None else timed_samples
    max_timed_samples = int(policy["max_timed_samples"]) if max_timed_samples is None else max_timed_samples
    if timed_samples <= 0 or max_timed_samples < timed_samples:
        raise ValueError("max_timed_samples must be >= timed_samples > 0")
    relative_mad_limit = float(policy["stability_relative_mad"])
    max_deviation_limit = float(policy.get("stability_max_relative_deviation", relative_mad_limit))
    if num_prompts is None:
        num_prompts = num_prompts_for(spec.bench_concurrency, spec.isl, spec.osl)
    active_spec = atom_adapter.launch_spec(
        spec,
        runtime_env=dict(runtime_env or spec.runtime_env),
        gpu_memory_utilization=(
            spec.inference_gpu_memory_utilization if gpu_memory_utilization is None else gpu_memory_utilization
        ),
    )
    client_env = {**os.environ, **dict(active_spec.runtime_env)}
    configure_gpu_visibility(client_env, active_spec.gpu_id, active_spec.tp)
    handle = atom_adapter.serve(model_dir, active_spec)

    samples: list[float] = []
    stable_samples: tuple[float, ...] | None = None
    try:
        for sample_index in range(max_timed_samples):
            command = atom_benchmark_command(
                active_spec,
                model_dir,
                num_prompts=num_prompts,
                num_warmups=active_spec.bench_concurrency if sample_index == 0 else 0,
                seed=42 + sample_index,
            )
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=3600,
                env=client_env,
                cwd=active_spec.active_framework_repo or None,
            )
            match = re.search(r"Output token throughput \(tok/s\):\s*([0-9]+(?:\.[0-9]+)?)", result.stdout)
            completed = re.search(r"Successful requests:\s*(\d+)", result.stdout)
            if result.returncode != 0 or match is None or completed is None or int(completed.group(1)) != num_prompts:
                raise BenchmarkFailure(
                    model_dir,
                    stdout=result.stdout,
                    stderr=result.stderr,
                    bench_error=f"atom benchmark sample {sample_index + 1} failed",
                )
            samples.append(float(match.group(1)))
            stable_samples = _stable_tail(
                samples,
                timed_samples,
                relative_mad_limit=relative_mad_limit,
                max_deviation_limit=max_deviation_limit,
            )
            if stable_samples is not None:
                break
    except subprocess.TimeoutExpired as exc:
        raise BenchmarkFailure(
            model_dir,
            stdout=subprocess_text(exc.stdout or exc.output),
            stderr=subprocess_text(exc.stderr),
            timed_out=True,
            bench_error="atom benchmark timeout",
        ) from exc
    finally:
        handle.stop()

    selected_samples = stable_samples or tuple(samples)
    median_tps, mad_tps, relative_mad = _sample_statistics(selected_samples)
    return ThroughputMeasurement(
        samples_tps=selected_samples,
        median_tps=median_tps,
        mad_tps=mad_tps,
        relative_mad=relative_mad,
        warmup_tps=None,
        stable=stable_samples is not None,
        discarded_samples_tps=tuple(samples[: len(samples) - len(selected_samples)]),
    )


def throughput_benchmark(
    model_dir: str,
    gpu_id: int = 0,
    isl: int = 1024,
    osl: int = 1024,
    num_prompts: int | None = None,
    tp: int = 1,
    concurrency: int = 64,
    gpu_memory_utilization: float | None = None,
    moe_backend: str = "",
    runtime_python: str = "",
    runtime_env: dict[str, str] | None = None,
    trust_remote_code: bool = False,
    max_num_seqs: int | None = None,
    kv_cache_dtype: str | None = None,
    vllm_args: list[str] | None = None,
) -> float:
    return measure_throughput(
        model_dir,
        gpu_id=gpu_id,
        isl=isl,
        osl=osl,
        num_prompts=num_prompts,
        tp=tp,
        concurrency=concurrency,
        gpu_memory_utilization=gpu_memory_utilization,
        moe_backend=moe_backend,
        runtime_python=runtime_python,
        runtime_env=runtime_env,
        trust_remote_code=trust_remote_code,
        max_num_seqs=max_num_seqs,
        kv_cache_dtype=kv_cache_dtype,
        vllm_args=vllm_args,
    ).median_tps
