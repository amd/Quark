#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Landing adapter for the experimental Atom framework.

Design ref: IMPL_SPEC §4.3.1, corrected against the real ATOM source (no
`atom` console-script; the real entry point is a module invocation) -- see
tests/spikes/spike_04_atom_serve.py / spike_05_atom_trace.py, which this
adapter's implementation is based on.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from quark.experimental.torch.quant_perf import config
from quark.experimental.torch.quant_perf.landing.base import (
    ensure_port_available,
    new_server_log_path,
    read_log_tail,
    tee_process_output,
    wait_ready,
)
from quark.experimental.torch.quant_perf.landing.vllm_adapter import VllmBackend
from quark.experimental.torch.quant_perf.runtime.resources import configure_gpu_visibility, parallel_resources
from quark.experimental.torch.quant_perf.session.spec import DEFAULT_SERVER_HOST, ServerHandle, Spec, StageError

if TYPE_CHECKING:
    from quark.experimental.torch.quant_perf.evaluation.throughput import ThroughputMeasurement


class AtomBackend(VllmBackend):
    """Preserve the existing ATOM server / vLLM offline compatibility path.

    Native ATOM evaluation, throughput and verification can replace the inherited
    methods without changes to pipeline policy. Evidence names the actual engines.
    """

    engines = {**VllmBackend.engines, "serve": "atom"}
    # With --skip-quantization the input checkpoint is the deployment artifact, so
    # accuracy and throughput are measured on the ATOM server that kernel patches change.
    server_engines = {**engines, "accuracy": "atom", "throughput": "atom"}

    def execution_engines(self, spec: Spec) -> dict[str, str]:
        return dict(self.server_engines if spec.skip_quantization else self.engines)

    def resources(self, spec: Spec) -> dict[str, int | float]:
        resources = super().resources(spec)
        server_tp, server_utilization = server_launch_limits(spec)
        if server_tp is not None:
            resources.update(parallel_resources({**spec.vllm_engine_options, "tensor_parallel_size": server_tp}))
        if spec.skip_quantization and server_utilization is not None:
            resources["gpu_memory_utilization"] = server_utilization
        return resources

    def describe(self, spec: Spec) -> dict[str, Any]:
        return {**super().describe(spec), "server_args": spec.expanded_server_args}

    def shape_trace_spec(self, spec: Spec) -> Spec | None:
        return launch_spec(spec, runtime_env=spec.runtime_env, extra_args=["--enforce-eager"])

    def evaluate(self, spec: Spec, model_dir: str, **options: Any) -> float:
        if not spec.skip_quantization:
            return super().evaluate(spec, model_dir, **options)
        from quark.experimental.torch.quant_perf.evaluation.gsm8k import gsm8k_eval_atom

        return gsm8k_eval_atom(
            model_dir,
            spec,
            num_questions=options.get("num_questions"),
            gpu_memory_utilization=options.get("gpu_memory_utilization"),
            runtime_env=options.get("runtime_env"),
            output_dir=options.get("output_dir"),
        )

    def measure(self, spec: Spec, model_dir: str, **options: Any) -> ThroughputMeasurement:
        if not spec.skip_quantization:
            return super().measure(spec, model_dir, **options)
        from quark.experimental.torch.quant_perf.evaluation.throughput import measure_atom_throughput

        return measure_atom_throughput(model_dir, spec, **options)

    def benchmark(self, spec: Spec, model_dir: str, **options: Any) -> float:
        if not spec.skip_quantization:
            return super().benchmark(spec, model_dir, **options)
        return self.measure(spec, model_dir, **options).median_tps

    def serve(self, model_dir: str, spec: Spec, **options: Any) -> ServerHandle:
        return serve(model_dir, spec, **options)

    def reproduction(self, spec: Spec, model_dir: str, **options: Any) -> dict[str, str]:
        # Rebuild the run's Spec so the scripts keep every native server option.
        runtime_context = {**spec.runtime.to_dict(), "runtime_env": options["runtime_env"]}
        spec_setup = (
            "from quark.experimental.torch.quant_perf.session.spec import Spec; "
            f"spec = Spec.from_dict({spec.to_dict()!r}, runtime_context={runtime_context!r}); "
        )
        return {
            "serve": (
                f"{spec_setup}"
                "from quark.experimental.torch.quant_perf.landing.atom_adapter import serve; "
                f"serve({model_dir!r}, spec).proc.wait()"
            ),
            "benchmark": (
                f"import json; {spec_setup}"
                "from quark.experimental.torch.quant_perf.runtime.inference import get_backend; "
                f"result = get_backend('atom').measure(spec, {model_dir!r}, "
                f"gpu_memory_utilization={options['gpu_memory_utilization']!r}); "
                "print(json.dumps(result.to_dict(), indent=2))"
            ),
        }


# A cold start of a large TP8 checkpoint (weight load, aiter JIT build, graph
# capture) exceeds 30 minutes; a crashed server is still detected immediately.
SERVER_READY_TIMEOUT_S = 5400


def _without_option(tokens: list[str], *flags: str) -> list[str]:
    """Drop every ``flag value`` / ``flag=value`` pair of ``flags``, accepting ``_`` in the name."""
    kept: list[str] = []
    skip_value = False
    for token in tokens:
        if skip_value:
            skip_value = False
            continue
        name, separator, _ = token.partition("=")
        if name.replace("_", "-") in flags:
            skip_value = not separator
            continue
        kept.append(token)
    return kept


_TP_FLAGS = ("-tp", "--tensor-parallel-size")


def server_launch_limits(spec: Spec) -> tuple[int | None, float | None]:
    """Parse the native tensor-parallel size and GPU-memory fraction, rejecting malformed values."""
    tp = spec.server_option(*_TP_FLAGS)
    if tp is not None and not (tp.isdigit() and int(tp) > 0):
        raise ValueError(f"the Atom server tensor parallel size must be a positive integer, got {tp!r}")
    memory = spec.server_option("--gpu-memory-utilization")
    fraction = None
    if memory is not None:
        try:
            fraction = float(memory)
        except ValueError:
            fraction = float("nan")
        if not 0 < fraction <= 1:
            raise ValueError(f"the Atom server --gpu-memory-utilization must be in (0, 1], got {memory!r}")
    return (int(tp) if tp is not None else None), fraction


def launch_spec(
    spec: Spec,
    *,
    runtime_env: dict[str, str],
    gpu_memory_utilization: float | None = None,
    extra_args: Sequence[str] = (),
) -> Spec:
    """Return ``spec`` configured for one ATOM server launch.

    ``gpu_memory_utilization`` replaces any user value of that server option;
    ``extra_args`` are appended to the user's server options.
    """
    server_args = spec.expanded_server_args
    if gpu_memory_utilization is not None:
        server_args = [
            *_without_option(server_args, "--gpu-memory-utilization"),
            "--gpu-memory-utilization",
            str(gpu_memory_utilization),
        ]
    server_args = [*server_args, *extra_args]
    return replace(
        spec,
        runtime=replace(spec.runtime, runtime_env=dict(runtime_env)),
        server_extra_args=[shlex.join(server_args)] if server_args else [],
    )


def start_atom_server(
    model_dir: str,
    tp: int,
    port: int,
    kv_cache_scheme: str | None,
    profiler_dir: str | None = None,
    gpu_id: int = 0,
    python_exe: str = "",
    runtime_env: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
    host: str = DEFAULT_SERVER_HOST,
    engine_options: dict[str, Any] | None = None,
    framework_repo: str = "",
    capture_output: bool = False,
) -> subprocess.Popen[bytes]:
    """Starts the Atom inference server. profiler_dir not None only enables
    the profiling *capability* -- it does not automatically start capturing
    (see perfopt/collect.py, which issues the explicit /start_profile)."""
    resources = parallel_resources({**(engine_options or {}), "tensor_parallel_size": tp})
    if resources["pipeline_parallel_size"] != 1 or resources["data_parallel_size"] != 1:
        raise ValueError("Quant-Perf ATOM serving supports tensor parallelism only")
    cmd = [
        python_exe or sys.executable,
        "-m",
        "atom.entrypoints.openai_server",
        "--model",
        model_dir,
        "-tp",
        str(tp),
        "--host",
        host,
        "--server-port",
        str(port),
        "--kv_cache_dtype",
        kv_cache_scheme or "bf16",  # Atom only accepts bf16/fp8, no "auto"
        "--trust-remote-code",
    ]
    cmd += list(extra_args or [])
    if profiler_dir:
        cmd += ["--torch-profiler-dir", profiler_dir]
    env = {
        **os.environ,
        **dict(runtime_env or {}),
    }
    configure_gpu_visibility(env, gpu_id, resources["local_gpu_count"])
    if profiler_dir:
        env["ATOM_PROFILER_MORE"] = "1"  # detailed shape/callstack, feeds TraceLens's roofline

    return subprocess.Popen(
        cmd,
        cwd=framework_repo or config.atom_root(),
        env=env,
        start_new_session=True,
        # Callers that capture output must drain proc.stdout, or the server blocks once the pipe fills.
        stdout=subprocess.PIPE if capture_output else None,
        stderr=subprocess.STDOUT if capture_output else None,
    )


def serve(
    quant_ckpt_dir: str,
    spec: Spec,
    profiler_dir: str | None = None,
    timeout_s: int = SERVER_READY_TIMEOUT_S,
) -> ServerHandle:
    """Starts Atom on the quantized checkpoint and waits for it to become ready."""
    ensure_port_available(spec.server_port, host=spec.server_host)
    log_path = new_server_log_path(spec.session_dir, "atom", spec.server_port)
    proc = start_atom_server(
        model_dir=quant_ckpt_dir,
        tp=spec.tp,
        port=spec.server_port,
        kv_cache_scheme=spec.kv_cache_scheme,
        host=spec.server_host,
        profiler_dir=profiler_dir,
        gpu_id=spec.gpu_id,
        python_exe=spec.runtime_python,
        runtime_env=spec.runtime_env,
        extra_args=_without_option(spec.expanded_server_args, *_TP_FLAGS),
        engine_options=spec.vllm_engine_options,
        framework_repo=spec.active_framework_repo,
        capture_output=log_path is not None,
    )
    handle = ServerHandle(
        port=spec.server_port,
        proc=proc,
        process_group_id=proc.pid,
        log_path=str(log_path or ""),
        log_thread=tee_process_output(proc, log_path) if log_path is not None else None,
    )
    if not wait_ready(spec.server_port, timeout_s=timeout_s, proc=proc, host=spec.server_host):
        returncode = proc.poll()
        handle.stop()
        status = (
            f"Atom server exited with return code {returncode}"
            if returncode is not None
            else "Atom server did not become ready before timeout"
        )
        tail = read_log_tail(handle.log_path) if handle.log_path else ""
        raise StageError(
            "land",
            f"Atom server on {spec.server_host}:{spec.server_port} never became ready",
            code="server_start_failed",
            diagnostic=(f"{status}\n--- server log tail ({handle.log_path}) ---\n{tail}" if tail else status),
        )
    return handle
