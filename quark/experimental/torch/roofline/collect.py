#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Internal isolated baseline collector used by module search.

The search adapter supplies a JSON request to the subprocess bootstrap.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import random
import statistics
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, is_dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any

from quark.common.utils.log import ScreenLogger
from quark.experimental.torch.mix_precision.vllm_args import (
    RUNTIME_ENV_PREFIXES,
    decode_benchmark_args,
    validate_context_length,
)

from ._capture import file_digest, validate_capture
from .estimator import RooflineScenario
from .profile import model_fingerprint, validate_profile_device

logger = ScreenLogger(__name__)


def checkpoint_module_names(model_path: str) -> list[str]:
    """Read canonical weight targets from checkpoint headers without loading tensors."""
    root = Path(model_path)
    index = root / "model.safetensors.index.json"
    if index.is_file():
        keys = json.loads(index.read_text())["weight_map"].keys()
    else:
        from safetensors import safe_open

        keys = []
        for path in root.glob("*.safetensors"):
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                keys.extend(handle.keys())
    names = []
    for name in keys:
        if name.endswith(".weight"):
            names.append(name.removesuffix(".weight"))
        elif name.endswith(".weight_packed"):
            names.append(name.removesuffix(".weight_packed"))
        elif name.endswith((".gate_up_proj", ".down_proj")):
            names.append(name)
    if not names:
        raise ValueError(f"No safetensors weight targets found in {root}")
    return sorted(set(names))


def collect_baseline_profile(
    model_path: str,
    scenario: RooflineScenario,
    output_dir: str,
    *,
    runtime_args: list[str] | None = None,
    canonical_names: list[str] | None = None,
    runtime_env: dict[str, str | None] | None = None,
) -> str:
    """Collect a baseline in a fresh vLLM subprocess before search engine startup.

    :param model_path: Original local checkpoint.
    :param scenario: Explicit target workload, with fixed KV precision.
    :param output_dir: Persistent trace and artifact directory.
    :param runtime_args: Native vLLM options for the deployment baseline.
    :param canonical_names: Optional post-preprocess Quark target names.
    :return: Path to the representative profile; all TP rank baseline timings are retained.
    """
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "profile.json").exists():
        raise ValueError("Output directory already has an accepted profile; use a fresh directory")
    request = {
        "model_path": str(Path(model_path).resolve()),
        "scenario": asdict(scenario),
        "output_dir": str(directory),
        "runtime_args": list(runtime_args or []),
        "canonical_names": canonical_names,
    }
    path = directory / "request.json"
    path.write_text(json.dumps(request, indent=2) + "\n")
    subprocess.run(
        [sys.executable, str(Path(__file__).with_name("_collect_bootstrap.py")), str(path)],
        check=True,
        env=profile_environment(runtime_env),
    )
    return str(directory / "profile.json")


def profile_environment(overrides: dict[str, str | None] | None = None) -> dict[str, str]:
    """Restore native runtime settings in a copy, including absent backend flags."""
    env = dict(os.environ)
    for key, value in (overrides or {}).items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    for key in (
        "QUARK_ROOFLINE_NATIVE_BACKEND_ENV",
        "QUARK_QUANT_PERF_PREPARATION_DEADLINE",
        "QUARK_QUANT_PERF_PREPARATION_STATUS",
    ):
        env.pop(key, None)
    return env


def resolve_profile_engine_options(
    model_path: str,
    scenario: RooflineScenario,
    native_args: list[str],
) -> dict[str, Any]:
    """Resolve native engine arguments, preserving vLLM's typed config objects."""
    model_path = str(Path(model_path).resolve())
    options = decode_benchmark_args(
        native_args,
        isl=scenario.isl,
        osl=scenario.osl,
        tp=scenario.num_gpus,
        concurrency=scenario.batch_size,
        kv_cache_dtype=scenario.kv_cache_dtype or "auto",
    ).resolve(
        required={
            "model": model_path,
            "tensor_parallel_size": scenario.num_gpus,
            "worker_cls": "quark.experimental.torch.roofline._vllm_profile.ProfileRooflineWorker",
        }
    )
    validate_context_length(options, scenario.isl + scenario.osl)
    if any(
        options.get(key, 1) != 1
        for key in ("pipeline_parallel_size", "data_parallel_size", "decode_context_parallel_size")
    ):
        raise ValueError("Initial profile collector supports ordinary TP only")
    if options.get("enable_expert_parallel", False):
        raise ValueError("Initial profile collector does not model expert-parallel placement")
    return options


def _runtime_json_default(value: Any) -> Any:
    """Normalize typed runtime options deterministically for artifact identity."""
    import torch

    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, torch.dtype | Path):
        return str(value)
    if isinstance(value, set | frozenset):
        return sorted(value, key=lambda item: json.dumps(item, default=_runtime_json_default, sort_keys=True))
    if callable(getattr(value, "model_dump", None)):
        return value.model_dump(mode="json")
    raise TypeError(f"Unsupported runtime identity value: {type(value).__name__}")


def profile_runtime_identity(
    model_path: str,
    scenario: RooflineScenario,
    native_args: list[str],
    runtime_env: dict[str, str | None] | None = None,
) -> dict[str, Any]:
    """Resolve a JSON-stable runtime identity for capture and cache validation."""
    import torch

    options = resolve_profile_engine_options(model_path, scenario, native_args)
    environment = {
        key: value
        for key, value in profile_environment(runtime_env).items()
        if key.startswith((*RUNTIME_ENV_PREFIXES, "QUARK_", "CUDA_", "NCCL_"))
        and not any(word in key for word in ("KEY", "TOKEN", "SECRET"))
    }
    tuning_configs: dict[str, list[dict[str, str]]] = {}
    for key, value in environment.items():
        if value and (key == "AITER_CONFIG_FMOE" or key.startswith("AITER_CONFIG_GEMM_")):
            tuning_configs[key] = []
            for filename in value.split(os.pathsep):
                path = Path(filename).expanduser().resolve()
                if not path.is_file():
                    raise ValueError(f"Profile runtime tuning file does not exist: {key}={path}")
                tuning_configs[key].append({"path": str(path), "sha256": file_digest(path)})
    aiter_version = None
    for distribution in ("amd-aiter", "aiter"):
        try:
            aiter_version = importlib.metadata.version(distribution)
            break
        except importlib.metadata.PackageNotFoundError:
            pass
    device = torch.cuda.get_device_properties(0)
    runtime = {
        "collector_version": 14,
        "framework": "vllm",
        "checkpoint_fingerprint": model_fingerprint(model_path),
        "vllm_version": importlib.metadata.version("vllm"),
        "torch_version": torch.__version__,
        "aiter_version": aiter_version,
        "rocm_version": torch.version.hip,
        "cuda_version": torch.version.cuda,
        "engine_options": json.loads(json.dumps(options, default=_runtime_json_default)),
        "environment": environment,
        "tuning_configs": tuning_configs,
        "device": str(device),
        # Structured fields for validating the captured GPU against the target.
        "device_name": getattr(device, "name", ""),
        "device_arch": getattr(device, "gcnArchName", ""),
        "device_compute_units": getattr(device, "multi_processor_count", 0),
        "device_clock_khz": getattr(device, "clock_rate", 0),
    }
    return runtime


def _run(request: dict[str, Any]) -> None:
    from vllm import LLM, SamplingParams

    scenario = RooflineScenario(**request["scenario"])
    if scenario.osl < 8:
        raise ValueError("Decode profile collection requires OSL >= 8")
    model_path = request["model_path"]
    directory = Path(request["output_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    if (directory / "profile.json").exists():
        raise ValueError("Output directory already has an accepted profile; use a fresh directory")
    capture_id = uuid.uuid4().hex
    native_args = list(request.get("runtime_args") or [])
    runtime = profile_runtime_identity(model_path, scenario, native_args)
    # Fail before the expensive engine startup if the GPU is not the target.
    validate_profile_device(runtime, scenario.gpu_type)
    options = resolve_profile_engine_options(model_path, scenario, native_args)
    (directory / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    llm = LLM(**options)
    logger.info("roofline: model loaded; warming up")
    config = json.loads((Path(model_path) / "config.json").read_text())
    vocab = config.get("vocab_size") or config.get("text_config", {}).get("vocab_size", 32000)
    generator = random.Random(1234)
    prompts = [
        {"prompt_token_ids": [generator.randint(5, min(vocab - 1, 30000)) for _ in range(scenario.isl)]}
        for _ in range(scenario.batch_size)
    ]
    params = SamplingParams(max_tokens=scenario.osl, temperature=0.0, ignore_eos=True)
    llm.generate(prompts[:2], SamplingParams(max_tokens=8, temperature=0.0, ignore_eos=True), use_tqdm=False)
    steps = min(8, scenario.osl - 2)
    start = max(2, min(scenario.osl // 2, scenario.osl - steps))
    samples = []
    timings = []
    for sample_index in range(2):
        logger.info("roofline: unprofiled workload %d/2", sample_index + 1)
        if sample_index == 1:
            llm.collective_rpc("configure_roofline_timing", args=(start, steps, capture_id))
        started = time.monotonic()
        outputs = llm.generate(prompts, params, use_tqdm=False)
        elapsed = time.monotonic() - started
        tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
        if tokens != scenario.batch_size * scenario.osl:
            raise ValueError("Baseline did not complete the requested workload")
        samples.append({"elapsed_s": elapsed, "tokens": tokens, "output_tok_per_sec": tokens / elapsed})
        logger.info("roofline: baseline sample %s", json.dumps(samples[-1]))
        (directory / "baseline_measurement.json").write_text(json.dumps(samples, indent=2) + "\n")
        if sample_index == 1:
            timings = llm.collective_rpc("finish_roofline_timing")
            (directory / "unprofiled_decode_windows.json").write_text(json.dumps(timings, indent=2) + "\n")
    (directory / "baseline_measurement.json").write_text(json.dumps(samples, indent=2) + "\n")
    names = request.get("canonical_names") or checkpoint_module_names(model_path)
    # Profiling every rank amplifies CPU tracing contention and TP rendezvous
    # skew. Select the slowest uninstrumented rank, retaining all rank timings.
    profile_rank = max(timings, key=lambda item: item["window_time_s"] / item["token_count"])["rank"]
    collection = {
        "profile_ranks": [profile_rank],
        "capture_id": capture_id,
        "runtime_sha256": file_digest(directory / "runtime.json"),
    }
    (directory / "collection.json").write_text(json.dumps(collection, indent=2) + "\n")
    mode = "eager" if options.get("enforce_eager", False) else "graph"
    mappings = llm.collective_rpc(
        "configure_roofline_profile",
        args=(str(directory), names, start, steps, profile_rank, mode, capture_id),
    )
    (directory / "mapping_summary.json").write_text(json.dumps(mappings, indent=2) + "\n")
    logger.info("roofline: collecting annotated middle-decode window")
    llm.generate(prompts, params, use_tqdm=False)
    if mode == "graph":
        logger.info("roofline: collecting auxiliary module structure; auxiliary times are not used")
        llm.collective_rpc(
            "configure_roofline_profile",
            args=(
                str(directory / "template"),
                names,
                start,
                steps,
                profile_rank,
                "template",
                capture_id,
            ),
        )
        llm.generate(prompts, params, use_tqdm=False)
    logger.info("roofline: parsing per-rank traces")
    parse_collected_profile(request)


def parse_collected_profile(request: dict[str, Any]) -> None:
    """Parse and validate a completed baseline capture without loading tensors."""
    from .trace import profile_from_trace

    scenario = RooflineScenario(**request["scenario"])
    model_path = request["model_path"]
    directory = Path(request["output_dir"])
    runtime = json.loads((directory / "runtime.json").read_text())
    captured_fingerprint = runtime.get("checkpoint_fingerprint")
    if not captured_fingerprint or captured_fingerprint != model_fingerprint(model_path):
        raise ValueError("Missing or mismatched checkpoint fingerprint recorded at profile collection")
    timings = json.loads((directory / "unprofiled_decode_windows.json").read_text())
    samples = json.loads((directory / "baseline_measurement.json").read_text())
    profiles = []
    collection = json.loads((directory / "collection.json").read_text())
    capture_id = collection.get("capture_id")
    if not capture_id or collection.get("runtime_sha256") != file_digest(directory / "runtime.json"):
        raise ValueError("Capture runtime identity is missing or was modified")
    if any(timing.get("capture_id") != capture_id for timing in timings):
        raise ValueError("Baseline timings do not belong to this capture")
    graph = not runtime["engine_options"].get("enforce_eager", False)
    for rank in collection["profile_ranks"]:
        validate_capture(directory, rank, capture_id)
        if graph:
            validate_capture(directory / "template", rank, capture_id)
        profile = profile_from_trace(
            directory / f"rank{rank}.trace.json",
            scenario=scenario,
            checkpoint_fingerprint=captured_fingerprint,
            runtime=runtime,
            rank=rank,
        )
        timing = next(item for item in timings if item["rank"] == rank)
        if graph:
            matching = json.loads((directory / f"rank{rank}.structural_match.json").read_text())
            if timing.get("forwards") != matching["forwards"]:
                raise ValueError("Unprofiled and profiled graph execution descriptors differ")
        ratio = profile.total_time_s / timing["window_time_s"]
        (directory / f"rank{rank}.timing_check.json").write_text(
            json.dumps(
                {
                    "trace_window_s": profile.total_time_s,
                    "unprofiled_window_s": timing["window_time_s"],
                    "ratio": ratio,
                    "token_count_match": profile.token_count == timing["token_count"],
                },
                indent=2,
            )
            + "\n"
        )
        if profile.token_count != timing["token_count"] or not 0.75 <= ratio <= 1.25:
            raise ValueError(f"Rank {rank}: profiler window differs from unprofiled window (ratio={ratio:.3f})")
        profile = replace(
            profile,
            total_time_s=timing["window_time_s"],
            notes=(
                *profile.notes,
                f"Baseline window anchored by unprofiled CUDA events; trace/native time ratio={ratio:.6f}",
                "GEMM durations are profiled; window agreement does not verify unchanged kernel timing shares",
            ),
        )
        profile.save(directory / f"rank{rank}.profile.json")
        profiles.append(profile)
    # Rank times must never be summed. Use the slowest observed per-token rank
    # as a conservative representative, and retain every rank for inspection.
    selected = max(profiles, key=lambda profile: profile.total_time_s / profile.token_count)
    selected.save(directory / "profile.json")
    logger.info(
        "roofline: accepted profile %s",
        json.dumps(
            {
                "profile": str(directory / "profile.json"),
                "rank": selected.rank,
                "fixed_fraction": selected.fixed_time_s / selected.total_time_s,
                "mapped_regions": len(selected.gemms),
                "baseline_output_tok_per_sec": statistics.median(row["output_tok_per_sec"] for row in samples),
            }
        ),
    )


def main(*, bootstrapped: bool = False) -> None:
    """Run the internal CLI, initializing vLLM before torch in spawned workers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", help="JSON collection request")
    args = parser.parse_args()
    if not bootstrapped:
        # Executing this module with -m imports the roofline package (and torch)
        # before vLLM. Restart through a standalone file so spawn reentry also
        # runs vLLM's ROCm profiler initialization before importing torch.
        subprocess.run(
            [sys.executable, str(Path(__file__).with_name("_collect_bootstrap.py")), *sys.argv[1:]], check=True
        )
        return
    request = json.loads(Path(args.request).read_text())
    _run(request)


if __name__ == "__main__":
    main()
