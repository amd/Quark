#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Native vLLM parsing for search and its Quant-Perf callers.

Keep CLI input across process boundaries: native configuration objects can contain
derived fields that cannot be reconstructed from their serialized attributes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, NoReturn

VLLM_ARGS_VERSION = 1
RUNTIME_API_ERROR_TYPES = frozenset({"ImportError", "ModuleNotFoundError", "AttributeError", "TypeError"})
RUNTIME_ENV_PREFIXES = ("AITER_", "ATOM_", "FLYDSL_", "HIP_", "HSA_", "ROCR_", "VLLM_")


def selected_python_environment(python: str, env: dict[str, str] | None = None) -> dict[str, str]:
    """Keep source overlays ahead of this task's Quark when safe path drops cwd imports."""
    environment = {**os.environ, **(env or {}), "PYTHONSAFEPATH": "1"}
    if os.path.abspath(python) == os.path.abspath(sys.executable):
        root = str(Path(__file__).resolve().parents[4])
        paths = [path for path in environment.get("PYTHONPATH", "").split(os.pathsep) if path]
        environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys([*paths, root]))
    return environment


def marked_json_result(result: subprocess.CompletedProcess[str], prefix: str) -> dict[str, Any] | None:
    """Read the final worker result while ignoring framework diagnostics on stdout."""
    line = next((line for line in reversed(result.stdout.splitlines()) if line.startswith(prefix)), "")
    return json.loads(line[len(prefix) :]) if not result.returncode and line else None


def _parse_explicit_profiler_config(value: str, *, native_type: Any) -> dict[str, Any]:
    """Retain native validation without serializing injected profiler defaults."""
    parsed = native_type(value)
    requested = json.loads(value)
    if isinstance(parsed, dict):
        return {key: parsed[key] for key in requested}
    return {key: getattr(parsed, key) for key in requested}


@lru_cache(maxsize=1)
def _load_vllm_engine_cli_parser() -> argparse.ArgumentParser:
    from vllm import EngineArgs

    try:
        from vllm.utils.argparse_utils import FlexibleArgumentParser
    except ImportError:
        from vllm.utils import FlexibleArgumentParser  # type: ignore[attr-defined, no-redef]

    class EngineParser(FlexibleArgumentParser):
        def error(self, message: str) -> NoReturn:
            raise ValueError(
                f"Invalid vLLM engine arguments: {message}. "
                "Server options are not supported; Quant-Perf uses --server-port for the server port."
            )

    parser = EngineArgs.add_cli_args(EngineParser(add_help=False))  # type: ignore[no-untyped-call]
    # argparse otherwise injects native defaults, losing the distinction between
    # an omitted value and an explicit value equal to the native default.
    for action in parser._actions:
        action.default = argparse.SUPPRESS
        if action.dest == "profiler_config" and action.type is not None:
            action.type = partial(_parse_explicit_profiler_config, native_type=action.type)
    return parser


@lru_cache(maxsize=128)
def _parse_selected(python: str, environment: tuple[tuple[str, str], ...], args: tuple[str, ...]) -> str:
    script = (
        "import json,sys,traceback\nfrom quark.experimental.torch.mix_precision.vllm_args import parse_vllm_args\n"
        "try: result={'values':parse_vllm_args(json.loads(sys.argv[1]))}\n"
        "except Exception as error: result={'error':str(error),'exception_type':type(error).__name__,"
        "'diagnostic':traceback.format_exc()}\n"
        "print('QUARK_VLLM_ARGS='+json.dumps(result,default=str))"
    )
    result = subprocess.run(
        [python, "-c", script, json.dumps(args)], env=dict(environment), capture_output=True, text=True, timeout=60
    )
    payload = marked_json_result(result, "QUARK_VLLM_ARGS=")
    if payload is None:
        payload = {"error": f"Selected vLLM parser failed: {(result.stderr or result.stdout)[-4000:]}"}
    if "error" in payload:
        error = ValueError(payload["error"])
        code = (
            "invalid_runtime_configuration"
            if payload["error"].startswith("Invalid vLLM engine arguments:")
            else "runtime_api_error"
            if payload.get("exception_type") in RUNTIME_API_ERROR_TYPES
            else "runtime_parser_failure"
        )
        error.__dict__.update(code=code, diagnostic=payload.get("diagnostic", payload["error"]))
        raise error
    return json.dumps(payload["values"])


def clear_vllm_args_cache() -> None:
    """Rebind native parsing after runtime activation or an accepted source repair."""
    _parse_selected.cache_clear()
    _load_vllm_engine_cli_parser.cache_clear()


def parse_vllm_args(args: list[str], *, python_exe: str = "", env: dict[str, str] | None = None) -> dict[str, Any]:
    """Parse explicit engine options, including vLLM's aliases and JSON syntax."""
    if not args:
        return {}
    if python_exe or env:
        python = python_exe or sys.executable
        environment = selected_python_environment(python, env)
        return json.loads(_parse_selected(python, tuple(sorted(environment.items())), tuple(args)))
    return vars(_load_vllm_engine_cli_parser().parse_args(list(args)))


def split_vllm_config_args(args: list[str], names: set[str]) -> tuple[list[str], list[str]]:
    """Separate named JSON configuration flags and their dotted fields, retaining CLI syntax."""
    flags = {"--" + name.replace("_", "-") for name in names}
    remaining: list[str] = []
    selected: list[str] = []
    index = 0
    while index < len(args):
        token = args[index]
        flag, separator, value = token.partition("=")
        if flag.split(".", 1)[0].replace("_", "-") not in flags:
            remaining.append(token)
            index += 1
            continue
        selected.append(token)
        index += 1
        if not separator:
            value = args[index] if index < len(args) else ""
            selected.append(value)
            index += 1
        if not value or value.startswith("--"):
            raise ValueError(f"{flag} requires a configuration value")
    return remaining, selected


@dataclass(frozen=True)
class VllmArgs:
    """Portable engine request; defaults and intentional workflow overrides are explicit."""

    args: list[str] = field(default_factory=list)
    defaults: dict[str, Any] = field(default_factory=dict)
    overrides: dict[str, Any] = field(default_factory=dict)

    def with_defaults(self, **values: Any) -> VllmArgs:
        return replace(self, defaults={**values, **self.defaults})

    def with_overrides(self, **values: Any) -> VllmArgs:
        return replace(self, overrides={**self.overrides, **values})

    def resolve(
        self, *, required: dict[str, Any] | None = None, python_exe: str = "", env: dict[str, str] | None = None
    ) -> dict[str, Any]:
        values = {**self.defaults, **parse_vllm_args(self.args, python_exe=python_exe, env=env), **self.overrides}
        for key, value in (required or {}).items():
            if key in values and values[key] != value:
                raise ValueError(f"--{key.replace('_', '-')}={values[key]!r} conflicts with required value {value!r}")
            values[key] = value
        return values

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_cli(self) -> list[str]:
        """Render workflow values, replacing JSON overrides before native dotted-argument expansion."""

        def tokens(values: dict[str, Any]) -> list[str]:
            result = []
            for name, value in values.items():
                flag = name.replace("_", "-")
                if isinstance(value, bool):
                    result.append(f"--{'' if value else 'no-'}{flag}")
                elif value is not None:
                    text = json.dumps(value) if isinstance(value, dict | list) else str(value)
                    result.extend([f"--{flag}", text])
            return result

        replaced = {name for name, value in self.overrides.items() if isinstance(value, dict | list)}
        args, _ = split_vllm_config_args(self.args, replaced)
        defaults = {name: value for name, value in self.defaults.items() if name not in replaced}
        return [*tokens(defaults), *args, *tokens(self.overrides)]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VllmArgs:
        return cls(**data)


def validate_context_length(values: dict[str, Any], minimum: int) -> None:
    """Reject explicit context limits that would truncate the requested workload."""
    value = values.get("max_model_len")
    if value is not None and value != -1 and value < minimum:
        raise ValueError(f"--max-model-len={value} is smaller than the required context ({minimum})")


def decode_benchmark_args(
    args: list[str],
    *,
    isl: int,
    osl: int,
    tp: int,
    concurrency: int,
    gpu_memory_utilization: float | None = None,
    max_num_seqs: int | None = None,
    trust_remote_code: bool = False,
    kv_cache_dtype: str | None = None,
    moe_backend: str = "",
) -> VllmArgs:
    """Share deployment defaults between throughput measurement and profiling.

    Explicit native options take precedence over defaults. A caller-supplied
    memory utilization remains an override, as in throughput measurement.
    """
    defaults: dict[str, Any] = dict(
        gpu_memory_utilization=0.8,
        max_model_len=isl + osl + 256,
        max_num_seqs=concurrency if max_num_seqs is None else max_num_seqs,
        tensor_parallel_size=tp,
        enable_prefix_caching=False,
        trust_remote_code=trust_remote_code,
        kv_cache_dtype=kv_cache_dtype,
    )
    if moe_backend:
        defaults["moe_backend"] = moe_backend
    request = VllmArgs(list(args), defaults=defaults)
    if gpu_memory_utilization is not None:
        request = request.with_overrides(gpu_memory_utilization=gpu_memory_utilization)
    return request
