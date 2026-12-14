# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The vLLM server: how it is launched and checked, next to the lock its environment is built
from (``pyproject.toml`` and ``uv.lock`` in this directory)."""

from __future__ import annotations

from pathlib import Path

from ...config import ServedEngine
from ...envs import Accelerator
from ...servers import EngineServer


@EngineServer.register
class VllmServer(EngineServer):
    """``vllm serve``. Ready once ``GET /health`` answers 200, which vLLM does after loading
    the model; ``/health`` needs no key."""

    engine_type = "vllm"
    command_name = "vllm"
    result_env = ("VLLM_*",)  # vLLM's settings: attention backend, kernels, V1 engine (VLLM_ATTENTION_BACKEND)
    health_path = "/health"
    api_key_env = "VLLM_API_KEY"  # vLLM reads its key from there as from --api-key
    # One pinned vLLM release per accelerator (see the lock's pyproject.toml), not whatever is
    # newest on the day an environment is built.
    lock = Path(__file__).parent
    # TODO(QUARK-1648): one ROCm build and one CUDA build per lock. Which ROCm and CUDA versions are
    # supported, and what the host must provide (driver, libraries, glibc), is not decided.
    accelerators = frozenset({Accelerator.CUDA, Accelerator.ROCM})
    reserved = {
        "--model": "engine.model",
        "--served-model-name": "engine.served_model_name",
        "--host": "execution.where",
        "--port": "runtime.port",
        "--api-key": "engine.api_key",
    }
    refused = {
        "--uds": "vLLM then ignores --host and --port, and quark-eval would poll a port nothing listens on",
        "--config": (
            "its file can set the model, the served name, the port or any other flag, outside the quark-eval config"
        ),
    }

    def server_args(self, engine: ServedEngine, host: str, port: int | str) -> list[str]:
        argv = ["serve", engine.model, "--host", host, "--port", str(port), *engine.args]
        if engine.served_model_name:
            argv += ["--served-model-name", engine.served_model_name]
        return argv
