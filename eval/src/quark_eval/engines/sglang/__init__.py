# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The SGLang server: how it is launched and checked.

SGLang ships no lock here: it runs from an image that provides it (``runtime.kind: docker``).
PyPI has no ROCm build of ``sgl-kernel``, the kernels SGLang needs, so there is nothing to lock for
ROCm and ``runtime.kind: subprocess`` cannot build it an environment (QUARK-1787)."""

from __future__ import annotations

from ...config import ServedEngine
from ...servers import EngineServer

_SECRET = (
    "it carries a secret and SGLang reads it from the command line only (no environment variable sets it), so it "
    "would show in ps, docker inspect and the server log"
)


@EngineServer.register
class SglangServer(EngineServer):
    """``python3 -m sglang.launch_server``. Ready once ``GET /health`` answers 200: SGLang answers
    503 while it loads the model. It takes no ``engine.api_key``: SGLang reads its key from
    ``--api-key`` only, which would put it on the command line, so :py:attr:`api_key_env` is None."""

    engine_type = "sglang"
    # The image's interpreter runs SGLang's launcher module, the entry point every SGLang release
    # and image has (the ``sglang serve`` command is newer).
    command_name = "python3"
    result_env = ("SGLANG_*", "SGL_*")  # SGLang's settings: kernels, attention, JIT (SGL_ENABLE_JIT_DEEPGEMM)
    # Ready once /health answers 200 and /v1/models lists the served name (QUARK-1646, in ServerRuntime).
    health_path = "/health"
    # No ``lock`` and no ``accelerators``: those describe the venvs a subprocess runtime builds from a
    # lock, and SGLang runs from an image, which carries its own ROCm or CUDA build.
    unsupported_runtimes = {
        "subprocess": (
            "it ships no lock (PyPI has no ROCm build of sgl-kernel, the kernels SGLang needs), so quark-eval has "
            "no environment to build for it; run it from an image that provides it with runtime.kind: docker"
        ),
    }
    reserved = {
        "--model-path": "engine.model",
        "--served-model-name": "engine.served_model_name",
        "--host": "execution.where",
        "--port": "runtime.port",
    }
    api_key_env = None  # the key fields (api_key, admin_api_key) are command-line only in v0.5.20
    refused = {
        "--api-key": _SECRET,
        "--admin-api-key": _SECRET,
        "--ssl-keyfile-password": _SECRET,
        "--config": (
            "its file can set the model, the served name, the port or any other flag, outside the quark-eval config"
        ),
    }

    def server_args(self, engine: ServedEngine, host: str, port: int | str) -> list[str]:
        argv = ["-m", "sglang.launch_server", "--model-path", engine.model, "--host", host, "--port", str(port)]
        if engine.served_model_name:
            argv += ["--served-model-name", engine.served_model_name]
        return [*argv, *engine.args]
