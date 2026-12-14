# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""lm-eval's ONNX models: ``onnxruntime``, ``onnxruntime-genai`` and ``winml``.

An ONNX model runs on one execution provider, and a different provider gives different numbers,
so it never runs on another: the provider picks the ONNX Runtime build that runs it, and a
provider that build does not run is refused before any work. ONNX Runtime would otherwise run the
model on the CPU, with only a log line, when the requested provider cannot initialize; on a GPU
provider, lm-eval is started through ``scripts/onnx_launch.py``, which stops the run in that case.

quark-eval runs ``cpu`` on the CPU build (any machine can), ``cuda`` on a CUDA build (CUDA 13, or
CUDA 12 for the GPUs CUDA 13 dropped) and, for ``onnxruntime-genai``, ``amdgpu`` on the ROCm build:
the providers its end-to-end tests cover. On ROCm, ``amdgpu`` is ONNX Runtime GenAI's AMD GPU
provider, which loads hip-ep, AMD's ONNX Runtime execution provider; ``--model onnxruntime``
cannot load it, so it has no ROCm build. hip-ep is the lock's ``hip-ep`` extra, a build of it that is
only on AMD's own index for now, which a machine that cannot reach that index is built without
(``OptionalExtra``): there ``amdgpu`` is refused before any work too.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from ....backend import EnvSpec
from ....config import OnnxEngine, OnnxGenaiEngine
from ....envs import ACCELERATOR_VAR, Accelerator
from .base import LmEvalModel

_LAUNCHER = Path(__file__).parents[1] / "scripts" / "onnx_launch.py"
_CPU = "CPUExecutionProvider"


@dataclass(frozen=True)
class Build:
    """The ONNX Runtime package one accelerator's extra installs, and the providers quark-eval runs on it."""

    package: str
    providers: frozenset[str]
    extra: str | None = None
    """The optional extra of the lock that brings it (:py:class:`OptionalExtra`), if it is one."""


class OnnxModel(LmEvalModel):
    """An ONNX model on the execution provider in ``model_args``."""

    builds: ClassVar[dict[Accelerator, Build]] = {}
    """The build each accelerator's venv has; none for a model quark-eval knows no build of."""
    unsupported: ClassVar[dict[Accelerator, str]] = {
        Accelerator.ROCM: "has no ROCm GPU build: on a ROCm GPU, run the export with engine.type: "
        "onnxruntime-genai and provider: amdgpu",
    }
    """The accelerators the model has no build for, each with why: on one, a GPU provider is
    refused before any work."""

    @classmethod
    def canonical(cls, provider: str) -> str:
        """``provider`` as ``builds`` lists it: lm-eval accepts aliases and full names."""
        return provider.lower().removesuffix("executionprovider")

    @property
    def provider(self) -> str | None:
        provider = self.model_args.get("execution_provider")
        return None if provider is None else str(provider)

    def verified_provider(self) -> str | None:
        """The provider the launcher makes sure is the one in use; None when the model checks itself."""
        return None

    def accelerator(self, machine: Accelerator) -> Accelerator:
        # A GPU server can run a model on its CPU, and the CPU build needs no GPU.
        if self.provider is not None and self.canonical(self.provider) == self.canonical(_CPU):
            return Accelerator.CPU
        return machine

    def check(self, env: EnvSpec) -> None:
        accelerator = env.accelerator
        if accelerator is None:  # an interpreter of the user's: no build quark-eval knows
            return
        reason = self.unsupported.get(accelerator)
        if reason is not None:
            raise ValueError(f"lm-eval: --model {self.name} {reason}. Use provider: cpu to run it on the CPU build.")
        build = self.builds.get(accelerator)
        # Another interpreter (QUARK_EVAL_LM_EVAL_PYTHON) has a build quark-eval does not know.
        if build is None or not env.managed:
            return
        # With a provider or without one: the launcher sets the extra up on that accelerator whatever the model
        # asks for (scripts/onnx_launch.py imports quark-hip-ep on ROCm).
        if build.extra is not None and build.extra not in env.extras:
            why = next((lo.describe() for lo in env.left_out if lo.extra.name == build.extra), None)
            raise ValueError(
                f"lm-eval: --model {self.name} runs on {accelerator} through {build.package}, but "
                f"{why or f'this venv is built without the {build.extra!r} extra'}. Use provider: cpu to run it on "
                "the CPU build."
            )
        if self.provider is not None and self.canonical(self.provider) not in build.providers:
            raise ValueError(
                f"lm-eval: execution provider {self.provider!r} is not in {build.package}, which this backend "
                f"installs for {accelerator}; supported there: {', '.join(sorted(build.providers))}. Use that, or "
                f"set {ACCELERATOR_VAR} to an accelerator whose build supports it."
            )

    def command(self, native: EnvSpec) -> list[str]:
        if native.accelerator is None or not (native.accelerator.nvidia or native.accelerator is Accelerator.ROCM):
            return super().command(native)
        return [str(native.python), str(_LAUNCHER), str(native.accelerator), self.verified_provider() or ""]


class OnnxRuntimeModel(OnnxModel):
    """``--model onnxruntime``: ONNX Runtime's own session, which falls back to the CPU quietly."""

    name = "onnxruntime"
    engine = OnnxEngine
    builds = {
        Accelerator.CPU: Build("onnxruntime", frozenset({_CPU})),
        Accelerator.CUDA: Build("onnxruntime-gpu", frozenset({"CUDAExecutionProvider"})),
        Accelerator.CUDA12: Build("onnxruntime-gpu", frozenset({"CUDAExecutionProvider"})),
    }
    # lm-eval models/onnxruntime_ort.py _EP_ALIASES; any other name goes to onnxruntime as written.
    _aliases: ClassVar[dict[str, str]] = {"cpu": _CPU, "cuda": "CUDAExecutionProvider"}

    @classmethod
    def canonical(cls, provider: str) -> str:
        return cls._aliases.get(provider.lower(), provider)

    def verified_provider(self) -> str | None:
        provider = self.provider
        return None if provider is None or self.canonical(provider) == _CPU else self.canonical(provider)


class OnnxGenaiModel(OnnxModel):
    """``--model onnxruntime-genai``, which raises when its provider cannot initialize."""

    name = "onnxruntime-genai"
    engine = OnnxGenaiEngine
    builds = {
        Accelerator.CPU: Build("onnxruntime-genai", frozenset({"cpu"})),
        Accelerator.CUDA: Build("onnxruntime-genai-cuda", frozenset({"cuda"})),
        Accelerator.ROCM: Build(
            "onnxruntime-genai with experimental internal-only hip-ep builds", frozenset({"amdgpu"}), extra="hip-ep"
        ),
    }
    unsupported = {
        Accelerator.CUDA12: "on cuda12 is not supported: ONNX Runtime GenAI has no CUDA 12 build, and its CUDA "
        "build has no kernels for the GPUs cuda12 is for (Volta and older)",
    }


class WinmlModel(OnnxModel):
    """``--model winml``: ONNX Runtime GenAI on Windows ML, whose builds quark-eval does not manage."""

    name = "winml"
