# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""quark-eval — a backend-neutral evaluation broker.

Everything the ``quark-eval`` command does is available from Python::

    from . import EvalRequest, Evaluator

    request = EvalRequest.load("run.yaml", overrides={"workloads[id=gsm8k].args.limit": 10})
    ev = Evaluator()
    print(ev.plan(request))          # quark-eval run -C run.yaml -O ... --dry-run
    result = ev.run(request)         # quark-eval run -C run.yaml -O ...
    result.metric("gsm8k", "gsm8k", "exact_match")

``quark_eval.run`` and ``quark_eval.plan`` are shortcuts over a default ``Evaluator``. (There is no ``backends``
shortcut: ``quark_eval.backends`` is the package of built-in backends; use
``Evaluator().backends()``.)
"""

import warnings
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _version

from .backend import BackendAdapter, BackendArgs, BackendInfo, Capabilities, Invocation, Phase
from .command import Command as _Command
from .config import (
    API_VERSION,
    ApiEngine,
    DockerRuntimeSpec,
    EvalRequest,
    InProcessRuntimeSpec,
    LocalExecutionSpec,
    OnnxEngine,
    PytorchEngine,
    ServiceConfig,
    SglangEngine,
    SubprocessRuntimeSpec,
    VllmEngine,
    Workload,
)
from .description import ArgDescription, BackendDescription, InterpreterDescription, PackageDescription
from .envs import CachedVenv, EnvStatus
from .errors import (
    BackendInstallWarning,
    BackendRunError,
    ConfigError,
    EnvironmentBuildError,
    EnvironmentChangedWarning,
    EvaluatorMismatchWarning,
    ExperimentalWarning,
    FieldError,
    FreshUnusedWarning,
    ImageEnvironmentWarning,
    InstallNotAcceptedError,
    InterpreterChangedWarning,
    InterpreterOverrideError,
    MovedOutputDirWarning,
    OutputDirInUseWarning,
    OverrideReplacedWarning,
    PartialResultWarning,
    PinError,
    PluginError,
    QuarkEvalError,
    QuarkEvalWarning,
    ReducedBuildWarning,
    ServerStartError,
    ServerWarning,
    UnknownBackendError,
    UnmanagedInterpreterWarning,
    UnsupportedError,
    UnvalidatedArgsWarning,
    UnvalidatedDatasetWarning,
)
from .evaluator import CleanReport, Evaluator
from .overrides import Change, OverrideError
from .pins import Layer, Pin, PinKind, PinTable
from .planned_server import PlannedServer
from .planning import Plan, PlannedWorkload
from .result import BackendRun, Metric, QuarkResult, RunStatus, TaskResult

# Standalone only. The version is owned by git tags (hatch-vcs), resolved from the INSTALLED package metadata,
# never hard-coded. Mounted in another project (quark.experimental.eval) the package has no version of its own: it
# ships with that project's, and a number here would be mistaken for it (or the reverse). Keyed on the package name,
# not on whether a quark-eval distribution is installed, because both can be installed side by side.
if __name__ == "quark_eval":
    try:
        __version__ = _version("quark-eval")
    except PackageNotFoundError:  # pragma: no cover - only in an uninstalled source tree
        __version__ = "0.0.0+unknown"

# A host that ships the package as an experimental feature (Quark: quark.experimental.eval) says so to whoever
# imports it, the command line included; the standalone package does not. stacklevel=2 names the line that imported
# it: the warnings module skips the import system's own frames.
if _Command.experimental:
    warnings.warn(ExperimentalWarning.of(__name__, _Command.name), stacklevel=2)

_default: Evaluator | None = None


def _evaluator() -> Evaluator:
    global _default
    if _default is None:
        _default = Evaluator()
    return _default


def run(request: EvalRequest | Plan) -> QuarkResult:
    """``Evaluator().run(request)``: plan and run it (``quark-eval run``)."""
    return _evaluator().run(request)


def plan(request: EvalRequest) -> Plan:
    """``Evaluator().plan(request)``: check and build it, running nothing (``--dry-run``)."""
    return _evaluator().plan(request)


__all__ = [
    "API_VERSION",
    "ApiEngine",
    "ArgDescription",
    "BackendAdapter",
    "BackendArgs",
    "BackendDescription",
    "BackendInfo",
    "BackendRun",
    "BackendRunError",
    "CachedVenv",
    "Capabilities",
    "Change",
    "CleanReport",
    "ConfigError",
    "DockerRuntimeSpec",
    "EnvStatus",
    "EnvironmentBuildError",
    "EnvironmentChangedWarning",
    "EvalRequest",
    "Evaluator",
    "EvaluatorMismatchWarning",
    "ExperimentalWarning",
    "BackendInstallWarning",
    "FieldError",
    "InProcessRuntimeSpec",
    "InterpreterChangedWarning",
    "InterpreterDescription",
    "InterpreterOverrideError",
    "InstallNotAcceptedError",
    "Invocation",
    "Layer",
    "LocalExecutionSpec",
    "Metric",
    "FreshUnusedWarning",
    "MovedOutputDirWarning",
    "OnnxEngine",
    "OutputDirInUseWarning",
    "OverrideReplacedWarning",
    "OverrideError",
    "PartialResultWarning",
    "PackageDescription",
    "Phase",
    "Pin",
    "PinError",
    "PinKind",
    "PinTable",
    "Plan",
    "PlannedServer",
    "PlannedWorkload",
    "PluginError",
    "PytorchEngine",
    "QuarkEvalError",
    "QuarkEvalWarning",
    "ReducedBuildWarning",
    "QuarkResult",
    "RunStatus",
    "ServerStartError",
    "ServerWarning",
    "ServiceConfig",
    "SglangEngine",
    "SubprocessRuntimeSpec",
    "TaskResult",
    "UnknownBackendError",
    "ImageEnvironmentWarning",
    "UnmanagedInterpreterWarning",
    "UnsupportedError",
    "UnvalidatedArgsWarning",
    "UnvalidatedDatasetWarning",
    "VllmEngine",
    "Workload",
    "plan",
    "run",
]
if __name__ == "quark_eval":
    __all__.append("__version__")
