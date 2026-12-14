# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Quark evaluator uniform input schema (the backend-neutral IR).

An EvalRequest is produced by merging (in increasing precedence): defaults, a YAML
config file, and overrides (the command line's, or Python's). Each backend adapter
translates its workload into that backend's native config/CLI. Backend-specific inputs
that cannot be unified live in each workload's ``args`` passthrough.

A request pairs a ``services`` map (named model endpoints) with a ``workloads`` list:
each workload binds one backend to the tasks it should run and the service it uses.
A request may hold several workloads, which run in parallel and collect into one
output file.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
import warnings
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, TypeAlias, TypeVar, Union, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator, model_validator

from .command import Command
from .endpoint import Endpoint, InProcessEndpoint, Loopback, ServedEndpoint, ServerNotUp
from .envs import override_var
from .errors import ConfigError, OverrideReplacedWarning
from .overrides import Change, Overrides, OverridesLike, Secrets, Source

API_VERSION = "quark-eval/v1"
RESULT_FILE = "quark_eval_result.yaml"
"""The unified result, in ``output_dir`` next to the ``workloads/`` directory."""


class StrictConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")


_Spec = TypeVar("_Spec", bound=BaseModel)


class Registry:
    """The variants of one service axis, keyed by their discriminator value.

    A spec joins with ``@registry.register``; ``union()`` builds the discriminated union
    from what is registered, so adding a variant edits no central union.
    """

    def __init__(self, discriminator: str):
        self.discriminator = discriminator
        self._by_tag: dict[str, type[BaseModel]] = {}

    def register(self, cls: type[_Spec]) -> type[_Spec]:
        tag = get_args(cls.model_fields[self.discriminator].annotation)[0]
        if self._by_tag.get(tag, cls) is not cls:
            raise ValueError(f"{self.discriminator} {tag!r} is already registered by {self._by_tag[tag].__name__}")
        self._by_tag[tag] = cls
        return cls

    def specs(self) -> tuple[type[BaseModel], ...]:
        """Every registered spec class."""
        return tuple(self._by_tag.values())

    def types(self) -> dict[str, type[BaseModel]]:
        """Every registered variant by its discriminator value."""
        return dict(self._by_tag)

    def union(self) -> Any:
        variants = tuple(self._by_tag.values())
        return Annotated[Union[variants], Field(discriminator=self.discriminator)]  # noqa: UP007 (built at runtime)


engines = Registry("type")
runtimes = Registry("kind")
executions = Registry("where")


# ---- engine: WHAT provides the model -------------------------------------------------


class Engine(StrictConfig):
    """Base of every ``engine`` spec; ``type`` selects the subclass. A config must name it; a
    spec built in Python (``ApiEngine(url=...)``) has its own ``type`` already."""

    type: str

    @classmethod
    def python_override_refusal(cls) -> str | None:
        """Why ``QUARK_EVAL_<TYPE>_PYTHON`` is refused for this engine, or None when quark-eval
        starts a process for it that the variable can point at (a served engine)."""
        return "quark-eval starts no process for it"


@engines.register
class ApiEngine(Engine):
    """An OpenAI-compatible endpoint someone else runs; quark-eval only connects to it."""

    type: Literal["api"] = "api"
    url: str = Field(min_length=1)
    """OpenAI-compatible endpoint URL."""
    id: str | None = None
    """Model identifier (HF repo, served model name, etc.)."""
    source: str | None = None
    """Backend-specific model type/source (e.g. lm-eval ``--model`` value)."""
    api_key: str | None = None

    @classmethod
    def python_override_refusal(cls) -> str | None:
        return "it is a server you run yourself, so quark-eval starts no process for it"


class ServedEngine(Engine):
    """A model server quark-eval launches and reaches by URL (vllm, sglang). Its ``runtime``
    says how: ``docker`` runs it from an image; ``subprocess`` from a virtualenv quark-eval builds."""

    model: str
    """Weights to serve: a local directory or an HF repo id."""
    served_model_name: str | None = None
    """Name the server answers to; defaults to ``model``."""
    source: str | None = None
    """Backend-specific model type (e.g. lm-eval ``--model``)."""
    startup_timeout: float = 1800.0
    """Seconds the server has, from its launch, to load the model and answer its readiness check (a
    readiness setting, not a server flag). Preparing the launch (building a venv, pulling an image)
    does not count."""
    health_path: str | None = None
    """The path polled for readiness (a GET that answers 200 once the model is loaded); None: the
    engine's own (``/health`` for vLLM)."""
    args: list[str] = Field(default_factory=list)
    """Server flags, appended verbatim (``--tensor-parallel-size 2``, …). The flags quark-eval
    generates from typed fields (for vLLM ``--model``, ``--served-model-name``, ``--host``,
    ``--port``, ``--api-key``) are rejected when the server is launched; set the field instead."""
    api_key: str | None = None
    """A key the server requires on every request; the workloads send it."""

    @field_validator("health_path")
    @classmethod
    def _check_health_path(cls, path: str | None) -> str | None:
        if path is not None and not path.startswith("/"):
            raise ValueError(f"engine.health_path {path!r} must be a path on the server, starting with '/'.")
        return path

    @classmethod
    def python_override_refusal(cls) -> str | None:
        return None  # the server is a process of its own, so its interpreter can be the user's


@engines.register
class VllmEngine(ServedEngine):
    type: Literal["vllm"] = "vllm"


@engines.register
class SglangEngine(ServedEngine):
    type: Literal["sglang"] = "sglang"

    @classmethod
    def python_override_refusal(cls) -> str | None:
        return "it runs from an image only: quark-eval builds no environment for it"


class InProcessEngine(Engine):
    """A model the evaluation backend loads in its own process (pytorch, onnxruntime,
    onnxruntime-genai): no server, no URL. Its runtime is ``in_process``; quark-eval launches
    nothing."""

    model: str
    """Weights to load: a local directory or an HF repo id."""
    load_options: dict[str, Any] = Field(default_factory=dict)
    """Options the backend loads the model with, passed under their native names."""

    @classmethod
    def python_override_refusal(cls) -> str | None:
        return (
            "it loads the model inside the evaluation backend's own process, so it runs in the backend's "
            "interpreter; set the backend's variable instead (QUARK_EVAL_<BACKEND>_PYTHON, "
            "e.g. QUARK_EVAL_LM_EVAL_PYTHON for lm-eval)"
        )


class OnnxRuntimeEngine(InProcessEngine):
    """An ONNX model run with ONNX Runtime: ``model`` is a local Model Builder export."""

    provider: str
    """The execution provider to run on, one of ``providers`` in any case. Required: a run on
    any other provider than the one asked for would give different numbers."""

    providers: ClassVar[frozenset[str]] = frozenset({"cpu", "cuda"})
    """The execution providers quark-eval runs ONNX models on, in lower case: the ones its
    end-to-end tests cover."""

    @model_validator(mode="after")
    def _check_provider(self) -> OnnxRuntimeEngine:
        name = self.provider
        if name.lower() in self.providers:
            return self
        accepted = ", ".join(sorted(self.providers))
        raise ValueError(
            f"engine.type {self.type!r}: provider {name!r} is not an execution provider quark-eval runs "
            f"ONNX models on; use one of: {accepted} (any case)."
        )


@engines.register
class OnnxEngine(OnnxRuntimeEngine):
    """Run with ONNX Runtime's own session API."""

    type: Literal["onnxruntime"] = "onnxruntime"


@engines.register
class OnnxGenaiEngine(OnnxRuntimeEngine):
    """Run with ONNX Runtime GenAI; on a ROCm GPU with its ``amdgpu`` provider, hip-ep."""

    type: Literal["onnxruntime-genai"] = "onnxruntime-genai"
    providers = frozenset({"cpu", "cuda", "amdgpu"})


@engines.register
class PytorchEngine(InProcessEngine):
    type: Literal["pytorch"] = "pytorch"


# ---- runtime: HOW an engine runs ----------------------------------------------------


class Runtime(StrictConfig):
    """Base of every ``runtime`` spec; ``kind`` selects the subclass."""


@runtimes.register
class InProcessRuntimeSpec(Runtime):
    """The evaluation backend loads the model in its own process; nothing is launched."""

    kind: Literal["in_process"] = "in_process"


class ServedRuntimeSpec(Runtime):
    """Base of the runtime specs that launch a model server (subprocess, docker): what they share."""

    env: dict[str, str] = Field(default_factory=dict)
    """Extra environment for the server (for docker, the container's). Pin its devices here
    (``HIP_VISIBLE_DEVICES`` / ``CUDA_VISIBLE_DEVICES``); quark-eval sets none itself."""
    port: Annotated[int, Field(ge=1, le=65535)] | Literal["auto"] = "auto"
    """The server's port (for docker, the same inside and outside the container); ``auto`` picks a
    free one."""


@runtimes.register
class SubprocessRuntimeSpec(ServedRuntimeSpec):
    """The engine runs as a child process of the broker, on this machine, from the environment
    quark-eval builds from the engine's lock (or the one ``QUARK_EVAL_<ENGINE>_PYTHON`` names).
    See :py:class:`.SubprocessRuntime`.

    Example:
        .. code-block:: yaml

            runtime:
              kind: subprocess
              env: { HIP_VISIBLE_DEVICES: "0,1" }
    """

    kind: Literal["subprocess"] = "subprocess"


_PUBLISH_REASON = (
    "quark-eval publishes runtime.port itself: on the execution's address, or on every interface "
    "when a client of the server runs in a container"
)


@runtimes.register
class DockerRuntimeSpec(ServedRuntimeSpec):
    """The engine runs in a container of ``image``, with the image's own engine install. The
    broker stays on the host and reaches the server on the port the container publishes on
    the execution's address (loopback), or on every interface when a client of the server runs
    in a container of its own (see ``ClientNetwork``). See
    :py:class:`.DockerRuntime` for the exact ``docker run`` command.

    The engine's version is the image's, not quark-eval's: name an image by digest
    (``rocm/vllm@sha256:…``) for a reproducible run. Either way, the run's result records the
    digest the container ran.

    Example:
        .. code-block:: yaml

            runtime:
              kind: docker
              image: rocm/vllm:rocm10.1.0_ubuntu24.04_py3.14-pytorch_2.13.0_vllm-0.29.0
              env: { HIP_VISIBLE_DEVICES: "0,1" }
              args: ["--shm-size", "16g"]

    Raises:
        ValueError: when ``args`` sets an option in :py:attr:`reserved`, in long form, short form
            or inside a cluster of short options (``-itd``).
    """

    kind: Literal["docker"]
    image: str
    """The image to run, e.g. ``rocm/vllm:<tag>``; pulled when it is not present."""
    args: list[str] = Field(default_factory=list)
    """Extra ``docker run`` options (``--shm-size 16g``, ``-v /data:/data:ro``, …), placed before
    the image. The ones quark-eval sets itself are rejected; see :py:attr:`reserved`."""

    reserved: ClassVar[dict[str, str]] = {
        "--name": "quark-eval names the container",
        "--rm": "quark-eval removes the container",
        "--detach": "quark-eval owns the container's lifecycle",
        "--entrypoint": "the engine's command is the entrypoint",
        "--publish": _PUBLISH_REASON,
        "--publish-all": _PUBLISH_REASON,
        "--network": _PUBLISH_REASON,
        "--net": _PUBLISH_REASON,
        "--env": "set runtime.env instead",
        "--env-file": "set runtime.env instead",
        "--interactive": "quark-eval writes the container's environment to the docker CLI's stdin",
        "--sig-proxy": "quark-eval stops the server gracefully through the docker CLI, which must forward SIGTERM",
    }
    """``docker run`` options quark-eval sets, each with why ``args`` may not."""
    _shorthands: ClassVar[dict[str, str]] = {
        "d": "--detach",
        "e": "--env",
        "i": "--interactive",
        "p": "--publish",
        "P": "--publish-all",
    }
    _shorthands_with_value: ClassVar[frozenset[str]] = frozenset("acehlmpuvw")
    # The long options of `docker run` that take no value; every other one takes the next argument
    # as its value unless it is written ``--opt=value``.
    _boolean_options: ClassVar[frozenset[str]] = frozenset(
        {
            "--detach", "--disable-content-trust", "--help", "--init", "--interactive", "--no-healthcheck",
            "--oom-kill-disable", "--privileged", "--publish-all", "--quiet", "--read-only", "--rm",
            "--sig-proxy", "--tty", "--use-api-socket",
        }
    )  # fmt: skip
    # A key the env file the docker CLI reads (``--env-file``) can carry: a ``#`` starts a comment
    # line, and ``=`` and whitespace would split or corrupt the line.
    _env_key: ClassVar[re.Pattern[str]] = re.compile(r"[^#=\s][^=\s]*")

    def _parsed_options(self) -> Iterator[tuple[str, str]]:
        """Each ``docker run`` option ``args`` sets, as its long name (``-d`` is ``--detach``; a
        shorthand quark-eval does not know stays as written) and the argument it came from
        (``-itd``), without the values they take: ``["--label", "--gpus"]`` sets ``--label``,
        whose value is ``--gpus``."""
        value_next = False  # the argument is the value of the option before it, not an option
        for arg in self.args:
            if value_next:
                value_next = False
                continue
            if arg.startswith("--"):
                name, eq, _ = arg.partition("=")
                yield name, arg
                value_next = not eq and name not in self._boolean_options
            elif arg.startswith("-") and len(arg) > 1:
                # A cluster of shorthands (``-itd``) ends at the first one that takes a value; its
                # value is the rest of the cluster, or the next argument.
                for i, char in enumerate(arg[1:], 1):
                    yield self._shorthands.get(char, f"-{char}"), arg
                    if char in self._shorthands_with_value:
                        value_next = i == len(arg) - 1
                        break

    @property
    def options(self) -> list[str]:
        """The long names of the options ``args`` sets (see ``_parsed_options``)."""
        return [name for name, _ in self._parsed_options()]

    @model_validator(mode="after")
    def _check_args(self) -> DockerRuntimeSpec:
        for option, arg in self._parsed_options():
            if option in self.reserved:
                raise ValueError(f"runtime.args must not set {option} ({arg!r}): {self.reserved[option]}.")
        return self

    @model_validator(mode="after")
    def _check_env(self) -> DockerRuntimeSpec:
        for key in self.env:
            if not self._env_key.fullmatch(key):
                raise ValueError(
                    f"runtime.env key {key!r} cannot reach the container: it must not be empty, start with "
                    "'#', or hold '=' or whitespace."
                )
        return self


# ---- execution: WHERE it runs -------------------------------------------------------


@dataclass(frozen=True)
class ServerAddress:
    """Where a server an execution places listens (``bind_host``) and where quark-eval reaches
    it (``reach_host``). On this machine both are loopback; a remote execution (slurm, cloud)
    binds on its node and is reached by the node's hostname. A server bound beyond loopback
    (:py:attr:`exposed`) is reachable by others, so quark-eval warns when it has no authentication;
    how it authenticates (an API key for vllm and sglang) is up to its engine and runtime."""

    ALL_INTERFACES: ClassVar[str] = "0.0.0.0"
    """The bind host that listens on every interface of the machine."""

    bind_host: str
    reach_host: str

    @property
    def exposed(self) -> bool:
        """Whether a server bound at ``bind_host`` is reachable beyond this machine. A hostname
        counts as beyond."""
        return not Loopback.is_host(self.bind_host)

    def widened(self) -> ServerAddress:
        """The address of a server that clients outside this machine's own network must reach
        (a harness's container; see ``ClientNetwork``): listening on every interface, still
        reached by quark-eval at ``reach_host``. An address already beyond loopback (a remote
        execution's) is returned as it is."""
        return self if self.exposed else ServerAddress(bind_host=self.ALL_INTERFACES, reach_host=self.reach_host)


class Execution(StrictConfig, ABC):
    """Base of every ``execution`` spec; ``where`` selects the subclass."""

    @abstractmethod
    def server_address(self) -> ServerAddress:
        """Where a server this execution places listens, and where quark-eval reaches it."""


@executions.register
class LocalExecutionSpec(Execution):
    """On this machine. A server listens on loopback, so nothing outside the machine reaches it."""

    where: Literal["local"] = "local"

    def server_address(self) -> ServerAddress:
        return ServerAddress(bind_host="127.0.0.1", reach_host="127.0.0.1")


def load_plugins() -> None:
    """Register out-of-tree specs: importing an entry point's module runs its decorators."""
    for group in ("quark_eval.engines", "quark_eval.runtimes", "quark_eval.executions"):
        for ep in importlib.metadata.entry_points(group=group):
            ep.load()


load_plugins()  # before the unions are built, so plugin specs are in them
if TYPE_CHECKING:
    # The unions are built at runtime from what registered; type checkers see the bases.
    EngineSpec: TypeAlias = Engine
    RuntimeSpec: TypeAlias = Runtime
    ExecutionSpec: TypeAlias = Execution
else:
    EngineSpec = engines.union()
    RuntimeSpec = runtimes.union()
    ExecutionSpec = executions.union()


class ServiceConfig(StrictConfig):
    """A named model endpoint a workload targets, keyed by name under ``services``.

    ``engine`` says what provides the model, ``runtime`` how it runs and ``execution``
    where. An ``api`` engine is run by someone else, so it has neither. An in-process
    engine (``pytorch``, ``onnxruntime``) is loaded by the evaluation backend itself: its
    runtime is ``in_process`` and its execution ``local``, both filled in when omitted.
    """

    engine: EngineSpec
    runtime: RuntimeSpec | None = None
    execution: ExecutionSpec | None = None

    @model_validator(mode="after")
    def _check_service_path(self) -> ServiceConfig:
        if self.engine.type == "api":
            for field in ("runtime", "execution"):
                if field in self.model_fields_set:
                    raise ValueError(f"an api service is not launched by quark-eval; remove '{field}'")
            return self
        if isinstance(self.engine, InProcessEngine):
            if self.runtime is None:
                self.runtime = InProcessRuntimeSpec()
            elif not isinstance(self.runtime, InProcessRuntimeSpec):
                raise ValueError(f"engine.type {self.engine.type!r} loads in-process; use runtime.kind: in_process")
        elif self.runtime is None:
            raise ValueError(f"a {self.engine.type} service needs a 'runtime' (e.g. kind: docker)")
        elif isinstance(self.runtime, InProcessRuntimeSpec):
            raise ValueError(
                f"a {self.engine.type} engine is a server, not loaded in-process; use kind: docker or subprocess"
            )
        if self.execution is None:
            self.execution = LocalExecutionSpec()
        return self

    @property
    def managed(self) -> bool:
        """True when quark-eval launches this service's server itself, as its runtime says."""
        return isinstance(self.engine, ServedEngine)

    @property
    def in_process(self) -> bool:
        """True when the evaluation backend loads the model itself."""
        return isinstance(self.engine, InProcessEngine)

    # What a backend needs to reach the model, whichever way it is provided.
    @property
    def url(self) -> str | None:
        return self.engine.url if isinstance(self.engine, ApiEngine) else None

    @property
    def id(self) -> str | None:
        if isinstance(self.engine, ApiEngine):
            return self.engine.id
        if isinstance(self.engine, ServedEngine):
            return self.engine.served_model_name or self.engine.model
        if isinstance(self.engine, InProcessEngine):
            return self.engine.model
        return None

    @property
    def source(self) -> str | None:
        return self.engine.source if isinstance(self.engine, ApiEngine | ServedEngine) else None

    @property
    def api_key(self) -> str | None:
        return self.engine.api_key if isinstance(self.engine, ApiEngine | ServedEngine) else None

    @property
    def endpoint(self) -> Endpoint | None:
        """Where a backend reaches this service's model, as far as the config says: an api
        service's URL, an in-process engine as is. None for a service quark-eval launches: its
        address is known once its server starts (``EvalRequest.with_endpoints``)."""
        if isinstance(self.engine, ApiEngine):
            engine = self.engine
            return ServedEndpoint(url=engine.url, model=engine.id, source=engine.source, api_key=engine.api_key)
        if isinstance(self.engine, InProcessEngine):
            return InProcessEndpoint(self.engine)
        return None


# What a workload's id cannot be, since it names a directory, <output_dir>/workloads/<id>/: one
# of the device names Windows reserves in any case and with any extension. A cap keeps the path
# well under the filesystem's 255-byte name limit. quark-eval's own entries in output_dir (the
# result, the snapshot, server logs) never collide with an id: workloads have a directory of
# their own.
_DEVICE_NAMES = frozenset(["con", "prn", "aux", "nul", *(f"{d}{n}" for d in ("com", "lpt") for n in range(1, 10))])
_ID_MAX = 128


class Workload(BaseModel):
    """One backend bound to the tasks it should run and the service it uses.

    Binding backend and tasks together (rather than a shared task list dispatched to
    every backend) removes any ambiguity about which backend runs which task, and
    supports tasks that are native to a single harness (e.g. BFCL, SWE-bench). To run
    the same task on two backends, list it under both — that overlap is a deliberate
    cross-check, not redundancy.

    :param backend: Short backend id — the SAME identifier used on the CLI, in output
        ``runs[].backend.name``, and as the output ``extensions`` key (e.g. ``lm-eval``,
        ``nemo``).
    :param id: The workload's own name, unique within the request: its working directory
        (``<output_dir>/workloads/<id>/``) and its run's ``runs[].id`` in the output. Letters,
        digits, ``.``, ``_`` and ``-``, starting with a letter or digit, at most 128 long; not
        ending with ``.`` and not a Windows device name (``CON``, ``NUL``, ...). Unique
        ignoring case, since a case-insensitive filesystem gives ``Foo`` and ``foo`` one
        directory. Optional: an unnamed
        workload gets its backend's name when no other workload uses that backend, and
        ``<backend>-<n>`` (n counts the backend's workloads in config order, from 1, past
        any name another workload already holds) when several do. Filled in when the
        request is validated.
    :param service: Name of the ``services`` entry this workload uses (its model
        endpoint). Optional when exactly one service is defined (defaults to it).
    :param tasks: Tasks/benchmarks this backend should run.
    :param args: The backend's own command-line options, keyed by their exact long names
        without ``--`` (lm-eval ``num_fewshot``, nemo ``max-problems``). Sampling params
        are NOT unified across backends — pass them in each backend's native form (e.g.
        lm-eval ``gen_kwargs: {temperature, max_gen_toks}``; nemo ``temperature`` /
        ``max-tokens``). Each backend validates them against its ``args_model`` before
        any workload runs.
    :param extra_args: Command-line tokens appended verbatim, in order, to the backend's
        main command, for an option its ``args`` do not cover yet (a new upstream flag).
        quark-eval does not validate them and warns on every run that uses them; a token
        naming an option ``args`` covers, or one quark-eval sets itself, is rejected.
    :param env: Environment variables for the backend's process (e.g. lm-eval humaneval
        needs ``HF_ALLOW_CODE_EVAL: "1"``). Set on top of quark-eval's own environment and
        win over any the adapter sets.
    """

    model_config = ConfigDict(extra="forbid")

    backend: str
    id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$", max_length=_ID_MAX)
    service: str | None = None
    tasks: list[str] = Field(default_factory=list)
    args: dict[str, Any] = Field(default_factory=dict)
    extra_args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _id_is_a_directory_of_its_own(cls, value: str | None) -> str | None:
        """An id names ``<output_dir>/workloads/<id>/``, so it must not be one another
        filesystem reads as something else."""
        if value is None:
            return value
        if value.endswith("."):
            raise ValueError("must not end with '.': Windows drops it, so 'a.' and 'a' would share a directory.")
        if value.split(".")[0].casefold() in _DEVICE_NAMES:
            raise ValueError("is a device name on Windows (CON, NUL, COM1, ...), with or without an extension.")
        return value

    @property
    def name(self) -> str:
        """The workload's ``id``, which validating its ``EvalRequest`` sets for every workload."""
        if self.id is None:
            raise ValueError(f"a {self.backend} workload has no id yet: validate it as part of an EvalRequest.")
        return self.id


@dataclass(frozen=True)
class SnapshotHistory:
    """What a snapshot records about the run that wrote it, read back when it is re-run: the
    changes (``_provenance``), carried forward into the re-run's own snapshot, and the
    interpreters that replaced the managed venvs (``_interpreters``), compared with the re-run's
    but never applied. A config that is not a snapshot has neither."""

    changes: tuple[dict[str, Any], ...] = ()
    interpreters: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def pop_from(cls, data: dict[str, Any], config: str | Path) -> SnapshotHistory:
        """Take the history out of a loaded config file, so the rest is the request."""
        changes = data.pop("_provenance", None) or []
        if not isinstance(changes, list) or not all(isinstance(entry, dict) for entry in changes):
            raise ConfigError(f"Config file {config}: _provenance must be the list of changes a snapshot holds")
        interpreters = data.pop("_interpreters", None) or {}
        if not isinstance(interpreters, dict) or not all(isinstance(v, str) for v in interpreters.values()):
            raise ConfigError(f"Config file {config}: _interpreters must map names to interpreter paths")
        return cls(tuple(changes), {str(name): path for name, path in interpreters.items()})


class EvalRequest(BaseModel):
    """The uniform evaluation request (the backend-neutral IR).

    Produced by merging, in increasing precedence: defaults, a YAML config file, and
    overrides (``load``, ``for_backend``, ``with_overrides``); built any other way it is
    checked the same. ``services`` names the model endpoints; each workload binds a
    backend to its own tasks, the service it uses, and native args. Shared fields at
    the top apply to every workload.
    """

    model_config = ConfigDict(extra="forbid")

    api_version: str = API_VERSION
    """Versioned contract tag (same key on input and output)."""
    services: dict[str, ServiceConfig] = Field(default_factory=dict)
    workloads: list[Workload] = Field(default_factory=list)
    # Shared broker-level fields (genuine broker concepts, apply to every workload).
    # NOTE: only truly backend-neutral broker concerns live here. Anything a backend
    # expresses in its own vocabulary — sampling, few-shot, example/problem limits,
    # seeding — lives in each workload's native ``args`` instead.
    output_dir: str = "./quark_eval_results"
    """Where the broker writes the unified result file and, under ``workloads/``, one working
    directory per workload."""
    ext: str | None = None
    """Path to a quark_ext/ custom-extension directory to register into the backend(s)."""

    WORKLOADS_DIR: ClassVar[str] = "workloads"
    """The directory of ``output_dir`` that holds one working directory per workload, apart from
    the files quark-eval writes into ``output_dir`` itself, so no ``id`` can take their place."""
    SNAPSHOT: ClassVar[str] = "_eval_request.snapshot.yaml"
    """The effective config of a run, written into its ``output_dir``."""
    MAIN_SERVICE: ClassVar[str] = "main"
    """The service ``for_backend`` names a ``ServiceConfig`` it is given, and the CLI's
    ``--model-*`` flags set."""

    # How the request was built, so ``with_overrides`` can rebuild it with more overrides and
    # ``changes`` can say what the overrides changed: the config file as read (``_given``), the
    # one-backend form's workload and service on top of it (``_base``), the overrides applied
    # to that, in order, and the changes they made.
    _given: dict[str, Any] | None = PrivateAttr(default=None)
    _base: dict[str, Any] | None = PrivateAttr(default=None)
    _overrides: Overrides = PrivateAttr(default_factory=Overrides)
    _changes: list[Change] = PrivateAttr(default_factory=list)
    # The fields the one-backend form's caller set (``tasks``, ``service``, …) and what set them,
    # so an override that replaces one says so; and the warnings building the request raised.
    _claims: dict[str, str] = PrivateAttr(default_factory=dict)
    _warnings: list[OverrideReplacedWarning] = PrivateAttr(default_factory=list)
    _history: SnapshotHistory = PrivateAttr(default_factory=lambda: SnapshotHistory())
    # Endpoints of the launched services, supplied by their runtimes; kept apart from the config.
    _endpoints: dict[str, Endpoint] = PrivateAttr(default_factory=dict)

    def endpoint_for(self, workload: Workload) -> Endpoint | None:
        """Where ``workload``'s backend reaches its model: the endpoint its service's runtime
        supplied, else the one the service's config gives. None when the workload has no
        service (a backend that loads its own default model). The configured service is never
        changed, so the config stays the record of the run.

        Raises:
            ServerNotUp: when quark-eval launches the service and its server is not up yet.
        """
        svc = self.service_for(workload)
        name = self.service_name_for(workload)
        if svc is None or name is None:
            return None
        if name in self._endpoints:
            return self._endpoints[name]
        endpoint = svc.endpoint
        if endpoint is None:
            raise ServerNotUp(name, svc.engine.type)
        return endpoint

    def with_endpoints(self, endpoints: dict[str, Endpoint]) -> EvalRequest:
        """This request, with the endpoints the runtimes of its launched services supplied, by
        service name. Only a service quark-eval launches takes one: an api or in-process
        service is reached as its config says."""
        for name in endpoints:
            svc = self.services.get(name)
            if svc is None:
                raise ValueError(f"no service {name!r}; services: {sorted(self.services)}.")
            if not svc.managed:
                raise ValueError(
                    f"service {name!r} (engine.type={svc.engine.type!r}) is not launched by quark-eval; "
                    "it is reached as its config says."
                )
        request = self.model_copy()
        request._endpoints = {**self._endpoints, **endpoints}
        return request

    @model_validator(mode="after")
    def _assign_workload_ids(self) -> EvalRequest:
        """Check the ``id`` each workload was given is unique, then name the rest (see
        ``workload_ids``)."""
        given = [wl.id for wl in self.workloads if wl.id is not None]
        # Compared ignoring case: on a case-insensitive filesystem (macOS, Windows) `Foo` and
        # `foo` are one directory.
        folded = Counter(i.casefold() for i in given)
        repeated = sorted({i for i in given if folded[i.casefold()] > 1})
        if repeated:
            raise ValueError(f"workload ids must be unique, ignoring case; used more than once: {repeated}")
        ids = self.workload_ids([(wl.backend, wl.id) for wl in self.workloads])
        for wl, wl_id in zip(self.workloads, ids, strict=True):
            wl.id = wl_id
        return self

    @model_validator(mode="after")
    def _check_request(self) -> EvalRequest:
        """What a request needs as a whole, however it was built (a file, Python, overrides):
        a workload, this build's ``api_version``, and a service for each workload that names
        one, or can pick one."""
        if not self.workloads:
            raise ValueError("No workloads specified: 'workloads' must have at least one entry.")
        if self.api_version != API_VERSION:
            raise ValueError(f"Unsupported api_version {self.api_version!r}; this build supports {API_VERSION!r}.")
        for wl in self.workloads:
            self.service_for(wl)  # a dangling or ambiguous reference fails here, before any backend runs
        return self

    @staticmethod
    def workload_ids(workloads: list[tuple[str, str | None]]) -> list[str]:
        """Each workload's id, from its ``(backend, given id)``: the given id; else the
        backend's name for a backend one workload uses, and ``<backend>-<n>`` for each of a
        backend several use. A default never takes a name already given (in any case: on a
        case-insensitive filesystem ``Foo`` and ``foo`` are one directory), nor a backend's
        name, so ``lm-eval-1`` stays free for a backend literally called that."""
        given = [wl_id for _, wl_id in workloads if wl_id is not None]
        totals = Counter(backend for backend, _ in workloads)
        taken = {name.casefold() for name in [*given, *totals]}
        unavailable = {name.casefold() for name in given}
        seen: Counter[str] = Counter()
        ids = []
        for backend, wl_id in workloads:
            seen[backend] += 1
            if wl_id is not None:
                ids.append(wl_id)
            elif totals[backend] == 1 and backend.casefold() not in unavailable:
                ids.append(backend)
            else:
                while (name := f"{backend}-{seen[backend]}").casefold() in taken:
                    seen[backend] += 1
                taken.add(name.casefold())
                ids.append(name)
        return ids

    def workdir_for(self, workload: Workload) -> Path:
        """``<output_dir>/workloads/<id>/``: where ``workload``'s backend runs and leaves its native
        output and logs."""
        return Path(self.output_dir) / self.WORKLOADS_DIR / workload.name

    def service_name_for(self, workload: Workload) -> str | None:
        """The ``services`` key a workload resolves to (None when no service is defined)."""
        if workload.service is not None or len(self.services) != 1:
            return workload.service
        return next(iter(self.services))

    def backends(self) -> list[str]:
        """Return the backend ids targeted by this request, in order."""
        return [wl.backend for wl in self.workloads]

    def workload(self, id: str) -> Workload:
        """The workload with this ``id``."""
        for wl in self.workloads:
            if wl.id == id:
                return wl
        raise KeyError(f"no workload {id!r}; ids: {[wl.id for wl in self.workloads]}")

    def service_for(self, workload: Workload) -> ServiceConfig | None:
        """Resolve the service a workload uses.

        Uses the workload's ``service`` reference; falls back to the sole service when
        exactly one is defined and none is named; None when no service is defined (an
        in-process backend needs none). Raises a clear error otherwise.
        """
        if workload.service is not None:
            try:
                return self.services[workload.service]
            except KeyError:
                raise ValueError(
                    f"workload '{workload.backend}' references unknown service "
                    f"{workload.service!r}; defined services: {sorted(self.services)}."
                ) from None
        if len(self.services) == 1:
            return next(iter(self.services.values()))
        if not self.services:
            return None
        raise ValueError(
            f"workload '{workload.backend}' must name a 'service' when several are defined: {sorted(self.services)}."
        )

    # ---- building a request ---------------------------------------------------------------

    @classmethod
    def load(
        cls, config: str | Path | None = None, *, overrides: OverridesLike = None, source: Source = "api"
    ) -> EvalRequest:
        """The request in the YAML file ``config`` (or none), with ``overrides`` applied: what
        ``quark-eval run --config <config> -O <path>=<value> ...`` runs. ``overrides`` maps dotted
        paths to values (``{"workloads[id=gsm8k].args.limit": 10}``), or is a list of
        ``(path, value)`` pairs to set one path twice, in order. What they changed is kept as
        ``changes``, attributed to ``source``. When the file is a snapshot, its ``_provenance`` is
        carried forward (``earlier_changes``) and its ``_interpreters`` are kept as
        ``earlier_interpreters``, to compare with this run's (see ``SnapshotHistory``)."""
        given, history = cls._read(config)
        return cls._build(given, given, Overrides.of(overrides), source, history=history)

    @classmethod
    def for_backend(
        cls,
        backend: str,
        tasks: Iterable[str] = (),
        *,
        config: str | Path | None = None,
        id: str | None = None,
        service: ServiceConfig | str | None = None,
        args: dict[str, Any] | None = None,
        extra_args: list[str] | None = None,
        env: dict[str, str] | None = None,
        output_dir: str | Path | None = None,
        ext: str | Path | None = None,
        overrides: OverridesLike = None,
        source: Source = "api",
    ) -> EvalRequest:
        """One workload of ``backend`` running ``tasks``: what ``quark-eval <backend> run`` runs.

        ``service`` is the model it uses: a ``ServiceConfig``, added as the service ``main``, or
        the name of a service ``config`` defines. ``config`` may set shared fields and services
        but not its own ``workloads``: load such a config whole, with ``load``. ``overrides``
        then apply on top, as in ``load``."""
        given, history = cls._read(config)
        if "workloads" in given:
            raise ConfigError(
                f"the one-backend form ('{Command.of(f'{backend} run')}', EvalRequest.for_backend) conflicts with a "
                f"config that defines its own 'workloads' ({config}). Load the whole config instead "
                f"('{Command.of('run --config')}', EvalRequest.load), or drop the config and pass the tasks."
            )
        base = dict(given)
        workload: dict[str, Any] = {"backend": backend, "tasks": list(tasks)}
        claims = _Claims(source)
        claims.add("workloads[0].backend", "backend", f"'{Command.of(f'{backend} run')}'")
        if workload["tasks"]:
            claims.add("workloads[0].tasks", "tasks")
        if isinstance(service, ServiceConfig):
            dumped = service.model_dump(mode="json", by_alias=True, exclude_none=True)
            base["services"] = {**base.get("services", {}), cls.MAIN_SERVICE: dumped}
            workload["service"] = cls.MAIN_SERVICE
            claims.add(f"services.{cls.MAIN_SERVICE}", "service")
        elif service is not None:
            workload["service"] = service
        if service is not None:
            claims.add("workloads[0].service", "service")
        for key, value in (("id", id), ("args", args), ("extra_args", extra_args), ("env", env)):
            if value is not None:
                workload[key] = value
                claims.add(f"workloads[0].{key}", key)
        base["workloads"] = [workload]
        for key, path in (("output_dir", output_dir), ("ext", ext)):
            if path is not None:
                base[key] = str(path)
                claims.add(key, key)
        return cls._build(given, base, Overrides.of(overrides), source, history=history, claims=claims.fields)

    def with_overrides(self, overrides: OverridesLike, *, source: Source = "api") -> EvalRequest:
        """A new request: this one with more ``overrides``, applied after its own. The changes
        are against the same config file, so ``load(f, overrides=a).with_overrides(b)`` is the
        request ``quark-eval run -C f -O a -O b`` runs, with the same ``changes``."""
        if self._base is None:  # built directly in Python: start from what it holds
            given = base = self.model_dump(mode="json", by_alias=True, exclude_none=True)
        else:
            given, base = self._given or {}, self._base
        return self._build(
            given,
            base,
            self._overrides + Overrides.of(overrides),
            source,
            self._changes,
            history=self._history,
            claims=self._claims,
            earlier_warnings=self._warnings,
            notice_from=len(self._overrides),
        )

    @classmethod
    def _build(
        cls,
        given: dict[str, Any],
        base: dict[str, Any],
        overrides: Overrides,
        source: Source,
        earlier: list[Change] | None = None,
        *,
        history: SnapshotHistory | None = None,
        claims: dict[str, str] | None = None,
        earlier_warnings: list[OverrideReplacedWarning] | None = None,
        notice_from: int = 0,
    ) -> EvalRequest:
        earlier_warnings = earlier_warnings or []
        # Overrides applied before (``with_overrides`` re-applies them) said what they replaced then.
        replaced: list[OverrideReplacedWarning] = []
        data = overrides.apply(base, claims, replaced, notice_from=notice_from)
        # The schema's order, so the changes list the same however the request was built.
        order = list(cls.model_fields)
        data = dict(sorted(data.items(), key=lambda item: order.index(item[0]) if item[0] in order else len(order)))
        try:
            request = cls.model_validate(data)
        except ValidationError as exc:
            error, hint = ConfigError.from_validation(exc), overrides.quote_hint(exc.errors())
            raise (ConfigError(f"{error}{hint}") if hint else error) from None
        request._given, request._base, request._overrides = given, base, overrides
        request._claims, request._warnings = dict(claims or {}), [*earlier_warnings, *replaced]
        for warning in replaced:
            warnings.warn(warning, stacklevel=3)
        request._history = history or SnapshotHistory()
        # A change an earlier step already made keeps who made it.
        changes = Change.between(given, data, source)
        earlier = earlier or []
        request._changes = [next((e for e in earlier if e.same_edit(c)), c) for c in changes]
        return request

    @classmethod
    def read_config(cls, config: str | Path | None) -> dict[str, Any]:
        """The config file as written, before any override or validation; ``{}`` for none."""
        return cls._read(config)[0]

    @staticmethod
    def _read(config: str | Path | None) -> tuple[dict[str, Any], SnapshotHistory]:
        """The config file as written, and the history it holds if it is a snapshot."""
        if config is None:
            return {}, SnapshotHistory()
        try:
            loaded = yaml.safe_load(Path(config).read_text(encoding="utf-8")) or {}
        except OSError as exc:
            raise ConfigError(f"cannot read config {config}: {exc}") from None
        except yaml.YAMLError as exc:
            raise ConfigError(f"config {config} is not valid YAML: {exc}") from None
        if not isinstance(loaded, dict):
            raise ConfigError(f"Config file {config} must contain a YAML mapping")
        return loaded, SnapshotHistory.pop_from(loaded, config)

    @property
    def warnings(self) -> list[OverrideReplacedWarning]:
        """What building this request warned about: an override that replaced a value an
        earlier one (or the one-backend form) set."""
        return list(self._warnings)

    @property
    def changes(self) -> list[Change]:
        """The fields the overrides set or changed, against the config file."""
        return list(self._changes)

    @property
    def earlier_changes(self) -> list[dict[str, Any]]:
        """The ``_provenance`` of the snapshot this request was loaded from, if it was."""
        return list(self._history.changes)

    @property
    def earlier_interpreters(self) -> dict[str, str]:
        """The ``_interpreters`` of the snapshot this request was loaded from: the Pythons, by
        backend or engine name, its run used instead of the managed venvs."""
        return dict(self._history.interpreters)

    def _effective(self) -> tuple[dict[str, Any], list[str]]:
        """This request as the snapshot records it, and the paths of the secrets it leaves out."""
        body = self.model_dump(mode="json", by_alias=True, exclude_none=True)  # an unset field stays unset
        return body, Secrets.drop(body)

    def config_hash(self) -> str:
        """``sha256:<hex>`` of the effective config as the snapshot records it, without its
        ``_provenance`` and ``_interpreters``, and without ``output_dir``, which says where a run
        writes, not what it evaluates: the same evaluation hashes the same, from the file or
        through ``-O``."""
        body, _ = self._effective()
        body.pop("output_dir", None)
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return f"sha256:{hashlib.sha256(canonical.encode()).hexdigest()}"

    def snapshot(self, interpreters: Mapping[str, str] | None = None) -> str:
        """The effective config, as ``write_snapshot`` writes it."""
        body, dropped = self._effective()
        provenance = [*self._history.changes, *(change.record() for change in self._changes)]
        if provenance:
            body["_provenance"] = provenance
        if interpreters:
            body["_interpreters"] = dict(interpreters)
        header = [
            "# The effective config of this run: the input config with every override applied and",
            "# validated (_provenance lists the changes). Re-run it with",
            f"# {Command.of(f'run --config {self.SNAPSHOT}')}",
        ]
        if dropped:
            header.append(f"# Secrets are not written; add them back to re-run: {', '.join(dropped)}.")
        if interpreters:
            header.append("# _interpreters ran instead of the managed venvs; to re-run the same way, set")
            header.append(f"# {', '.join(override_var(name) for name in interpreters)} to them again.")
        return "\n".join(header) + "\n" + yaml.safe_dump(body, sort_keys=False)

    def write_snapshot(self, output_dir: Path, interpreters: Mapping[str, str] | None = None) -> Path:
        """Write the effective config into ``output_dir``: this request as validated (so
        ``quark-eval run --config`` re-runs it), with the changes of the snapshot it was loaded
        from (if it was) and then what the overrides changed under ``_provenance``.
        ``interpreters`` are the Pythons, by backend or engine name, that ran instead of
        quark-eval's managed venvs; they go under ``_interpreters``. Secrets are not written."""
        path = output_dir / self.SNAPSHOT
        output_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(self.snapshot(interpreters), encoding="utf-8")
        return path


class _Claims:
    """The fields ``EvalRequest.for_backend``'s caller set, each with what set it as the caller
    knows it: the command line's flag, or the keyword argument."""

    _FLAGS: ClassVar[dict[str, str]] = {"tasks": "--tasks", "service": "--model-url / --model-id / --model-source"}

    def __init__(self, source: Source) -> None:
        self.source = source
        self.fields: dict[str, str] = {}

    def add(self, field: str, argument: str, command: str | None = None) -> None:
        """Claim ``field``, set by ``argument``; ``command`` names what set it on the command line
        when no flag does."""
        if self.source == "cli" and argument in self._FLAGS:
            self.fields[field] = self._FLAGS[argument]
        elif self.source == "cli" and command is not None:
            self.fields[field] = command
        else:
            self.fields[field] = f"for_backend({argument}=...)"
