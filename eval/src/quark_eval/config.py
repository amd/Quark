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
import os
import posixpath
import re
import warnings
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, TypeAlias, TypeVar, Union, get_args
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, field_validator, model_validator

from . import interpolation
from .command import Command
from .endpoint import ClientNetwork, Endpoint, InProcessEndpoint, Loopback, ServedEndpoint, ServerNotUp
from .env_compare import ComparedEnv
from .envs import override_var
from .errors import ConfigError, FieldError, OverrideReplacedWarning
from .overrides import Change, Overrides, OverridesLike, Secrets, Setters, Source

API_VERSION = "quark-eval/v1"
RESULT_FILE = "quark_eval_result.yaml"
"""The unified result, in ``output_dir`` next to the ``workloads/`` directory."""


class StrictConfig(BaseModel):
    # An error does not quote the input it failed on: an engine's api_key or a runtime's env may be in it.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


CONTAINER_LABEL_PREFIX = "quark-eval."
"""The label keys quark-eval sets on its own containers (``quark-eval.service``,
``quark-eval.owner``) start with this; a config cannot set one."""


def check_container_labels(labels: dict[str, str], field: str) -> dict[str, str]:
    """``labels`` (the config's ``field``), when each can be passed to ``docker run --label``
    as written.

    Raises:
        ValueError: for a key that is empty, holds ``=`` or starts with ``quark-eval.``, or a
            value that holds a line break.
    """
    for key, value in labels.items():
        if not key or "=" in key:
            raise ValueError(f"{field} key {key!r} must not be empty or hold '='.")
        if key.startswith(CONTAINER_LABEL_PREFIX):
            raise ValueError(
                f"{field} key {key!r} must not start with {CONTAINER_LABEL_PREFIX!r}: quark-eval sets those itself."
            )
        if "\n" in value or "\r" in value:
            raise ValueError(f"{field} value of {key!r} must not hold a line break.")
    return labels


def check_no_secret_in_labels(masked: Mapping[interpolation.Path, str]) -> None:
    """A container label is not private: its value is on the ``docker run`` command line (``ps``),
    on the container for everyone who can reach the daemon (``docker inspect``), in the plan and
    in the result. So a label that takes a variable named like a secret is refused, before
    anything shows its value; ``runtime.env`` is how a secret reaches the container. ``masked``
    is what ``interpolation.expand`` found: each value that took such a variable, by path.

    Raises:
        ConfigError: naming the label, its value shown with the secret masked.
    """
    for path, recorded in masked.items():
        run_wide = path[:-1] == ("containers", "labels")
        of_a_service = len(path) == 5 and path[0] == "services" and path[2:4] == ("runtime", "labels")
        if run_wide or of_a_service:
            raise ConfigError(
                f"{interpolation.render(path)} takes a variable named like a secret ({recorded!r}), and a "
                "container label is not private: it shows in ps, in docker inspect and in the result. "
                "Pass a secret to the container in runtime.env."
            )


@dataclass(frozen=True)
class Mount:
    """One bind mount of a container: a host path, where the container sees it, and whether the
    container may write there. The two paths are separate values, so the container need not see
    a path where the host has it."""

    host: str
    container: str
    mode: str = "rw"
    """``rw``, or ``ro`` for a mount the container may only read."""
    source: str = "runtime.volumes"
    """Who mounts it: ``runtime.volumes``, or what quark-eval mounts itself (``the model``)."""

    @classmethod
    def parse(cls, entry: str) -> Mount:
        """A ``runtime.volumes`` entry, ``host:container[:ro|rw]``; ``rw`` when it names no mode.

        Args:
            entry: The entry as the config writes it.

        Returns:
            The mount, its container path normalised (``/data/`` is ``/data``) and its source
            ``runtime.volumes``.

        Raises:
            ValueError: when ``entry`` is not of that form, or a path is not absolute (a bare host
                name is a Docker volume, which Docker creates empty).
        """
        # TODO(QUARK-1687): a Windows host path (C:\data) has a colon of its own and is not absolute
        # by "/"; the docker runtime refuses Windows hosts until then.
        parts = entry.split(":")
        if len(parts) == 2:
            parts.append("rw")
        if len(parts) != 3 or not parts[0] or not parts[1] or parts[2] not in ("ro", "rw"):
            raise ValueError(f"runtime.volumes entry {entry!r} is not host:container[:ro|rw].")
        host, container, mode = parts
        if not container.startswith("/"):
            raise ValueError(
                f"runtime.volumes entry {entry!r} mounts at {container!r}: the container path must be absolute."
            )
        if not host.startswith("/"):
            raise ValueError(
                f"runtime.volumes entry {entry!r} mounts {host!r}: the host path must be absolute. Docker "
                "takes a bare name for a volume of its own, which it creates empty."
            )
        return cls(host, "/" + posixpath.normpath(container).lstrip("/"), mode)

    def record(self) -> dict[str, str]:
        """The mount as a result's provenance keeps it."""
        return {"host": self.host, "container": self.container, "mode": self.mode, "source": self.source}

    @property
    def volume(self) -> str:
        """The mount as ``docker run --volume`` takes it, with its mode spelled out."""
        return f"{self.host}:{self.container}:{self.mode}"


class ContainersConfig(StrictConfig):
    """What every container a run creates carries, whichever service or backend creates it.

    Example:
        .. code-block:: yaml

            containers:
              labels: { spur_job_id: "${SPUR_JOB_ID}", team: quark }
    """

    labels: dict[str, str] = Field(default_factory=dict)
    """Labels (``docker run --label``) for every container of the run: the docker runtime's
    server container and the one it probes the image with. A service's ``runtime.labels`` wins
    for the same key. Use ``${VAR}`` to take a value from the environment, but not a secret: a
    label is not private (``check_no_secret_in_labels``)."""

    @field_validator("labels")
    @classmethod
    def _check_labels(cls, labels: dict[str, str]) -> dict[str, str]:
        return check_container_labels(labels, "containers.labels")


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


class HealthPath(BaseModel):
    """An engine whose readiness quark-eval checks with a GET on a path of its server."""

    health_path: str | None = None
    """The path that answers 200 once the server is ready to serve; None: the engine's own
    (``/health`` for vLLM; for an ``api`` service, the models route of its API, ``/v1/models``)."""

    @field_validator("health_path")
    @classmethod
    def _check_health_path(cls, path: str | None) -> str | None:
        if path is not None and not path.startswith("/"):
            raise ValueError(f"engine.health_path {path!r} must be a path on the server, starting with '/'.")
        return path


@engines.register
class ApiEngine(HealthPath, Engine):
    """An endpoint someone else runs; quark-eval only connects to it. When another service
    ``depends_on`` it, quark-eval checks once that it is ready (``health_path``) before that
    service starts or its workloads run."""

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


class ServedEngine(HealthPath, Engine):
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
    monitor_interval: float = Field(30.0, gt=0, le=86400)
    """Seconds between the checks of the server while a workload runs on it (its process or
    container still runs, and its health path answers). At most a day."""
    monitor_failures: int = Field(3, ge=1)
    """How many checks in a row must fail before the server counts as lost and the workload on it
    is stopped; fewer are a short outage, which is recorded and warned about. With
    ``monitor_interval``, how long a server may be unreachable: raise either for a server that
    stops answering while it is busy."""
    args: list[str] = Field(default_factory=list)
    """Server flags, appended verbatim (``--tensor-parallel-size 2``, …). The flags quark-eval
    generates from typed fields (for vLLM ``--model``, ``--served-model-name``, ``--host``,
    ``--port``, ``--api-key``) are rejected when the server is launched; set the field instead."""
    api_key: str | None = None
    """A key the server requires on every request; the workloads send it."""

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

    inherits_host_env: ClassVar[bool]
    """Whether what runs this way gets this machine's environment (a child process, or the backend's
    own process), so its environment variables can change its results (``ComparedEnv``); each kind
    declares it. A container gets only what its config gives it."""


@runtimes.register
class InProcessRuntimeSpec(Runtime):
    """The evaluation backend loads the model in its own process; nothing is launched."""

    kind: Literal["in_process"] = "in_process"
    inherits_host_env: ClassVar[bool] = True


class ServedRuntimeSpec(Runtime):
    """Base of the runtime specs that launch a model server (subprocess, docker): what they share."""

    env: dict[str, str] = Field(default_factory=dict)
    """Extra environment for the server (for docker, the container's). With :py:attr:`gpus` set, it
    may not set the variables that select them (``HIP_VISIBLE_DEVICES``, ``CUDA_VISIBLE_DEVICES``)."""
    port: Annotated[int, Field(ge=1, le=65535)] | Literal["auto"] = "auto"
    """The server's port (for docker, the same inside and outside the container); ``auto`` picks a
    free one."""
    gpus: list[Annotated[int, Field(ge=0)]] | None = None
    """The GPUs the server gets, by their index among the GPUs the quark-eval process sees (in the
    order HIP enumerates them on ROCm, the driver on NVIDIA), counted after the ``*_VISIBLE_DEVICES``
    it inherits, as a CUDA or HIP program counts them (with ``HIP_VISIBLE_DEVICES=4,5``, ``[0]``
    is GPU 4); None, every one of them. See :py:mod:`.gpus` for how each vendor's GPUs
    reach a container or a process."""

    @field_validator("gpus")
    @classmethod
    def _check_gpus(cls, gpus: list[int] | None) -> list[int] | None:
        if gpus is not None and not gpus:
            raise ValueError("runtime.gpus is empty: list the GPUs to use, or leave it out for every GPU.")
        if gpus is not None and len(set(gpus)) != len(gpus):
            raise ValueError(f"runtime.gpus {gpus} names a GPU more than once.")
        return gpus


@runtimes.register
class SubprocessRuntimeSpec(ServedRuntimeSpec):
    """The engine runs as a child process of the broker, on this machine, from the environment
    quark-eval builds from the engine's lock (or the one ``QUARK_EVAL_<ENGINE>_PYTHON`` names).
    See :py:class:`.SubprocessRuntime`.

    Example:
        .. code-block:: yaml

            runtime:
              kind: subprocess
              gpus: [0, 1]
    """

    kind: Literal["subprocess"] = "subprocess"
    inherits_host_env: ClassVar[bool] = True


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
              gpus: [0, 1]
              volumes: ["/data/eval:/data/eval:ro"]
              shm_size: 16g
              args: ["--cap-add", "SYS_PTRACE"]

    Raises:
        ValueError: when ``args`` sets an option in :py:attr:`reserved`, in long form, short form
            or inside a cluster of short options (``-itd``); when a ``volumes`` entry is not a
            mount (:py:meth:`Mount.parse`) or two of them mount the same container path; when
            ``shm_size`` is not a size Docker takes, or ``args`` sets ``--ipc`` next to it.
    """

    kind: Literal["docker"] = "docker"
    inherits_host_env: ClassVar[bool] = False  # only the GPU selection and runtime.env, both config
    image: str
    """The image to run, e.g. ``rocm/vllm:<tag>``; pulled when it is not present."""
    args: list[str] = Field(default_factory=list)
    """Extra ``docker run`` options (``--cap-add SYS_PTRACE``, ``--ulimit nofile=65536``, …), placed
    before the image. The ones quark-eval sets itself, or has a field for, are rejected; see
    :py:attr:`reserved`."""
    labels: dict[str, str] = Field(default_factory=dict)
    """Labels for this service's containers, on top of the run's ``containers.labels``; for a key
    both set, this one wins and the run warns. Keys starting with ``quark-eval.`` are quark-eval's."""
    environment: Literal["image", "managed"] = "image"
    """For a workload's runtime only (a server runs the image's own engine): which packages the
    evaluation backend runs with. ``image``: the image's own Python and packages, which must already
    hold the evaluator (not reproducible: the run says so). ``managed``: a venv built from the
    backend's lock inside the image."""
    volumes: list[str] = Field(default_factory=list)
    """Host paths to mount into the container, each ``host:container[:ro|rw]`` (``rw`` when it
    names no mode), on top of the ones quark-eval mounts itself. Both paths are absolute, and a
    container path takes one mount."""
    shm_size: str | None = None
    """The size of a ``/dev/shm`` of the container's own, in Docker's size syntax (``16g``), in
    place of the host's (``--ipc host``): Docker ignores the size in the host's IPC namespace, so
    ``args`` may not set ``--ipc`` next to it."""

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
        "--label": "set runtime.labels or containers.labels instead",
        "--label-file": "set runtime.labels or containers.labels instead",
        "--gpus": "set runtime.gpus instead",
        "--device": "set runtime.gpus instead",
        "--runtime": "set runtime.gpus instead",
        "--privileged": "it passes every device of the machine, which undoes runtime.gpus and a Spur job's confinement",
        "--volume": "set runtime.volumes instead",
        "--mount": "set runtime.volumes instead",
        "--shm-size": "set runtime.shm_size instead",
    }
    """``docker run`` options quark-eval sets, each with why ``args`` may not."""
    _shorthands: ClassVar[dict[str, str]] = {
        "d": "--detach",
        "e": "--env",
        "i": "--interactive",
        "l": "--label",
        "p": "--publish",
        "P": "--publish-all",
        "v": "--volume",
    }
    _shorthands_with_value: ClassVar[frozenset[str]] = frozenset("acehlmpuvw")
    # A size as `docker run --shm-size` reads it: 16g, 512m, 1.5g, 16GiB, 67108864 (bytes).
    _size: ClassVar[re.Pattern[str]] = re.compile(r"(\d+(?:\.\d+)?) ?[kmgtp]?i?b?", re.IGNORECASE)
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

    @field_validator("labels")
    @classmethod
    def _check_labels(cls, labels: dict[str, str]) -> dict[str, str]:
        return check_container_labels(labels, "runtime.labels")

    @field_validator("volumes")
    @classmethod
    def _check_volumes(cls, volumes: list[str]) -> list[str]:
        mounted: dict[str, str] = {}
        for entry in volumes:
            container = Mount.parse(entry).container
            if container in mounted:
                raise ValueError(
                    f"runtime.volumes mounts {container} twice ({mounted[container]!r} and {entry!r}): a "
                    "container path takes one mount."
                )
            mounted[container] = entry
        return volumes

    def user_mounts(self) -> list[Mount]:
        """The mounts ``runtime.volumes`` asks for."""
        return [Mount.parse(entry) for entry in self.volumes]

    def missing_volume(self, path: str | os.PathLike[str], mode: str = "ro", also: Iterable[Mount] = ()) -> str | None:
        """Whether a container of this runtime sees ``path`` where this machine has it: the
        ``runtime.volumes`` entry that would mount it, or None when a mount at the same path holds
        it already (one of ``runtime.volumes``, or of ``also``, what quark-eval mounts itself),
        read-write when ``mode`` is ``rw``. The one rule for every path a backend in a container
        reads: quark-eval's own inputs and the ones a backend's arguments name.

        Args:
            path: An absolute path of this machine; the entry suggested mounts it as it is.
            mode: ``ro`` for a path the container only reads, ``rw`` for one it writes.
            also: The mounts quark-eval adds itself (the output directory).

        Returns:
            ``"<path>:<path>:<mode>"`` to add to ``runtime.volumes``, or None.
        """
        target = Path(os.path.normpath(os.path.abspath(path)))
        for mount in (*self.user_mounts(), *also):
            if mount.host != mount.container or (mode == "rw" and mount.mode != "rw"):
                continue
            if target.is_relative_to(Path(os.path.normpath(mount.host))):
                return None
        return f"{target}:{target}:{mode}"

    @model_validator(mode="after")
    def _check_shm_size(self) -> DockerRuntimeSpec:
        if self.shm_size is None:
            return self
        size = self._size.fullmatch(self.shm_size)
        if not size or not float(size[1]):  # Docker takes 0 for "the default", 64m
            raise ValueError(
                f"runtime.shm_size {self.shm_size!r} is not a size above 0 as Docker writes them: a number "
                "and a unit, k, m, g or t (16g, 512m, 1.5g)."
            )
        if "--ipc" in self.options:
            raise ValueError(
                "runtime.args must not set --ipc with runtime.shm_size set: Docker ignores the size in a "
                "shared IPC namespace."
            )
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


# Above load_plugins(): a plugin's import reaches servers.py, which imports this.
class ServiceGraph:
    """The services' ``depends_on`` edges: each service to the services that must be ready before
    it is started or used.

    Args:
        depends_on: Each service's ``depends_on``, by service name; every name it lists is a key.
    """

    def __init__(self, depends_on: Mapping[str, Iterable[str]]) -> None:
        self._edges = {name: list(needed) for name, needed in depends_on.items()}

    @classmethod
    def of(cls, services: Mapping[str, ServiceConfig]) -> ServiceGraph:
        """The graph of ``services``' ``depends_on``."""
        return cls({name: svc.depends_on for name, svc in services.items()})

    def order(self, roots: Iterable[str]) -> list[str]:
        """``roots`` and every service they reach along the edges, in a topological order: each
        after the ones it depends on. Without edges it is ``roots`` without its repeats (graphlib
        hands out the ready nodes in the order they were given). Raises ``graphlib.CycleError`` when
        the reached services have a cycle.
        """
        reached = dict.fromkeys(roots)  # in the order given, without repeats
        pending = list(reached)
        while pending:
            for needed in self._edges.get(pending.pop(), ()):
                if needed not in reached:
                    reached[needed] = None
                    pending.append(needed)
        return list(TopologicalSorter({node: self._edges.get(node, []) for node in reached}).static_order())

    def needs(self, name: str) -> list[str]:
        """Every service ``name`` depends on, directly or through another, in a topological order;
        not ``name`` itself."""
        return [node for node in self.order([name]) if node != name]

    def needed(self, roots: Iterable[str]) -> set[str]:
        """The services some service of ``roots``, or one they reach, depends on."""
        return {needed for node in self.order(roots) for needed in self._edges.get(node, ())}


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
    depends_on: list[str] = Field(default_factory=list)
    """The services that must be ready before this one is started or used, by name. A service
    quark-eval launches is started and waited for, as when a workload uses it; an ``api`` service
    is checked once (``engine.health_path``). A run launches the services its workloads use and
    every service they reach along these edges, in a topological order, and stops them in the
    reverse. An in-process model cannot be one: it exists only inside its own workload's process."""

    @model_validator(mode="after")
    def _check_depends_on(self) -> ServiceConfig:
        repeated = sorted(name for name, count in Counter(self.depends_on).items() if count > 1)
        if repeated:
            raise ValueError(f"depends_on names {repeated} more than once; name each service once")
        return self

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

    @model_validator(mode="after")
    def _environment_is_a_workloads_choice(self) -> ServiceConfig:
        if isinstance(self.runtime, DockerRuntimeSpec) and self.runtime.environment != "image":
            raise ValueError(
                "runtime.environment applies to a workload's runtime: a server runs the image's own engine"
            )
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
            return ServedEndpoint(
                url=engine.url, model=engine.id, source=engine.source, api_key=engine.api_key, engine=engine.type
            )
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
    :param runtime: How the backend itself runs, required: ``{kind: subprocess}`` runs it in
        its managed venv, a process of this machine; ``{kind: docker, image: ...}`` runs it in a
        container of that image (QUARK-1663). A ``kind`` takes the fields it defines and refuses
        the others, so a field left over from another kind is an error, not ignored;
        ``-O 'workloads[id=x].runtime.image=...'`` reaches it like any other node. Its ``env``
        is the backend's environment (e.g. lm-eval humaneval needs ``HF_ALLOW_CODE_EVAL: "1"``),
        set on top of quark-eval's own environment and of what the adapter sets
        (:py:attr:`backend_env`); a workload's own ``env`` is refused, so each value has one
        place.
    """

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)  # its env, its runtime's env

    backend: str
    id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$", max_length=_ID_MAX)
    service: str | None = None
    tasks: list[str] = Field(default_factory=list)
    args: dict[str, Any] = Field(default_factory=dict)
    extra_args: list[str] = Field(default_factory=list)
    runtime: RuntimeSpec

    BACKEND_RUNTIME_FIELDS: ClassVar[dict[str, frozenset[str]]] = {
        "subprocess": frozenset({"kind", "env"}),
        "docker": frozenset({"kind", "image", "env", "environment", "gpus", "volumes", "shm_size", "labels"}),
    }
    """The fields of a runtime a backend's runtime honors, by kind. Any other field of the spec is
    refused when it is set: a server's ``port`` and docker ``args``, and a field added for servers
    (``gpus``, ``labels``, ``volumes``, ``shm_size``) until a backend's runtime honors it, so it is
    never ignored."""
    _NOT_FOR_A_BACKEND: ClassVar[dict[str, str]] = {
        "port": "a backend serves nothing",
        "args": "its docker runtime takes typed fields",
        "gpus": "a backend run as a subprocess gets the GPUs of the process that runs it",
    }

    @model_validator(mode="before")
    @classmethod
    def _check_runtime_given(cls, data: Any) -> Any:
        """``runtime`` says how the backend runs, so a workload states it; and its ``env`` is the
        backend's environment, so a workload's own ``env`` is refused rather than merged."""
        if not isinstance(data, dict):
            return data
        which = f"workload '{data.get('id') or data.get('backend', '?')}'"
        if "env" in data:
            keys = ", ".join(sorted(data["env"])) if isinstance(data["env"], dict) else "env"
            raise ValueError(f"{which}: env ({keys}) is not a workload field: set it in runtime.env.")
        if data.get("runtime") is None:
            raise ValueError(
                f"{which}: runtime is required: {{kind: subprocess}} runs the backend in its managed venv, "
                "{kind: docker, image: <image>} in a container of the image."
            )
        return data

    @model_validator(mode="after")
    def _check_runtime(self) -> Workload:
        """A backend runs as a subprocess or in a container; the fields of a server's runtime that
        mean nothing for it are refused rather than ignored."""
        runtime = self.runtime
        kind = getattr(runtime, "kind", None)
        if kind not in self.BACKEND_RUNTIME_FIELDS:
            raise ValueError(f"runtime.kind {kind!r} cannot run a backend: use subprocess or docker")
        # By value, not by what was set: a request re-validated from its own dump (an override on it,
        # a snapshot) carries every field, defaults included.
        for name, info in type(runtime).model_fields.items():
            if name in self.BACKEND_RUNTIME_FIELDS[kind]:
                continue
            if getattr(runtime, name) != info.get_default(call_default_factory=True):
                why = self._NOT_FOR_A_BACKEND.get(name, "quark-eval does not apply it to a backend")
                raise ValueError(f"runtime.{name} does not apply to a workload: {why}")
        return self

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
    def backend_env(self) -> dict[str, str]:
        """The environment the config sets for the backend's process: ``runtime.env``, on top of
        quark-eval's own environment and of what the adapter sets."""
        return dict(getattr(self.runtime, "env", None) or {})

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
    interpreters that replaced the managed venvs (``_interpreters``) and the environment variables
    that change results (``_env``), each compared with the re-run's but never applied. A
    config that is not a snapshot has none of them."""

    changes: tuple[dict[str, Any], ...] = ()
    interpreters: Mapping[str, str] = field(default_factory=dict)
    env: Mapping[str, str] | None = None
    """The environment variables that change results (``_env``), as the snapshot's run had
    them: compared with the re-run's. None for a snapshot written before they were recorded: nothing
    to compare."""

    @classmethod
    def pop_from(cls, data: dict[str, Any], config: str | Path) -> SnapshotHistory:
        """Take the history out of a loaded config file, so the rest is the request."""
        changes = data.pop("_provenance", None) or []
        if not isinstance(changes, list) or not all(isinstance(entry, dict) for entry in changes):
            raise ConfigError(f"Config file {config}: _provenance must be the list of changes a snapshot holds")
        interpreters = data.pop("_interpreters", None) or {}
        if not isinstance(interpreters, dict) or not all(isinstance(v, str) for v in interpreters.values()):
            raise ConfigError(f"Config file {config}: _interpreters must map names to interpreter paths")
        env = data.pop("_env", None)
        if env is not None and (not isinstance(env, dict) or not all(isinstance(v, str) for v in env.values())):
            raise ConfigError(f"Config file {config}: _env must map variable names to their values")
        return cls(
            tuple(changes),
            {str(name): path for name, path in interpreters.items()},
            None if env is None else {str(name): value for name, value in env.items()},
        )


# A served engine's monitor settings at their defaults: what a config written before they existed means.
_MONITOR_DEFAULTS = {name: ServedEngine.model_fields[name].default for name in ("monitor_interval", "monitor_failures")}


class EvalRequest(BaseModel):
    """The uniform evaluation request (the backend-neutral IR).

    Produced by merging, in increasing precedence: defaults, a YAML config file, and
    overrides (``load``, ``for_backend``, ``with_overrides``); built any other way it is
    checked the same. ``services`` names the model endpoints; each workload binds a
    backend to its own tasks, the service it uses, and native args. Shared fields at
    the top apply to every workload.
    """

    # A validation error would otherwise quote the input it failed on, a service's api_key or an
    # env's HF_TOKEN included, and the command line prints that error.
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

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
    containers: ContainersConfig | None = None
    """What every container the run creates carries (``labels``), whichever service creates it."""
    compare_env: list[str] | None = None
    """Prefixes of environment variables, besides the ones the run's components declare, that a re-run
    of the run's snapshot compares: for a library only you know (``AITER_``, ``MIOPEN_``). Upper case
    letters, digits and ``_``; each prefix once. The same environment reaches every process of the
    run, so there is one list, not one per service."""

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
    _setters: Setters = PrivateAttr(default_factory=Setters)
    _changes: list[Change] = PrivateAttr(default_factory=list)
    # The fields the one-backend form's caller set (``tasks``, ``service``, …) and what set them,
    # so an override that replaces one says so; and the warnings building the request raised.
    _claims: dict[str, str] = PrivateAttr(default_factory=dict)
    _warnings: list[OverrideReplacedWarning] = PrivateAttr(default_factory=list)
    _history: SnapshotHistory = PrivateAttr(default_factory=lambda: SnapshotHistory())
    # Endpoints of the launched services, supplied by their runtimes; kept apart from the config.
    _endpoints: dict[str, Endpoint] = PrivateAttr(default_factory=dict)
    _network: ClientNetwork | None = PrivateAttr(default=None)
    # The string values that took a variable named like a secret (``${HF_TOKEN}``), by path, as
    # the snapshot records them (see ``interpolation``).
    _masked: dict[interpolation.Path, str] = PrivateAttr(default_factory=dict)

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
        endpoint = self._endpoints.get(name) or svc.endpoint
        if endpoint is None:
            raise ServerNotUp(name, svc.engine.type)
        if self._network is not None and isinstance(endpoint, ServedEndpoint):
            return self._network.resolve(endpoint)
        return endpoint

    def _reached_from(self, network: ClientNetwork) -> EvalRequest:
        """This request as a backend that runs in ``network`` reaches its models: every endpoint on
        this machine at the name that network gives it (``ClientNetwork.resolve``), so the commands
        built from it work there. A workload whose backend runs in a container is built from one.

        Args:
            network: The network the backend's process runs in (``DockerBridgeNetwork`` for a
                container on Docker's bridge network).

        Returns:
            A copy of this request whose :py:meth:`endpoint_for` resolves through ``network``; the
            config and every other field are unchanged.
        """
        request = self.model_copy()
        request._network = network
        return request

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

    @field_validator("compare_env")
    @classmethod
    def _compare_env_are_prefixes(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and not value:
            raise ValueError("it lists no prefix: leave compare_env out")
        if value is not None:
            ComparedEnv.user_patterns(value)
        return value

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
        a workload, this build's ``api_version``, a service for each workload that names
        one, or can pick one, and a ``depends_on`` graph that has a topological order."""
        if not self.workloads:
            raise ValueError("No workloads specified: 'workloads' must have at least one entry.")
        if self.api_version != API_VERSION:
            raise ValueError(f"Unsupported api_version {self.api_version!r}; this build supports {API_VERSION!r}.")
        for wl in self.workloads:
            self.service_for(wl)  # a dangling or ambiguous reference fails here, before any backend runs
        self._check_dependencies()
        return self

    def _check_dependencies(self) -> None:
        """``depends_on`` is an acyclic graph over the services: every edge ends at a defined
        service that is not an in-process model (nothing outside its own workload's process can
        wait for or reach one), and there is no cycle (a service naming itself is one). An ``api``
        service's ``engine.health_path`` is only read when a service depends on it. Checked for
        every service, used or not."""
        for name, svc in self.services.items():
            for needed in svc.depends_on:
                if needed not in self.services:
                    raise ValueError(
                        f"service {name!r} depends_on unknown service {needed!r}; "
                        f"defined services: {sorted(self.services)}."
                    )
                if self.services[needed].in_process:
                    raise ValueError(
                        f"service {name!r} depends_on {needed!r}, an in-process model: it runs inside its own "
                        f"workload's process, so there is nothing to wait for or reach; remove {needed!r} from "
                        "its depends_on."
                    )
        graph = ServiceGraph.of(self.services)
        try:
            graph.order(self.services)
        except CycleError as exc:
            cycle = " -> ".join(reversed(exc.args[1]))  # graphlib lists it dependency first
            raise ValueError(
                f"depends_on has a cycle: {cycle}. Remove one of these names from a depends_on to break it."
            ) from None
        depended_on = graph.needed(self.services)
        for name, svc in self.services.items():
            if isinstance(svc.engine, ApiEngine) and svc.engine.health_path is not None and name not in depended_on:
                raise ValueError(
                    f"service {name!r} sets engine.health_path, which is used only when another service "
                    f"depends_on it, and none does; remove it, or add {name!r} to a depends_on."
                )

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

    def served_at(self, workload: Workload, networks: Iterable[ClientNetwork] = ()) -> dict[str, str]:
        """Where the server quark-eval launches for ``workload`` is reached (its URL's
        ``scheme://host:port``), mapped to the placeholder ``<server:NAME>`` that
        ``Invocation.argv_sha256`` takes instead: the plan's placeholder endpoint and the run's
        live one map to the same token, and so does the address each of the backend's client
        networks reaches it at (a container's ``host.docker.internal:<port>``). Empty for a
        workload whose service quark-eval does not launch: an ``api`` service's URL is the
        user's, and part of the command.

        Args:
            workload: A workload of this request.
            networks: The networks its backend's clients run in (``BackendAdapter.client_networks``).

        Returns:
            ``{"<scheme>://<host>:<port>": "<server:NAME>"}`` for a workload bound to a server
            quark-eval launches, else ``{}``.
        """
        name, svc = self.service_name_for(workload), self.service_for(workload)
        if name is None or svc is None or not svc.managed:
            return {}
        endpoint = self.endpoint_for(workload)
        if not isinstance(endpoint, ServedEndpoint):
            return {}
        token = f"<server:{name}>"
        bases = [endpoint.url, *(network.resolve(endpoint).url for network in networks)]
        return {f"{url.scheme}://{url.netloc}": token for url in map(urlsplit, bases)}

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
        runtime: Runtime,
        config: str | Path | None = None,
        id: str | None = None,
        service: ServiceConfig | str | None = None,
        args: dict[str, Any] | None = None,
        extra_args: list[str] | None = None,
        output_dir: str | Path | None = None,
        ext: str | Path | None = None,
        overrides: OverridesLike = None,
        source: Source = "api",
    ) -> EvalRequest:
        """One workload of ``backend`` running ``tasks``: what ``quark-eval <backend> run`` runs.

        ``runtime`` is how the backend runs, required as in a config: ``SubprocessRuntimeSpec()``
        in its managed venv, ``DockerRuntimeSpec(image=...)`` in a container of the image; its
        ``env`` is the backend's environment. ``service`` is the model it uses: a
        ``ServiceConfig``, added as the service ``main``, or the name of a service ``config``
        defines. ``config`` may set shared fields and services but not its own ``workloads``:
        load such a config whole, with ``load``. ``overrides`` then apply on top, as in
        ``load``."""
        given, history = cls._read(config)
        if "workloads" in given:
            raise ConfigError(
                f"the one-backend form ('{Command.of(f'{backend} run')}', EvalRequest.for_backend) conflicts with a "
                f"config that defines its own 'workloads' ({config}). Load the whole config instead "
                f"('{Command.of('run --config')}', EvalRequest.load), or drop the config and pass the tasks."
            )
        base = dict(given)
        # The fields the caller set, as a config file would give them, and the kind that selects them.
        dumped_runtime = runtime.model_dump(
            mode="json", by_alias=True, exclude_none=True, include=runtime.model_fields_set
        )
        workload: dict[str, Any] = {
            "backend": backend,
            "tasks": list(tasks),
            "runtime": {"kind": getattr(runtime, "kind", None), **dumped_runtime},
        }
        claims = _Claims(source)
        claims.add("workloads[0].backend", "backend", f"'{Command.of(f'{backend} run')}'")
        claims.add("workloads[0].runtime", "runtime")
        if workload["tasks"]:
            claims.add("workloads[0].tasks", "tasks")
        if isinstance(service, ServiceConfig):
            # The fields the caller set, as a config file would give them: what the changes record.
            dumped = service.model_dump(mode="json", by_alias=True, exclude_none=True, include=service.model_fields_set)
            base["services"] = {**base.get("services", {}), cls.MAIN_SERVICE: dumped}
            workload["service"] = cls.MAIN_SERVICE
            claims.add(f"services.{cls.MAIN_SERVICE}", "service")
        elif service is not None:
            workload["service"] = service
        if service is not None:
            claims.add("workloads[0].service", "service")
        for key, value in (("id", id), ("args", args), ("extra_args", extra_args)):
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
            given = base = interpolation.escape(self.model_dump(mode="json", by_alias=True, exclude_none=True))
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
        setters = Setters()
        data = overrides.apply(base, claims, replaced, notice_from=notice_from, setters=setters)
        # The schema's order, so the changes list the same however the request was built.
        order = list(cls.model_fields)
        data = dict(sorted(data.items(), key=lambda item: order.index(item[0]) if item[0] in order else len(order)))
        # ``${VAR}`` takes its value now, after the overrides (so one can use a variable) and
        # before validation (so the value is checked); the changes below show it as written.
        expanded = interpolation.expand(data, os.environ)
        check_no_secret_in_labels(expanded.masked)  # before validation, whose errors can quote a value
        try:
            request = cls.model_validate(expanded.data)
        except ValidationError as exc:
            errors = FieldError.of(exc, expanded.data, set_by=setters.of)
            raise ConfigError.of(errors, header="invalid config:") from None
        request._given, request._base, request._overrides = given, base, overrides
        request._setters = setters
        request._masked = expanded.masked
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

    def set_by(self, path: str) -> str | None:
        """The override that set the field at ``path`` (``workloads[0].args.model``), or the flag
        of the one-backend form (``--tasks``), as it is shown (an ``-O`` as typed, its secrets
        masked); None when the field comes from the config, or is not set. An override of a field
        above sets the fields below it."""
        return self._setters.of(path)

    @property
    def earlier_changes(self) -> list[dict[str, Any]]:
        """The ``_provenance`` of the snapshot this request was loaded from, if it was."""
        return list(self._history.changes)

    @property
    def earlier_env(self) -> dict[str, str] | None:
        """The ``_env`` of the snapshot this request was loaded from: the environment variables that
        change results, as its run had them (a secret's as ``set``); None when it is not a snapshot,
        or one written before they were recorded."""
        env = self._history.env
        return None if env is None else dict(env)

    @property
    def earlier_interpreters(self) -> dict[str, str]:
        """The ``_interpreters`` of the snapshot this request was loaded from: the Pythons, by
        backend or engine name, its run used instead of the managed venvs."""
        return dict(self._history.interpreters)

    def _effective(self) -> tuple[dict[str, Any], list[str], list[str]]:
        """This request as the snapshot records it, the paths of the secrets it leaves out, and
        the paths of the values whose secret-named ``${VAR}`` it records as ``***``."""
        body = self.model_dump(mode="json", by_alias=True, exclude_none=True)  # an unset field stays unset
        masked = interpolation.mask(body, self._masked)
        return body, Secrets.drop(body), masked

    @staticmethod
    def _drop_service_defaults(service: dict[str, Any]) -> None:
        """What leaving out a service's empty ``depends_on``, or its ``monitor_*`` at their defaults, means."""
        if not service.get("depends_on"):
            service.pop("depends_on", None)
        engine = service.get("engine") or {}
        for name, default in _MONITOR_DEFAULTS.items():
            if engine.get(name) == default:
                del engine[name]

    def config_hash(self) -> str:
        """``sha256:<hex>`` of the effective config as the snapshot records it, without its
        ``_provenance``, ``_interpreters`` and ``_env``, and without ``output_dir``, which says
        where a run writes, not what it evaluates, and ``compare_env``, which says what a re-run
        compares: the same evaluation hashes the same, from the file or through ``-O``, and in
        whatever environment. A docker runtime's ``environment: image``, or its empty ``labels`` or
        ``volumes``, and a service's empty ``depends_on`` hash as if left out, which a config
        written before those fields existed means; so does a served engine's ``monitor_interval``
        or ``monitor_failures`` left at its default. All are judged on the snapshot's body,
        secrets left out, so a request and its own snapshot hash the same."""
        body, _, _ = self._effective()
        body.pop("output_dir", None)
        body.pop("compare_env", None)  # what a re-run compares says nothing about what was evaluated
        for service in body.get("services", {}).values():
            self._drop_service_defaults(service)
        for holder in (*body.get("services", {}).values(), *body.get("workloads", [])):
            runtime = holder.get("runtime") or {}
            if runtime.get("kind") == "docker" and runtime.get("environment") == "image":
                del runtime["environment"]
            if runtime.get("kind") == "docker" and runtime.get("labels") == {}:
                del runtime["labels"]
            if runtime.get("kind") == "docker" and runtime.get("volumes") == []:
                del runtime["volumes"]
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return f"sha256:{hashlib.sha256(canonical.encode()).hexdigest()}"

    def snapshot(self, interpreters: Mapping[str, str] | None = None, env: Mapping[str, str] | None = None) -> str:
        """The effective config, as ``write_snapshot`` writes it."""
        body, dropped, masked = self._effective()
        # A value is recorded as it was used: ``${`` in it (from a variable, or a ``$${``) is
        # written ``$${``, so loading the snapshot does not expand it again.
        body = interpolation.escape(body)
        provenance = [*self._history.changes, *(change.record() for change in self._changes)]
        if provenance:
            body["_provenance"] = provenance
        if interpreters:
            body["_interpreters"] = dict(interpreters)
        if env is not None:  # empty is a recording too: none were set
            body["_env"] = dict(env)
        header = [
            "# The effective config of this run: the input config with every override applied and",
            "# validated (_provenance lists the changes). Re-run it with",
            f"# {Command.of(f'run --config {self.SNAPSHOT}')}",
        ]
        if dropped:
            header.append(f"# Secrets are not written; add them back to re-run: {', '.join(dropped)}.")
        if masked:
            mask = interpolation.MASK
            header.append(f"# {mask} stands for a secret ${{VAR}}; put its value back to re-run: {', '.join(masked)}.")
        if interpreters:
            header.append("# _interpreters ran instead of the managed venvs; to re-run the same way, set")
            header.append(f"# {', '.join(override_var(name) for name in interpreters)} to them again.")
        if env is not None:
            header.append("# _env holds the environment variables that change results, as this run had them;")
            header.append("# a re-run warns when one differs (a secret's value is not written: it says set).")
        return "\n".join(header) + "\n" + yaml.safe_dump(body, sort_keys=False)

    def write_snapshot(
        self,
        output_dir: Path,
        interpreters: Mapping[str, str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> Path:
        """Write the effective config into ``output_dir``: this request as validated (so
        ``quark-eval run --config`` re-runs it), with the changes of the snapshot it was loaded
        from (if it was) and then what the overrides changed under ``_provenance``.
        ``interpreters`` are the Pythons, by backend or engine name, that ran instead of
        quark-eval's managed venvs; they go under ``_interpreters``. ``env`` holds the environment
        variables that change results, as the run had them (``ComparedEnv``), under ``_env``.
        Secrets are not written."""
        path = output_dir / self.SNAPSHOT
        output_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(self.snapshot(interpreters, env), encoding="utf-8")
        return path


class _Claims:
    """The fields ``EvalRequest.for_backend``'s caller set, each with what set it as the caller
    knows it: the command line's flag, or the keyword argument."""

    _FLAGS: ClassVar[dict[str, str]] = {
        "tasks": "--tasks",
        "service": "--model-url / --model-id / --model-source",
        "runtime": "--runtime / --runtime-image",
    }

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
