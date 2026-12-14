# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Backend contract: the broker's plugin seam.

An adapter (a ``BackendAdapter`` subclass) translates the uniform ``Workload`` into a native ``Invocation`` (a
list of phases), declares its ``Capabilities`` for up-front validation, and parses
the backend's native output back into the neutral result schema. The broker never
imports a backend package; it shells into the backend's interpreter by path.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import UnionType
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, TypeVar, Union, get_args, get_origin

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator
from pydantic_core import ErrorDetails

from .command import Command
from .endpoint import ClientNetwork, HostNetwork
from .env_compare import DeclaresResultEnv
from .envs import (
    Accelerator,
    InterpreterOverride,
    LeftOutExtra,
    LockedPackage,
    Venv,
    VenvCache,
    dist_version,
    override_var,
)
from .errors import ConfigError, FieldError, PinError, QuarkEvalWarning
from .host import HostSupport
from .pins import Layer, Pin

if TYPE_CHECKING:
    from .config import EvalRequest, ServiceConfig, Workload
    from .extensions import ExtensionManifest
    from .result import BackendRun
    from .upstream import Upstream


@dataclass
class EnvSpec:
    """Locates the Python environment a backend runs in.

    ``python`` is where the interpreter is (or will be, once built); ``ensure`` builds it.
    """

    python: Path
    lock: Path | None = None
    """Directory holding the locked environment (``pyproject.toml`` + ``uv.lock``) built into the venv."""
    backend: str = ""
    accelerator: Accelerator | None = None
    """The lock's ``cpu`` / ``cuda`` / ``rocm`` extra to install (which torch build), if any."""
    extras: tuple[str, ...] = ()
    """The lock's optional extras the venv gets on top of ``accelerator`` (``VenvCache.optional_extras``)."""
    left_out: tuple[LeftOutExtra, ...] = ()
    """The lock's optional extras for ``accelerator`` the venv is built without, because their index does not answer
    from this machine: the plan says so (``ReducedBuildWarning``), and what they would run is refused."""
    cache: VenvCache | None = None
    """The venv cache ``python`` was resolved in (an ``Evaluator``'s, or the default then); None
    means whichever is current. A plan keeps it, so a run or a check later, under another cache,
    still builds and recognizes this venv."""
    package: str | None = None
    """The evaluator's distribution, which an override interpreter must have installed."""
    packages: tuple[str, ...] = ()
    """Every evaluator distribution an override interpreter must have installed (``package`` when
    empty): ``BackendInfo.packages``."""
    image: str | None = None
    """The container image the backend runs in, with the image's own Python and packages
    (``workloads[].runtime: {kind: docker, environment: image}``); ``python`` is then the image's
    ``python`` on its ``PATH``, which nothing on this machine runs. None for a process of this
    machine."""

    def __post_init__(self) -> None:
        if not self.packages and self.package is not None:
            self.packages = (self.package,)

    @property
    def own(self) -> bool:
        """Whether this is an interpreter of the user's own (a ``QUARK_EVAL_<BACKEND>_PYTHON``): not
        quark-eval's venv, and not an image's python."""
        return not self.managed and self.image is None

    @property
    def managed(self) -> bool:
        """True when this is quark-eval's own venv, built from the pinned ``lock``. False for
        any other interpreter, e.g. a ``QUARK_EVAL_<BACKEND>_PYTHON`` override: such a run
        is outside the pinned environment and may not be reproducible."""
        return self.managed_venv is not None

    @property
    def needs_install(self) -> bool:
        """Whether :py:meth:`ensure` would install packages: quark-eval's venv, not built yet, from a lock
        that installs some (echo's installs none). Never for an override or an ``image``."""
        venv, lock = self.managed_venv, self.lock
        return (
            venv is not None
            and lock is not None
            and self.image is None
            and not venv.is_ready
            and Venv.installs_packages(lock)
        )

    def ensure(self) -> Path:
        """Build the backend's venv if it is not ready yet, and return its interpreter. Nothing to
        build for an ``image``: its runner prepares the image."""
        if self.image is not None:
            return self.python
        return self._cache.ensure(
            self.backend, self.python, self.lock, self.accelerator, self.packages, extras=self.extras
        )

    def check_override(self) -> None:
        """Fail, without running anything, when this is an interpreter other than the managed
        venv (a ``QUARK_EVAL_<BACKEND>_PYTHON`` override) that cannot be the one a run uses
        (``InterpreterOverride.check_static``). What needs it run is checked when a run starts;
        the managed venv is built then. An ``image``'s interpreter is the image's own: nothing on
        this machine can check it."""
        if not self.managed and self.image is None:
            InterpreterOverride(override_var(self.backend), self.python, self.packages).check_static()

    def dist_version(self, dist: str) -> str:
        """Version of ``dist`` installed in this environment; ``?`` if it is not there."""
        return dist_version(self.python, dist)

    @property
    def managed_venv(self) -> Venv | None:
        """The quark-eval venv built from ``lock`` when ``python`` is its interpreter; None
        for any other interpreter (a ``QUARK_EVAL_<BACKEND>_PYTHON`` override, or an adapter's own)."""
        if self.lock is None:
            return None
        venv = self._cache.venv(self.backend, self.lock, self.accelerator, self.extras)
        return venv if venv.python == self.python else None

    @property
    def _cache(self) -> VenvCache:
        return self.cache if self.cache is not None else VenvCache.default()


@dataclass(kw_only=True)
class Capabilities:
    """What a backend requires — used to validate a request up front, at the boundary,
    before any expensive work (env setup, model load, subprocess).

    It declares what the broker enforces today: ``needs_url``, and whether the backend's own
    containers carry the run's ``containers.labels``. Other capability checks (e.g.
    loglikelihood support, repeat runs) are properties of the
    *resolved run* (backend x model-type x task), not static backend facts, so they are
    validated in ``build_invocation`` when a backend actually needs to reject a config —
    not modeled as speculative backend-level flags here.

    ``creates_containers`` has no default: every backend says whether it starts containers,
    since one that does without saying so would leave containers without the run's labels
    (a scheduler that removes unlabelled containers would remove them mid-run).
    """

    creates_containers: bool
    """The backend starts containers of its own (a sandbox, a judge server). Required."""
    needs_url: bool = False
    honors_container_labels: bool = False
    """Each container the backend starts carries the run's ``containers.labels``. A run that sets
    them refuses a backend that creates containers without them, so no container goes unlabelled."""


@dataclass
class Phase:
    """One run-to-completion subprocess step within an Invocation.

    argv[0] is the interpreter/entrypoint; ``generated_files`` are native config files
    written before the phase runs; ``output_glob`` locates this phase's artifacts. ``takes_extra_args`` marks the phase
    that runs the backend's main command: the workload's ``extra_args`` are appended to
    its argv. A backend with no such phase rejects ``extra_args``.
    """

    argv: list[str]
    generated_files: dict[Path, str] = field(default_factory=dict)
    env: dict[str, str] = field(default_factory=dict)
    output_glob: str = ""
    takes_extra_args: bool = False

    def stage(self) -> None:
        """Write the generated files."""
        for path, contents in self.generated_files.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")


@dataclass
class Invocation:
    """A fully-resolved description of ONE backend's execution.

    A list of ``phases`` (single-phase backends return one; multi-phase like BFCL
    return several) plus a ``services`` hook (inert in v1). ``cwd`` is shared by the
    phases; ``output_glob`` locates the final native result file(s) parse_output reads.
    """

    phases: list[Phase]
    services: list[Any] = field(default_factory=list)
    cwd: Path = field(default_factory=Path.cwd)
    output_glob: str = ""
    env: dict[str, str] = field(default_factory=dict)  # env applied to every phase
    warnings: list[QuarkEvalWarning] = field(default_factory=list)
    """What the backend has to say about this workload before it runs (a dataset it was not
    validated for). The plan records them in ``Plan.warnings`` and issues them, like its own;
    a backend never calls ``warnings.warn`` while it plans."""

    def argv_sha256(self, served_at: Mapping[str, str] | None = None) -> str:
        """SHA-256 of the command that runs: every phase's argv, in order and as run (``extra_args``
        and extension flags included), and the files quark-eval writes for it, which an argv that
        takes a config file only names. A run records it as ``backend.argv_sha256``,
        and ``PlannedWorkload.argv_sha256`` is the same hash before it runs.

        ``served_at`` maps where a server quark-eval launches is reached (its base,
        ``http://host:port``) to a placeholder that stands for it, which the hash takes in its
        place. quark-eval picks that host and port, not the user: a ``port: auto`` server is on
        another port every run, and on another node when the run is placed elsewhere, while the
        command is the same. An address the config gives (an ``api`` service's URL) is left as
        it is: another address is another command.

        Args:
            served_at: Base URL to placeholder (``EvalRequest.served_at``). A base matches only
                as a whole: ``http://h:80001`` is not taken for ``http://h:8000``.

        Returns:
            The hex digest. Without ``served_at`` it is the hash of the command exactly as run.
        """
        replace = [(re.compile(re.escape(base) + r"(?!\d)"), token) for base, token in (served_at or {}).items()]

        def stable(text: str) -> str:
            for pattern, token in replace:
                text = pattern.sub(token, text)
            return text

        digest = hashlib.sha256()
        for phase in self.phases:
            files = sorted((str(path), stable(text)) for path, text in phase.generated_files.items())
            digest.update(json.dumps([[stable(arg) for arg in phase.argv], files]).encode())
        return digest.hexdigest()


@dataclass(frozen=True)
class BackendInfo:
    """What a backend is and where it comes from, shown by ``quark-eval <backend> info``."""

    summary: str
    """One line: what the evaluator measures or does."""
    homepage: str | None = None
    """The upstream project (source repository)."""
    docs: str | None = None
    """The upstream's own documentation page."""
    license: str | None = None
    """The upstream's license (SPDX id)."""
    package: str | None = None
    """The evaluator's package in the backend's ``uv.lock``, whose pinned version is reported.
    With several (``packages``), the first one."""
    command: str | None = None
    """The native command(s) quark-eval runs."""
    notes: tuple[str, ...] = ()
    """Behaviour worth knowing before running it."""
    packages: tuple[str, ...] = ()
    """Every evaluator package the backend runs from its one venv, the main one first, when it
    runs more than one tool (swe-bench: ``("swebench", "mini-swe-agent")``). Each is pinned in the
    same ``uv.lock``; an interpreter override must have them all, and ``checked_against`` records
    each one's pin. Leave it empty for one package: it is then ``(package,)``."""

    def __post_init__(self) -> None:
        # Tuples, whatever an untyped plugin passed: the adapter's info is hashed (the
        # orchestrator's interpreter cache key), and a list is not hashable.
        object.__setattr__(self, "packages", tuple(self.packages))
        object.__setattr__(self, "notes", tuple(self.notes))
        if self.packages:
            if self.package is not None and self.package != self.packages[0]:
                raise ValueError(
                    f"BackendInfo: package {self.package!r} is not the first of packages {list(self.packages)}; "
                    "set packages only, the main one first."
                )
            if len(set(self.packages)) != len(self.packages):
                raise ValueError(f"BackendInfo: packages {list(self.packages)} names one more than once.")
            object.__setattr__(self, "package", self.packages[0])
        elif self.package is not None:
            object.__setattr__(self, "packages", (self.package,))


class RepeatFlag:
    """Field marker: a list renders as the flag once per item (``--flag a --flag b``), for a
    flag the backend takes several times, rather than once with several values."""


class BoolValue:
    """Field marker: a bool renders as ``--flag true`` / ``--flag false`` instead of a bare
    switch, for a flag whose ``false`` must reach the backend (it turns a default off)."""


_A = TypeVar("_A", bound="BackendArgs")

_WORDS = {str: "string", int: "integer", float: "number", bool: "true/false"}


def _type_words(annotation: Any) -> str:
    """A field's type as a user reads it: ``int | None`` → ``integer``."""
    origin, params = get_origin(annotation), get_args(annotation)
    if origin is Annotated:
        return _type_words(params[0])
    if origin in (Union, UnionType):
        return " or ".join(_type_words(p) for p in params if p is not type(None))
    if origin is Literal:
        return " / ".join(str(p) for p in params)
    if origin is list:
        return f"list of {_type_words(params[0])}"
    if origin is dict:
        return "mapping" if params[1] is Any else f"mapping of {_type_words(params[0])} to {_type_words(params[1])}"
    return _WORDS.get(annotation, getattr(annotation, "__name__", str(annotation)))


class NativeSchema(BaseModel):
    """A closed, strict schema whose keys are an evaluator's own names: a backend's ``args``
    (``BackendArgs``), or a part of them that mirrors one of the evaluator's own config models.

    ``upstream`` says where those names come from in the pinned evaluator, so
    ``UpstreamCheck`` (in the ``upstream`` module) can compare them with it. ``refused`` maps the names
    quark-eval will not pass (it sets them itself, or they would break the run) to the reason
    shown to the user. ``sections`` lists the schemas of values that are not fields of their own
    (the ``key=value`` entries of a list, say): the schema's validator checks those values
    against them, and ``UpstreamCheck`` compares them with the evaluator like nested fields."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, use_attribute_docstrings=True)

    upstream: ClassVar[tuple[Upstream, ...]] = ()
    refused: ClassVar[dict[str, str]] = {}
    sections: ClassVar[tuple[type[NativeSchema], ...]] = ()

    @model_validator(mode="before")
    @classmethod
    def _reject_refused(cls, data: Any) -> Any:
        if isinstance(data, dict):
            for key in data:
                if key in cls.refused:
                    raise ValueError(f"{key!r} {cls.refused[key]}")
        return data

    @classmethod
    def native_names(cls) -> list[str]:
        """Every key this schema accepts, as the evaluator spells it."""
        return [info.alias or name for name, info in cls.model_fields.items()]


class BackendArgs(NativeSchema):
    """A backend's ``args``: one field per native option, named exactly as the backend's own
    documentation spells it — the long flag without its leading ``--``. A hyphenated flag
    is a field with that alias (``num_threads: int | None = Field(None, alias="num-threads")``).

    The schema is closed (an unknown key fails) and strict (no type coercion), and every
    workload is checked against it before any workload runs. A field left unset reaches the
    backend as nothing, so the backend's own default applies.
    """

    short_options: ClassVar[dict[str, str]] = {}
    """Every short form of the main command (the one ``extra_args`` go to), mapped to its long
    name without ``--``, as at the pinned version: lm-eval's ``{"f": "num_fewshot", ...}``."""
    abbreviations: ClassVar[bool] = False
    """True when the main command takes any unambiguous prefix of a long option (``--num_few``
    for ``--num_fewshot``), as an argparse parser does by default; click and typer do not."""
    checked_against: ClassVar[str] = ""
    """The evaluator's pin in the backend's ``uv.lock`` that ``upstream`` was last checked
    against (``LockedPackage.pin``: its version, and the commit of a git source); for a backend
    with several ``BackendInfo.packages``, each one's, after its name, joined by `` + ``
    (``"swebench 5.0.2 + mini-swe-agent 2.4.6"``). CI fails while the lock pins another one;
    running the ``upstream`` module with ``--record`` (``python -m quark_eval.upstream`` standalone)
    checks the new pins and, when nothing differs,
    writes them here."""

    @classmethod
    def owned_option(cls, token: str) -> str | None:
        """The option ``args`` cover or ``refused`` holds that ``token`` sets on the main
        command, read the way its parser reads it: ``--name`` or ``--name=value``; a short form
        (``-n``, ``-n5``, ``-n=5``, or the first of a cluster such as ``-vn5``); and, with
        ``abbreviations``, a prefix (``--na``). None for any other token."""
        owned = [*cls.refused, *cls.native_names()]
        if token.startswith("--"):
            name = token[2:].split("=", 1)[0]
            if name in owned:
                return name
            if cls.abbreviations and name:
                return next((option for option in owned if option.startswith(name)), None)
            return None
        if token.startswith("-") and len(token) > 1:
            long = cls.short_options.get(token[1])
            return long if long in owned else None
        return None

    @classmethod
    def describe(cls) -> list[dict[str, str]]:
        """Each key with its type in words and its description, in declaration order."""
        return [
            {"name": info.alias or name, "type": _type_words(info.annotation), "description": info.description or ""}
            for name, info in cls.model_fields.items()
        ]

    @classmethod
    def parse(cls: type[_A], wl: Workload) -> _A:
        """Validate ``wl.args``; a ``ConfigError`` names every bad key, and lists them in its
        ``errors``, with paths from the workload (``args.model``). Validators see the workload's
        tasks as ``info.context["tasks"]``."""
        try:
            return cls.model_validate(wl.args, context={"tasks": wl.tasks})
        except ValidationError as exc:
            errors = FieldError.of(exc, wl.args, under="args", describe=cls._describe)
            raise ConfigError.of(errors, header=f"{wl.backend}: invalid args:", whole="args") from None

    @classmethod
    def _describe(cls, err: ErrorDetails) -> str:
        if err["type"] == "extra_forbidden":
            key = ".".join(str(part) for part in err["loc"])
            names = cls.native_names()
            hint = key.replace("_", "-")
            near = f" (did you mean {hint!r}?)" if hint != key and hint in names else ""
            return f"not an option of this backend{near}; supported: {', '.join(names) or 'none'}"
        return FieldError.message_of(err)

    def flags(self, *exclude: str) -> list[str]:
        """The set fields as native flags, skipping the field names in ``exclude``.

        ``True`` → a bare switch; ``False`` → omitted; a dict → one JSON value; a list →
        its items after one flag (or the flag per item, with ``RepeatFlag``), and an empty
        list → omitted, since a flag with no value is a usage error; anything else → one
        value. ``BoolValue`` renders a bool as an explicit ``true`` / ``false``.
        """
        argv: list[str] = []
        for name, info in type(self).model_fields.items():
            value = getattr(self, name)
            if name in exclude or value is None or value == []:
                continue
            flag = f"--{info.alias or name}"
            if isinstance(value, bool):
                if any(isinstance(m, BoolValue) for m in info.metadata):
                    argv += [flag, str(value).lower()]
                elif value:
                    argv.append(flag)
            elif isinstance(value, dict):
                argv += [flag, json.dumps(value)]
            elif isinstance(value, list):
                if any(isinstance(m, RepeatFlag) for m in info.metadata):
                    for item in value:
                        argv += [flag, str(item)]
                else:
                    argv += [flag, *(str(item) for item in value)]
            else:
                argv += [flag, str(value)]
        return argv


class BackendAdapter(HostSupport, DeclaresResultEnv, ABC):
    """The broker's plugin contract for an evaluation backend.

    Subclass it and implement the abstract methods; a subclass missing one cannot be
    instantiated, so the registry fails on load with the missing names listed.
    """

    name: ClassVar[str]
    lock: ClassVar[Path | None] = None
    """Directory with the backend's locked environment: a ``pyproject.toml`` listing its
    packages and the ``uv.lock`` that pins every one of them, transitive ones included."""
    accelerated: ClassVar[bool] = False
    """True when the lock has ``cpu`` / ``cuda`` / ``rocm`` extras, one torch build each,
    because the backend runs models itself; the venv gets the machine's accelerator."""
    host_support_kind: ClassVar[str] = "backend"
    unsupported_hosts: ClassVar[dict[str, str]] = {}
    """The hosts (``Host.name``) the evaluator does not run on, each with the reason; a workload
    for this backend fails there before anything runs (``HostSupport``)."""
    unsupported_runtimes: ClassVar[dict[str, str]] = {}
    """The ``workloads[].runtime`` kinds the backend cannot run in, each with the reason; a
    workload that names one fails before anything runs. A backend that starts containers of its own
    on the host's docker daemon cannot run in a container itself (mounting the daemon's socket into
    it would give it root on the host): it sets ``{"docker": "<why>"}``."""
    args_model: ClassVar[type[BackendArgs]] = BackendArgs
    """The schema of the workload's ``args``; the default accepts none."""
    info: ClassVar[BackendInfo] = BackendInfo(summary="")
    """What the backend is and where it comes from."""
    layers: ClassVar[frozenset[Layer]]
    """The layers only a backend knows that this one uses: any of ``Layer.BENCHMARK`` (its dataset
    or tasks), ``Layer.AGENT`` (the software of an agent benchmark) and ``Layer.IMAGES`` (the
    containers its harness starts). Every backend declares it, ``frozenset()`` for one with none of
    them; a layer it does not use is absent from a result, never ``unpinned``. A layer only some
    workloads use (swe-bench's agent, which a gold run leaves out) is declared, and ``pins`` gives
    ``None`` for it where a workload does not use it. The core fills harness, server, model and
    extensions itself (``CorePins``)."""

    def describe(self) -> dict[str, Any]:
        """Everything ``quark-eval <backend> info`` shows: the backend's ``info``, its packages as
        pinned in its ``uv.lock``, as installed in its interpreter and as its ``args`` were
        checked against, that interpreter, its requirements, and its ``args``. ``pinned`` and
        ``installed`` are the main package's; ``packages`` has each one's."""
        env = self.native_env()
        venv = env.managed_venv
        if venv is not None:
            source, ready = "managed", venv.is_ready
        else:
            source = "override" if os.environ.get(override_var(self.name)) else "adapter"
            ready = env.python.exists()
        packages = []
        for name in self.info.packages:
            pinned = LockedPackage.find(self.lock, name) if self.lock else None
            installed = env.dist_version(name) if env.python.exists() else None
            packages.append({"name": name, "pinned": str(pinned) if pinned else None, "installed": installed})
        main: dict[str, Any] = packages[0] if packages else {"pinned": None, "installed": None}
        checked = self.args_model.checked_against
        return {
            "name": self.name,
            "summary": self.info.summary,
            "homepage": self.info.homepage,
            "docs": self.info.docs,
            "license": self.info.license,
            "pinned": main["pinned"],
            "installed": main["installed"],
            "packages": packages,
            # One package's pin is its version alone; several name each package (checked_pins).
            "checked_against": (f"{self.info.package} {checked}" if len(packages) == 1 else checked)
            if checked
            else None,
            "command": self.info.command,
            "needs_url": self.capabilities().needs_url,
            "accelerated": self.accelerated,
            "unsupported_hosts": dict(self.unsupported_hosts),
            "unsupported_runtimes": dict(self.unsupported_runtimes),
            "python": {"path": str(env.python), "source": source, "ready": ready},
            "notes": list(self.info.notes),
            "args": self.args_model.describe(),
            "refused": dict(self.args_model.refused),
        }

    def check(self, wl: Workload, svc: ServiceConfig | None) -> None:
        """Reject a workload this backend cannot run on its service ``svc`` (None when it has
        none), before any workload runs (also on a dry run). The default validates ``args``
        against ``args_model`` and rejects an ``extra_args`` token that sets an option ``args``
        cover or quark-eval sets itself, in any spelling the backend's parser accepts; extend it
        for checks on other fields, such as tasks or the service's engine on this machine."""
        schema = self.args_model
        schema.parse(wl)
        if not wl.tasks:
            raise ConfigError(
                f"{wl.backend}: workload {wl.id or wl.backend!r} has no tasks, so it would run nothing. "
                f"Set its tasks (--tasks on '{Command.of(f'{wl.backend} run')}')."
            )
        for token in wl.extra_args:
            name = schema.owned_option(token)
            if name is None:
                continue
            if name in schema.refused:
                raise ConfigError(f"{wl.backend}: extra_args {token!r} sets --{name}, which {schema.refused[name]}")
            raise ConfigError(
                f"{wl.backend}: extra_args {token!r} sets --{name}: set it as args.{name}, which quark-eval checks."
            )

    def client_networks(self, wl: Workload) -> tuple[ClientNetwork, ...]:
        """The networks the clients of ``wl``'s model run in. The default is the host's own network:
        the backend's process calls the model. A backend whose model client runs somewhere else, in
        a container of its own (an agent a harness starts in each trial container), returns the
        network of that container, such as ``DockerBridgeNetwork()``: a server quark-eval launches
        then listens beyond loopback so the client reaches it, and the backend gives each client
        ``network.resolve(request.endpoint_for(wl))``, not the endpoint itself. Called up front,
        for every workload, dry runs too, so it must not run anything."""
        return (HostNetwork(),)

    def accelerator_for(self, wl: Workload, svc: ServiceConfig | None) -> Accelerator:
        """The accelerator whose build runs ``wl`` on its service ``svc`` (None when it has none):
        the machine's by default. An ``accelerated`` backend overrides this when the workload
        decides, as lm-eval does for a CPU ONNX model on a GPU machine."""
        return Accelerator.detect()

    def native_env(self, wl: Workload | None = None, svc: ServiceConfig | None = None) -> EnvSpec:
        """The backend's own venv, built from ``lock`` by ``EnvSpec.ensure``: the one for ``wl``
        on its service ``svc`` when given, else the machine's."""
        if self.lock is None:
            raise NotImplementedError(f"backend '{self.name}': set `lock`, or override native_env()")
        accelerator = None
        if self.accelerated:
            accelerator = Accelerator.detect() if wl is None else self.accelerator_for(wl, svc)
        cache = VenvCache.default()
        optional = cache.optional_extras(self.name, self.lock, accelerator)
        return EnvSpec(
            python=cache.interpreter(self.name, self.lock, accelerator, optional.added),
            lock=self.lock,
            backend=self.name,
            accelerator=accelerator,
            extras=optional.added,
            left_out=optional.left_out,
            cache=cache,
            package=self.info.package,
            packages=self.info.packages,
        )

    @abstractmethod
    def capabilities(self) -> Capabilities: ...

    @abstractmethod
    def pins(self, request: EvalRequest, wl: Workload) -> Mapping[Layer, Pin | None]:
        """How each layer in ``layers`` is pinned for ``wl``, before anything runs (also on a dry
        run), as a ``Pin`` each: ``Pin.lock``, ``Pin.ref``, ``Pin.digest``, ``Pin.recorded(reason)``
        or ``Pin.unpinned(reason)``. The answer can depend on the workload (a dataset with or
        without a ``@ref``, an agent run on the host or installed in a container). Declare the
        strongest kind the backend can guarantee before the run: a ``lock``, ``ref`` or ``digest``
        whose value only the run knows is declared without it, and its value comes back from
        ``parse_output`` in ``BackendRun.observed_pins``, which may also report a weaker kind than
        declared (``recorded`` or ``unpinned``, with the reason) for what the run could not pin
        after all, never a stronger one. Return exactly the layers in ``layers``, ``None`` for one
        this workload does not use (it is then absent from the result); do not record what the core
        records (the interpreter, a server)."""

    def declared_pins(self, request: EvalRequest, wl: Workload) -> dict[Layer, Pin]:
        """:py:meth:`pins`, checked: the backend declares ``layers`` and returns exactly those; the
        layers it gives ``None``, which this workload does not use, are left out.

        Raises:
            PinError: when it does not, or declares a layer a backend cannot.
        """
        declared = getattr(type(self), "layers", None)
        if not isinstance(declared, frozenset):
            raise PinError(
                f"backend '{self.name}' does not declare `layers`: set it to the layers it uses "
                "(Layer.BENCHMARK, Layer.AGENT, Layer.IMAGES), frozenset() when it uses none"
            )
        unknown = sorted(layer.value for layer in declared - Layer.backend_layers())
        if unknown:
            raise PinError(f"backend '{self.name}' declares layers {unknown}, which the core records itself")
        found = self.pins(request, wl)
        if set(found) != set(declared):
            raise PinError(
                f"backend '{self.name}' declares layers {sorted(layer.value for layer in declared)} "
                f"but pins() returned {sorted(layer.value for layer in found)}"
            )
        return {layer: pin for layer, pin in found.items() if pin is not None}

    @abstractmethod
    def build_invocation(self, request: EvalRequest, wl: Workload, workdir: Path) -> Invocation: ...

    def register_extensions(self, manifest: ExtensionManifest, inv: Invocation) -> Invocation:
        """Wire a quark_ext bundle into this backend and return an updated Invocation.

        Adds whatever the backend needs to see the custom code — e.g. lm-eval
        ``--include_path``/``--plugins`` flags.
        The default returns ``inv`` unchanged, for backends with no extension surface.
        """
        return inv

    @abstractmethod
    def parse_output(self, request: EvalRequest, wl: Workload, run_dir: Path) -> BackendRun: ...
