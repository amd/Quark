# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Model servers quark-eval launches.

Two halves meet here. An ``EngineServer`` per engine type knows how that engine serves a model
over an OpenAI-compatible API: its command, the flags quark-eval generates (so ``engine.args``
may not carry them), its URL and its readiness check. It installs nothing: the runtime provides
the engine (a container image brings its own). A ``ServerRuntime`` is the ``ServiceRuntime`` of
a launched server: it picks the port, launches the process with its output in a log file,
waits until the engine answers, returns the server's ``Endpoint`` and tears it all down again.
A subclass per ``runtime.kind`` says how the process is launched (``DockerRuntime``).
``LaunchedServers`` holds the servers one run launches: planning creates them, and the run
starts them before its first workload and stops them however it ends.

Process-group teardown is POSIX-only.
"""

from __future__ import annotations

import contextlib
import dataclasses
import http.client
import json
import logging
import os
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, ClassVar, TypeAlias
from urllib.parse import urlsplit

from .config import ApiEngine, ContainersConfig, ServedEngine, ServedRuntimeSpec, ServiceGraph, runtimes
from .endpoint import HostNetwork, ServedEndpoint
from .env_compare import DeclaresResultEnv
from .envs import Accelerator
from .errors import QuarkEvalWarning, ServerStartError, ServerWarning
from .gpus import GpuSupport
from .host import Host
from .orphans import Orphan
from .pins import Pin
from .planned_server import PlannedServer, PlannedServers
from .provenance import RanFrom
from .runtime import ServiceRuntime

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from types import TracebackType

    from .config import EvalRequest, ServiceConfig
    from .endpoint import ClientNetwork, Endpoint

log = logging.getLogger("quark_eval")

_STOP_TERM_TIMEOUT = 30.0
_STOP_KILL_TIMEOUT = 10.0
# A request to the server must not go through an outward proxy.
_NO_PROXY = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# Inside EngineServer, ``type`` would read as the engine type, so name the class type here.
EngineServerClass: TypeAlias = "type[EngineServer]"


class EngineServer(DeclaresResultEnv, ABC):
    """How one engine type serves a model over an OpenAI-compatible API. A subclass per engine,
    registered with ``@EngineServer.register``; :py:meth:`for_type` picks it."""

    engine_type: ClassVar[str]
    """The ``engine.type`` this class serves."""
    command_name: ClassVar[str]
    """The server's command, as the runtime finds it (on an image's ``PATH``)."""
    reserved: ClassVar[dict[str, str]] = {}
    """Flags quark-eval generates, each mapped to the typed field to set instead."""
    refused: ClassVar[dict[str, str]] = {}
    """Flags ``engine.args`` may not set at all, each with why: they would take the server out of
    quark-eval's hands."""
    api_key_env: ClassVar[str | None]
    """The environment variable the engine reads its API key from (vLLM: ``VLLM_API_KEY``), which is
    how ``engine.api_key`` reaches the server (:py:meth:`env`); None when it has no such channel. Every
    subclass declares it: quark-eval passes a key only through the environment, never on the
    command line, where ``ps``, ``docker inspect`` and the server log would show it, so an engine
    with None refuses ``engine.api_key`` rather than let the workloads send a key the server never
    required."""
    unsupported_runtimes: ClassVar[dict[str, str]] = {}
    """The ``runtime.kind`` values this engine does not run on, each with the reason, as a runtime
    declares ``unsupported_hosts``. The default: every runtime that launches servers. An engine
    that ships no :py:attr:`lock` names ``subprocess`` here, since that runtime builds the server's
    environment from the lock; the reason says what to use instead."""
    health_path: ClassVar[str]
    """The path the engine answers 200 on once its model is loaded; ``engine.health_path``
    overrides it."""
    poll_interval: ClassVar[float] = 5.0
    """Seconds between readiness checks while the server starts."""
    models_path: ClassVar[str] = "/v1/models"
    """Where the server lists the names it serves, as the OpenAI API's ``GET /v1/models`` does: what
    a request's ``model`` must be."""
    lock: ClassVar[Path | None] = None
    """The engine's locked uv project (``pyproject.toml`` + ``uv.lock``), next to its class: data
    only, as ``BackendAdapter.lock`` is. A runtime that builds an environment for the engine
    builds it from this; one that does not (a container image) ignores it."""
    accelerators: ClassVar[frozenset[Accelerator]] = frozenset()
    """The lock's extras, one build each; on any other accelerator the locked engine cannot run."""

    _registry: ClassVar[dict[str, EngineServerClass]] = {}

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Check the declarations when the class is defined: a ``runtime.kind`` quark-eval does not
        know in :py:attr:`unsupported_runtimes` (``"Docker"`` for ``"docker"``, say) would never match
        and let the engine through on a runtime it does not run on; an engine with no :py:attr:`lock`
        must name ``subprocess`` there, since that runtime builds its environment from the lock; and
        :py:attr:`api_key_env` must be declared, so that a key is never silently dropped."""
        super().__init_subclass__(**kwargs)
        unknown = sorted(set(cls.unsupported_runtimes) - set(runtimes.types()))
        if unknown:
            raise TypeError(
                f"{cls.__name__}.unsupported_runtimes names {unknown}, not a runtime.kind quark-eval knows: "
                f"{sorted(runtimes.types())}"
            )
        if cls.lock is None and "subprocess" not in cls.unsupported_runtimes:
            raise TypeError(
                f"{cls.__name__} ships no lock, so runtime.kind 'subprocess' has no environment to build for it: "
                "name 'subprocess' in unsupported_runtimes, with the reason."
            )
        if not hasattr(cls, "api_key_env"):
            raise TypeError(
                f"{cls.__name__} must declare api_key_env: the environment variable the engine reads its API key "
                "from, or None when it has no channel off the command line (engine.api_key is then refused)."
            )

    @staticmethod
    def register(server: EngineServerClass) -> EngineServerClass:
        """Class decorator: quark-eval can launch ``server.engine_type``."""
        EngineServer._registry[server.engine_type] = server
        return server

    @classmethod
    def registered(cls) -> dict[str, EngineServerClass]:
        """Every engine quark-eval can launch, by ``engine.type``."""
        return dict(cls._registry)

    @classmethod
    def for_type(cls, engine_type: str) -> EngineServer:
        """The server of ``engine_type``.

        Raises:
            NotImplementedError: when quark-eval cannot launch that engine yet.
        """
        if engine_type not in cls._registry:
            raise NotImplementedError(
                f"launching engine.type={engine_type!r} is not implemented yet (available: {sorted(cls._registry)}); "
                "start the server yourself and point an engine.type: api service at it."
            )
        return cls._registry[engine_type]()

    @classmethod
    def check_args(cls, args: list[str]) -> None:
        """Reject a reserved or a refused flag in ``engine.args``. The engine's parser takes any
        unambiguous prefix and ``_`` for ``-``, so ``--served`` or ``--po=1`` count too; a longer
        flag that merely starts with one (``--model-impl``, ``--config-format``) does not.

        Raises:
            ValueError: naming the flag and the field to set instead (:py:attr:`reserved`), or why it
                may not be set (:py:attr:`refused`).
        """
        for arg in args:
            name = arg.split("=", 1)[0]
            normalized = name.replace("_", "-")
            if not normalized.startswith("--") or len(normalized) <= 2:
                continue
            for flag, field in cls.reserved.items():
                if flag.startswith(normalized):
                    raise ValueError(
                        f"engine.args must not set {name}: quark-eval generates {flag} from {field}; "
                        f"set {field} instead."
                    )
            for flag, reason in cls.refused.items():
                if flag.startswith(normalized):
                    raise ValueError(f"engine.args must not set {name}: {reason}.")

    @abstractmethod
    def server_args(self, engine: ServedEngine, host: str, port: int | str) -> list[str]:
        """The arguments :py:attr:`command_name` takes to serve ``engine`` on ``host``:``port``;
        ``port`` may be a placeholder for a dry run."""

    def env(self, engine: ServedEngine) -> dict[str, str]:
        """Environment the server needs from the typed fields, kept off its command line: by default
        ``engine.api_key`` in :py:attr:`api_key_env`, when both are set."""
        return {self.api_key_env: engine.api_key} if self.api_key_env and engine.api_key else {}

    def url(self, base: str) -> str:
        """The OpenAI-compatible base URL of a server reached at ``base`` (``http://host:port``)."""
        return f"{base}/v1"

    def health(self, engine: ServedEngine) -> str:
        """The path polled for readiness: ``engine.health_path``, else the engine's own
        (:py:attr:`health_path`)."""
        return engine.health_path or self.health_path

    def probe(self, base: str, engine: ServedEngine) -> str:
        """The readiness check, as a dry run shows it: ``GET <base><health path>``."""
        return f"GET {base}{self.health(engine)}"

    def is_ready(self, base: str, engine: ServedEngine, timeout: float = 5.0) -> bool:
        """True once the server reached at ``base`` answers 200 on its health path, which it does
        once the model is loaded; ``timeout`` bounds the request. With ``engine.api_key``, the
        request carries it as a bearer token, as the workloads' do: a health path behind the key
        (``/v1/models``) answers too."""
        headers = {"Authorization": f"Bearer {engine.api_key}"} if engine.api_key else {}
        try:
            with _NO_PROXY.open(
                urllib.request.Request(f"{base}{self.health(engine)}", headers=headers), timeout=timeout
            ) as resp:
                return bool(resp.status == 200)
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            return False

    def served_name(self, engine: ServedEngine) -> str:
        """The name the workloads send as ``model``: ``engine.served_model_name``, else the model."""
        return engine.served_model_name or engine.model

    def models(self, base: str, engine: ServedEngine, timeout: float = 5.0) -> list[str]:
        """The names the server reached at ``base`` lists on :py:attr:`models_path`, with
        ``engine.api_key`` as the workloads send it; ``timeout`` bounds the request.

        Raises:
            ModelsRejected: when the server refuses the request (401/403), which waiting does not fix.
            ModelsUnavailable: when it cannot say yet (it does not answer, or not with a list of
                models), which is not the same as a list without the name.
        """
        path = self.models_path
        headers = {"Authorization": f"Bearer {engine.api_key}"} if engine.api_key else {}
        try:
            with _NO_PROXY.open(urllib.request.Request(f"{base}{path}", headers=headers), timeout=timeout) as resp:
                listed = json.load(resp)["data"]
            if not isinstance(listed, list) or not all(
                isinstance(item, dict) and isinstance(item.get("id"), str) for item in listed
            ):
                raise ModelsUnavailable(f"{path} did not answer with a list of models (data: {str(listed)[:80]})")
            return [item["id"] for item in listed]
        except urllib.error.HTTPError as exc:  # before URLError: it is one
            if exc.code in (401, 403):
                raise ModelsRejected(f"{path} answered HTTP {exc.code}") from exc
            raise ModelsUnavailable(f"{path} answered HTTP {exc.code}") from exc
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            raise ModelsUnavailable(f"{path} did not answer ({exc})") from exc
        except (ValueError, KeyError, TypeError) as exc:
            raise ModelsUnavailable(
                f"{path} did not answer with a list of models ({type(exc).__name__}: {exc})"
            ) from exc


class ModelsUnavailable(Exception):
    """The server cannot list its models (yet); the message says why."""


class ModelsRejected(ModelsUnavailable):
    """The server refused the request for its models (401/403): a wrong key or a proxy in front."""


class _ExitedEarly(RuntimeError):
    """The launched process exited before the server was ready."""


class ServerRuntime(ServiceRuntime):
    """A server quark-eval launches: start it, wait until it answers, stop it.

    What every launched server shares lives here: the port, the log file, the readiness wait
    and the teardown of the launched process's whole group. A subclass per ``runtime.kind`` says
    how the process is launched (:py:meth:`command`, :py:meth:`env`), what must hold first
    (``_prepare``) and what outlives the process (``_cleanup``). Creating one builds and
    starts nothing, so a dry run can show it.

    Example:
        .. code-block:: python

            server = ServiceRuntime.for_service("model", request.services["model"], out / "logs")
            with server as endpoint:  # start() on entry, stop() on exit, however the block ends
                ...                   # the backends reach the model at endpoint.url

    Args:
        name: The service's name under ``services``; names its log file.
        svc: The service; its engine must be a server engine and its runtime this class's
            ``spec_type``.
        log_dir: Where the server's output goes, as ``server-<name>.log``.
        server: How the engine serves; by default the one registered for ``engine.type``.
        containers: The run's ``containers`` (``EvalRequest.containers``): what each container a
            runtime that creates them must carry.
        term_timeout: Seconds :py:meth:`stop` waits after SIGTERM.
        kill_timeout: Seconds :py:meth:`stop` waits after SIGKILL.
        client_networks: The networks the server's clients run in (``BackendAdapter.client_networks``
            of every workload that uses it). When any of them is not the host's own network, the
            server listens beyond loopback (``ServerAddress.widened``) so that client reaches it.

    Concurrent runs on one machine each pick their own free port for ``port: auto``, but another
    process can still take the one picked before the server binds it; the server then exits,
    and :py:meth:`start` launches it again on another, up to :py:attr:`port_attempts` times. A fixed
    ``port`` that is taken fails the run instead.

    Raises:
        NotImplementedError: when quark-eval cannot launch the engine, or the execution would
            expose the server beyond this machine (no server quark-eval launches is
            authenticated by default).
        ValueError: when ``engine.args`` sets a flag quark-eval generates.
    """

    port_attempts: ClassVar[int] = 3
    """How many times :py:meth:`start` launches a ``port: auto`` server whose port another process
    took while it started."""
    _process_noun: ClassVar[str] = "process"
    """What :py:meth:`lost` calls the launched process when it ended (``container`` for a runtime
    whose process is its container's)."""
    lost_probe_timeout: ClassVar[float] = 10.0
    """Seconds :py:meth:`lost` waits for the health path to answer. A readiness poll waits less,
    but a busy server answers late, and late is not lost."""

    def __init__(
        self,
        name: str,
        svc: ServiceConfig,
        log_dir: Path,
        *,
        server: EngineServer | None = None,
        containers: ContainersConfig | None = None,
        term_timeout: float = _STOP_TERM_TIMEOUT,
        kill_timeout: float = _STOP_KILL_TIMEOUT,
        client_networks: Sequence[ClientNetwork] = (),
    ) -> None:
        super().__init__(name, svc)
        if not isinstance(svc.engine, ServedEngine) or svc.execution is None:
            raise TypeError(f"engine.type {svc.engine.type!r} is not a server quark-eval launches")
        self.engine = svc.engine
        self.address = svc.execution.server_address()
        if self.address.exposed:
            raise NotImplementedError(
                f"server '{name}': a server quark-eval launches listens on loopback only for now; "
                f"execution.where {getattr(svc.execution, 'where', '?')!r} would expose it."
            )
        self.client_networks = tuple(client_networks)
        # A client outside the host's own network cannot reach a loopback bind; it is the only
        # reason a server listens beyond loopback, and the warning says so.
        self.widened = any(not isinstance(net, HostNetwork) for net in self.client_networks)
        if self.widened:
            self.address = self.address.widened()
        self.server = server or EngineServer.for_type(svc.engine.type)
        kind = str(getattr(svc.runtime, "kind", "?"))
        if kind in self.server.unsupported_runtimes:
            raise NotImplementedError(
                f"server '{name}': engine.type {svc.engine.type!r} does not run on runtime.kind {kind!r}: "
                f"{self.server.unsupported_runtimes[kind]}."
            )
        self.server.check_args(svc.engine.args)
        if svc.engine.api_key and self.server.api_key_env is None:
            raise ValueError(
                f"engine.api_key is not supported for engine.type {svc.engine.type}: it reads no key from its "
                "environment, and quark-eval passes a key only through the environment, never on the command line, "
                "where ps, docker inspect and the server log would show it. Remove engine.api_key."
            )
        self.gpu_support = GpuSupport.for_accelerator(Accelerator.detect())
        self._check_env_set_once()
        self.containers = containers or ContainersConfig()
        self.log_path = log_dir / f"server-{name}.log"
        self._term_timeout = term_timeout
        self._kill_timeout = kill_timeout
        self._proc: subprocess.Popen[bytes] | None = None
        self._base: str | None = None  # where the started server answers, for lost()
        # None while _prepare() runs, set by start() right before the launch: startup_timeout
        # counts from the launch.
        self._deadline: float | None = None
        self._prepared = False  # set once _prepare() returned, until stop(); a failed one leaves it unset
        self._log_fresh = True  # the next _open_log() empties the log: once per prepare()
        self._models_problem: str | None = None  # why the model list could not be read, last time

    @property
    @abstractmethod
    def env(self) -> dict[str, str]:
        """The environment of the process quark-eval launches."""

    @abstractmethod
    def command(self, port: int | str) -> list[str]:
        """The argv quark-eval launches; ``port`` may be a placeholder for a dry run."""

    @abstractmethod
    def describe(self) -> dict[str, str]:
        """What the server runs from, as a dry run shows it (an ``image``, …)."""

    @property
    def runtime_env(self) -> dict[str, str]:
        """``runtime.env``: the user's own settings for the server's environment."""
        runtime = self.service.runtime
        return runtime.env if isinstance(runtime, ServedRuntimeSpec) else {}

    @property
    def gpus(self) -> list[int] | None:
        """``runtime.gpus``: the GPUs the server gets, or None for every one the process sees."""
        runtime = self.service.runtime
        return runtime.gpus if isinstance(runtime, ServedRuntimeSpec) else None

    @property
    def gpu_env(self) -> dict[str, str]:
        """What the server's environment needs to see only :py:attr:`gpus` (``HIP_VISIBLE_DEVICES``,
        say), counted among the GPUs quark-eval's own environment leaves it: a process's, by
        default (``GpuSupport.process_env``). Nothing when ``runtime.env`` selects the GPUs itself.

        Raises:
            ValueError: when ``runtime.gpus`` asks for a GPU the inherited selection does not leave.
        """
        if self.gpus is None and set(self.gpu_support.selection_variables) & set(self.runtime_env):
            return {}
        return self._gpu_env(os.environ)

    def _gpu_env(self, environ: Mapping[str, str]) -> dict[str, str]:
        """:py:attr:`gpu_env` for a server that inherits ``environ``: a process's environment."""
        return self.gpu_support.process_env(self.gpus, environ)

    def layered_env(self, base: dict[str, str]) -> dict[str, str]:
        """The server's environment, in one order for every runtime: ``base`` (what the runtime
        itself provides), then the GPUs ``runtime.gpus`` selects (:py:attr:`gpu_env`), then the
        engine's settings (:py:meth:`EngineServer.env`, e.g. its key), then ``runtime.env``. The last
        three never name the same variable (``_check_env_set_once``)."""
        return {**base, **self.gpu_env, **self.server.env(self.engine), **self.runtime_env}

    def _check_env_set_once(self) -> None:
        """A variable the engine sets from one of its settings (:py:attr:`EngineServer.api_key_env`
        from ``engine.api_key``) may not be set again in ``runtime.env``: one would silently replace
        the other, and the workloads and the readiness probe use the engine's value. Nor may the
        variables that select GPUs (``GpuSupport.selection_variables``) when ``runtime.gpus`` is
        set: two explicit settings of the same thing.

        Raises:
            ValueError: naming the variables and where to set them.
        """
        clash = sorted(set(self.server.env(self.engine)) & set(self.runtime_env))
        if clash:
            raise ValueError(
                f"runtime.env must not set {', '.join(clash)}: quark-eval sets it from the engine's own settings "
                f"(engine.api_key for {self.engine.type}'s key), which the workloads use too; remove it from "
                "runtime.env."
            )
        selection = [name for name in self.gpu_support.selection_variables if name in self.runtime_env]
        if self.gpus is not None and selection:
            raise ValueError(
                f"runtime.env must not set {', '.join(selection)} when runtime.gpus is set: both select the GPUs; "
                "keep one of them."
            )

    @property
    def port_setting(self) -> int | str:
        """The runtime's ``port`` setting (``ServedRuntimeSpec.port``): a number, or ``auto``."""
        runtime = self.service.runtime
        if not isinstance(runtime, ServedRuntimeSpec):
            raise TypeError(f"{type(self).__name__} launches a server, but its runtime spec has no port")
        return runtime.port

    def exposure_warnings(self) -> list[QuarkEvalWarning]:
        """The warning a server listening beyond loopback without an API key earns: anyone who can
        reach this machine can send it requests, other users of a shared host (a cluster node, a
        reserved lab server) included. quark-eval does not refuse it, since how a server
        authenticates is up to its engine and a site may trust its network, and it says nothing
        when ``engine.api_key`` is set: the server then asks for it on the model routes. A key
        does not close the whole server: vLLM's middleware guards ``/v1``, ``/v2``, ``/inference``
        and ``/cohere`` only (0.33.0), so ``/health``, ``/metrics`` and ``/tokenize`` stay open
        to whoever reaches the port."""
        if not self.address.exposed or self.engine.api_key:
            return []
        if self.server.api_key_env is None:
            advice = (
                f"{self.engine.type} takes no API key (it reads none from its environment, and quark-eval puts none "
                "on a command line), so the host's network must be trusted or restricted."
            )
        else:
            advice = f"Set services.{self.name}.engine.api_key to require a key."
        where = "all interfaces" if self.address.bind_host == self.address.ALL_INTERFACES else self.address.bind_host
        why = " because a client of it runs in a container" if self.widened else ""
        return [
            ServerWarning(
                f"server '{self.name}' listens on {where}{why}, so anyone who can reach this machine can send it "
                f"requests, other users of a shared host included. {advice}"
            )
        ]

    def check_host(self, host: Host | None = None) -> None:
        """Also the GPU selection: one this machine cannot make (``runtime.gpus`` where there is no
        GPU, or past the GPUs the inherited ``*_VISIBLE_DEVICES`` leave) is rejected here, after
        the host, so a runtime that does not run on ``host`` at all says that first.

        Raises:
            ValueError: when the runtime does not run on ``host``, or ``runtime.gpus`` selects
                GPUs this machine, or this process, does not have.
        """
        super().check_host(host)
        self.gpu_support.check_selection(self.gpus)
        self.gpu_env  # noqa: B018  # resolves the selection now: one the inherited variables do not allow fails the plan

    def check_static(self) -> list[QuarkEvalWarning]:
        """What a real run would reject, as far as it can be told without starting anything, so a
        dry run says it too: raises for an error a real run gives (an interpreter override that
        cannot serve), and returns what the plan warns about (a machine that cannot run the
        server, an environment outside the pinned one). By default there is nothing to say."""
        return []

    def ignored_override(self) -> tuple[str, str] | None:
        """The engine's ``QUARK_EVAL_<ENGINE>_PYTHON``, when it is set for this run and this server
        does not run from it, with why: ``(variable, reason)``. None when it is not set, or this
        server runs from it (a server run as a process here). The run decides what that means,
        knowing its other servers (:py:meth:`LaunchedServers.check_interpreter_overrides`)."""
        return None

    def orphans(self) -> Iterable[Orphan]:
        """What this runtime launched that a quark-eval process that is gone may have left running
        on this machine, with its owner (:py:class:`.Orphan`). By default nothing
        outlives its quark-eval. Called before anything is prepared, so it must not assume what
        ``_prepare`` checks: an empty result is right when the system cannot be asked."""
        return ()

    def recover_orphans(self) -> None:
        """Stop what a quark-eval process that is gone left running and that this runtime launched
        (a server killed with its quark-eval by SIGKILL, or after a crash, still holds the GPUs a
        new server needs), saying what it did and what it could not, each a ``ServerWarning``.
        Called by :py:meth:`prepare` before anything is prepared, so the checks and the build run
        with the GPUs it frees. The same for every runtime: it supplies the :py:meth:`orphans` and
        how each is reclaimed."""
        # All reclaimed before the first warning: under -W error it raises, and no leftover must stay.
        for message in Orphan.recover(self.orphans()):
            warnings.warn(ServerWarning(message), stacklevel=2)

    def _prepare(self) -> None:  # noqa: B027 (optional hook)
        """Everything that must hold before the launch; fail with a clear message if not."""

    def _stdin(self) -> bytes | None:
        """What the launched process reads on its stdin (a subclass's hook); None gives it none."""
        return None

    def _cleanup(self) -> None:  # noqa: B027 (optional hook)
        """Release what outlives the launched process; by default nothing does."""

    @property
    def fixed_port(self) -> int | None:
        """The runtime's ``port``, or None when it is ``auto`` (a free port is picked at start)."""
        return None if self.port_setting == "auto" else int(self.port_setting)

    def base(self, port: int | str) -> str:
        """Where quark-eval reaches the server: the execution's address, the runtime's port."""
        return f"http://{self.address.reach_host}:{port}"

    def endpoint(self, port: int | str) -> ServedEndpoint:
        """The server's endpoint on ``port``: its URL, the model name it answers to, and the key
        requests send. A placeholder ``port`` gives the endpoint a dry run builds against."""
        return ServedEndpoint(
            url=self.server.url(self.base(port)),
            model=self.engine.served_model_name or self.engine.model,
            source=self.engine.source,
            api_key=self.engine.api_key,
            engine=self.engine.type,
        )

    def placeholder(self) -> ServedEndpoint:
        """The endpoint before the server starts: its fixed port, or ``<auto>``."""
        return self.endpoint(self.fixed_port or "<auto>")

    def _port(self) -> int:
        """The runtime's ``port``, checked free where the server is published, or for ``auto``
        a port free there now. vLLM binds with SO_REUSEADDR, so this check does too."""
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((self.address.bind_host, self.fixed_port or 0))
            except OSError as exc:
                raise RuntimeError(
                    f"server '{self.name}': runtime.port {self.fixed_port} on {self.address.bind_host}: {exc}."
                ) from None
            return int(s.getsockname()[1])

    def _taken(self, port: int) -> bool:
        """Whether another process holds ``port`` where the server is published."""
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((self.address.bind_host, port))
            except OSError:
                return True
            return False

    def prepare(self) -> None:
        """Do what the launch needs and that can fail or take long: first reclaim what a killed
        quark-eval left running (:py:meth:`recover_orphans`), then check the machine, build the
        engine's venv, pull the image. Idempotent until :py:meth:`stop`: once it has succeeded,
        calling it again, or :py:meth:`start`, does nothing more; after :py:meth:`stop` the next call
        (a plan run again) does it all again. The run does it for every server before it starts
        the first, so a broken environment fails with the GPUs free.

        Its output goes to the server log, which it empties first (:py:meth:`start` then appends).

        Raises:
            RuntimeError: when a check fails or the environment cannot be built.
            OSError: when something it needs cannot be run or reached.
        """
        if self._prepared:
            return
        # No deadline while preparing, so that a step bounded by remaining() (a docker pull) gets
        # its own full startup_timeout; the launch sets it.
        self._deadline, self._log_fresh = None, True
        self.recover_orphans()  # before the checks and the build: an orphan still holds the GPUs
        self._prepare()
        self._prepared = True

    def start(self) -> ServedEndpoint:
        """Prepare (unless :py:meth:`prepare` already did), launch the server and block until it
        answers; stop it again on any failure, including a Ctrl-C while waiting. A
        ``port: auto`` server whose port another process took meanwhile is launched again on
        another.

        Returns:
            Where the server answers.

        Raises:
            RuntimeError: when a pre-launch check fails, the port is taken, the server exits
                before it is ready, or it does not list the model the workloads will send (the
                message names its log).
            TimeoutError: when it is not ready ``engine.startup_timeout`` seconds after its
                launch: the time to load the model and answer. Preparing the launch (building a
                venv, pulling an image) does not count, however long it takes.
        """
        self.prepare()
        self._deadline = time.monotonic() + self.engine.startup_timeout
        for attempt in range(1, self.port_attempts + 1):
            port = self._port()
            try:  # the launch too: a Ctrl-C while it writes the process's stdin must stop it
                self._launch(port)
                self._wait_ready(self.base(port))
            except _ExitedEarly:
                self.stop()
                if self.fixed_port is None and attempt < self.port_attempts and self._taken(port):
                    log.info(
                        "server '%s': port %d was taken while it started; launching it on another", self.name, port
                    )
                    continue
                raise
            except BaseException:
                self.stop()
                raise
            self._base = self.base(port)
            return self.endpoint(port)
        raise AssertionError("every attempt returns or raises")

    def _open_log(self) -> IO[bytes]:
        """The server log, to write to: emptied by the first writer of a :py:meth:`start` (the
        preparation, say an image pull, or the launch), appended to after."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "wb" if self._log_fresh else "ab"
        self._log_fresh = False
        return open(self.log_path, mode)  # noqa: SIM115 (the caller closes it)

    def _launch(self, port: int) -> None:
        """Launch the server on ``port``, its output in the log file, after anything written to it
        earlier in this :py:meth:`start` (the preparation's, an earlier attempt's)."""
        # Straight to the file, not a pipe: a large model's startup log can fill a pipe buffer
        # before anything reads it, and the server would block on its own write. Its own
        # session, so stop() takes its children down with it and a terminal Ctrl-C does not
        # hit it directly (quark-eval owns teardown).
        data = self._stdin()
        with self._open_log() as out:
            self._proc = Host.current().popen_group(
                self.command(port),
                env=self.env,
                stdin=subprocess.DEVNULL if data is None else subprocess.PIPE,
                stdout=out,
                stderr=subprocess.STDOUT,
            )
        if data is not None:
            assert self._proc.stdin is not None
            # It exited first, before reading: _wait_ready says so, with its exit code and log.
            # The pipe is buffered, so the close (its flush) can be what fails.
            with contextlib.suppress(BrokenPipeError):
                try:
                    self._proc.stdin.write(data)
                finally:
                    self._proc.stdin.close()

    def _wait_ready(self, base: str) -> None:
        proc = self._proc
        assert proc is not None, "start() launches the process before waiting for it"
        timeout = self.engine.startup_timeout
        deadline = self._deadline or time.monotonic() + timeout
        self._models_problem = None
        while True:
            code = proc.poll()
            if code is not None:
                raise _ExitedEarly(
                    f"server '{self.name}' exited with code {code} before it was ready; see {self.log_path}"
                )
            if time.monotonic() >= deadline:
                problem = (
                    f"; its {self.server.models_path} could not be read: {self._models_problem}"
                    if self._models_problem
                    else ""
                )
                raise TimeoutError(
                    f"server '{self.name}' was not ready {timeout:g}s after its launch{problem}; see {self.log_path}"
                )
            # Ours first, then the probe: the probe carries engine.api_key, which another process
            # holding the port must not get. Ours again after it, for a server that ended meanwhile.
            if (
                self._serving()
                and self.server.is_ready(base, self.engine, self._request_timeout(deadline))
                and self._serving()
                and self._lists_its_model(base, deadline)
                and self._serving()
            ):
                return
            time.sleep(min(self.server.poll_interval, max(0.0, deadline - time.monotonic())))

    @staticmethod
    def _request_timeout(deadline: float) -> float:
        """How long a readiness request may take: its usual 5 s, and never past ``deadline``, so
        the wait does not outlast ``startup_timeout`` (positive, for a request made at the edge)."""
        return min(5.0, max(0.01, deadline - time.monotonic()))

    def _lists_its_model(self, base: str, deadline: float) -> bool:
        """Whether the server that answered ``/health`` lists the name the workloads will send
        (:py:meth:`EngineServer.served_name`): False while it cannot say yet, so the wait goes on (the
        reason is kept for the timeout's message). The request never runs past ``deadline``.

        Raises:
            RuntimeError: when it lists models and the name is not one of them, or refuses the
                request (401/403): no more waiting fixes either (a wrong ``engine.served_model_name``
                would otherwise only show as an error on the first request of each workload).
        """
        path = self.server.models_path
        try:
            listed = self.server.models(base, self.engine, self._request_timeout(deadline))
        except ModelsRejected as exc:
            raise RuntimeError(
                f"server '{self.name}' is up but refused the request for its models: {exc}; check engine.api_key "
                f"(the key the server was started with, as the workloads send it) and any proxy in front of it; "
                f"see {self.log_path}"
            ) from exc
        except ModelsUnavailable as exc:
            self._models_problem = str(exc)
            return False
        wanted = self.server.served_name(self.engine)
        if wanted not in listed:
            raise RuntimeError(
                f"server '{self.name}' is up but does not serve {wanted!r}: its {path} lists "
                f"{', '.join(repr(name) for name in listed) or 'nothing'}; the workloads send {wanted!r}, from "
                f"engine.served_model_name (else engine.model); see {self.log_path}"
            )
        self._models_problem = None
        return True

    def remaining(self) -> float:
        """Seconds left of ``engine.startup_timeout`` since the launch; all of it before the launch.
        So while ``_prepare`` runs, a step it bounds by this (a docker image pull) gets a full
        ``startup_timeout`` of its own, apart from the launch's."""
        if self._deadline is None:
            return self.engine.startup_timeout
        return max(0.0, self._deadline - time.monotonic())

    def _serving(self) -> bool:
        """Whether the server that answered is the one launched, not another process that took
        its port: the launched process still runs."""
        return self._proc is not None and self._proc.poll() is None

    def _stopped(self) -> bool:
        """Whether the launched server is known to have ended while its process still runs. Never
        for a process quark-eval started itself; a runtime whose server can end before the
        process that stands for it (a container and its CLI) asks what does know."""
        return False

    def exited(self) -> str | None:
        """Whether the started server's process (for the docker runtime, its container) has ended,
        asked once, without touching the network. A server that was never started, or was stopped,
        has too. A check that cannot be made (the docker daemon does not answer) says nothing.

        Returns:
            None while it runs; else why it does not, in one line.
        """
        proc, base = self._proc, self._base
        if proc is None or base is None:
            return "it is not running (never started, or stopped)"
        code = proc.poll()
        if code is not None:
            return f"its {self._process_noun} exited with code {code}"
        if self._stopped():
            return f"its {self._process_noun} no longer runs"
        return None

    def lost(self) -> str | None:
        """Whether the started server still serves, asked once: one check of the process
        (:py:meth:`exited`), one probe of the health path (:py:meth:`EngineServer.is_ready`),
        nothing retried: the monitor calls it repeatedly. Only what is known counts against the
        server: a check that cannot be made (the docker daemon does not answer) leaves it to the
        probe.

        Returns:
            None while it serves; else why it does not, in one line: its process (for the docker
            runtime, its container) ended or no longer runs, or its health path did not answer
            within :py:attr:`lost_probe_timeout` seconds.
        """
        ended = self.exited()
        if ended is not None:
            return ended
        base = self._base
        if base is None:  # stopped while this ran
            return "it is not running (never started, or stopped)"
        if not self.server.is_ready(base, self.engine, timeout=self.lost_probe_timeout):
            return f"{self.server.probe(base, self.engine)} did not answer within {self.lost_probe_timeout:g}s"
        return None

    def run_record(self, outages: Sequence[dict[str, Any]] = ()) -> dict[str, Any]:
        """A run's record of this server (``provenance.server``): :py:meth:`provenance`, with the
        ``outages`` found while that workload ran on it, when there were any (they are that run's
        alone: each workload's record has its own)."""
        record = self.provenance()
        if outages:
            record["outages"] = list(outages)
        return record

    def loss(self, why: str) -> str:
        """The loss of this server for ``why`` (:py:meth:`lost`), in one line that names it and its log."""
        return f"server '{self.name}': {why} (log: {self.log_path})"

    def stop(self) -> None:
        """Ask the process group to stop (SIGTERM), then end it (SIGKILL); always finish by ending
        it, since children left behind keep holding GPU memory; then release what outlives the
        process. Safe to call twice, and after a start that failed part way. The group is the
        host's (``Host.stop_group``). The server is no longer prepared: a later :py:meth:`start`
        prepares it again (checks, venv, image, orphans), as a new run would."""
        self._prepared = False
        proc, self._proc, self._base = self._proc, None, None
        if proc is None:
            return
        try:
            Host.current().terminate_group(proc, term_timeout=self._term_timeout, kill_timeout=self._kill_timeout)
        finally:
            self._cleanup()

    def ran_from(self) -> RanFrom | None:
        """The interpreter the server runs in, for a runtime that launches it from one: data
        only, which :py:meth:`provenance` records the way the core records a backend's (``RanFrom``).
        None for a runtime whose server brings its own environment (an image, recorded by
        ``versions``)."""
        return None

    @property
    def needs_install(self) -> bool:
        """Whether preparing the server would install its engine into quark-eval's venv, not built yet:
        only a runtime that launches it from one can (subprocess); an image brings its own."""
        return False

    def local_image_id(self) -> str | None:
        """The id of the image this server would start from, as this machine has it now, without
        pulling it: what a rerun compares with the image a finished workload's server ran
        (design § 6.1, the image digest). None for a runtime that runs no image, and when the image
        is not on this machine."""
        return None

    def pin(self) -> Pin:
        """How this server is pinned (the ``server`` layer): by its lock when it runs from quark-eval's
        venv, ``unpinned`` from an interpreter of the user's own. A runtime that runs an image
        overrides it."""
        ran_from = self.ran_from()
        if ran_from is not None and ran_from.venv is not None:
            return Pin.lock(ran_from.venv.lock_digest)
        return Pin.unpinned("an interpreter of the user's own, not quark-eval's locked environment")

    def planned(self) -> PlannedServer:
        """How the server would start, as ``Plan.servers`` shows it; starts nothing. A ``port: auto``
        server is planned against the placeholder ``<auto>``."""
        port: int | str = self.fixed_port or "<auto>"
        return PlannedServer(
            name=self.name,
            engine_type=self.engine.type,
            runtime_kind=getattr(self.service.runtime, "kind", "?"),
            argv=tuple(self.command(port)),
            env=dict(getattr(self.service.runtime, "env", {})),
            gpus=None if self.gpus is None else tuple(self.gpus),
            gpu_env=self.gpu_env,
            probe=self.server.probe(self.base(port), self.engine),
            models_check=f"GET {self.base(port)}{self.server.models_path} must list "
            f"{self.server.served_name(self.engine)!r}",
            timeout=self.engine.startup_timeout,
            log_path=self.log_path,
            runs_from=self.describe(),
            bind_host=self.address.bind_host,
            depends_on=tuple(self.service.depends_on),
        )

    def provenance(self) -> dict[str, Any]:
        """How the server ran, for the run's result: the service, its runtime, what it ran
        (``versions``; for a server run from an interpreter, ``environment``, with what it has
        installed next to its log), its log, where it listened when that was beyond loopback, and
        with ``runtime.gpus`` set, the GPUs it selects (``gpus``), and the variables quark-eval set
        to give it those GPUs (``gpu_env``) when it set any."""
        kind = getattr(self.service.runtime, "kind", type(self).__name__)
        found = {"service": self.name, "runtime": kind, **self.versions(), "log": str(self.log_path)}
        if self.address.exposed:
            found["listens_on"] = self.address.bind_host
        if self.gpus is not None:
            found["gpus"] = list(self.gpus)
        if self.gpu_env:
            found["gpu_env"] = self.gpu_env
        ran_from = self.ran_from()
        if ran_from is not None:
            found["environment"] = ran_from.record(
                self.log_path.with_suffix(".installed.txt"), self.log_path.with_suffix(".environment.txt")
            )
        return found


@dataclass(frozen=True)
class ServerStartFailure:
    """A launched server that did not start, as :py:class:`LaunchedServers` records it when it starts
    the others anyway (``keep_going``).

    Args:
        service: The service's name under ``services``.
        reason: Why it did not start, in one line (what preparing or starting it raised).
        log: The server's log.
        provenance: How it was to run, recorded as far as it can be (a container that never
            started has no digest), with ``start_error``: what each of its workloads records.
    """

    service: str
    reason: str
    log: Path | None
    provenance: dict[str, Any] = dataclasses.field(default_factory=dict)
    dependency: str | None = None
    """The service it depends on that was not ready, when that is why; None otherwise."""

    def __str__(self) -> str:
        if self.log is None:  # a service quark-eval does not launch: nothing started, no log
            return f"service '{self.service}' is not ready: {self.reason}"
        return f"server '{self.service}' did not start: {self.reason} (log: {self.log})"

    @classmethod
    def of(cls, server: ServerRuntime, exc: BaseException) -> ServerStartFailure:
        """What ``server`` failing to prepare or start with ``exc`` leaves: the reason (without the
        pointer to the log the message may end with, which the failure names itself) and how it
        was to run. The record is taken as far as it goes: one that fails to be taken is noted in
        it, never raised, so it cannot hide why the server did not start."""
        reason = _named(server.name, exc).removesuffix(f"; see {server.log_path}")
        try:
            provenance = server.provenance()
        except Exception as record_exc:  # noqa: BLE001 - recorded below, with why the server did not start
            provenance = {"service": server.name, "log": str(server.log_path), "record_error": str(record_exc)}
        return cls(server.name, reason, server.log_path, {**provenance, "start_error": reason})

    @classmethod
    def of_check(cls, check: ServiceCheck, exc: BaseException) -> ServerStartFailure:
        """What ``check``, a service quark-eval does not launch, not being ready leaves."""
        reason = str(exc)
        return cls(check.name, reason, None, {**check.provenance(), "start_error": reason})

    def waited_for(self, dependency: str) -> ServerStartFailure:
        """This failure, as caused by ``dependency`` not being ready."""
        return dataclasses.replace(self, dependency=dependency)


class ServiceCheck:
    """A service in a run's ``depends_on`` graph that quark-eval does not launch: an ``api`` service
    (someone else runs it) or an in-process model. It is ready once every service it depends on
    is; an ``api`` service that another service depends on must also answer its health path, which
    is checked once, never waited for: quark-eval does not own its lifecycle.

    Args:
        name: The service's name under ``services``.
        service: The service.
        checked: Whether its own readiness is checked: an ``api`` service another one depends on.
    """

    probe_timeout: ClassVar[float] = 10.0
    """Seconds the one health check may take."""

    def __init__(self, name: str, service: ServiceConfig, *, checked: bool) -> None:
        self.name = name
        self.service = service
        self.checked = checked and isinstance(service.engine, ApiEngine)
        self.ready_at: str | None = None
        """When the health check passed (UTC, ISO 8601); None until it has."""

    @property
    def health_url(self) -> str | None:
        """The URL checked: ``engine.health_path`` on the endpoint's host, else the models route
        under its API root (``/v1/models`` for ``http://host:8021/v1/completions``); None for a
        service that is not checked."""
        endpoint = self.service.endpoint
        if not self.checked or not isinstance(endpoint, ServedEndpoint):
            return None
        root = urlsplit(endpoint.base)
        engine = self.service.engine
        path = (engine.health_path if isinstance(engine, ApiEngine) else None) or f"{root.path.rstrip('/')}/models"
        return f"{root.scheme}://{root.netloc}{path}"

    def check(self) -> None:
        """Check, once, that the service answers 200 on :py:attr:`health_url`, sending
        ``engine.api_key`` as a bearer token as the workloads do. Nothing for a service that is not
        checked.

        Raises:
            RuntimeError: when it does not, saying what it answered and how to point the check
                elsewhere.
        """
        url = self.health_url
        if url is None:
            return
        key = self.service.api_key
        request = urllib.request.Request(url, headers={"Authorization": f"Bearer {key}"} if key else {})
        fix = "set engine.health_path to a path that answers 200 when it is ready"
        try:
            with urllib.request.urlopen(request, timeout=self.probe_timeout) as resp:
                status = resp.status
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"GET {url} answered {exc.code}; {fix}") from None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as exc:
            reason = getattr(exc, "reason", exc)
            if isinstance(reason, TimeoutError):
                raise RuntimeError(f"GET {url} did not answer within {self.probe_timeout:g}s") from None
            raise RuntimeError(f"GET {url} did not answer: {reason}") from None
        if status != 200:
            raise RuntimeError(f"GET {url} answered {status}; {fix}")
        self.ready_at = datetime.now(UTC).isoformat(timespec="seconds")

    def provenance(self) -> dict[str, Any]:
        """What a run that depended on this service records of it: its name and engine, and for
        an ``api`` service its URL, model id, the URL checked and when it answered."""
        found: dict[str, Any] = {"service": self.name, "engine": self.service.engine.type}
        if isinstance(self.service.engine, ApiEngine):
            found["url"] = self.service.engine.url
            if self.service.engine.id is not None:
                found["id"] = self.service.engine.id
        if self.health_url is not None:
            found["health"] = self.health_url
        if self.ready_at is not None:
            found["ready_at"] = self.ready_at
        return found


class LaunchedServers:
    """The servers a run launches: one per launched service a workload uses or reaches along
    ``depends_on``, in a topological order of that graph (without ``depends_on``, the order of
    first use). Planning creates them, which starts nothing; used as a context manager, they
    start on entry, one at a time in that order, giving each service's live endpoint, and stop on
    exit in the reverse order, however the run ends.

    Args:
        servers: Each launched service's server runtime, by service name, in topological order.
        keep_going: When a server cannot be prepared or does not start, record it in
            :py:attr:`failures` and prepare and start the others, leaving it out of the endpoints,
            instead of stopping them all and raising ``ServerStartError``. A run does, so the
            workloads on the other servers still run. A Ctrl-C or SIGTERM stops everything either way.
    """

    # The process's one conversion of the host's stop signals (:py:meth:`_unwinding_on_stop_signals`),
    # with a depth, so nested holders (the run, then its servers) install it once and the outermost
    # restores the handlers that were there before. Main thread only: it alone may set handlers.
    _stop_depth: ClassVar[int] = 0
    _stop_previous: ClassVar[dict[int, Any]] = {}  # each converted signal's handler before ours

    def __init__(
        self,
        servers: dict[str, ServerRuntime],
        *,
        keep_going: bool = False,
        checks: dict[str, ServiceCheck] | None = None,
        dependency_only: Iterable[str] = (),
    ) -> None:
        self.servers = servers
        self.keep_going = keep_going
        self.checks: dict[str, ServiceCheck] = dict(checks or {})
        """The services of the ``depends_on`` graph quark-eval does not launch, by service name."""
        self.dependency_only = frozenset(dependency_only) & set(servers)
        """The launched services no workload uses: there only because another depends on them."""
        nodes = {name: server.service for name, server in servers.items()}
        nodes.update({name: check.service for name, check in self.checks.items()})
        self._graph = ServiceGraph({name: [d for d in svc.depends_on if d in nodes] for name, svc in nodes.items()})
        self.order = self._graph.order(nodes)
        """Every service here, launched or checked, in the order they are started or checked."""
        self.failures: dict[str, ServerStartFailure] = {}
        """The servers that could not be prepared or did not start, by service name (``keep_going``)."""
        self._started: list[ServerRuntime] = []
        self._unwinding = False  # whether this one holds a level of the stop-signal conversion

    @classmethod
    def for_request(
        cls,
        request: EvalRequest,
        log_dir: Path,
        client_networks: Mapping[str, Sequence[ClientNetwork]] | None = None,
        *,
        keep_going: bool = False,
    ) -> LaunchedServers:
        """The servers ``request``'s workloads use and the ones those reach along ``depends_on``,
        in topological order, each logging under ``log_dir``.

        Args:
            request: The request.
            log_dir: Where each server's output goes.
            client_networks: The networks the clients of each service run in, by service name
                (what the backends of the workloads using it declare); a service with none is
                reached by the broker's own process only.
            keep_going: As the class says.

        Raises:
            NotImplementedError: when quark-eval cannot launch a service's engine or runtime.
            ValueError: when a service's ``engine.args`` sets a flag quark-eval generates, or the
                request sets ``containers.labels`` and a service's runtime creates containers
                without them.
        """
        used = [name for wl in request.workloads if (name := request.service_name_for(wl)) is not None]
        graph = ServiceGraph.of(request.services)
        needed = graph.needed(used)
        servers: dict[str, ServerRuntime] = {}
        checks: dict[str, ServiceCheck] = {}
        for name in graph.order(used):
            svc = request.services[name]
            if not svc.managed:  # in the graph only when an edge touches it
                if svc.depends_on or name in needed:
                    checks[name] = ServiceCheck(name, svc, checked=name in needed)
                continue
            runtime = ServiceRuntime.for_service(
                name,
                svc,
                log_dir,
                containers=request.containers,
                client_networks=(client_networks or {}).get(name, ()),
            )
            if not isinstance(runtime, ServerRuntime):
                raise NotImplementedError(f"service {name!r}: {type(runtime).__name__} does not launch a server.")
            if runtime.containers.labels and runtime.creates_containers and not runtime.honors_container_labels:
                raise ValueError(
                    f"service {name!r}: runtime.kind {runtime.host_support_name!r} creates containers without "
                    "containers.labels, so they would not carry the labels this run sets; remove containers.labels."
                )
            servers[name] = runtime
        return cls(servers, keep_going=keep_going, checks=checks, dependency_only=set(servers) - set(used))

    def __bool__(self) -> bool:
        return bool(self.servers or self.checks)

    def only(self, names: Iterable[str | None]) -> LaunchedServers:
        """The servers and checks of the services ``names`` and of the ones those reach along
        ``depends_on``, for a run that does not need the others.

        Args:
            names: The services the run uses, in any order and with repeats; ``None`` (a workload
                with no service) is allowed.

        Returns:
            A new :py:class:`LaunchedServers` over the same runtime objects, in the original order;
            ``None`` and names that are not among the servers are ignored. This one is not changed.
        """
        wanted = set(self._graph.order(name for name in names if name in self.order))
        return LaunchedServers(
            {name: server for name, server in self.servers.items() if name in wanted},
            keep_going=self.keep_going,
            checks={name: check for name, check in self.checks.items() if name in wanted},
            dependency_only=self.dependency_only,
        )

    def prepare(self) -> None:
        """Prepare every server (:py:meth:`ServerRuntime.prepare`), in order, starting none: a
        venv that cannot be built or an image that cannot be pulled then stops the run before any
        server loads weights.

        With ``keep_going``, a server that cannot be prepared is recorded in :py:attr:`failures`
        and the others are prepared; it is not started, and neither is a server that
        ``depends_on`` it, which is recorded as not started too, naming it.

        Raises:
            ServerStartError: when a server cannot be prepared, without ``keep_going``; the message
                starts with ``server '<name>':``.
        """
        self.failures = {}
        for name, server in self.servers.items():
            if self._dependency_failed(name):
                continue
            log.info("preparing server '%s' (log: %s)", name, server.log_path)
            try:
                server.prepare()
            except (RuntimeError, OSError) as exc:
                if not self.keep_going:
                    raise ServerStartError(_named(name, exc)) from exc
                self._failed(server, exc)

    def local_image_ids(self) -> dict[str, str]:
        """Each server's :py:meth:`ServerRuntime.local_image_id`, by service name, for the servers
        that have one on this machine."""
        found = {name: server.local_image_id() for name, server in self.servers.items()}
        return {name: image for name, image in found.items() if image is not None}

    def placeholders(self) -> dict[str, Endpoint]:
        """Each server's endpoint before it starts: a fixed port, or ``<auto>``."""
        return {name: server.placeholder() for name, server in self.servers.items()}

    def get(self, name: str | None) -> ServerRuntime | None:
        """The server quark-eval launches for a service.

        Args:
            name: The service's name; None for a workload that names none.

        Returns:
            Its server, or None when quark-eval launches none for it.
        """
        return self.servers.get(name or "")

    def provenance(self, name: str | None) -> dict[str, Any] | None:
        """How service ``name``'s server ran, or None when quark-eval launched none for it; for one
        that did not start, how it was to run and why it did not (``start_error``)."""
        if name in self.failures:
            return self.failures[name].provenance
        server = self.get(name)
        return server.provenance() if server is not None else None

    def depends_on(self, name: str | None) -> dict[str, dict[str, Any]]:
        """What a run on service ``name`` records of the services it depends on, directly or
        through another (``provenance.depends_on``), by name: a launched server's record
        (:py:meth:`ServerRuntime.provenance`), a checked service's (:py:meth:`ServiceCheck.provenance`),
        or, for one that was not ready, how it was to run and why it was not (``start_error``).
        Empty when it depends on nothing."""
        if name is None or name not in self.order:
            return {}
        found: dict[str, dict[str, Any]] = {}
        for needed in self._graph.needs(name):
            if needed in self.failures:
                found[needed] = self.failures[needed].provenance
            elif needed in self.servers:
                found[needed] = self.servers[needed].provenance()
            elif needed in self.checks:
                found[needed] = self.checks[needed].provenance()
        return found

    def depends_on_servers(self, name: str | None) -> list[ServerRuntime]:
        """The launched servers service ``name`` depends on, directly or through another, in the
        order they start."""
        if name is None or name not in self.order:
            return []
        return [self.servers[needed] for needed in self._graph.needs(name) if needed in self.servers]

    def pin(self, name: str | None) -> Pin | None:
        """How service ``name``'s server is pinned (:py:meth:`ServerRuntime.pin`), or None when
        quark-eval launched none for it."""
        server = self.servers.get(name or "")
        return server.pin() if server is not None else None

    def check_static(self) -> list[QuarkEvalWarning]:
        """What each server's :py:meth:`ServerRuntime.check_static` and
        :py:meth:`ServerRuntime.exposure_warnings` say, and each server that ignores an engine
        interpreter variable another server of the run uses (:py:meth:`check_interpreter_overrides`);
        the first error wins."""
        found = [
            warning
            for server in self.servers.values()
            for warning in (*server.check_static(), *server.exposure_warnings())
        ]
        for server, (var, why), users in self._ignored_overrides():
            if users:
                found.append(
                    ServerWarning(
                        f"server '{server.name}': {var} does not apply to it: {why}. It applies to "
                        f"{', '.join(repr(user) for user in users)} (runtime.kind: subprocess), run as a process here."
                    )
                )
        return found

    def check_interpreter_overrides(self) -> None:
        """Refuse an engine's ``QUARK_EVAL_<ENGINE>_PYTHON`` that no server of the run uses: every
        server of that engine runs from an image (:py:meth:`ServerRuntime.ignored_override`), so it
        would change nothing. When another server of that engine runs from it, the variable has an
        effect, and the servers that ignore it are warned about instead (:py:meth:`check_static`).

        Raises:
            ValueError: naming the server, the variable and what to do.
        """
        for server, (var, why), users in self._ignored_overrides():
            if not users:
                raise ValueError(
                    f"server '{server.name}': {var} is set, but {why}: {var} applies to runtime.kind: "
                    "subprocess only. Unset it."
                )

    def _ignored_overrides(self) -> list[tuple[ServerRuntime, tuple[str, str], list[str]]]:
        """Each server that ignores its engine's interpreter variable, set for this run, with the
        names of the servers of that engine that run from it."""
        found = []
        for server in self.servers.values():
            ignored = server.ignored_override()
            if ignored is None:
                continue
            users = [
                other.name
                for other in self.servers.values()
                if other.engine.type == server.engine.type and other.ignored_override() is None
            ]
            found.append((server, ignored, users))
        return found

    def needs_install(self) -> list[str]:
        """The engines (``engine.type``) whose venv preparing these servers would install, in order."""
        return list(dict.fromkeys(server.engine.type for server in self.servers.values() if server.needs_install))

    def unmanaged_interpreters(self) -> dict[str, str]:
        """The interpreters of the user's own that replace a server's managed environment, by
        ``engine.type``: what the run's snapshot records, as it does a backend's."""
        found = {}
        for server in self.servers.values():
            ran_from = server.ran_from()
            if ran_from is not None and ran_from.venv is None:
                found[server.engine.type] = str(ran_from.python)
        return found

    def planned(self) -> PlannedServers:
        """How each server would start, now: the frozen ``Plan.servers``; starts nothing."""
        return PlannedServers(
            dataclasses.replace(server.planned(), dependency_only=name in self.dependency_only)
            for name, server in self.servers.items()
        )

    def commands(self) -> str:
        """How each server would be launched, as the dry-run text shows it: the servers in
        topological order, which a first line states when there is more than one."""
        return self.planned().commands()

    def __enter__(self) -> dict[str, Endpoint]:
        endpoints: dict[str, Endpoint] = {}
        self._catch_stop_signals()
        try:
            for name in self.order:
                if name in self.checks:
                    self._check(self.checks[name])
                    continue
                server = self.servers[name]
                if name in self.failures:  # could not be prepared: not started
                    continue
                if self._dependency_failed(name):  # a service it depends on is not ready: not started
                    continue
                self._started.append(server)  # before start(): one interrupted mid-startup is stopped too
                only = " (dependency only: no workload uses it)" if name in self.dependency_only else ""
                log.info("starting server '%s'%s (log: %s)", name, only, server.log_path)
                try:
                    endpoints[name] = server.start()
                except (RuntimeError, OSError) as exc:  # TimeoutError is an OSError
                    if not self.keep_going:
                        raise ServerStartError(_named(name, exc)) from exc
                    self._failed(server, exc)
                    continue
                log.info("server '%s' is ready at %s", name, endpoints[name].where())
        except BaseException:
            self.stop()
            raise
        return endpoints

    def _check(self, check: ServiceCheck) -> None:
        """Make sure ``check``, a service quark-eval does not launch, is ready: every service it
        depends on is, and, when another service depends on it, it answers its health path (checked
        once). With ``keep_going`` one that is not is recorded in :py:attr:`failures`.

        Raises:
            ServerStartError: when it is not ready, without ``keep_going``.
        """
        if self._dependency_failed(check.name):
            return
        try:
            check.check()
        except RuntimeError as exc:
            if not self.keep_going:
                raise ServerStartError(f"service '{check.name}' is not ready: {exc}") from exc
            self.failures[check.name] = failure = ServerStartFailure.of_check(check, exc)
            log.warning("%s; the services and workloads that depend on it fail, the others still run", failure)
            return
        if check.checked:
            log.info("service '%s' is ready (%s)", check.name, check.health_url)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def _dependency_failed(self, name: str) -> bool:
        """With ``keep_going``, whether a service ``name`` ``depends_on`` is not ready (a server
        that could not be prepared or did not start, a service that failed its check); if so
        ``name`` is recorded in :py:attr:`failures` as not started, naming it. The services are in
        topological order, so its dependencies were tried before it."""
        node = self.servers.get(name) or self.checks[name]
        failed = [needed for needed in node.service.depends_on if needed in self.failures]
        if not failed:
            return False
        why = self.failures[failed[0]].reason
        exc = ServerStartError(f"its dependency, service '{failed[0]}', is not ready: {why}")
        if isinstance(node, ServiceCheck):
            failure = ServerStartFailure.of_check(node, exc).waited_for(failed[0])
        else:
            failure = ServerStartFailure.of(node, exc).waited_for(failed[0])
        self.failures[name] = failure
        log.warning("%s; its workloads fail, the others still run", failure)
        return True

    def _failed(self, server: ServerRuntime, exc: BaseException) -> None:
        """Record ``server``, which could not be prepared or did not start, and go on (``keep_going``)."""
        self.failures[server.name] = failure = ServerStartFailure.of(server, exc)
        log.warning("%s; its workloads fail, the others still run", failure)

    def stop(self) -> None:
        """Stop every started server, the last started first; one that fails to stop never keeps
        the others up. A Ctrl-C, SIGTERM or SIGHUP while stopping is raised once all of them are down,
        and so are the ``ServerWarning``s of those that failed to (an error under ``-W error``)."""
        interrupted: BaseException | None = None
        failed: list[str] = []
        try:
            while self._started:
                server = self._started.pop()
                try:
                    server.stop()
                except (KeyboardInterrupt, SystemExit) as exc:  # finish first: the rest still hold GPUs
                    interrupted = interrupted or exc
                except Exception as exc:  # keep going: the rest still hold GPUs
                    failed.append(f"stopping server '{server.name}' failed: {exc}")
        finally:
            self._restore_stop_signals()
        if interrupted is not None:
            raise interrupted
        for message in failed:
            warnings.warn(ServerWarning(message), stacklevel=2)

    @classmethod
    @contextlib.contextmanager
    def _unwinding_on_stop_signals(cls) -> Iterator[None]:
        """While inside, each of the host's stop signals (``Host.stop_signals``: SIGTERM, and on
        POSIX SIGHUP from a closed terminal or a dropped SSH session) unwinds the run like a Ctrl-C,
        as ``SystemExit(128 + signum)`` (143, 129): by default Python dies on them at once, and what
        it started in another session (a venv build, an image pull, the docker CLI, the container the
        daemon owns) would outlive it, still writing into the venv cache or holding the GPUs. The run
        enters it before it prepares anything, whenever it launches servers; entering the servers
        nests inside it. Re-entrant: the handlers before the outermost entry are restored when that
        one exits. Only in the main thread, which alone may set handlers, and not for a signal that
        is ignored (``nohup`` ignores SIGHUP: the run goes on). Private: termination handling per OS
        belongs to ``Host`` (broker design, section 6.2)."""
        cls._enter_stop_signals()
        try:
            yield
        finally:
            cls._exit_stop_signals()

    def _catch_stop_signals(self) -> None:
        """Hold a level of :py:meth:`_unwinding_on_stop_signals` while the servers are up."""
        if not self._unwinding:
            self._enter_stop_signals()
            self._unwinding = True

    def _restore_stop_signals(self) -> None:
        if self._unwinding:
            self._unwinding = False
            self._exit_stop_signals()

    @staticmethod  # the state is LaunchedServers', never a subclass's copy
    def _enter_stop_signals() -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        if LaunchedServers._stop_depth == 0:
            for signum in Host.current().stop_signals:
                previous = signal.getsignal(signum)
                if previous is not signal.SIG_IGN:
                    LaunchedServers._stop_previous[signum] = previous
                    signal.signal(signum, _terminated)
        LaunchedServers._stop_depth += 1

    @staticmethod
    def _exit_stop_signals() -> None:
        if threading.current_thread() is not threading.main_thread() or LaunchedServers._stop_depth == 0:
            return
        LaunchedServers._stop_depth -= 1
        if LaunchedServers._stop_depth == 0:
            while LaunchedServers._stop_previous:
                signum, previous = LaunchedServers._stop_previous.popitem()
                signal.signal(signum, previous)


def _terminated(signum: int, frame: Any) -> None:
    raise SystemExit(128 + signum)


def _named(name: str, exc: BaseException) -> str:
    """``exc``'s message, starting with ``server '<name>':`` unless it already says so."""
    message = str(exc)
    prefix = f"server '{name}'"
    return message if message.startswith(prefix) else f"{prefix}: {message}"


# The built-in engines and server runtimes register on import. Last, since they subclass the
# classes above.
from . import docker_runtime as _docker_runtime  # noqa: E402,F401
from . import subprocess_runtime as _subprocess_runtime  # noqa: E402,F401
from .engines import sglang as _sglang  # noqa: E402,F401
from .engines import vllm as _vllm  # noqa: E402,F401
