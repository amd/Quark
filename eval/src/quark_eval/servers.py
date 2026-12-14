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
import http.client
import json
import logging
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
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, ClassVar, TypeAlias

from .config import ServedEngine, ServedRuntimeSpec, runtimes
from .endpoint import HostNetwork, ServedEndpoint
from .envs import Accelerator
from .errors import QuarkEvalWarning, ServerStartError, ServerWarning
from .host import Host
from .orphans import Orphan, Reclaim
from .overrides import Secrets
from .pins import Pin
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


class EngineServer(ABC):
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

    def __init__(
        self,
        name: str,
        svc: ServiceConfig,
        log_dir: Path,
        *,
        server: EngineServer | None = None,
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
        self._check_env_set_once()
        self.log_path = log_dir / f"server-{name}.log"
        self._term_timeout = term_timeout
        self._kill_timeout = kill_timeout
        self._proc: subprocess.Popen[bytes] | None = None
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

    def layered_env(self, base: dict[str, str]) -> dict[str, str]:
        """The server's environment, in one order for every runtime: ``base`` (what the runtime
        itself provides), then the engine's settings (:py:meth:`EngineServer.env`, e.g. its key), then
        ``runtime.env``. The last two never name the same variable (``_check_env_set_once``)."""
        return {**base, **self.server.env(self.engine), **self.runtime_env}

    def _check_env_set_once(self) -> None:
        """A variable the engine sets from one of its settings (:py:attr:`EngineServer.api_key_env`
        from ``engine.api_key``) may not be set again in ``runtime.env``: one would silently replace
        the other, and the workloads and the readiness probe use the engine's value.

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

    def check_static(self) -> list[QuarkEvalWarning]:
        """What a real run would reject, as far as it can be told without starting anything, so a
        dry run says it too: raises for an error a real run gives (an interpreter override that
        cannot serve), and returns what the plan warns about (a machine that cannot run the
        server, an environment outside the pinned one). By default there is nothing to say."""
        return []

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
        for orphan in self.orphans():
            try:  # one that cannot be checked or reclaimed must not stop the others, or this start
                if not orphan.abandoned():
                    continue
                result = orphan.reclaim()
                if result.forget:
                    orphan.forget()  # before the warning: under -W error it raises, and the leftover must not stay
            except Exception as exc:
                result = Reclaim(f"could not check or stop {orphan.describe()}: {exc!r}; it was left as it was.")
            warnings.warn(ServerWarning(result.message), stacklevel=2)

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
            self._proc = subprocess.Popen(
                self.command(port),
                env=self.env,
                stdin=subprocess.DEVNULL if data is None else subprocess.PIPE,
                stdout=out,
                stderr=subprocess.STDOUT,
                **Host.current().group_popen_kwargs(),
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

    def stop(self) -> None:
        """Ask the process group to stop (SIGTERM), then end it (SIGKILL); always finish by ending
        it, since children left behind keep holding GPU memory; then release what outlives the
        process. Safe to call twice, and after a start that failed part way. The group is the
        host's (``Host.stop_group``). The server is no longer prepared: a later :py:meth:`start`
        prepares it again (checks, venv, image, orphans), as a new run would."""
        self._prepared = False
        proc, self._proc = self._proc, None
        if proc is None:
            return
        host = Host.current()
        try:
            for force, wait in ((False, self._term_timeout), (True, self._kill_timeout)):
                host.stop_group(proc, force=force)
                try:
                    proc.wait(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            # Even when a wait was interrupted (Ctrl-C): this was the last reference to the group.
            try:
                host.stop_group(proc, force=True)
            finally:
                self._cleanup()

    def ran_from(self) -> RanFrom | None:
        """The interpreter the server runs in, for a runtime that launches it from one: data
        only, which :py:meth:`provenance` records the way the core records a backend's (``RanFrom``).
        None for a runtime whose server brings its own environment (an image, recorded by
        ``versions``)."""
        return None

    def pin(self) -> Pin:
        """How this server is pinned (the ``server`` layer): by its lock when it runs from quark-eval's
        venv, ``unpinned`` from an interpreter of the user's own. A runtime that runs an image
        overrides it."""
        ran_from = self.ran_from()
        if ran_from is not None and ran_from.venv is not None:
            return Pin.lock(ran_from.venv.lock_digest)
        return Pin.unpinned("an interpreter of the user's own, not quark-eval's locked environment")

    def provenance(self) -> dict[str, Any]:
        """How the server ran, for the run's result: the service, its runtime, what it ran
        (``versions``; for a server run from an interpreter, ``environment``, with what it has
        installed next to its log), its log, and where it listened when that was beyond loopback."""
        kind = getattr(self.service.runtime, "kind", type(self).__name__)
        found = {"service": self.name, "runtime": kind, **self.versions(), "log": str(self.log_path)}
        if self.address.exposed:
            found["listens_on"] = self.address.bind_host
        ran_from = self.ran_from()
        if ran_from is not None:
            found["environment"] = ran_from.record(
                self.log_path.with_suffix(".installed.txt"), self.log_path.with_suffix(".environment.txt")
            )
        return found


class LaunchedServers:
    """The servers a run launches: one per launched service a workload uses, in order of first
    use (a service no workload uses is never launched). Planning creates them, which starts
    nothing; used as a context manager, they start on entry, giving each service's live
    endpoint, and stop on exit, however the run ends.

    Args:
        servers: Each launched service's server runtime, by service name.
    """

    # The process's one SIGTERM conversion (:py:meth:`_unwinding_on_sigterm`), with a depth, so nested
    # holders (the run, then its servers) install it once and the outermost restores the handler
    # that was there before. Main thread only: it alone may set handlers.
    _sigterm_depth: ClassVar[int] = 0
    _sigterm_previous: ClassVar[Any] = None
    _sigterm_installed: ClassVar[bool] = False

    def __init__(self, servers: dict[str, ServerRuntime]) -> None:
        self.servers = servers
        self._started: list[ServerRuntime] = []
        self._unwinding = False  # whether this one holds a level of the SIGTERM conversion

    @classmethod
    def for_request(
        cls,
        request: EvalRequest,
        log_dir: Path,
        client_networks: Mapping[str, Sequence[ClientNetwork]] | None = None,
    ) -> LaunchedServers:
        """The servers ``request``'s workloads use, each logging under ``log_dir``.

        Args:
            request: The request.
            log_dir: Where each server's output goes.
            client_networks: The networks the clients of each service run in, by service name
                (what the backends of the workloads using it declare); a service with none is
                reached by the broker's own process only.

        Raises:
            NotImplementedError: when quark-eval cannot launch a service's engine or runtime.
            ValueError: when a service's ``engine.args`` sets a flag quark-eval generates.
        """
        servers: dict[str, ServerRuntime] = {}
        for wl in request.workloads:
            name, svc = request.service_name_for(wl), request.service_for(wl)
            if name is None or svc is None or not svc.managed or name in servers:
                continue
            runtime = ServiceRuntime.for_service(
                name, svc, log_dir, client_networks=(client_networks or {}).get(name, ())
            )
            if not isinstance(runtime, ServerRuntime):
                raise NotImplementedError(f"service {name!r}: {type(runtime).__name__} does not launch a server.")
            servers[name] = runtime
        return cls(servers)

    def __bool__(self) -> bool:
        return bool(self.servers)

    def only(self, names: Iterable[str | None]) -> LaunchedServers:
        """The servers of the services ``names``, for a run that does not need the others.

        Args:
            names: The services the run uses, in any order and with repeats; ``None`` (a workload
                with no service) is allowed.

        Returns:
            A new :py:class:`LaunchedServers` over the same runtime objects, in the original order;
            ``None`` and names that are not among the servers are ignored. This one is not changed.
        """
        wanted = set(names)
        return LaunchedServers({name: server for name, server in self.servers.items() if name in wanted})

    def prepare(self) -> None:
        """Prepare every server (:py:meth:`ServerRuntime.prepare`), in order, starting none: a
        venv that cannot be built or an image that cannot be pulled then stops the run before any
        server loads weights.

        Nothing is started, so a failure leaves no ``quark_eval_result.yaml``: the run stops with
        no workload run (the snapshot and the server log, with what the preparation printed, stay).

        Raises:
            ServerStartError: when a server cannot be prepared; the message starts with
                ``server '<name>':``.
        """
        for name, server in self.servers.items():
            log.info("preparing server '%s' (log: %s)", name, server.log_path)
            try:
                server.prepare()
            except (RuntimeError, OSError) as exc:
                raise ServerStartError(_named(name, exc)) from exc

    def placeholders(self) -> dict[str, Endpoint]:
        """Each server's endpoint before it starts: a fixed port, or ``<auto>``."""
        return {name: server.placeholder() for name, server in self.servers.items()}

    def provenance(self, name: str | None) -> dict[str, Any] | None:
        """How service ``name``'s server ran, or None when quark-eval launched none for it."""
        server = self.servers.get(name or "")
        return server.provenance() if server is not None else None

    def pin(self, name: str | None) -> Pin | None:
        """How service ``name``'s server is pinned (:py:meth:`ServerRuntime.pin`), or None when
        quark-eval launched none for it."""
        server = self.servers.get(name or "")
        return server.pin() if server is not None else None

    def check_static(self) -> list[QuarkEvalWarning]:
        """What each server's :py:meth:`ServerRuntime.check_static` and
        :py:meth:`ServerRuntime.exposure_warnings` say; the first error wins."""
        return [
            warning
            for server in self.servers.values()
            for warning in (*server.check_static(), *server.exposure_warnings())
        ]

    def unmanaged_interpreters(self) -> dict[str, str]:
        """The interpreters of the user's own that replace a server's managed environment, by
        ``engine.type``: what the run's snapshot records, as it does a backend's."""
        found = {}
        for server in self.servers.values():
            ran_from = server.ran_from()
            if ran_from is not None and ran_from.venv is None:
                found[server.engine.type] = str(ran_from.python)
        return found

    def commands(self) -> str:
        """How each server would be launched, as the dry-run text shows it."""
        lines = []
        for name, server in self.servers.items():
            port: int | str = server.fixed_port or "<auto>"
            runtime = getattr(server.service.runtime, "kind", "?")
            lines.append(f"\n── dry-run: server '{name}' (engine.type={server.engine.type}, runtime.kind={runtime}) ──")
            env = getattr(server.service.runtime, "env", {})
            if env:
                lines.append(f"  env: {' '.join(f'{k}={_mask(k, v)}' for k, v in env.items())}")
            lines += [f"  {key}: {value}" for key, value in server.describe().items()]
            lines.append(f"  start: {' '.join(server.command(port))}")
            probe = server.server.probe(server.base(port), server.engine)
            lines.append(f"  ready: {probe} (timeout {server.engine.startup_timeout:g}s after the launch)")
            lines.append(
                f"  then: GET {server.base(port)}{server.server.models_path} must list "
                f"{server.server.served_name(server.engine)!r}"
            )
            lines.append(f"  log: {server.log_path}")
        return "\n".join(lines)

    def __enter__(self) -> dict[str, Endpoint]:
        endpoints: dict[str, Endpoint] = {}
        self._catch_sigterm()
        try:
            for name, server in self.servers.items():
                self._started.append(server)  # before start(): one interrupted mid-startup is stopped too
                log.info("starting server '%s' (log: %s)", name, server.log_path)
                try:
                    endpoints[name] = server.start()
                except (RuntimeError, OSError) as exc:  # TimeoutError is an OSError
                    raise ServerStartError(_named(name, exc)) from exc
                log.info("server '%s' is ready at %s", name, endpoints[name].where())
        except BaseException:
            self.stop()
            raise
        return endpoints

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()

    def stop(self) -> None:
        """Stop every started server, the last started first; one that fails to stop never keeps
        the others up. A Ctrl-C or SIGTERM while stopping is raised once all of them are down,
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
            self._restore_sigterm()
        if interrupted is not None:
            raise interrupted
        for message in failed:
            warnings.warn(ServerWarning(message), stacklevel=2)

    @classmethod
    @contextlib.contextmanager
    def _unwinding_on_sigterm(cls) -> Iterator[None]:
        """While inside, a SIGTERM to quark-eval unwinds the run like a Ctrl-C, as
        ``SystemExit(143)``: by default Python dies on it at once, and what it started in another
        session (a venv build, an image pull, the docker CLI, the container the daemon owns) would
        outlive it, still writing into the venv cache or holding the GPUs. The run enters it before
        it prepares anything, whenever it launches servers; entering the servers nests inside it.
        Re-entrant: the handler before the outermost entry is restored when that one exits. Only in
        the main thread, which alone may set handlers, and not when SIGTERM is ignored. Private:
        termination handling per OS belongs to ``Host`` (broker design, section 6.2)."""
        cls._enter_sigterm()
        try:
            yield
        finally:
            cls._exit_sigterm()

    def _catch_sigterm(self) -> None:
        """Hold a level of :py:meth:`_unwinding_on_sigterm` while the servers are up."""
        if not self._unwinding:
            self._enter_sigterm()
            self._unwinding = True

    def _restore_sigterm(self) -> None:
        if self._unwinding:
            self._unwinding = False
            self._exit_sigterm()

    @staticmethod  # the state is LaunchedServers', never a subclass's copy
    def _enter_sigterm() -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        if LaunchedServers._sigterm_depth == 0:
            previous = signal.getsignal(signal.SIGTERM)
            LaunchedServers._sigterm_installed = previous is not signal.SIG_IGN
            if LaunchedServers._sigterm_installed:
                LaunchedServers._sigterm_previous = previous
                signal.signal(signal.SIGTERM, _terminated)
        LaunchedServers._sigterm_depth += 1

    @staticmethod
    def _exit_sigterm() -> None:
        if threading.current_thread() is not threading.main_thread() or LaunchedServers._sigterm_depth == 0:
            return
        LaunchedServers._sigterm_depth -= 1
        if LaunchedServers._sigterm_depth == 0 and LaunchedServers._sigterm_installed:
            signal.signal(signal.SIGTERM, LaunchedServers._sigterm_previous)
            LaunchedServers._sigterm_previous, LaunchedServers._sigterm_installed = None, False


def _terminated(signum: int, frame: Any) -> None:
    raise SystemExit(128 + signum)


def _named(name: str, exc: BaseException) -> str:
    """``exc``'s message, starting with ``server '<name>':`` unless it already says so."""
    message = str(exc)
    prefix = f"server '{name}'"
    return message if message.startswith(prefix) else f"{prefix}: {message}"


def _mask(key: str, value: str) -> str:
    return "***" if Secrets.env_name(key) else value


# The built-in engines and server runtimes register on import. Last, since they subclass the
# classes above.
from . import docker_runtime as _docker_runtime  # noqa: E402,F401
from . import subprocess_runtime as _subprocess_runtime  # noqa: E402,F401
from .engines import sglang as _sglang  # noqa: E402,F401
from .engines import vllm as _vllm  # noqa: E402,F401
