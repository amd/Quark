# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Where a backend reaches a workload's model.

A service in the config says which model runs and how quark-eval provides it. An ``Endpoint``
says where a backend reaches that model once it is provided: the base URL of a served model, or
the model a backend loads in its own process. ``EvalRequest.endpoint_for`` resolves it. A service
quark-eval launches gets its endpoint from its runtime once the server is up
(``EvalRequest.with_endpoints``); the configured services are never rewritten, so the config
stays the record of the run.

An endpoint is the URL as the broker reaches it. A client that runs somewhere else (a harness's
agent in a container, with its own network) may find another machine at ``127.0.0.1``: a
``ClientNetwork`` says how such a client reaches this machine, and ``resolve`` gives it the URL
it should use.
"""

from __future__ import annotations

import functools
import ipaddress
import re
import socket
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar
from urllib.parse import urlsplit, urlunsplit

if TYPE_CHECKING:
    from .config import InProcessEngine


class Loopback:
    """What counts as this machine's own address."""

    @staticmethod
    def is_host(host: str) -> bool:
        """Whether ``host`` (a name or an IP address, no port) is loopback: ``localhost`` (a
        trailing dot included), an address in 127.0.0.0/8 or ``::1``. Any other name is not,
        whatever it resolves to. A server bound here is not ``ServerAddress.exposed``; the
        unspecified address (``0.0.0.0``), which listens everywhere, is not loopback."""
        host = host.lower().removesuffix(".")
        if host == "localhost":
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    @staticmethod
    def is_this_machine(host: str) -> bool:
        """Whether a client that connects to ``host`` reaches this machine itself: loopback
        (:py:meth:`is_host`) or the unspecified address (``0.0.0.0``, ``::``), which as a URL's host
        means this machine on Linux and is common in a URL a user writes for a server that listens
        everywhere. From a client with a network of its own it reaches that client instead."""
        if Loopback.is_host(host):
            return True
        try:
            return ipaddress.ip_address(host).is_unspecified
        except ValueError:
            return False


class ServerNotUp(RuntimeError):
    """A service quark-eval launches has no endpoint until its server is up.

    Args:
        service: The service's name under ``services``.
        engine_type: Its ``engine.type``.
    """

    def __init__(self, service: str, engine_type: str) -> None:
        super().__init__(
            f"service {service!r} (engine.type={engine_type!r}) is launched by quark-eval and has no "
            "endpoint until its server is up."
        )
        self.service = service
        self.engine_type = engine_type


class Endpoint(ABC):
    """Where a backend reaches a workload's model."""

    @abstractmethod
    def where(self) -> str:
        """Where the model is, as the plan shows it."""


@dataclass(frozen=True)
class ServedEndpoint(Endpoint):
    """A model served over an OpenAI-compatible API."""

    url: str
    """The server's base URL (``http://host:port/v1``) or the endpoint URL the config names."""
    model: str | None = None
    """The model name requests send (the served model name)."""
    source: str | None = None
    """The backend-specific model type the config names (lm-eval's ``--model``), if any."""
    api_key: str | None = field(default=None, repr=False)
    """The key requests send, if the server needs one."""
    engine: str | None = None
    """The ``engine.type`` of the service that serves the model (``api``, ``vllm``, ``sglang``);
    None when the endpoint was made without a service."""

    routes: ClassVar[tuple[str, ...]] = ("/chat/completions", "/completions", "/responses")
    """The OpenAI routes a full endpoint URL ends with."""

    def where(self) -> str:
        return self.url

    @property
    def base(self) -> str:
        """The API's root (``http://host:port/v1``): ``url`` without the route an api service's full
        endpoint URL may name, for a client that adds the route itself."""
        url = self.url.rstrip("/")
        for route in self.routes:
            if url.endswith(route):
                return url[: -len(route)]
        return url

    def route(self, route: str) -> str:
        """The URL requests to ``route`` (``/completions``, ...) go to: ``url`` as is when it
        already names a route (an api service's full endpoint URL), else ``route`` under it."""
        if self.url.rstrip("/").endswith(self.routes):
            return self.url
        return self.url.rstrip("/") + route

    @property
    def on_this_machine(self) -> bool:
        """Whether the URL's host is this machine itself (loopback, or ``0.0.0.0``), which only a
        client on this machine's own network reaches (see :py:class:`ClientNetwork`)."""
        return Loopback.is_this_machine(urlsplit(self.url).hostname or "")


@dataclass(frozen=True)
class LiteLLM:
    """How a client that calls the model through litellm names it: one rule for every backend.

    litellm's provider prefix changes what the server receives, not only where it goes:
    ``hosted_vllm`` drops ``strict`` and ``additionalProperties`` from tool schemas and non-string
    reasoning from the conversation, and reads its key from ``HOSTED_VLLM_API_KEY``; ``openai``
    sends them as given. So the provider is the service's ``engine.source`` when it sets one;
    else ``hosted_vllm`` for a vLLM server quark-eval launches, whose kind it knows; else
    ``openai``, the plain OpenAI-compatible client, for an endpoint of unknown kind.
    """

    endpoint: ServedEndpoint

    LAUNCHED: ClassVar[dict[str, str]] = {"vllm": "hosted_vllm"}
    """The provider for a server quark-eval launches, by its ``engine.type``."""
    DEFAULT: ClassVar[str] = "openai"

    @property
    def provider(self) -> str:
        return self.endpoint.source or self.LAUNCHED.get(self.endpoint.engine or "", self.DEFAULT)

    @property
    def model(self) -> str:
        """The model as litellm names it: ``<provider>/<served model name>``."""
        return f"{self.provider}/{self.endpoint.model}"

    @property
    def api_base(self) -> str:
        """litellm's ``api_base``: the API's root, without a route (:py:attr:`ServedEndpoint.base`)."""
        return self.endpoint.base

    @property
    def key_env(self) -> str:
        """The variable litellm reads the key from: ``<PROVIDER>_API_KEY``."""
        return f"{self.provider.upper().replace('-', '_')}_API_KEY"


@dataclass(frozen=True)
class InProcessEndpoint(Endpoint):
    """A model the backend loads in its own process."""

    engine: InProcessEngine
    """What to load: the model and how (``load_options``, an ONNX ``provider``, ...)."""

    def where(self) -> str:
        return "in-process"


class ClientNetwork(ABC):
    """How a client of a served model reaches this machine's own addresses.

    The broker reaches a server it launches on loopback. A client in a container with its own
    network namespace finds the container itself at ``127.0.0.1``, so it needs another address
    for the same server, and the server must listen where that address leads. A backend names
    the networks its clients run in (``BackendAdapter.client_networks``); the planner binds the
    server beyond loopback when any of them is not the host's own network, and the backend
    gives each client ``resolve(endpoint)``. This is how NeMo Evaluator's sandbox kinds work
    (``Sandbox.resolve_outside_endpoint``): one subclass per way of reaching the host.
    """

    @abstractmethod
    def resolve(self, endpoint: ServedEndpoint) -> ServedEndpoint:
        """``endpoint`` as a client on this network reaches it: a host that is this machine itself
        (loopback, or ``0.0.0.0``) replaced by this machine's address as the network sees it,
        everything else (port, path, key) unchanged. An endpoint whose host is another machine
        is returned as it is."""


class HostNetwork(ClientNetwork):
    """The host's own network: the broker's process, or a container that shares it (host
    networking, Pyxis, Apptainer). ``127.0.0.1`` is this machine, so nothing is rewritten."""

    def resolve(self, endpoint: ServedEndpoint) -> ServedEndpoint:
        return endpoint


class DockerBridgeNetwork(ClientNetwork):
    """A container on Docker's bridge network, which has a loopback of its own, so it reaches this
    machine at another name (:py:meth:`host_name`) and a server listening on loopback only is not
    reachable that way.

    - **A rootful daemon**: the host is :py:attr:`HOST_ALIAS`, which the container must be told to
      resolve (:py:attr:`HOSTS_ENTRY`); it leads to the bridge's gateway, where a port published on
      every interface answers.
    - **A rootless daemon** (a user's own daemon behind slirp4netns, which keeps a container from
      the host's loopback): the same alias leads to the daemon's own bridge, inside its network
      namespace, where nothing answers a published port. A container reaches the port at this
      machine's own address (:py:meth:`host_address`), as it reaches any other machine's. Measured on
      the ROCm CI runners, which run rootless Docker.
    """

    HOST_ALIAS: ClassVar[str] = "host.docker.internal"
    """The name a container of a rootful daemon uses for the host."""
    HOSTS_ENTRY: ClassVar[str] = f"{HOST_ALIAS}:host-gateway"
    """The ``--add-host`` value (a compose service's ``extra_hosts`` entry) that makes
    :py:attr:`HOST_ALIAS` resolve to the host; Docker 20.10 or newer. Harmless on a rootless daemon,
    where the address is used instead."""

    _HOST_PORT: ClassVar[re.Pattern[str]] = re.compile(r"^(?P<userinfo>[^@]*@)?(?:\[[^\]]*\]|[^:]*)(?P<port>:.*)?$")

    @staticmethod
    @functools.cache
    def daemon_is_rootless() -> bool:
        """Whether the local Docker daemon is rootless, asked of ``docker info`` once. False when
        the docker CLI is missing or does not answer: a machine without Docker has no containers
        to reach it from, and a dry run must not fail for want of it."""
        try:
            proc = subprocess.run(
                ["docker", "info", "--format", "{{json .SecurityOptions}}"], capture_output=True, text=True, timeout=30
            )
        except (OSError, subprocess.SubprocessError):
            return False
        return proc.returncode == 0 and "name=rootless" in proc.stdout

    @staticmethod
    @functools.cache
    def host_address() -> str:
        """This machine's own address: the one a connection to another machine leaves from (no
        packet is sent), else its hostname."""
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                probe.connect(("192.0.2.1", 9))  # TEST-NET-1: nothing answers, the route is what is asked
                return str(probe.getsockname()[0])
        except OSError:
            return socket.gethostname()

    @classmethod
    def host_name(cls) -> str:
        """What a container of the local daemon calls this machine."""
        return cls.host_address() if cls.daemon_is_rootless() else cls.HOST_ALIAS

    def resolve(self, endpoint: ServedEndpoint) -> ServedEndpoint:
        if not endpoint.on_this_machine:
            return endpoint
        parts = urlsplit(endpoint.url)
        # The port is kept as written (a dry run's placeholder is not a number).
        found = self._HOST_PORT.match(parts.netloc)
        assert found is not None  # every string matches
        netloc = f"{found['userinfo'] or ''}{self.host_name()}{found['port'] or ''}"
        return replace(endpoint, url=urlunsplit(parts._replace(netloc=netloc)))
