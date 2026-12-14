# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What brings a service's model up and takes it down again.

A service's ``runtime`` spec (in the ``config`` module) says how its model runs; a ``ServiceRuntime``
subclass is the code that does it: ``start()`` brings the model up and returns where a backend
reaches it (an ``Endpoint``), ``stop()`` takes it down, ``versions()`` says what ran. Specs and
runtimes are kept apart, so the config imports no process code: a runtime is registered for its
spec class with ``@ServiceRuntime.register``, and ``ServiceRuntime.for_service`` picks it.

An out-of-tree runtime ships its spec and its runtime class in the module its
``quark_eval.runtimes`` entry point names; importing that module registers both.

A runtime that cannot run on some host declares it with ``unsupported_hosts``, as a backend does
(``HostSupport``): wherever the orchestrator builds a workload's runtime, it checks it with the
rest of the combination, before any work.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, TypeAlias

from .config import InProcessEngine, InProcessRuntimeSpec
from .config import Runtime as RuntimeSpecBase
from .endpoint import Endpoint, InProcessEndpoint
from .host import HostSupport

if TYPE_CHECKING:
    from types import TracebackType

    from .config import ServiceConfig

# Inside ServiceRuntime, ``type`` would read as the class it registers, so name them here.
RuntimeClass: TypeAlias = "type[ServiceRuntime]"
SpecClass: TypeAlias = "type[RuntimeSpecBase]"


class ServiceRuntime(HostSupport, ABC):
    """How one service's model runs: brought up by :py:meth:`start`, taken down by :py:meth:`stop`.

    A subclass per ``runtime`` spec, registered with ``@ServiceRuntime.register``; its
    ``spec_type`` is the spec class it runs. Creating one builds and starts nothing, so a dry
    run can show it, and the hosts it does not run on (``unsupported_hosts``) can be checked
    before any work. Used as a context manager, it starts on entry and stops on exit, however
    the block ends.

    Args:
        name: The service's name under ``services``.
        svc: The service; its runtime must be this class's ``spec_type``.
    """

    host_support_kind = "runtime"
    spec_type: ClassVar[SpecClass]
    """The ``runtime`` spec class this runtime runs."""

    creates_containers: ClassVar[bool] = False
    """The runtime runs the model in containers it creates."""
    honors_container_labels: ClassVar[bool] = False
    """Each container the runtime creates carries the run's ``containers.labels``. A run that sets
    them refuses a runtime that creates containers without them."""

    _registry: ClassVar[dict[SpecClass, RuntimeClass]] = {}

    @staticmethod
    def register(runtime: RuntimeClass) -> RuntimeClass:
        """Class decorator: ``runtime`` runs services whose runtime spec is ``runtime.spec_type``."""
        registered = ServiceRuntime._registry.get(runtime.spec_type, runtime)
        if registered is not runtime:
            raise ValueError(f"{runtime.spec_type.__name__} already runs with {registered.__name__}")
        ServiceRuntime._registry[runtime.spec_type] = runtime
        return runtime

    @classmethod
    def registered(cls) -> dict[SpecClass, RuntimeClass]:
        """Every runtime, by the spec class it runs."""
        return dict(cls._registry)

    @classmethod
    def for_service(cls, name: str, svc: ServiceConfig, *args: Any, **kwargs: Any) -> ServiceRuntime:
        """The runtime of service ``name``, chosen by its runtime spec; ``args`` and ``kwargs``
        go to that runtime's constructor (a server's log directory, say).

        Raises:
            ValueError: when the service has no runtime (an ``api`` service is reached at its url).
            NotImplementedError: when no runtime runs its spec yet, naming what is missing.
        """
        if svc.runtime is None:
            raise ValueError(
                f"service {name!r} (engine.type={svc.engine.type!r}) has no runtime: quark-eval reaches it "
                "as its config says."
            )
        runtime = cls._registry.get(type(svc.runtime))
        if runtime is None:
            raise NotImplementedError(
                f"service {name!r}: runtime.kind {getattr(svc.runtime, 'kind', '?')!r} for "
                f"engine.type {svc.engine.type!r} is not implemented yet; start the server yourself and "
                "point an engine.type: api service at it."
            )
        return runtime(name, svc, *args, **kwargs)

    def __init__(self, name: str, svc: ServiceConfig) -> None:
        if not isinstance(svc.runtime, self.spec_type):
            raise TypeError(f"{type(self).__name__} runs {self.spec_type.__name__}, not {type(svc.runtime).__name__}")
        self.name = name
        self.service = svc

    @property
    def host_support_name(self) -> str:
        """The runtime's ``kind``, as its host error names it; ``name`` is the service's."""
        return str(getattr(self.service.runtime, "kind", type(self).__name__))

    @abstractmethod
    def start(self) -> Endpoint:
        """Bring the model up and return where a backend reaches it. Stops again on failure."""

    @abstractmethod
    def stop(self) -> None:
        """Take the model down. Safe to call twice, and after a start that failed part way."""

    def versions(self) -> dict[str, str]:
        """What ran, by name (the engine's version, an image digest, ...); empty when nothing did."""
        return {}

    def __enter__(self) -> Endpoint:
        return self.start()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.stop()


@ServiceRuntime.register
class InProcessRuntime(ServiceRuntime):
    """The backend loads the model in its own process: nothing to launch or stop. Its endpoint is
    the engine to load."""

    spec_type = InProcessRuntimeSpec

    def start(self) -> Endpoint:
        engine = self.service.engine
        if not isinstance(engine, InProcessEngine):
            raise TypeError(f"engine.type {engine.type!r} is not loaded in-process")
        return InProcessEndpoint(engine)

    def stop(self) -> None:
        """Nothing was launched."""


# The built-in server runtimes register on import, wherever the registry is first used. Last,
# since they subclass ServiceRuntime; servers imports docker_runtime the same way.
from . import servers as _servers  # noqa: E402,F401
