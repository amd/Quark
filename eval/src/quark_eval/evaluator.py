# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``Evaluator``: everything the ``quark-eval`` command does, from Python.

It owns the backend registry (with any plugins), the virtualenv cache and the ``quark_eval``
logger, and holds no per-run state, so one instance runs any number of requests. The CLI is
a thin layer over it: it parses flags into the same calls and prints what they return.

===================================================  ===========================================================
``quark-eval run -C f [-O p=v ...]``                 ``ev.run(EvalRequest.load(f, overrides={p: v}))``
``quark-eval <backend> run --runtime subprocess``    ``ev.run(EvalRequest.for_backend(backend, ["a", "b"],``
``--tasks a,b``                                      ``runtime=SubprocessRuntimeSpec()))``
``--runtime docker --runtime-image i``               ``for_backend(..., runtime=DockerRuntimeSpec(image="i"))``
``... --dry-run``                                    ``ev.plan(request)``
``--backend-plugin module:Class``                    ``Evaluator(plugins=["module:Class"])``
``quark-eval ls``                                    ``ev.backends()``
``quark-eval <backend> info [--json]``               ``ev.backend(name)`` (``.to_dict()``)
``quark-eval envs list``                             ``ev.environments()``
``quark-eval envs clean [names] [--all]``            ``ev.clean_environments(names, everything=...)``
``quark-eval envs build [names]``                    ``ev.prepare(names)``
``QUARK_EVAL_CACHE=dir``                             ``Evaluator(cache_dir=dir)``
===================================================  ===========================================================
"""

from __future__ import annotations

import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .config import EvalRequest
from .description import BackendDescription
from .envs import Accelerator, CachedVenv, EnvStatus, InstallConsent, Venv, VenvCache
from .errors import EnvironmentBuildError, QuarkEvalError
from .orchestrator import RunOrchestrator, log
from .planning import Plan
from .registry import BackendRegistry
from .result import QuarkResult
from .resume import Fresh
from .servers import EngineServer


@dataclass(frozen=True)
class CleanReport:
    """What ``clean_environments`` did: the venvs it ``removed``, and those it ``skipped``
    because a run started building them meanwhile."""

    removed: tuple[CachedVenv, ...] = ()
    skipped: tuple[CachedVenv, ...] = ()

    @property
    def size(self) -> int:
        """Bytes freed."""
        return sum(venv.size for venv in self.removed)


class Evaluator:
    """Plans and runs evaluation requests, and describes and manages the backends.

    ``plugins`` are backend adapters to load besides the installed ones (``module:Class``,
    the CLI's ``--backend-plugin``). ``cache_dir`` is where the backends' virtualenvs live
    (under ``<cache_dir>/envs``); by default ``$QUARK_EVAL_CACHE``, or ``~/.cache/quark-eval``.
    ``accept_backend_install`` says whether :py:meth:`run` may install the backends (and the
    engines it launches servers with) a run needs that are not installed yet: no evaluator comes
    with quark-eval, so without consent such a run raises ``InstallNotAcceptedError`` before
    anything runs. None (the default) reads ``QUARK_EVAL_ACCEPT_BACKEND_INSTALL`` (``1`` accepts).
    """

    def __init__(
        self,
        *,
        plugins: Iterable[str] = (),
        cache_dir: str | Path | None = None,
        accept_backend_install: bool | None = None,
    ) -> None:
        self.registry = BackendRegistry()
        self.plugin_backends = tuple(self.registry.register_plugin(spec) for spec in plugins)
        """The backend name each plugin registered, in order."""
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.accept_backend_install = accept_backend_install
        """Whether a run may install what it needs; None: as ``QUARK_EVAL_ACCEPT_BACKEND_INSTALL`` says."""
        self._orchestrator = RunOrchestrator(self.registry)

    @property
    def accepts_backend_install(self) -> bool:
        """Whether a run may install what it needs: ``accept_backend_install``, or when that is None,
        ``QUARK_EVAL_ACCEPT_BACKEND_INSTALL``. The variable is checked either way: a value other than 1,
        0 or empty is a ``ConfigError`` on every run, whatever the argument says."""
        from_environ = InstallConsent.from_environ()
        return from_environ if self.accept_backend_install is None else self.accept_backend_install

    @property
    def cache(self) -> VenvCache:
        """The virtualenv cache this evaluator builds into and lists."""
        return VenvCache.under(self.cache_dir) if self.cache_dir is not None else VenvCache.default()

    # ---- runs --------------------------------------------------------------------------------

    def plan(self, request: EvalRequest, *, fresh: Fresh = False) -> Plan:
        """Check every workload and build every command, running nothing and building no venv:
        ``quark-eval run --dry-run``. Raises a ``ConfigError`` (or ``UnknownBackendError``,
        ``UnsupportedError``) for a request that cannot run; warns as a run would.

        A workload that finished in an earlier run in the same ``output_dir`` is reused, not run
        again (``quark_eval.resume``); ``fresh`` runs the workloads it names (by id; ``True``:
        all) from scratch instead: ``--fresh``."""
        with self.cache.activate():
            return self._orchestrator.plan(request, fresh)

    def run(self, request: EvalRequest | Plan, *, fresh: Fresh = False) -> QuarkResult:
        """Plan the request (or take a plan) and run it: ``quark-eval run``. A workload whose
        backend fails, or whose launched server cannot be prepared or does not start, is a failed
        run in the result, and the others still run (``result.raise_for_failures()`` turns that
        into an error): a failed server start raises no ``ServerStartError`` here. Writes the
        effective config and ``quark_eval_result.yaml`` into the request's ``output_dir``.
        ``fresh`` is as for :py:meth:`plan`; a plan already says what it reuses.

        Raises ``InstallNotAcceptedError``, before anything runs, when the run would install
        backends (``plan.installs``, as the run finds its ``output_dir`` when it starts) and
        :py:attr:`accepts_backend_install` is False."""
        with self.cache.activate():
            accepted = self.accepts_backend_install  # a bad variable fails every run, before planning
            if isinstance(request, Plan):
                if fresh:
                    raise ValueError("fresh is decided when planning: pass it to plan(), not with a plan to run()")
                plan = request
            else:
                plan = self._orchestrator.plan(request, fresh)
            return self._orchestrator.run(plan, accept_backend_install=accepted)

    # ---- backends ----------------------------------------------------------------------------

    def backends(self) -> list[BackendDescription]:
        """Every installed backend and loaded plugin, by name: ``quark-eval ls``. One that fails
        to load is listed with its ``error``."""
        return [self._describe(name) for name in self.registry.available()]

    def backend(self, name: str) -> BackendDescription:
        """One backend: ``quark-eval <backend> info``. Raises ``UnknownBackendError`` for a name
        no backend has, ``PluginError`` for one that fails to load."""
        with self.cache.activate():
            return BackendDescription.of(self.registry.resolve(name))

    def _describe(self, name: str) -> BackendDescription:
        try:
            return self.backend(name)
        except Exception as exc:  # a backend that fails to load is still listed
            return BackendDescription.unloadable(name, exc)

    # ---- environments ------------------------------------------------------------------------

    def environments(self) -> list[CachedVenv]:
        """Every virtualenv in the cache, with its status and size: ``quark-eval envs list``."""
        with self.cache.activate():
            return self.cache.entries(self._current_venvs())

    def removable_environments(
        self,
        names: Sequence[str] = (),
        *,
        everything: bool = False,
        environments: Sequence[CachedVenv] | None = None,
    ) -> list[CachedVenv]:
        """What ``clean_environments`` would remove: stale and incomplete venvs, with
        ``everything`` also current ones and those of backends not installed; only ``names``'
        when given. Never one being built. ``environments`` is a listing the caller already
        has (``environments()``), so the cache, whose venvs are measured file by file, is not
        walked again."""
        statuses = EnvStatus.removable(everything=everything)
        listed = self.environments() if environments is None else environments
        return [e for e in listed if e.status in statuses and (not names or e.backend in names)]

    def remove_environments(self, venvs: Iterable[CachedVenv]) -> CleanReport:
        """Remove these venvs; one a run started building since it was listed is skipped."""
        removed: list[CachedVenv] = []
        skipped: list[CachedVenv] = []
        for venv in venvs:
            (removed if venv.remove() else skipped).append(venv)
        return CleanReport(tuple(removed), tuple(skipped))

    def clean_environments(self, names: Sequence[str] = (), *, everything: bool = False) -> CleanReport:
        """Remove the removable venvs (``removable_environments``) without asking:
        ``quark-eval envs clean [names] [--all] --force``. Their packages stay in uv's cache."""
        return self.remove_environments(self.removable_environments(names, everything=everything))

    def prepare(self, names: Sequence[str] = ()) -> dict[str, Path]:
        """Build the venvs of the backends in ``names`` (every installed one by default) for
        this machine's accelerator, ahead of a run, as a run would: ``quark-eval envs build``.
        A name may also be an engine quark-eval launches (``vllm``): its venv is big, so it is
        built only when named. Calling it is the consent to install them: it does not read
        ``accept_backend_install``. Returns each one's interpreter. Raises ``EnvironmentBuildError``
        when a build fails. One built without an optional extra of its lock warns, as a run's plan does
        (``ReducedBuildWarning``)."""
        built = {}
        engines = {tag: server for tag, server in EngineServer.registered().items() if server.lock is not None}
        with self.cache.activate():
            for name in names or self.registry.available():
                if name in engines:
                    log.info("building the %s venv", name)
                    built[name] = self._ensure_engine(name, engines[name])
                    continue
                env = self.registry.resolve(name).native_env()
                for left_out in env.left_out:  # as a run's plan says it
                    warnings.warn(left_out.warning(name), stacklevel=2)
                log.info("building the %s venv (%s)", name, env.python)
                built[name] = env.ensure()
        return built

    def _ensure_engine(self, tag: str, server: type[EngineServer]) -> Path:
        """The engine's interpreter, its venv built from its lock if it is not ready."""
        accelerator = Accelerator.detect()
        if server.lock is None or accelerator not in server.accelerators:
            wanted = ", ".join(sorted(server.accelerators))
            raise EnvironmentBuildError(f"engine {tag!r} has no build for {accelerator}; it has one for: {wanted}.")
        python = self.cache.interpreter(tag, server.lock, accelerator)
        return self.cache.ensure(tag, python, server.lock, accelerator, (tag,))

    def _current_venvs(self) -> dict[str, set[Venv]]:
        """Each installed backend, and each engine quark-eval launches, mapped to the venvs its
        lock builds today."""
        current: dict[str, set[Venv]] = {
            tag: {self.cache.venv(tag, server.lock, a) for a in server.accelerators}
            for tag, server in EngineServer.registered().items()
            if server.lock is not None
        }
        for name in self.registry.available():
            try:
                adapter = self.registry.resolve(name)
            except QuarkEvalError:  # a plugin that fails to load: its venvs are reported as unknown
                continue
            if adapter.lock is None:
                current[name] = set()
                continue
            accelerators: list[Accelerator | None] = list(Accelerator) if adapter.accelerated else [None]
            current[name] = self.cache.builds(name, adapter.lock, accelerators)
        return current
