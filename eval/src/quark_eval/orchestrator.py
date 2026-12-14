# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Orchestration — plan one EvalRequest, then run the plan.

``plan``: resolve each backend → check every workload against it → the model servers the
workloads use → build every native invocation, against those servers' placeholder endpoints,
and wire in the extensions → a ``Plan``, with nothing run, no server started and no venv built
(a dry run stops here). ``run``: write the effective config → start the servers → per workload,
build it again against the live endpoints, build the backend's venv and install the extensions
→ run its phases as subprocesses → parse the native output → stop the servers, however the run
ends → collect every run into one ``QuarkResult``. Progress goes to the ``quark_eval`` logger and
warnings through ``warnings``; nothing is printed.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import os
import shutil
import warnings
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar, TypeAlias

from .backend import BackendAdapter, EnvSpec, Invocation
from .config import DockerRuntimeSpec, Engine, EvalRequest, Mount, ServiceConfig, Workload, engines
from .docker_runtime import DockerCli, DockerImage, DockerPhaseRunner, daemon_is_local
from .endpoint import ClientNetwork, DockerBridgeNetwork, HostNetwork, ServedEndpoint, ServerNotUp
from .env_compare import ComparedEnv
from .envs import Accelerator, ProcessEnvironment, Venv, VenvCache, override_var, pin_interpreters
from .errors import (
    ConfigError,
    EvaluatorMismatchWarning,
    ImageEnvironmentWarning,
    InterpreterChangedWarning,
    OutputDirInUseWarning,
    OverrideReplacedWarning,
    PinError,
    QuarkEvalError,
    QuarkEvalWarning,
    ServerWarning,
    UnmanagedInterpreterWarning,
    UnsupportedError,
    UnvalidatedArgsWarning,
)
from .extensions import ExtensionInstaller, ExtensionManifest
from .gpus import GpuSupport
from .host import HostSupport
from .phase_runner import HostPhaseRunner, PhaseCancelled, PhaseRunner
from .pins import CorePins, Layer, Pin, PinTable
from .planning import Plan, PlannedWorkload
from .provenance import RanFrom, Timing, machine, new_run_id, quark_eval_env
from .registry import BackendRegistry
from .result import BackendRun, QuarkResult, RunStatus
from .resume import Fresh, Resume, WorkloadKey
from .server_monitor import ServerMonitor
from .servers import LaunchedServers, ServerRuntime
from .upstream import unchecked

_Built: TypeAlias = tuple[Workload, BackendAdapter, Path, Invocation, EnvSpec]
"""A workload ready to run: its adapter, working directory, native invocation and interpreter."""

log = logging.getLogger("quark_eval")


class RunOrchestrator:
    def __init__(self, registry: BackendRegistry | None = None) -> None:
        self.registry = registry or BackendRegistry()

    def plan(self, request: EvalRequest, fresh: Fresh = False) -> Plan:
        """Check every workload and build every invocation, before any of it runs: an error
        here means nothing ran and no venv was built. Logs the plan and what the overrides
        changed, and issues the warnings it records in the plan.

        Reads what an earlier run left in ``output_dir`` (``quark_eval.resume``): a workload that
        finished there is reused, unless ``fresh`` names it (``True``: every workload); a server
        whose workloads all finished is not launched."""
        self._check_engine_overrides()
        # The plan keeps its own copy: a change to the caller's request after planning must not
        # make the recorded config (snapshot, result) differ from the commands built here.
        request = request.model_copy(deep=True)
        # Resolve + check every workload up front (fail loud before any work), then build every
        # invocation, so an error a backend can only raise while building (or a misplaced
        # extra_args) also stops the run before the first workload.
        adapters = [self._checked(wl, request) for wl in request.workloads]
        # The servers the workloads use; creating them starts nothing, and an engine or runtime
        # quark-eval cannot launch fails here. The workloads are built against their placeholder
        # endpoints, so a bad backend arg fails before a server loads weights.
        servers = self._servers(request, self._client_networks(request, adapters))
        # What a real run would reject without starting anything (a bad interpreter override) fails
        # the plan, dry runs included; what only warns (a machine the server cannot run on, an
        # interpreter outside the pinned environment) is kept in it.
        server_warnings = servers.check_static()
        configured = request  # as configured: what each workload's record keys it by
        request = request.with_endpoints(servers.placeholders())
        built = [
            (wl, adapter, *self._built(wl, request, adapter))
            for wl, adapter in zip(request.workloads, adapters, strict=True)
        ]
        try:
            manifest = ExtensionManifest.load(request.ext) if request.ext else None
        except (OSError, ValueError) as exc:
            raise ConfigError(f"ext {request.ext}: {exc}") from exc
        if manifest is not None:
            self._refuse_unusable_extensions(request, manifest)

        planned = tuple(
            self._planned(request, wl, adapter, workdir, inv, manifest, request.service_for(wl))
            for wl, adapter, workdir, inv in built
        )
        in_images = {p.id: image for p in planned if (image := _ImageWorkload.of(p.workload)) is not None}
        for p in planned:
            if (image := in_images.get(p.id)) is not None:
                image.check_extensions(manifest)
                image.check_mounts(request, p)
                image.check_inputs(request, p, manifest)
        planned = tuple(
            dataclasses.replace(p, container=in_images[p.id].runner(request, p).describe()) if p.id in in_images else p
            for p in planned
        )
        planned = tuple(dataclasses.replace(p, pins=self._pins(request, p, servers, manifest)) for p in planned)
        # Planning runs nothing, but rejects an interpreter override a run would reject, as far
        # as the file system shows (a missing or non-executable interpreter, a Python 2 venv).
        for p in planned:
            p.interpreter.check_override()
        # What an earlier run in output_dir finished: reused; a finished workload configured
        # otherwise stops the run here, before any work. The image a launched server would start
        # from is read (never pulled) only when there is a record to compare it with.
        records = Resume.has_records(Path(request.output_dir))
        images = servers.local_image_ids() if records else {}
        backend_images = {
            p.id: DockerImage(p.interpreter.image).local_id() for p in planned if records and p.interpreter.image
        }
        resume = Resume.check(
            request,
            planned,
            {
                p.id: WorkloadKey.of(
                    configured,
                    configured.workload(p.id),
                    WorkloadKey.ran_from_of(p, servers, request.service_name_for(p.workload), manifest),
                    images.get(request.service_name_for(p.workload) or ""),
                    backend_images.get(p.id),
                    {
                        needed.name: images[needed.name]
                        for needed in servers.depends_on_servers(request.service_name_for(p.workload))
                        if needed.name in images
                    },
                )
                for p in planned
            },
            fresh,
        )
        # What changes results in the environment, for every component the run has, whether or not
        # a server is started for it this time.
        compared = self._compared_env(request, planned, servers)
        env = compared.recorded(os.environ)
        # A server none of the remaining workloads uses is not started.
        needed = {request.service_name_for(p.workload) for p in planned if p.id in resume.remaining}
        servers = servers.only(needed)
        raised = (
            *(warning for p in planned for warning in _warnings(p)),
            *(warning for image in in_images.values() for warning in image.warnings(request)),
            *server_warnings,
            *self._loopback_warnings(request, adapters),
            *_interpreter_changes(request, planned, servers),
            *filter(None, [compared.warning(request.earlier_env, env)]),
            *_output_dir_in_use(Path(request.output_dir), resume),
            *resume.warnings,
        )
        # The request's own warnings were issued when it was built; the plan keeps them all.
        plan = Plan(
            request,
            planned,
            (*request.warnings, *raised),
            manifest,
            servers.planned(),
            servers if servers else None,
            resume,
            env,
        )
        log.info("%s", plan.overview())
        log.info("%s", resume.summary())
        if plan.changes:
            log.info("%s", plan.changes_text())
        for warning in raised:
            warnings.warn(warning, stacklevel=3)
        return plan

    def run(self, plan: Plan, *, accept_backend_install: bool = True) -> QuarkResult:
        """Run a plan: each workload in order, a failure recorded as a failed run while the
        others still run. Writes the effective config and the result file into the plan's
        ``output_dir``.

        A run has three phases, so that a broken environment fails in seconds with the GPUs free:

        1. Prepare every workload's backend: its venv, and the ``ext`` extensions installed into
           it (``_prepare``). A failure here fails that workload alone; the others still run.
        2. Prepare every server that a workload which did not fail uses, and the servers those
           depend on (``depends_on``): the engine's venv, the image pull
           (:py:meth:`.LaunchedServers.prepare`). A server that only failed workloads need is not
           prepared or started.
        3. Start the servers one at a time, each after the ones it depends on, run the workloads
           against them, and stop the servers in the reverse order however the run ends.

        A server that cannot be prepared or does not start (it exits before it is ready, is not
        ready in time, or a check before its launch fails) fails its own workloads without running
        them, each with the server's error and log; the other servers start and their workloads
        run, and the result is written as always (QUARK-1735). A Ctrl-C or SIGTERM during a start
        still stops everything and writes no result.

        While a workload runs on a launched server, the server is checked every
        ``engine.monitor_interval`` seconds (:py:class:`~quark_eval.servers.ServerMonitor`), and
        once more right after the workload's last phase exits (:py:meth:`.ServerRuntime.lost`), so
        a server that stops in that instant counts as lost too. ``engine.monitor_failures`` failed
        checks in a row, or a failed check after the last phase, are the loss of the server: the
        workload is stopped if it still runs and is ``interrupted``, with no score, and the
        workloads still waiting for that server are recorded ``interrupted`` without being
        started; the workloads on the other servers run. A shorter outage stops nothing: it is
        kept in the server's provenance (``outages``) and warned about
        (:py:class:`~quark_eval.errors.ServerWarning`).

        Each workload has a record in its directory (``quark_eval.resume``): it says ``running``
        from just before the workload's first phase starts, and holds its run once it ends. A
        workload that never started (its backend could not be prepared, its server did not start,
        or its server was lost first) is recorded with the status of its run. The records are read
        again when the run starts (:py:meth:`.Resume.reread`), so a plan that is run later than it
        was made, or twice, acts on what ``output_dir`` holds now. A workload found finished there
        is not prepared or run again: its earlier run is in the result, marked ``reused_from``.

        When the run launches servers, a SIGTERM (or, on POSIX, a SIGHUP: a closed terminal, a
        dropped SSH session) from the first phase on unwinds it as ``SystemExit(128 + signum)``, so a
        venv build or an image pull in progress is stopped with it and every started server is stopped.

        Raises:
            ConfigError: when a workload finished in ``output_dir`` since the plan was made, with
                another config than the plan's; nothing runs.
        """
        guard = LaunchedServers._unwinding_on_stop_signals() if plan._launched else contextlib.nullcontext()
        with guard:
            return self._run_in_phases(plan, accept_backend_install)

    def _run_in_phases(self, plan: Plan, accept_backend_install: bool) -> QuarkResult:
        """The body of :py:meth:`run`, inside its stop-signal guard."""
        run_id, timing = new_run_id(), Timing.start()
        # Read before anything runs: a hung tool then delays the start, never a finished result.
        provenance = {"machine": machine()} if self._ran_here(plan.request) else {}
        plan = self._reread(plan, provenance.get("machine"))
        # After the reread, which can turn a reused workload into one to run: what it installs is decided now.
        if not accept_backend_install:
            plan.refuse_installs(VenvCache.default().root)
        # The run's inputs, written before anything runs: every planned server's interpreter, used or not.
        unmanaged = {p.backend: str(p.interpreter.python) for p in plan.workloads if p.interpreter.own}
        if plan._launched:
            unmanaged.update(plan._launched.unmanaged_interpreters())
        snapshot = plan.request.write_snapshot(plan.output_dir, unmanaged, plan._env)
        log.info("effective config in %s", snapshot)
        labels = plan.request.containers.labels if plan.request.containers else {}
        installer, interpreters = ExtensionInstaller(), _Interpreters(labels)
        if any(_ImageWorkload.of(planned.workload) for planned in plan.workloads):
            DockerPhaseRunner.recover_orphans()  # a killed run's backend containers still hold what they used
        # Phase 1. A workload that finished in an earlier run is not prepared: its run is reused.
        reused = {planned.id: run for planned in plan.workloads if (run := self._reused(plan, planned)) is not None}
        failed = [
            None if planned.id in reused else self._prepare(plan, planned, installer, interpreters)
            for planned in plan.workloads
        ]
        # The servers this run uses: those of the workloads that did not fail, and the ones those depend on.
        servers = (plan._launched or LaunchedServers({})).only(
            plan.request.service_name_for(planned.workload)
            for planned, error in zip(plan.workloads, failed, strict=True)
            if error is None
        )
        servers.prepare()  # phase 2: nothing has started, so a failure leaves the GPUs free
        if servers:
            # Phase 3: every workload runs against the live endpoints, built again for them; the
            # servers stop however the run ends.
            with servers as endpoints:
                request = plan.request.with_endpoints(endpoints)
                runs: list[BackendRun] = []
                lost: dict[str, str] = {}  # why each lost server is, by service name
                for planned, error in zip(plan.workloads, failed, strict=True):
                    if planned.id in reused:
                        runs.append(reused[planned.id])
                        continue
                    if error is not None:
                        run = _record(
                            self._unstarted(plan, planned, error), planned, interpreters, manifest=plan.manifest
                        )
                        runs.append(self._finished(plan, run, run_id))
                        continue
                    unrun = self._unrun(plan, planned, servers, lost, interpreters, run_id)
                    if unrun is not None:
                        runs.append(unrun)
                        continue
                    runs.append(self._run_served(plan, request, planned, servers, lost, interpreters, run_id))
        else:
            request = plan.request
            runs = self._run_without_servers(plan, failed, reused, interpreters, run_id)
        result = QuarkResult(
            config={
                "output_dir": plan.request.output_dir,
                "eval_request_ref": str(snapshot),
                "config_hash": plan.request.config_hash(),
                "quark_eval_env": quark_eval_env(),
            },
            model=_primary_service(request, servers, runs),
            # The run ends here: the servers have stopped, and only the result file is left to write.
            provenance={"run_id": run_id, "timing": timing.finished(), **provenance},
            runs=runs,
        )
        path = result.write(plan.output_dir)
        log.info("wrote %s", path)
        return result

    @staticmethod
    def _ran_here(request: EvalRequest) -> bool:
        """False when every workload's model runs on another machine, so this machine's GPUs and
        drivers say nothing about the results: each is an ``engine.type: api`` service, or a
        container on a docker daemon reached through ``DOCKER_HOST``. A workload with no service
        (an in-process backend) or an in-process or subprocess one runs here."""
        services = [request.service_for(wl) for wl in request.workloads]
        if not services:
            return True
        return any(
            svc is None
            or svc.in_process
            or (svc.managed and (not isinstance(svc.runtime, DockerRuntimeSpec) or daemon_is_local()))
            for svc in services
        )

    @staticmethod
    def _compared_env(
        request: EvalRequest, planned: tuple[PlannedWorkload, ...], servers: LaunchedServers
    ) -> ComparedEnv:
        """The environment variables of this machine that change this run's results: those of each
        part that gets this machine's environment (a backend, or a launched server, not in a
        container: ``inherits_host_env``), less what the part's own ``runtime.env`` sets. A part in a
        container gets only the GPU selection and its ``runtime.env``, both config, so it adds nothing;
        a run with no part on this machine compares nothing. Every server the run has counts, whether
        or not it is started this time."""
        parts = [
            (p.adapter.result_env, p.workload.backend_env) for p in planned if p.workload.runtime.inherits_host_env
        ]
        for name, server in servers.servers.items():
            runtime = request.services[name].runtime
            if runtime is not None and runtime.inherits_host_env:
                parts.append((server.server.result_env, server.runtime_env))
        gpus = GpuSupport.for_accelerator(Accelerator.detect()).result_env
        return ComparedEnv.of(parts, gpus, request.compare_env)

    def _checked(self, wl: Workload, request: EvalRequest) -> BackendAdapter:
        adapter = self.registry.resolve(wl.backend)
        with _backend_step():
            self._validate(wl, request, adapter)
        return adapter

    @staticmethod
    def _built(wl: Workload, request: EvalRequest, adapter: BackendAdapter) -> tuple[Path, Invocation]:
        workdir = request.workdir_for(wl)
        image = _ImageWorkload.of(wl)
        with _backend_step(), image.building() if image else contextlib.nullcontext():
            network = RunOrchestrator._reaching(wl, adapter)
            if network is not None:  # its model client reaches a server on this machine at another name
                request = request._reached_from(network)
            inv = adapter.build_invocation(request, wl, workdir)
        return workdir, _with_extra_args(wl, inv)

    @staticmethod
    def _networks_of(wl: Workload, adapter: BackendAdapter) -> tuple[ClientNetwork, ...]:
        """The networks ``wl``'s model clients run in: its backend's (``BackendAdapter.client_networks``),
        and Docker's bridge network when the backend itself runs in a container."""
        declared = adapter.client_networks(wl)
        return (*declared, DockerBridgeNetwork()) if _ImageWorkload.of(wl) is not None else declared

    @staticmethod
    def _reaching(wl: Workload, adapter: BackendAdapter) -> ClientNetwork | None:
        """The network ``wl``'s backend is built for, which gives each endpoint on this machine the
        name that network reaches it at (``EvalRequest.endpoint_for``): Docker's bridge network
        for a backend in a container; the one network its backend's model client runs in when that
        is not the host's (an installed agent in a trial container); None for the host's own."""
        if _ImageWorkload.of(wl) is not None:
            return DockerBridgeNetwork()
        declared = adapter.client_networks(wl)
        if len(declared) == 1 and not isinstance(declared[0], HostNetwork):
            return declared[0]
        return None

    @staticmethod
    def _refuse_unusable_extensions(request: EvalRequest, manifest: ExtensionManifest) -> None:
        """Fail the plan when the ``ext`` bundle has entries for a workload's backend that the
        backend cannot load: wiring the bundle in leaves them out, so the run would go ahead as if
        they were not there."""
        for backend in dict.fromkeys(wl.backend for wl in request.workloads):
            unusable = manifest.unusable(backend)
            if not unusable:
                continue
            entries = ", ".join(f"{entry.name} (kind {entry.kind})" for entry in unusable)
            loads = sorted(ExtensionManifest.kinds(backend))
            raise UnsupportedError(
                f"ext {request.ext}: the bundle has entries for backend '{backend}' that it cannot load: {entries}. "
                + (f"'{backend}' loads the kinds {loads}" if loads else f"'{backend}' loads no extensions")
                + "; remove them from the manifest, or name another backend in their backends."
            )

    @staticmethod
    def _planned(
        request: EvalRequest,
        wl: Workload,
        adapter: BackendAdapter,
        workdir: Path,
        inv: Invocation,
        manifest: ExtensionManifest | None,
        svc: ServiceConfig | None,
    ) -> PlannedWorkload:
        """The workload with the ``ext`` bundle wired in; wiring that fails fails it alone, at run time."""
        error = None
        if manifest is not None:
            try:
                inv = adapter.register_extensions(manifest, inv)
            except (RuntimeError, OSError) as exc:
                error = str(exc)
        image = _ImageWorkload.of(wl)
        with image.building() if image else contextlib.nullcontext():
            env = adapter.native_env(wl, svc)
        env = dataclasses.replace(env, image=image.image) if image else env
        # Its container reaches a launched server at another name: the hash maps that one too.
        served_at = request.served_at(wl, RunOrchestrator._networks_of(wl, adapter))
        return PlannedWorkload(wl, adapter, inv, workdir, env, error, served_at=served_at)

    @staticmethod
    def _pins(
        request: EvalRequest, planned: PlannedWorkload, servers: LaunchedServers, manifest: ExtensionManifest | None
    ) -> PinTable:
        """How each layer of ``planned``'s run is pinned, as far as is known before it runs: the
        layers the core knows, then the ones its backend declares (checked: exactly its ``layers``)."""
        wl = planned.workload
        image = _ImageWorkload.of(wl)
        # In the image's interpreter, as the workload was built: a pin must not claim a host lock it does not use.
        with _backend_step(), image.building() if image else contextlib.nullcontext():
            declared = planned.adapter.declared_pins(request, wl)
        runtime = servers.servers.get(request.service_name_for(wl) or "")
        return PinTable({**CorePins.of(planned.interpreter, request.service_for(wl), runtime, manifest), **declared})

    @staticmethod
    def _client_networks(request: EvalRequest, adapters: list[BackendAdapter]) -> dict[str, tuple[ClientNetwork, ...]]:
        """The networks the clients of each service run in, as the backends of the workloads using
        it declare them (``BackendAdapter.client_networks``), each kind once."""
        found: dict[str, list[ClientNetwork]] = {}
        for wl, adapter in zip(request.workloads, adapters, strict=True):
            name = request.service_name_for(wl)
            if name is None:
                continue
            known = found.setdefault(name, [])
            with _backend_step():
                declared = RunOrchestrator._networks_of(wl, adapter)
            known += [net for net in declared if all(type(net) is not type(other) for other in known)]
        return {name: tuple(networks) for name, networks in found.items()}

    @staticmethod
    def _loopback_warnings(request: EvalRequest, adapters: list[BackendAdapter]) -> list[QuarkEvalWarning]:
        """A url the user gave for a service they run themselves that is this machine itself
        (loopback, or ``0.0.0.0``), which a client in a container reaches under another name: the
        url is replaced for it, so say so. The server must then listen beyond loopback, which
        quark-eval cannot do for a server it did not launch."""
        found: dict[str, QuarkEvalWarning] = {}
        for wl, adapter in zip(request.workloads, adapters, strict=True):
            name, svc = request.service_name_for(wl), request.service_for(wl)
            if name is None or svc is None or svc.managed:
                continue
            endpoint = request.endpoint_for(wl)
            if not isinstance(endpoint, ServedEndpoint) or not endpoint.on_this_machine:
                continue
            for network in RunOrchestrator._networks_of(wl, adapter):
                resolved = network.resolve(endpoint)
                if resolved.url != endpoint.url:
                    found[f"{name}/{wl.backend}"] = QuarkEvalWarning(
                        f"service '{name}' is reached at {endpoint.url}, this machine's own address: the clients of "
                        f"backend '{wl.backend}' run in a container ({type(network).__name__}) and will reach it at "
                        f"{resolved.url}, so your server must listen beyond loopback."
                    )
        return list(found.values())

    @staticmethod
    def _servers(request: EvalRequest, client_networks: dict[str, tuple[ClientNetwork, ...]]) -> LaunchedServers:
        """The servers ``request``'s workloads use and the ones those depend on, logging under
        ``<output_dir>/logs``. Each runtime declares the hosts it does not run on, as a backend
        does (``HostSupport``): one that does not run here fails now, before any work, dry runs
        included."""
        try:
            # keep_going: a server that does not start fails its own workloads, not the run.
            servers = LaunchedServers.for_request(
                request, Path(request.output_dir) / "logs", client_networks, keep_going=True
            )
            HostSupport.check_all(list(servers.servers.values()))
            servers.check_interpreter_overrides()
            return servers
        except NotImplementedError as exc:
            raise UnsupportedError(str(exc)) from exc
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc

    def _live(self, request: EvalRequest, planned: PlannedWorkload, plan: Plan) -> PlannedWorkload:
        """``planned``, built again against ``request``'s live endpoints, under the venv cache and
        on the interpreter it was planned with (an ``Evaluator(cache_dir=...)``'s cache, a
        ``QUARK_EVAL_<BACKEND>_PYTHON`` as set then), whatever they are when the plan runs: the
        snapshot and the result record those, so the run must use them."""
        wl, env = planned.workload, planned.interpreter
        with contextlib.ExitStack() as stack:
            if env.cache is not None:
                stack.enter_context(env.cache.activate())
            stack.enter_context(pin_interpreters({env.backend: env.python}))
            workdir, inv = self._built(wl, request, planned.adapter)
            live = self._planned(request, wl, planned.adapter, workdir, inv, plan.manifest, request.service_for(wl))
            return dataclasses.replace(live, pins=planned.pins)

    @staticmethod
    def _check_engine_overrides() -> None:
        """Refuse a ``QUARK_EVAL_<ENGINE>_PYTHON`` that is set for an engine quark-eval starts no
        process for (``api``, ``pytorch``, ``onnxruntime``, ...). It would change nothing, so the run
        says so rather than letting it be taken for effect. Whether the request uses that engine
        does not matter: the variable is set for the whole environment."""
        problems = []
        for tag, spec in sorted(engines.types().items()):
            reason = spec.python_override_refusal() if issubclass(spec, Engine) else None
            var = override_var(tag)
            if reason and os.environ.get(var):
                problems.append(
                    f"{var} is set, but the {tag!r} engine has no interpreter of its own: {reason}. Unset it."
                )
        if problems:
            raise ConfigError("\n".join(problems))

    def _run_served(
        self,
        plan: Plan,
        request: EvalRequest,
        planned: PlannedWorkload,
        servers: LaunchedServers,
        lost: dict[str, str],
        interpreters: _Interpreters,
        run_id: str,
    ) -> BackendRun:
        """Run ``planned`` while the servers are up, and record it as run ``run_id``'s: against its
        launched server with that server watched (:py:meth:`_run_watched`), adding it to ``lost``
        when it is lost; or against a service quark-eval does not launch, with no server of ours to
        watch."""
        name = request.service_name_for(planned.workload)
        server = servers.get(name)
        live = self._live(request, self._started(plan, planned), plan)
        runner = self._runner(request, live, interpreters)
        depends_on = servers.depends_on(name)
        if server is None:
            run = _record(
                self._run_one(request, live, runner),
                live,
                interpreters,
                manifest=plan.manifest,
                runner=runner,
                depends_on=depends_on,
            )
            return self._finished(plan, run, run_id)
        run, outages, gone = self._run_watched(request, live, server, runner)
        if gone is not None:
            lost[server.name] = gone
            log.warning("%s; its workloads are interrupted", gone)
        run = _record(
            run,
            live,
            interpreters,
            server.run_record(outages),
            server.pin(),
            plan.manifest,
            runner,
            depends_on=depends_on,
        )
        return self._finished(plan, run, run_id)

    def _run_without_servers(
        self,
        plan: Plan,
        failed: Sequence[BackendRun | None],
        reused: Mapping[str, BackendRun],
        interpreters: _Interpreters,
        run_id: str,
    ) -> list[BackendRun]:
        """Phase 3 of a run that launches no server: each workload reused, recorded as it failed to
        prepare, or run in its own runner (a container of its image, or a process here); recorded as
        run ``run_id``'s."""
        runs = []
        for planned, error in zip(plan.workloads, failed, strict=True):
            if planned.id in reused:
                runs.append(reused[planned.id])
                continue
            runner: PhaseRunner | None = None
            if error is not None:
                run = self._unstarted(plan, planned, error)
            else:
                started = self._started(plan, planned)
                runner = self._runner(plan.request, started, interpreters)
                run = self._run_one(plan.request, started, runner)
            run = _record(run, planned, interpreters, manifest=plan.manifest, runner=runner)
            runs.append(self._finished(plan, run, run_id))
        return runs

    def _unrun(
        self,
        plan: Plan,
        planned: PlannedWorkload,
        servers: LaunchedServers,
        lost: dict[str, str],
        interpreters: _Interpreters,
        run_id: str,
    ) -> BackendRun | None:
        """The recorded run of ``planned`` when its server never served it: the server did not start
        (failed, with why, QUARK-1735), or was lost before the workload's turn (interrupted). Recorded
        as any run is, and in its workload record. None when the workload runs."""
        name = plan.request.service_name_for(planned.workload)
        server = servers.get(name)
        failure = servers.failures.get(name or "")
        if failure is not None:
            run = BackendRun(backend={"name": planned.backend}, status=RunStatus.FAILED, error=str(failure))
            provenance = failure.provenance
        elif server is not None and server.name in lost:  # nothing ran, so nothing to record but why
            run = BackendRun(
                backend={"name": planned.backend},
                status=RunStatus.INTERRUPTED,
                error=f"not started: its server was lost: {lost[server.name]}",
            )
            provenance = server.provenance()  # no outage of its own: it never ran
        else:
            return None
        run = self._unstarted(plan, planned, run)
        run = _record(
            run,
            planned,
            interpreters,
            provenance,
            servers.pin(name),
            plan.manifest,
            depends_on=servers.depends_on(name),
        )
        return self._finished(plan, run, run_id)

    @staticmethod
    def _reread(plan: Plan, machine: dict[str, Any] | None) -> Plan:
        """``plan`` with the records of its ``output_dir`` as they are now, not as planning found them
        (:py:meth:`.Resume.reread`), and ``machine``, which each record it writes keeps. Logs the
        summary line again when it is no longer the plan's.

        Raises:
            ConfigError: when a workload finished there since, with another config than the plan's.
        """
        if plan.resume is None:
            return plan
        resume = plan.resume.reread()
        resume.machine = machine
        if resume.summary() != plan.resume.summary():
            log.info("%s", resume.summary())
        return dataclasses.replace(plan, resume=resume)

    @staticmethod
    def _reused(plan: Plan, planned: PlannedWorkload) -> BackendRun | None:
        """``planned``'s run from an earlier run in the same ``output_dir``, when it finished there:
        then it is not run again. None when it has to run."""
        if plan.resume is None or not plan.resume.entries[planned.id].reuse:
            return None
        log.info("%s: finished in an earlier run, reused", planned.id)
        return plan.resume.reused_run(planned.id)

    @staticmethod
    def _started(plan: Plan, planned: PlannedWorkload) -> PlannedWorkload:
        """Record ``planned`` as ``running``, just before its first phase starts."""
        if plan.resume is not None:
            plan.resume.start(planned.id, logs=_PHASE_LOGS)
        return planned

    @staticmethod
    def _unstarted(plan: Plan, planned: PlannedWorkload, run: BackendRun) -> BackendRun:
        """``run``, of ``planned``, which will not start. Before anything is recorded for it, its
        directory is cleared when no record says what it holds, so what is then written there stays."""
        if plan.resume is not None:
            plan.resume.unstarted(planned.id)
        return run

    @staticmethod
    def _finished(plan: Plan, run: BackendRun, run_id: str) -> BackendRun:
        """Mark ``run`` as this run's (``provenance.run_id``, also for a workload that never started)
        and record it, as its workload ended. A run reused from an earlier one keeps that one's id."""
        run.provenance["run_id"] = run_id
        if plan.resume is not None and run.id is not None:
            plan.resume.finish(run.id, run)
        return run

    @staticmethod
    def _prepare(
        plan: Plan, planned: PlannedWorkload, installer: ExtensionInstaller, interpreters: _Interpreters
    ) -> BackendRun | None:
        """Prepare one workload's backend, before any server starts: build its venv and install
        the ``ext`` extensions into it. Nothing of the workload runs, and no server is touched.

        Logs ``backend '<name>': environment ready`` when it succeeds (an ordinary INFO line, for
        whoever reads the log).

        Args:
            plan: The plan being run; its extension manifest says what to install.
            planned: The workload to prepare.
            installer: Installs the extensions; shared by the run's workloads.
            interpreters: Builds the backends' venvs, each once per run.

        Returns:
            The failed run when the extension wiring, the venv or an extension cannot be set up
            (this workload alone fails, the others still run), else None.
        """
        wl = planned.workload
        planned.workdir.mkdir(parents=True, exist_ok=True)
        if planned.error is not None:
            return BackendRun(backend={"name": wl.backend}, status=RunStatus.FAILED, error=planned.error)
        try:
            python = interpreters.ensure(planned.interpreter)
            # An image's extensions are files only (the plan refused the rest): they are mounted.
            if plan.manifest is not None and planned.interpreter.image is None:
                installer.install(plan.manifest, python, wl.backend)
        except (RuntimeError, OSError) as exc:
            return BackendRun(backend={"name": wl.backend}, status=RunStatus.FAILED, error=str(exc))
        log.info("backend '%s': environment ready", wl.backend)
        return None

    def _run_watched(
        self, request: EvalRequest, planned: PlannedWorkload, server: ServerRuntime, runner: PhaseRunner
    ) -> tuple[BackendRun, list[dict[str, Any]], str | None]:
        """Run a prepared workload against the server quark-eval launched for it, with a
        ``ServerMonitor`` around its phases (QUARK-1498). When the monitor finds the server lost it
        cancels the phase that is running, and the workload is ``interrupted``. The server is
        checked once more as the workload ends (QUARK-1766): one lost between two of the monitor's
        checks is lost too. An outage the server came back from leaves the workload as the backend
        reported it, and is warned about once, here, after the workload.

        Args:
            request: The request, with the live endpoints of the servers.
            planned: The prepared workload.
            server: The started server the workload uses.
            runner: The workload's own (``_runner``: a container of its image, or a process here): a
                cancel stops its phases, not the others'.

        Returns:
            The workload's run, the outages of the server while it ran (``ServerMonitor.outages``),
            and why the server is lost, in one line that names it and its log; None while it serves.
        """

        def stop(why: str) -> None:  # on the monitor's thread
            runner.cancel(f"its server was lost while it ran: {server.loss(why)}")

        with ServerMonitor(server, stop) as monitor:
            run = self._run_one(request, planned, runner)
        why = monitor.lost or server.lost()
        if why is None:
            monitor.answered()  # an outage that was not over is: the server answers
        outages = monitor.outages()
        if monitor.cancel_error is not None:  # the loss was found, and the workload could not be stopped
            warnings.warn(
                ServerWarning(
                    f"server '{server.name}' was lost while workload '{planned.id}' ran, and its phase could not "
                    f"be stopped: {monitor.cancel_error}; it ran on until it ended"
                ),
                stacklevel=2,
            )
        if why is not None:
            gone = server.loss(why)
            return _interrupted(run, f"its server was lost while it ran: {gone}"), outages, gone
        if outages:
            unreachable = sum(outage["duration_seconds"] for outage in outages)
            warnings.warn(
                ServerWarning(
                    f"server '{server.name}' was unreachable for {unreachable:.3g} s during workload "
                    f"'{planned.id}'; requests may have failed and been retried by the backend"
                ),
                stacklevel=2,
            )
        return run, outages, None

    @staticmethod
    def _run_one(request: EvalRequest, planned: PlannedWorkload, runner: PhaseRunner) -> BackendRun:
        """Run a workload ``_prepare`` prepared, against ``request``'s endpoints. A phase that
        cannot start, or output the backend cannot parse, fails this workload alone: the others
        still run, and the result is still written.

        Args:
            request: The request, with the live endpoints of the servers.
            planned: The prepared workload.
            runner: Runs its phases (``_runner``): this workload's alone, so a cancel stops its
                phases, not the others'.

        Returns:
            The workload's run: ``failed`` with the error when it could not run, ``interrupted``
            with the reason when ``runner`` was cancelled. Its ``provenance.timing`` is when its
            phases ran, until its output was parsed, it failed or it was stopped.
        """
        wl = planned.workload
        log.debug("running %s (%d phase(s))", planned.id, len(planned.phases))
        logs = planned.workdir / _PHASE_LOGS
        timing = Timing.start()
        try:
            run = _run_phases(
                planned.adapter,
                request,
                wl,
                planned.workdir,
                planned.invocation,
                planned.interpreter.managed_venv,
                runner=runner,
            )
        except PhaseCancelled as exc:  # stopped by whoever holds the runner: the backend did not fail
            log.debug("workload %s was stopped: %s", planned.id, exc.reason)
            run = BackendRun(
                backend={"name": wl.backend},
                status=RunStatus.INTERRUPTED,
                error=exc.reason,
                provenance={"phase_logs": str(logs)} if logs.is_dir() else {},
            )
        except Exception as exc:  # whatever the backend's code raises: an adapter is not ours to trust
            log.debug("workload %s failed", planned.id, exc_info=True)
            run = BackendRun(
                backend={"name": wl.backend},
                status=RunStatus.FAILED,
                error=f"backend '{wl.backend}' failed: {type(exc).__name__}: {exc}",
                provenance={"phase_logs": str(logs)} if logs.is_dir() else {},
            )
        run.backend["argv_sha256"] = planned.argv_sha256
        run.provenance["timing"] = timing.finished()
        return run

    @staticmethod
    def _check_runtime(wl: Workload, adapter: BackendAdapter, svc: ServiceConfig | None) -> None:
        """Refuse a workload ``runtime`` its backend, this machine or quark-eval cannot run, before
        any work, dry runs included: a kind the backend refuses (``unsupported_runtimes``), a docker
        runtime's ``environment: managed`` (not built yet), and what a container cannot do here
        (``_ImageWorkload.check``)."""
        kind = getattr(wl.runtime, "kind", None)
        if kind is not None and (reason := adapter.unsupported_runtimes.get(kind)):
            raise UnsupportedError(
                f"workload '{wl.id}': backend '{wl.backend}' cannot run in runtime.kind {kind!r}: {reason}"
            )
        if isinstance(wl.runtime, DockerRuntimeSpec) and wl.runtime.environment == "managed":
            raise UnsupportedError(
                f"workload '{wl.id}': runtime.environment 'managed' is not available yet: use 'image' (the "
                "image's own Python and packages), or runtime: {kind: subprocess} for the managed venv."
            )
        if (image := _ImageWorkload.of(wl)) is not None:
            image.check(adapter, svc)

    @staticmethod
    def _runner(request: EvalRequest, planned: PlannedWorkload, interpreters: _Interpreters) -> PhaseRunner:
        """What runs ``planned``'s phases, its own (a cancel stops its phases only): a container of
        its image for a backend that runs in one, by the id the run pulled, else a process of this
        machine."""
        image = _ImageWorkload.of(planned.workload)
        if image is None:
            return HostPhaseRunner()
        pulled = interpreters.image(planned.interpreter)
        return image.runner(request, planned, pulled.id if pulled is not None else None)

    def _validate(self, wl: Workload, request: EvalRequest, adapter: BackendAdapter) -> None:
        # Every part of the workload's combination that declares its hosts: its backend here, first;
        # its launched service's runtime once _servers builds it; its engine adapter as it lands.
        HostSupport.check_all([adapter])
        svc = request.service_for(wl)
        self._check_runtime(wl, adapter, svc)
        image = _ImageWorkload.of(wl)
        try:
            # In an image, against the image's own python, as the plan builds it: no venv of the host's.
            with image.building() if image else contextlib.nullcontext():
                adapter.check(wl, svc)
        except ConfigError as exc:
            if not exc.errors:
                raise
            # The backend checks the workload on its own (its ``args``): place the fields it names in the request.
            index = next(i for i, item in enumerate(request.workloads) if item is wl)
            raise exc.located(f"workloads[{index}]", request.set_by) from None
        caps = adapter.capabilities()
        if caps.needs_url and (svc is None or svc.in_process):
            raise ConfigError(
                f"backend '{wl.backend}' requires a served endpoint "
                f"(services['{wl.service or '<default>'}'] must be an api service or a server quark-eval "
                "launches, e.g. runtime.kind: docker); none provided."
            )
        labels = request.containers.labels if request.containers else {}
        if labels and caps.creates_containers and not caps.honors_container_labels:
            raise ConfigError(
                f"backend '{wl.backend}' starts containers of its own without containers.labels, so they would "
                "not carry the labels this run sets; remove containers.labels or run this workload separately."
            )


@contextmanager
def _backend_step() -> Iterator[None]:
    """A backend's own check or build: a plain ``ValueError`` from it is a ``ConfigError``."""
    try:
        yield
    except QuarkEvalError:
        raise
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc


def _primary_service(
    request: EvalRequest, servers: LaunchedServers | None = None, runs: Sequence[BackendRun] = ()
) -> dict[str, Any]:
    """Echo the resolved endpoint into the output header (first service, or the one
    the sole workload uses). Best-effort provenance, not a merge across services.

    Only a server this run started is described with its ``url``, and how it ran (``server``: its
    runtime, image and image digest, log). When the service is one quark-eval launches and that
    server was not started, there is no URL it answered at. If every workload that uses it failed
    to prepare, only ``{id, source}`` is given: there is no log of a run that never happened. If
    it was not started because the first workload was reused, ``server`` is the one the reused
    run recorded. Every run records the server it used in its own provenance.

    Args:
        request: The request; with live endpoints when a server started.
        servers: The servers this run started (or would have: the ones that workloads which did
            not fail use); None when it launches none.
        runs: The run's workloads, in the request's order; the first one says whether the
            service's server ran in an earlier run.
    """
    if not request.services:
        return {}
    name = None
    if request.workloads:
        name = request.service_name_for(request.workloads[0])
        svc = request.service_for(request.workloads[0])
        try:
            endpoint = request.endpoint_for(request.workloads[0]) if svc is not None else None
        except ServerNotUp:  # its server did not start: there is no URL to echo
            endpoint = None
    else:
        svc = next(iter(request.services.values()))
        endpoint = svc.endpoint
    if svc is None:
        return {}
    server = servers.provenance(name) if servers else None
    # A launched service's endpoint is a placeholder until its server starts.
    answered = server is not None or not svc.managed
    url = endpoint.url if isinstance(endpoint, ServedEndpoint) and answered else None
    if not answered and runs and runs[0].reused_from:
        server = runs[0].provenance.get("server")
    model: dict[str, Any] = {k: v for k, v in {"id": svc.id, "source": svc.source, "url": url}.items() if v is not None}
    if server is not None:
        model["server"] = server
    return model


def _unmanaged(backend: str, env: EnvSpec) -> UnmanagedInterpreterWarning:
    """Every backend runs in its pinned, quark-eval-managed venv by default; anything else
    (an override, or an adapter that points elsewhere) is the user's call, said out loud."""
    var = override_var(backend)
    source = f"{var}={env.python}" if os.environ.get(var) else str(env.python)
    return UnmanagedInterpreterWarning(
        f"backend '{backend}' runs in {source}, not its pinned quark-eval venv; this run may not be reproducible."
    )


def _unvalidated(wl: Workload) -> UnvalidatedArgsWarning:
    return UnvalidatedArgsWarning(
        f"{wl.backend}: {len(wl.extra_args)} extra_args passed to the backend "
        f"UNVALIDATED:\n    {' '.join(wl.extra_args)}\n"
        f"  quark-eval does not check them; {wl.backend} accepts or rejects them."
    )


def _interpreter_changes(
    request: EvalRequest, planned: tuple[PlannedWorkload, ...], servers: LaunchedServers
) -> list[InterpreterChangedWarning]:
    """When the request is a snapshot whose run used an interpreter of its own for a backend, or
    for a launched server (under its ``engine.type``), one warning per name whose interpreter now
    differs. A new override needs none here; ``_unmanaged`` and the server's own give it one."""
    ran_in = request.earlier_interpreters
    # name -> (what it is, the interpreter of the user's own it runs in now or None, the managed one)
    now_in = {
        p.backend: ("backend", p.interpreter.python if p.interpreter.own else None, p.interpreter.python)
        for p in planned
    }
    for server in servers.servers.values():
        if (ran_from := server.ran_from()) is not None:
            now_in[server.engine.type] = ("server", ran_from.python if ran_from.venv is None else None, ran_from.python)
    found = []
    for name, (what, own, managed) in now_in.items():
        before = ran_in.get(name)
        now = None if own is None else str(own)
        if before is None or before == now:
            continue
        var = override_var(name)
        this = f"{var}={now}" if now is not None else f"its managed venv ({managed})"
        found.append(
            InterpreterChangedWarning(
                f"the snapshot's run ran {what} '{name}' in {before}; this run uses {this}. "
                f"To re-run it the same way, set {var}={before}."
            )
        )
    return found


def _output_dir_in_use(out_root: Path, resume: Resume) -> list[OutputDirInUseWarning]:
    """A warning when the run replaces what it would not reuse or rerun: a finished workload
    run ``fresh``, files no workload record vouches for; or, in an ``output_dir`` no quark-eval
    run that keeps records wrote, any file (an earlier run's, or anyone's)."""
    if resume.any_record:
        replaced = resume.replaced()
        if not replaced:
            return []
        return [OutputDirInUseWarning(f"output_dir {out_root}: this run replaces {'; and '.join(replaced)}.")]
    if not (out_root.is_dir() and any(path.is_file() for path in out_root.rglob("*"))):
        return []
    return [
        OutputDirInUseWarning(
            f"output_dir {out_root} already holds files; this run replaces the ones it also writes (the result, "
            f"{EvalRequest.SNAPSHOT} and each workload's directory). To keep them, give it another "
            "output_dir (-O output_dir=<dir>)."
        )
    ]


def _run_phases(
    adapter: BackendAdapter,
    request: EvalRequest,
    wl: Workload,
    workdir: Path,
    inv: Invocation,
    venv: Venv | None = None,
    runner: PhaseRunner | None = None,
) -> BackendRun:
    """Write the generated native config files, run each phase with ``runner`` (by default as a
    process of this machine), and parse the output. Every phase's stdout and stderr are kept under
    ``workdir/_logs`` (``phase-<n>.stdout.log`` and ``.stderr.log``), whether it succeeded or not:
    what the evaluator printed is what to read when a result looks wrong. They hold whatever the
    evaluator printed, secrets included if it echoes them. A runner that is cancelled makes this
    raise :py:class:`~quark_eval.phase_runner.PhaseCancelled`."""
    runner = runner or HostPhaseRunner()
    logs = workdir / _PHASE_LOGS
    shutil.rmtree(logs, ignore_errors=True)  # none of an earlier run's
    logs.mkdir(parents=True)
    for number, phase in enumerate(inv.phases, 1):
        phase.stage()
        stderr_log = logs / f"phase-{number}.stderr.log"
        extra = {**inv.env, **phase.env, **wl.backend_env}
        proc = runner.run(
            phase,
            cwd=inv.cwd,
            # The user's env wins; a container gets its runner's environment, not this machine's.
            env=(
                runner.container_environment(extra)
                if isinstance(runner, DockerPhaseRunner)
                else _merge_env(extra, venv)
            ),
            stdout_log=logs / f"phase-{number}.stdout.log",
            stderr_log=stderr_log,
        )
        if proc.returncode != 0:
            # Two-tier error model: the broker checked every workload up front; anything the
            # backend rejects at run time is its own error, relayed verbatim. The real message
            # is on the LAST lines (tracebacks put it at the tail), and some backends print
            # fatal errors to stdout — so prefer stderr tail, fall back to stdout.
            lines = (proc.stderr.strip() or proc.stdout.strip() or "(no output)").splitlines()
            tail = "\n".join(lines[-15:])
            return BackendRun(
                backend={"name": wl.backend},
                status=RunStatus.FAILED,
                error=f"backend '{wl.backend}' exited {proc.returncode}:\n{tail}",
                provenance={"phase_logs": str(logs)},
                raw_backend_output_ref=str(stderr_log),
            )
    run = adapter.parse_output(request, wl, workdir)
    run.provenance["phase_logs"] = str(logs)
    return run


def _interrupted(run: BackendRun, reason: str) -> BackendRun:
    """``run``, made ``interrupted`` by the loss of its server: whatever the backend reported is
    no score of the model, so its results and extensions are dropped; its status and error stay in
    ``provenance`` (``backend_status``, ``backend_error``), and its native output stays at
    ``raw_backend_output_ref``, for whoever looks into it."""
    provenance = dict(run.provenance)
    if run.status != RunStatus.INTERRUPTED:
        provenance["backend_status"] = RunStatus(run.status).value
        if run.error:
            provenance["backend_error"] = run.error
    return run.model_copy(
        update={
            "status": RunStatus.INTERRUPTED,
            "error": reason,
            "results": [],
            "extensions": {},
            "provenance": provenance,
        }
    )


def _record(
    run: BackendRun,
    planned: PlannedWorkload,
    interpreters: _Interpreters,
    server: dict[str, Any] | None = None,
    server_pin: Pin | None = None,
    manifest: ExtensionManifest | None = None,
    runner: PhaseRunner | None = None,
    *,
    depends_on: dict[str, dict[str, Any]] | None = None,
) -> BackendRun:
    """Name the run after its workload's ``id``, and note in its provenance what the backend's
    own record can't show: what it ran from (``env_spec``, the interpreter, and ``environment``,
    see ``RanFrom``; ``backend.version`` from it when the backend reports none), an interpreter
    other than its managed venv, the workload's unvalidated ``extra_args``, which were part of the
    command that ran, and the server quark-eval launched for it (``server``: its runtime, what it
    ran from, its log), so a run with several launched services records each one with the runs
    that used it, the services its service depends on (``depends_on``: each one's record, as a
    dependency can shape the results without any workload using it), and how each layer of the
    run is pinned (``pins``, see ``_settle_pins``). A backend whose interpreter could not be
    made usable ran nothing to record. A backend that ran in containers (its ``runner``, a
    ``DockerPhaseRunner``) records the environment they got and what else they were given
    (``DockerPhaseRunner.record``)."""
    run.id = planned.id
    image = interpreters.image(planned.interpreter)
    if interpreters.ready(planned.interpreter):
        container = runner if isinstance(runner, DockerPhaseRunner) else None
        environ = None if container is None else container.container_environment(planned.workload.backend_env)
        ran_from = RanFrom.backend(
            planned.interpreter,
            planned.workload.backend_env,
            planned.invocation,
            image=image,
            environ=environ,
            labels=None if container is None else container.labels,
        )
        logs = planned.workdir / _PHASE_LOGS
        environment = ran_from.record(logs / "installed.txt", logs / "environment.txt")
        if container is not None:
            environment.update(container.record())
        run.provenance["env_spec"] = str(planned.interpreter.python)
        run.provenance["environment"] = environment
        main = ran_from.main_package
        if run.backend.get("version") in (None, "?") and main in environment.get("versions", {}):
            run.backend["version"] = environment["versions"][main]
    if server is not None:
        run.provenance["server"] = server
    if depends_on:  # what its service needed ready, launched or checked: it can shape the results
        run.provenance["depends_on"] = depends_on
    if planned.interpreter.own:
        run.provenance["unmanaged_interpreter"] = str(planned.interpreter.python)
    if planned.workload.extra_args:
        run.provenance["extra_args"] = list(planned.workload.extra_args)
    harness_pin = image.pin() if image is not None and image.id else None
    run.provenance["pins"] = _settle_pins(run, planned, server_pin, manifest, harness_pin)
    return run


def _settle_pins(
    run: BackendRun,
    planned: PlannedWorkload,
    server_pin: Pin | None,
    manifest: ExtensionManifest | None,
    harness_pin: Pin | None = None,
) -> dict[str, dict[str, Any]]:
    """``provenance.pins``: the pins declared before the run, with what was observed merged in: the
    server's pin as it ran, the image a backend ran in (``harness_pin``), the ``ext`` bundle's digest
    as it is now (an edit since the plan is caught: the declared digest no longer matches) and what
    the backend observed, layer by layer,
    so one bad observation does not drop the others. A completed run whose backend declared a
    ``lock``, ``ref`` or ``digest`` and returned no value for it, or observed something it did not
    declare, fails: a pin that cannot be read from the result must not look like one. A run that
    had not completed (``failed``, ``interrupted``) keeps its status, and the pin problem is added
    to its error."""
    table = planned.pins
    problems: list[str] = []
    found = ((Layer.SERVER, server_pin), (Layer.HARNESS, harness_pin))
    observed: dict[Layer, Pin] = {layer: pin for layer, pin in found if pin is not None}
    if manifest is not None and Layer.EXTENSIONS in table:
        observed[Layer.EXTENSIONS] = Pin.digest(f"sha256:{manifest.digest()}")
    for layer, pin in observed.items():
        try:
            table = table.merged({layer: pin}, allowed=Layer.core_layers())
        except PinError as exc:
            problems.append(str(exc))
    for key, pin in run.observed_pins.items():
        try:
            table = table.merged({key: pin})
        except PinError as exc:
            problems.append(str(exc))
    if run.status == RunStatus.COMPLETED:
        try:
            table = table.settled()
        except PinError as exc:
            problems.append(str(exc))
    if problems:
        run.status = RunStatus.FAILED if run.status == RunStatus.COMPLETED else run.status
        run.error = "; ".join(part for part in (run.error, f"pins: {'; '.join(problems)}") if part)
    return table.record()


def _warnings(planned: PlannedWorkload) -> list[QuarkEvalWarning]:
    """What to say about a workload before it runs: what its backend says (``Invocation.warnings``),
    an optional extra its venv is built without (``ReducedBuildWarning``), unchecked ``extra_args``,
    an interpreter other than its pinned venv, and, in such an interpreter, an evaluator other than
    the one its ``args`` were checked against."""
    found: list[QuarkEvalWarning] = list(planned.invocation.warnings)
    found += [left_out.warning(planned.backend) for left_out in planned.interpreter.left_out]
    if planned.workload.extra_args:
        found.append(_unvalidated(planned.workload))
    image = planned.interpreter.image
    if image is not None:
        found.append(
            ImageEnvironmentWarning(
                f"backend '{planned.backend}' runs in a container of {image} with the image's own Python and "
                "packages (runtime.environment: image), not its pinned quark-eval venv: the run records the "
                "image's digest and what it has installed, but this run may not be reproducible."
            )
        )
    elif not planned.interpreter.managed:
        found.append(_unmanaged(planned.backend, planned.interpreter))
        if why := unchecked(planned.adapter, planned.interpreter.python):
            found.append(EvaluatorMismatchWarning(why))
    return found


class _ImageWorkload:
    """A workload whose backend runs in a container of an image, with the image's own Python and
    packages (``workloads[].runtime: {kind: docker, environment: image}``; design: container
    customization, section 4.2): what the plan and the run do differently for it.

    Args:
        workload: The workload.
        image: The image its backend runs in.
    """

    PYTHON: ClassVar[Path] = Path("python")
    """Its interpreter: the image's ``python``, on the image's ``PATH``."""
    PACKAGE_DIR: ClassVar[Path] = Path(__file__).resolve().parent
    """quark-eval's own package, mounted read-only: a phase may run one of its scripts by path
    (lm-eval's ONNX launcher)."""

    def __init__(self, workload: Workload, image: str) -> None:
        self.workload = workload
        self.image = image

    @classmethod
    def of(cls, wl: Workload) -> _ImageWorkload | None:
        """``wl`` when its backend runs in a container with the image's own packages, else None."""
        runtime = wl.runtime
        if isinstance(runtime, DockerRuntimeSpec) and runtime.environment == "image":
            return cls(wl, runtime.image)
        return None

    @contextmanager
    def building(self) -> Iterator[None]:
        """While the workload is built: its backend's interpreter is the image's ``python``, whatever
        ``QUARK_EVAL_<BACKEND>_PYTHON`` or its venv says (``pin_interpreters``)."""
        with pin_interpreters({self.workload.backend: self.PYTHON}):
            yield

    def check(self, adapter: BackendAdapter, svc: ServiceConfig | None) -> None:
        """Refuse what the container cannot do here, before any work.

        Raises:
            UnsupportedError: on a host or with a docker daemon it cannot run on, or when the
                backend runs its model on a GPU in its own process, from an in-process service (the
                container gets no GPU yet).
            ConfigError: when ``QUARK_EVAL_<BACKEND>_PYTHON`` is set for the backend.
        """
        wl = self.workload
        try:
            self.runner_for_checks().check_host()
        except ValueError as exc:
            raise UnsupportedError(f"workload '{wl.id}': {exc}") from None
        if not daemon_is_local():
            raise UnsupportedError(
                f"workload '{wl.id}': the docker CLI talks to a daemon on another machine ({DockerCli.endpoint()}, "
                "from DOCKER_HOST or the selected docker context), but a backend's container mounts this machine's "
                "files (its working directory, the output directory)."
            )
        var = override_var(wl.backend)
        if os.environ.get(var):
            raise ConfigError(
                f"{var} is set, but workload '{wl.id}' runs backend '{wl.backend}' in a container of {self.image}, "
                "with the image's own python: the variable names an interpreter of this machine, which changes "
                "nothing there. Unset it, or use runtime: {kind: subprocess} to run the backend in that interpreter."
            )
        self.check_gpus()

    def check_gpus(self) -> None:
        """The GPUs its containers get (``runtime.gpus``, else every one the process sees), checked
        as a launched server's are: this machine can pass them into a container
        (``GpuSupport.check_host``), the selection is one it can make (``check_selection``), the
        workload's ``env`` does not select them again, and every index is one the process sees.

        Raises:
            UnsupportedError: when this machine cannot pass its GPUs into a container.
            ConfigError: for a selection it cannot make, or one made twice.
        """
        wl, gpus = self.workload, self.gpus
        support = GpuSupport.for_accelerator(Accelerator.detect())
        support.check_host()
        try:
            support.check_selection(gpus)
            runner = self.runner_for_checks()
            runner.container_environment({})  # the variables that select them inside (ROCm)
            runner.container("").gpu_args(support.device_groups())  # the options that pass them (NVIDIA)
        except ValueError as exc:
            raise ConfigError(f"workload '{wl.id}': {exc}") from None
        twice = [name for name in support.selection_variables if name in wl.backend_env]
        if gpus is not None and twice:
            raise ConfigError(
                f"workload '{wl.id}': its env sets {', '.join(twice)} while runtime.gpus is set: both select the "
                "GPUs; keep one of them."
            )

    @property
    def gpus(self) -> list[int] | None:
        """``runtime.gpus``: the GPUs its containers get, or None for every one the process sees."""
        runtime = self.workload.runtime
        return runtime.gpus if isinstance(runtime, DockerRuntimeSpec) else None

    def runner_for_checks(self) -> DockerPhaseRunner:
        """A runner of the workload with nothing mounted, for what depends on the config alone."""
        return DockerPhaseRunner(
            self.workload.id or "",
            self.image,
            gpu_support=GpuSupport.for_accelerator(Accelerator.detect()),
            gpus=self.gpus,
        )

    def check_extensions(self, manifest: ExtensionManifest | None) -> None:
        """Refuse ``ext`` extensions the backend cannot load from the image: those it finds through
        entry points need the bundle installed into its environment, and nothing is built on this
        machine for an image (a compiled one would not load in another). Files-only ones are mounted.

        Raises:
            ConfigError: naming the extensions that register through entry points.
        """
        entries = manifest.installed_for(self.workload.backend) if manifest is not None else []
        if entries:
            names = ", ".join(f"{e.name} ({e.kind})" for e in entries)
            raise ConfigError(
                f"workload '{self.workload.id}' runs backend '{self.workload.backend}' with the packages of image "
                f"{self.image} (runtime.environment: image), but extensions {names} register through entry points, "
                "which need the bundle installed into its environment. Build the bundle into the image, or run "
                "the workload with its managed venv."
            )

    @property
    def spec(self) -> DockerRuntimeSpec:
        """The workload's ``runtime``."""
        runtime = self.workload.runtime
        assert isinstance(runtime, DockerRuntimeSpec)  # of() checked
        return runtime

    def own_mounts(self, request: EvalRequest, planned: PlannedWorkload) -> list[Mount]:
        """What quark-eval mounts itself, each at its own path, because the feature cannot work
        without it: the output directory (with the workload's working directory and the configs
        quark-eval writes, read-write; either one outside it on its own) and :py:attr:`PACKAGE_DIR`,
        read-only. Everything else is ``runtime.volumes``'s (:py:meth:`check_inputs`)."""
        output = Path(request.output_dir).resolve()
        mounts = [Mount(str(output), str(output), "rw", "the output directory")]
        for path in (
            planned.workdir.resolve(),
            *([Path(planned.invocation.cwd).resolve()] if planned.invocation.cwd else []),
        ):
            if not any(path.is_relative_to(Path(m.host)) for m in mounts):
                mounts.append(Mount(str(path), str(path), "rw", "the working directory"))
        mounts.append(Mount(str(self.PACKAGE_DIR), str(self.PACKAGE_DIR), "ro", "quark-eval's package"))
        return mounts

    def mounts(self, request: EvalRequest, planned: PlannedWorkload) -> list[Mount]:
        """Every mount of its containers: quark-eval's own (:py:meth:`own_mounts`), then ``runtime.volumes``."""
        return [*self.own_mounts(request, planned), *self.spec.user_mounts()]

    def check_mounts(self, request: EvalRequest, planned: PlannedWorkload) -> None:
        """What ``runtime.volumes`` cannot mount, as for a launched server (``DockerRuntime.check_mounts``).

        Raises:
            ConfigError: when a host path does not exist, which Docker would create as an empty
                directory and mount, or a container path is one quark-eval mounts itself.
        """
        wl = self.workload
        own = {mount.container: mount for mount in self.own_mounts(request, planned)}
        for mount in self.spec.user_mounts():
            if not os.path.exists(mount.host):
                raise ConfigError(
                    f"workload '{wl.id}': runtime.volumes mounts {mount.host} ({mount.volume!r}), which does not "
                    "exist on this machine: Docker would create it as an empty directory and mount that."
                )
            if mount.container in own:
                raise ConfigError(
                    f"workload '{wl.id}': runtime.volumes mounts {mount.volume!r} at {mount.container}, where "
                    f"quark-eval mounts {own[mount.container].source} itself: a container path takes one mount."
                )

    def check_inputs(self, request: EvalRequest, planned: PlannedWorkload, manifest: ExtensionManifest | None) -> None:
        """quark-eval's own inputs that its containers would not see, refused before any work: the
        Hugging Face caches the container's environment names (``HF_HOME`` and ``HF_HUB_CACHE``,
        from this machine's environment, ``runtime.env`` or the workload's ``env``), the local model
        directory of its service, and the ``ext`` bundle. A backend checks the paths its own
        arguments name in its ``check`` (``DockerRuntimeSpec.missing_volume``, the one rule).

        Raises:
            ConfigError: naming the path and the ``runtime.volumes`` entry that would mount it.
        """
        own = self.own_mounts(request, planned)
        inv, wl = planned.invocation, self.workload
        wanted: dict[str, tuple[str, str]] = {}  # path -> (mode, what it is)
        runner = self.runner_for_checks()
        for phase in inv.phases:
            env = runner.container_environment({**inv.env, **phase.env, **wl.backend_env})
            for name in ("HF_HOME", "HF_HUB_CACHE"):
                cache = env.get(name)
                if cache and os.path.isabs(cache) and os.path.isdir(cache):
                    wanted.setdefault(cache, ("rw", f"the Hugging Face cache {name} names"))
        model = getattr(getattr(request.service_for(wl), "engine", None), "model", None)
        if isinstance(model, str) and os.path.exists(model):
            wanted.setdefault(os.path.abspath(model), ("ro", "the service's model"))
        if manifest is not None:
            wanted.setdefault(str(manifest.root.resolve()), ("ro", "the ext bundle"))
        for path, (mode, what) in wanted.items():
            if entry := self.spec.missing_volume(path, mode, also=own):
                raise ConfigError(
                    f"workload '{wl.id}': {what}, {path}, is not in the backend's container; add {entry!r} to "
                    "runtime.volumes."
                )

    def labels(self, request: EvalRequest) -> dict[str, str]:
        """The labels its containers get: the run's ``containers.labels``, then ``runtime.labels``,
        which wins for a key both set."""
        return {**self._run_labels(request), **self.spec.labels}

    def replaced_labels(self, request: EvalRequest) -> list[dict[str, str]]:
        """Each label ``runtime.labels`` takes over from ``containers.labels`` with another value:
        its ``key``, the run's value (``containers``) and the one the containers got (``runtime``)."""
        run_wide = self._run_labels(request)
        return [
            {"key": key, "containers": run_wide[key], "runtime": value}
            for key, value in self.spec.labels.items()
            if key in run_wide and run_wide[key] != value
        ]

    @staticmethod
    def _run_labels(request: EvalRequest) -> dict[str, str]:
        return dict(request.containers.labels) if request.containers else {}

    def warnings(self, request: EvalRequest) -> list[QuarkEvalWarning]:
        """A label ``runtime.labels`` takes over from ``containers.labels`` is a warning, as for a
        launched server."""
        return [
            OverrideReplacedWarning(
                f"workload '{self.workload.id}': runtime.labels.{r['key']}={r['runtime']!r} replaces "
                f"containers.labels.{r['key']}={r['containers']!r} on its containers."
            )
            for r in self.replaced_labels(request)
        ]

    def runner(
        self,
        request: EvalRequest,
        planned: PlannedWorkload,
        image_id: str | None = None,
    ) -> DockerPhaseRunner:
        """The runner of the workload's phases, its own: a cancel stops its phases only. Its
        containers run ``image_id``, the image the run pulled, when given: the tag may move meanwhile."""
        return DockerPhaseRunner(
            planned.id,
            image_id or self.image,
            self.mounts(request, planned),
            self.labels(request),
            replaced_labels=self.replaced_labels(request),
            gpu_support=GpuSupport.for_accelerator(Accelerator.detect()),
            gpus=self.gpus,
            shm_size=self.spec.shm_size,
        )


def _merge_env(extra: dict[str, str], venv: Venv | None = None) -> dict[str, str]:
    env = ProcessEnvironment(venv=venv).environ()
    env.update(extra)
    return env


_PHASE_LOGS = "_logs"  # under a backend's workdir: each phase's stdout and stderr


class _Interpreters:
    """The interpreters one run's workloads use, each made usable once: workloads of one backend
    share theirs, so its venv is built, or its override checked (which starts it), only once. A
    failure is kept too, and fails each of those workloads with the same error."""

    def __init__(self, labels: Mapping[str, str] | None = None) -> None:
        self._ready: dict[tuple[object, ...], Path | RuntimeError | OSError] = {}
        self._images: dict[str, DockerImage] = {}
        self._labels = dict(labels or {})  # the run's containers.labels, for the images' own containers

    def ensure(self, env: EnvSpec) -> Path:
        key = self._key(env)
        if key not in self._ready:
            try:
                if env.image is not None:
                    self._pull(env.image)
                self._ready[key] = env.ensure()
            except (RuntimeError, OSError) as exc:
                self._ready[key] = exc
        ready = self._ready[key]
        if isinstance(ready, Path):
            return ready
        raise ready

    def ready(self, env: EnvSpec) -> bool:
        """Whether ``env``'s interpreter was made usable for this run."""
        return isinstance(self._ready.get(self._key(env)), Path)

    def image(self, env: EnvSpec) -> DockerImage | None:
        """The image ``env`` runs in, as this run pulled it; None for a process of this machine or an
        image not pulled."""
        return self._images.get(env.image) if env.image is not None else None

    def _pull(self, image: str) -> None:
        """Pull ``image``, once per run."""
        if image not in self._images:
            pulled = DockerImage(image, self._labels)
            pulled.ensure()
            self._images[image] = pulled

    @staticmethod
    def _key(env: EnvSpec) -> tuple[object, ...]:
        # The image too: two workloads of one backend in two images are two environments.
        return (env.backend, env.python, env.lock, env.accelerator, env.extras, env.packages, env.cache, env.image)


def _with_extra_args(wl: Workload, inv: Invocation) -> Invocation:
    """Append the workload's ``extra_args`` to the phases that take them."""
    if not wl.extra_args:
        return inv
    targets = [phase for phase in inv.phases if phase.takes_extra_args]
    if not targets:
        raise ConfigError(f"backend '{wl.backend}' takes no extra_args.")
    for phase in targets:
        phase.argv = [*phase.argv, *wl.extra_args]
    return inv
