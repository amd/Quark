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
import hashlib
import json
import logging
import os
import shutil
import subprocess
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeAlias

from .backend import BackendAdapter, EnvSpec, Invocation
from .config import DockerRuntimeSpec, Engine, EvalRequest, ServiceConfig, Workload, engines
from .docker_runtime import daemon_is_local
from .endpoint import ClientNetwork, ServedEndpoint
from .envs import ProcessEnvironment, Venv, override_var, pin_interpreters
from .errors import (
    ConfigError,
    EvaluatorMismatchWarning,
    InterpreterChangedWarning,
    OutputDirInUseWarning,
    PinError,
    QuarkEvalError,
    QuarkEvalWarning,
    UnmanagedInterpreterWarning,
    UnsupportedError,
    UnvalidatedArgsWarning,
)
from .extensions import ExtensionInstaller, ExtensionManifest
from .host import HostSupport
from .pins import CorePins, Layer, Pin, PinTable
from .planning import Plan, PlannedWorkload
from .provenance import RanFrom, machine, quark_eval_variables
from .registry import BackendRegistry
from .result import BackendRun, QuarkResult
from .servers import LaunchedServers
from .upstream import unchecked

_Built: TypeAlias = tuple[Workload, BackendAdapter, Path, Invocation, EnvSpec]
"""A workload ready to run: its adapter, working directory, native invocation and interpreter."""

log = logging.getLogger("quark_eval")


class RunOrchestrator:
    def __init__(self, registry: BackendRegistry | None = None) -> None:
        self.registry = registry or BackendRegistry()

    def plan(self, request: EvalRequest) -> Plan:
        """Check every workload and build every invocation, before any of it runs: an error
        here means nothing ran and no venv was built. Logs the plan and what the overrides
        changed, and issues the warnings it records in the plan."""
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
        request = request.with_endpoints(servers.placeholders())
        built = [
            (wl, adapter, *self._built(wl, request, adapter))
            for wl, adapter in zip(request.workloads, adapters, strict=True)
        ]
        try:
            manifest = ExtensionManifest.load(request.ext) if request.ext else None
        except (OSError, ValueError) as exc:
            raise ConfigError(f"ext {request.ext}: {exc}") from exc

        planned = tuple(
            self._planned(wl, adapter, workdir, inv, manifest, request.service_for(wl))
            for wl, adapter, workdir, inv in built
        )
        planned = tuple(dataclasses.replace(p, pins=self._pins(request, p, servers, manifest)) for p in planned)
        # Planning runs nothing, but rejects an interpreter override a run would reject, as far
        # as the file system shows (a missing or non-executable interpreter, a Python 2 venv).
        for p in planned:
            p.interpreter.check_override()
        raised = (
            *(warning for p in planned for warning in _warnings(p)),
            *server_warnings,
            *self._loopback_warnings(request, adapters),
            *_interpreter_changes(request, planned, servers),
            *_output_dir_in_use(Path(request.output_dir)),
        )
        # The request's own warnings were issued when it was built; the plan keeps them all.
        plan = Plan(request, planned, (*request.warnings, *raised), manifest, servers or None)
        log.info("%s", plan.overview())
        if plan.changes:
            log.info("%s", plan.changes_text())
        for warning in raised:
            warnings.warn(warning, stacklevel=3)
        return plan

    def run(self, plan: Plan) -> QuarkResult:
        """Run a plan: each workload in order, a failure recorded as a failed run while the
        others still run. Writes the effective config and the result file into the plan's
        ``output_dir``.

        A run has three phases, so that a broken environment fails in seconds with the GPUs free:

        1. Prepare every workload's backend: its venv, and the ``ext`` extensions installed into
           it (:py:meth:`_prepare`). A failure here fails that workload alone; the others still run.
        2. Prepare every server that a workload which did not fail uses: the engine's venv, the
           image pull (:py:meth:`LaunchedServers.prepare`). A server that only failed workloads use
           is not prepared or started. A server that cannot be prepared raises
           :py:class:`~quark_eval.errors.ServerStartError` before any server starts, and nothing runs.
        3. Start the servers, run the workloads against them, and stop the servers however the
           run ends. A server that does not start raises ``ServerStartError``.

        A run that raises ``ServerStartError`` writes no result file (the snapshot and the server
        logs stay). When the run launches servers, a SIGTERM from the first phase on unwinds it as
        ``SystemExit(143)``, so a venv build or an image pull in progress is stopped with it and
        every started server is stopped.

        Raises:
            ServerStartError: when a server cannot be prepared or does not start.
        """
        guard = LaunchedServers._unwinding_on_sigterm() if plan.servers else contextlib.nullcontext()
        with guard:
            return self._run_in_phases(plan)

    def _run_in_phases(self, plan: Plan) -> QuarkResult:
        """The body of :py:meth:`run`, inside its SIGTERM guard."""
        # The run's inputs, written before anything runs: every planned server's interpreter, used or not.
        unmanaged = {p.backend: str(p.interpreter.python) for p in plan.workloads if not p.interpreter.managed}
        if plan.servers:
            unmanaged.update(plan.servers.unmanaged_interpreters())
        snapshot = plan.request.write_snapshot(plan.output_dir, unmanaged)
        log.info("effective config in %s", snapshot)
        installer, interpreters = ExtensionInstaller(), _Interpreters()
        # Read before anything runs: a hung tool then delays the start, never a finished result.
        provenance = {"machine": machine()} if self._ran_here(plan.request) else {}
        # Phase 1. TODO(resume, #130/#133): skip the workloads whose finished result is reused.
        failed = [self._prepare(plan, planned, installer, interpreters) for planned in plan.workloads]
        # The servers this run uses: those of the workloads that did not fail.
        servers = (plan.servers or LaunchedServers({})).only(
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
                runs = []
                for planned, error in zip(plan.workloads, failed, strict=True):
                    if error is not None:
                        runs.append(_record(error, planned, interpreters, manifest=plan.manifest))
                        continue
                    live = self._live(request, planned, plan)
                    run = self._run_one(request, live)
                    name = request.service_name_for(planned.workload)
                    server, pin = servers.provenance(name), servers.pin(name)
                    runs.append(_record(run, live, interpreters, server, pin, plan.manifest))
        else:
            request = plan.request
            runs = [
                _record(error or self._run_one(request, planned), planned, interpreters, manifest=plan.manifest)
                for planned, error in zip(plan.workloads, failed, strict=True)
            ]
        result = QuarkResult(
            config={
                "output_dir": plan.request.output_dir,
                "eval_request_ref": str(snapshot),
                "config_hash": plan.request.config_hash(),
                "quark_eval_variables": quark_eval_variables(),
            },
            model=_primary_service(request, servers),
            provenance=provenance,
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

    def _checked(self, wl: Workload, request: EvalRequest) -> BackendAdapter:
        adapter = self.registry.resolve(wl.backend)
        with _backend_step():
            self._validate(wl, request, adapter)
        return adapter

    @staticmethod
    def _built(wl: Workload, request: EvalRequest, adapter: BackendAdapter) -> tuple[Path, Invocation]:
        workdir = request.workdir_for(wl)
        with _backend_step():
            inv = adapter.build_invocation(request, wl, workdir)
        return workdir, _with_extra_args(wl, inv)

    @staticmethod
    def _planned(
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
        return PlannedWorkload(wl, adapter, inv, workdir, adapter.native_env(wl, svc), error)

    @staticmethod
    def _pins(
        request: EvalRequest, planned: PlannedWorkload, servers: LaunchedServers, manifest: ExtensionManifest | None
    ) -> PinTable:
        """How each layer of ``planned``'s run is pinned, as far as is known before it runs: the
        layers the core knows, then the ones its backend declares (checked: exactly its ``layers``)."""
        wl = planned.workload
        with _backend_step():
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
                declared = adapter.client_networks(wl)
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
            for network in adapter.client_networks(wl):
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
        """The servers ``request``'s workloads use, logging under ``<output_dir>/logs``. Each
        runtime declares the hosts it does not run on, as a backend does (``HostSupport``): one
        that does not run here fails now, before any work, dry runs included."""
        try:
            servers = LaunchedServers.for_request(request, Path(request.output_dir) / "logs", client_networks)
            HostSupport.check_all(list(servers.servers.values()))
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
            live = self._planned(wl, planned.adapter, workdir, inv, plan.manifest, request.service_for(wl))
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
            return BackendRun(backend={"name": wl.backend}, status="failed", error=planned.error)
        try:
            python = interpreters.ensure(planned.interpreter)
            if plan.manifest is not None:
                installer.install(plan.manifest, python, wl.backend)
        except (RuntimeError, OSError) as exc:
            return BackendRun(backend={"name": wl.backend}, status="failed", error=str(exc))
        log.info("backend '%s': environment ready", wl.backend)
        return None

    @staticmethod
    def _run_one(request: EvalRequest, planned: PlannedWorkload) -> BackendRun:
        """Run a workload :py:meth:`_prepare` prepared, against ``request``'s endpoints. A phase that
        cannot start, or output the backend cannot parse, fails this workload alone: the others
        still run, and the result is still written.

        Args:
            request: The request, with the live endpoints of the servers.
            planned: The prepared workload.

        Returns:
            The workload's run, ``failed`` with the error when it could not run.
        """
        wl = planned.workload
        log.debug("running %s (%d phase(s))", planned.id, len(planned.phases))
        try:
            run = _run_phases(
                planned.adapter, request, wl, planned.workdir, planned.invocation, planned.interpreter.managed_venv
            )
        except Exception as exc:  # whatever the backend's code raises: an adapter is not ours to trust
            log.debug("workload %s failed", planned.id, exc_info=True)
            logs = planned.workdir / _PHASE_LOGS
            return BackendRun(
                backend={"name": wl.backend},
                status="failed",
                error=f"backend '{wl.backend}' failed: {type(exc).__name__}: {exc}",
                provenance={"phase_logs": str(logs)} if logs.is_dir() else {},
            )
        run.backend["argv_sha256"] = _argv_sha256(planned.invocation)
        return run

    def _validate(self, wl: Workload, request: EvalRequest, adapter: BackendAdapter) -> None:
        # Every part of the workload's combination that declares its hosts: its backend here, first;
        # its launched service's runtime once _servers builds it; its engine adapter as it lands.
        HostSupport.check_all([adapter])
        svc = request.service_for(wl)
        adapter.check(wl, svc)
        caps = adapter.capabilities()
        if caps.needs_url and (svc is None or svc.in_process):
            raise ConfigError(
                f"backend '{wl.backend}' requires a served endpoint "
                f"(services['{wl.service or '<default>'}'] must be an api service or a server quark-eval "
                "launches, e.g. runtime.kind: docker); none provided."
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


def _primary_service(request: EvalRequest, servers: LaunchedServers | None = None) -> dict[str, Any]:
    """Echo the resolved endpoint into the output header (first service, or the one
    the sole workload uses). Best-effort provenance, not a merge across services.

    Only a server this run started is described: its ``url``, and how it ran (``server``: its
    runtime, image and image digest, log). When the service is one quark-eval launches and that
    server was not started (every workload that uses it failed to prepare), only ``{id, source}``
    is given: there is no URL it answered at, and no log of a run that never happened. Every run
    records the server it used in its own provenance.

    Args:
        request: The request; with live endpoints when a server started.
        servers: The servers this run started (or would have: the ones that workloads which did
            not fail use); None when it launches none.
    """
    if not request.services:
        return {}
    name = None
    if request.workloads:
        name = request.service_name_for(request.workloads[0])
        svc = request.service_for(request.workloads[0])
        endpoint = request.endpoint_for(request.workloads[0]) if svc is not None else None
    else:
        svc = next(iter(request.services.values()))
        endpoint = svc.endpoint
    if svc is None:
        return {}
    server = servers.provenance(name) if servers else None
    # A launched service's endpoint is a placeholder until its server starts.
    answered = server is not None or not svc.managed
    url = endpoint.url if isinstance(endpoint, ServedEndpoint) and answered else None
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
        p.backend: ("backend", None if p.interpreter.managed else p.interpreter.python, p.interpreter.python)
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


def _output_dir_in_use(out_root: Path) -> list[OutputDirInUseWarning]:
    """A warning when ``out_root`` already holds a file (an earlier run's, or anyone's)."""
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
) -> BackendRun:
    """Write the generated native config files, run each phase, and parse the output. Every
    phase's stdout and stderr are kept under ``workdir/_logs`` (``phase-<n>.stdout.log`` and
    ``.stderr.log``), whether it succeeded or not: what the evaluator printed is what to read
    when a result looks wrong. They hold whatever the evaluator printed, secrets included if it
    echoes them."""
    logs = workdir / _PHASE_LOGS
    shutil.rmtree(logs, ignore_errors=True)  # none of an earlier run's
    logs.mkdir(parents=True)
    for number, phase in enumerate(inv.phases, 1):
        phase.stage()
        proc = subprocess.run(
            phase.argv,
            cwd=inv.cwd,
            env=_merge_env({**inv.env, **phase.env, **wl.env}, venv),  # the user's env wins
            capture_output=True,
            encoding="utf-8",  # every backend runs in UTF-8 mode (ProcessEnvironment)
            errors="replace",
        )
        stderr_log = logs / f"phase-{number}.stderr.log"
        (logs / f"phase-{number}.stdout.log").write_text(proc.stdout, encoding="utf-8")
        stderr_log.write_text(proc.stderr, encoding="utf-8")
        if proc.returncode != 0:
            # Two-tier error model: the broker checked every workload up front; anything the
            # backend rejects at run time is its own error, relayed verbatim. The real message
            # is on the LAST lines (tracebacks put it at the tail), and some backends print
            # fatal errors to stdout — so prefer stderr tail, fall back to stdout.
            lines = (proc.stderr.strip() or proc.stdout.strip() or "(no output)").splitlines()
            tail = "\n".join(lines[-15:])
            return BackendRun(
                backend={"name": wl.backend},
                status="failed",
                error=f"backend '{wl.backend}' exited {proc.returncode}:\n{tail}",
                provenance={"phase_logs": str(logs)},
                raw_backend_output_ref=str(stderr_log),
            )
    run = adapter.parse_output(request, wl, workdir)
    run.provenance["phase_logs"] = str(logs)
    return run


def _argv_sha256(inv: Invocation) -> str:
    """SHA-256 of the command that ran: every phase's argv, in order and as run (``extra_args``
    and extension flags included), and the files quark-eval wrote for it, which an argv such as
    ``nel eval run nemo_eval.yaml`` only names."""
    digest = hashlib.sha256()
    for phase in inv.phases:
        files = sorted((str(path), text) for path, text in phase.generated_files.items())
        digest.update(json.dumps([phase.argv, files]).encode())
    return digest.hexdigest()


def _record(
    run: BackendRun,
    planned: PlannedWorkload,
    interpreters: _Interpreters,
    server: dict[str, Any] | None = None,
    server_pin: Pin | None = None,
    manifest: ExtensionManifest | None = None,
) -> BackendRun:
    """Name the run after its workload's ``id``, and note in its provenance what the backend's
    own record can't show: what it ran from (``env_spec``, the interpreter, and ``environment``,
    see ``RanFrom``; ``backend.version`` from it when the backend reports none), an interpreter
    other than its managed venv, the workload's unvalidated ``extra_args``, which were part of the
    command that ran, and the server quark-eval launched for it (``server``: its runtime, what it
    ran from, its log), so a run with several launched services records each one with the runs
    that used it, and how each layer of the run is pinned (``pins``, see ``_settle_pins``). A backend
    whose interpreter could not be made usable ran nothing to record."""
    run.id = planned.id
    if interpreters.ready(planned.interpreter):
        ran_from = RanFrom.backend(planned.interpreter, planned.workload.env, planned.invocation)
        logs = planned.workdir / _PHASE_LOGS
        environment = ran_from.record(logs / "installed.txt", logs / "environment.txt")
        run.provenance["env_spec"] = str(planned.interpreter.python)
        run.provenance["environment"] = environment
        main = ran_from.main_package
        if run.backend.get("version") in (None, "?") and main in environment.get("versions", {}):
            run.backend["version"] = environment["versions"][main]
    if server is not None:
        run.provenance["server"] = server
    if not planned.interpreter.managed:
        run.provenance["unmanaged_interpreter"] = str(planned.interpreter.python)
    if planned.workload.extra_args:
        run.provenance["extra_args"] = list(planned.workload.extra_args)
    run.provenance["pins"] = _settle_pins(run, planned, server_pin, manifest)
    return run


def _settle_pins(
    run: BackendRun, planned: PlannedWorkload, server_pin: Pin | None, manifest: ExtensionManifest | None
) -> dict[str, dict[str, Any]]:
    """``provenance.pins``: the pins declared before the run, with what was observed merged in: the
    server's pin as it ran, the ``ext`` bundle's digest as it is now (an edit since the plan is
    caught: the declared digest no longer matches) and what the backend observed, layer by layer,
    so one bad observation does not drop the others. A completed run whose backend declared a
    ``lock``, ``ref`` or ``digest`` and returned no value for it, or observed something it did not
    declare, fails: a pin that cannot be read from the result must not look like one. A run that
    had already failed keeps its status, and the pin problem is added to its error."""
    table = planned.pins
    problems: list[str] = []
    observed: dict[Layer, Pin] = {}
    if server_pin is not None:
        observed[Layer.SERVER] = server_pin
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
    if run.status == "completed":
        try:
            table = table.settled()
        except PinError as exc:
            problems.append(str(exc))
    if problems:
        run.status = "failed"
        run.error = "; ".join(part for part in (run.error, f"pins: {'; '.join(problems)}") if part)
    return table.record()


def _warnings(planned: PlannedWorkload) -> list[QuarkEvalWarning]:
    """What to say about a workload before it runs: unchecked ``extra_args``, an interpreter
    other than its pinned venv, and, in such an interpreter, an evaluator other than the one its
    ``args`` were checked against."""
    found: list[QuarkEvalWarning] = []
    if planned.workload.extra_args:
        found.append(_unvalidated(planned.workload))
    if not planned.interpreter.managed:
        found.append(_unmanaged(planned.backend, planned.interpreter))
        if why := unchecked(planned.adapter, planned.interpreter.python):
            found.append(EvaluatorMismatchWarning(why))
    return found


def _merge_env(extra: dict[str, str], venv: Venv | None = None) -> dict[str, str]:
    env = ProcessEnvironment(venv=venv).environ()
    env.update(extra)
    return env


_PHASE_LOGS = "_logs"  # under a backend's workdir: each phase's stdout and stderr


class _Interpreters:
    """The interpreters one run's workloads use, each made usable once: workloads of one backend
    share theirs, so its venv is built, or its override checked (which starts it), only once. A
    failure is kept too, and fails each of those workloads with the same error."""

    def __init__(self) -> None:
        self._ready: dict[tuple[object, ...], Path | RuntimeError | OSError] = {}

    def ensure(self, env: EnvSpec) -> Path:
        key = self._key(env)
        if key not in self._ready:
            try:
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

    @staticmethod
    def _key(env: EnvSpec) -> tuple[object, ...]:
        return (env.backend, env.python, env.lock, env.accelerator, env.packages, env.cache)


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
