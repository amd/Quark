# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""A ``Plan``: everything a run will do, checked and built, before anything runs.

``Evaluator.plan`` (``--dry-run``) returns it; ``Evaluator.run`` runs one. It holds the
validated request, the model servers the run launches, each workload's built invocation (the
exact commands, environment and generated files; built against a launched server's placeholder
endpoint, and again against its live one when it runs) and the warnings planning raised.
``str(plan)`` is the dry-run text.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .backend import BackendAdapter, EnvSpec, Invocation, Phase
from .command import Command
from .config import EvalRequest, Workload
from .endpoint import ServerNotUp
from .envs import InstallConsent
from .errors import InstallNotAcceptedError, QuarkEvalWarning
from .extensions import ExtensionManifest
from .overrides import Change, Secrets
from .pins import PinTable
from .planned_server import PlannedServers

if TYPE_CHECKING:
    from .resume import Resume
    from .servers import LaunchedServers


@dataclass(frozen=True)
class PlannedWorkload:
    """One workload, checked and built: its backend, the interpreter it runs in, its working
    directory and its ``invocation``. ``error`` is set when its extensions could not be wired
    in; the run then records it as failed and runs the others. ``served_at`` maps the base URL
    of the server quark-eval launches for it to the placeholder its ``argv_sha256`` takes instead
    (``Invocation.argv_sha256``); it is empty for a workload not bound to one."""

    workload: Workload
    adapter: BackendAdapter
    invocation: Invocation
    workdir: Path
    interpreter: EnvSpec
    error: str | None = None
    pins: PinTable = field(default_factory=PinTable)
    """How each layer of the run is pinned, as far as is known before it runs: the core's four
    layers and the ones its backend declares. A run completes it (``provenance.pins``)."""
    served_at: dict[str, str] = field(default_factory=dict)
    container: dict[str, str] = field(default_factory=dict)
    """What its backend's containers get, as a dry run shows it (``DockerPhaseRunner.describe``:
    every mount, the labels, the GPUs, the shared memory); empty for a process of this machine."""

    @property
    def id(self) -> str:
        assert self.workload.id is not None  # validation names every workload
        return self.workload.id

    @property
    def backend(self) -> str:
        return self.workload.backend

    @property
    def tasks(self) -> list[str]:
        return list(self.workload.tasks)

    @property
    def phases(self) -> list[Phase]:
        """The commands it runs, in order: each phase's ``argv``, ``env`` and ``generated_files``;
        ``invocation.cwd`` is where they run."""
        return self.invocation.phases

    @property
    def argv_sha256(self) -> str:
        """The hash a run of this workload records as ``backend.argv_sha256``: of every phase's
        argv and generated files, equal to the run's. For a workload bound to a server quark-eval
        launches, the plan is built against the server's placeholder URL and the run against its
        live one; the hash takes ``<server:NAME>`` in place of either, so it is the same in the
        plan, in every run on a ``port: auto`` server, and wherever the server was placed."""
        return self.invocation.argv_sha256(self.served_at)

    def commands(self) -> str:
        """This workload's part of the dry-run text."""
        named = f", workload '{self.id}'" if self.id != self.backend else ""
        if self.error is not None:
            return f"\n── dry-run: backend '{self.backend}'{named} ── cannot be prepared: {self.error}"
        inv = self.invocation
        lines = [f"\n── dry-run: backend '{self.backend}'{named} ── ({len(inv.phases)} phase(s), cwd={inv.cwd})"]
        runtime = self.workload.runtime
        if runtime is not None:
            image = getattr(runtime, "image", None)
            lines.append(f"  runtime: {getattr(runtime, 'kind', '?')}{f' (image {image})' if image else ''}")
        lines += [f"  container {key}: {value}" for key, value in self.container.items()]
        if self.workload.backend_env:
            shown = {k: _mask(k, v) for k, v in self.workload.backend_env.items()}
            lines.append(f"  env: {' '.join(f'{k}={v}' for k, v in shown.items())}")
        if self.pins:
            lines.append("  pins:")
            lines += [f"    {line}" for line in self.pins.lines()]
        for i, phase in enumerate(inv.phases, 1):
            for path, contents in phase.generated_files.items():
                lines.append(f"  [phase {i}] would write {path}:")
                lines += [f"      {line}" for line in contents.splitlines()]
            lines.append(f"  [phase {i}] argv: {' '.join(phase.argv)}")
        return "\n".join(lines)


@dataclass(frozen=True)
class Plan:
    """What a run of ``request`` will do: one ``PlannedWorkload`` per workload, in order."""

    request: EvalRequest
    workloads: tuple[PlannedWorkload, ...]
    warnings: tuple[QuarkEvalWarning, ...] = ()
    manifest: ExtensionManifest | None = None
    """The ``ext`` bundle the workloads were wired to, installed into their venvs by a run."""
    servers: PlannedServers = field(default_factory=PlannedServers)
    """The model servers the run launches (``runtime.kind: docker`` or ``subprocess``), as
    planned: ``plan.servers["main"]`` is the ``PlannedServer`` of service ``main``. A read-only
    mapping built when the plan is made, so it does not change when the run starts them; empty
    (and false) when the run launches none."""
    _launched: LaunchedServers | None = field(default=None, repr=False, compare=False)
    """The launchers a run of this plan starts and stops; None when it launches none. Internal:
    what to inspect is ``servers``."""
    resume: Resume | None = None
    """The records an earlier run left in ``output_dir``, and what this run does with each workload:
    run it, or reuse its finished run (``quark_eval.resume``)."""
    _env: dict[str, str] = field(default_factory=dict, repr=False, compare=False)
    """The environment variables that change this run's results, as it has them (``ComparedEnv``),
    a secret's as ``set``: the run's snapshot records them (``_env``) for a re-run to compare."""

    @property
    def changes(self) -> list[Change]:
        """What the overrides changed (``request.changes``)."""
        return self.request.changes

    @property
    def output_dir(self) -> Path:
        return Path(self.request.output_dir)

    def workload(self, id: str) -> PlannedWorkload:
        """The planned workload with this ``id``."""
        for planned in self.workloads:
            if planned.id == id:
                return planned
        raise KeyError(f"no workload {id!r}; ids: {[planned.id for planned in self.workloads]}")

    def overview(self) -> str:
        """One line per workload: backend (and id, when not the backend's name), the model and
        how it is reached, and the tasks."""
        lines = ["resolved plan"]
        for planned in self.workloads:
            wl = planned.workload
            svc = self.request.service_for(wl)
            where = self.where(self.request, wl)
            named = f" ({planned.id})" if planned.id != planned.backend else ""
            needs_url = "  [needs served url]" if planned.adapter.capabilities().needs_url else ""
            lines.append(
                f"  • {planned.backend + named:<8} → model={(svc and svc.id) or '?'}  via={where}  tasks={wl.tasks}"
                + needs_url
            )
        return "\n".join(lines)

    @staticmethod
    def where(request: EvalRequest, wl: Workload) -> str:
        """Where a workload's model is, as the plan shows it. No service: the backend's own default
        model, in-process."""
        try:
            endpoint = request.endpoint_for(wl)
        except ServerNotUp as not_up:
            return f"a {not_up.engine_type} server quark-eval launches"
        return "in-process" if endpoint is None else endpoint.where()

    def changes_text(self) -> str:
        """What the overrides changed, one ``path: from → to`` line each; empty when nothing."""
        if not self.changes:
            return ""
        by = "the command line" if all(change.source == "cli" for change in self.changes) else "the overrides"
        return f"{by} changed the config:\n" + "\n".join(f"  {change}" for change in self.changes)

    @property
    def installs(self) -> list[str]:
        """What a run of this plan would install now, before it runs anything: the backends of the
        workloads it runs (not those it reuses) and the engines of the servers they use, by name, whose
        quark-eval venv is not built yet. A run needs the user's consent for them (``InstallConsent``)."""
        running = [
            p
            for p in self.workloads
            if p.error is None  # one that cannot be prepared fails before its interpreter or server is
            and (self.resume is None or not self.resume.entries[p.id].reuse)
        ]
        backends = [p.backend for p in running if p.interpreter.needs_install]
        engines: list[str] = []
        if self._launched is not None:
            used = self._launched.only(self.request.service_name_for(p.workload) for p in running)
            engines = used.needs_install()
        return list(dict.fromkeys([*backends, *engines]))

    def refuse_installs(self, cache: Path) -> None:
        """Raise ``InstallNotAcceptedError`` naming :py:attr:`installs`, into the venvs under ``cache``, if
        there are any: what a run does without the user's consent."""
        installs = self.installs
        if installs:
            raise InstallNotAcceptedError(
                f"this run would install {', '.join(map(repr, installs))}, not installed yet, with their "
                f"dependencies, into quark-eval's virtualenvs under {cache}. No evaluator comes with quark-eval, "
                "so it installs one only if you accept: pass --accept-backend-install, set "
                f"{InstallConsent.VAR}=1, or use Evaluator(accept_backend_install=True). "
                f"`{Command.of('envs build')}` installs them ahead of a run.",
                installs,
            )

    def commands(self) -> str:
        """The dry-run text: what a run would install, how each server is launched, then every
        workload's commands, environment and generated files."""
        installs = self.installs
        head = [f"would install (not installed yet; needs your consent): {', '.join(installs)}"] if installs else []
        servers = [self.servers.commands()] if self.servers else []
        return "\n".join([*head, *servers, *(planned.commands() for planned in self.workloads)])

    def __str__(self) -> str:
        parts = [self.overview(), self.changes_text(), *(f"warning: {w}" for w in self.warnings), self.commands()]
        return "\n".join(part for part in parts if part)


def _mask(key: str, value: str) -> str:
    return "***" if Secrets.env_name(key) else value
