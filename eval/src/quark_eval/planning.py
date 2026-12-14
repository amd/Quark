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
from .config import EvalRequest, Workload
from .endpoint import ServerNotUp
from .errors import QuarkEvalWarning
from .extensions import ExtensionManifest
from .overrides import Change, Secrets
from .pins import PinTable

if TYPE_CHECKING:
    from .servers import LaunchedServers


@dataclass(frozen=True)
class PlannedWorkload:
    """One workload, checked and built: its backend, the interpreter it runs in, its working
    directory and its ``invocation``. ``error`` is set when its extensions could not be wired
    in; the run then records it as failed and runs the others."""

    workload: Workload
    adapter: BackendAdapter
    invocation: Invocation
    workdir: Path
    interpreter: EnvSpec
    error: str | None = None
    pins: PinTable = field(default_factory=PinTable)
    """How each layer of the run is pinned, as far as is known before it runs: the core's four
    layers and the ones its backend declares. A run completes it (``provenance.pins``)."""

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
        """The commands it runs, in order: each phase's ``argv``, ``env``, ``generated_files``
        and ``links``; ``invocation.cwd`` is where they run."""
        return self.invocation.phases

    def commands(self) -> str:
        """This workload's part of the dry-run text."""
        named = f", workload '{self.id}'" if self.id != self.backend else ""
        if self.error is not None:
            return f"\n── dry-run: backend '{self.backend}'{named} ── cannot be prepared: {self.error}"
        inv = self.invocation
        lines = [f"\n── dry-run: backend '{self.backend}'{named} ── ({len(inv.phases)} phase(s), cwd={inv.cwd})"]
        if self.workload.env:
            shown = {k: _mask(k, v) for k, v in self.workload.env.items()}
            lines.append(f"  env: {' '.join(f'{k}={v}' for k, v in shown.items())}")
        if self.pins:
            lines.append("  pins:")
            lines += [f"    {line}" for line in self.pins.lines()]
        for i, phase in enumerate(inv.phases, 1):
            for path, contents in phase.generated_files.items():
                lines.append(f"  [phase {i}] would write {path}:")
                lines += [f"      {line}" for line in contents.splitlines()]
            for link, target in phase.links.items():
                lines.append(f"  [phase {i}] would link {link} -> {target}")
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
    servers: LaunchedServers | None = None
    """The model servers the run launches (``runtime.kind: docker``), started before its first
    workload and stopped however it ends; None when it launches none."""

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

    def commands(self) -> str:
        """The dry-run text: how each server is launched, then every workload's commands,
        environment and generated files."""
        servers = [self.servers.commands()] if self.servers else []
        return "\n".join([*servers, *(planned.commands() for planned in self.workloads)])

    def __str__(self) -> str:
        parts = [self.overview(), self.changes_text(), *(f"warning: {w}" for w in self.warnings), self.commands()]
        return "\n".join(part for part in parts if part)


def _mask(key: str, value: str) -> str:
    return "***" if Secrets.env_name(key) else value
