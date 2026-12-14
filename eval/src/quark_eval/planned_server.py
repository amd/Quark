# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The model servers a plan says a run launches (``Plan.servers``): what each would start, as
data, built once when the plan is made. A leaf module, so the runtimes that build these
(``ServerRuntime.planned``) and the plan that holds them depend on it, and not on each other."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from .overrides import Secrets


@dataclass(frozen=True)
class PlannedServer:
    """One model server the run launches, as planned: how it would start, with nothing started.
    A server whose ``runtime.port`` is ``auto`` is planned against the placeholder ``<auto>``, as
    the workloads that use it are. ``str(plan)`` shows the same block (``commands``)."""

    name: str
    """The service's name under ``services``."""
    engine_type: str
    """Its ``engine.type`` (``vllm``)."""
    runtime_kind: str
    """Its ``runtime.kind`` (``docker``, ``subprocess``)."""
    argv: tuple[str, ...]
    """The command that starts it."""
    env: dict[str, str] = field(repr=False)
    """The environment the user set for it (``runtime.env``), as written; ``str(plan)`` masks
    the secret ones. The engine's key is ``engine.api_key``, not here."""
    gpus: tuple[int, ...] | None
    """``runtime.gpus``: the GPUs it gets, counted among those this process sees; None for every
    one of them."""
    gpu_env: dict[str, str]
    """The variables quark-eval sets to give it those GPUs (``HIP_VISIBLE_DEVICES``, say, or
    ``CUDA_VISIBLE_DEVICES``); empty when it sets none."""
    probe: str
    """The readiness check, as ``GET <url>``."""
    models_check: str
    """What it must answer once ready, as ``GET <url>/v1/models must list '<name>'``: the model
    name the workloads send."""
    timeout: float
    """Seconds the server may take to be ready after its launch (``engine.startup_timeout``)."""
    log_path: Path
    """Where its output goes."""
    runs_from: dict[str, str]
    """What it runs from, as a dry run shows it: the image of a container, the interpreter of a
    subprocess."""
    bind_host: str
    """The address it listens on (``127.0.0.1`` unless a client of it runs in a container)."""
    depends_on: tuple[str, ...] = ()
    """``depends_on``: the services that must be ready before it starts."""
    dependency_only: bool = False
    """True when no workload uses it: it is launched only because another service depends on it."""

    def commands(self) -> str:
        """This server's part of the dry-run text."""
        lines = [
            f"\n── dry-run: server '{self.name}' (engine.type={self.engine_type}, runtime.kind={self.runtime_kind})"
            + (" (dependency only: no workload uses it)" if self.dependency_only else "")
            + " ──"
        ]
        if self.env:
            lines.append(f"  env: {' '.join(f'{k}={_mask(k, v)}' for k, v in self.env.items())}")
        if self.gpus is not None or self.gpu_env:
            which = list(self.gpus) if self.gpus is not None else "every GPU this process sees"
            selects = " ".join(f"{k}={v}" for k, v in self.gpu_env.items())
            lines.append(f"  gpus: {which}" + (f" ({selects})" if selects else ""))
        lines += [f"  {key}: {value}" for key, value in self.runs_from.items()]
        if self.depends_on:
            lines.append(f"  depends_on: {', '.join(self.depends_on)} (ready before this server starts)")
        lines.append(f"  start: {' '.join(self.argv)}")
        lines.append(f"  ready: {self.probe} (timeout {self.timeout:g}s after the launch)")
        lines.append(f"  then: {self.models_check}")
        lines.append(f"  log: {self.log_path}")
        return "\n".join(lines)


class PlannedServers(Mapping[str, PlannedServer]):
    """The model servers a run launches, as planned, by service name, in the order they start (a
    topological order of ``depends_on``; without it, the order of first use): a
    read-only mapping of ``PlannedServer``, built once when the plan is made, so it says the same
    however late it is read (a run started from the plan changes nothing in it)."""

    def __init__(self, servers: Iterable[PlannedServer] = ()) -> None:
        self._servers = {server.name: server for server in servers}

    def __getitem__(self, name: str) -> PlannedServer:
        """The plan of service ``name``'s server.

        Raises:
            KeyError: naming the servers the run launches, when ``name`` is not one of them.
        """
        try:
            return self._servers[name]
        except KeyError:
            raise KeyError(f"no server {name!r}; servers: {list(self._servers)}") from None

    def __iter__(self) -> Iterator[str]:
        return iter(self._servers)

    def __len__(self) -> int:
        return len(self._servers)

    def __repr__(self) -> str:
        return f"PlannedServers({list(self._servers.values())!r})"

    def commands(self) -> str:
        """The servers' part of the dry-run text: with more than one, a first line says the order
        they start in, and stop in reverse."""
        lines = []
        if len(self._servers) > 1:
            lines.append(
                f"\n── dry-run: {len(self._servers)} servers, started in this order and stopped in the "
                f"reverse: {', '.join(self._servers)} ──"
            )
        lines += [server.commands() for server in self._servers.values()]
        return "\n".join(lines)


def _mask(key: str, value: str) -> str:
    return "***" if Secrets.env_name(key) else value
