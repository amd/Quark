# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What each component of a run ran from, recorded by the core (QUARK-1725).

For every workload's backend, and every launched server that runs from an interpreter, the run's
result records the same things, with no code in the backend or the runtime:

- the interpreter, and whether it is quark-eval's venv (with the digest of the lock it was built
  from) or the user's own (``QUARK_EVAL_<NAME>_PYTHON``);
- the versions of the packages that define its results: its own (``BackendInfo.packages``, a
  launched engine's) and the model stack under them (:py:attr:`RanFrom.MODEL_STACK`);
- everything installed (``uv pip freeze``), kept as a file next to its logs;
- the environment quark-eval chose for its process: what ``envs`` set or removed
  (``ProcessEnvironment.changes``), and what the backend set for each phase, secrets masked;
- the whole environment the process received, inherited variables included, as a file next to
  its logs: any of them can change what a backend does (``CUDA_VISIBLE_DEVICES``,
  ``HF_HUB_OFFLINE``, ``PYTORCH_TUNABLEOP_ENABLED``, ...), and which ones a backend reads cannot
  be known. Values of variables named like a secret are masked; nothing else is, so the file can
  hold user names, host names and paths (QUARK-1497 is the redaction design).

The run's ``QUARK_EVAL_*`` variables, which configure quark-eval itself, are in the result's
``config`` (:py:func:`quark_eval_env`). The machine the run ran on (its OS, CPU, GPUs and
drivers) is in the result's own ``provenance.machine`` (:py:func:`machine`, QUARK-1732).

A component launched from an image (``runtime.kind: docker``) records the image and its digest
instead, through its runtime's ``versions()``.

Which run it was and when it ran are recorded the same way, by the core (QUARK-1343): one
``run_id`` for the whole run (:py:func:`new_run_id`), in the result's own ``provenance`` and in
every run's, and ``timing`` (:py:class:`Timing`), for the whole run and for each workload that ran.
"""

from __future__ import annotations

import copy
import functools
import logging
import os
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from .envs import Accelerator, InstalledPackages, ProcessEnvironment, QuarkEvalEnv, Venv
from .host import Host
from .overrides import REDACTED, Secrets

if TYPE_CHECKING:
    from .backend import EnvSpec, Invocation
    from .docker_runtime import DockerImage

log = logging.getLogger("quark_eval")


@dataclass(frozen=True)
class RanFrom:
    """One component's interpreter and what quark-eval ran it with: what :py:meth:`record` turns
    into the ``environment`` of a run's provenance.

    Args:
        python: The interpreter it ran in.
        venv: quark-eval's venv when ``python`` is its interpreter; None for the user's own.
        packages: The distributions it is (a backend's evaluators, a launched engine), the main
            one first.
        user_env: What the user set for the process on top (a workload's ``env``, a server's
            ``runtime.env``): it wins, so quark-eval's choice under it is not recorded.
        phase_env: What the backend set for each of its phases (the ``Invocation``'s and the
            phase's ``env``), in order; empty for a server.
        image: The image it ran in, with the image's own ``python`` and packages, for a backend in a
            container (``workloads[].runtime: {kind: docker}``); None for a process of this machine.
        environ: The whole environment the process received when it was not this machine's (a
            container's: ``DockerPhaseRunner.environment``); None for quark-eval's own.
        labels: The labels its containers carried, which the one that lists what the image has
            installed carries too.
    """

    python: Path
    venv: Venv | None = None
    packages: tuple[str, ...] = ()
    user_env: Mapping[str, str] = field(default_factory=dict)
    phase_env: tuple[Mapping[str, str], ...] = ()
    image: DockerImage | None = None
    environ: Mapping[str, str] | None = None
    labels: Mapping[str, str] | None = None

    MODEL_STACK: ClassVar[tuple[str, ...]] = ("torch", "transformers")
    """Recorded with a component's own packages when it has them: the libraries most results
    depend on beneath the evaluator or the engine. Everything else is in the installed list."""

    @classmethod
    def backend(
        cls,
        env: EnvSpec,
        user_env: Mapping[str, str],
        inv: Invocation,
        image: DockerImage | None = None,
        environ: Mapping[str, str] | None = None,
        labels: Mapping[str, str] | None = None,
    ) -> RanFrom:
        """What a workload's backend ran from: its interpreter (``env``), the ``env`` its workload
        set (``user_env``), what its invocation set for each phase, and for one in a container its
        ``image`` and the ``environ`` the container got."""
        return cls(
            python=env.python,
            venv=env.managed_venv,
            packages=env.packages,
            user_env=dict(user_env),
            phase_env=tuple({**inv.env, **phase.env} for phase in inv.phases),
            image=image,
            environ=None if environ is None else dict(environ),
            labels=None if labels is None else dict(labels),
        )

    @property
    def main_package(self) -> str | None:
        return self.packages[0] if self.packages else None

    def record(self, installed: Path, environ: Path) -> dict[str, Any]:
        """The ``environment`` record, writing everything installed to the file ``installed`` and
        the environment the process received to the file ``environ`` (one ``NAME=value`` per
        line, sorted; what the backend adds for a phase is in ``phase_env``). When uv cannot list
        the packages, the record says why (``installed_error``) instead of leaving them out
        unexplained."""
        found: dict[str, Any] = {"python": str(self.python), "managed": self.venv is not None}
        if self.venv is not None:
            found["venv"] = self.venv.path.name
            found["lock_digest"] = self.venv.lock_digest
        if self.image is not None:
            found.update(self.image.versions())
        try:
            listed = self.image.installed(self.labels) if self.image is not None else InstalledPackages.of(self.python)
        except RuntimeError as exc:
            log.warning("could not list what %s has installed: %s", self.python, exc)
            found["installed_error"] = str(exc)
        else:
            installed.parent.mkdir(parents=True, exist_ok=True)
            installed.write_text(listed.text, encoding="utf-8")
            versions = listed.versions()
            names = dict.fromkeys((*self.packages, *self.MODEL_STACK))
            found["versions"] = {
                name: versions[key] for name in names if (key := InstalledPackages.canonical(name)) in versions
            }
            found["installed"] = str(installed)
        process = ProcessEnvironment(venv=self.venv)
        if self.environ is not None:  # a container's: it got what quark-eval passed, not this machine's
            received = _masked(dict(self.environ))
            changes = {"set": {k: v for k, v in ProcessEnvironment.SET.items() if k not in self.user_env}}
        else:
            received = _masked({**process.environ(), **self.user_env})
            changes = process.changes(self.user_env)
        environ.parent.mkdir(parents=True, exist_ok=True)
        environ.write_text("".join(f"{k}={v}\n" for k, v in sorted(received.items())), encoding="utf-8")
        found["environ"] = str(environ)
        found.update({section: _masked(values) for section, values in changes.items()})
        phases = [_masked({k: v for k, v in env.items() if k not in self.user_env}) for env in self.phase_env]
        if any(phases):
            found["phase_env"] = phases
        return found


def new_run_id() -> str:
    """A new id for one run (``RunOrchestrator.run``): 32 hex digits, random, so two runs never
    share one, on one machine or on two. It says which run produced a result and nothing about
    what was run: ``config_hash`` and ``backend.argv_sha256`` say that, and a re-run of the same
    config has them unchanged under a new id."""
    return uuid.uuid4().hex


@dataclass(frozen=True)
class Timing:
    """When something started (a run, a workload); :py:meth:`finished` is its ``timing`` record.

    Args:
        started: The time it started, in UTC.
        clock: The monotonic clock's reading at that time, which the duration is measured from.
    """

    started: datetime
    clock: float

    @classmethod
    def start(cls) -> Timing:
        """Starting now."""
        return cls(started=datetime.now(UTC), clock=time.monotonic())

    def finished(self) -> dict[str, Any]:
        """The record of what finishes now: ``started`` and ``finished``, ISO 8601 in UTC to the
        second (``2026-11-20T10:02:11+00:00``), and ``duration_seconds``, measured on the monotonic
        clock so that a clock adjusted while it ran (NTP, a suspended machine) cannot make it
        wrong or negative. It is therefore not always ``finished - started``."""
        return {
            "started": self.started.isoformat(timespec="seconds"),
            "finished": datetime.now(UTC).isoformat(timespec="seconds"),
            "duration_seconds": round(time.monotonic() - self.clock, 3),
        }


def quark_eval_env() -> dict[str, str]:
    """The variables quark-eval reads that are set for this run (``QuarkEvalEnv.READ``: the
    accelerator, the cache, interpreter overrides), secret-named values masked: they configure
    quark-eval itself, so a result records them with its config. Another tool's variable with the
    same prefix (a test harness's ``QUARK_EVAL_E2E_*``) is not quark-eval's, and is not recorded."""
    return _masked(QuarkEvalEnv.read(os.environ))


def machine() -> dict[str, Any]:
    """The machine this process runs on (``machine`` in this module), with the accelerator quark-eval
    detects on it (``QUARK_EVAL_ACCELERATOR`` when set): what a backend's venv is built for unless
    its workload's service chooses another.

    A detected ROCm or CUDA accelerator with no GPU found is said in ``unread.gpus``: the GPU is
    not on the PCI bus the reader looks at (WSL2, a vGPU guest, a sandbox)."""
    accelerator = Accelerator.detect()
    found = {"accelerator": accelerator.value, **copy.deepcopy(_read_machine())}
    if accelerator is not Accelerator.CPU and not found.get("gpus") and "gpus" not in found.get("unread", {}):
        found["unread"] = {
            **found.get("unread", {}),
            "gpus": f"the accelerator is {accelerator.value} but no AMD or NVIDIA GPU was found on the PCI bus",
        }
    return found


MACHINE_TIMEOUT = 30.0
"""Seconds the machine's read may take in all: a tool stuck in a driver call does not answer, and
a run must not wait on it."""


@functools.cache
def _read_machine() -> dict[str, Any]:
    """Read once per process: the machine does not change between runs, and reading it can start
    a tool (``amd-smi``, ``nvidia-smi``, PowerShell). Read on a daemon thread that is given
    :py:data:`MACHINE_TIMEOUT` seconds, so a read that hangs is recorded as unread and left behind."""
    answer: list[dict[str, Any]] = []

    def read() -> None:
        try:
            answer.append(Host.current().machine().read())
        except Exception as exc:  # noqa: BLE001 - never fails a run
            answer.append({"unread": {"machine": f"{type(exc).__name__}: {exc}"}})

    reader = threading.Thread(target=read, name="quark-eval-machine", daemon=True)
    reader.start()
    reader.join(MACHINE_TIMEOUT)
    return answer[0] if answer else {"unread": {"machine": f"not read within {MACHINE_TIMEOUT:g} s"}}


def _masked(env: Mapping[str, str]) -> dict[str, str]:
    """``env`` with the value of every variable named like a secret (``HF_TOKEN``) masked."""
    return {key: REDACTED if Secrets.env_name(key) else value for key, value in env.items()}
