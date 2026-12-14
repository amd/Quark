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
``config`` (:py:func:`quark_eval_variables`). The machine the run ran on (its OS, CPU, GPUs and
drivers) is in the result's own ``provenance.machine`` (:py:func:`machine`, QUARK-1732).

A component launched from an image (``runtime.kind: docker``) records the image and its digest
instead, through its runtime's ``versions()``.
"""

from __future__ import annotations

import copy
import functools
import logging
import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from .envs import Accelerator, InstalledPackages, ProcessEnvironment, Venv
from .host import Host
from .overrides import REDACTED, Secrets

if TYPE_CHECKING:
    from .backend import EnvSpec, Invocation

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
    """

    python: Path
    venv: Venv | None = None
    packages: tuple[str, ...] = ()
    user_env: Mapping[str, str] = field(default_factory=dict)
    phase_env: tuple[Mapping[str, str], ...] = ()

    MODEL_STACK: ClassVar[tuple[str, ...]] = ("torch", "transformers")
    """Recorded with a component's own packages when it has them: the libraries most results
    depend on beneath the evaluator or the engine. Everything else is in the installed list."""

    @classmethod
    def backend(cls, env: EnvSpec, user_env: Mapping[str, str], inv: Invocation) -> RanFrom:
        """What a workload's backend ran from: its interpreter (``env``), the ``env`` its workload
        set (``user_env``), and what its invocation set for each phase."""
        return cls(
            python=env.python,
            venv=env.managed_venv,
            packages=env.packages,
            user_env=dict(user_env),
            phase_env=tuple({**inv.env, **phase.env} for phase in inv.phases),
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
        try:
            listed = InstalledPackages.of(self.python)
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
        received = _masked({**process.environ(), **self.user_env})
        environ.parent.mkdir(parents=True, exist_ok=True)
        environ.write_text("".join(f"{k}={v}\n" for k, v in sorted(received.items())), encoding="utf-8")
        found["environ"] = str(environ)
        changes = process.changes(self.user_env)
        found.update({section: _masked(values) for section, values in changes.items()})
        phases = [_masked({k: v for k, v in env.items() if k not in self.user_env}) for env in self.phase_env]
        if any(phases):
            found["phase_env"] = phases
        return found


def quark_eval_variables() -> dict[str, str]:
    """The ``QUARK_EVAL_*`` variables set for this run (the accelerator, the cache, interpreter
    overrides, ...), secret-named values masked: they configure quark-eval itself, so a result
    records them with its config."""
    return _masked({key: value for key, value in sorted(os.environ.items()) if key.startswith("QUARK_EVAL_")})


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
