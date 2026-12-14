# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What a server runtime launched that outlives the quark-eval that launched it.

A quark-eval killed by SIGKILL, or one that crashed, never runs its teardown, so its server keeps
running and keeps the GPUs a new server needs. Every runtime that launches servers finds such
leftovers its own way (a container label, a record file, a job id) and reclaims them its own way;
what they share is this: the leftover names its owner, it is acted on only when that owner is gone,
and what was done, or refused, is said as a warning. :py:meth:`ServerRuntime.recover_orphans` runs that
loop once, for every runtime; a runtime supplies its :py:class:`Orphan` s.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass

from .process_owner import ProcessOwner


@dataclass(frozen=True)
class Reclaim:
    """What reclaiming an orphan did, or why it did nothing: said as a warning."""

    message: str
    forget: bool = False
    """Whether the orphan is dealt with, so whatever remembers it can go (:py:meth:`Orphan.forget`):
    it was stopped, or it certainly names nothing of ours. False keeps it, so a later run says so
    again until it is dealt with."""


class Orphan(ABC):
    """Something a runtime launched, that may have outlived its quark-eval process."""

    def __init__(self, owner: ProcessOwner | None) -> None:
        self.owner = owner
        """The quark-eval process that launched it; None when it cannot be told."""

    def abandoned(self) -> bool:
        """Whether it is the leftover of a quark-eval that is gone: its owner ran on this machine
        and no longer runs. One whose owner still runs (another evaluation on this machine), or ran
        elsewhere (a cache on a shared home, a daemon shared through ``DOCKER_HOST``), is never
        touched."""
        return self.owner is not None and self.owner.gone()

    def describe(self) -> str:
        """What it is, for the warning that says it could not be checked."""
        return type(self).__name__

    @abstractmethod
    def reclaim(self) -> Reclaim:
        """Stop it, as far as it can be verified to be the orphan it is taken for; say what was
        done, or why not and how to do it by hand. Called only for an :py:meth:`abandoned` one."""

    @staticmethod
    def recover(orphans: Iterable[Orphan]) -> list[str]:
        """Reclaim each of ``orphans`` that is :py:meth:`abandoned`, and say what each reclaim did, in
        order. One that cannot be checked or reclaimed does not stop the others: its message says so.

        Args:
            orphans: What a runtime launched that may have outlived its quark-eval process.

        Returns:
            One message per abandoned orphan, for the caller to warn with.
        """
        messages = []
        for orphan in orphans:
            try:
                if not orphan.abandoned():
                    continue
                result = orphan.reclaim()
                if result.forget:
                    orphan.forget()
            except Exception as exc:  # noqa: BLE001 - said in its message, and the others still run
                result = Reclaim(f"could not check or stop {orphan.describe()}: {exc!r}; it was left as it was.")
            messages.append(result.message)
        return messages

    def forget(self) -> None:  # noqa: B027 (optional hook)
        """Drop what remembers it, once reclaimed (:py:attr:`Reclaim.forget`): a record file, say.
        By default nothing: a container's label goes with the container."""
