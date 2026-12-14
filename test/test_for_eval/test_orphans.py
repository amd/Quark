# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The orphan interface every server runtime shares: the loop in ``ServerRuntime.recover_orphans``
and the ``Orphan`` contract, with a fake orphan, so a runtime's own discovery and reclaim are not
needed to test them."""

from __future__ import annotations

import socket
import subprocess
import sys
import warnings
from types import SimpleNamespace

import pytest

from quark_eval.errors import ServerWarning
from quark_eval.orphans import Orphan, Reclaim
from quark_eval.process_owner import ProcessOwner
from quark_eval.servers import ServerRuntime


class _Fake(Orphan):
    def __init__(self, name: str, *, gone: bool, forget: bool = True) -> None:
        super().__init__(ProcessOwner(socket.gethostname(), 1, "1"))
        self.name, self._gone, self._forget = name, gone, forget
        self.log: list[str] = []

    def abandoned(self) -> bool:
        return self._gone

    def reclaim(self) -> Reclaim:
        self.log.append("reclaim")
        return Reclaim(f"reclaimed {self.name}", forget=self._forget)

    def forget(self) -> None:
        self.log.append("forget")


def _recover(*orphans: Orphan) -> None:
    ServerRuntime.recover_orphans(SimpleNamespace(orphans=lambda: orphans))  # type: ignore[arg-type]


def test_only_what_a_gone_owner_left_is_reclaimed_and_each_is_said():
    left, running = _Fake("left", gone=True), _Fake("running", gone=False)
    with pytest.warns(ServerWarning, match="reclaimed left") as seen:
        _recover(running, left)
    assert [str(w.message) for w in seen] == ["reclaimed left"]
    assert left.log == ["reclaim", "forget"] and running.log == []


def test_an_orphan_that_is_not_dealt_with_is_kept_so_a_later_run_says_so_again():
    kept = _Fake("kept", gone=True, forget=False)
    with pytest.warns(ServerWarning, match="reclaimed kept"):
        _recover(kept)
    assert kept.log == ["reclaim"]


def test_what_is_dealt_with_is_forgotten_before_the_warning_so_an_error_policy_cannot_strand_it():
    done = _Fake("done", gone=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ServerWarning, match="reclaimed done"):
            _recover(done)
    assert done.log == ["reclaim", "forget"]


class _Broken(Orphan):
    """One that cannot be checked or reclaimed: its owner's pid is nonsense, or the system refuses."""

    def __init__(self, failing: str) -> None:
        super().__init__(ProcessOwner(socket.gethostname(), 1, "1"))
        self.failing = failing

    def describe(self) -> str:
        return "the broken one"

    def abandoned(self) -> bool:
        if self.failing == "abandoned":
            raise OverflowError("Python int too large to convert to C int")
        return True

    def reclaim(self) -> Reclaim:
        if self.failing == "reclaim":
            raise PermissionError("not yours")
        return Reclaim("never", forget=True)

    def forget(self) -> None:
        raise OSError("read-only file system")


@pytest.mark.parametrize("failing", ["abandoned", "reclaim", "forget"])
def test_a_leftover_that_cannot_be_dealt_with_is_said_and_the_others_still_are(failing):
    after = _Fake("after", gone=True)
    with pytest.warns(ServerWarning) as seen:
        _recover(_Broken(failing), after)  # the start goes on: nothing is raised
    messages = [str(w.message) for w in seen]
    assert messages[0].startswith("could not check or stop the broken one: ") and "left as it was" in messages[0]
    assert messages[1:] == ["reclaimed after"] and after.log == ["reclaim", "forget"]


def test_a_runtime_with_no_orphans_has_nothing_to_recover():
    assert list(ServerRuntime.orphans(SimpleNamespace())) == []  # type: ignore[arg-type]
    _recover()


def test_an_orphan_is_abandoned_only_when_its_owner_ran_here_and_is_gone():
    class _Plain(Orphan):
        def reclaim(self) -> Reclaim:
            return Reclaim("x")

    here = socket.gethostname()
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    assert _Plain(ProcessOwner(here, finished.pid, "")).abandoned()
    assert not _Plain(ProcessOwner("another-host", finished.pid, "")).abandoned()
    assert not _Plain(ProcessOwner.current()).abandoned()
    assert not _Plain(None).abandoned()  # an owner that cannot be told is not taken for gone
