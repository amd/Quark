# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``ServerMonitor`` over a stand-in server whose checks are scripted, with intervals of
milliseconds: enough failed checks in a row are the loss of the server, fewer are an outage that
is kept, and the thread ends with the monitor; then the run's use of one around a workload's
phases (``RunOrchestrator._run_watched``), with a phase that really runs. Threads and ``Host``
only, so all of it runs on every host. ``tests/test_docker_run.py`` runs whole runs over a server
that was really started."""

from __future__ import annotations

import re
import sys
import threading
import time
import warnings
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from quark_eval.backend import EnvSpec, Invocation, Phase
from quark_eval.config import Workload
from quark_eval.errors import ServerWarning
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.phase_runner import HostPhaseRunner
from quark_eval.planning import PlannedWorkload
from quark_eval.result import BackendRun
from quark_eval.server_monitor import ServerMonitor

_GONE = "its container exited with code 137"


def _until(condition, timeout=10.0):
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "it did not happen in time"
        time.sleep(0.002)


class _Server:
    """The part of a ``ServerRuntime`` a monitor uses: the checks find what ``script`` says, one
    after the other, and then ``gone``."""

    name = "m"
    log_path = Path("server-m.log")

    def __init__(self, interval=0.01, failures=3, script=()):
        self.engine = SimpleNamespace(monitor_interval=interval, monitor_failures=failures)
        self.ended: str | None = None  # why its process or container ended, when it did
        self.gone: str | Exception | None = None
        self.script = list(script)
        self.checks = 0

    def exited(self):
        return self.ended

    def loss(self, why):
        return f"server '{self.name}': {why} (log: {self.log_path})"

    def lost(self):
        self.checks += 1
        found = self.script.pop(0) if self.script else self.gone
        if isinstance(found, Exception):
            raise found
        return found

    def checked(self, more=2):
        """Wait until ``more`` checks from now were made: what was set before is seen by then."""
        target = self.checks + more
        _until(lambda: self.checks >= target)


def _threads() -> list[str]:
    return [thread.name for thread in threading.enumerate() if thread.name.startswith("quark-eval-monitor")]


@pytest.fixture
def said():
    """What ``on_lost`` was called with."""
    _until(lambda: _threads() == [])  # no monitor of an earlier test is still ending
    return []


def test_a_server_that_answers_has_no_outage_and_the_thread_ends_with_the_block(said):
    server = _Server()
    with ServerMonitor(server, said.append) as monitor:
        assert _threads() == ["quark-eval-monitor-m"]
        server.checked(5)
        assert monitor.outages() == [] and monitor.lost is None
    assert said == [] and _threads() == []
    checks = server.checks
    time.sleep(0.05)
    assert server.checks == checks  # nothing checks it anymore


def test_enough_failed_checks_in_a_row_are_the_loss_of_the_server_said_once(said):
    server = _Server(failures=3)
    with ServerMonitor(server, said.append) as monitor:
        server.checked()
        before = server.checks
        server.gone = _GONE
        _until(lambda: said)
        lost = f"{_GONE}; 3 checks in a row failed, 0.01s apart"
        assert said == [lost] and monitor.lost == lost
        _until(lambda: _threads() == [])  # the monitor ended on its own: a lost server is not checked again
        assert before + 2 <= server.checks <= before + 3  # the check under way as it was set may be the first
        [outage] = monitor.outages()
        assert outage["finished"] is None and outage["reason"] == _GONE and outage["duration_seconds"] >= 0
        assert datetime.fromisoformat(outage["started"]).tzinfo is not None
    assert said == [lost]


def test_fewer_failed_checks_are_an_outage_that_is_kept_with_when_and_why(said):
    server = _Server(failures=1000)
    with ServerMonitor(server, said.append) as monitor:
        server.gone = "GET http://127.0.0.1:8000/health did not answer within 10s"
        server.checked()
        assert monitor.outages()[0]["finished"] is None  # not over yet
        server.gone = None
        server.checked()
        [outage] = monitor.outages()
    assert said == [] and monitor.lost is None
    assert set(outage) == {"started", "finished", "duration_seconds", "reason"}
    assert outage["reason"] == "GET http://127.0.0.1:8000/health did not answer within 10s"
    start, end = datetime.fromisoformat(outage["started"]), datetime.fromisoformat(outage["finished"])
    assert start <= end and 0 < outage["duration_seconds"] < 10


def test_a_check_that_passes_starts_the_count_again(said):
    # Six failed checks, never three in a row.
    server = _Server(failures=3, script=[_GONE, _GONE, None] * 3)
    with ServerMonitor(server, said.append) as monitor:
        server.checked(11)
        outages = monitor.outages()
    assert len(outages) == 3 and all(outage["finished"] is not None for outage in outages)
    assert said == [] and monitor.lost is None


def test_one_failed_check_is_the_loss_when_the_engine_says_so(said):
    server = _Server(failures=1)
    server.gone = _GONE
    with ServerMonitor(server, said.append):
        _until(lambda: said)
    assert said == [f"{_GONE}; 1 checks in a row failed, 0.01s apart"]
    assert server.checks == 1


def test_the_first_check_is_one_interval_after_the_start(said):
    server = _Server(interval=30.0)
    server.gone = _GONE
    started = time.monotonic()
    with ServerMonitor(server, said.append) as monitor:
        time.sleep(0.05)
    assert time.monotonic() - started < 5  # stopping it does not wait the interval out
    assert server.checks == 0 and monitor.outages() == [] and said == []


def test_a_check_that_raises_is_a_failed_check(said):
    server = _Server(failures=2)
    server.gone = RuntimeError("the daemon is gone")
    with ServerMonitor(server, said.append) as monitor:
        _until(lambda: said)
    reason = "it could not be checked (RuntimeError: the daemon is gone)"
    assert said == [f"{reason}; 2 checks in a row failed, 0.01s apart"]
    assert monitor.outages()[0]["reason"] == reason


def test_an_on_lost_that_fails_is_logged_and_nothing_is_raised(caplog):
    server = _Server(failures=1)
    server.gone = _GONE

    def on_lost(reason):
        raise RuntimeError("the runner is gone")

    with ServerMonitor(server, on_lost) as monitor:
        _until(lambda: _threads() == [])
    assert monitor.lost is not None
    assert monitor.cancel_error == "RuntimeError: the runner is gone"  # kept, for the run to warn about
    assert "server 'm' is lost, and saying so failed" in caplog.text and "the runner is gone" in caplog.text


def test_a_server_whose_process_exited_is_lost_at_the_first_check_whatever_the_failures_say(said):
    # monitor_failures only counts a health path that does not answer: an exited server is not waited out.
    server = _Server(failures=1000)
    server.ended = "its container exited with code 137"
    with ServerMonitor(server, said.append) as monitor:
        _until(lambda: said)
    assert said == ["its container exited with code 137"] and monitor.lost == said[0]  # no count of checks
    [outage] = monitor.outages()
    assert outage["finished"] is None and outage["reason"] == said[0]
    assert server.checks == 0  # its health path was not even asked


def test_failed_checks_of_the_health_path_before_the_exit_do_not_change_when_it_is_lost(said):
    server = _Server(failures=1000, script=[_GONE, _GONE])
    with ServerMonitor(server, said.append) as monitor:
        server.checked(2)
        assert said == [] and monitor.lost is None  # two unanswered checks: well short of 1000
        server.ended = "its container no longer runs"
        _until(lambda: said)
    assert said == ["its container no longer runs"]
    assert [outage["reason"] for outage in monitor.outages()] == ["its container no longer runs"]  # one outage


def test_a_monitor_with_nobody_to_tell_still_says_it_is_lost():
    server = _Server(failures=1)
    server.gone = _GONE
    with ServerMonitor(server) as monitor:
        _until(lambda: monitor.lost is not None)
    assert monitor.lost.startswith(_GONE)


def test_what_a_check_finds_while_the_monitor_is_stopped_is_dropped(said):
    # The run ends, and its servers stop, right after the monitor: a check under way then finds it gone.
    server = _Server(failures=1)
    checking, stopping = threading.Event(), threading.Event()

    def lost():
        checking.set()
        assert stopping.wait(10)
        return "it is not running (never started, or stopped)"

    server.lost = lost
    monitor = ServerMonitor(server, said.append)
    monitor.start()
    assert checking.wait(10)
    stopper = threading.Thread(target=monitor.stop)
    stopper.start()
    _until(lambda: monitor._stop.is_set())
    stopping.set()
    stopper.join(10)
    assert not stopper.is_alive() and _threads() == []
    assert said == [] and monitor.outages() == [] and monitor.lost is None


def test_stop_does_not_wait_for_a_check_that_hangs(said, monkeypatch):
    monkeypatch.setattr(ServerMonitor, "join_timeout", 0.05)
    server = _Server()
    checking, over = threading.Event(), threading.Event()

    def lost():
        checking.set()
        over.wait(30)

    server.lost = lost
    monitor = ServerMonitor(server, said.append)
    monitor.start()
    assert checking.wait(10)
    started = time.monotonic()
    monitor.stop()
    assert time.monotonic() - started < 5
    over.set()
    _until(lambda: _threads() == [])
    assert said == []


def test_stop_is_safe_before_start_twice_and_from_on_lost():
    server = _Server(failures=1)
    monitor = ServerMonitor(server)
    monitor.stop()  # never started
    server.gone = _GONE
    stopped = []

    def on_lost(reason):
        monitor.stop()  # from the monitor's own thread: it does not wait for itself
        stopped.append(reason)

    monitor = ServerMonitor(server, on_lost)
    monitor.start()
    _until(lambda: stopped)
    monitor.stop()
    monitor.stop()
    assert _threads() == []


def test_a_check_of_someone_elses_that_passes_ends_an_outage_and_starts_the_count_again(said):
    # The run checks the server itself as the workload ends.
    server = _Server(failures=3)
    third, go = threading.Event(), threading.Event()

    def lost():
        server.checks += 1
        if server.checks == 3:
            third.set()
            assert go.wait(10)
        return _GONE if server.checks <= 3 else None

    server.lost = lost
    with ServerMonitor(server, said.append) as monitor:
        assert third.wait(10)  # two checks failed, and the third is under way
        assert monitor.outages()[0]["finished"] is None
        time.sleep(0.1)  # well over a tick of a Windows clock (16 ms)
        monitor.answered()
        [outage] = monitor.outages()
        assert outage["finished"] is not None and outage["duration_seconds"] >= 0.05
        go.set()  # the third fails: the first of a row again, not the last of three
        _until(lambda: len(monitor.outages()) == 2 and monitor.outages()[1]["finished"] is not None)
        assert monitor.outages()[0] == outage
    assert said == [] and monitor.lost is None


def test_a_lost_server_stays_lost_whatever_answers_later(said):
    server = _Server(failures=1)
    server.gone = _GONE
    with ServerMonitor(server, said.append) as monitor:
        _until(lambda: said)
        monitor.answered()
        assert monitor.outages()[0]["finished"] is None and monitor.lost is not None


class _Waits(threading.Event):
    """A monitor's stop, which keeps how long each wait for it was to be."""

    def __init__(self):
        super().__init__()
        self.asked = []

    def wait(self, timeout=None):
        self.asked.append(timeout)
        return super().wait(timeout)


@pytest.mark.parametrize(("interval", "at_most"), [(0.5, 0.45), (0.01, 0.0)])
def test_the_checks_start_an_interval_apart_however_long_one_takes(interval, at_most):
    # A check of a server that runs and does not answer takes its whole timeout.
    server = _Server(interval=interval)

    def lost():
        server.checks += 1
        time.sleep(0.1)  # twice what the longer interval leaves: a Windows clock has 16 ms ticks

    server.lost = lost
    monitor = ServerMonitor(server)
    monitor._stop = waits = _Waits()
    with monitor:
        server.checked(3)
    first, *later = waits.asked
    assert first == interval  # the first check is one interval after the start
    assert len(later) >= 2 and all(0 <= wait <= at_most for wait in later)


# ---- the run's use of it, around a workload's phases -----------------------------------------


def _watched(tmp_path, server, code):
    """Run a workload whose one phase is ``code`` against ``server``, as a run does."""
    workload = Workload.model_validate({"backend": "b", "tasks": ["t"], "id": "w", "runtime": {"kind": "subprocess"}})
    adapter = SimpleNamespace(
        parse_output=lambda request, wl, workdir: BackendRun(backend={"name": "b"}, status="completed")
    )
    invocation = Invocation(phases=[Phase(argv=[sys.executable, "-c", code])], cwd=tmp_path)
    planned = PlannedWorkload(workload, adapter, invocation, tmp_path, EnvSpec(python=Path(sys.executable)))
    return RunOrchestrator()._run_watched(None, planned, server, HostPhaseRunner())


def test_a_run_stops_the_workload_whose_server_is_lost_and_it_is_interrupted(tmp_path, said):
    server = _Server(interval=0.1, failures=2)
    server.gone = _GONE
    started = time.monotonic()
    run, outages, gone = _watched(tmp_path, server, "import time; time.sleep(120)")
    assert time.monotonic() - started < 60  # the phase alone lasts two minutes
    assert gone == f"server 'm': {_GONE}; 2 checks in a row failed, 0.1s apart (log: server-m.log)"
    assert run.status == "interrupted" and run.error == f"its server was lost while it ran: {gone}"
    assert "backend_status" not in run.provenance  # the backend never ended on its own
    assert run.backend["argv_sha256"] and Path(run.provenance["phase_logs"]).is_dir()
    assert [outage["finished"] for outage in outages] == [None]
    assert _threads() == []


def test_a_run_warns_once_about_the_outages_its_server_came_back_from(tmp_path, said):
    server = _Server(failures=3, script=[_GONE, _GONE, None, _GONE, None])
    with pytest.warns(ServerWarning) as caught:
        run, outages, gone = _watched(tmp_path, server, "import time; time.sleep(0.5)")
    assert gone is None and run.status == "completed"
    assert len(outages) == 2 and all(outage["finished"] is not None for outage in outages)
    [warning] = caught
    assert re.fullmatch(
        r"server 'm' was unreachable for [\d.e-]+ s during workload 'w'; "
        r"requests may have failed and been retried by the backend",
        str(warning.message),
    ), warning.message
    assert _threads() == []


def test_a_run_whose_server_answers_has_no_outage_and_no_warning(tmp_path, said):
    server = _Server()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run, outages, gone = _watched(tmp_path, server, "pass")
    assert (run.status, outages, gone) == ("completed", [], None)
    assert _threads() == []


def test_a_server_lost_between_two_checks_is_found_as_the_workload_ends(tmp_path, said):
    server = _Server(interval=30.0)  # no check of the monitor's while the workload runs
    server.gone = _GONE
    run, outages, gone = _watched(tmp_path, server, "pass")
    assert gone == f"server 'm': {_GONE} (log: server-m.log)" and outages == []
    assert run.status == "interrupted" and run.provenance["backend_status"] == "completed"
    assert server.checks == 1 and _threads() == []


def test_an_outage_not_over_as_the_workload_ends_is_over_when_the_server_answers_then(tmp_path, said):
    server = _Server(failures=1000)
    server.gone = _GONE
    real_lost = server.lost

    def lost():  # the monitor's checks fail; the run's own, once the monitor stopped, passes
        if threading.current_thread().name.startswith("quark-eval-monitor"):
            return real_lost()
        return None

    server.lost = lost
    with pytest.warns(ServerWarning, match="server 'm' was unreachable for "):
        run, outages, gone = _watched(tmp_path, server, "import time; time.sleep(0.3)")
    assert gone is None and run.status == "completed"
    [outage] = outages
    assert outage["finished"] is not None and outage["reason"] == _GONE


def test_a_run_warns_when_the_workload_of_a_lost_server_could_not_be_stopped(tmp_path, said, monkeypatch):
    server = _Server(interval=0.05, failures=1)
    server.ended = "its container exited with code 137"

    def cannot_cancel(self, reason):
        raise RuntimeError("the process group is gone")

    monkeypatch.setattr(HostPhaseRunner, "cancel", cannot_cancel)
    with pytest.warns(ServerWarning) as caught:
        run, outages, gone = _watched(tmp_path, server, "import time; time.sleep(0.6)")
    assert run.status == "interrupted"  # the server is lost even though its phase ran on to its end
    [warning] = [w for w in caught if "could not be stopped" in str(w.message)]
    assert str(warning.message) == (
        "server 'm' was lost while workload 'w' ran, and its phase could not be stopped: "
        "RuntimeError: the process group is gone; it ran on until it ended"
    )
    assert _threads() == []
