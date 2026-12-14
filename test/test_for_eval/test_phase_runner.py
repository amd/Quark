# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""quark_eval.phase_runner: how one phase of a backend's invocation runs, and how it is cancelled."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from contextlib import suppress
from pathlib import Path

import pytest

from quark_eval import phase_runner
from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.config import EvalRequest
from quark_eval.host import Host
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.phase_runner import HostPhaseRunner, PhaseCancelled, PhaseResult, PhaseRunner
from quark_eval.registry import BackendRegistry

POSIX_ONLY = pytest.mark.skipif(sys.platform == "win32", reason="relies on POSIX signals")


# A child process does not get the import aliasing of the test run (tests/utils/mounted_package.py), so it names
# the package the run is configured for: the one the host mounts, or quark_eval.
_PACKAGE = os.environ.get("QUARK_EVAL_TEST_PACKAGE", "quark_eval")


def _child_env() -> dict[str, str]:
    """The environment of a child that imports the package: standalone, the source tree; mounted, as the host has
    it (a path to the source would make the standalone name importable, and the child would run a copy the host
    does not)."""
    env = dict(os.environ)
    if _PACKAGE == "quark_eval":
        env["PYTHONPATH"] = str(Path(phase_runner.__file__).resolve().parents[1])
    return env


def _phase(code: str) -> Phase:
    return Phase(argv=[sys.executable, "-c", code])


def _run(runner: HostPhaseRunner, code: str, tmp_path: Path, env: dict[str, str] | None = None) -> PhaseResult:
    return runner.run(
        _phase(code),
        cwd=tmp_path,
        env=env if env is not None else dict(os.environ),
        stdout_log=tmp_path / "stdout.log",
        stderr_log=tmp_path / "stderr.log",
    )


def _wait_for(path: Path, timeout: float = 30.0) -> str:
    """The text of ``path`` once it holds something."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.is_file() and path.read_text(encoding="utf-8").strip():
            return path.read_text(encoding="utf-8")
        time.sleep(0.05)
    raise AssertionError(f"{path} stayed empty for {timeout:g}s")


def _alive(pid: int) -> bool:
    """Whether ``pid`` still runs. A zombie does not: a stopped phase's child whose parent left is
    reaped by ``init`` or a subreaper, which on a loaded machine (a shared CI runner) takes a while,
    and until then signal 0 still finds it (QUARK-1966)."""
    if sys.platform == "win32":
        shown = subprocess.run(["tasklist", "/FI", f"PID eq {pid}"], capture_output=True, text=True).stdout
        return str(pid) in shown
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        if os.path.exists("/proc/self/stat"):
            return False  # no such process
    except OSError:
        pass
    try:  # no /proc to read (macOS)
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _gone(pid: int, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


class _InBackground:
    """``runner.run`` on another thread, for a test that acts while the phase runs."""

    def __init__(self, runner: HostPhaseRunner, code: str, tmp_path: Path) -> None:
        self.result: PhaseResult | None = None
        self.error: BaseException | None = None
        self._thread = threading.Thread(target=self._run, args=(runner, code, tmp_path), daemon=True)
        self._thread.start()

    def _run(self, runner: HostPhaseRunner, code: str, tmp_path: Path) -> None:
        try:
            self.result = _run(runner, code, tmp_path)
        except BaseException as exc:  # noqa: BLE001 - handed to the test thread
            self.error = exc

    def join(self, timeout: float = 60.0) -> None:
        self._thread.join(timeout)
        assert not self._thread.is_alive(), "the phase did not end"


# What a phase that starts a child of its own does: both stay up until they are stopped.
_PARENT_AND_CHILD = (
    "import subprocess, sys, time, pathlib\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
    "pathlib.Path('pids.txt').write_text(f'{child.pid}')\n"
    "time.sleep(120)\n"
)


def test_a_phase_is_run_and_what_it_printed_and_how_it_ended_are_returned_and_kept(tmp_path):
    result = _run(
        HostPhaseRunner(),
        "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)",
        tmp_path,
    )
    assert result == PhaseResult(3, "out\n", "err\n")
    assert (tmp_path / "stdout.log").read_text(encoding="utf-8") == "out\n"
    assert (tmp_path / "stderr.log").read_text(encoding="utf-8") == "err\n"


def test_a_phase_runs_in_the_directory_and_with_exactly_the_environment_it_is_given(tmp_path):
    env = {**os.environ, "QUARK_EVAL_TEST_VALUE": "given"}
    result = _run(
        HostPhaseRunner(),
        "import os; print(os.getcwd()); print(os.environ['QUARK_EVAL_TEST_VALUE'])",
        tmp_path,
        env,
    )
    cwd, value = result.stdout.splitlines()
    assert Path(cwd).resolve() == tmp_path.resolve()
    assert value == "given"


def test_what_a_phase_printed_is_read_as_utf8_and_bytes_that_are_not_are_replaced(tmp_path):
    result = _run(
        HostPhaseRunner(),
        "import sys; sys.stdout.buffer.write(b'caf\\xc3\\xa9 \\xff\\n')",
        tmp_path,
    )
    assert result.stdout == "café �\n"
    assert (tmp_path / "stdout.log").read_text(encoding="utf-8") == "café �\n"


def test_a_phase_that_cannot_start_raises_and_leaves_no_log(tmp_path):
    with pytest.raises(OSError):
        HostPhaseRunner().run(
            Phase(argv=[str(tmp_path / "no-such-program")]),
            cwd=tmp_path,
            env=dict(os.environ),
            stdout_log=tmp_path / "stdout.log",
            stderr_log=tmp_path / "stderr.log",
        )
    assert not (tmp_path / "stdout.log").exists()


def test_the_log_follows_the_phase_while_it_runs(tmp_path):
    release = tmp_path / "release"
    code = (
        "import pathlib, sys, time\n"
        "print('first', flush=True)\n"
        f"while not pathlib.Path({str(release)!r}).exists(): time.sleep(0.05)\n"
        "print('last')\n"
    )
    running = _InBackground(HostPhaseRunner(), code, tmp_path)
    assert _wait_for(tmp_path / "stdout.log").strip() == "first"  # the phase has not ended
    assert running.result is None
    release.write_text("go")
    running.join()
    assert running.error is None
    assert running.result == PhaseResult(0, "first\nlast\n", "")


def test_cancelling_stops_the_running_phase_and_its_children_and_says_why(tmp_path):
    runner = HostPhaseRunner(term_timeout=10, kill_timeout=10)
    running = _InBackground(runner, _PARENT_AND_CHILD, tmp_path)
    child = int(_wait_for(tmp_path / "pids.txt"))
    assert _alive(child)

    runner.cancel("its server was lost")

    running.join()
    assert isinstance(running.error, PhaseCancelled)
    assert running.error.reason == "its server was lost"
    assert str(running.error) == "its server was lost"
    assert runner.cancelled == "its server was lost"
    assert _gone(child), "the phase's child was left running"


def test_a_cancelled_runner_starts_no_further_phase(tmp_path):
    runner = HostPhaseRunner()
    runner.cancel("early")
    marker = tmp_path / "ran"
    with pytest.raises(PhaseCancelled, match="early"):
        _run(runner, f"import pathlib; pathlib.Path({str(marker)!r}).write_text('x')", tmp_path)
    assert not marker.exists()
    assert not (tmp_path / "stdout.log").exists()


def test_a_cancel_after_a_phase_ended_keeps_its_result_and_stops_the_next(tmp_path):
    runner = HostPhaseRunner()
    assert _run(runner, "print('done')", tmp_path).stdout == "done\n"
    assert runner.cancelled is None
    runner.cancel("too late for this one")
    assert runner.cancelled == "too late for this one"
    with pytest.raises(PhaseCancelled, match="too late for this one"):
        _run(runner, "print('again')", tmp_path)


def test_the_first_reason_is_kept_and_cancelling_twice_is_safe():
    runner = HostPhaseRunner()
    runner.cancel("first")
    runner.cancel("second")
    assert runner.cancelled == "first"


def test_what_a_phase_printed_before_it_was_cancelled_is_still_in_its_logs(tmp_path):
    runner = HostPhaseRunner(term_timeout=10, kill_timeout=10)
    code = "import time; print('before', flush=True); time.sleep(120)"
    running = _InBackground(runner, code, tmp_path)
    _wait_for(tmp_path / "stdout.log")
    runner.cancel("stop")
    running.join()
    assert isinstance(running.error, PhaseCancelled)
    assert (tmp_path / "stdout.log").read_text(encoding="utf-8") == "before\n"


@POSIX_ONLY
def test_a_phase_that_ignores_the_request_to_stop_is_ended_after_the_term_timeout(tmp_path):
    runner = HostPhaseRunner(term_timeout=0.5, kill_timeout=10)
    code = (
        "import signal, time, pathlib\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        "pathlib.Path('ready').write_text('x')\n"
        "time.sleep(120)\n"
    )
    running = _InBackground(runner, code, tmp_path)
    _wait_for(tmp_path / "ready")
    started = time.monotonic()
    runner.cancel("stuck")
    running.join()
    assert isinstance(running.error, PhaseCancelled)
    assert time.monotonic() - started < 30  # ended by the second, forced step, not left to run


@POSIX_ONLY
def test_ctrl_c_while_a_phase_runs_ends_its_group_and_reaches_the_caller(tmp_path):
    runner = HostPhaseRunner(term_timeout=10, kill_timeout=10)

    def interrupt_once_the_child_is_up() -> None:
        _wait_for(tmp_path / "pids.txt")
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=interrupt_once_the_child_is_up, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        _run(runner, _PARENT_AND_CHILD, tmp_path)
    assert _gone(int((tmp_path / "pids.txt").read_text())), "the phase's child was left running"


@POSIX_ONLY
def test_a_group_is_terminated_whole_and_a_second_call_is_harmless(tmp_path):
    host = Host.current()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], **host.group_popen_kwargs())
    host.terminate_group(proc, term_timeout=10, kill_timeout=10)
    assert proc.poll() is not None
    host.terminate_group(proc, term_timeout=1, kill_timeout=1)  # gone already


class _FakeBackend(BackendAdapter):
    """A backend with one phase that prints and exits, so the orchestrator has something to run."""

    name = "fake"
    layers = frozenset()

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities(creates_containers=False, needs_url=False)

    def pins(self, request, wl):
        return {}

    def build_invocation(self, request, wl, workdir):
        return Invocation(phases=[_phase("print('hi')")], cwd=workdir)

    def parse_output(self, request, wl, run_dir):  # pragma: no cover - the phase is cancelled
        raise AssertionError("a cancelled phase has no output to parse")


class _CancelledRunner(PhaseRunner):
    """A runner whose phase was cancelled by a monitor, as a runner reports it."""

    def run(self, phase, *, cwd, env, stdout_log, stderr_log):
        raise PhaseCancelled("its server was lost")

    def cancel(self, reason):  # pragma: no cover - not asked
        pass

    @property
    def cancelled(self):
        return "its server was lost"


@pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")
def test_a_workload_whose_phase_was_cancelled_is_interrupted_with_the_reason_and_the_result_is_written(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("quark_eval.orchestrator.HostPhaseRunner", _CancelledRunner)
    registry = BackendRegistry()
    registry._extra["fake"] = lambda: _FakeBackend()
    request = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": "http://h/v1"}}},
            "output_dir": str(tmp_path / "out"),
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "fake", "service": "m", "tasks": ["t"]}],
        }
    )
    orchestrator = RunOrchestrator(registry)
    result = orchestrator.run(orchestrator.plan(request))
    # Stopped from outside, not ended by the backend: `interrupted` (QUARK-1498), not `failed`.
    assert [run.status for run in result.runs] == ["interrupted"]
    assert result.runs[0].error == "its server was lost"
    assert (tmp_path / "out" / "quark_eval_result.yaml").is_file()


# A phase whose child leaves the phase's group (a session of its own) and keeps its stdout open.
_ESCAPED_CHILD = (
    "import subprocess, sys, time, pathlib\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
    "pathlib.Path('pids.txt').write_text(f'{child.pid}')\n"
    "time.sleep(120)\n"
)


def _signal_once_the_child_is_up(tmp_path: Path, signum: int) -> None:
    def send() -> None:
        _wait_for(tmp_path / "pids.txt")
        os.kill(os.getpid(), signum)

    threading.Thread(target=send, daemon=True).start()


@POSIX_ONLY
def test_ctrl_c_does_not_wait_for_a_child_that_left_the_phases_group(tmp_path):
    runner = HostPhaseRunner(term_timeout=2, kill_timeout=2)
    _signal_once_the_child_is_up(tmp_path, signal.SIGINT)
    started = time.monotonic()
    try:
        with pytest.raises(KeyboardInterrupt):
            _run(runner, _ESCAPED_CHILD, tmp_path)
        assert time.monotonic() - started < 30  # not until the escaped child ends (60 s)
    finally:
        os.kill(int((tmp_path / "pids.txt").read_text()), signal.SIGKILL)


@POSIX_ONLY
def test_a_hangup_while_a_phase_runs_ends_its_group_and_unwinds_quark_eval(tmp_path):
    # The phase is in a session of its own, so a closed terminal's SIGHUP reaches quark-eval only.
    assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL
    runner = HostPhaseRunner(term_timeout=10, kill_timeout=10)
    _signal_once_the_child_is_up(tmp_path, signal.SIGHUP)
    with pytest.raises(SystemExit) as raised:
        _run(runner, _PARENT_AND_CHILD, tmp_path)
    assert raised.value.code == 128 + signal.SIGHUP
    assert _gone(int((tmp_path / "pids.txt").read_text())), "the phase's child was left running"
    assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL  # restored once the phase ended


@POSIX_ONLY
def test_a_hangup_handler_already_set_is_left_alone(tmp_path):
    # nohup ignores SIGHUP, and a run that handles it itself keeps its own handling.
    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        _signal_once_the_child_is_up(tmp_path, signal.SIGHUP)
        code = "import pathlib, time; pathlib.Path('pids.txt').write_text('0'); time.sleep(1); print('done')"
        assert _run(HostPhaseRunner(), code, tmp_path).stdout == "done\n"
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
    finally:
        signal.signal(signal.SIGHUP, previous)


def _kill(pid: int) -> None:
    with suppress(OSError):  # gone already (Windows: an invalid parameter, or access denied)
        os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))  # Windows: SIGTERM is TerminateProcess


# A phase whose leader exits at once, leaving a child of its group that still holds its stdout and stderr.
_LEADER_LEAVES_A_CHILD = (
    "import os, pathlib, subprocess, sys\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
    "pathlib.Path('pids.txt').write_text(f'{child.pid} {os.getpid()}')\n"
)


def _child_once_the_leader_left(tmp_path: Path) -> int:
    child, leader = (int(pid) for pid in _wait_for(tmp_path / "pids.txt").split())
    assert _gone(leader), "the phase's leader did not exit"
    return child


def test_cancelling_once_the_leader_left_stops_the_child_still_holding_its_output(tmp_path):
    runner = HostPhaseRunner(term_timeout=5, kill_timeout=5)
    background = _InBackground(runner, _LEADER_LEAVES_A_CHILD, tmp_path)
    child = _child_once_the_leader_left(tmp_path)
    try:
        runner.cancel("the server is gone")
        background.join(30)
        assert isinstance(background.error, PhaseCancelled), background.result
        assert _gone(child), "the child holding the phase's output was left running"
    finally:
        _kill(child)


# A child that ignores the request to stop (Ctrl-Break on Windows, SIGTERM elsewhere) while its leader
# ends on it: the group must be ended whole even though the process it was started from is gone.
_STUBBORN_CHILD = (
    "import os, pathlib, signal, time\n"
    "signal.signal(getattr(signal, 'SIGBREAK', signal.SIGTERM), signal.SIG_IGN)\n"
    "pathlib.Path('pids.txt').write_text(str(os.getpid()))\n"
    "time.sleep(120)\n"
)
_LEADER_WITH_A_STUBBORN_CHILD = (
    f"import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', {_STUBBORN_CHILD!r}])\ntime.sleep(120)\n"
)


def test_a_child_that_ignores_the_request_to_stop_is_ended_after_its_leader_left(tmp_path):
    runner = HostPhaseRunner(term_timeout=5, kill_timeout=5)
    background = _InBackground(runner, _LEADER_WITH_A_STUBBORN_CHILD, tmp_path)
    child = int(_wait_for(tmp_path / "pids.txt"))
    try:
        runner.cancel("the server is gone")
        background.join(60)
        assert isinstance(background.error, PhaseCancelled), background.result
        assert _gone(child), "the child that ignored the request to stop was left running"
    finally:
        _kill(child)


@POSIX_ONLY
def test_ctrl_c_once_the_leader_left_stops_the_child_still_holding_its_output(tmp_path):
    runner = HostPhaseRunner(term_timeout=5, kill_timeout=5)

    def interrupt_once_the_leader_left() -> None:
        _child_once_the_leader_left(tmp_path)
        os.kill(os.getpid(), signal.SIGINT)

    threading.Thread(target=interrupt_once_the_leader_left, daemon=True).start()
    try:
        with pytest.raises(KeyboardInterrupt):
            _run(runner, _LEADER_LEAVES_A_CHILD, tmp_path)
        assert _gone(int(_wait_for(tmp_path / "pids.txt").split()[0])), "the phase's child was left running"
    finally:
        _kill(int(_wait_for(tmp_path / "pids.txt").split()[0]))


def test_a_phase_whose_log_cannot_be_written_is_stopped_and_the_error_reaches_the_caller(tmp_path):
    (tmp_path / "stdout.log").mkdir()  # so the log cannot be opened as a file
    # More than a pipe holds: with nobody reading its stdout, the phase would block on it forever.
    code = "import sys, time; sys.stdout.write('x' * 1_000_000); sys.stdout.flush(); time.sleep(120)"
    background = _InBackground(HostPhaseRunner(term_timeout=5, kill_timeout=5), code, tmp_path)
    background.join(30)
    assert isinstance(background.error, OSError), background.result


def test_the_log_follows_output_that_has_not_ended_its_line(tmp_path):
    runner = HostPhaseRunner(term_timeout=5, kill_timeout=5)
    code = "import sys, time; sys.stdout.write('working...'); sys.stdout.flush(); time.sleep(120)"
    background = _InBackground(runner, code, tmp_path)
    try:
        assert _wait_for(tmp_path / "stdout.log", timeout=10) == "working..."
    finally:
        runner.cancel("seen")
        background.join(30)


def test_line_endings_are_translated_as_text_mode_would_even_across_reads(tmp_path):
    # A \r\n split over two writes is one line end, and a lone \r (a progress bar's) is one too.
    code = (
        "import sys, time; o = sys.stdout.buffer\n"
        "o.write(b'a\\r'); o.flush(); time.sleep(0.3); o.write(b'\\nb\\rc'); o.flush()"
    )
    assert _run(HostPhaseRunner(), code, tmp_path).stdout == "a\nb\nc"


def test_a_thread_that_cannot_start_does_not_leave_the_phase_running(tmp_path, monkeypatch):
    started: list[subprocess.Popen[bytes]] = []
    real_popen = phase_runner.subprocess.Popen

    def popen(*args, **kwargs):
        started.append(real_popen(*args, **kwargs))
        return started[-1]

    def cannot_start(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(phase_runner.subprocess, "Popen", popen)
    monkeypatch.setattr(phase_runner.threading.Thread, "start", cannot_start)
    with pytest.raises(RuntimeError, match="can't start new thread"):
        _run(HostPhaseRunner(term_timeout=5, kill_timeout=5), "import time; time.sleep(120)", tmp_path)
    assert started and started[0].poll() is not None, "the phase was left running"


# quark-eval in a process of its own, running one phase that ignores SIGTERM (so stopping it takes the
# term timeout): a signal that ends quark-eval at once must end that process, not the test run.
_QUARK_EVAL = (
    "import os, sys\n"
    "from pathlib import Path\n"
    f"from {_PACKAGE}.backend import Phase\n"
    f"from {_PACKAGE}.phase_runner import HostPhaseRunner\n"
    "phase = Phase(argv=[sys.executable, '-c', sys.argv[1]])\n"
    "here = Path.cwd()\n"
    "HostPhaseRunner(term_timeout=5, kill_timeout=5).run(\n"
    "    phase, cwd=here, env=dict(os.environ), stdout_log=here / 'out.log', stderr_log=here / 'err.log'\n"
    ")\n"
)
_IGNORES_SIGTERM = (
    "import pathlib, signal, subprocess, sys, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "child = subprocess.Popen([sys.executable, '-c', 'import signal, time; "
    "signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(120)'])\n"
    "pathlib.Path('pids.txt').write_text(f'{child.pid}')\n"
    "time.sleep(120)\n"
)


def _quark_eval_signalled(tmp_path: Path, *signals: int) -> tuple[int, int]:
    """Start ``_QUARK_EVAL``, send it ``signals`` a second apart once its phase is up, and return
    its exit code and the pid of the phase's child."""
    process = subprocess.Popen([sys.executable, "-c", _QUARK_EVAL, _IGNORES_SIGTERM], cwd=tmp_path, env=_child_env())
    try:
        child = int(_wait_for(tmp_path / "pids.txt"))
        for signum in signals:
            process.send_signal(signum)
            time.sleep(1)
        return process.wait(timeout=60), child
    finally:
        process.kill()


@POSIX_ONLY
def test_a_sigterm_while_a_phase_runs_ends_its_group_and_unwinds_quark_eval(tmp_path):
    # Without a launched server nothing else handles SIGTERM, and the phase is in a session of its own.
    code, child = _quark_eval_signalled(tmp_path, signal.SIGTERM)
    try:
        assert code == 128 + signal.SIGTERM
        assert _gone(child), "the phase's child was left running"
    finally:
        _kill(child)


@POSIX_ONLY
def test_a_second_hangup_while_the_group_is_being_stopped_does_not_leave_it_running(tmp_path):
    code, child = _quark_eval_signalled(tmp_path, signal.SIGHUP, signal.SIGHUP)
    try:
        assert code == 128 + signal.SIGHUP
        assert _gone(child), "the phase's child was left running"
    finally:
        _kill(child)


def test_the_caller_learns_the_pid_of_each_phase_while_it_still_runs(tmp_path):
    seen: list[int] = []
    runner = HostPhaseRunner(on_started=seen.append)
    code = (
        "import os, pathlib, time; pathlib.Path('pid.txt').write_text(f'{os.getpid()} {os.getppid()}'); time.sleep(0.5)"
    )
    _run(runner, code, tmp_path)
    own, parent = (int(pid) for pid in (tmp_path / "pid.txt").read_text().split())
    # The process the runner started, once. On Windows a venv's python.exe is a launcher that runs the interpreter
    # as its child, so the phase's code sees itself as the launcher's child.
    assert len(seen) == 1 and seen[0] in (own, parent)
    _run(runner, "print('second')", tmp_path)
    assert len(seen) == 2  # and again for the next phase


def test_a_phase_is_still_running_when_the_caller_learns_its_pid(tmp_path):
    alive: list[bool] = []
    runner = HostPhaseRunner(on_started=lambda pid: alive.append(_alive(pid)))
    _run(runner, "import time; time.sleep(0.5)", tmp_path)
    assert alive == [True]


def test_the_caller_may_cancel_from_the_started_hook(tmp_path):
    def cancel_it(pid: int) -> None:
        runner.cancel("not this one")

    runner = HostPhaseRunner(term_timeout=5, kill_timeout=5, on_started=cancel_it)
    started = time.monotonic()
    with pytest.raises(PhaseCancelled, match="not this one"):
        _run(runner, "import time; time.sleep(120)", tmp_path)
    assert time.monotonic() - started < 60  # stopped, not waited for


def test_what_the_started_hook_raises_stops_the_phase_and_reaches_the_caller(tmp_path):
    pids: list[int] = []

    def refuse(pid: int) -> None:
        pids.append(pid)
        raise ValueError("cannot record it")

    with pytest.raises(ValueError, match="cannot record it"):
        _run(
            HostPhaseRunner(term_timeout=5, kill_timeout=5, on_started=refuse), "import time; time.sleep(120)", tmp_path
        )
    assert pids and _gone(pids[0]), "the phase was left running"


def test_each_workload_runs_its_phases_with_a_runner_of_its_own(tmp_path, monkeypatch):
    made: list[PhaseRunner] = []

    class Recorded(_CancelledRunner):
        def __init__(self) -> None:
            made.append(self)

    monkeypatch.setattr("quark_eval.orchestrator.HostPhaseRunner", Recorded)
    registry = BackendRegistry()
    registry._extra["fake"] = lambda: _FakeBackend()
    request = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": "http://h/v1"}}},
            "output_dir": str(tmp_path / "out"),
            "workloads": [
                {"id": "a", "runtime": {"kind": "subprocess"}, "backend": "fake", "service": "m", "tasks": ["t"]},
                {"id": "b", "runtime": {"kind": "subprocess"}, "backend": "fake", "service": "m", "tasks": ["t"]},
            ],
        }
    )
    orchestrator = RunOrchestrator(registry)
    orchestrator.run(orchestrator.plan(request))
    assert len(made) == 2 and made[0] is not made[1]  # a cancel of one workload's runner stops only its phases
