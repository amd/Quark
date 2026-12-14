# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""What the recovery of servers a killed quark-eval left rests on: who owns a process, what a process
is (its start time and command line), the records of launched servers, and the host's way to stop a
group it did not start."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time

import pytest

from quark_eval import envs
from quark_eval.host import Host, ProcessStatus
from quark_eval.process_owner import Process, ProcessOwner, ProcessState
from quark_eval.server_registry import ServerRecord, ServerRegistry

needs_proc = pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="reads /proc")


def _record(pid: int = 42, **changes) -> ServerRecord:
    fields = {
        "owner": ProcessOwner("host-1", 7, "99"), "pid": pid, "pgid": pid, "started": "123", "command": "vllm",
        "service": "m", "log": "/out/logs/server-m.log", "launched": 1.5,
    }  # fmt: skip
    return ServerRecord(**{**fields, **changes})


def test_a_record_survives_a_round_trip_through_its_file(tmp_path):
    registry = ServerRegistry(tmp_path / "servers")
    path = registry.add(_record())
    assert path == tmp_path / "servers" / "host-1-42.json"
    assert list(registry.entries()) == [(path, _record())]
    registry.remove(path)
    registry.remove(path)  # gone already is fine
    assert list(registry.entries()) == []


def test_records_of_different_hosts_and_pids_are_kept_apart(tmp_path):
    registry = ServerRegistry(tmp_path)
    paths = {
        registry.add(_record(3)),
        registry.add(_record(4)),
        registry.add(_record(3, owner=ProcessOwner("host/2:x", 7, "99"))),
    }
    assert len(paths) == 3 and {p.parent for p in paths} == {tmp_path}  # an odd host name stays one file name


@pytest.mark.parametrize(
    "change",
    [
        {"owner": None}, {"owner": 7}, {"owner": ["h", 7, "1"]}, {"pid": None}, {"pid": "42"}, {"pid": True},
        {"pgid": [1]}, {"started": None}, {"command": 3}, {"service": None}, {"log": {}}, {"launched": "now"},
    ],
)  # fmt: skip
def test_a_record_with_a_field_of_the_wrong_type_is_not_a_record_and_aborts_nothing(tmp_path, change):
    data = json.loads(_record().to_json()) | change
    (tmp_path / "bad.json").write_text(json.dumps(data), encoding="utf-8")
    registry = ServerRegistry(tmp_path)
    registry.add(_record(5))  # a good one beside it is still read
    assert [(p.name, r is not None) for p, r in registry.entries()] == [("bad.json", False), ("host-1-5.json", True)]


@pytest.mark.parametrize("pid", [0, 1, -1, -5, 2**22, 2**70])
@pytest.mark.parametrize("field", ["pid", "pgid"])
def test_a_record_naming_no_pid_of_ours_is_not_a_record_and_aborts_nothing(tmp_path, field, pid):
    """``kill(-1)`` reaches everything and a huge id overflows: neither may come from a file."""
    data = json.loads(_record().to_json()) | {field: pid}
    (tmp_path / "bad.json").write_text(json.dumps(data), encoding="utf-8")
    registry = ServerRegistry(tmp_path)
    registry.add(_record(5))
    assert [(p.name, r is not None) for p, r in registry.entries()] == [("bad.json", False), ("host-1-5.json", True)]


def test_a_write_flushes_the_record_to_disk_before_it_is_renamed(monkeypatch, tmp_path):
    synced = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: synced.append(os.fstat(fd).st_size) or real(fd))
    ServerRegistry(tmp_path).add(_record())
    assert synced and synced[0] > 0  # the content was in the file when it was synced


def test_a_write_that_fails_leaves_no_staged_file_and_no_record(monkeypatch, tmp_path):
    def broken(fd):
        raise OSError("disk full")

    monkeypatch.setattr(os, "fsync", broken)
    with pytest.raises(OSError, match="disk full"):
        ServerRegistry(tmp_path).add(_record())
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "text",
    [
        "{not json", "[]", '{"owner": "host-1:7:99"}', '{"owner": "garbage"}', '{"owner": "h:x:y", "pid": 1}',
        '{"owner": null}', '{"owner": 7}', '{"owner": ["h", 7, "1"]}', '"text"', "null",
    ],
)  # fmt: skip
def test_a_file_that_is_not_a_record_is_reported_as_such_not_skipped(tmp_path, text):
    (tmp_path / "bad.json").write_text(text, encoding="utf-8")
    assert list(ServerRegistry(tmp_path).entries()) == [(tmp_path / "bad.json", None)]


def test_a_write_leaves_no_half_written_file(tmp_path):
    registry = ServerRegistry(tmp_path)
    registry.add(_record())
    assert [p.name for p in tmp_path.iterdir()] == ["host-1-42.json"]


def test_the_registry_is_in_the_cache_next_to_the_venvs(monkeypatch, tmp_path):
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "cache"))
    assert ServerRegistry.default().root == tmp_path / "cache" / "servers"
    with envs.VenvCache.under(tmp_path / "other").activate():  # the cache an Evaluator was given
        assert ServerRegistry.default().root == tmp_path / "other" / "servers"


def test_an_owner_is_what_its_label_says():
    owner = ProcessOwner.current()
    assert ProcessOwner.parse(str(owner)) == owner
    assert owner.host == socket.gethostname() and owner.pid == os.getpid() and not owner.gone()
    assert ProcessOwner.parse("not a label") is None and ProcessOwner.parse("h:x:1") is None


def test_the_host_names_the_pid_namespace_it_is_in():
    namespace = Host.current().pid_namespace()
    assert namespace == "" or namespace.isascii() and namespace.isdigit()  # "" where the OS has none
    assert ProcessOwner.current().namespace == namespace


@needs_proc
def test_a_stat_that_is_not_utf8_or_not_shaped_as_the_kernel_writes_it_is_read_not_raised(monkeypatch):
    """A process name with bytes that are not UTF-8 (a C locale, a program naming itself so) must not
    take recovery down with a ``UnicodeDecodeError``, nor a short line with an ``IndexError``."""
    host = Host.current()
    stat = b"1 (n\xffame) S " + b" ".join(str(i).encode() for i in range(1, 20)) + b"\n"

    def read(self, encoding=None, errors=None):
        return stat.decode(encoding or "ascii", errors or "strict")

    monkeypatch.setattr("pathlib.Path.read_text", read)
    assert host.process_start_time(1) == "19" and host.process_is_zombie(1) is False
    stat = b"1 (short) S 1 2"
    assert host.process_start_time(1) is None and host.process_is_zombie(1) is None
    stat = b"garbage without a parenthesis"
    assert host.process_start_time(1) is None


def test_a_process_that_runs_is_told_from_one_that_ended_without_signalling_anything():
    """Not skipped on Windows: ``os.kill(pid, 0)`` is Ctrl-C there, which would hit this very test run."""
    host = Host.current()
    assert host.process_status(os.getpid()) is ProcessStatus.RUNNING
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert host.process_status(child.pid) is ProcessStatus.RUNNING
    finally:
        child.kill()
        child.wait()
    assert host.process_status(child.pid) is ProcessStatus.GONE
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    assert host.process_status(finished.pid) is ProcessStatus.GONE


def test_an_owner_is_gone_once_its_process_has_ended_and_not_before():
    here = socket.gethostname()
    assert not ProcessOwner.current().gone()  # this process runs: asking must not disturb it
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    assert ProcessOwner(here, finished.pid, "").gone()
    assert not ProcessOwner("another-host", finished.pid, "").gone()


@needs_proc
def test_a_running_process_is_told_from_a_dead_one_and_from_a_zombie():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.2)"])
    started = Process(child.pid).start_time()
    assert started and Process(child.pid).is_running(started)
    assert not Process(child.pid).is_running("1")  # another start time: the pid was reused
    deadline = time.monotonic() + 5
    while Process(child.pid).is_running(started) and time.monotonic() < deadline:  # ended, not yet reaped: a zombie
        time.sleep(0.05)
    assert Process(child.pid).start_time() == started and not Process(child.pid).is_running(started)
    child.wait()
    assert Process(child.pid).start_time() is None


@needs_proc
def test_a_pid_is_told_ended_from_reused_from_running():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.2)"])
    started = Process(child.pid).start_time()
    assert started and Process(child.pid).state(started) is ProcessState.RUNNING
    assert Process(child.pid).state("1") is ProcessState.REUSED  # not that process: the pid is another's
    deadline = time.monotonic() + 5
    while Process(child.pid).state(started) is ProcessState.RUNNING and time.monotonic() < deadline:
        time.sleep(0.05)
    assert Process(child.pid).state(started) is ProcessState.ENDED  # a zombie
    child.wait()
    assert Process(child.pid).state(started) is ProcessState.ENDED  # gone


@needs_proc
def test_an_owner_that_ended_but_was_not_reaped_is_gone():
    child = subprocess.Popen([sys.executable, "-c", "pass"])
    started = Process(child.pid).start_time() or ""
    deadline = time.monotonic() + 5
    while Process(child.pid).is_running(started) and time.monotonic() < deadline:
        time.sleep(0.02)
    owner = ProcessOwner(socket.gethostname(), child.pid, started)
    try:
        assert Host.current().process_status(child.pid) is ProcessStatus.RUNNING  # signal 0 still reaches a zombie
        assert owner.gone()
    finally:
        child.wait()
    assert owner.gone()
    assert not ProcessOwner(socket.gethostname(), os.getpid(), Process(os.getpid()).start_time() or "").gone()


@needs_proc
def test_the_command_line_names_what_the_process_runs():
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(5)", "marker"])
    try:
        deadline = time.monotonic() + 5
        while (
            "marker" not in (Process(child.pid).command_line() or []) and time.monotonic() < deadline
        ):  # until it has exec'd
            time.sleep(0.02)
        assert Process(child.pid).command_line()[-1] == "marker"
    finally:
        child.kill()
        child.wait()
    assert Process(child.pid).command_line() is None  # no such process


def test_the_host_answers_what_it_knows_of_a_process_and_says_so_when_it_cannot_tell():
    host = Host.current()
    if sys.platform == "win32":  # no start time, zombie state or command line to ask: "cannot tell", never a guess
        assert host.process_start_time(os.getpid()) == ""
        assert host.process_is_zombie(os.getpid()) is None
        assert host.process_command_line(os.getpid()) is None
    elif os.path.exists("/proc/self/stat"):
        assert host.process_start_time(os.getpid())
        assert host.process_is_zombie(os.getpid()) is False
        assert host.process_command_line(os.getpid())
        finished = subprocess.Popen([sys.executable, "-c", "pass"])
        finished.wait()
        assert host.process_start_time(finished.pid) is None  # no such process
        assert host.process_is_zombie(finished.pid) is None
        assert host.process_command_line(finished.pid) is None


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX")
def test_the_host_reads_and_stops_a_group_it_did_not_start():
    host = Host.current()
    assert host.group_of(os.getpid()) == os.getpgid(0)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], **host.group_popen_kwargs())
    assert host.group_of(child.pid) == child.pid  # leads a group of its own
    host.stop_process_group(child.pid, force=False)
    assert child.wait(timeout=10) != 0
    host.stop_process_group(child.pid, force=True)  # a group that is gone is fine
    assert host.group_of(child.pid) is None


def test_the_host_says_whether_a_group_has_members_left():
    host = Host.current()
    if host.group_of(os.getpid()) is None:
        pytest.skip("this OS has no process groups")
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], **host.group_popen_kwargs())
    try:
        assert host.group_has_members(child.pid) is True
    finally:
        host.stop_process_group(child.pid, force=True)
        child.wait()
    assert host.group_has_members(child.pid) is False


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="needs /proc to tell a zombie from a live process")
def test_a_group_whose_only_member_is_a_zombie_has_none_left():
    # A dead server's killed worker is a zombie until init or a subreaper reaps it, which on a loaded
    # machine takes a while; a zombie holds nothing and cannot be signalled, so it is no member left
    # (QUARK-1966). Here the child is its group's only member, and this test, its parent, reaps it
    # only at the end: a zombie for as long as the test needs.
    host = Host.current()
    child = subprocess.Popen([sys.executable, "-c", "pass"], **host.group_popen_kwargs())
    try:
        deadline = time.monotonic() + 30
        while host.process_is_zombie(child.pid) is not True and time.monotonic() < deadline:
            time.sleep(0.05)
        assert host.process_is_zombie(child.pid) is True, "the child did not end"
        os.killpg(child.pid, 0)  # signal 0 still finds the group: it counts the zombie, the old answer
        assert host.group_has_members(child.pid) is False
    finally:
        child.wait()
    assert host.group_has_members(child.pid) is False


@pytest.mark.skipif(not os.path.exists("/proc/self/stat"), reason="needs /proc to tell a zombie from a live process")
def test_a_member_whose_main_thread_exited_while_another_runs_is_left():
    # /proc shows such a process as a zombie (Z), with its live threads counted: it still runs.
    host = Host.current()
    code = (
        "import ctypes, threading, time\n"
        "threading.Thread(target=time.sleep, args=(60,)).start()\n"
        "ctypes.CDLL(None).pthread_exit(None)\n"
    )
    child = subprocess.Popen([sys.executable, "-c", code], **host.group_popen_kwargs())
    try:
        deadline = time.monotonic() + 30
        while host.process_is_zombie(child.pid) is not True and time.monotonic() < deadline:
            time.sleep(0.05)
        assert host.process_is_zombie(child.pid) is True, "the main thread did not exit"
        assert host.group_has_members(child.pid) is True
    finally:
        host.stop_process_group(child.pid, force=True)
        child.wait()


@pytest.mark.skipif(sys.platform == "win32", reason="process groups are POSIX")
def test_a_group_proc_does_not_show_is_answered_by_signal_0(monkeypatch):
    # /proc that hides the members (or cannot be read) is no proof the group is empty.
    host = Host.current()
    monkeypatch.setattr(type(host), "_proc_stat", lambda self, pid: None)
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], **host.group_popen_kwargs())
    try:
        assert host.group_has_members(child.pid) is True
    finally:
        host.stop_process_group(child.pid, force=True)
        child.wait()
    assert host.group_has_members(child.pid) is False
