# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The OS layer: the same behaviour from ``Host`` and ``FileLock`` on every OS quark-eval runs on.

Nothing here names an OS; CI runs it on Linux and on Windows.
"""

from __future__ import annotations

import io
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import venv
from pathlib import Path

import pytest

import quark_eval
from quark_eval.host import FileLock, Host, HostSupport

from .utils.tree import TREE

# A child process does not get the import aliasing of the test run (tests/utils/mounted_package.py), so it names
# the package the run is configured for: the one the host mounts, or quark_eval.
_PACKAGE = os.environ.get("QUARK_EVAL_TEST_PACKAGE", "quark_eval")


def _child_env() -> dict[str, str]:
    """The environment of a child that imports the package. Standalone it finds it in the source tree. Mounted it
    finds it as the host does (installed, or on the PYTHONPATH this run was given): a path to the source would also
    make the standalone name importable, and the child would then run a copy of the package the host does not."""
    env = dict(os.environ)
    if _PACKAGE == "quark_eval":
        env["PYTHONPATH"] = str(Path(quark_eval.__file__).resolve().parents[1])
    return env


def _lock(path: Path) -> FileLock:
    return Host.current().file_lock(path)


def test_a_held_lock_excludes_everyone_else(tmp_path):
    path = tmp_path / "x.lock"
    assert not _lock(path).is_held
    with _lock(path).hold(wait=False) as held:
        assert held
        assert _lock(path).is_held
        with _lock(path).hold(wait=False) as again:
            assert not again
    assert not _lock(path).is_held


def test_a_waiter_gets_the_lock_once_it_is_released(tmp_path):
    path = tmp_path / "x.lock"
    got = threading.Event()

    def wait_for_it():
        with _lock(path).hold(wait=True) as held:
            assert held
            got.set()

    with _lock(path).hold(wait=False):
        waiter = threading.Thread(target=wait_for_it)
        waiter.start()
        assert not got.wait(0.5)
    waiter.join(10)
    assert got.is_set()


def test_a_discarded_lock_file_is_gone(tmp_path):
    lock = _lock(tmp_path / "x.lock")
    with lock.hold(wait=False):
        lock.discard()
    assert not lock.path.exists()


def test_whoever_waited_on_a_discarded_lock_holds_the_lock_at_its_path(tmp_path):
    path = tmp_path / "x.lock"
    holding, done = threading.Event(), threading.Event()
    seen: dict[str, bool] = {}

    def wait_for_it():
        with _lock(path).hold(wait=True) as held:
            seen["held"] = held
            seen["exists"] = path.exists()
            with _lock(path).hold(wait=False) as other:
                seen["excludes"] = not other
            holding.set()
            done.wait(10)

    first = _lock(path)
    with first.hold(wait=False):
        waiter = threading.Thread(target=wait_for_it)
        waiter.start()
        assert not holding.wait(0.5)  # it waits on the file this holder is about to discard
        first.discard()
    assert holding.wait(10)
    done.set()
    waiter.join(10)
    assert seen == {"held": True, "exists": True, "excludes": True}


def test_the_os_releases_the_lock_of_a_process_that_dies(tmp_path):
    path = tmp_path / "x.lock"
    holder = (
        f"import sys, time; from pathlib import Path; from {_PACKAGE}.host import Host\n"
        "with Host.current().file_lock(Path(sys.argv[1])).hold(wait=False) as held:\n"
        "    print(held, flush=True); time.sleep(60)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder, str(path)], stdout=subprocess.PIPE, text=True, env=_child_env()
    )
    try:
        assert proc.stdout.readline().strip() == "True"
        assert _lock(path).is_held
    finally:
        proc.kill()
        proc.wait()
        proc.stdout.close()
    deadline = time.monotonic() + 10  # Windows releases it moments after the process is gone
    while _lock(path).is_held and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not _lock(path).is_held


def test_the_venv_interpreter_is_where_a_venv_puts_it(tmp_path):
    venv.create(tmp_path / "v", with_pip=False)
    assert (tmp_path / "v" / Host.current().venv_python).is_file()


def test_what_quark_eval_prints_survives_a_pipe():
    # A pipe is not a console: Python writes to it in the OS's default encoding, which on
    # Windows is an ANSI code page that cannot encode the dry run's box-drawing characters.
    examples = TREE.root / "examples"
    proc = subprocess.run(
        [sys.executable, "-c", f"from {_PACKAGE}.cli import cli; cli()", "run", "--config", "echo.yaml", "--dry-run"],
        cwd=examples,
        capture_output=True,
        env=_child_env(),
    )
    assert proc.returncode == 0, proc.stderr.decode("utf-8", "replace")
    assert "\u2500\u2500 dry-run: backend 'echo'" in proc.stdout.decode("utf-8")
    assert "\u2192 model=" in proc.stderr.decode("utf-8")


_GIT = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _git(*args: str, env: dict[str, str], cwd: Path) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, encoding="utf-8", input="x\n")
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.strip()


@_GIT
def test_git_run_to_build_a_venv_checks_out_paths_longer_than_260_characters(tmp_path):
    # As uv does for a package pinned to a commit (lm-eval's tasks nest deep). The repository is
    # made with git's plumbing, so nothing but the checkout writes the long path.
    env = Host.current().build_environ(
        {
            **os.environ,
            "GIT_AUTHOR_NAME": "t",
            "GIT_AUTHOR_EMAIL": "t@t",
            "GIT_COMMITTER_NAME": "t",
            "GIT_COMMITTER_EMAIL": "t@t",
        }
    )
    deep = "/".join(["d" * 50] * 5) + "/" + "f" * 60 + ".txt"
    source = tmp_path / "source"
    source.mkdir()
    _git("init", "-q", env=env, cwd=source)
    blob = _git("hash-object", "-w", "--stdin", env=env, cwd=source)
    _git("update-index", "--add", "--cacheinfo", f"100644,{blob},{deep}", env=env, cwd=source)
    _git("commit", "-q", "-m", "deep", env=env, cwd=source)
    _git("clone", "-q", str(source), "checkout", env=env, cwd=tmp_path)
    assert _git("ls-files", env=env, cwd=tmp_path / "checkout") == deep
    assert _git("status", "--porcelain", env=env, cwd=tmp_path / "checkout") == ""  # checked out, not missing


@_GIT
def test_the_build_environment_keeps_the_git_settings_already_passed(tmp_path):
    mine = {**os.environ, "GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "user.name", "GIT_CONFIG_VALUE_0": "mine"}
    assert _git("config", "--get", "user.name", env=Host.current().build_environ(mine), cwd=tmp_path) == "mine"


_ELSEWHERE = min(Host.names - {Host.current().name})
"""A host quark-eval runs on that is not this machine, for the checks that name one."""


class _Widget(HostSupport):
    """A pluggable part that does not run on one host."""

    host_support_kind = "widget"
    name = "w"
    unsupported_hosts = {_ELSEWHERE: "it needs that OS's shell."}


class _Elsewhere:
    """The other host, to check against."""

    name = _ELSEWHERE


def test_a_run_stops_on_sigterm_everywhere_and_on_sighup_where_there_is_one():
    # QUARK-1764: a closed terminal or a dropped SSH session sends SIGHUP; Windows has none.
    stops = {signum.name for signum in Host.current().stop_signals}
    assert stops == ({"SIGTERM", "SIGHUP"} if hasattr(signal, "SIGHUP") else {"SIGTERM"})


def test_this_host_is_one_a_part_can_name():
    assert Host.current().name in Host.names


def test_a_part_runs_on_a_host_it_does_not_name():
    _Widget().check_host()  # this machine is not the one it names
    assert HostSupport.unsupported_hosts == {}  # the default: it runs everywhere quark-eval does


def test_a_part_refuses_a_host_it_names_with_its_kind_name_and_reason():
    with pytest.raises(ValueError, match=f"widget 'w' does not run on {_ELSEWHERE}: it needs that OS's shell."):
        _Widget().check_host(_Elsewhere())  # type: ignore[arg-type]


def test_a_part_without_a_name_is_named_by_its_class():
    class Nameless(HostSupport):
        unsupported_hosts = {_ELSEWHERE: "no."}

    with pytest.raises(ValueError, match=f"component 'Nameless' does not run on {_ELSEWHERE}"):
        Nameless().check_host(_Elsewhere())  # type: ignore[arg-type]


@pytest.mark.parametrize("misnamed", [_ELSEWHERE.lower(), "Linux", "Plan9"])
def test_a_part_naming_a_host_quark_eval_does_not_know_is_rejected_when_it_is_defined(misnamed):
    # It would never match Host.name, so the part would be let through where it does not run.
    with pytest.raises(TypeError, match=rf"Misnamed.unsupported_hosts names \['{misnamed}'\], not a host"):

        class Misnamed(HostSupport):
            unsupported_hosts = {misnamed: "no."}


def test_a_combination_is_checked_part_by_part_skipping_what_declares_nothing():
    class Other(HostSupport):
        host_support_kind = "runtime"
        name = "r"
        unsupported_hosts = {_ELSEWHERE: "no process groups."}

    HostSupport.check_all([object(), Other(), _Widget()])  # this machine: fine
    with pytest.raises(ValueError, match=f"runtime 'r' does not run on {_ELSEWHERE}"):  # the first that refuses
        HostSupport.check_all([object(), Other(), _Widget()], _Elsewhere())  # type: ignore[arg-type]


def test_a_file_a_pipe_a_null_device_or_no_file_is_not_a_terminal(tmp_path):
    """A command asks only a user at a terminal. On Windows, isatty() is true for any character
    device, NUL included (a CI job's or a scheduled task's stdin): that is no terminal either."""
    host = Host.current()
    with open(os.devnull, encoding="utf-8") as null, (tmp_path / "f").open("w", encoding="utf-8") as file:
        assert not host.is_terminal(null)
        assert not host.is_terminal(file)
    read, write = os.pipe()
    with os.fdopen(read) as pipe:
        assert not host.is_terminal(pipe)
    os.close(write)
    assert not host.is_terminal(io.StringIO())


@pytest.mark.skipif(sys.platform == "win32", reason="a pseudo-terminal is POSIX's")
def test_a_pseudo_terminal_is_a_terminal():
    primary, secondary = os.openpty()
    try:
        with os.fdopen(secondary, closefd=False) as stream:
            assert Host.current().is_terminal(stream)
    finally:
        os.close(primary)
        os.close(secondary)
