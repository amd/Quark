#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""The OS layer (QUARK-681 D18): the same tests run on Linux and Windows; the few that only
mean something on one OS say so."""

from __future__ import annotations

import importlib.metadata
import json
import os
import shutil
import stat
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest
from cli_core_fakes import REPO_ROOT, fixture_service

from quark.experimental.cli.core.environment import CACHE_VAR, default_cache_root, remove_tree, venv_python
from quark.experimental.cli.core.errors import EnvironmentBuildError
from quark.experimental.cli.core.host import ACCELERATOR_VAR, Host, HostProbe
from quark.experimental.cli.core.lock import FileLock

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows behaviour")
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX behaviour")
CHILD_ENV = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")])}


def test_the_host_is_this_os() -> None:
    host = Host.current()
    assert host.name == ("Windows" if sys.platform == "win32" else "POSIX")
    assert venv_python(Path("v")) == Path("v") / host.venv_python
    assert 130 in host.interrupted_exit_codes


def test_cache_root_can_be_moved(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv(CACHE_VAR, str(tmp_path / "c"))
    assert default_cache_root() == tmp_path / "c"
    monkeypatch.delenv(CACHE_VAR)
    assert default_cache_root() == Host.current().cache_root() / "quark-cli"


@posix_only
def test_posix_cache_root_follows_xdg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert Host.current().cache_root() == tmp_path


@posix_only
@pytest.mark.parametrize(("platform", "cache"), [("linux", ".cache"), ("darwin", "Library/Caches")])
def test_posix_cache_root_is_the_platforms_own(
    platform: str, cache: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr("sys.platform", platform)
    assert Host.current().cache_root() == tmp_path / cache


@windows_only
def test_windows_cache_root_is_local_app_data(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert Host.current().cache_root() == tmp_path


def test_pid_alive_tells_live_from_dead_without_signalling() -> None:
    host = Host.current()
    assert host.pid_alive(os.getpid())
    dead = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    assert not host.pid_alive(int(dead.stdout))
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert host.pid_alive(sleeper.pid)
        assert sleeper.poll() is None  # asking did not interrupt it (os.kill(pid, 0) is Ctrl-C on Windows)
    finally:
        sleeper.kill()
        sleeper.wait()


def test_lock_holder_is_readable_by_another_process_while_held(tmp_path: Path) -> None:
    """Windows locks are mandatory; the locked byte must not cover the holder's details."""
    path = tmp_path / "x.lock"
    read = "import json, sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['pid'])"
    with FileLock(path):
        out = subprocess.run([sys.executable, "-c", read, str(path)], capture_output=True, text=True, check=True)
        assert int(out.stdout) == os.getpid()


def test_another_process_cannot_take_a_held_lock(tmp_path: Path) -> None:
    path = tmp_path / "x.lock"
    take = (
        "import sys\nfrom pathlib import Path\n"
        "from quark.experimental.cli.core.lock import FileLock, LockBusyError\n"
        "try:\n    FileLock(Path(sys.argv[1]), timeout=0).__enter__()\nexcept LockBusyError as e:\n"
        "    print(e.details['holder']['pid'])\n    sys.exit(3)\n"
    )
    with FileLock(path):
        busy = subprocess.run([sys.executable, "-c", take, str(path)], capture_output=True, text=True, env=CHILD_ENV)
        assert busy.returncode == 3 and int(busy.stdout) == os.getpid(), busy.stderr
    free = subprocess.run([sys.executable, "-c", take, str(path)], capture_output=True, text=True, env=CHILD_ENV)
    assert free.returncode == 0, free.stderr


def test_console_output_is_utf8_through_a_pipe() -> None:
    code = "from quark.experimental.cli.core.host import Host; Host.current().configure_console(); print('模型 ü')"
    env = {**CHILD_ENV, "PYTHONUTF8": "0"}
    env.pop("PYTHONIOENCODING", None)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, env=env, check=True).stdout
    assert out.decode("utf-8").strip() == "模型 ü"


def test_remove_tree_removes_read_only_files(tmp_path: Path) -> None:
    tree = tmp_path / "venv" / "objects"
    tree.mkdir(parents=True)
    (tree / "pack").write_text("x", encoding="utf-8")
    (tree / "pack").chmod(stat.S_IREAD)
    remove_tree(tmp_path / "venv")
    assert not (tmp_path / "venv").exists()


@windows_only
def test_windows_builds_git_long_paths_into_uv_environment() -> None:
    environ = Host.current().build_environ(
        {"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "a.b", "GIT_CONFIG_VALUE_0": "c"}
    )
    assert environ["GIT_CONFIG_COUNT"] == "2" and environ["GIT_CONFIG_KEY_1"] == "core.longpaths"
    assert environ["GIT_CONFIG_KEY_0"] == "a.b"


@posix_only
def test_posix_leaves_the_uv_environment_alone() -> None:
    assert Host.current().build_environ({"A": "1"}) == {"A": "1"}


def test_plan_json_records_no_environment_values(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Secrets live in environment variables; the run record never copies them."""
    monkeypatch.setenv("QUARK_CLI_TEST_SECRET_TOKEN", "s3cr3t")
    qcli = fixture_service(tmp_path)
    result = qcli.run(qcli.plan("demo", "echo", environment="current", message="hi"))
    assert "s3cr3t" not in (result.run_dir / "plan.json").read_text(encoding="utf-8")


# --- HostProbe --------------------------------------------------------------------------------


class _Dist:
    def __init__(self, direct_url: str | None, version: str = "0.14.0") -> None:
        self.direct_url, self.version = direct_url, version

    def read_text(self, name: str) -> str | None:
        return self.direct_url


def test_probe_reads_how_amd_quark_is_installed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def probe_with(dist: object) -> tuple[str, ...]:
        monkeypatch.setattr(importlib.metadata, "packages_distributions", lambda: {"quark": ["amd-quark"]})
        monkeypatch.setattr(importlib.metadata, "distribution", lambda name: dist)
        return HostProbe().quark_install_spec

    url = tmp_path.as_uri()
    assert probe_with(_Dist(json.dumps({"url": url, "dir_info": {"editable": True}}))) == ("-e", str(tmp_path))
    assert probe_with(_Dist(json.dumps({"url": url}))) == (str(tmp_path),)
    assert probe_with(_Dist(None)) == ("amd-quark==0.14.0",)

    def missing(name: str) -> None:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "distribution", missing)
    with pytest.raises(EnvironmentBuildError, match="not installed"):
        HostProbe().quark_install_spec  # noqa: B018


def test_probe_reproduces_remote_and_nightly_installs(monkeypatch: pytest.MonkeyPatch) -> None:
    """A commit, a URL or a nightly is reinstalled as such, never replaced by a PyPI release."""
    names = {"quark": ["amd-quark"]}
    monkeypatch.setattr(importlib.metadata, "packages_distributions", lambda: names)
    dists: dict[str, _Dist] = {}
    monkeypatch.setattr(importlib.metadata, "distribution", lambda name: dists[name])

    def probe_with(direct_url: dict[str, object] | None, name: str = "amd-quark") -> tuple[str, ...]:
        names["quark"] = [name]
        dists[name] = _Dist(json.dumps(direct_url) if direct_url else None)
        return HostProbe().quark_install_spec

    vcs = {"url": "https://github.com/amd/quark", "vcs_info": {"vcs": "git", "commit_id": "abc123"}}
    assert probe_with(vcs) == ("amd-quark @ git+https://github.com/amd/quark@abc123",)
    wheel = {"url": "https://host/amd_quark-0.14-py3-none-any.whl", "archive_info": {}}
    assert probe_with(wheel) == ("amd-quark @ https://host/amd_quark-0.14-py3-none-any.whl",)
    assert probe_with({**vcs, "subdirectory": "py"}) == (
        "amd-quark @ git+https://github.com/amd/quark@abc123#subdirectory=py",
    )
    assert probe_with(None, "amd-quark-nightly") == ("amd-quark-nightly==0.14.0",)


def test_probe_needs_uv(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda name, path=None: None)
    with pytest.raises(EnvironmentBuildError, match="--no-venv"):
        HostProbe().uv  # noqa: B018
    monkeypatch.setattr(shutil, "which", lambda name, path=None: "/bin/uv")
    assert HostProbe().uv == "/bin/uv"


def test_probe_finds_uv_next_to_this_python(monkeypatch: pytest.MonkeyPatch) -> None:
    """amd-quark[cli] installed uv into a venv whose bin directory is not on PATH."""
    searched: list[str | None] = []

    def which(name: str, path: str | None = None) -> str | None:
        searched.append(path)
        return None if path is None else str(Path(path.split(os.pathsep)[0]) / "uv")

    monkeypatch.setattr(shutil, "which", which)
    assert HostProbe().uv == str(Path(sysconfig.get_path("scripts")) / "uv")
    assert searched[0] is None and str(Path(sys.executable).parent) in str(searched[1])


def test_probe_detects_the_accelerator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ACCELERATOR_VAR, raising=False)
    monkeypatch.setattr(Host.current(), "rocm_runtime", lambda: "7.2.3")
    assert HostProbe().accelerator == "rocm-7.2.3" and HostProbe().accelerator_extra == "rocm"
    monkeypatch.setattr(Host.current(), "rocm_runtime", lambda: None)
    monkeypatch.setattr(shutil, "which", lambda name: None)
    assert HostProbe().accelerator == "cpu"
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "570.86\n"))
    assert HostProbe().accelerator == "cuda-driver-570.86" and HostProbe().accelerator_extra == "cuda"

    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("nvidia-smi failed")

    monkeypatch.setattr(subprocess, "run", broken)
    assert HostProbe().accelerator == "cuda"


@posix_only
def test_posix_reads_the_rocm_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("ROCM_PATH", str(tmp_path))
    assert Host.current().rocm_runtime() is None
    (tmp_path / ".info").mkdir()
    (tmp_path / ".info" / "version").write_text("7.2.3-54\n", encoding="utf-8")
    assert Host.current().rocm_runtime() == "7.2.3-54"


@posix_only
def test_posix_lock_errors_other_than_busy_are_raised(tmp_path: Path) -> None:
    with open(os.devnull, encoding="utf-8") as f, pytest.raises(OSError):
        Host.current().try_lock(_ClosedFile(f))  # type: ignore[arg-type]


class _ClosedFile:
    """A file whose descriptor is invalid: flock fails with EBADF, which is not "busy"."""

    def __init__(self, f: object) -> None:
        self.f = f

    def fileno(self) -> int:
        return 10**6


@posix_only
def test_posix_pid_alive_for_a_process_of_another_user() -> None:
    assert Host.current().pid_alive(1)  # init: alive, owned by root (EPERM unless we are root)
    Host.current().configure_console()  # nothing to do on POSIX
