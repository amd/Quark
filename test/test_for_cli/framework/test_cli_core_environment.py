#
# Copyright (C) 2025 - 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Unit tests for where a recipe runs: Environment strategies and the file lock (QUARK-681)."""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import sysconfig
import threading
import time
import venv as venv_module
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import IO

import pytest
from cli_core_fakes import DEMO_PROJECT, FakeInstaller, FakeProbe

from quark.experimental.cli.core import installer as installer_module
from quark.experimental.cli.core.environment import (
    READY_MARKER,
    CurrentInterpreter,
    ExistingVenv,
    ManagedVenv,
    remove_tree,
    venv_python,
)
from quark.experimental.cli.core.errors import (
    ConfirmationRequired,
    EnvironmentBuildError,
    QuarkCLIError,
    RecipeRunError,
    UnsupportedError,
    ValidationError,
    error_from_dict,
)
from quark.experimental.cli.core.host import ACCELERATOR_VAR, Host, HostProbe
from quark.experimental.cli.core.installer import UvInstaller
from quark.experimental.cli.core.lock import FileLock, LockBusyError
from quark.experimental.cli.core.output import RunOutput
from quark.experimental.cli.core.params import Params
from quark.experimental.cli.core.recipe import Recipe, RunContext
from quark.experimental.cli.core.registry import LoadedRecipe
from quark.experimental.cli.core.runner import InProcessRunner, SubprocessRunner, execute
from quark.experimental.cli.core.support_matrix import SupportMatrix

# --- Environment ------------------------------------------------------------------------------


def test_current_interpreter_runs_in_process_without_confirmation() -> None:
    plan = CurrentInterpreter(FakeProbe()).plan()
    assert plan.in_process and not plan.needs_confirmation


def test_each_environment_chooses_its_runner(tmp_path: Path) -> None:
    """--no-venv runs in this process; a venv, managed or the user's, in a process of its own."""
    output = RunOutput()
    assert isinstance(CurrentInterpreter(FakeProbe()).runner(Path(sys.executable), output), InProcessRunner)
    existing = ExistingVenv(tmp_path / "venv", FakeProbe())
    runner = existing.runner(tmp_path / "venv" / "bin" / "python", output)
    assert isinstance(runner, SubprocessRunner) and runner.python == tmp_path / "venv" / "bin" / "python"


def make_project(root: Path, lock: str = "version = 1\n", dependencies: Sequence[str] = ()) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    pyproject = f'[project]\nname = "fam"\nversion = "0"\ndependencies = {json.dumps(list(dependencies))}\n'
    (root / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    (root / "uv.lock").write_text(lock, encoding="utf-8")
    return root


def test_managed_venv_plan_is_pure_then_prepare_builds_once(tmp_path: Path) -> None:
    project = make_project(tmp_path / "fam")
    env = ManagedVenv(tmp_path / "cache", "demo", project, ("glm",), FakeProbe())
    plan = env.plan()
    assert plan.needs_confirmation and not plan.venv_dir.exists()  # type: ignore[union-attr]
    assert plan.project == project and plan.extras == ("rocm", "glm") and plan.quark == ("amd-quark==0.14",)
    installer = FakeInstaller()
    env.prepare(installer)
    assert installer.calls[0][0] == "create_venv"
    assert installer.calls[1:] == [
        ("sync", (project, ("rocm", "glm"), True)),
        ("install_quark", plan.quark),
        ("check_import", "quark"),
    ]
    assert (plan.venv_dir / READY_MARKER).is_file()  # type: ignore[operator]
    again = ManagedVenv(tmp_path / "cache", "demo", project, ("glm",), FakeProbe()).plan()
    assert again.reuse and not again.needs_confirmation


@pytest.mark.parametrize("host", [("amd-quark==0.16",), ("-e", "/src/quark")])
def test_a_pinned_project_keeps_its_own_quark(tmp_path: Path, host: tuple[str, ...]) -> None:
    """A frozen recipe runs on the release its project pins, from the lock, whatever Quark the host
    has: a newer release, or a checkout, which a current project refuses."""
    project = make_project(tmp_path / "fam", dependencies=["amd-quark==0.14", "transformers==5.19.0"])
    probe = FakeProbe()
    probe.__dict__["quark_install_spec"] = host
    env = ManagedVenv(tmp_path / "cache", "demo", project, (), probe)
    plan = env.plan()
    assert plan.quark == ("amd-quark==0.14",) and plan.key_inputs["quark"] == "amd-quark==0.14"
    installer = FakeInstaller()
    env.prepare(installer)
    assert [call[0] for call in installer.calls] == ["create_venv", "sync", "check_import"]  # sync installed it


def test_managed_venv_key_depends_on_lock_extras_and_accelerator(tmp_path: Path) -> None:
    project = make_project(tmp_path / "fam")

    def venv(extras: tuple[str, ...] = (), accelerator: str = "rocm-7.2.3") -> Path:
        return ManagedVenv(tmp_path, "s", project, extras, FakeProbe(accelerator)).venv_dir

    base = venv()
    assert venv() == base  # recipes of a family without an extra of their own share one venv
    assert len({base, venv(("glm",)), venv(accelerator="cuda-driver-570"), venv(accelerator="cpu")}) == 4
    make_project(project, lock="version = 1\n# bumped\n")
    assert venv() != base


def test_a_recipe_without_a_locked_project_cannot_get_a_venv(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="--no-venv"):
        ManagedVenv(tmp_path, "s", None, (), FakeProbe())
    (tmp_path / "fam").mkdir()
    (tmp_path / "fam" / "pyproject.toml").write_text("[project]\n", encoding="utf-8")
    with pytest.raises(ValidationError, match="no uv.lock"):
        ManagedVenv(tmp_path, "s", tmp_path / "fam", (), FakeProbe())


def test_accelerator_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ACCELERATOR_VAR, "cpu")
    assert HostProbe().accelerator == "cpu" and HostProbe().accelerator_extra == "cpu"
    monkeypatch.setenv(ACCELERATOR_VAR, "cu128")
    with pytest.raises(ValidationError, match="cpu, cuda, rocm"):
        HostProbe().accelerator  # noqa: B018


def test_half_built_venv_is_wiped_and_rebuilt(tmp_path: Path) -> None:
    env = ManagedVenv(tmp_path, "s", make_project(tmp_path / "fam"), (), FakeProbe())
    env.venv_dir.mkdir(parents=True)
    (env.venv_dir / "leftover").write_text("x")
    env.prepare(FakeInstaller())
    assert not (env.venv_dir / "leftover").exists() and env.ready


def test_user_venv_without_python_fails_at_plan_time(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        ExistingVenv(tmp_path, FakeProbe()).plan()


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_uv_installer_syncs_a_lock_and_never_replaces_a_venv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real uv, no network: the demo lock has no packages. A project whose Python range excludes
    the venv's must fail, not make uv delete the user's venv and build another one."""
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    uv = UvInstaller(str(shutil.which("uv")))
    venv = tmp_path / "venv"
    uv.create_venv(venv, Path(sys.executable))
    (venv / "users-file").write_text("x")
    uv.sync(venv, venv_python(venv), DEMO_PROJECT, ("cpu", "fail-hard"), exact=False)
    uv.check_import(venv_python(venv), "json")
    newer = make_project(
        tmp_path / "newer",
        lock='version = 1\nrevision = 3\nrequires-python = ">=3.99"\n\n'
        '[[package]]\nname = "fam"\nversion = "0"\nsource = { virtual = "." }\n',
    )
    (newer / "pyproject.toml").write_text(
        '[project]\nname = "fam"\nversion = "0"\nrequires-python = ">=3.99"\n[tool.uv]\npackage = false\n',
        encoding="utf-8",
    )
    with pytest.raises(EnvironmentBuildError):
        uv.sync(venv, venv_python(venv), newer, ("cpu",), exact=False)
    assert (venv / "users-file").is_file()


def test_file_lock_excludes_a_second_holder(tmp_path: Path) -> None:
    path = tmp_path / "x.lock"
    with FileLock(path), path.open("a+") as other:
        assert not FileLock._try_lock(other)
    with path.open("a+") as other:
        assert FileLock._try_lock(other)


# --- concurrency ------------------------------------------------------------------------------


def test_busy_lock_reports_its_holder(tmp_path: Path) -> None:
    path = tmp_path / "x.lock"
    with FileLock(path), pytest.raises(LockBusyError) as excinfo:
        FileLock(path, timeout=0).__enter__()
    holder = excinfo.value.details["holder"]
    assert holder["pid"] == os.getpid() and holder["host"] == socket.gethostname()


def test_lock_falls_back_to_exclusive_file_when_the_filesystem_cannot_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_flock(f: IO[str]) -> bool:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(FileLock, "_try_lock", staticmethod(no_flock))
    path = tmp_path / "x.lock"
    with FileLock(path):
        assert (tmp_path / "x.lock.excl").is_file()
        with pytest.raises(LockBusyError):
            FileLock(path, timeout=0).__enter__()
    assert not (tmp_path / "x.lock.excl").exists()


def test_fallback_lock_of_a_dead_process_is_taken_over(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_flock(f: IO[str]) -> bool:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(FileLock, "_try_lock", staticmethod(no_flock))
    dead = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    (tmp_path / "x.lock.excl").write_text(
        json.dumps({"host": socket.gethostname(), "pid": int(dead.stdout), "time": time.time()})
    )
    with FileLock(tmp_path / "x.lock", timeout=2):
        assert json.loads((tmp_path / "x.lock.excl").read_text(encoding="utf-8"))["pid"] == os.getpid()


def test_other_errors_are_not_mistaken_for_a_busy_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(f: IO[str]) -> bool:
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(FileLock, "_try_lock", staticmethod(broken))
    with pytest.raises(OSError, match="I/O error"):
        FileLock(tmp_path / "x.lock", timeout=0).__enter__()


def test_an_existing_venv_is_used_as_it_is(tmp_path: Path) -> None:
    """--venv is the development path: the user's packages and Quark, nothing installed or approved."""
    venv = tmp_path / "venv"
    FakeInstaller().create_venv(venv, Path(sys.executable))
    plan = ExistingVenv(venv, FakeProbe()).plan()
    assert plan.kind == "existing" and not plan.needs_confirmation and plan.python == venv_python(venv)
    installer = FakeInstaller()
    assert ExistingVenv(venv, FakeProbe()).prepare(installer) == venv_python(venv)
    assert installer.calls == [("check_import", "quark.experimental.cli.core.child")]


def test_an_existing_venv_without_quark_cli_is_reported(tmp_path: Path) -> None:
    venv = tmp_path / "bare"
    venv_module.EnvBuilder(with_pip=False, symlinks=sys.platform != "win32").create(venv)  # sees no quark
    with pytest.raises(EnvironmentBuildError, match="cannot run quark-cli recipes"):
        ExistingVenv(venv, FakeProbe()).prepare(UvInstaller("uv", RunOutput("log", tmp_path / "out.log")))


def test_managed_venv_build_waits_for_another_run(tmp_path: Path) -> None:
    env = ManagedVenv(tmp_path, "s", make_project(tmp_path / "fam"), (), FakeProbe(), lock_timeout=0)
    with FileLock(env.venv_dir.with_name(env.venv_dir.name + ".lock")), pytest.raises(LockBusyError):
        env.prepare(FakeInstaller())
    assert not env.ready


# --- the rest of environments, locks, runners and the uv installer ---------------------------


def test_user_venv_plans_an_install_and_a_ready_managed_venv_is_not_rebuilt(tmp_path: Path) -> None:
    project = make_project(tmp_path / "fam")
    venv = tmp_path / "venv"
    FakeInstaller().create_venv(venv, Path(sys.executable))
    env = ManagedVenv(tmp_path / "cache", "s", project, (), FakeProbe())
    env.prepare(FakeInstaller())
    again = FakeInstaller()
    env.prepare(again)  # e.g. built by another run while this one waited on the lock
    assert again.calls == []


def test_remove_tree_retries_after_making_a_file_writable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "tree").mkdir()
    (tmp_path / "tree" / "f").write_text("x", encoding="utf-8")
    real_unlink = os.unlink
    failed: list[str] = []

    def unlink_once(path: str, *args: object, **kwargs: object) -> None:
        if not failed:
            failed.append(path)
            raise PermissionError(errno.EACCES, "read-only", path)
        real_unlink(path, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(os, "unlink", unlink_once)
    remove_tree(tmp_path / "tree")
    assert failed and not (tmp_path / "tree").exists()


def test_lock_holder_unknown_and_unreadable_fallback_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert FileLock(tmp_path / "none.lock").holder() is None

    def no_flock(f: IO[str]) -> bool:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(FileLock, "_try_lock", staticmethod(no_flock))
    (tmp_path / "x.lock.excl").write_text("not json", encoding="utf-8")
    with pytest.raises(LockBusyError):  # unreadable: never taken over
        FileLock(tmp_path / "x.lock", timeout=0).__enter__()


def test_recipe_interrupt_and_status_without_error(tmp_path: Path) -> None:
    def interrupted(params: Params, ctx: RunContext) -> None:
        raise KeyboardInterrupt

    recipe = Recipe(name="stop", summary="", params=Params, support=SupportMatrix([{}]), run=interrupted)
    result = execute(recipe, Params(), tmp_path)
    assert result.status == "interrupted" and result.exit_code == 130
    with pytest.raises(RecipeRunError, match="interrupted"):
        result.raise_for_status()


@pytest.mark.parametrize(
    ("raised", "code"),
    [
        (ValidationError("bad value"), 2),
        (UnsupportedError("not on this model"), 3),
        (RecipeRunError("diverged"), 5),
        (ConfirmationRequired("approve?"), 5),  # never 4: that asks the caller to approve an install
        (LockBusyError("busy", holder={"pid": 1}), 5),
        (QuarkCLIError("generic"), 5),
    ],
)
def test_a_recipe_ends_only_with_the_codes_it_may_raise(tmp_path: Path, raised: QuarkCLIError, code: int) -> None:
    def run(params: Params, ctx: RunContext) -> None:
        raise raised

    recipe = Recipe(name="fails", summary="", params=Params, support=SupportMatrix([{}]), run=run)
    result = execute(recipe, Params(), tmp_path)
    assert result.exit_code == code and result.error is not None
    assert result.error["message"] == raised.user_message
    assert result.error.get("raised", type(raised).__name__) == type(raised).__name__


def test_lock_busy_survives_the_round_trip_through_result_json() -> None:
    error = error_from_dict(LockBusyError("busy", holder={"pid": 1}).to_dict())
    assert isinstance(error, LockBusyError) and error.details["holder"] == {"pid": 1}
    assert isinstance(error_from_dict({"type": "LockBusyError", "message": "busy"}), LockBusyError)


def _wheel(directory: Path, version: str = "0.1", requires: Sequence[str] = ()) -> Path:
    """A minimal wheel, so uv installs something real without a network."""
    path = directory / f"qcli_demo_pkg-{version}-py3-none-any.whl"
    info = f"qcli_demo_pkg-{version}.dist-info"
    metadata = f"Metadata-Version: 2.1\nName: qcli-demo-pkg\nVersion: {version}\n"
    files = {
        "qcli_demo_pkg/__init__.py": "VALUE = 1\n",
        f"{info}/METADATA": metadata + "".join(f"Requires-Dist: {r}\n" for r in requires),
        f"{info}/WHEEL": "Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    with zipfile.ZipFile(path, "w") as wheel:
        for name, text in files.items():
            wheel.writestr(name, text)
        wheel.writestr(f"{info}/RECORD", "".join(f"{name},,\n" for name in [*files, "RECORD"]))
    return path


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv is not installed")
def test_uv_installer_installs_quark_without_dependencies_then_checks_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The lock holds Quark's requirements; one it lacks fails the build instead of being fetched."""
    monkeypatch.setenv("UV_CACHE_DIR", str(tmp_path / "uv-cache"))
    _wheel(tmp_path)
    _wheel(tmp_path, version="0.2", requires=("qcli-not-in-the-lock",))
    monkeypatch.setenv("UV_FIND_LINKS", str(tmp_path))  # a local index holding the releases
    monkeypatch.setenv("UV_NO_INDEX", "1")
    uv = UvInstaller(str(shutil.which("uv")))
    venv = tmp_path / "venv"
    uv.create_venv(venv, Path(sys.executable))
    uv.sync(venv, venv_python(venv), DEMO_PROJECT, ("cpu",), exact=True)
    uv.install_quark(venv_python(venv), ("qcli-demo-pkg==0.1",))
    uv.check_import(venv_python(venv), "qcli_demo_pkg")
    with pytest.raises(EnvironmentBuildError, match="find every requirement of this amd-quark"):
        uv.install_quark(venv_python(venv), ("qcli-demo-pkg==0.2",))
    with pytest.raises(EnvironmentBuildError, match="import no_such_module"):
        uv.check_import(venv_python(venv), "no_such_module")


def test_recipe_process_runs_as_if_its_venv_were_activated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """torch compiles Quark's kernels with the ninja the venv installs, found on PATH."""
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("PYTHONUTF8", raising=False)
    python = venv_python(tmp_path / "venv")
    environ = SubprocessRunner(python).environ()
    assert environ["PATH"].split(os.pathsep) == [str(python.parent), "/usr/bin"]
    assert environ["VIRTUAL_ENV"] == str(tmp_path / "venv") and environ["PYTHONUTF8"] == "1"
    monkeypatch.setenv("PYTHONUTF8", "0")  # the user's own setting wins
    assert SubprocessRunner(python).environ()["PYTHONUTF8"] == "0"


# --- review fixes: each test fails without its fix ---------------------------------------------


def _no_flock(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_flock(f: IO[str]) -> bool:
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(FileLock, "_try_lock", staticmethod(no_flock))


def test_install_approval_is_asked_under_the_lock(tmp_path: Path) -> None:
    def refuse() -> None:
        raise QuarkCLIError("no")

    installer = FakeInstaller()
    managed = ManagedVenv(tmp_path / "cache", "s", make_project(tmp_path / "fam"), (), FakeProbe())
    with pytest.raises(QuarkCLIError, match="no"):
        managed.prepare(installer, refuse)
    assert installer.calls == [] and not managed.ready


def test_a_lock_changed_after_planning_is_not_built_under_the_planned_key(tmp_path: Path) -> None:
    project = make_project(tmp_path / "fam")
    env = ManagedVenv(tmp_path / "cache", "s", project, (), FakeProbe())
    (project / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    with pytest.raises(EnvironmentBuildError, match="plan the run again"):
        env.prepare(FakeInstaller())
    assert not env.venv_dir.exists()


def test_relative_venv_and_cache_paths_are_made_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """uv resolves UV_PROJECT_ENVIRONMENT against the project, not the working directory."""
    monkeypatch.chdir(tmp_path)
    project = make_project(tmp_path / "fam")
    assert ExistingVenv(Path(".venv"), FakeProbe()).venv_dir == tmp_path / ".venv"
    assert ManagedVenv(Path("cache"), "s", project, (), FakeProbe()).venv_dir.is_relative_to(tmp_path / "cache")


def test_venv_key_names_the_interpreter_and_a_venv_without_one_is_not_ready(tmp_path: Path) -> None:
    project = make_project(tmp_path / "fam")
    env = ManagedVenv(tmp_path, "s", project, (), FakeProbe())
    assert sysconfig.get_platform() in env.key_inputs()["interpreter"]
    other = FakeProbe()
    other.__dict__["interpreter"] = "cpython linux-aarch64 /usr/bin/python3.12"
    assert ManagedVenv(tmp_path, "s", project, (), other).venv_dir != env.venv_dir
    env.prepare(FakeInstaller())
    venv_python(env.venv_dir).unlink()
    assert not env.ready


def test_remote_and_live_holders_of_a_fallback_lock_are_never_taken_over(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A six-hour quantization keeps its lock; a holder on another host may be alive too."""
    _no_flock(monkeypatch)
    excl = tmp_path / "x.lock.excl"
    for holder in (
        {"host": "elsewhere", "pid": 1, "time": 0},
        {"host": socket.gethostname(), "pid": os.getpid(), "time": 0},
    ):
        excl.write_text(json.dumps(holder), encoding="utf-8")
        with pytest.raises(LockBusyError, match=f"delete {re.escape(str(excl))}"):
            FileLock(tmp_path / "x.lock", timeout=0).__enter__()
        assert json.loads(excl.read_text(encoding="utf-8")) == holder


def test_taking_over_a_dead_holder_never_removes_its_successor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two waiters see the same dead holder; the slower one must not remove the faster one's lock."""
    _no_flock(monkeypatch)
    dead = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True, text=True)
    holder = {"host": socket.gethostname(), "pid": int(dead.stdout), "time": time.time()}
    excl = tmp_path / "x.lock.excl"
    excl.write_text(json.dumps(holder), encoding="utf-8")
    slower = FileLock(tmp_path / "x.lock")
    slower._excl = excl
    with FileLock(tmp_path / "x.lock", timeout=2):  # the faster waiter took it over
        slower._take_over(holder)  # the slower one acts on what it read before
        assert json.loads(excl.read_text(encoding="utf-8"))["pid"] == os.getpid()


def test_a_fallback_lock_is_published_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A process dying while it takes the lock never leaves an empty file nobody can recover."""
    seen: list[str] = []
    real_link = os.link

    def link(src: str, dst: str) -> None:
        seen.append(Path(src).read_text(encoding="utf-8"))
        real_link(src, dst)

    monkeypatch.setattr(os, "link", link)
    _no_flock(monkeypatch)
    with FileLock(tmp_path / "x.lock"):
        assert json.loads(seen[0])["pid"] == os.getpid()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x.lock"]  # no private file left


def test_a_link_nfs_created_but_reported_as_existing_is_ours(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_link = os.link

    def lost_reply(src: str, dst: str) -> None:
        real_link(src, dst)
        raise FileExistsError(errno.EEXIST, "File exists")

    monkeypatch.setattr(os, "link", lost_reply)
    _no_flock(monkeypatch)
    with FileLock(tmp_path / "x.lock", timeout=0):
        assert (tmp_path / "x.lock.excl").is_file()


def test_takeover_guards_ignore_each_jobs_temporary_directory(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import tempfile

    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr("tempfile.tempdir", None)
    expected = Path("/tmp") if Host.current().name == "POSIX" else Path(tempfile.gettempdir())
    assert Host.current().takeover_dir() == expected


def test_child_process_ignores_the_hosts_python_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "checkout"))
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "home"))
    runner = SubprocessRunner(venv_python(tmp_path / "venv"))
    assert "PYTHONPATH" not in runner.environ() and "PYTHONHOME" not in runner.environ()
    assert runner.environ(tmp_path / "recipes")["PYTHONPATH"] == str(tmp_path / "recipes")


def _recorded(monkeypatch: pytest.MonkeyPatch, fail: str = "") -> list[list[str]]:
    """Run UvInstaller without uv: record its commands; one containing ``fail`` fails."""
    calls: list[list[str]] = []

    def run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if "--output-file" in cmd:
            Path(cmd[cmd.index("--output-file") + 1]).write_text("", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 1 if fail and fail in cmd else 0)

    monkeypatch.setattr(installer_module.subprocess, "run", run)
    return calls


def test_quark_is_installed_as_a_wheel_from_an_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Never built here: a build would compile Quark's kernels against whatever torch it fetched.
    Without dependencies, which the lock holds; ``uv pip check`` then proves it did."""
    calls = _recorded(monkeypatch)
    UvInstaller("uv").install_quark(Path("py"), ("amd-quark==0.14",))
    assert len(calls) == 2 and "--no-deps" in calls[0]
    assert calls[0][-3:] == ["--only-binary", "amd-quark", "amd-quark==0.14"] and calls[1][1:3] == ["pip", "check"]


@pytest.mark.parametrize(
    "quark",
    [("-e", "/src/quark"), ("/src/quark",), ("amd-quark @ git+https://h/q@abc",), ("amd-quark @ file:///w.whl",)],
)
def test_a_managed_venv_takes_quark_from_an_index_only(tmp_path: Path, quark: tuple[str, ...]) -> None:
    probe = FakeProbe()
    probe.__dict__["quark_install_spec"] = quark
    with pytest.raises(EnvironmentBuildError, match="not a release from an index") as excinfo:
        ManagedVenv(tmp_path, "s", make_project(tmp_path / "fam"), (), probe).plan()
    assert "--no-venv" in excinfo.value.user_message and "--venv PATH" in excinfo.value.user_message


def test_sync_installs_everything_the_lock_holds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A pinned project's lock holds its amd-quark, which sync installs; a current one's holds none."""
    calls = _recorded(monkeypatch)
    UvInstaller("uv").sync(tmp_path, Path("py"), DEMO_PROJECT, ("cpu",), exact=True)
    assert "--no-install-package" not in calls[0] and "--frozen" in calls[0]


def test_an_index_release_that_cannot_be_installed_names_the_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    _recorded(monkeypatch, fail="amd-quark-nightly==0.14")
    with pytest.raises(EnvironmentBuildError, match="UV_INDEX"):
        UvInstaller("uv").install_quark(Path("py"), ("amd-quark-nightly==0.14",))


def test_the_import_check_ignores_the_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    venv = tmp_path / "venv"
    FakeInstaller().create_venv(venv, Path(sys.executable))
    (tmp_path / "cwd").mkdir()
    (tmp_path / "cwd" / "only_in_cwd.py").write_text("", encoding="utf-8")
    monkeypatch.chdir(tmp_path / "cwd")
    with pytest.raises(EnvironmentBuildError, match="import only_in_cwd"):
        UvInstaller("uv", RunOutput("log", tmp_path / "out.log")).check_import(venv_python(venv), "only_in_cwd")


def test_the_import_check_ignores_the_hosts_pythonpath(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    venv = tmp_path / "venv"
    FakeInstaller().create_venv(venv, Path(sys.executable))
    (tmp_path / "checkout").mkdir()
    (tmp_path / "checkout" / "only_on_pythonpath.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "checkout"))
    with pytest.raises(EnvironmentBuildError, match="import only_on_pythonpath") as excinfo:
        UvInstaller("uv", RunOutput("log", tmp_path / "out.log")).check_import(venv_python(venv), "only_on_pythonpath")
    assert str(tmp_path / "out.log") in excinfo.value.user_message  # where the failure's output went


def test_installer_output_follows_the_run_output(tmp_path: Path) -> None:
    with RunOutput("log", tmp_path / "output.log") as out:
        UvInstaller("uv", out)._run([sys.executable, "-c", "print('from uv')"], "say")
        assert out.streams()["stderr"] is out.streams()["stdout"]
    assert (tmp_path / "output.log").read_text(encoding="utf-8") == "from uv\n"
    assert RunOutput("stderr").streams() == {"stdout": 2} and RunOutput().streams() == {}
    with pytest.raises(ValueError, match="log file"):
        RunOutput("log")


def test_fallback_lock_waits_and_only_one_takes_over(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _no_flock(monkeypatch)
    excl = tmp_path / "x.lock.excl"
    excl.write_text(json.dumps({"host": "elsewhere", "pid": 1}), encoding="utf-8")
    threading.Timer(0.2, excl.unlink).start()  # the holder on the other host finishes
    with FileLock(tmp_path / "x.lock", timeout=5):  # waits, retries and takes it
        assert json.loads(excl.read_text(encoding="utf-8"))["pid"] == os.getpid()

    dead = {"host": socket.gethostname(), "pid": "not a pid"}
    excl.write_text(json.dumps(dead), encoding="utf-8")
    with pytest.raises(LockBusyError):  # a record that names no process is never taken over
        FileLock(tmp_path / "x.lock", timeout=0).__enter__()
    waiter = FileLock(tmp_path / "x.lock")
    waiter._excl = excl
    for busy_or_broken in (lambda f: False, lambda f: (_ for _ in ()).throw(OSError(errno.ENOLCK, "no"))):
        monkeypatch.setattr(Host.current(), "try_lock", busy_or_broken)
        waiter._take_over(dead)  # someone else is taking it over, or it cannot be serialized
        assert json.loads(excl.read_text(encoding="utf-8")) == dead


def test_quark_recipes_need_no_import_root(tmp_path: Path) -> None:
    recipe = Recipe(name="r", summary="", params=Params, support=SupportMatrix([{}]), run=lambda p, c: None)
    assert LoadedRecipe("s", recipe, "quark.experimental.cli.subcommands.s.r.recipe", tmp_path).import_root is None


def test_stream_forwarders_behave_like_their_target(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from quark.experimental.cli.core import output

    with open(tmp_path / "f.log", "w", encoding="utf-8") as f:
        forward = output._Forward(f)
        assert forward.fileno() == f.fileno() and forward.isatty() is False and forward.encoding == "utf-8"

    def no_descriptors(fd: int) -> int:
        raise OSError(errno.EBADF, "Bad file descriptor")

    monkeypatch.setattr(os, "dup", no_descriptors)  # pythonw or a service: no descriptors 1 and 2
    with RunOutput("log", tmp_path / "output.log") as out, out.redirect():
        print("python only")
    assert (tmp_path / "output.log").read_text(encoding="utf-8") == "python only\n"
