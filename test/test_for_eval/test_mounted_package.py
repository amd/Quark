# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Running the suite against the package a host mounts as ``quark.experimental.eval`` (``QUARK_EVAL_TEST_PACKAGE``)."""

from __future__ import annotations

import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from mounted_package import VARIABLE

import quark_eval

ROOT = Path(__file__).parent.parent
TESTS = ROOT / "tests"
SCRIPT = ROOT / "ci" / "run_tests.sh"


@pytest.fixture(scope="module")
def host(tmp_path_factory):
    """A project that mounts quark-eval as ``quark.experimental.eval``: a copy of the package under
    ``quark/experimental/eval``."""
    root = tmp_path_factory.mktemp("host")
    mounted = root / "quark" / "experimental" / "eval"
    shutil.copytree(ROOT / "src" / "quark_eval", mounted, ignore=shutil.ignore_patterns("__pycache__"))
    for parent in (root / "quark", root / "quark" / "experimental"):
        (parent / "__init__.py").write_text("", encoding="utf-8")
    return root


def _run(code: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", code, *args], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )


_ALIASED = """
import importlib, sys, warnings
sys.path[:0] = [sys.argv[1], sys.argv[2]]
from mounted_package import MountedPackage
MountedPackage.install("quark.experimental.eval")
import quark_eval, quark.experimental.eval
import quark_eval.errors, quark.experimental.eval.errors
from quark_eval.config import EvalRequest as Standalone
from quark.experimental.eval.config import EvalRequest as Mounted
assert quark_eval is quark.experimental.eval
assert quark_eval.errors is quark.experimental.eval.errors and Standalone is Mounted
real = quark.experimental.eval.errors.__spec__.name
assert real == "quark.experimental.eval.errors", "importing the alias replaced the real __spec__"
assert not hasattr(quark_eval, "__version__")
try:
    importlib.import_module("quark_eval.no_such_module")
except ModuleNotFoundError:
    pass
else:
    raise SystemExit("an alias was made for a module that does not exist")
print("aliased")
"""


def test_quark_eval_resolves_to_the_mounted_package(host):
    done = _run(_ALIASED, str(host), str(TESTS))
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "aliased"


def test_a_package_that_cannot_be_imported_is_a_usage_error():
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "from mounted_package import MountedPackage\n"
        "MountedPackage.install('no.such.package')"
    )
    done = _run(code, str(TESTS))
    assert done.returncode != 0
    assert f"{VARIABLE}='no.such.package' names a package that cannot be imported" in done.stderr
    assert "UsageError" in done.stderr


def test_a_quark_eval_already_imported_as_another_copy_is_a_usage_error(host):
    code = (
        "import sys; sys.path[:0] = [sys.argv[1], sys.argv[2], sys.argv[3]]\n"
        "import quark_eval\n"  # the standalone copy, from src/
        "from mounted_package import MountedPackage\n"
        "MountedPackage.install('quark.experimental.eval')"
    )
    done = _run(code, str(host), str(TESTS), str(ROOT / "src"))
    assert done.returncode != 0
    assert "quark_eval is already imported as a different module" in done.stderr


@pytest.mark.skipif(not os.environ.get(VARIABLE), reason=f"{VARIABLE} is not set: nothing is mounted")
def test_when_mounted_the_suite_runs_against_the_mounted_modules(monkeypatch):
    mounted = importlib.import_module(os.environ[VARIABLE])
    assert quark_eval is mounted
    assert quark_eval.__name__ == os.environ[VARIABLE]
    monkeypatch.setattr("quark_eval.errors.UnmanagedInterpreterWarning", 1)
    assert importlib.import_module(f"{os.environ[VARIABLE]}.errors").UnmanagedInterpreterWarning == 1


@pytest.mark.skipif(sys.platform == "win32", reason="ci/run_tests.sh is a bash script, run on Linux")
def test_a_mount_directory_needs_a_package_to_mount():
    done = subprocess.run(
        ["bash", str(SCRIPT), "--mount-in", "/nowhere"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert done.returncode == 2
    assert "--mount-in needs --mounted-as" in done.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="ci/run_tests.sh is a bash script, run on Linux")
def test_a_mounted_package_has_a_parent():
    done = subprocess.run(
        ["bash", str(SCRIPT), "--mounted-as", "quark", "--mount-in", "/nowhere"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert done.returncode == 2
    assert "a mounted package has a parent" in done.stderr


@pytest.mark.skipif(sys.platform == "win32", reason="ci/run_tests.sh is a bash script, run on Linux")
def test_a_mount_directory_kept_from_an_earlier_run_does_not_keep_deleted_modules(tmp_path):
    stale = tmp_path / "quark" / "experimental" / "eval"
    stale.mkdir(parents=True)
    for parent in (tmp_path / "quark", tmp_path / "quark" / "experimental"):
        (parent / "__init__.py").write_text("", encoding="utf-8")
    (stale / "deleted_since.py").write_text("", encoding="utf-8")
    (stale / "__pycache__").mkdir()
    done = subprocess.run(
        [
            *("bash", str(SCRIPT), "--mounted-as", "quark.experimental.eval", "--mount-in", str(tmp_path)),
            *("-p", "no:cacheprovider", "--collect-only", "-q", "-k", "no_test_has_this_name"),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",  # so any bytecode left is one the copy brought
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",  # the script runs `python`
        },
    )
    assert done.returncode in (0, 5), done.stdout + done.stderr  # 5: nothing collected
    assert not (stale / "deleted_since.py").exists()
    assert (stale / "registry.py").is_file(), "the package is copied afresh"
    assert not list(stale.rglob("__pycache__")), "its bytecode is not copied"
