# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""scripts/check_locks.py: each backend's and engine's uv.lock resolves what its pyproject.toml
requires, which ``uv lock --check`` does not verify."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SHA = "d6de8164" * 5
OTHER_SHA = "0123abcd" * 5


@pytest.fixture
def check_locks(monkeypatch):
    pytest.importorskip("tomllib")
    spec = importlib.util.spec_from_file_location("check_locks", ROOT / "scripts" / "check_locks.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "check_locks", module)  # dataclasses look their module up there
    spec.loader.exec_module(module)
    return module


def _package(name: str, version: str, source: str = '{ registry = "https://pypi.org/simple" }') -> str:
    return f'[[package]]\nname = "{name}"\nversion = "{version}"\nsource = {source}\n'


def _backend(tmp_path: Path, pyproject: str, project: str, packages: str) -> Path:
    """A backend folder: ``pyproject`` after the project's name, the lock's project entry ``project``
    (its dependencies and extras), then ``packages``."""
    folder = tmp_path / "demo"
    folder.mkdir()
    (folder / "pyproject.toml").write_text(f'[project]\nname = "demo"\nversion = "0"\n{pyproject}')
    entry = f'[[package]]\nname = "demo"\nversion = "0"\nsource = {{ virtual = "." }}\n{project}'
    (folder / "uv.lock").write_text(f"version = 1\n\n{entry}\n{packages}")
    return folder


def _projects(root: Path) -> set[str]:
    """Each ``pyproject.toml`` directly under ``root``, as a path relative to the repo."""
    return {project.parent.relative_to(ROOT).as_posix() for project in root.glob("*/pyproject.toml")}


def test_every_backend_and_engine_lock_resolves_its_pyproject(check_locks):
    locks = check_locks.BackendLock.all()
    # Keyed by path: a backend and an engine can share a folder name, and the folder name alone
    # would keep one of them.
    by_path = {lock.folder.relative_to(ROOT).as_posix(): lock.mismatches() for lock in locks}
    expected = _projects(ROOT / "src/quark_eval/backends") | _projects(ROOT / "src/quark_eval/engines")
    assert set(by_path) == expected
    assert by_path == {path: [] for path in expected}


def test_under_reads_a_locks_folder_and_nothing_for_a_missing_root(check_locks, tmp_path):
    folder = _backend(
        tmp_path,
        'dependencies = ["numpy==2.1.0"]\n',
        'dependencies = [{ name = "numpy" }]\n',
        _package("numpy", "2.1.0"),
    )
    assert [lock.folder for lock in check_locks.BackendLock.under(tmp_path)] == [folder]
    assert check_locks.BackendLock.under(tmp_path / "missing") == []


def test_a_backend_and_an_engine_with_the_same_name_are_both_checked(check_locks, tmp_path, monkeypatch):
    for kind in ("backends", "engines"):
        (tmp_path / kind).mkdir()
        _backend(
            tmp_path / kind,
            'dependencies = ["numpy==2.1.0"]\n',
            'dependencies = [{ name = "numpy" }]\n',
            _package("numpy", "2.1.0"),
        )
    monkeypatch.setattr(check_locks, "BACKENDS", tmp_path / "backends")
    monkeypatch.setattr(check_locks, "ENGINES", tmp_path / "engines")
    assert {lock.folder.relative_to(tmp_path).as_posix() for lock in check_locks.BackendLock.all()} == {
        "backends/demo",
        "engines/demo",
    }


def test_a_pyproject_without_a_lock_fails(check_locks, tmp_path, monkeypatch, capsys):
    folder = tmp_path / "backends" / "new"
    folder.mkdir(parents=True)
    (folder / "pyproject.toml").write_text('[project]\nname = "new"\nversion = "0"\n')
    monkeypatch.setattr(check_locks, "ROOT", tmp_path)
    monkeypatch.setattr(check_locks, "BACKENDS", tmp_path / "backends")
    monkeypatch.setattr(check_locks, "ENGINES", tmp_path / "missing-engines")
    assert check_locks.BackendLock.check_all() == 1
    err = capsys.readouterr().err
    assert "backends/new" in err
    assert "uv.lock" in err


def test_a_lock_that_resolves_what_is_required_passes(check_locks, tmp_path):
    folder = _backend(
        tmp_path,
        'dependencies = ["numpy==2.1.0", "requests>=2"]\n',
        'dependencies = [{ name = "numpy" }, { name = "requests" }]\n',
        _package("numpy", "2.1.0") + _package("requests", "2.32.0"),
    )
    assert check_locks.BackendLock(folder).mismatches() == []


def test_a_resolution_from_the_wrong_index_fails(check_locks, tmp_path):
    # vllm==0.33.0 matches both the PyPI build and the +rocm100 build, so the version check
    # passes when the rocm extra's edge points at PyPI. The index in tool.uv.sources is what
    # says which build it has to be.
    folder = _backend(
        tmp_path,
        'dependencies = ["vllm==0.33.0"]\n'
        '[tool.uv.sources]\nvllm = [{ index = "rocm" }]\n'
        '[[tool.uv.index]]\nname = "rocm"\nurl = "https://wheels.example/rocm/"\n',
        'dependencies = [{ name = "vllm", version = "0.33.0", source = { registry = "https://pypi.org/simple" } }]\n',
        _package("vllm", "0.33.0"),
    )
    assert check_locks.BackendLock(folder).mismatches() == [
        "vllm==0.33.0 is required from https://wheels.example/rocm, but uv.lock resolves it from https://pypi.org/simple"
    ]


def test_a_pin_the_lock_does_not_resolve_fails(check_locks, tmp_path):
    # What a merge of two lock changes left in bfcl: the lock records the requirement as written,
    # so `uv lock --check` passes, but resolves another version.
    folder = _backend(
        tmp_path,
        'dependencies = ["torch==2.14.1"]\n',
        'dependencies = [{ name = "torch" }]\n',
        _package("torch", "2.15.0"),
    )
    assert check_locks.BackendLock(folder).mismatches() == [
        "torch==2.14.1 is required, but uv.lock resolves torch 2.15.0"
    ]


def test_each_extra_is_checked_against_its_own_resolution(check_locks, tmp_path):
    # One lock, one torch build per extra; a local label (+cpu) satisfies its == pin.
    folder = _backend(
        tmp_path,
        '[project.optional-dependencies]\ncpu = ["torch==2.14.1"]\ncuda = ["torch==2.14.1"]\n',
        '[package.optional-dependencies]\ncpu = [{ name = "torch", version = "2.14.1+cpu" }]\n'
        'cuda = [{ name = "torch", version = "2.15.0+cu130" }]\n',
        _package("torch", "2.14.1+cpu") + _package("torch", "2.15.0+cu130"),
    )
    assert check_locks.BackendLock(folder).mismatches() == [
        "[cuda] torch==2.14.1 is required, but uv.lock resolves torch 2.15.0+cu130"
    ]


def test_every_platform_the_lock_forks_on_is_checked(check_locks, tmp_path):
    folder = _backend(
        tmp_path,
        'dependencies = ["torch==2.15.0"]\n',
        'dependencies = [{ name = "torch", version = "2.15.0", marker = "sys_platform == \'darwin\'" },'
        ' { name = "torch", version = "2.14.1+cpu", marker = "sys_platform != \'darwin\'" }]\n',
        _package("torch", "2.15.0") + _package("torch", "2.14.1+cpu"),
    )
    assert check_locks.BackendLock(folder).mismatches() == [
        "torch==2.15.0 is required, but uv.lock resolves torch 2.14.1+cpu"
    ]


@pytest.mark.parametrize(
    ("rev", "locked", "ok"),
    [(SHA, SHA, True), (OTHER_SHA, OTHER_SHA, False), (SHA, OTHER_SHA, False)],
    ids=["locked at the commit", "locked at another commit", "rev matches but the resolved commit differs"],
)
def test_a_git_pin_must_be_locked_at_its_commit(check_locks, tmp_path, rev, locked, ok):
    # The URL's `?rev=` is what was asked for; the `#<commit>` fragment is what `uv sync` installs.
    folder = _backend(
        tmp_path,
        f'dependencies = ["lm-eval @ git+https://github.com/x/lm-eval.git@{SHA}"]\n',
        'dependencies = [{ name = "lm-eval" }]\n',
        _package("lm-eval", "0.4.9", f'{{ git = "https://github.com/x/lm-eval.git?rev={rev}#{locked}" }}'),
    )
    mismatches = check_locks.BackendLock(folder).mismatches()
    assert mismatches == [] if ok else mismatches[0].startswith(f"lm-eval is required at {SHA}")


def test_each_extra_is_checked_against_the_package_from_its_own_source(check_locks, tmp_path):
    # Two extras pin different commits of one package that report the same version: the edge's
    # source says which package is the extra's, so each extra passes on its own.
    git = "https://github.com/x/lib.git"
    sources = {extra: f'{{ git = "{git}?rev={sha}#{sha}" }}' for extra, sha in (("a", SHA), ("b", OTHER_SHA))}
    folder = _backend(
        tmp_path,
        f'[project.optional-dependencies]\na = ["lib @ git+{git}@{SHA}"]\nb = ["lib @ git+{git}@{OTHER_SHA}"]\n',
        "[package.optional-dependencies]\n"
        + "".join(
            f'{extra} = [{{ name = "lib", version = "1.0", source = {src} }}]\n' for extra, src in sources.items()
        ),
        "".join(_package("lib", "1.0", src) for src in sources.values()),
    )
    assert check_locks.BackendLock(folder).mismatches() == []


WIN = "sys_platform == 'win32'"
NOT_WIN = "sys_platform != 'win32'"


def _platform_torch(check_locks, tmp_path: Path, win: str, other: str) -> list[str]:
    """Mismatches of a backend requiring torch 2.14.0 on Windows and 2.14.1 elsewhere, whose lock
    resolves ``win`` on Windows and ``other`` elsewhere."""
    folder = _backend(
        tmp_path,
        f'dependencies = ["torch==2.14.0; {WIN}", "torch==2.14.1; {NOT_WIN}"]\n',
        f'dependencies = [{{ name = "torch", version = "{win}", marker = "{WIN}" }},'
        f' {{ name = "torch", version = "{other}", marker = "{NOT_WIN}" }}]\n',
        _package("torch", "2.14.0") + _package("torch", "2.14.1"),
    )
    return check_locks.BackendLock(folder).mismatches()


def test_a_requirement_is_checked_only_where_its_marker_overlaps_the_lock_edges(check_locks, tmp_path):
    assert _platform_torch(check_locks, tmp_path, "2.14.0", "2.14.1") == []


def test_a_requirement_with_a_marker_is_still_checked_where_it_applies(check_locks, tmp_path):
    assert _platform_torch(check_locks, tmp_path, "2.14.1", "2.14.1") == [
        'torch==2.14.0; sys_platform == "win32" is required, but uv.lock resolves torch 2.14.1'
    ]


def test_an_edge_for_another_extra_is_not_checked_against_this_one(check_locks, tmp_path):
    # uv encodes conflicting extras in markers as `extra-<len>-<project>-<extra>`; only the edges
    # that hold with the extra being checked count.
    folder = _backend(
        tmp_path,
        '[project.optional-dependencies]\ncpu = ["torch==2.14.1"]\ncuda = ["torch==2.14.1"]\n',
        "[package.optional-dependencies]\n"
        'cpu = [{ name = "torch", version = "2.14.1+cpu", marker = "extra == \'extra-4-demo-cpu\'" },'
        ' { name = "torch", version = "2.15.0+cu130", marker = "extra == \'extra-4-demo-cuda\'" }]\n'
        'cuda = [{ name = "torch", version = "2.15.0+cu130", marker = "extra == \'extra-4-demo-cuda\'" }]\n',
        _package("torch", "2.14.1+cpu") + _package("torch", "2.15.0+cu130"),
    )
    assert check_locks.BackendLock(folder).mismatches() == [
        "[cuda] torch==2.14.1 is required, but uv.lock resolves torch 2.15.0+cu130"
    ]


def test_the_dependencies_are_checked_in_every_extra_build(check_locks, tmp_path):
    # The dependencies are installed whichever extra is asked for. This lock resolves the git pin
    # right when no extra is active and at another commit under the cpu extra.
    git = "https://github.com/x/lib.git"
    right, wrong = (f'{{ git = "{git}?rev={sha}#{sha}" }}' for sha in (SHA, OTHER_SHA))

    def edge(source: str, op: str) -> str:
        return f'{{ name = "lib", version = "1.0", source = {source}, marker = "extra {op} \'extra-4-demo-cpu\'" }}'

    folder = _backend(
        tmp_path,
        f'dependencies = ["lib @ git+{git}@{SHA}"]\n[project.optional-dependencies]\ncpu = []\n',
        f"dependencies = [{edge(right, '!=')}, {edge(wrong, '==')}]\n",
        _package("lib", "1.0", right) + _package("lib", "1.0", wrong),
    )
    mismatches = check_locks.BackendLock(folder).mismatches()
    assert len(mismatches) == 1
    assert mismatches[0].startswith(f"with extra cpu: lib is required at {SHA}, but uv.lock has ")


def test_a_problem_in_every_build_is_reported_once(check_locks, tmp_path):
    folder = _backend(
        tmp_path,
        'dependencies = ["torch==2.14.1"]\n[project.optional-dependencies]\ncpu = []\ncuda = []\n',
        'dependencies = [{ name = "torch" }]\n',
        _package("torch", "2.15.0"),
    )
    assert check_locks.BackendLock(folder).mismatches() == [
        "torch==2.14.1 is required, but uv.lock resolves torch 2.15.0"
    ]


@pytest.mark.parametrize(
    ("marker", "mismatches"),
    [
        ("python_version < '3.11'", []),
        ("python_version >= '3.12'", ['numpy==2.1.0; python_version >= "3.12" is not in uv.lock\'s resolution']),
    ],
    ids=["never applies", "applies"],
)
def test_a_requirement_whose_marker_never_applies_in_the_supported_python_may_be_absent(
    check_locks, tmp_path, marker, mismatches
):
    folder = _bare(tmp_path, "demo", f'requires-python = "==3.12.*"\ndependencies = ["numpy==2.1.0; {marker}"]\n')
    assert check_locks.BackendLock(folder).mismatches() == mismatches


def _bare(tmp_path: Path, name: str, pyproject: str, project: str = "") -> Path:
    """A backend whose lock resolves nothing but its own project entry ``project``."""
    folder = tmp_path / name
    folder.mkdir()
    (folder / "pyproject.toml").write_text(f'[project]\nname = "demo"\nversion = "0"\n{pyproject}')
    entry = f'[[package]]\nname = "demo"\nversion = "0"\nsource = {{ virtual = "." }}\n{project}'
    (folder / "uv.lock").write_text(f"version = 1\n\n{entry}")
    return folder


def test_a_marker_on_a_patch_release_is_checked(check_locks, tmp_path):
    folder = _bare(
        tmp_path,
        "p",
        'requires-python = "==3.12.*"\ndependencies = ["numpy==2.1.0; python_full_version == \'3.12.10\'"]\n',
    )
    assert check_locks.BackendLock(folder).mismatches() == [
        'numpy==2.1.0; python_full_version == "3.12.10" is not in uv.lock\'s resolution'
    ]


def test_a_requires_python_inside_one_minor_is_still_checked(check_locks, tmp_path):
    folder = _bare(tmp_path, "r", 'requires-python = ">=3.12.4,<3.12.9"\ndependencies = ["numpy==2.1.0"]\n')
    assert check_locks.BackendLock(folder).mismatches() == ["numpy==2.1.0 is not in uv.lock's resolution"]


def test_an_extras_requirement_marker_names_the_extra_as_declared(check_locks, tmp_path):
    # `extra == 'cpu'` in pyproject.toml is not uv's `extra-4-demo-cpu` of the lock's markers.
    folder = _backend(
        tmp_path,
        "[project.optional-dependencies]\ncpu = [\"numpy==2.1.0; extra == 'cpu'\"]\n",
        '[package.optional-dependencies]\ncpu = [{ name = "numpy" }]\n',
        _package("numpy", "2.0.0"),
    )
    assert check_locks.BackendLock(folder).mismatches() == [
        '[cpu] numpy==2.1.0; extra == "cpu" is required, but uv.lock resolves numpy 2.0.0'
    ]


def test_every_platform_a_requirement_applies_on_needs_a_resolution(check_locks, tmp_path):
    folder = _backend(
        tmp_path,
        'dependencies = ["numpy==2.1.0"]\n',
        'dependencies = [{ name = "numpy", marker = "sys_platform == \'linux\'" }]\n',
        _package("numpy", "2.1.0"),
    )
    (mismatch,) = check_locks.BackendLock(folder).mismatches()
    assert mismatch.startswith("numpy==2.1.0 is not in uv.lock's resolution everywhere it applies, e.g. on ")


def test_edges_that_together_cover_every_platform_pass(check_locks, tmp_path):
    folder = _backend(
        tmp_path,
        'dependencies = ["numpy==2.1.0"]\n',
        'dependencies = [{ name = "numpy", marker = "sys_platform == \'linux\'" },'
        ' { name = "numpy", marker = "sys_platform != \'linux\'" }]\n',
        _package("numpy", "2.1.0"),
    )
    assert check_locks.BackendLock(folder).mismatches() == []


def test_a_requirement_missing_from_the_resolution_fails(check_locks, tmp_path):
    folder = _backend(tmp_path, 'dependencies = ["numpy==2.1.0"]\n', "dependencies = []\n", "")
    assert check_locks.BackendLock(folder).mismatches() == ["numpy==2.1.0 is not in uv.lock's resolution"]


def test_the_cli_names_each_mismatch_and_fails(check_locks, tmp_path, monkeypatch, capsys):
    folder = _backend(
        tmp_path,
        'dependencies = ["torch==2.14.1"]\n',
        'dependencies = [{ name = "torch" }]\n',
        _package("torch", "2.15.0"),
    )
    monkeypatch.setattr(check_locks, "ROOT", tmp_path)
    monkeypatch.setattr(check_locks.BackendLock, "all", classmethod(lambda cls: [cls(folder)]))
    assert check_locks.BackendLock.check_all() == 1
    assert "error: demo: torch==2.14.1 is required, but uv.lock resolves torch 2.15.0; run `uv lock` in demo" in (
        capsys.readouterr().err
    )
