# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""``quark-eval envs list`` / ``envs clean``: which cached venvs are removed, and only after asking."""

from __future__ import annotations

from contextlib import ExitStack

import pytest
from click.testing import CliRunner

from quark_eval import cli as cli_module
from quark_eval import envs
from quark_eval.backends.bfcl import BfclBackend
from quark_eval.cli import cli


def _venv(name, *, ready=True):
    path = envs.VenvCache.default().root / name
    python = envs.Venv(path).python
    python.parent.mkdir(parents=True)
    python.write_text("x" * 1000)
    if ready:
        (path / ".quark-eval-ready").touch()
    return path


def _hold_lock(stack, env_dir):
    """What a running build does: hold the venv's lock (a separate open file, so it
    conflicts even within this process), until ``stack`` closes."""
    assert stack.enter_context(envs.Venv(env_dir).lock(wait=False))


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path))
    monkeypatch.setattr(cli_module, "_interactive", lambda: True)
    paths = {
        "current": _venv(envs.VenvCache.default().venv("bfcl", BfclBackend.lock).path.name),
        "stale": _venv("bfcl-000000000000"),
        "incomplete": _venv("lm-eval-111111111111-cpu", ready=False),
        "building": _venv("evalscope-222222222222", ready=False),
        "building-unknown": _venv("gone-plugin-444444444444", ready=False),
        "unknown": _venv("gone-plugin-333333333333"),
    }
    envs.Venv(paths["incomplete"]).lock_file.touch()  # left by a build that crashed: not held
    with ExitStack() as holders:
        _hold_lock(holders, paths["building"])
        _hold_lock(holders, paths["building-unknown"])
        yield paths


EXPECTED = {
    "current": "current",
    "stale": "stale",
    "incomplete": "incomplete",
    "building": "building",
    "building-unknown": "building",
    "unknown": "unknown",
}
BUILDS = {"building", "building-unknown"}


def _left(cache):
    return {label for label, path in cache.items() if path.exists()}


def _entries(current):
    return envs.VenvCache.default().entries({name: {envs.Venv(p) for p in paths} for name, paths in current.items()})


def test_classification(cache):
    current = {"bfcl": {cache["current"]}, "lm-eval": set(), "evalscope": set()}
    found = {e.path: e for e in _entries(current)}
    assert {label: found[path].status for label, path in cache.items()} == EXPECTED
    assert found[cache["incomplete"]].backend == "lm-eval"
    assert found[cache["incomplete"]].accelerator == "cpu"
    assert found[cache["stale"]].size == 1000


def test_list(cache):
    out = CliRunner().invoke(cli, ["envs", "list"]).output
    for label, path in cache.items():
        assert any(line.startswith(EXPECTED[label]) and str(path) in line for line in out.splitlines())
    assert "removes the 2 stale or incomplete one(s)" in out


def test_clean_asks_and_does_nothing_when_declined(cache):
    result = CliRunner().invoke(cli, ["envs", "clean"], input="n\n")
    assert "Remove 2 virtualenv(s)" in result.output
    assert result.exit_code == 1
    assert _left(cache) == set(cache)


def test_clean_removes_stale_and_incomplete_once_confirmed(cache):
    stale_lock = envs.Venv(cache["stale"]).lock_file
    stale_lock.touch()
    result = CliRunner().invoke(cli, ["envs", "clean"], input="y\n")
    assert result.exit_code == 0, result.output
    assert _left(cache) == {"current", "unknown"} | BUILDS
    assert not envs.Venv(cache["incomplete"]).lock_file.exists()
    assert not stale_lock.exists()


def test_without_a_terminal_it_refuses_instead_of_reading_piped_input(cache, monkeypatch):
    monkeypatch.setattr(cli_module, "_interactive", lambda: False)
    result = CliRunner().invoke(cli, ["envs", "clean", "--all"], input="y\n")
    assert result.exit_code == 2
    assert "pass --force" in result.output
    assert _left(cache) == set(cache)


def test_force_skips_the_question(cache, monkeypatch):
    monkeypatch.setattr(cli_module, "_interactive", lambda: False)
    result = CliRunner().invoke(cli, ["envs", "clean", "--force"])
    assert result.exit_code == 0, result.output
    assert "Remove" not in result.output
    assert _left(cache) == {"current", "unknown"} | BUILDS


def test_all_removes_everything_but_builds_in_progress(cache):
    result = CliRunner().invoke(cli, ["envs", "clean", "--all", "--force"])
    assert result.exit_code == 0, result.output
    assert _left(cache) == BUILDS


def test_only_the_named_backends(cache):
    result = CliRunner().invoke(cli, ["envs", "clean", "bfcl", "-f"])
    assert result.exit_code == 0, result.output
    assert _left(cache) == set(cache) - {"stale"}


def test_a_build_that_starts_after_listing_is_not_removed(cache):
    (listed,) = [e for e in _entries({"lm-eval": set()}) if e.path == cache["incomplete"]]
    with ExitStack() as holder:
        _hold_lock(holder, listed.path)
        assert listed.remove() is False
    assert listed.path.exists()


def test_a_build_that_finished_after_listing_is_not_removed(cache):
    (listed,) = [e for e in _entries({"lm-eval": set()}) if e.path == cache["incomplete"]]
    (listed.path / ".quark-eval-ready").touch()
    assert listed.remove() is False
    assert listed.path.exists()


def test_a_file_removed_while_measuring_is_skipped(cache, monkeypatch):
    lstat = envs.os.lstat

    def vanishing(path, *args, **kwargs):
        if str(path).startswith(str(cache["stale"])):
            raise FileNotFoundError(path)
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(envs.os, "lstat", vanishing)
    found = {e.path: e for e in _entries({"bfcl": {cache["current"]}})}
    assert found[cache["stale"]].size == 0
    assert found[cache["current"]].size == 1000


def test_nothing_to_remove(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path))
    assert "nothing to remove" in CliRunner().invoke(cli, ["envs", "clean"]).output
    assert "no backend virtualenvs" in CliRunner().invoke(cli, ["envs", "list"]).output
