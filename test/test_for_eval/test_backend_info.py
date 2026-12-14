# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Backend metadata: BackendInfo, the pinned package read from the lock, `<backend> info`
and `ls`."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import ClassVar

import pytest
from click.testing import CliRunner

from quark_eval.backend import BackendAdapter, BackendArgs, BackendInfo, Capabilities, EnvSpec
from quark_eval.cli import cli
from quark_eval.description import BackendDescription
from quark_eval.envs import CACHE_VAR, LockedPackage, Venv, VenvCache, override_var
from quark_eval.registry import BackendRegistry

BUILTIN = ["bfcl", "echo", "evalscope", "harbor", "lm-eval", "pier", "swe-bench"]

_SHA = "b48eea3d6dabb7a082f0fe3d234672da2aadcff4"
_LOCK = f"""
[[package]]
name = "from-pypi"
version = "1.2.3"
source = {{ registry = "https://pypi.org/simple" }}

[[package]]
name = "from-git"
version = "0.4.0"
source = {{ git = "https://github.com/org/repo.git?rev={_SHA}#{_SHA}" }}

[[package]]
name = "from-index"
version = "2.0"
source = {{ registry = "https://download.pytorch.org/whl/cpu" }}
"""


def test_one_package_or_several():
    one = BackendInfo(summary="", package="lm-eval")
    assert one.packages == ("lm-eval",)
    two = BackendInfo(summary="", packages=("swebench", "mini-swe-agent"))
    assert two.package == "swebench"  # the main one: its version is the backend's
    assert BackendInfo(summary="", package="swebench", packages=("swebench", "mini-swe-agent")) == two
    assert BackendInfo(summary="").packages == () and BackendInfo(summary="").package is None
    with pytest.raises(ValueError, match="is not the first of packages"):
        BackendInfo(summary="", package="mini-swe-agent", packages=("swebench", "mini-swe-agent"))
    with pytest.raises(ValueError, match="names one more than once"):
        BackendInfo(summary="", packages=("swebench", "swebench"))


def test_lists_become_tuples_so_the_info_stays_hashable():
    # An untyped plugin may pass lists; the orchestrator hashes the info in its interpreter cache key.
    info = BackendInfo(summary="", packages=["swebench", "mini-swe-agent"], notes=["slow"])  # type: ignore[arg-type]
    assert (info.packages, info.notes) == (("swebench", "mini-swe-agent"), ("slow",))
    hash(info)


class _TwoTools(BackendAdapter):
    """A backend that runs two evaluators from its one venv, both pinned in its one lock."""

    layers = frozenset()

    def pins(self, request, wl):
        return {}

    name = "two-tools"
    info = BackendInfo(summary="two tools", packages=("from-pypi", "from-git"))

    def capabilities(self) -> Capabilities:
        return Capabilities(creates_containers=False)

    def build_invocation(self, request, wl, workdir):  # pragma: no cover
        raise AssertionError

    def parse_output(self, request, wl, run_dir):  # pragma: no cover
        raise AssertionError


def test_a_backend_with_two_evaluators_shows_each_one(monkeypatch, tmp_path):
    (tmp_path / "uv.lock").write_text(_LOCK)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "two-tools-env"\ndependencies = ["from-pypi", "from-git"]\n'
    )
    monkeypatch.setattr(_TwoTools, "lock", tmp_path)
    monkeypatch.setenv(CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.setenv(override_var("two-tools"), sys.executable)
    monkeypatch.setattr(EnvSpec, "dist_version", lambda self, dist: {"from-pypi": "1.2.3", "from-git": "0.4.0"}[dist])
    env = _TwoTools().native_env()
    assert (env.package, env.packages) == ("from-pypi", ("from-pypi", "from-git"))  # what an override must have
    described = _TwoTools().describe()
    assert (described["pinned"], described["installed"]) == ("from-pypi 1.2.3 from PyPI", "1.2.3")  # the main one
    assert described["packages"] == [
        {"name": "from-pypi", "pinned": "from-pypi 1.2.3 from PyPI", "installed": "1.2.3"},
        {
            "name": "from-git",
            "pinned": "from-git 0.4.0 from git https://github.com/org/repo.git @ b48eea3d6dab",
            "installed": "0.4.0",
        },
    ]
    text = str(BackendDescription.of(_TwoTools()))
    git = "from-git 0.4.0 from git https://github.com/org/repo.git @ b48eea3d6dab"
    assert f"pinned       from-pypi 1.2.3 from PyPI; {git} (uv.lock)" in text
    assert "installed    from-pypi 1.2.3; from-git 0.4.0" in text
    assert BackendDescription.of(_TwoTools()).to_dict() == described


def test_two_evaluators_checked_against_names_each_pin(monkeypatch, tmp_path):
    class Args(BackendArgs):
        checked_against: ClassVar[str] = "from-pypi 1.2.3 + from-git 0.4.0 @ b48eea3d6dab"

    (tmp_path / "uv.lock").write_text(_LOCK)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "two-tools-env"\ndependencies = ["from-pypi", "from-git"]\n'
    )
    monkeypatch.setenv(CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.setattr(_TwoTools, "lock", tmp_path)
    monkeypatch.setattr(_TwoTools, "args_model", Args)
    monkeypatch.setenv(override_var("two-tools"), sys.executable)
    monkeypatch.setattr(EnvSpec, "dist_version", lambda self, dist: None)
    # Several packages: as recorded, each pin after its name (one package gets its name prepended).
    assert _TwoTools().describe()["checked_against"] == "from-pypi 1.2.3 + from-git 0.4.0 @ b48eea3d6dab"
    assert "args checked against from-pypi 1.2.3 + from-git 0.4.0 @ b48eea3d6dab" in str(
        BackendDescription.of(_TwoTools())
    )


def test_info_shows_a_package_the_lock_or_the_interpreter_misses(monkeypatch, tmp_path):
    class ThreeTools(_TwoTools):
        info = BackendInfo(summary="three tools", packages=("from-pypi", "from-git", "absent"))

    (tmp_path / "uv.lock").write_text(_LOCK)
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "two-tools-env"\ndependencies = ["from-pypi", "from-git"]\n'
    )
    monkeypatch.setenv(CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.setattr(ThreeTools, "lock", tmp_path)
    monkeypatch.setenv(override_var("two-tools"), sys.executable)
    monkeypatch.setattr(
        EnvSpec, "dist_version", lambda self, dist: {"from-pypi": "1.2.3", "from-git": "0.4.0"}.get(dist)
    )
    text = str(BackendDescription.of(ThreeTools()))
    assert "; absent: not pinned (uv.lock)" in text
    assert "installed    from-pypi 1.2.3; from-git 0.4.0; absent (not installed)" in text


def test_locked_package_reads_version_and_source(tmp_path):
    (tmp_path / "uv.lock").write_text(_LOCK)
    assert str(LockedPackage.find(tmp_path, "from-pypi")) == "from-pypi 1.2.3 from PyPI"
    assert str(LockedPackage.find(tmp_path, "from-git")) == (
        "from-git 0.4.0 from git https://github.com/org/repo.git @ b48eea3d6dab"
    )
    assert LockedPackage.find(tmp_path, "from-index").source == "https://download.pytorch.org/whl/cpu"
    assert LockedPackage.find(tmp_path, "absent") is None
    assert LockedPackage.find(tmp_path / "nowhere", "from-pypi") is None


@pytest.mark.parametrize("name", BUILTIN)
def test_every_builtin_backend_describes_itself(name):
    adapter = BackendRegistry().resolve(name)
    described = adapter.describe()
    assert described["name"] == name and described["summary"]
    assert described["needs_url"] is adapter.capabilities().needs_url
    if adapter.info.package:  # an upstream evaluator: its pinned package is found in its own lock
        assert described["pinned"] and described["pinned"].startswith(f"{adapter.info.package} ")
        assert described["homepage"].startswith("https://") and described["license"]
    assert [arg["name"] for arg in described["args"]] == adapter.args_model.native_names()


def test_args_are_described_with_their_types():
    types = {
        backend: {arg["name"]: arg["type"] for arg in BackendRegistry().resolve(backend).describe()["args"]}
        for backend in ("lm-eval", "evalscope", "bfcl")
    }
    assert types["lm-eval"]["num_fewshot"] == "integer"
    assert types["lm-eval"]["cache_requests"] == "true/false or true / refresh / delete"
    assert types["lm-eval"]["plugins"] == "list of string"
    assert types["evalscope"]["dataset-args"] == "mapping"
    assert types["bfcl"]["test_case_ids_to_generate"] == "mapping of string to list of string"


def test_info_prints_the_upstream_pin_args_and_refused():
    result = CliRunner().invoke(cli, ["bfcl", "info"])
    assert result.exit_code == 0, result.output
    out = result.output
    assert out.startswith("bfcl — Berkeley Function Calling Leaderboard")
    assert "pinned       bfcl-eval 2026.3.23 from PyPI (uv.lock)" in out
    assert "args checked against bfcl-eval 2026.3.23" in out
    assert "needs url    yes: an api service or a server quark-eval launches" in out
    assert "\nargs (workloads[].args)\n" in out and "num-threads" in out
    assert "\nrefused\n" in out and "result-dir" in out


def test_info_json_is_the_description():
    result = CliRunner().invoke(cli, ["lm-eval", "info", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == BackendRegistry().resolve("lm-eval").describe()


def test_info_for_an_unknown_backend_fails_cleanly():
    result = CliRunner().invoke(cli, ["nope", "info"])
    assert result.exit_code == 1
    assert "Unknown backend 'nope'" in result.output


def test_echo_takes_no_args():
    result = CliRunner().invoke(cli, ["echo", "info"])
    assert "args (workloads[].args): none" in result.output and "refused" not in result.output


class _Bare(BackendAdapter):
    """A minimal plugin: no info, no args, no lock."""

    layers = frozenset()

    def pins(self, request, wl):
        return {}

    name = "bare"

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities(creates_containers=False)

    def build_invocation(self, request, wl, workdir):  # pragma: no cover
        raise AssertionError

    def parse_output(self, request, wl, run_dir):  # pragma: no cover
        raise AssertionError


def test_an_adapter_without_info_still_describes_itself():
    described = _Bare().describe()
    assert described["summary"] == "" and described["pinned"] is None and described["homepage"] is None
    assert described["args"] == [] and described["refused"] == {}
    assert described["python"] == {"path": sys.executable, "source": "adapter", "ready": True}
    assert described["installed"] is None  # no package to look up


def test_ls_lists_each_backend_with_its_summary(monkeypatch):
    result = CliRunner().invoke(cli, ["ls"])
    assert result.exit_code == 0
    lines = result.output.splitlines()
    assert [line.split()[0] for line in lines] == BUILTIN
    assert "EleutherAI's LM Evaluation Harness" in result.output


def test_ls_still_lists_a_backend_that_fails_to_load(monkeypatch):
    def broken(self, name):
        raise ImportError("no module named mybench")

    monkeypatch.setattr(BackendRegistry, "available", lambda self: ["mybench"])
    monkeypatch.setattr(BackendRegistry, "resolve", broken)
    result = CliRunner().invoke(cli, ["ls"])
    assert result.output.strip() == "mybench  (failed to load: no module named mybench)"


def _bfcl_venv(monkeypatch, tmp_path) -> Venv:
    """bfcl's managed venv in an empty cache, with an interpreter but no finished build."""
    monkeypatch.setenv(CACHE_VAR, str(tmp_path))
    monkeypatch.delenv(override_var("bfcl"), raising=False)
    adapter = BackendRegistry().resolve("bfcl")
    venv = VenvCache.default().venv("bfcl", adapter.lock)
    venv.python.parent.mkdir(parents=True)
    venv.python.touch()
    return venv


def test_a_managed_venv_is_ready_only_once_its_build_finished(monkeypatch, tmp_path):
    venv = _bfcl_venv(monkeypatch, tmp_path)  # e.g. an interrupted uv sync left bin/python behind
    python = BackendRegistry().resolve("bfcl").describe()["python"]
    assert python == {"path": str(venv.python), "source": "managed", "ready": False}
    assert "(quark-eval's venv, built on the first real run)" in CliRunner().invoke(cli, ["bfcl", "info"]).output
    (venv.path / Venv.READY).touch()
    assert BackendRegistry().resolve("bfcl").describe()["python"]["ready"] is True
    assert "(quark-eval's venv, ready)" in CliRunner().invoke(cli, ["bfcl", "info"]).output


def test_an_override_shows_what_its_interpreter_has_installed(monkeypatch, tmp_path):
    monkeypatch.setenv(CACHE_VAR, str(tmp_path))
    monkeypatch.setenv(override_var("bfcl"), sys.executable)
    monkeypatch.setattr(EnvSpec, "dist_version", lambda self, dist: "9.9.9")
    described = BackendRegistry().resolve("bfcl").describe()
    assert described["python"] == {"path": sys.executable, "source": "override", "ready": True}
    assert described["installed"] == "9.9.9" and described["pinned"].startswith("bfcl-eval 2026.3.23")
    out = CliRunner().invoke(cli, ["bfcl", "info"]).output
    assert "installed    9.9.9" in out and "(set by QUARK_EVAL_BFCL_PYTHON, not quark-eval's venv)" in out


def test_info_loads_a_backend_plugin_as_run_does():
    result = CliRunner().invoke(cli, ["bare", "info", "--backend-plugin", f"{__package__}.test_backend_info:_Bare"])
    assert result.exit_code == 0, result.output
    assert result.output.startswith("bare\n") and "the adapter's own interpreter" in result.output
    bad = CliRunner().invoke(cli, ["bare", "info", "--backend-plugin", "no_such_module:Nope"])
    assert bad.exit_code == 1
    assert "Error: backend plugin 'no_such_module:Nope': No module named 'no_such_module'" in bad.output
    run = CliRunner().invoke(cli, ["run", "--backend-plugin", "no_such_module:Nope", "--dry-run"])
    assert run.exit_code == 1 and run.output == bad.output  # run reports it the same way, not as a traceback
