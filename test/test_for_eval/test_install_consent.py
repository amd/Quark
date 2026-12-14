# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""No evaluator comes with quark-eval: a run installs the backends it needs only with the user's consent
(``Evaluator(accept_backend_install=)``, ``QUARK_EVAL_ACCEPT_BACKEND_INSTALL``, the CLI's flag or prompt).

echo's lock installs no package, so it never needs consent; these tests pretend it does
(``Venv.installs_packages``), which makes a real, offline build of a venv the install being accepted."""

from __future__ import annotations

import shutil
import warnings

import pytest
import yaml
from click.testing import CliRunner

from quark_eval import cli as cli_module
from quark_eval import envs
from quark_eval.backends.echo import EchoBackend
from quark_eval.cli import cli
from quark_eval.config import EvalRequest, SubprocessRuntimeSpec
from quark_eval.errors import BackendInstallWarning, ConfigError, InstallNotAcceptedError
from quark_eval.evaluator import Evaluator


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.delenv(envs.ACCEPT_INSTALL_VAR, raising=False)
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)
    return tmp_path / "cache"


@pytest.fixture
def installs(monkeypatch):
    """echo's venv counts as an install, as a real backend's does."""
    monkeypatch.setattr(envs.Venv, "installs_packages", staticmethod(lambda lock: True))


def _request(tmp_path) -> EvalRequest:
    return EvalRequest.for_backend("echo", ["a"], output_dir=tmp_path / "out", runtime=SubprocessRuntimeSpec())


def test_a_run_that_would_install_is_refused_before_anything_runs(tmp_path, cache, installs):
    with pytest.raises(InstallNotAcceptedError) as info:
        Evaluator().run(_request(tmp_path))
    assert info.value.names == ("echo",)
    message = str(info.value)
    assert message.startswith(
        f"this run would install 'echo', not installed yet, with their dependencies, into "
        f"quark-eval's virtualenvs under {cache / 'envs'}. No evaluator comes with quark-eval"
    )
    for way in ("--accept-backend-install", f"{envs.ACCEPT_INSTALL_VAR}=1", "Evaluator(accept_backend_install=True)"):
        assert way in message
    assert not (tmp_path / "out").exists()  # no snapshot, no record
    assert not (cache / "envs").exists()  # nothing built


@pytest.mark.parametrize(
    ("given", "environ"), [(True, None), (None, "1"), (True, "0")], ids=["argument", "variable", "argument wins"]
)
def test_consent_lets_the_run_install_and_says_so(tmp_path, cache, installs, monkeypatch, given, environ):
    if environ is not None:
        monkeypatch.setenv(envs.ACCEPT_INSTALL_VAR, environ)
    with pytest.warns(BackendInstallWarning, match=r"installing 'echo' and its dependencies.*, as accepted\."):
        result = Evaluator(accept_backend_install=given).run(_request(tmp_path))
    assert [run.status for run in result.runs] == ["completed"]


def test_refusing_wins_over_the_variable(tmp_path, installs, monkeypatch):
    monkeypatch.setenv(envs.ACCEPT_INSTALL_VAR, "1")
    with pytest.raises(InstallNotAcceptedError):
        Evaluator(accept_backend_install=False).run(_request(tmp_path))


@pytest.mark.parametrize("value", ["yes", "true", "2"])
def test_a_variable_that_is_neither_1_nor_0_is_an_error(tmp_path, monkeypatch, value):
    # Even for a run with nothing to install (echo's): a value that says neither is never ignored.
    monkeypatch.setenv(envs.ACCEPT_INSTALL_VAR, value)
    with pytest.raises(ConfigError, match=f"{envs.ACCEPT_INSTALL_VAR}='{value}': set it to 1"):
        Evaluator().run(_request(tmp_path))


@pytest.mark.parametrize("given", [True, False])
def test_a_bad_variable_is_an_error_even_when_the_argument_decides(tmp_path, monkeypatch, given):
    monkeypatch.setenv(envs.ACCEPT_INSTALL_VAR, "yes")
    with pytest.raises(ConfigError, match=f"{envs.ACCEPT_INSTALL_VAR}='yes': set it to 1"):
        Evaluator(accept_backend_install=given).run(_request(tmp_path))


def test_a_workload_that_cannot_be_prepared_asks_for_nothing(tmp_path, installs, monkeypatch):
    # Its extensions could not be wired in: it fails before its interpreter is built, so nothing is installed for it.
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "manifest.yaml").write_text("extensions: []\n")

    def broken(self, manifest, inv):
        raise RuntimeError("cannot wire it in")

    monkeypatch.setattr(EchoBackend, "register_extensions", broken)
    request = _request(tmp_path).model_copy(update={"ext": str(bundle)})
    plan = Evaluator().plan(request)
    assert plan.workloads[0].error is not None and plan.installs == []
    [run] = Evaluator().run(plan).runs
    assert run.status == "failed" and "cannot wire it in" in (run.error or "")


def test_what_a_run_installs_is_decided_when_it_starts(tmp_path, cache, installs):
    # A plan that reuses a finished workload installs nothing; if its record is gone by the time the plan runs, the
    # workload runs, and its install still needs consent.
    Evaluator(accept_backend_install=True).run(_request(tmp_path))
    shutil.rmtree(cache / "envs")
    plan = Evaluator().plan(_request(tmp_path))
    assert plan.installs == []
    for record in (tmp_path / "out").glob("workloads/*/quark_eval_workload.yaml"):
        record.unlink()
    with pytest.raises(InstallNotAcceptedError) as info:
        Evaluator().run(plan)
    assert info.value.names == ("echo",)
    assert not (cache / "envs").exists() or not any((cache / "envs").iterdir())


def test_a_run_with_nothing_to_install_needs_no_consent(tmp_path):
    # echo's real lock installs nothing; a built venv installs nothing either.
    with warnings.catch_warnings():
        warnings.simplefilter("error", BackendInstallWarning)
        assert [run.status for run in Evaluator().run(_request(tmp_path)).runs] == ["completed"]


def test_a_reused_workload_needs_no_install(tmp_path, cache, installs):
    Evaluator(accept_backend_install=True).run(_request(tmp_path))
    shutil.rmtree(cache / "envs")  # gone, but the workload finished: the run reuses it and builds nothing
    plan = Evaluator().plan(_request(tmp_path))
    assert plan.installs == []
    assert Evaluator().run(plan).runs[0].reused_from is not None


def test_a_dry_run_lists_what_a_run_would_install(tmp_path, installs):
    plan = Evaluator().plan(_request(tmp_path))
    assert plan.installs == ["echo"]
    assert plan.commands().startswith("would install (not installed yet; needs your consent): echo\n")


def test_envs_build_is_the_consent(installs):
    with pytest.warns(BackendInstallWarning):
        assert "echo" in Evaluator().prepare(["echo"])


# ---- the command line ---------------------------------------------------------------------------


def _run(tmp_path, *flags, input=None):
    return CliRunner().invoke(
        cli, ["echo", "run", "--runtime", "subprocess", "-t", "a", "-o", str(tmp_path / "out"), *flags], input=input
    )


def test_with_no_terminal_the_cli_refuses_and_names_the_ways_to_accept(tmp_path, installs, monkeypatch):
    monkeypatch.setattr(cli_module, "_interactive", lambda: False)
    outcome = _run(tmp_path)
    assert outcome.exit_code == 1
    assert "this run would install 'echo'" in outcome.output and "--accept-backend-install" in outcome.output
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(("answer", "code"), [("y\n", 0), ("n\n", 1), ("\n", 1)], ids=["yes", "no", "default no"])
def test_on_a_terminal_the_cli_asks(tmp_path, cache, installs, monkeypatch, answer, code):
    monkeypatch.setattr(cli_module, "_interactive", lambda: True)
    outcome = _run(tmp_path, input=answer)
    assert outcome.exit_code == code, outcome.output
    # On stderr, the question too, so a redirected stdout (`run ... > log`) does not hide it.
    assert (
        f"This run installs echo, not installed yet, with their dependencies, into quark-eval's virtualenvs under "
        f"{cache / 'envs'}." in outcome.stderr
    )
    assert "Install them? [y/N]" in outcome.stderr and "Install them?" not in outcome.stdout
    assert (tmp_path / "out" / "quark_eval_result.yaml").exists() == (code == 0)


def test_the_flag_accepts_without_asking(tmp_path, installs, monkeypatch):
    monkeypatch.setattr(cli_module, "_interactive", lambda: True)
    outcome = _run(tmp_path, "--accept-backend-install")
    assert outcome.exit_code == 0, outcome.output
    assert "Install them?" not in outcome.output
    assert yaml.safe_load((tmp_path / "out" / "quark_eval_result.yaml").read_text())["runs"][0]["status"] == "completed"


def test_the_flag_with_a_dry_run_would_change_nothing(tmp_path):
    outcome = _run(tmp_path, "--dry-run", "--accept-backend-install")
    assert outcome.exit_code == 2
    assert "a dry run installs nothing, so it would change nothing" in outcome.output
