# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Each exit code of ``quark-eval``, and that every ``--help`` lists them."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from quark_eval import envs
from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.cli import ExitCode, cli
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.engines.vllm import VllmServer
from quark_eval.host import Host
from quark_eval.result import BackendRun, Metric, TaskResult

pytestmark = pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")


class _Failing(BackendAdapter):
    """A plugin backend whose one phase exits non-zero, as a backend that fails does."""

    layers = frozenset()

    def pins(self, request, wl):
        return {}

    name = "failing"

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities(creates_containers=False)

    def build_invocation(self, request, wl, workdir):
        argv = [sys.executable, "-c", "import sys; sys.exit('the backend failed')"]
        return Invocation(phases=[Phase(argv=argv)], cwd=workdir)

    def parse_output(self, request, wl, run_dir):  # pragma: no cover - never reached
        return BackendRun(backend={"name": self.name}, status="completed")


class _MadeUpStatus(_Failing):
    """A plugin backend whose phase succeeds and whose result has a status of its own making."""

    name = "made-up-status"

    def build_invocation(self, request, wl, workdir):
        return Invocation(phases=[Phase(argv=[sys.executable, "-c", "pass"])], cwd=workdir)

    def parse_output(self, request, wl, run_dir):
        return BackendRun(backend={"name": self.name}, status="skipped")


_ECHO_AND_FAILING = [
    {"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]},
    {"runtime": {"kind": "subprocess"}, "backend": "failing", "tasks": ["t"]},
]

# A served workload's phase: reach the server, then do what its task says. ``lose-server`` removes
# the server's container, as an out-of-memory kill or a ``docker rm`` would; ``fail`` exits non-zero.
_SERVED = """
import subprocess, sys, urllib.request
url, service, task = sys.argv[1:4]
urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url.removesuffix("/v1") + "/health", timeout=5)
if task.startswith("lose-server"):
    listed = subprocess.run(["docker", "ps"], capture_output=True, text=True, check=True).stdout.splitlines()
    [container] = [line.split()[0] for line in listed if line.startswith(f"quark-eval-{service}-")]
    subprocess.run(["docker", "rm", "-f", container], check=True)
if task == "fail":
    sys.exit("the backend failed")
if task == "lose-server-and-go-on":  # an evaluator that keeps retrying a server that is gone
    import time
    time.sleep(120)
"""


class _Served(BackendAdapter):
    """A plugin backend that runs ``_SERVED`` against its server and reports a score."""

    layers = frozenset()
    name = "served"

    def pins(self, request, wl):
        return {}

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities(creates_containers=False, needs_url=True)

    def build_invocation(self, request, wl, workdir):
        argv = [sys.executable, "-c", _SERVED, request.endpoint_for(wl).url, wl.service, wl.tasks[0]]
        return Invocation(phases=[Phase(argv=argv)], cwd=workdir)

    def parse_output(self, request, wl, run_dir):
        score = TaskResult(task=wl.tasks[0], metrics=[Metric(name="acc", value=0.5)])
        return BackendRun(backend={"name": self.name}, status="completed", results=[score])


def _served(tmp_path, monkeypatch, *workloads, engine=None, depends_on=None):
    """Run ``(service, task)`` workloads of ``_Served`` through the command line, each service a
    docker server of its own (the stand-in docker CLI) with ``engine``'s settings and ``depends_on``
    (service to the services it depends on); returns the outcome and the result file."""
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    monkeypatch.setattr(VllmServer, "poll_interval", 0.05)
    out = tmp_path / "out"
    config = {
        "output_dir": str(out),
        "services": {
            name: {
                "engine": {"type": "vllm", "model": f"/models/{name}", "startup_timeout": 20, **(engine or {})},
                "runtime": {"kind": "docker", "image": "example/engine:1.0"},
                "depends_on": list((depends_on or {}).get(name, [])),
            }
            for name in {**dict(workloads), **dict.fromkeys(depends_on or {})}
        },
        "workloads": [
            {"runtime": {"kind": "subprocess"}, "backend": "served", "service": name, "tasks": [task]}
            for name, task in workloads
        ],
    }
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(config))
    outcome = _invoke("run", "-C", tmp_path / "c.yaml", "--backend-plugin", "test_exit_codes:_Served")
    return outcome, out / "quark_eval_result.yaml"


_needs_docker_runtime = pytest.mark.skipif(
    Host.current().name in DockerRuntime.unsupported_hosts,
    reason=f"the docker runtime does not run on {Host.current().name}",
)


@pytest.fixture
def _cache(tmp_path, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)


def _invoke(*args):
    return CliRunner().invoke(cli, [str(a) for a in args])


def test_0_when_every_workload_completed(tmp_path, _cache):
    assert (
        _invoke("echo", "run", "--runtime", "subprocess", "--tasks", "a", "-o", tmp_path / "out").exit_code
        == ExitCode.OK
        == 0
    )
    assert (
        _invoke("echo", "run", "--runtime", "subprocess", "--tasks", "a", "-o", tmp_path / "dry", "--dry-run").exit_code
        == 0
    )


def test_1_when_the_request_is_refused(tmp_path):
    result = _invoke(
        "run",
        "--dry-run",
        "--runtime",
        "subprocess",
        "--backend-plugin",
        "test_exit_codes:_Failing",
        "-O",
        "workloads=[]",
    )
    assert result.exit_code == ExitCode.ERROR == 1 and result.output.startswith("Error: ")
    assert _invoke("nope", "info").exit_code == 1


def _service_depending_on(*depends_on):
    return {"engine": {"type": "vllm", "model": "/m"}, "runtime": {"kind": "subprocess"}, "depends_on": [*depends_on]}


@pytest.mark.parametrize("dry_run", [["--dry-run"], []])
@pytest.mark.parametrize(
    "services, message",
    [
        (
            {"a": _service_depending_on("b"), "b": _service_depending_on("a")},
            "depends_on has a cycle: a -> b -> a. Remove one of these names from a depends_on",
        ),
        (
            {"a": _service_depending_on("nope")},
            "service 'a' depends_on unknown service 'nope'; defined services: ['a'].",
        ),
    ],
)
def test_1_when_depends_on_cannot_be_ordered_dry_runs_included(tmp_path, services, message, dry_run):
    config, out = tmp_path / "c.yaml", tmp_path / "out"
    workloads = [{"runtime": {"kind": "subprocess"}, "backend": "echo", "service": "a", "tasks": ["t"]}]
    config.write_text(yaml.safe_dump({"output_dir": str(out), "services": services, "workloads": workloads}))
    result = _invoke("run", "-C", config, *dry_run)
    assert result.exit_code == ExitCode.ERROR == 1 and result.output.startswith("Error: ")
    assert message in " ".join(result.output.split())  # however the terminal wraps it
    assert not out.exists()  # refused when the config loads: nothing was written or started


def test_2_when_the_command_line_is_wrong():
    assert _invoke("run", "--ouput-dir", "x").exit_code == ExitCode.USAGE == 2
    assert _invoke("envs", "clean", "--all").exit_code in (0, 2)  # without a terminal it asks for --force


def test_3_when_a_workload_failed_after_writing_the_result(tmp_path, _cache):
    config = tmp_path / "c.yaml"
    out = tmp_path / "out"
    config.write_text(
        yaml.safe_dump(
            {
                "output_dir": str(out),
                "workloads": _ECHO_AND_FAILING,
            }
        )
    )
    result = _invoke("run", "-C", config, "--backend-plugin", "test_exit_codes:_Failing")
    assert result.exit_code == ExitCode.FAILED == 3, result.output
    written = yaml.safe_load((out / "quark_eval_result.yaml").read_text())
    assert [run["status"] for run in written["runs"]] == ["completed", "failed"]
    assert f"1 of 2 workload(s) failed: failing; their errors are under runs[] in {out / 'quark_eval_result.yaml'}" in (
        result.output
    )


@_needs_docker_runtime
def test_3_when_a_workload_failed_on_a_server_that_still_serves(tmp_path, _cache, docker, monkeypatch):
    outcome, path = _served(tmp_path, monkeypatch, ("healthy", "fail"))
    assert outcome.exit_code == ExitCode.FAILED == 3, outcome.output
    assert [run["status"] for run in yaml.safe_load(path.read_text())["runs"]] == ["failed"]
    assert "interrupted" not in outcome.output


@_needs_docker_runtime
def test_3_when_a_server_did_not_start(tmp_path, _cache, docker, monkeypatch):
    # QUARK-1735: a server that does not start fails its own workloads; the others run, the
    # result is written, and the run exits 3 as for any failed workload (it was 1, with no result).
    monkeypatch.setenv("FAKE_DOCKER_FAIL_SERVICE", "broken")
    outcome, path = _served(tmp_path, monkeypatch, ("healthy", "a"), ("broken", "b"))
    assert outcome.exit_code == ExitCode.FAILED == 3, outcome.output
    first, second = yaml.safe_load(path.read_text())["runs"]
    assert (first["status"], second["status"]) == ("completed", "failed")
    assert second["error"].startswith("server 'broken' did not start: ")
    assert f"1 of 2 workload(s) failed: served-2; their errors are under runs[] in {path}" in outcome.output
    assert not list(docker.state.glob("quark-eval-*"))  # no container is left


@_needs_docker_runtime
def test_3_and_the_summary_names_the_dependency_that_was_not_ready(tmp_path, _cache, docker, monkeypatch):
    # A server whose dependency did not start is not started either; its workload fails, the others run.
    monkeypatch.setenv("FAKE_DOCKER_FAIL_SERVICE", "base")
    outcome, path = _served(
        tmp_path, monkeypatch, ("healthy", "a"), ("top", "b"), depends_on={"top": ["base"], "base": []}
    )
    assert outcome.exit_code == ExitCode.FAILED == 3, outcome.output
    first, second = yaml.safe_load(path.read_text())["runs"]
    assert (first["status"], second["status"]) == ("completed", "failed")
    assert "its dependency, service 'base', is not ready: " in second["error"]
    assert (
        "1 of 2 workload(s) failed: served-2 (its dependency, service 'base', was not ready); "
        f"their errors are under runs[] in {path}"
    ) in " ".join(outcome.output.split())
    assert not list(docker.state.glob("quark-eval-*"))


@_needs_docker_runtime
def test_4_when_a_workload_lost_its_server_after_writing_the_result(tmp_path, _cache, docker, monkeypatch):
    outcome, path = _served(tmp_path, monkeypatch, ("lost", "lose-server"), ("lost", "never-starts"))
    assert outcome.exit_code == ExitCode.INTERRUPTED == 4, outcome.output
    first, second = yaml.safe_load(path.read_text())["runs"]
    assert first["status"] == second["status"] == "interrupted"
    assert not first.get("results")  # the backend reported a score: it is dropped
    assert first["error"].startswith("its server was lost while it ran: server 'lost': its container ")
    assert second["error"].startswith("not started: its server was lost: server 'lost': its container ")
    assert (
        f"2 of 2 workload(s) were interrupted (their server was lost): served-1, served-2; "
        f"their errors are under runs[] in {path}"
    ) in outcome.output
    assert "workload(s) failed" not in outcome.output
    assert not list(docker.state.glob("quark-eval-*"))  # no container is left


@_needs_docker_runtime
def test_4_when_the_monitor_stopped_a_workload_that_went_on_without_its_server(tmp_path, _cache, docker, monkeypatch):
    began = time.monotonic()
    outcome, path = _served(
        tmp_path,
        monkeypatch,
        ("lost", "lose-server-and-go-on"),
        ("lost", "never-starts"),
        engine={"monitor_interval": 0.1, "monitor_failures": 2},
    )
    assert time.monotonic() - began < 60  # the phase alone lasts two minutes
    assert outcome.exit_code == ExitCode.INTERRUPTED == 4, outcome.output
    first, second = yaml.safe_load(path.read_text())["runs"]
    assert first["status"] == second["status"] == "interrupted" and not first.get("results")
    assert " (log: " in first["error"] and "checks in a row failed" not in first["error"]  # an exited container
    [outage] = first["provenance"]["server"]["outages"]
    assert outage["finished"] is None
    assert "2 of 2 workload(s) were interrupted (their server was lost): served-1, served-2; " in outcome.output
    assert not list(docker.state.glob("quark-eval-*"))  # no container is left


@_needs_docker_runtime
def test_4_wins_over_3_when_one_workload_failed_and_another_lost_its_server(tmp_path, _cache, docker, monkeypatch):
    outcome, path = _served(tmp_path, monkeypatch, ("healthy", "fail"), ("lost", "lose-server"), ("healthy", "ok"))
    assert outcome.exit_code == ExitCode.INTERRUPTED == 4, outcome.output
    runs = yaml.safe_load(path.read_text())["runs"]
    assert [run["status"] for run in runs] == ["failed", "interrupted", "completed"]
    assert runs[2]["results"][0]["metrics"][0]["value"] == 0.5  # the healthy server's score stands
    assert f"1 of 3 workload(s) failed: served-1; their errors are under runs[] in {path}" in outcome.output
    assert "1 of 3 workload(s) were interrupted (their server was lost): served-2; " in outcome.output


@pytest.mark.parametrize("command", [[], ["run"], ["echo", "run"]])
def test_help_lists_every_exit_code(command):
    text = _invoke(*command, "--help").output
    assert "Exit codes:" in text
    for code in ExitCode:
        assert f"  {code.value}  {code.meaning.split()[0]}" in text


def test_run_with_a_config_and_a_plugin_runs_the_config(tmp_path, _cache):
    """``run -C <config> --backend-plugin`` loads the config, workloads and all; only without a
    config does the plugin's backend become a one-workload run."""
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump({"workloads": _ECHO_AND_FAILING}))
    result = _invoke("run", "-C", config, "--backend-plugin", "test_exit_codes:_Failing", "--dry-run")
    assert result.exit_code == 0, result.output
    assert "backend 'echo'" in result.output and "backend 'failing'" in result.output


def test_3_not_4_when_a_backend_reports_a_status_of_its_own(tmp_path, _cache):
    # The statuses are a closed set: one a backend makes up fails its workload (exit 3); it is never
    # read as interrupted, which would tell a retry chain to rerun it (exit 4).
    out = tmp_path / "out"
    config = {
        "output_dir": str(out),
        "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "made-up-status", "tasks": ["t"]}],
    }
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(config))
    outcome = _invoke("run", "-C", tmp_path / "c.yaml", "--backend-plugin", "test_exit_codes:_MadeUpStatus")
    assert outcome.exit_code == ExitCode.FAILED, outcome.output
    [run] = yaml.safe_load((out / "quark_eval_result.yaml").read_text())["runs"]
    assert run["status"] == "failed" and "status" in run["error"] and "skipped" in run["error"]
