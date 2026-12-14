# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The CLI and the Python API do the same things.

``PARITY`` maps every command and option of the click tree to its API equivalent; a test
fails when the CLI gains one without an entry (the design's §3 table). The other tests run a
command and its API counterpart and compare what they produce: the same effective config and
result file, the same dry-run text, the same JSON and listings, the same errors, and the same
end for a run whose launched server does not start or that is interrupted with Ctrl-C.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import warnings
from pathlib import Path

import click
import pytest
import yaml
from click.testing import CliRunner

from quark_eval import (
    ApiEngine,
    BackendAdapter,
    BackendRun,
    BackendRunError,
    Capabilities,
    ConfigError,
    EvalRequest,
    Evaluator,
    Invocation,
    OutputDirInUseWarning,
    Phase,
    QuarkEvalError,
    QuarkResult,
    ServiceConfig,
    envs,
    orchestrator,
)
from quark_eval.backend import EnvSpec
from quark_eval.cli import cli
from quark_eval.config import SubprocessRuntimeSpec
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.engines.vllm import VllmServer
from quark_eval.host import Host
from quark_eval.servers import ServerRuntime

PARITY = {
    ("run", "config"): "EvalRequest.load(config)",
    ("run", "runtime"): "none: a usage error without a backend; a config's workloads say their runtime",
    ("run", "runtime_image"): "none: a usage error without a backend; set a config's runtime with overrides",
    ("run", "tasks"): "none: a usage error without a backend; set a config's tasks with overrides",
    ("run", "model_url"): "overrides={'services.main.engine.url': ...} (with engine.type api)",
    ("run", "model_id"): "overrides={'services.main.engine.id': ...}",
    ("run", "model_source"): "overrides={'services.main.engine.source': ...}",
    ("run", "output_dir"): "overrides={'output_dir': ...}",
    ("run", "ext"): "overrides={'ext': ...}",
    ("run", "dry_run"): "Evaluator.plan(request)",
    ("run", "fresh"): "Evaluator.run(request, fresh=True | [ids])",
    ("run", "accept_backend_install"): "Evaluator(accept_backend_install=True)",
    ("run", "backend_plugin"): "Evaluator(plugins=[...])",
    ("run", "override"): "EvalRequest.load(config, overrides={path: value})",
    ("<backend> run", "config"): "EvalRequest.for_backend(backend, config=...)",
    ("<backend> run", "runtime"): "for_backend(runtime=SubprocessRuntimeSpec() | DockerRuntimeSpec(image=...))",
    ("<backend> run", "runtime_image"): "for_backend(runtime=DockerRuntimeSpec(image=...))",
    ("<backend> run", "tasks"): "EvalRequest.for_backend(backend, tasks)",
    ("<backend> run", "model_url"): "for_backend(service=ServiceConfig(engine=ApiEngine(url=...)))",
    ("<backend> run", "model_id"): "ApiEngine(id=...)",
    ("<backend> run", "model_source"): "ApiEngine(source=...)",
    ("<backend> run", "output_dir"): "for_backend(output_dir=...)",
    ("<backend> run", "ext"): "for_backend(ext=...)",
    ("<backend> run", "dry_run"): "Evaluator.plan(request)",
    ("<backend> run", "fresh"): "Evaluator.run(request, fresh=True | [ids])",
    ("<backend> run", "accept_backend_install"): "Evaluator(accept_backend_install=True)",
    ("<backend> run", "backend_plugin"): "Evaluator(plugins=[...])",
    ("<backend> run", "override"): "for_backend(overrides={path: value})",
    ("<backend> info", None): "Evaluator.backend(name), str()",
    ("<backend> info", "as_json"): "Evaluator.backend(name).to_dict()",
    ("<backend> info", "backend_plugin"): "Evaluator(plugins=[...])",
    ("ls", None): "Evaluator.backends()",
    ("envs list", None): "Evaluator.environments()",
    ("envs clean", "backends"): "Evaluator.clean_environments(names)",
    ("envs clean", "remove_all"): "Evaluator.clean_environments(everything=True)",
    ("envs clean", "force"): "none: the API never asks",
    ("envs build", "backends"): "Evaluator.prepare(names)",
}


def _tree() -> set[tuple[str, str | None]]:
    """Every (command, option) of the CLI, ``<backend>`` standing for any backend name."""
    found: set[tuple[str, str | None]] = set()

    def walk(cmd: click.Command, path: str) -> None:
        if isinstance(cmd, click.Group):
            for name, sub in cmd.commands.items():
                walk(sub, f"{path} {name}".strip())
            return
        found.add((path, None))
        found.update((path, p.name) for p in cmd.params if p.name != "help")

    walk(cli, "")
    walk(cli.get_command(click.Context(cli), "echo"), "<backend>")
    return found


def test_every_command_and_option_has_an_api_equivalent():
    tree = _tree()
    commands = {path for path, _ in tree}
    options = {key for key in tree if key[1] is not None}
    assert commands - {path for path, _ in PARITY} == set(), "add the API equivalent of each new command to PARITY"
    assert options - set(PARITY) == set(), "add the API equivalent of each new option to PARITY"
    assert set(PARITY) - tree == set(), "PARITY names a command or option the CLI lacks"


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)


def _config(tmp_path):
    path = tmp_path / "exp.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "services": {"main": {"engine": {"type": "api", "url": "http://h/v1", "id": "M"}}},
                "output_dir": str(tmp_path / "out"),
                "workloads": [
                    {"id": "first", "runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["a"]},
                    {"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["b"]},
                ],
            }
        )
    )
    return path


def _invoke(*args):
    result = CliRunner().invoke(cli, [str(a) for a in args])
    return result


def _files(out):
    snapshot = yaml.safe_load((out / EvalRequest.SNAPSHOT).read_text())
    for change in snapshot.get("_provenance", []):
        change["source"] = "?"  # who made the change is the one thing that differs in the snapshot
    result = yaml.safe_load((out / QuarkResult.FILE).read_text())
    for record in (result["provenance"], *(run["provenance"] for run in result["runs"])):
        for own in record.keys() & {"run_id", "timing"}:  # which run it was, and when: each run's own
            record[own] = "?"
    return snapshot, yaml.safe_dump(result, sort_keys=False)


def test_run_with_overrides_writes_the_same_files(tmp_path, cache):
    config = _config(tmp_path)
    out = tmp_path / "o"
    cli_run = _invoke("run", "-C", config, "-O", "workloads[id=first].tasks=[x, y]", "-O", f"output_dir={out}")
    assert cli_run.exit_code == 0, cli_run.output
    by_cli = _files(out)
    overrides = {"workloads[id=first].tasks": ["x", "y"], "output_dir": str(out)}
    shutil.rmtree(out / EvalRequest.WORKLOADS_DIR)  # else the API run reuses what the CLI run finished
    with pytest.warns(OutputDirInUseWarning):  # the CLI run's files
        Evaluator().run(EvalRequest.load(config, overrides=overrides))
    assert _files(out) == by_cli


def test_the_one_backend_form_writes_the_same_files(tmp_path, cache):
    out = tmp_path / "o"
    args = (
        "echo",
        "run",
        "--runtime",
        "subprocess",
        "--tasks",
        "a,b",
        "--model-url",
        "http://h/v1",
        "--model-id",
        "M",
        "-o",
        out,
    )
    assert _invoke(*args).exit_code == 0
    by_cli = _files(out)
    service = ServiceConfig(engine=ApiEngine(url="http://h/v1", id="M"))
    shutil.rmtree(out / EvalRequest.WORKLOADS_DIR)  # else the API run reuses what the CLI run finished
    with pytest.warns(OutputDirInUseWarning):  # the CLI run's files
        Evaluator().run(
            EvalRequest.for_backend(
                "echo", ["a", "b"], service=service, output_dir=out, runtime=SubprocessRuntimeSpec()
            )
        )
    assert _files(out) == by_cli


def test_the_dry_run_prints_the_plan(tmp_path, cache):
    config = _config(tmp_path)
    result = CliRunner().invoke(cli, ["run", "-C", str(config), "--dry-run"])
    plan = Evaluator().plan(EvalRequest.load(config))
    assert plan.commands() in result.output
    assert f"quark-eval: {plan.overview()}" in result.output
    assert not (tmp_path / "out").exists()


def test_info_ls_and_envs_show_what_the_api_returns(tmp_path, cache):
    ev = Evaluator()
    assert json.loads(_invoke("bfcl", "info", "--json").output) == ev.backend("bfcl").to_dict()
    assert _invoke("bfcl", "info").output == str(ev.backend("bfcl")) + "\n"
    assert [line.split()[0] for line in _invoke("ls").output.splitlines()] == [d.name for d in ev.backends()]
    assert _invoke("envs", "build", "echo").exit_code == 0
    [venv] = ev.environments()
    assert str(venv.path) in _invoke("envs", "list").output
    assert _invoke("envs", "clean", "echo", "--all", "--force").exit_code == 0
    assert ev.environments() == []


@pytest.mark.parametrize("how", ["configured otherwise", "unreadable record"])
def test_a_rerun_that_cannot_resume_is_the_same_error(tmp_path, cache, how):
    config, out = _config(tmp_path), tmp_path / "out"
    assert _invoke("run", "-C", config).exit_code == 0
    record = out / EvalRequest.WORKLOADS_DIR / "first" / "quark_eval_workload.yaml"
    before = (out / QuarkResult.FILE).read_text()
    overrides = {}
    if how == "unreadable record":
        record.write_text("status: [")
        expected = "is not a workload record quark-eval can read"
    else:
        overrides = {"workloads[id=first].tasks": ["x"]}
        expected = '\'first\' finished in .* with another config: tasks: \\["a"\\] → \\["x"\\]'
    kept = record.read_text()
    result = _invoke("run", "-C", config, *(f"-O{path}={value}" for path, value in overrides.items()))
    with pytest.raises(ConfigError, match=expected) as caught, warnings.catch_warnings():
        warnings.simplefilter("ignore", OutputDirInUseWarning)
        Evaluator().run(EvalRequest.load(config, overrides=overrides))
    assert result.exit_code == 1
    assert result.output.endswith(f"Error: {caught.value}\n")
    # Nothing ran: the record and the earlier result are as they were.
    assert record.read_text() == kept and (out / QuarkResult.FILE).read_text() == before


class _Served(BackendAdapter):
    """A backend that needs a served model and only checks that it answers."""

    name = "served"
    layers = frozenset()

    def pins(self, request, wl):
        return {}

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities(creates_containers=False, needs_url=True)

    def build_invocation(self, request, wl, workdir):
        health = request.endpoint_for(wl).url.removesuffix("/v1") + "/health"
        reach = "import sys, urllib.request as u; u.build_opener(u.ProxyHandler({})).open(sys.argv[1])"
        return Invocation(phases=[Phase(argv=[sys.executable, "-c", reach, health])], cwd=workdir)

    def parse_output(self, request, wl, run_dir):
        return BackendRun(backend={"name": self.name}, status="completed")


_PLUGIN = f"{__name__}:_Served"
_needs_docker = pytest.mark.skipif(
    Host.current().name in DockerRuntime.unsupported_hosts,
    reason=f"the docker runtime does not run on {Host.current().name}",
)


@pytest.fixture
def served(tmp_path, cache, docker, monkeypatch):
    """Two servers on the stand-in docker CLI (conftest), each with workloads; the config's path."""
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "no-hf"))
    monkeypatch.setattr(VllmServer, "poll_interval", 0.05)
    path = tmp_path / "served.yaml"
    services = {
        name: {
            "engine": {"type": "vllm", "model": f"/models/{name}", "startup_timeout": 20},
            "runtime": {"kind": "docker", "image": "example/engine:1.0"},
        }
        for name in ("first", "second")
    }
    workloads = [
        {"id": task, "runtime": {"kind": "subprocess"}, "backend": "served", "service": svc, "tasks": [task]}
        for svc, task in (("first", "a"), ("second", "b"), ("first", "c"))
    ]
    path.write_text(yaml.safe_dump({"services": services, "workloads": workloads}))
    return path


def _containers_stopped(docker) -> bool:
    """Every container the stand-in CLI started was removed again: ``rm --force`` killed it and
    dropped its state file, so none is left."""
    started = {call[call.index("--name") + 1] for call in docker.runs()}
    removed = {call[-1] for call in docker.calls() if call[:2] == ["rm", "--force"]}
    left = [f for f in docker.state.glob("quark-eval-*") if not f.name.endswith(".labels")]
    return bool(started) and started <= removed and not left


@_needs_docker
@pytest.mark.filterwarnings("ignore::quark_eval.UnmanagedInterpreterWarning")  # _Served runs in this interpreter
def test_a_server_that_does_not_start_fails_its_workloads_the_same_way(tmp_path, served, docker, monkeypatch):
    monkeypatch.setenv("FAKE_DOCKER_FAIL_SERVICE", "second")

    def runs(result, out):
        return [(run.id, run.status, run.error and run.error.replace(str(out), "<out>")) for run in result.runs]

    by_cli = tmp_path / "cli"
    cli_run = _invoke("run", "-C", served, "--backend-plugin", _PLUGIN, "-O", f"output_dir={by_cli}")
    assert cli_run.exit_code == 3, cli_run.output
    assert "1 of 3 workload(s) failed: b" in cli_run.output
    assert _containers_stopped(docker)

    by_api = tmp_path / "api"
    request = EvalRequest.load(served, overrides={"output_dir": str(by_api)})
    result = Evaluator(plugins=[_PLUGIN]).run(request)  # raises nothing
    assert _containers_stopped(docker)
    assert runs(result, by_api) == runs(QuarkResult.load(by_cli / QuarkResult.FILE), by_cli)
    assert [run.status for run in result.runs] == ["completed", "failed", "completed"]  # the others ran
    assert result.run("b").error.startswith("server 'second'")
    assert "server-second.log" in result.run("b").error
    with pytest.raises(BackendRunError, match="b: server 'second' did not start"):
        result.raise_for_failures()


@_needs_docker
@pytest.mark.filterwarnings("ignore::quark_eval.UnmanagedInterpreterWarning")  # _Served runs in this interpreter
@pytest.mark.parametrize("during", ["a workload", "a server's start"])
def test_ctrl_c_stops_the_servers_the_same_way(tmp_path, served, docker, monkeypatch, during):
    if during == "a workload":  # every server is up

        def interrupted(*args, **kwargs):
            raise KeyboardInterrupt

        monkeypatch.setattr(orchestrator, "_run_phases", interrupted)
    else:  # the second server is launched and not ready yet; the first is up
        wait_ready = ServerRuntime._wait_ready

        def interrupted(self, base):
            if self.name != "second":
                return wait_ready(self, base)
            deadline = time.monotonic() + 10  # its container runs (the stand-in CLI wrote it down)
            while not (docker.state / self.container).exists() and time.monotonic() < deadline:
                time.sleep(0.01)
            raise KeyboardInterrupt

        monkeypatch.setattr(ServerRuntime, "_wait_ready", interrupted)
    cli_run = _invoke("run", "-C", served, "--backend-plugin", _PLUGIN, "-O", f"output_dir={tmp_path / 'cli'}")
    assert cli_run.exit_code == 1
    assert cli_run.output.endswith("Aborted!\n")
    assert _containers_stopped(docker)
    started = len(docker.runs())
    assert started == 2  # both servers were launched

    request = EvalRequest.load(served, overrides={"output_dir": str(tmp_path / "api")})
    with pytest.raises(KeyboardInterrupt):  # a notebook's interrupt button
        Evaluator(plugins=[_PLUGIN]).run(request)
    assert len(docker.runs()) == 2 * started  # the API run started as many servers
    assert _containers_stopped(docker)


@pytest.mark.parametrize(
    ("args", "api"),
    [
        (["nope", "info"], lambda tmp: Evaluator().backend("nope")),
        (
            ["run", "--backend-plugin", "no_such_module:X", "--dry-run"],
            lambda tmp: Evaluator(plugins=["no_such_module:X"]),
        ),
        (
            ["run", "-C", "{config}", "--dry-run", "-O", "services.main.engin.url=x"],
            lambda tmp: EvalRequest.load(tmp / "exp.yaml", overrides={"services.main.engin.url": "x"}),
        ),
        (
            ["echo", "run", "--runtime", "subprocess", "-C", "{config}", "--tasks", "a", "--dry-run"],
            lambda tmp: EvalRequest.for_backend(
                "echo", ["a"], config=tmp / "exp.yaml", runtime=SubprocessRuntimeSpec()
            ),
        ),
    ],
    ids=["unknown backend", "broken plugin", "bad config", "sugar over workloads"],
)
def test_errors_are_the_same_error(tmp_path, args, api):
    config = _config(tmp_path)
    result = _invoke(*(a.format(config=config) for a in args))
    with pytest.raises(QuarkEvalError) as caught:
        api(tmp_path)
    assert result.exit_code == 1
    assert result.output == f"Error: {caught.value}\n"
