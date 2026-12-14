# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Pier backend: the ``pier run`` command line, the checks around it and the parsing of its job files.

No network, no Docker, no model. ``tests/data/pier_oracle_job`` is a real job: the e2e ``pier`` case
(the oracle on Harbor's hello dataset) on the pinned Pier. ``tests/data/pier/jobs/pier`` is written with
Pier's own result model at the pinned commit (``JobResult``) and its lock schema, not by a run: it holds
what a real run rarely shows, a verifier's crash sentinel (reward -1), an agent timeout and token counts.
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pytest

from quark_eval.backend import BackendAdapter
from quark_eval.backends.pier import PierArgs, PierBackend, PierJobResult, PierPins
from quark_eval.config import EvalRequest
from quark_eval.envs import LockedPackage
from quark_eval.errors import PartialResultWarning
from quark_eval.pins import Layer, Pin, PinKind
from quark_eval.registry import BackendRegistry

DATA = Path(__file__).parent / "data" / "pier"
ORACLE_JOB = Path(__file__).parent / "data" / "pier_oracle_job"
URL = "http://172.17.0.1:443/v1"


@pytest.fixture(autouse=True)
def tasks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The local dataset directory every workload runs (``tasks``, as the job fixture's trials name it),
    under the working directory a test runs from; ``tmp_path`` is also where the job fixture is copied."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tasks").mkdir()
    return tmp_path / "tasks"


def _one(wl=None, engine=None, service=None):
    engine = {"type": "api", "url": URL, "id": "MiniMax-M3.1-Flash-mxfp4", **(engine or {})}
    workload = {
        "runtime": {"kind": "subprocess"},
        "backend": "pier",
        "service": "m",
        "tasks": ["./tasks"],
        **(wl or {}),
    }
    request = EvalRequest.model_validate({"services": {"m": service or {"engine": engine}}, "workloads": [workload]})
    return request, request.workloads[0]


def _argv(wl=None, engine=None, tmp_path=Path("/w")):
    request, workload = _one(wl, engine)
    return PierBackend().build_invocation(request, workload, tmp_path)


def _check(wl=None, engine=None, service=None):
    request, workload = _one(wl, engine, service)
    PierBackend().check(workload, request.service_for(workload))


def test_registered_and_needs_url():
    assert "pier" in BackendRegistry().available()
    backend = PierBackend()
    assert isinstance(backend, BackendAdapter)
    assert backend.capabilities().needs_url is True
    assert backend.native_env().lock.name == "pier"


def test_windows_is_declared_unsupported_with_the_reason():
    assert "Linux containers" in PierBackend.unsupported_hosts["Windows"]


def test_command_line_owns_endpoint_key_model_and_dataset(tmp_path, tasks):
    inv = _argv(engine={"api_key": "sekret"}, tmp_path=tmp_path)
    (phase,) = inv.phases
    argv = phase.argv
    assert argv[1:5] == ["-m", "pier.cli.main", "run", "--path"] and argv[5] == str(tasks)
    assert argv[argv.index("--agent") + 1] == "mini-swe-agent"
    assert argv[argv.index("--model") + 1] == "openai/MiniMax-M3.1-Flash-mxfp4"
    assert f"OPENAI_BASE_URL={URL}" in argv
    assert argv[argv.index("--jobs-dir") + 1] == "jobs" and argv[argv.index("--job-name") + 1] == "pier"
    assert phase.takes_extra_args and inv.cwd == tmp_path
    # The key is in the environment; the command line holds only Pier's template for it.
    assert inv.env == {"OPENAI_API_KEY": "sekret"}
    assert "OPENAI_API_KEY=${OPENAI_API_KEY}" in argv and "sekret" not in " ".join(argv)


@pytest.mark.parametrize("route", ["", "/", "/chat/completions", "/completions"])
def test_the_agent_is_given_the_v1_root_whatever_route_the_url_names(route):
    argv = _argv(engine={"url": "http://172.17.0.1:443/v1" + route}).phases[0].argv
    assert f"OPENAI_BASE_URL={URL}" in argv


def test_key_defaults_to_empty_and_unset_args_add_nothing():
    inv = _argv()
    assert inv.env == {"OPENAI_API_KEY": "EMPTY"}
    argv = inv.phases[0].argv
    assert "--n-attempts" not in argv and "--n-concurrent" not in argv and "--no-delete" not in argv
    assert "--agent-env" in argv and "--env" not in argv


def test_args_become_pier_options():
    wl = {
        "args": {
            "n-attempts": 1,
            "n-concurrent": 32,
            "max-retries": 2,
            "agent-setup-timeout-multiplier": 5,
            "agent-kwarg": ["version=2.4.6", "reasoning_effort=high"],
            "agent-env": ["MSWEA_COST_TRACKING=ignore_errors"],
            "exclude-task-name": ["a", "b"],
            "force-build": True,
            "delete": False,
            "env": "docker",
            "quiet": True,
            "n-tasks": 2,
            "sample-seed": 0,
        }
    }
    argv = _argv(wl).phases[0].argv
    assert argv[argv.index("--n-concurrent") + 1] == "32"
    assert argv[argv.index("--agent-setup-timeout-multiplier") + 1] == "5.0"
    assert argv[argv.index("--env") + 1] == "docker"
    pairs = [
        (argv[i], argv[i + 1]) for i in range(len(argv) - 1) if argv[i] in ("--agent-kwarg", "--exclude-task-name")
    ]
    assert pairs == [
        ("--agent-kwarg", "version=2.4.6"),
        ("--agent-kwarg", "reasoning_effort=high"),
        ("--exclude-task-name", "a"),
        ("--exclude-task-name", "b"),
    ]
    assert argv.count("--agent-env") == 3 and "MSWEA_COST_TRACKING=ignore_errors" in argv
    assert "--force-build" in argv and "--quiet" in argv and "--no-delete" in argv and "--delete" not in argv
    assert argv[argv.index("--sample-seed") + 1] == "0"


def test_the_oracle_has_no_model_endpoint_or_key(tmp_path):
    # The oracle applies the reference solutions: no ServedEndpoint is read, so a service that does
    # not name a model (and one the containers cannot reach) is fine.
    inv = _argv({"args": {"agent": "oracle", "n-tasks": 1}}, engine={"id": None, "url": "http://127.0.0.1:8000/v1"})
    argv = inv.phases[0].argv
    assert argv[argv.index("--agent") + 1] == "oracle" and "--n-tasks" in argv
    assert "--model" not in argv and "--agent-env" not in argv
    assert not any("OPENAI" in part for part in argv)
    assert inv.env == {}


def test_the_oracle_is_checked_without_the_services_reachability():
    _check({"args": {"agent": "oracle"}}, engine={"url": "http://127.0.0.1:8000/v1"})
    request, workload = _one({"args": {"agent": "oracle"}})
    PierBackend().check(workload, None)


def test_the_oracle_refuses_agent_kwargs_it_would_ignore():
    # Pier's OracleAgent drops its kwargs, so version=... would pin nothing; agent-env reaches the solution.
    with pytest.raises(ValueError, match="the oracle runs no agent and Pier ignores it"):
        _check({"args": {"agent": "oracle", "agent-kwarg": ["version=2.4.6"]}})
    argv = _argv({"args": {"agent": "oracle", "agent-env": ["A=b"]}}).phases[0].argv
    assert argv[argv.index("--agent-env") + 1] == "A=b"


def test_mini_swe_agent_can_be_named():
    argv = _argv({"args": {"agent": "mini-swe-agent"}}).phases[0].argv
    assert argv.count("--agent") == 1 and argv[argv.index("--agent") + 1] == "mini-swe-agent"


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("config", "job.yaml"),
        ("path", "/x"),
        ("agent", "codex"),
        ("agent-import-path", "a:b"),
        ("model", "gpt"),
        ("jobs-dir", "/x"),
        ("job-name", "x"),
        ("env-file", ".env"),
        ("disable-verification", True),
        ("ae", ["A=b"]),
        ("no-delete", True),
    ],
)
def test_refused_options(key, value):
    with pytest.raises(ValueError, match=key):
        _check({"args": {key: value}})


def test_yes_is_refused_because_tasks_could_read_the_host_environment():
    with pytest.raises(ValueError, match="auto-confirms tasks that read variables from the host.*keys included"):
        _check({"args": {"yes": True}})
    with pytest.raises(ValueError, match="extra_args '--yes' sets --yes, which is not allowed"):
        _check({"extra_args": ["--yes"]})
    with pytest.raises(ValueError, match="extra_args '-y' sets --yes"):
        _check({"extra_args": ["-y"]})


def test_delete_true_is_refused_not_silently_dropped():
    with pytest.raises(ValueError, match="args.delete: true is Pier's default and would add nothing"):
        _check({"args": {"delete": True}})
    _check({"args": {"delete": False}})


def test_unknown_and_mistyped_args():
    with pytest.raises(ValueError, match="n_attempts.*did you mean 'n-attempts'"):
        _check({"args": {"n_attempts": 1}})
    with pytest.raises(ValueError, match="n-concurrent"):
        _check({"args": {"n-concurrent": "many"}})


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        (["--n-concurrent", "8"], "set it as args.n-concurrent"),
        (["-n", "8"], "set it as args.n-concurrent"),
        (["-k3"], "set it as args.n-attempts"),
        (["--ae", "A=b"], "alias of --agent-env"),
        (["--no-delete"], "negative form of --delete"),
        (["-m", "x"], "services.<name>.engine.id"),
        (["--model=x"], "services.<name>.engine.id"),
        (["-a", "oracle"], "set it as args.agent"),
    ],
)
def test_extra_args_cannot_set_owned_options(extra, message):
    with pytest.raises(ValueError, match=message):
        _check({"extra_args": extra})


def test_extra_args_prefix_is_not_an_abbreviation_and_unknown_flag_passes():
    # click has no prefix matching: --n-conc is not --n-concurrent, so it is Pier's to reject.
    _check({"extra_args": ["--n-conc", "8", "--some-new-flag"]})


@pytest.mark.parametrize(
    ("item", "message"),
    [
        ("OPENAI_BASE_URL=http://x", "endpoint or key"),
        ("OPENAI_API_KEY=k", "endpoint or key"),
        ("MSWEA_API_KEY=k", "endpoint or key"),
        ("ANTHROPIC_BASE_URL=http://x", "endpoint or key"),
        ("noequals", "not KEY=VALUE"),
        ("=v", "not KEY=VALUE"),
    ],
)
def test_agent_env_cannot_set_the_endpoint(item, message):
    with pytest.raises(ValueError, match=message):
        _check({"args": {"agent-env": [item]}})


def test_agent_kwargs_cannot_set_the_model():
    with pytest.raises(ValueError, match="config_file"):
        _check({"args": {"agent-kwarg": ["config_file=/x.yaml"]}})
    with pytest.raises(ValueError, match="model_name"):
        _check({"args": {"agent-kwarg": ["config_yaml=model:\n  model_name: gpt\n"]}})
    with pytest.raises(ValueError, match="api_base"):
        _check({"args": {"agent-kwarg": ["config_yaml=model:\n  model_kwargs:\n    api_base: http://x\n"]}})
    with pytest.raises(ValueError, match="api_key"):
        _check({"args": {"agent-kwarg": ["config_yaml=- api_key: x\n"]}})
    # Sampling and step limits are the user's; unparsable YAML is mini-swe-agent's to reject.
    _check(
        {
            "args": {
                "agent-kwarg": [
                    "config_yaml=agent:\n  step_limit: 500\nmodel:\n  model_kwargs:\n    temperature: 1.0\n"
                ]
            }
        }
    )
    _check({"args": {"agent-kwarg": ["config_yaml=: : :\n  - ["]}})
    assert PierArgs.owned_config_keys("a: [{b: {api_base: x}}, {model_name: y}]") == {"api_base", "model_name"}


def test_only_docker_can_run_the_tasks():
    with pytest.raises(ValueError, match="docker"):
        _check({"args": {"env": "modal"}})
    _check({"args": {"env": "docker"}})


def test_tasks_is_one_local_dataset_directory(tasks):
    with pytest.raises(ValueError, match="has no tasks"):
        _check({"tasks": []})
    with pytest.raises(ValueError, match="tasks must be one local dataset directory, got 2"):
        _check({"tasks": ["./tasks", str(tasks)]})
    # Pier cannot download a dataset: a registry name, or a directory that is not there, is refused as such.
    for missing in ("terminal-bench/terminal-bench-2-1", "nowhere", "/nowhere/tasks"):
        with pytest.raises(ValueError, match=r"Pier cannot download\s+datasets"):
            _check({"tasks": [missing]})
    (tasks / "a-file").write_text("")
    with pytest.raises(ValueError, match="not an existing dataset directory"):
        _check({"tasks": [str(tasks / "a-file")]})
    _check({"tasks": [str(tasks)]})  # absolute, or relative to the working directory as in the other cases


@pytest.mark.parametrize("url", ["http://127.0.0.1:443/v1", "http://localhost:80/v1", "http://0.0.0.0:443/v1"])
def test_loopback_is_refused(url):
    with pytest.raises(ValueError, match="loopback"):
        _check(engine={"url": url})


@pytest.mark.parametrize("url", ["http://172.17.0.1:18123/v1", "http://172.17.0.1:8000/v1"])
def test_proxy_ports_only(url):
    with pytest.raises(ValueError, match="ports 80 and 443"):
        _check(engine={"url": url})


@pytest.mark.parametrize("url", ["http://172.17.0.1/v1", "https://172.17.0.1/v1", "http://172.17.0.1:80/v1"])
def test_default_and_proxy_ports_pass(url):
    _check(engine={"url": url})


def test_a_server_quark_eval_launches_is_refused_and_the_reason_is_said():
    launched = {
        "engine": {"type": "vllm", "model": "/models/Qwen3-8B", "served_model_name": "Qwen3-8B"},
        "runtime": {"kind": "docker", "image": "rocm/vllm:latest"},
    }
    with pytest.raises(ValueError, match=r"not supported.*ports 80 and 443.*docker0.*engine\.type: api"):
        _check(service=launched)


def test_a_service_with_no_url_is_left_to_the_cores_served_endpoint_check():
    _check(service={"engine": {"type": "pytorch", "model": "/m"}})


def test_build_needs_a_served_model_name():
    request, wl = _one(engine={"id": None})
    with pytest.raises(ValueError, match="served model name"):
        PierBackend().build_invocation(request, wl, Path("/w"))


def test_build_checks_the_endpoint_it_was_given():
    request, wl = _one(engine={"url": "http://172.17.0.1:8000/v1"})
    with pytest.raises(ValueError, match="ports 80 and 443"):
        PierBackend().build_invocation(request, wl, Path("/w"))


def test_build_without_a_served_endpoint_is_refused():
    request = EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "pytorch", "model": "/m"}}},
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "pier", "tasks": ["./tasks"]}],
        }
    )
    with pytest.raises(ValueError, match="engine.type: api"):
        PierBackend().build_invocation(request, request.workloads[0], Path("/w"))


def _job(tmp_path, with_lock=True):
    shutil.copytree(DATA / "jobs", tmp_path / "jobs")
    if not with_lock:
        (tmp_path / "jobs" / "pier" / "lock.json").unlink()
    return tmp_path


def test_parse_reports_pier_aggregate_unchanged(tmp_path):
    run_dir = _job(tmp_path)
    request, wl = _one()
    with pytest.warns(PartialResultWarning, match=r"1 trial\(s\) have a negative reward.*anko-typed-variable-bindings"):
        run = PierBackend().parse_output(request, wl, run_dir)
    assert run.status == "completed" and run.backend == {"name": "pier", "version": "0.3.1+gb26211e"}
    (task,) = run.results
    assert task.task == "./tasks"
    # Pier's own mean: (1 + 0 - 1 + 0) / 4 trials; the -1 is the verifier's crash sentinel and is not re-scored.
    assert {m.name: m.value for m in task.metrics} == {"reward": 0.25, "f2p": 0.3, "p2p": 0.8, "partial": 0.55}
    assert task.n_samples == {"original": 4, "effective": 4}
    ext = run.extensions["pier"]
    assert ext["leaderboard_comparable"] is False and "reproduction" in ext["comparable_note"]
    assert ext["agent"] == "mini-swe-agent" and "pier_version" not in ext  # backend.version holds it
    assert ext["negative_reward_trials"] == ["anko-typed-variable-bindings__ccccccc"]
    assert ext["stats"]["n_errored_trials"] == 1
    assert ext["dataset"]["counts"] == {"pass": 1, "fail": 2, "timeout": 1, "model_error": 0, "not_scorable": 0}
    (evals,) = ext["evals"].values()
    assert evals["exception_stats"] == {"AgentTimeoutError": ["bandit-structured-nosec-directives__ddddddd"]}
    # The core records env_spec and the pins; the backend reports what the job observed of them.
    assert run.provenance == {}
    benchmark = run.observed_pins[Layer.BENCHMARK]
    assert benchmark.kind is PinKind.DIGEST
    assert [t["name"] for t in benchmark.detail["tasks"]] == [
        "datacurve/abs-module-cache-flags",
        "datacurve/abs-stepped-slices",
    ]
    assert run.observed_pins[Layer.AGENT].kind is PinKind.UNPINNED
    assert run.raw_backend_output_ref == str(run_dir / "jobs" / "pier" / "result.json")


def test_parse_output_reads_a_real_pier_job(tmp_path):
    """The job of the e2e ``pier`` case, as the pinned Pier wrote it; this checkout's, the output
    directory's and the venv's paths are written as ``/repo``, ``/out`` and ``/cache``."""
    dataset = tmp_path / "harbor_dataset"
    (dataset / "hello").mkdir(parents=True)
    (dataset / "hello" / "task.toml").write_text("")
    request, wl = _one({"tasks": [str(dataset)], "args": {"agent": "oracle", "n-concurrent": 1}})
    shutil.copytree(ORACLE_JOB, tmp_path / "jobs" / "pier")
    run = PierBackend().parse_output(request, wl, tmp_path)
    assert run.status == "completed", run.error
    (task,) = run.results
    assert [(m.name, m.value) for m in task.metrics] == [("mean", 1.0)]
    assert task.n_samples == {"original": 1, "effective": 1}
    ext = run.extensions["pier"]
    assert ext["agent"] == "oracle" and ext["negative_reward_trials"] == []
    assert ext["dataset"]["counts"]["pass"] == 1
    # A pip-installed commit leaves the job's lock without git_commit_hash: the commit comes from the pin.
    assert json.loads((ORACLE_JOB / "lock.json").read_text())["pier"] == {"version": "0.3.1"}
    assert run.backend == {"name": "pier", "version": "0.3.1+gb26211e"}
    digest = "sha256:2e93cef10d6def3517053f86d5f88ece0a3bd9af0f872b00f9516791152b087f"
    benchmark = run.observed_pins[Layer.BENCHMARK]
    assert benchmark == Pin.combined(PinKind.DIGEST, {"hello": digest}, tasks=benchmark.detail["tasks"])
    assert Layer.AGENT not in run.observed_pins  # the oracle runs in Pier's own process, pinned by its lock


def test_parse_without_lock_still_scores_and_the_version_comes_from_the_pin(tmp_path):
    request, wl = _one()
    with pytest.warns(PartialResultWarning):  # the fixture's crashed verifier
        run = PierBackend().parse_output(request, wl, _job(tmp_path, with_lock=False))
    assert run.status == "completed"
    assert run.observed_pins[Layer.BENCHMARK] == Pin.recorded(PierPins.NO_DIGEST, tasks=[])
    # No lock.json: the pin in the backend's uv.lock names the same commit.
    assert re.fullmatch(r"\d+\.\d+\.\d+\+gb26211e", run.backend["version"])


@pytest.mark.parametrize(
    ("args", "agent"),
    [
        ({"agent-kwarg": ["version=2.4.6"]}, Pin.unpinned(PierPins.INSTALLED, version_requested="2.4.6")),
        ({}, Pin.unpinned(PierPins.INSTALLED, version_requested=None)),
        # The oracle runs in Pier's own process: the backend's lock, named as Harbor names its in-lock agents.
        (
            {"agent": "oracle"},
            Pin.lock("abc123", agent="oracle", package="datacurve-pier", version=PierJobResult.version({})),
        ),
    ],
)
def test_the_declared_pins_follow_the_agent(args, agent):
    _, wl = _one({"args": args})
    assert PierPins(PierArgs.parse(wl), "abc123").declared() == {
        Layer.BENCHMARK: Pin.digest(),
        Layer.AGENT: agent,
        Layer.IMAGES: Pin.unpinned(PierPins.IMAGES),
    }
    assert PierBackend.layers == frozenset({Layer.BENCHMARK, Layer.AGENT, Layer.IMAGES})


def test_version_prefers_the_job_lock_and_degrades_without_a_commit():
    assert PierJobResult.version({"version": "9.9.9", "git_commit_hash": "abcdef0123456789"}) == "9.9.9+gabcdef0"
    assert PierJobResult.version({}).endswith("+gb26211e")


def test_version_without_a_commit_is_the_bare_version(monkeypatch):
    monkeypatch.setattr(LockedPackage, "find", lambda lock, name: None)
    assert PierJobResult.version({"version": "9.9.9"}) == "9.9.9"
    assert PierJobResult.version({}) is None
    assert PierJobResult.build({"version": "9.9.9"}) == ("9.9.9", "")


def test_parse_missing_or_broken_result_fails_with_the_path(tmp_path):
    request, wl = _one()
    run = PierBackend().parse_output(request, wl, tmp_path)
    assert run.status == "failed" and str(tmp_path / "jobs" / "pier" / "result.json") in run.error
    (tmp_path / "jobs" / "pier").mkdir(parents=True)
    (tmp_path / "jobs" / "pier" / "result.json").write_text("{not json")
    run = PierBackend().parse_output(request, wl, tmp_path)
    assert run.status == "failed" and "unreadable pier job" in run.error


def test_parse_unfinished_job_fails(tmp_path):
    run_dir = _job(tmp_path)
    path = run_dir / "jobs" / "pier" / "result.json"
    job = json.loads(path.read_text())
    job["finished_at"] = None
    path.write_text(json.dumps(job))
    request, wl = _one()
    run = PierBackend().parse_output(request, wl, run_dir)
    assert run.status == "failed" and "the job did not finish" in run.error


def test_parse_job_without_metrics_fails(tmp_path):
    run_dir = _job(tmp_path)
    path = run_dir / "jobs" / "pier" / "result.json"
    job = json.loads(path.read_text())
    job["stats"]["evals"] = {}
    path.write_text(json.dumps(job))
    request, wl = _one()
    run = PierBackend().parse_output(request, wl, run_dir)
    assert run.status == "failed" and "no metrics" in run.error


def test_parse_job_without_trials_of_the_dataset_fails(tmp_path):
    run_dir = _job(tmp_path)
    (run_dir / "other").mkdir()
    request, wl = _one({"tasks": [str(run_dir / "other")]})
    run = PierBackend().parse_output(request, wl, run_dir)
    assert run.status == "failed" and "no trials of dataset 'other'" in run.error


def test_pier_refuses_to_run_in_a_container_of_its_own(tmp_path, monkeypatch):
    # Like Harbor: Pier starts its trial containers on the host's daemon through docker compose,
    # which a backend's own container does not reach.
    from quark_eval.errors import UnsupportedError
    from quark_eval.orchestrator import RunOrchestrator

    monkeypatch.setattr(PierBackend, "unsupported_hosts", {})  # the runtime's refusal, on Windows too
    request = EvalRequest.model_validate(
        {
            "output_dir": str(tmp_path / "out"),
            "workloads": [
                {"id": "w", "backend": "pier", "tasks": [str(tmp_path)], "runtime": {"kind": "docker", "image": "i"}}
            ],
        }
    )
    with pytest.raises(UnsupportedError, match=r"backend 'pier' cannot run in runtime.kind 'docker': Pier starts"):
        RunOrchestrator().plan(request)
    assert PierBackend().describe()["unsupported_runtimes"] == PierBackend.unsupported_runtimes
