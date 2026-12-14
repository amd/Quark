# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Harbor backend: generated job config, argument ownership, and result parsing.

No Docker, no model, no network. The result fixtures follow Harbor 0.25.0: the job
``result.json`` holds only ``stats`` (trial results are written per trial, as
``<job_dir>/<trial_name>/result.json``); ``tests/data/harbor_oracle_job`` is a real job's output.
The tests that import ``harbor`` skip without it, unless ``QUARK_EVAL_REQUIRE_HARBOR=1``: run
them in Harbor's own venv that way. In CI, the upstream job checks ``HarborArgs`` against the
pinned Harbor's parser and models, then runs this file in Harbor's venv with the variable set, so a
missing Harbor fails there; the e2e cases run the generated job.yaml with Harbor. Harbor
does not run on Windows: quark-eval refuses it there (tests/test_harbor_hosts.py checks that), so
these tests skip there.
"""

from __future__ import annotations

import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

import quark_eval.backends.harbor as harbor_backend
from quark_eval.backend import Phase
from quark_eval.backends.harbor import (
    HarborArgs,
    HarborBackend,
    HarborDataset,
    HarborJob,
    HarborPins,
    LeaderboardPolicy,
    _Section,
)
from quark_eval.config import EvalRequest
from quark_eval.endpoint import DockerBridgeNetwork, HostNetwork, ServedEndpoint
from quark_eval.errors import PartialResultWarning, UnsupportedError, UnvalidatedDatasetWarning
from quark_eval.host import Host
from quark_eval.pins import Layer, Pin, PinKind
from quark_eval.registry import BackendRegistry

pytestmark = pytest.mark.skipif(
    Host.current().name in HarborBackend.unsupported_hosts,
    reason=f"Harbor does not run on {Host.current().name}",
)

TB = "terminal-bench/terminal-bench-2-1"
SOURCE = "terminal-bench-2-1"
MODEL_INFO = {
    "max_input_tokens": 32768,
    "max_output_tokens": 32768,
    "input_cost_per_token": 0.0,
    "output_cost_per_token": 0.0,
}
TERMINUS = {"name": "terminus-2", "kwargs": {"model_info": MODEL_INFO}}
MINI_AGENT = {"name": "mini-swe-agent", "kwargs": {"version": "2.4.6"}}
MODEL_INFO_KWARGS = {"model_info": MODEL_INFO}
ORACLE_JOB = Path(__file__).parent / "data" / "harbor_oracle_job"


def _import_harbor(name):
    """Import a Harbor module, or skip without Harbor (fail with QUARK_EVAL_REQUIRE_HARBOR=1)."""
    if os.environ.get("QUARK_EVAL_REQUIRE_HARBOR") == "1":
        return importlib.import_module(name)
    return pytest.importorskip(name)


def _one(service, wl):
    workload = {"runtime": {"kind": "subprocess"}, "backend": "harbor", "service": "m", **wl}
    if service["engine"].get("source", "hosted_vllm") == "hosted_vllm" and "agents" not in wl.get("args", {}):
        # hosted_vllm with terminus-2 requires a full model_info (a launched vLLM server is hosted_vllm too).
        workload["args"] = {**wl.get("args", {}), "agents": [TERMINUS]}
    request = EvalRequest.model_validate({"services": {"m": service}, "workloads": [workload]})
    return request, request.workloads[0]


def _svc(**engine):
    """An ``engine.type: api`` service: a vLLM server someone else runs, which the service says
    (``source: hosted_vllm``), as the examples do."""
    return {
        "engine": {
            "type": "api",
            "url": "http://h:8000/v1/chat/completions",
            "id": "Qwen3-8B",
            "source": "hosted_vllm",
            **engine,
        }
    }


def _launched(**engine):
    """A vLLM server quark-eval launches in a container (runtime.kind: docker)."""
    return {
        "engine": {"type": "vllm", "model": "/models/Qwen3-8B", "served_model_name": "Qwen3-8B", **engine},
        "runtime": {"kind": "docker", "image": "rocm/vllm:latest"},
    }


def _inv(request, wl, tmp_path):
    return HarborBackend().build_invocation(request, wl, tmp_path)


def _job(phase: Phase) -> dict:
    ((path, text),) = [(p, t) for p, t in phase.generated_files.items() if p.name == "job.yaml"]
    assert phase.argv[phase.argv.index("--config") + 1] == str(path)
    return yaml.safe_load(text)


def test_registered_and_needs_url():
    assert "harbor" in BackendRegistry().available()
    backend = HarborBackend()
    assert backend.capabilities().needs_url is True
    assert backend.args_model is HarborArgs
    assert backend.describe()["pinned"].startswith("harbor ")
    assert backend.lock == Path(harbor_backend.__file__).parent
    assert (backend.lock / "pyproject.toml").is_file()
    assert (backend.lock / "uv.lock").is_file()
    # The managed venv built from that lock (nothing is built here), not an interpreter of the user's own.
    assert backend.native_env().managed_venv is not None


def test_the_kind_of_a_task_does_not_depend_on_the_working_directory(tmp_path, monkeypatch):
    (tmp_path / "datasets" / "mine").mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    for cwd in (tmp_path, elsewhere):
        monkeypatch.chdir(cwd)
        assert [
            HarborDataset(task).is_local for task in ("datasets/mine", "./datasets/mine", "../x", ".", "/abs", "~/x")
        ] == [
            False,
            True,
            True,
            True,
            True,
            True,
        ]
        assert HarborDataset("terminal-bench/terminal-bench-2-1@v2.1.0").is_local is False


def test_download_then_one_run(tmp_path):
    request, wl = _one(_svc(), {"tasks": [TB]})
    inv = _inv(request, wl, tmp_path)
    assert inv.services == []
    assert inv.cwd == tmp_path
    download, run = inv.phases
    main = "from harbor.cli.main import app; app()"
    python = str(HarborBackend().native_env().python)  # the managed venv's
    assert download.argv == [python, "-c", main, "download", TB, "--output-dir", "datasets"]
    # The dataset and its filters are in job.yaml, not on the argv; all of it in the workload's workdir.
    assert run.argv == [python, "-c", main, "run", "--config", str((tmp_path / "job.yaml").absolute())]
    assert _job(run)["datasets"] == [{"path": str((tmp_path / "datasets" / SOURCE).absolute())}]
    assert download.generated_files == {}


def test_generated_job_config(tmp_path):
    request, wl = _one(
        _svc(),
        {
            "tasks": [TB],
            "args": {
                "n_attempts": 5,
                "n_concurrent_trials": 8,
                "agents": [TERMINUS],
                "environment": {"type": "docker", "delete": True},
                "task_names": ["fix-*", "git-*"],
                "n_tasks": 3,
                "retry": {"max_retries": 2},
            },
        },
    )
    run = _inv(request, wl, tmp_path).phases[1]
    job = _job(run)
    assert job["job_name"] == wl.name == "harbor"
    assert job["jobs_dir"] == "jobs"
    assert job["n_attempts"] == 5 and job["n_concurrent_trials"] == 8
    assert job["agents"] == [
        {
            "name": "terminus-2",
            "model_name": "hosted_vllm/Qwen3-8B",
            "kwargs": {
                "model_info": MODEL_INFO,
                "api_base": "http://h:8000/v1",
            },
        }
    ]
    assert job["datasets"] == [
        {"path": str((tmp_path / "datasets" / SOURCE).absolute()), "n_tasks": 3, "task_names": ["fix-*", "git-*"]}
    ]
    assert run.argv[-2] == "--config"
    assert run.takes_extra_args is True
    assert job["environment"] == {"type": "docker", "delete": True}
    assert job["retry"] == {"max_retries": 2}
    assert "tasks" not in job


def test_terminus_2_collects_rollout_details_only_when_asked(tmp_path):
    # Harbor's default is false, and the option adds token ids and logprobs to the model requests.
    def kwargs(agent):
        request, wl = _one(_svc(), {"tasks": [TB], "args": {"agents": [agent]}})
        return _job(_inv(request, wl, tmp_path).phases[1])["agents"][0]["kwargs"]

    assert "collect_rollout_details" not in kwargs(TERMINUS)
    for asked in (True, False):
        agent = {"name": "terminus-2", "kwargs": {"model_info": MODEL_INFO, "collect_rollout_details": asked}}
        assert kwargs(agent)["collect_rollout_details"] is asked
    assert "collect_rollout_details" not in kwargs({"name": "oracle"})


def test_viewer_command():
    jobs = Path("/runs/x/harbor") / SOURCE / "jobs"
    assert HarborBackend.viewer_command(jobs) == f"harbor view {jobs} --jobs -p 8080 --host 127.0.0.1"


def test_defaults_to_terminus_2_and_source_overrides_provider(tmp_path):
    # Only hosted_vllm names and model_info are checked; other providers pass through.
    request, wl = _one(_svc(source="openai", id="Qwen/Qwen3-8B"), {"tasks": [TB]})
    (agent,) = _job(_inv(request, wl, tmp_path).phases[1])["agents"]
    assert agent == {
        "name": "terminus-2",
        "model_name": "openai/Qwen/Qwen3-8B",
        "kwargs": {"api_base": "http://h:8000/v1"},
    }


def test_api_key_only_in_env(tmp_path):
    request, wl = _one(_svc(api_key="sk-secret"), {"tasks": [TB]})
    inv = _inv(request, wl, tmp_path)
    download, run = inv.phases
    assert run.env == {"HOSTED_VLLM_API_KEY": "sk-secret"}
    assert download.env == {}
    assert all("sk-secret" not in " ".join(p.argv) for p in inv.phases)
    assert "sk-secret" not in next(iter(run.generated_files.values()))

    request, wl = _one(_svc(api_key="sk-o", source="openai"), {"tasks": [TB]})
    assert _inv(request, wl, tmp_path).phases[1].env == {"OPENAI_API_KEY": "sk-o"}
    request, wl = _one(_svc(), {"tasks": [TB]})
    assert _inv(request, wl, tmp_path).phases[1].env == {}


def test_api_key_is_a_harbor_env_reference_for_installed_agents(tmp_path):
    agent = MINI_AGENT
    request, wl = _one(_svc(api_key="sk-secret"), {"tasks": [TB], "args": {"agents": [agent]}})
    run = _inv(request, wl, tmp_path).phases[1]
    assert run.env == {"HOSTED_VLLM_API_KEY": "sk-secret"}
    assert "sk-secret" not in next(iter(run.generated_files.values()))
    env = _job(run)["agents"][0]["env"]
    for key in ("HOSTED_VLLM_API_KEY", "OPENAI_API_KEY", "MSWEA_API_KEY"):
        assert env[key] == "${HOSTED_VLLM_API_KEY}"


def test_dry_run_prints_no_api_key(tmp_path):
    from quark_eval.orchestrator import RunOrchestrator

    agent = MINI_AGENT
    request, wl = _one(_svc(api_key="sk-secret"), {"tasks": [TB], "args": {"agents": [agent]}})
    request.output_dir = str(tmp_path)
    out = RunOrchestrator().plan(request).commands()  # a dry run prints this and runs nothing
    assert "${HOSTED_VLLM_API_KEY}" in out and "sk-secret" not in out
    assert not (request.workdir_for(wl) / "job.yaml").exists()  # dry-run writes no native config


def test_bundled_config_loads_and_builds(tmp_path):
    request = EvalRequest.load(str(Path(__file__).resolve().parents[1] / "examples/harbor_terminal_bench_2_1.yaml"))
    (wl,) = request.workloads
    svc = request.service_for(wl)
    assert svc.engine.type == "api" and svc.url
    job = _job(_inv(request, wl, tmp_path).phases[-1])
    assert job["agents"][0]["model_name"] == f"hosted_vllm/{svc.id}"
    # Terminus-2 runs on the host: its 127.0.0.1 URL needs no overlay, and none is added.
    assert "extra_docker_compose" not in (job.get("environment") or {})


def test_local_dataset_path_skips_download(tmp_path):
    local = tmp_path / "my-tasks"
    request, wl = _one(_svc(), {"tasks": [str(local)]})
    (run,) = _inv(request, wl, tmp_path).phases
    assert _job(run)["datasets"] == [{"path": str(local)}]


def test_registry_ref_is_downloaded_as_given(tmp_path):
    request, wl = _one(_svc(), {"tasks": ["terminal-bench@2.0"]})
    download, run = _inv(request, wl, tmp_path).phases
    assert download.argv[4] == "terminal-bench@2.0"
    assert _job(run)["datasets"][0]["path"] == str((tmp_path / "datasets/terminal-bench").absolute())


def test_two_tasks_run_as_one_job(tmp_path):
    local = tmp_path / "mine"
    request, wl = _one(_svc(), {"tasks": [TB, str(local)], "args": {"agents": [TERMINUS], "n_tasks": 2}})
    download, run = _inv(request, wl, tmp_path).phases
    assert download.argv[4] == TB
    assert _job(run)["datasets"] == [
        {"path": str((tmp_path / "datasets" / SOURCE).absolute()), "n_tasks": 2},
        {"path": str(local), "n_tasks": 2},
    ]


def test_tasks_with_the_same_harbor_dataset_name_are_rejected(tmp_path):
    (tmp_path / SOURCE).mkdir()
    request, wl = _one(_svc(), {"tasks": [TB, str(tmp_path / SOURCE)]})
    with pytest.raises(ValueError, match="share the Harbor dataset name"):
        _check(wl)


def _check(wl, svc=None):
    HarborBackend().check(wl, svc)


def test_a_dataset_directory_is_told_from_a_registry_name_by_its_shape(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "datasets" / "mine").mkdir(parents=True)
    request, wl = _one(_svc(), {"tasks": ["./datasets/mine"]})
    (run,) = _inv(request, wl, tmp_path / "wd").phases
    assert _job(run)["datasets"] == [{"path": str(tmp_path / "datasets" / "mine")}]
    # Without ./ it is a registry name, though a directory of that name exists here: asked to say which.
    request, wl = _one(_svc(), {"tasks": ["datasets/mine"]})
    with pytest.raises(
        ValueError, match=r"registry name, and a directory of that name exists here.*write \./datasets/mine"
    ):
        _check(wl)
    for task in ("two words", "a/b/c"):
        request, wl = _one(_svc(), {"tasks": [task]})
        with pytest.raises(ValueError, match="neither a dataset directory .* nor a Harbor registry name"):
            _check(wl)
    for task in ("./missing", "../missing", str(tmp_path / "missing"), "~/quark-eval-no-such-dataset"):
        request, wl = _one(_svc(), {"tasks": [task]})
        with pytest.raises(ValueError, match="names a dataset directory that does not exist"):
            _check(wl)
    for task in (TB, "terminal-bench/terminal-bench@4.0.0", "hello-world", "org/name@v1.2"):
        _check(_one(_svc(), {"tasks": [task]})[1])


@pytest.mark.parametrize(
    ("args", "reason"),
    [
        ({"job_name": "x"}, "one job per workload"),
        ({"jobs_dir": "x"}, "output_dir"),
        ({"datasets": [{"name": TB}]}, "workload's tasks"),
        ({"tasks": [{"name": "harbor/hello-world"}]}, "workload's tasks"),
        ({"dry-run": True}, "--dry-run"),
        ({"agents": [{"name": "terminus-2", "model_name": "openai/x"}]}, "services.<name>.engine.id"),
        ({"agents": [{"name": "terminus-2", "import_path": "m:A"}]}, "import path"),
        ({"agents": [{"name": "terminus-2", "kwargs": {"api_base": "http://x/v1"}}]}, "workload's service"),
        ({"agents": [{**MINI_AGENT, "env": {"HOSTED_VLLM_API_BASE": "http://other:9000/v1"}}]}, "service"),
        ({"agents": [{**MINI_AGENT, "env": {"OPENAI_BASE_URL": "http://other/v1"}}]}, "service"),
        ({"agents": [{**MINI_AGENT, "env": {"ANTHROPIC_API_KEY": "k"}}]}, "service"),
        ({"agents": [{"name": "terminus-2", "kwargs": {"llm_kwargs": {"api_base": "http://x/v1"}}}]}, "service"),
        (
            {"agents": [{"name": "terminus-2", "kwargs": {"llm_call_kwargs": {"extra_body": {"model": "x"}}}}]},
            "service",
        ),
        ({"environment": {"import_path": "m:E"}}, "import path"),
        ({"verifier": {"import_path": "m:V"}}, "import path"),
    ],
)
def test_owned_keys_are_rejected(args, reason):
    request, wl = _one(_svc(), {"tasks": [TB], "args": args})
    with pytest.raises(ValueError, match="quark-eval") as err:
        _check(wl)
    assert reason in str(err.value)


def test_agent_env_reaches_job_yaml_next_to_the_endpoint(tmp_path):
    agent = {**MINI_AGENT, "env": {"MSWEA_COST_TRACKING": "ignore_errors"}}
    request, wl = _one(_svc(), {"tasks": [TB], "args": {"agents": [agent]}})
    env = _job(_inv(request, wl, tmp_path).phases[1])["agents"][0]["env"]
    assert env["MSWEA_COST_TRACKING"] == "ignore_errors"
    assert env["HOSTED_VLLM_API_BASE"] == "http://h:8000/v1"


ENV_SECTIONS = {
    "environment.env": lambda env: {"environment": {"env": env}},
    "verifier.env": lambda env: {"verifier": {"env": env}},
    "agents[0].env": lambda env: {"agents": [{**TERMINUS, "env": env}]},
}


@pytest.mark.parametrize("section", ENV_SECTIONS)
def test_a_secret_named_variable_must_be_a_reference_not_a_literal(section, tmp_path):
    request, wl = _one(_svc(), {"tasks": [TB], "args": ENV_SECTIONS[section]({"MY_TOKEN": "literal-tok-999"})})
    with pytest.raises(ValueError, match=rf"{re.escape(section)}.MY_TOKEN is named like a secret.*'\$\{{MY_TOKEN\}}'"):
        _check(wl)
    with pytest.raises(ValueError, match="named like a secret"):  # the dry run's plan is built from the same args
        _inv(request, wl, tmp_path)


@pytest.mark.parametrize("section", ENV_SECTIONS)
def test_a_reference_reaches_job_yaml_and_other_variables_pass_as_written(section, tmp_path):
    env = {"MY_TOKEN": "${MY_TOKEN}", "MAX_TOKENS": "5", "FOO": "1"}
    request, wl = _one(_svc(), {"tasks": [TB], "args": ENV_SECTIONS[section](env)})
    run = _inv(request, wl, tmp_path).phases[1]
    job = _job(run)
    written = {"environment.env": job.get("environment"), "verifier.env": job.get("verifier")}.get(section)
    written = written["env"] if written else job["agents"][0]["env"]
    assert written["MY_TOKEN"] == "${MY_TOKEN}" and written["MAX_TOKENS"] == "5" and written["FOO"] == "1"
    assert "literal" not in next(iter(run.generated_files.values()))


@pytest.mark.parametrize("value", ["", "x", "${MY_TOKEN:-literal}", "${MY_TOKEN}x", "$MY_TOKEN", "${}"])
def test_only_a_plain_reference_stands_in_for_a_secret(value):
    request, wl = _one(_svc(), {"tasks": [TB], "args": ENV_SECTIONS["agents[0].env"]({"MY_TOKEN": value})})
    with pytest.raises(ValueError, match="named like a secret"):
        _check(wl)


def test_the_secret_rule_agrees_with_harbors_own(tmp_path):
    env_utils = _import_harbor("harbor.utils.env")
    for name in ("MY_TOKEN", "AWS_SECRET_ACCESS_KEY", "DB_PASSWORD", "GITHUB_AUTH", "CREDENTIALS", "MAX_TOKENS", "FOO"):
        assert bool(_Section.SECRET_NAME.search(name)) is env_utils.is_sensitive_env_key(name), name
    for value in ("${MY_TOKEN}", "${MY_TOKEN:-literal}", "${MY_TOKEN}x", "x"):
        if _Section.ENV_REFERENCE.fullmatch(value):  # quark-eval accepts it, so Harbor must read it as a template
            assert env_utils.is_env_template(value), value


@pytest.mark.parametrize("key", ["upload", "launch", "public", "private", "share", "share-user", "org"])
def test_hub_keys_are_rejected(key):
    request, wl = _one(_svc(), {"tasks": [TB], "args": {key: True}})
    with pytest.raises(ValueError, match="Harbor Hub"):
        _check(wl)


@pytest.mark.parametrize("key", ["n_attempts", "n_concurrent_trials", "n_tasks"])
@pytest.mark.parametrize("value", [0, -1])
def test_a_count_below_one_is_an_error_not_a_run_of_nothing(key, value):
    request, wl = _one(_svc(), {"tasks": [TB], "args": {key: value}})
    with pytest.raises(ValueError, match=rf"args.{key}: Input should be greater than or equal to 1"):
        _check(wl)
    request, wl = _one(_svc(), {"tasks": [TB], "args": {key: 1}})
    _check(wl)


def test_the_oracle_calls_no_model_so_a_model_api_format_is_refused():
    request, wl = _one(
        _svc(), {"tasks": [TB], "args": {"agents": [{"name": "oracle", "model_api_format": "openai_responses"}]}}
    )
    with pytest.raises(ValueError, match="'model_api_format' is the API format of a model.*oracle calls no model"):
        _check(wl)


def test_verifier_disable_is_rejected():
    request, wl = _one(_svc(), {"tasks": [TB], "args": {"verifier": {"disable": True}}})
    with pytest.raises(ValueError, match="args.verifier: 'disable' would leave nothing to score"):
        _check(wl)


@pytest.mark.parametrize(
    ("args", "key"),
    [
        ({"environment": {"overide_memory_mb": 1}}, "environment.overide_memory_mb"),
        ({"retry": {"max_retrys": 3}}, "retry.max_retrys"),
        ({"verifier": {"overide_timeout_sec": 3}}, "verifier.overide_timeout_sec"),
        ({"agents": [{"name": "terminus-2", "kwargs": {"temprature": 0.2}}]}, "agents[0].kwargs.temprature"),
        (
            {"agents": [{**MINI_AGENT, "kwargs": {"version": "2.4.6", "max_token": 9}}]},
            "agents[0].kwargs.max_token",
        ),
        ({"agents": [{"name": "oracle", "kwargs": {}}]}, "agents[0]: 'kwargs' the oracle takes none"),
    ],
)
def test_a_misspelled_key_in_a_section_is_an_error_not_ignored(args, key):
    # Harbor's own models ignore unknown keys, so these would silently do nothing in job.yaml.
    request, wl = _one(_svc(), {"tasks": [TB], "args": args})
    with pytest.raises(ValueError, match="invalid args") as err:
        _check(wl)
    assert f"args.{key}" in str(err.value)


@pytest.mark.parametrize("name", ["claude-code", "nop", "openhands", "custom"])
def test_an_agent_without_a_section_is_refused(name):
    request, wl = _one(_svc(), {"tasks": [TB], "args": {"agents": [{"name": name}]}})
    with pytest.raises(
        ValueError, match="does not match any of the expected tags: 'terminus-2', 'mini-swe-agent', 'oracle'"
    ):
        _check(wl)


def test_mini_swe_agent_needs_its_version():
    request, wl = _one(
        _svc(url="http://10.0.0.5:8000/v1"),
        {"tasks": [TB], "args": {"agents": [{"name": "mini-swe-agent", "kwargs": {}}]}},
    )
    with pytest.raises(ValueError, match=r"args\.agents\[0\]\.kwargs\.version: Field required"):
        _check(wl)


def test_the_sections_reach_job_yaml_as_harbor_names_them(tmp_path):
    args = {
        "retry": {"max_retries": 2, "exclude_exceptions": ["AgentTimeoutError"]},
        "environment": {"type": "docker", "override_cpus": 2, "env": {"A": "1"}, "extra_allowed_hosts": ["pypi.org"]},
        "verifier": {"override_timeout_sec": 600.0, "include_logs": ["*.txt"]},
        "agents": [{**TERMINUS, "kwargs": {**TERMINUS["kwargs"], "max_turns": 3, "llm_kwargs": {"seed": 0}}}],
    }
    request, wl = _one(_svc(), {"tasks": [TB], "args": args})
    job = _job(_inv(request, wl, tmp_path).phases[1])
    assert job["retry"] == args["retry"] and job["environment"] == args["environment"]
    assert job["verifier"] == args["verifier"]
    assert job["agents"][0]["kwargs"]["max_turns"] == 3 and job["agents"][0]["kwargs"]["llm_kwargs"] == {"seed": 0}


def test_yes_is_passed_to_harbor_run(tmp_path):
    request, wl = _one(_svc(), {"tasks": [TB], "args": {"yes": True}})
    assert _inv(request, wl, tmp_path).phases[1].argv[-1] == "--yes"
    request, wl = _one(_svc(), {"tasks": [TB]})
    assert "--yes" not in _inv(request, wl, tmp_path).phases[1].argv


def test_unknown_mistyped_and_misspelled_args():
    request, wl = _one(_svc(), {"tasks": [TB], "args": {"limit": 5}})
    with pytest.raises(ValueError, match=r"args\.limit: not an option of this backend; supported: n_attempts"):
        _check(wl)
    request, wl = _one(_svc(), {"tasks": [TB], "args": {"n_attempts": "5"}})
    with pytest.raises(ValueError, match=r"args\.n_attempts: Input should be a valid integer"):
        _check(wl)
    request, wl = _one(_svc(), {"tasks": [TB], "args": {"agents": [{"name": "terminus-2", "envs": {}}]}})
    with pytest.raises(ValueError, match=r"args\.agents\[0\]\.envs"):
        _check(wl)


def test_agent_timeout_overrides_reach_job_yaml(tmp_path):
    agent = {**TERMINUS, "override_timeout_sec": 21600}
    request, wl = _one(_svc(), {"tasks": [TB], "args": {"agents": [agent]}})
    job_agent = _job(_inv(request, wl, tmp_path).phases[1])["agents"][0]
    assert job_agent["override_timeout_sec"] == 21600
    assert "max_timeout_sec" not in job_agent


def test_more_than_one_agent_is_rejected(tmp_path):
    request, wl = _one(_svc(), {"tasks": [TB], "args": {"agents": [{"name": "terminus-2"}, {"name": "oracle"}]}})
    with pytest.raises(ValueError, match="exactly one agent"):
        _inv(request, wl, tmp_path)


def test_service_must_name_the_served_model_and_tasks(tmp_path):
    request, wl = _one({"engine": {"type": "api", "url": "http://h/v1"}}, {"tasks": [TB]})
    with pytest.raises(ValueError, match=r"services\.<name>\.engine\.id"):
        _inv(request, wl, tmp_path)
    request, wl = _one(_svc(), {"tasks": []})
    with pytest.raises(ValueError, match="tasks"):
        _check(wl)


def test_old_flat_service_form_is_rejected():
    with pytest.raises(ValueError, match="engine"):
        EvalRequest.model_validate(
            {
                "services": {"m": {"url": "http://h/v1", "id": "Qwen3-8B"}},
                "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "harbor"}],
            }
        )


@pytest.mark.parametrize("model_id", ["Qwen/Qwen3-8B", "Qwen3 8B", "x" * 65])
def test_hosted_vllm_id_harbor_rejects_fails_fast(tmp_path, model_id):
    request, wl = _one(_svc(id=model_id), {"tasks": [TB]})
    with pytest.raises(ValueError, match="not a valid Harbor hosted_vllm model name.*served-model-name"):
        _inv(request, wl, tmp_path)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"model_info": {"max_input_tokens": 32768}},
        {"model_info": {**MODEL_INFO, "output_cost_per_token": None}},
    ],
)
def test_terminus_2_hosted_vllm_needs_full_model_info(tmp_path, kwargs):
    request, wl = _one(_svc(), {"tasks": [TB], "args": {"agents": [{"name": "terminus-2", "kwargs": kwargs}]}})
    with pytest.raises(ValueError, match=r"model_info fields \[.*'output_cost_per_token'\]"):
        _inv(request, wl, tmp_path)
    # Another agent does not go through Harbor's hosted_vllm LiteLLM check.
    request, wl = _one(_svc(), {"tasks": [TB], "args": {"agents": [{"name": "oracle"}]}})
    assert _job(_inv(request, wl, tmp_path).phases[1])["agents"][0]["model_name"] == "hosted_vllm/Qwen3-8B"


def test_non_terminal_bench_dataset_runs_with_a_warning(tmp_path):
    request, wl = _one(_svc(), {"tasks": ["harbor/aime"]})
    inv = _inv(request, wl, tmp_path)
    download, run = inv.phases
    assert download.argv[4] == "harbor/aime"
    [warning] = inv.warnings  # the plan records it and issues it (Invocation.warnings)
    assert isinstance(warning, UnvalidatedDatasetWarning)
    assert "validated only for Terminal-Bench (terminal-bench/*)" in str(warning)
    request, wl = _one(_svc(), {"tasks": [TB]})
    assert _inv(request, wl, tmp_path).warnings == []


def test_a_bundle_with_entries_for_harbor_fails_the_plan(tmp_path):
    # Harbor loads custom code by import path, which quark-eval does not wire in: the core refuses
    # such a bundle before anything runs, as for every backend that cannot load its entries.
    from quark_eval.orchestrator import RunOrchestrator

    (tmp_path / "ext").mkdir()
    (tmp_path / "ext" / "manifest.yaml").write_text(
        "extensions:\n  - {name: my_ext, kind: task, backends: [lm-eval, harbor]}\n"
    )
    request, wl = _one(_svc(), {"tasks": [TB]})
    request.output_dir, request.ext = str(tmp_path / "out"), str(tmp_path / "ext")
    with pytest.raises(
        UnsupportedError, match=r"entries for backend 'harbor' that it cannot load: my_ext \(kind task\)"
    ):
        RunOrchestrator().plan(request)


def test_an_api_service_of_unknown_kind_is_called_as_openai_and_one_that_says_vllm_as_hosted_vllm(tmp_path):
    # quark-eval's one litellm rule (LiteLLM): engine.source when set, else hosted_vllm only for a
    # vLLM server it launches, else openai, which Harbor's hosted_vllm checks do not apply to.
    plain = {"engine": {"type": "api", "url": "http://h:8000/v1/chat/completions", "id": "Qwen/Qwen3-8B"}}
    request, wl = _one(plain, {"tasks": [TB], "args": {"agents": [{"name": "terminus-2"}]}})
    run = _inv(request, wl, tmp_path).phases[-1]
    (agent,) = _job(run)["agents"]
    assert agent["model_name"] == "openai/Qwen/Qwen3-8B" and agent["kwargs"]["api_base"] == "http://h:8000/v1"
    request, wl = _one(_svc(api_key="sk"), {"tasks": [TB]})
    run = _inv(request, wl, tmp_path).phases[-1]
    assert _job(run)["agents"][0]["model_name"] == "hosted_vllm/Qwen3-8B" and run.env == {"HOSTED_VLLM_API_KEY": "sk"}


# --- a server quark-eval launches -------------------------------------------------------


def test_terminus_2_gets_the_launched_servers_url_and_key(tmp_path):
    request, wl = _one(_launched(api_key="sk-launched"), {"tasks": [TB]})
    live = ServedEndpoint(url="http://127.0.0.1:34567/v1", model="Qwen3-8B", api_key="sk-launched", engine="vllm")
    _check(wl, request.service_for(wl))
    run = _inv(request.with_endpoints({"m": live}), wl, tmp_path).phases[1]
    (agent,) = _job(run)["agents"]
    assert agent["model_name"] == "hosted_vllm/Qwen3-8B"
    assert agent["kwargs"]["api_base"] == "http://127.0.0.1:34567/v1"
    assert run.env == {"HOSTED_VLLM_API_KEY": "sk-launched"}
    assert "sk-launched" not in next(iter(run.generated_files.values()))


def test_a_dry_run_with_a_launched_server_names_it_before_it_starts(tmp_path):
    from quark_eval.orchestrator import RunOrchestrator

    request, wl = _one(_launched(), {"tasks": [TB]})
    request.output_dir = str(tmp_path)
    plan = RunOrchestrator().plan(request)
    ((_, invocation),) = [(p.workload, p.invocation) for p in plan.workloads]
    agent = _job(invocation.phases[-1])["agents"][0]
    assert agent["model_name"] == "hosted_vllm/Qwen3-8B"
    assert agent["kwargs"]["api_base"].startswith("http://127.0.0.1:")


def test_a_launched_server_must_be_served_under_a_hosted_vllm_name(tmp_path):
    request, wl = _one(_launched(served_model_name=None), {"tasks": [TB]})
    live = ServedEndpoint(url="http://127.0.0.1:34567/v1", model="/models/Qwen3-8B", engine="vllm")
    with pytest.raises(ValueError, match="not a valid Harbor hosted_vllm model name"):
        _inv(request.with_endpoints({"m": live}), wl, tmp_path)


# --- networking -----------------------------------------------------------------------


def test_an_installed_agent_runs_on_dockers_bridge_and_host_agents_on_the_host():
    for agent, network in (
        (MINI_AGENT, DockerBridgeNetwork),
        (TERMINUS, HostNetwork),
        ({"name": "oracle"}, HostNetwork),
    ):
        _, wl = _one(_svc(), {"tasks": [TB], "args": {"agents": [agent]}})
        assert [type(n) for n in HarborBackend().client_networks(wl)] == [network]


@pytest.mark.parametrize(("rootless", "host"), [(False, "host.docker.internal"), (True, "10.9.8.7")])
def test_an_installed_agent_reaches_a_launched_server_through_dockers_bridge(tmp_path, monkeypatch, rootless, host):
    monkeypatch.setattr(DockerBridgeNetwork, "daemon_is_rootless", staticmethod(lambda: rootless))
    monkeypatch.setattr(DockerBridgeNetwork, "host_address", staticmethod(lambda: "10.9.8.7"))
    request, wl = _one(_launched(), {"tasks": [TB], "args": {"agents": [MINI_AGENT]}})
    _check(wl, request.service_for(wl))
    live = ServedEndpoint(url="http://127.0.0.1:34567/v1", model="Qwen3-8B")
    from quark_eval.orchestrator import RunOrchestrator

    # The core builds it against the endpoint as the agent's network reaches it (client_networks).
    monkeypatch.setattr(EvalRequest, "workdir_for", lambda self, wl: tmp_path)
    _, inv = RunOrchestrator._built(wl, request.with_endpoints({"m": live}), HarborBackend())
    run = inv.phases[-1]
    job = _job(run)
    (agent,) = job["agents"]
    assert agent["env"]["HOSTED_VLLM_API_BASE"] == agent["env"]["OPENAI_BASE_URL"] == f"http://{host}:34567/v1"
    assert agent["extra_allowed_hosts"] == [host]
    overlay = (tmp_path / HarborJob.HOST_GATEWAY_COMPOSE).absolute()
    assert job["environment"]["extra_docker_compose"] == [str(overlay)]
    assert yaml.safe_load(run.generated_files[overlay]) == {
        "services": {"main": {"extra_hosts": [DockerBridgeNetwork.HOSTS_ENTRY]}}
    }


def test_an_installed_agent_keeps_the_users_overlays_hosts_and_logs(tmp_path):
    agent = {**MINI_AGENT, "extra_allowed_hosts": ["pypi.org"], "include_logs": ["*.txt"], "exclude_logs": ["x"]}
    environment = {"extra_docker_compose": ["relative/mine.yaml"]}
    request, wl = _one(
        _svc(url="http://10.0.0.5:8000/v1"), {"tasks": [TB], "args": {"agents": [agent], "environment": environment}}
    )
    job = _job(_inv(request, wl, tmp_path).phases[-1])
    # Not rewritten: Harbor resolves a relative path from its working directory, the workdir.
    overlay = str((tmp_path / HarborJob.HOST_GATEWAY_COMPOSE).absolute())
    assert job["environment"]["extra_docker_compose"] == ["relative/mine.yaml", overlay]
    (block,) = job["agents"]
    assert block["extra_allowed_hosts"] == ["pypi.org", "10.0.0.5"]
    assert (block["include_logs"], block["exclude_logs"]) == (["*.txt"], ["x"])
    # Another machine's address is used as it is.
    assert block["env"]["HOSTED_VLLM_API_BASE"] == "http://10.0.0.5:8000/v1"


def test_host_agents_reach_a_loopback_url_with_no_overlay(tmp_path):
    for agent in (TERMINUS, {"name": "oracle"}):
        request, wl = _one(_svc(url="http://127.0.0.1:8000/v1"), {"tasks": [TB], "args": {"agents": [agent]}})
        run = _inv(request, wl, tmp_path).phases[1]
        assert "environment" not in _job(run) and [p.name for p in run.generated_files] == ["job.yaml"]


# --- the host-gateway overlay -------------------------------------------------------------


def _host_gateway_overlay(tmp_path: Path) -> Path:
    request, wl = _one(_svc(url="http://10.0.0.5:8000/v1"), {"tasks": [TB], "args": {"agents": [MINI_AGENT]}})
    for path, text in _inv(request, wl, tmp_path).phases[-1].generated_files.items():
        path.write_text(text, encoding="utf-8")
    return (tmp_path / HarborJob.HOST_GATEWAY_COMPOSE).absolute()


@pytest.mark.parametrize("base", ["docker-compose-build.yaml", "docker-compose-prebuilt.yaml"])
def test_the_host_gateway_overlay_merges_into_harbors_own_compose_files(base, tmp_path):
    docker_environment = _import_harbor("harbor.environments.docker")
    if (
        shutil.which("docker") is None
        or subprocess.run(["docker", "compose", "version"], capture_output=True).returncode
    ):
        pytest.skip("needs the docker CLI with the compose plugin (`docker compose config` starts no container)")
    base_file = Path(docker_environment.__file__).parent / base
    overlay = _host_gateway_overlay(tmp_path)
    merged = subprocess.run(
        ["docker", "compose", "-f", str(base_file), "-f", str(overlay), "config", "--format", "json"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        cwd=tmp_path,
        env={**os.environ, "PREBUILT_IMAGE_NAME": "ubuntu:24.04", "CONTEXT_DIR": str(tmp_path)},
    )
    assert merged.returncode == 0, merged.stderr
    services = json.loads(merged.stdout)["services"]
    # The overlay changes Harbor's own service (``main``) and adds none.
    assert list(services) == ["main"]
    # Compose prints the entry as a mapping or as "name=address" / "name:address", by version.
    hosts = services["main"]["extra_hosts"]
    entries = [f"{k}:{v}" for k, vs in hosts.items() for v in vs] if isinstance(hosts, dict) else hosts
    assert [entry.replace("=", ":", 1) for entry in entries] == [DockerBridgeNetwork.HOSTS_ENTRY]


def test_harbor_accepts_the_host_gateway_overlay(tmp_path):
    config = _import_harbor("harbor.models.job.config")
    request, wl = _one(_svc(url="http://10.0.0.5:8000/v1"), {"tasks": [TB], "args": {"agents": [MINI_AGENT]}})
    job = config.JobConfig.model_validate(_job(_inv(request, wl, tmp_path).phases[1]))
    overlay = (tmp_path / HarborJob.HOST_GATEWAY_COMPOSE).absolute()
    assert [str(path) for path in job.environment.extra_docker_compose] == [str(overlay)]
    assert job.agents[0].extra_allowed_hosts == ["10.0.0.5"]


def test_two_harbor_workloads_have_their_own_workdirs_and_jobs(tmp_path):
    oracle = {"agents": [{"name": "oracle"}]}
    request = EvalRequest.model_validate(
        {
            "services": {"m": _svc()},
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "harbor", "tasks": [TB], "args": oracle}] * 2,
        }
    )
    left, right = request.workloads
    assert (left.name, right.name) == ("harbor-1", "harbor-2")
    assert request.workdir_for(left) != request.workdir_for(right)
    jobs = [_job(_inv(request, wl, request.workdir_for(wl)).phases[1])["job_name"] for wl in (left, right)]
    assert jobs == ["harbor-1", "harbor-2"]


def test_installed_agent_uses_env_for_endpoint_not_api_base_kwarg(tmp_path):
    request, wl = _one(_svc(), {"tasks": [TB], "args": {"agents": [MINI_AGENT]}})
    job = _job(_inv(request, wl, tmp_path).phases[1])
    assert "api_base" not in job["agents"][0]["kwargs"]
    assert job["agents"][0]["env"]["OPENAI_BASE_URL"] == "http://h:8000/v1"
    assert job["agents"][0]["env"]["HOSTED_VLLM_API_BASE"] == "http://h:8000/v1"
    assert job["agents"][0]["env"]["HOSTED_VLLM_API_KEY"] == "EMPTY"


# --- extra_args -----------------------------------------------------------------------


def test_extra_args_reach_harbor_run_after_the_job_config(tmp_path):
    from quark_eval.orchestrator import _with_extra_args

    extra = ["--a-flag-harbor-adds-later", "x"]  # unvalidated: quark-eval warns, and passes it on
    request, wl = _one(_svc(), {"tasks": [TB], "extra_args": extra, "args": {"n_tasks": 10}})
    _check(wl)
    download, run = _with_extra_args(wl, _inv(request, wl, tmp_path)).phases
    assert run.argv[-len(extra) - 2 :] == [
        "--config",
        str((tmp_path / "job.yaml").absolute()),
        *extra,
    ]
    assert extra[0] not in download.argv


@pytest.mark.parametrize(
    ("token", "message"),
    [
        ("--path", "which is set by quark-eval from the workload's tasks"),
        ("-p/tmp/other", "sets --path"),
        ("-d", "sets --dataset"),
        ("--jobs-dir=x", "results go under output_dir"),
        ("-o/tmp/other", "sets --jobs-dir"),
        ("--job-name", "one job per workload"),
        ("-mhosted_vllm/other", "sets --model, which is set by quark-eval from the workload's service"),
        ("--agent", "set agents[0].name"),
        ("--agent-import-path=pkg.agent:Agent", "set agents[0].name"),
        ("-c", "is the job.yaml quark-eval generates"),
        ("--print-config", "--dry-run"),
        ("--disable-verification", "nothing to score"),
        ("--upload", "Harbor Hub"),
        ("--n-tasks=3", "is args.n_tasks here"),
        ("-l3", "is args.n_tasks here"),
        ("-i", "is args.task_names here"),
        ("--exclude-task-name", "is args.exclude_task_names here"),
        ("--quiet", "set it as args.quiet"),
        ("-k", "is args.n_attempts here"),
        ("-n4", "is args.n_concurrent_trials here"),
        ("--silent", "is args.quiet here"),
        ("--agent-timeout-multiplier", "is args.agent_timeout_multiplier here"),
        ("--ak", "is args.agents[0].kwargs here"),
        ("--agent-kwarg=api_key=k", "is args.agents[0].kwargs here"),
        ("--ae", "is args.agents[0].env here"),
        ("--agent-env=HOSTED_VLLM_API_BASE=http://other:9000/v1", "is args.agents[0].env here"),
        ("--extra-docker-compose", "is args.environment.extra_docker_compose here"),
        ("--no-delete", "is args.environment.delete here"),
        ("--ve", "is args.verifier.env here"),
        ("-r", "is args.retry.max_retries here"),
        ("--allow-agent-host", "is args.agents[0].extra_allowed_hosts here"),
        ("--yes", "set it as args.yes"),
        ("--extra-instruction", "changes every task's instruction"),
        ("--mcp-config", "gives the agent tools"),
        ("--user-agent", "simulated user"),
        ("--export-traces", "exports the job's traces"),
    ],
)
def test_extra_args_cannot_set_options_quark_eval_or_args_own(token, message):
    request, wl = _one(_svc(), {"tasks": [TB], "extra_args": [token, "x"]})
    with pytest.raises(ValueError, match="extra_args") as err:
        _check(wl)
    assert message in str(err.value)


# --- parse_output ---------------------------------------------------------------------

_AGENT_CONFIG = {"name": "terminus-2", "model_name": "hosted_vllm/Qwen3-8B", "kwargs": {}}


def _trial(task, reward=None, exception=None, summarizations=None, source=SOURCE):
    name = f"{task}__AbCdEf1"
    metadata = {"summarization_count": summarizations} if summarizations is not None else None
    return {
        "id": "9b81d6d7-92b3-46a9-a760-489787b22147",
        "task_name": task,
        "trial_name": name,
        "trial_uri": f"file:///jobs/{name}",
        "task_id": {"path": f"datasets/{source}/{task}"},
        "source": source,
        "task_checksum": "0123abcd",
        "config": {
            "task": {"path": f"datasets/{source}/{task}", "source": source},
            "trial_name": name,
            "trials_dir": "jobs/quark",
            "agent": _AGENT_CONFIG,
        },
        "agent_info": {
            "name": "terminus-2",
            "version": "2.0.0",
            "model_info": {"name": "Qwen3-8B", "provider": "hosted_vllm"},
        },
        "agent_result": {"n_input_tokens": 1000, "n_cache_tokens": 0, "n_output_tokens": 100, "metadata": metadata},
        "verifier_result": None if reward is None else {"rewards": {"reward": reward}},
        "exception_info": None
        if exception is None
        else {
            "exception_type": exception,
            "exception_message": "boom",
            "exception_traceback": "Traceback ...",
            "occurred_at": "2026-10-12T04:47:53.367537Z",
        },
        "started_at": "2026-10-12T04:40:00Z",
        "finished_at": "2026-10-12T04:50:00Z",
    }


# Harbor's mean over all five: two rewards of 1 (the timed-out one counts by its reward), the
# rest 0 (no reward counts as 0) → 0.4.
_TRIALS = [
    _trial("fix-git", reward=1.0, summarizations=1),
    _trial("crack-7z-hash", reward=0.0),
    _trial("build-pmars", reward=1.0, exception="AgentTimeoutError"),
    _trial("qemu-startup", exception="EnvironmentStartTimeoutError"),
    _trial("chess-best-move", exception="ContextLengthExceededError", summarizations=2),
]


def _eval(trials, mean, pass_at_k):
    errored = [t for t in trials if t["exception_info"]]
    exception_stats: dict[str, list[str]] = {}
    for t in errored:
        exception_stats.setdefault(t["exception_info"]["exception_type"], []).append(t["trial_name"])
    rewarded = [t for t in trials if t["verifier_result"]]
    return {
        "n_trials": len(rewarded),
        "n_errors": len(errored),
        "metrics": [{"mean": mean}],
        "pass_at_k": pass_at_k,
        "reward_stats": {
            "reward": {
                "1.0": [t["trial_name"] for t in rewarded if t["verifier_result"]["rewards"]["reward"]],
                "0.0": [t["trial_name"] for t in rewarded if not t["verifier_result"]["rewards"]["reward"]],
            }
        },
        "exception_stats": exception_stats,
    }


def _job_result(trials, finished=True, mean=0.4, pass_at_k=None):
    by_source: dict[str, list] = {}
    for t in trials:
        by_source.setdefault(t["source"], []).append(t)
    pass_at_k = {"2": 0.6} if pass_at_k is None else pass_at_k
    return {
        "id": "a26db569-4508-4b05-b051-3183b91c6ca0",
        "started_at": "2026-10-12T04:40:00",
        "updated_at": "2026-10-12T05:00:00",
        "finished_at": "2026-10-12T05:00:00" if finished else None,
        "n_total_trials": len(trials),
        "stats": {
            "n_completed_trials": len(trials),
            "n_errored_trials": sum(1 for t in trials if t["exception_info"]),
            "n_running_trials": 0,
            "n_pending_trials": 0,
            "n_cancelled_trials": 0,
            "n_retries": 0,
            "evals": {
                f"terminus-2__Qwen3-8B__{source}": _eval(group, mean, pass_at_k) for source, group in by_source.items()
            },
            "n_input_tokens": 1000 * len(trials),
            "n_cache_tokens": 0,
            "n_output_tokens": 100 * len(trials),
            "cost_usd": None,
        },
    }


def _write_job(run_dir: Path, wl, trials, *, tasks_on_disk=True, **kwargs) -> Path:
    if tasks_on_disk:  # the dataset directories harbor download (or the user) leaves, one task per trial's task
        for dataset in HarborJob(wl, run_dir, Path(sys.executable)).datasets:
            for trial in trials:
                if trial.get("source") == dataset.source:
                    task_dir = Path(dataset.path(run_dir)) / (trial.get("task_name") or trial["trial_name"])
                    task_dir.mkdir(parents=True, exist_ok=True)
                    (task_dir / "task.toml").write_text("")
    job_dir = run_dir / "jobs" / wl.name
    job_dir.mkdir(parents=True, exist_ok=True)
    for trial in trials:
        (job_dir / trial["trial_name"]).mkdir(parents=True, exist_ok=True)
        (job_dir / trial["trial_name"] / "result.json").write_text(json.dumps(trial))
    task = {"name": "fix-git", "type": "git", "digest": "sha256:" + "a" * 64, "source": "terminal-bench"}
    task_lock = {**task, "git_url": "https://github.com/x/tb.git", "git_commit_id": "c0ffee", "path": "/cache/fix-git"}
    lock = {"harbor": {"version": "0.25.0", "git_commit_hash": "abc123"}, "trials": [{"task": task_lock}] * 2}
    (job_dir / "lock.json").write_text(json.dumps(lock))
    path = job_dir / "result.json"
    path.write_text(json.dumps(_job_result(trials, **kwargs)))
    return path


def test_parse_output_reports_harbors_score(tmp_path):
    request, wl = _one(_svc(), {"tasks": [TB]})
    native = _write_job(tmp_path, wl, _TRIALS)
    job_yaml = tmp_path / "job.yaml"
    job_yaml.write_text("job_name: as-harbor-read-it\n")
    with pytest.warns(PartialResultWarning, match="1 trial") as caught:
        run = HarborBackend().parse_output(request, wl, tmp_path)
    assert run.status == "completed", run.error
    (task,) = run.results
    assert task.task == TB and task.request_type == "executable_test"
    # Harbor's own metrics, over every trial.
    assert task.n_samples == {"original": 5, "effective": 5}
    assert [(m.name, m.value) for m in task.metrics] == [("mean", 0.4), ("pass@2", 0.6)]
    ext = run.extensions["harbor"]
    detail = ext["datasets"][TB]
    assert detail["counts"] == {"pass": 2, "fail": 1, "timeout": 0, "model_error": 1, "not_scorable": 1}
    assert detail["passed_trials"] == ["build-pmars__AbCdEf1", "fix-git__AbCdEf1"]
    assert detail["not_scorable"] == {"qemu-startup__AbCdEf1": "EnvironmentStartTimeoutError"}
    assert detail["exception_stats"]["AgentTimeoutError"] == ["build-pmars__AbCdEf1"]
    assert detail["summarization_count"] == 3
    assert detail["leaderboard_comparable"] is False  # n_attempts < 5
    # The host failure is surfaced, not corrected.
    assert "1 trial(s) failed on the host" in ext["warning"] and "EnvironmentStartTimeoutError" in ext["warning"]
    assert ext["warning"] in [str(w.message) for w in caught]
    assert ext["tokens"] == {"n_input_tokens": 5000, "n_cache_tokens": 0, "n_output_tokens": 500, "cost_usd": None}
    assert ext["agent"] == "terminus-2" and ext["n_attempts"] == 1 and "harbor_version" not in ext
    assert ext["job_dir"] == str(native.parent)
    jobs_dir = native.parent.parent
    assert ext["viewer"]["jobs_dir"] == str(jobs_dir)
    assert f"view {jobs_dir} --jobs" in ext["viewer"]["command"]
    assert run.raw_backend_output_ref == str(native)
    # The orchestrator records the run's argv hash, not the backend.
    assert run.backend == {"name": "harbor", "version": "0.25.0"}
    # What ran is recorded by the core (versions, argv hash) and the pins, not in the backend's provenance.
    assert run.provenance == {}
    benchmark = run.observed_pins[Layer.BENCHMARK]
    assert benchmark.kind is PinKind.UNPINNED and f"no @ref on {[TB]}" in benchmark.reason
    # The task versions that ran, once per digest, without the host-local path.
    assert benchmark.detail["tasks"] == [
        {
            "name": "fix-git",
            "source": "terminal-bench",
            "type": "git",
            "digest": "sha256:" + "a" * 64,
            "git_url": "https://github.com/x/tb.git",
            "git_commit_id": "c0ffee",
        }
    ]


def test_parse_output_extension_is_keyed_by_dataset_for_one_or_many(tmp_path):
    local = tmp_path / "mine"
    request, wl = _one(_svc(), {"tasks": [TB, str(local)]})
    trials = [*_TRIALS[:2], _trial("hello", reward=1.0, source="mine")]
    _write_job(tmp_path, wl, trials, mean=0.5, pass_at_k={})
    run = HarborBackend().parse_output(request, wl, tmp_path)
    assert run.status == "completed", run.error
    assert [r.task for r in run.results] == [TB, str(local)]
    assert [r.n_samples["original"] for r in run.results] == [2, 1]
    assert set(run.extensions["harbor"]["datasets"]) == {TB, str(local)}
    assert "warning" not in run.extensions["harbor"]
    assert run.raw_backend_output_ref.endswith("result.json")


TB_REF = f"{TB}@v2.1.0"


def _comparable(tmp_path, args, extra_args=(), task=TB_REF, config=None):
    request, wl = _one(_svc(), {"tasks": [task], "args": args, "extra_args": list(extra_args)})
    native = _write_job(tmp_path, wl, _TRIALS)  # each setting is its own job directory
    if config is not None:
        (native.parent / "config.json").write_text(json.dumps(config))
    run = HarborBackend().parse_output(request, wl, tmp_path)
    return run.extensions["harbor"]["datasets"][task]["leaderboard_comparable"]


def test_no_run_is_leaderboard_comparable_until_a_dataset_ref_is_reproduced(tmp_path):
    assert not LeaderboardPolicy.REPRODUCED
    assert _comparable(tmp_path, {"n_attempts": 5}) is False
    assert _comparable(tmp_path, {"n_attempts": 5}, task=TB) is False


def test_leaderboard_comparable_is_an_allowlist(tmp_path, monkeypatch):
    monkeypatch.setattr(LeaderboardPolicy, "REPRODUCED", frozenset({TB_REF}))
    official = {"n_attempts": 5, "n_concurrent_trials": 8, "quiet": True, "agents": [TERMINUS]}
    assert _comparable(tmp_path, official) is True
    # The ref that was reproduced, not the latest version or another one.
    assert _comparable(tmp_path, official, task=TB) is False
    assert _comparable(tmp_path, official, task=f"{TB}@v2.2.0") is False
    for changed in (
        {"n_attempts": 3},
        {"timeout_multiplier": 2.0},
        {"n_tasks": 1},
        {"task_names": ["fix-*"]},
        {"retry": {"max_retries": 1}},
        {"environment": {"override_cpus": 1.0}},
        {"environment": {"extra_docker_compose": ["/abs/mine.yaml"]}},
        {"verifier": {"override_timeout_sec": 60.0}},
        {"agents": [{"name": "oracle"}]},
        {"agents": [{**TERMINUS, "override_timeout_sec": 21600}]},
        {"agents": [{"name": "terminus-2", "kwargs": {**MODEL_INFO_KWARGS, "max_turns": 3}}]},
        {"agents": [{"name": "terminus-2", "kwargs": {**MODEL_INFO_KWARGS, "temperature": 1.5}}]},
        # Token ids and logprobs change the model requests.
        {"agents": [{"name": "terminus-2", "kwargs": {**MODEL_INFO_KWARGS, "collect_rollout_details": True}}]},
    ):
        assert _comparable(tmp_path, {**official, **changed}) is False, changed
    # Any extra_args (here, a changed prompt) is not the official setting.
    assert _comparable(tmp_path, official, ["--a-flag-harbor-adds-later"]) is False
    # Harbor's resolved config.json records the run: fewer attempts there is not comparable.
    assert _comparable(tmp_path, official, config={"n_attempts": 2, "agents": [_AGENT_CONFIG]}) is False


def test_parse_output_reads_harbor_resolved_config(tmp_path):
    # Harbor's config.json records the run: it says n_attempts is 5 and the agent is the oracle.
    request, wl = _one(_svc(), {"tasks": [TB]})
    native = _write_job(tmp_path, wl, _TRIALS)
    (native.parent / "config.json").write_text(json.dumps({"n_attempts": 5, "agents": [{"name": "oracle"}]}))
    ext = HarborBackend().parse_output(request, wl, tmp_path).extensions["harbor"]
    assert ext["n_attempts"] == 5 and ext["agent"] == "oracle"


def test_parse_output_other_dataset_is_not_comparable(tmp_path):
    request, wl = _one(_svc(), {"tasks": ["harbor/aime"], "args": {"n_attempts": 5}})
    trials = [_trial("p1", reward=1.0, source="aime"), _trial("p2", reward=0.0, source="aime")]
    _write_job(tmp_path, wl, trials, mean=0.5)
    detail = HarborBackend().parse_output(request, wl, tmp_path).extensions["harbor"]["datasets"]["harbor/aime"]
    assert detail["leaderboard_comparable"] is False
    assert "validated only for Terminal-Bench (terminal-bench/*)" in detail["note"]


def test_parse_output_failures(tmp_path):
    request, wl = _one(_svc(), {"tasks": [TB]})
    missing = HarborBackend().parse_output(request, wl, tmp_path)
    assert missing.status == "failed" and "result.json" in (missing.error or "")

    _write_job(tmp_path, wl, [_trial("qemu-startup", exception="EnvironmentStartTimeoutError")])
    infra = HarborBackend().parse_output(request, wl, tmp_path)
    assert infra.status == "failed"
    assert "failed on the host" in (infra.error or "") and "EnvironmentStartTimeoutError" in (infra.error or "")


def test_parse_output_keeps_the_datasets_it_read_when_one_fails(tmp_path):
    request, wl = _one(_svc(), {"tasks": [TB, "harbor/aime"]})
    _write_job(tmp_path, wl, _TRIALS)  # no aime trials
    run = HarborBackend().parse_output(request, wl, tmp_path)
    assert run.status == "failed" and "harbor/aime: no trials" in (run.error or "")
    assert [r.task for r in run.results] == [TB]
    assert list(run.extensions["harbor"]["datasets"]) == [TB]


def test_parse_output_treats_brackets_in_the_directory_as_literal(tmp_path):
    request, wl = _one(_svc(), {"tasks": [TB]})
    run_dir = tmp_path / "run[1]"
    _write_job(run_dir, wl, [_trial("fix-git", reward=1.0)], mean=1.0)
    run = HarborBackend().parse_output(request, wl, run_dir)
    assert run.status == "completed", run.error
    assert run.extensions["harbor"]["datasets"][TB]["counts"]["pass"] == 1


def test_parse_output_unfinished_job(tmp_path):
    request, wl = _one(_svc(), {"tasks": [TB]})
    _write_job(tmp_path, wl, _TRIALS, finished=False)
    run = HarborBackend().parse_output(request, wl, tmp_path)
    assert run.status == "failed" and "did not finish" in (run.error or "")


def test_n_samples_are_the_datasets_tasks_and_those_that_ran(tmp_path):
    dataset = tmp_path / "mine"
    for task in ("fix-git", "crack-7z-hash", "never-run"):
        (dataset / task).mkdir(parents=True)
        (dataset / task / "task.toml").write_text("")
    (dataset / "README.md").write_text("not a task")
    request, wl = _one(_svc(), {"tasks": [str(dataset)], "args": {"n_attempts": 2}})
    attempts = [
        _trial(task, reward=1.0, source="mine") | {"trial_name": f"{task}__{n}"}
        for task in ("fix-git", "crack-7z-hash")
        for n in range(2)
    ]
    _write_job(tmp_path, wl, attempts, mean=1.0)
    (task,) = HarborBackend().parse_output(request, wl, tmp_path).results
    assert task.n_samples == {"original": 3, "effective": 2}


def test_a_dataset_whose_tasks_cannot_be_counted_says_so_instead_of_using_the_trials_that_ran(tmp_path):
    request, wl = _one(_svc(), {"tasks": [TB]})  # a registry dataset: harbor download's directory is not here
    _write_job(tmp_path, wl, _TRIALS, tasks_on_disk=False)
    counted = r"could not count the tasks of \['terminal-bench/terminal-bench-2-1 \(read from .*datasets.*-2-1\)'\]"
    with pytest.warns(PartialResultWarning, match=counted) as caught:
        run = HarborBackend().parse_output(request, wl, tmp_path)
    (task,) = run.results
    assert task.n_samples["original"] == task.n_samples["effective"]
    assert all(type(w.message) is PartialResultWarning for w in caught)
    assert "could not count the tasks" in run.extensions["harbor"]["warning"]
    # With the dataset directory harbor download made, the count is the dataset's, and it is not mentioned.
    _write_job(tmp_path, wl, _TRIALS)
    with pytest.warns(PartialResultWarning, match="1 trial") as caught:  # the trial that failed on the host
        (task,) = HarborBackend().parse_output(request, wl, tmp_path).results
    assert not any("could not count" in str(w.message) for w in caught)
    assert task.n_samples["original"] == 5


def test_parse_output_reads_a_real_harbor_job(tmp_path):
    """``tests/data/harbor_oracle_job``: the job of the e2e ``harbor`` case (oracle agent, one local
    task) on the pinned Harbor, as that case writes it now (``jobs/<workload id>/``). The files a
    run reads are kept; this checkout's and the output directory's paths are written as ``/repo`` and ``/out``."""
    dataset = tmp_path / "harbor_dataset"
    (dataset / "hello").mkdir(parents=True)
    (dataset / "hello" / "task.toml").write_text("")
    request, wl = _one(_svc(), {"tasks": [str(dataset)], "args": {"agents": [{"name": "oracle"}]}})
    shutil.copytree(ORACLE_JOB, tmp_path / "jobs" / wl.name)
    run = HarborBackend().parse_output(request, wl, tmp_path)
    assert run.status == "completed", run.error
    (task,) = run.results
    assert [(m.name, m.value) for m in task.metrics] == [("mean", 1.0)]
    assert run.extensions["harbor"]["datasets"][str(dataset)]["counts"]["pass"] == 1
    assert run.extensions["harbor"]["agent"] == "oracle"
    assert run.backend == {"name": "harbor", "version": "0.25.0"}
    # A dataset directory is pinned by the digests Harbor recorded for its tasks.
    digest = "sha256:4e1e65b2e18556042bd3ad126211e04e618fc36838a79adbbd6490e9e5ac6782"
    benchmark = run.observed_pins[Layer.BENCHMARK]
    assert benchmark == Pin.combined(PinKind.DIGEST, {"harbor_dataset/hello": digest}, tasks=benchmark.detail["tasks"])
    assert benchmark.detail["items"] == {"harbor_dataset/hello": digest}


def test_harbor_models_accept_generated_config_and_fixtures(tmp_path):
    job_config = _import_harbor("harbor.models.job.config")
    from harbor.models.job.result import JobResult
    from harbor.models.trial.result import TrialResult

    request, wl = _one(
        _svc(),
        {
            "tasks": [TB],
            "args": {
                "n_attempts": 5,
                "agents": [{**TERMINUS, "env": {"FOO": "1"}}],
                "environment": {"type": "docker"},
                "exclude_task_names": ["qemu-*"],
            },
        },
    )
    run = _inv(request, wl, tmp_path).phases[1]
    job = job_config.JobConfig.model_validate(_job(run))
    assert job.agents[0].model_name == "hosted_vllm/Qwen3-8B"
    assert job.agents[0].env == {"FOO": "1"}
    (dataset,) = job.datasets
    assert dataset.path == tmp_path / "datasets" / SOURCE
    assert dataset.exclude_task_names == ["qemu-*"]
    from harbor.llms.utils import validate_hosted_vllm_model_config

    canonical, _ = validate_hosted_vllm_model_config(job.agents[0].model_name, job.agents[0].kwargs["model_info"])
    assert canonical == "Qwen3-8B"
    with pytest.raises(ValueError, match="exactly one '/'"):
        validate_hosted_vllm_model_config("hosted_vllm/Qwen/Qwen3-8B", MODEL_INFO)
    for trial in _TRIALS:
        TrialResult.model_validate(trial)
    parsed = JobResult.model_validate(_job_result(_TRIALS))
    assert parsed.stats.evals[f"terminus-2__Qwen3-8B__{SOURCE}"].n_trials == 3
    for path in ORACLE_JOB.glob("*/result.json"):
        TrialResult.model_validate_json(path.read_text())
    JobResult.model_validate_json((ORACLE_JOB / "result.json").read_text())


def test_harbor_resolves_the_api_key_reference_from_the_run_env(tmp_path, monkeypatch):
    job_config = _import_harbor("harbor.models.job.config")
    from harbor.utils.env import resolve_env_vars

    agent = MINI_AGENT
    request, wl = _one(_svc(api_key="sk-secret"), {"tasks": [TB], "args": {"agents": [agent]}})
    run = _inv(request, wl, tmp_path).phases[1]
    job = job_config.JobConfig.model_validate(_job(run))
    monkeypatch.setenv("HOSTED_VLLM_API_KEY", run.env["HOSTED_VLLM_API_KEY"])
    assert resolve_env_vars(job.agents[0].env)["OPENAI_API_KEY"] == "sk-secret"


# --- through the orchestrator ---------------------------------------------------------

# A stand-in for Harbor's interpreter: ``<it> -c <code> download|run ...``. ``download`` makes the
# dataset directory; ``run`` reads the job.yaml it is given, from the workdir it runs in, and
# writes a finished job with one passing trial per dataset, as Harbor lays it out.
_STUB = """\
import json, os, sys

if sys.argv[1] == "-c" and "harbor.cli.main" not in sys.argv[2]:  # quark-eval probes an override first
    if "importlib.metadata" in sys.argv[2]:  # ... and asks which version of Harbor it has
        print("stub")
    else:
        exec(sys.argv[2])
    sys.exit(0)
from pathlib import Path
import yaml

args = sys.argv[3:]
if args[0] == "download":
    Path(args[args.index("--output-dir") + 1], args[1].split("@")[0].split("/")[-1]).mkdir(parents=True)
    sys.exit(0)
assert args[:2] == ["run", "--config"], args
job = yaml.safe_load(Path(args[2]).read_text())
Path("argv.json").write_text(json.dumps(args))
job_dir = Path(job["jobs_dir"]) / job["job_name"]
evals = {}
for dataset in job["datasets"]:
    source = Path(dataset["path"]).name
    assert Path(dataset["path"]).is_dir(), dataset
    trial = job_dir / f"t__{source}"
    trial.mkdir(parents=True)
    (trial / "result.json").write_text(json.dumps({
        "trial_name": trial.name, "source": source,
        "verifier_result": {"rewards": {"reward": 1.0}}, "exception_info": None,
    }))
    evals[f"oracle__{source}"] = {"metrics": [{"mean": 1.0}], "pass_at_k": {}}
(job_dir / "result.json").write_text(json.dumps({"finished_at": "now", "stats": {"evals": evals}}))
(job_dir / "lock.json").write_text(json.dumps({"harbor": {"version": "stub"}}))
"""


def test_a_workload_runs_end_to_end_with_a_stub_harbor(tmp_path, monkeypatch):
    from quark_eval.orchestrator import RunOrchestrator

    stub = tmp_path / "bin" / "python"
    stub.parent.mkdir()
    stub.write_text(f"#!{sys.executable}\n{_STUB}")
    stub.chmod(0o755)
    monkeypatch.setenv("QUARK_EVAL_HARBOR_PYTHON", str(stub))
    local = tmp_path / "hello"
    local.mkdir()
    out = tmp_path / "out"
    request, wl = _one(
        _svc(),
        {"tasks": [TB, str(local)], "args": {"agents": [{"name": "oracle"}], "yes": True}},
    )
    request.output_dir = str(out)
    orchestrator = RunOrchestrator()
    result = orchestrator.run(orchestrator.plan(request))
    (run,) = result.runs
    assert run.status == "completed", run.error
    assert [(r.task, r.metrics[0].name, r.metrics[0].value) for r in run.results] == [
        (TB, "mean", 1.0),
        (str(local), "mean", 1.0),
    ]
    workdir = Path(run.extensions["harbor"]["job_dir"]).parents[1]
    assert workdir == request.workdir_for(wl)
    # args.yes reaches the run, after the job.yaml; the workdir is Harbor's cwd.
    argv = json.loads((workdir / "argv.json").read_text())
    assert argv[-1] == "--yes" and argv[1] == "--config"
    # The registry dataset has no @ref, so the benchmark is unpinned; the stub's interpreter is the user's own.
    pins = run.provenance["pins"]
    assert pins["benchmark"]["kind"] == "unpinned" and "tasks" in pins["benchmark"]["detail"]
    assert pins["agent"] == {"kind": "unpinned", "reason": HarborPins.USERS_INTERPRETER}
    assert pins["images"] == {"kind": "unpinned", "reason": HarborPins.IMAGES}
    assert run.extensions["harbor"]["datasets"][TB]["leaderboard_comparable"] is False


# --- mini-swe-agent: Terminal-Bench 4.0 ------------------------------------------------

MINI_CONFIG = {
    "agent": {"step_limit": 500},
    "model": {"model_kwargs": {"temperature": 1.0, "top_p": 0.95, "timeout": 3600}},
}
TB4 = "terminal-bench/terminal-bench@4.0.0"
MINI = {"name": "mini-swe-agent", "kwargs": {"version": "2.4.6", "config": MINI_CONFIG}}


@pytest.mark.parametrize(
    ("agent", "reason"),
    [
        ({"base_url": "http://other/v1"}, "'base_url' is set by quark-eval"),
        ({"model_api_key_name": "OTHER_KEY"}, "'model_api_key_name' is set by quark-eval"),
        ({"skip_model_parsing": True}, "'skip_model_parsing' is set by quark-eval"),
        ({"kwargs": {"version": "2.4.6", "config_file": "/tmp/mini.yaml"}}, "'config_file' is a file outside"),
        ({"kwargs": {"version": "2.4.6", "skip_install": True}}, "'skip_install' would run whatever"),
        ({"kwargs": {"version": "2.4.6", "base_url": "http://x/v1"}}, "'base_url' is set by quark-eval"),
        ({"kwargs": {"version": "2.4.6", "config": {"model": {"model_name": "openai/x"}}}}, "config.model.model_name"),
        ({"kwargs": {"version": "2.4.6", "config": {"model": {"model_class": "openrouter"}}}}, "model_class"),
        (
            {"kwargs": {"version": "2.4.6", "config": {"model": {"model_kwargs": {"api_base": "http://x/v1"}}}}},
            "model_kwargs.api_base",
        ),
        (
            {"kwargs": {"version": "2.4.6", "config": {"model": {"model_kwargs": {"api_key": "k"}}}}},
            "model_kwargs.api_key",
        ),
        (
            {"kwargs": {"version": "2.4.6", "config": {"model": {"model_kwargs": {"extra_body": {"model": "x"}}}}}},
            "model_kwargs.model",
        ),
    ],
)
def test_mini_swe_agent_cannot_change_the_model_or_endpoint(agent, reason):
    request, wl = _one(_svc(), {"tasks": [TB4], "args": {"agents": [{"name": "mini-swe-agent", **agent}]}})
    with pytest.raises(ValueError, match="invalid args") as err:
        _check(wl)
    assert reason in str(err.value)


def test_mini_swe_agent_limits_and_sampling_reach_job_yaml(tmp_path):
    args = {
        "n_attempts": 3,
        "agents": [{**MINI, "override_setup_timeout_sec": 1800, "model_api_format": "openai_chat_completions"}],
    }
    request, wl = _one(_svc(url="http://10.0.0.5:8000/v1"), {"tasks": [TB4], "args": args})
    _check(wl)
    run = _inv(request, wl, tmp_path).phases[-1]
    agent = _job(run)["agents"][0]
    assert agent["kwargs"] == {"version": "2.4.6", "config": MINI_CONFIG}
    assert agent["override_setup_timeout_sec"] == 1800
    assert agent["model_api_format"] == "openai_chat_completions"
    assert agent["env"]["OPENAI_BASE_URL"] == "http://10.0.0.5:8000/v1"


def test_terminal_bench_4_run_is_not_leaderboard_comparable(tmp_path):
    request, wl = _one(
        _svc(url="http://10.0.0.5:8000/v1"), {"tasks": [TB4], "args": {"n_attempts": 3, "agents": [MINI]}}
    )
    args = HarborArgs.parse(wl)
    resolved = {"n_attempts": 3, "agents": [{"name": "mini-swe-agent"}]}
    assert LeaderboardPolicy(resolved, args, []).comparable(HarborDataset(TB4)) is False


def test_terminal_bench_4_job_yaml_is_accepted_by_harbor(tmp_path):
    config = _import_harbor("harbor.models.job.config")
    args = {
        "n_attempts": 3,
        "n_concurrent_trials": 8,
        "exclude_task_names": ["jax-speedrun-gpu", "fp8-rmsnorm-gemm", "math-eval-grader"],
        "environment": {"override_memory_mb": 32768, "override_storage_mb": 102400},
        "agents": [{**MINI, "override_setup_timeout_sec": 1800}],
    }
    request, wl = _one(_svc(url="http://10.0.0.5:8000/v1"), {"tasks": [TB4], "args": args})
    job = config.JobConfig.model_validate(_job(_inv(request, wl, tmp_path).phases[-1]))
    assert job.n_attempts == 3 and job.agents[0].override_setup_timeout_sec == 1800
    assert job.datasets[0].exclude_task_names == ["jax-speedrun-gpu", "fp8-rmsnorm-gemm", "math-eval-grader"]


def test_mini_swe_agent_installs_nothing_quark_eval_writes(tmp_path):
    request, wl = _one(_svc(url="http://10.0.0.5:8000/v1"), {"tasks": [TB4], "args": {"agents": [MINI]}})
    run = _inv(request, wl, tmp_path).phases[-1]
    assert [p.name for p in run.generated_files] == ["job.yaml", HarborJob.HOST_GATEWAY_COMPOSE]
    job = _job(run)
    assert "mounts" not in job.get("environment", {}) and "UV_CONSTRAINT" not in job["agents"][0]["env"]
    # A user's own mounts are kept as given.
    mine = {"type": "bind", "source": "/data", "target": "/data"}
    request, wl = _one(
        _svc(url="http://10.0.0.5:8000/v1"),
        {"tasks": [TB4], "args": {"agents": [MINI], "environment": {"mounts": [mine]}}},
    )
    assert _job(_inv(request, wl, tmp_path).phases[-1])["environment"]["mounts"] == [mine]


def test_the_result_says_what_is_not_pinned(tmp_path):
    request, wl = _one(_svc(url="http://10.0.0.5:8000/v1"), {"tasks": [TB4, TB], "args": {"agents": [MINI]}})
    declared = HarborBackend().pins(request, wl)
    assert declared[Layer.BENCHMARK] == Pin.unpinned(HarborPins.NO_REF.format(datasets=[TB]))
    assert declared[Layer.AGENT] == Pin.unpinned(HarborPins.INSTALLED, version_requested="2.4.6")
    assert declared[Layer.IMAGES] == Pin.unpinned(HarborPins.IMAGES)
    trials = [{**t, "agent_info": {"name": "mini-swe-agent", "version": "2.4.6"}} for t in _TRIALS]
    trials += [{**t, "source": "terminal-bench", "trial_name": "t4__x"} for t in trials[:1]]
    _write_job(tmp_path, wl, trials)
    observed = HarborBackend().parse_output(request, wl, tmp_path).observed_pins
    assert observed[Layer.AGENT] == Pin.unpinned(HarborPins.INSTALLED, version_installed=["2.4.6"])
    assert declared[Layer.AGENT].merged(observed[Layer.AGENT]).detail == {
        "version_requested": "2.4.6",
        "version_installed": ["2.4.6"],
    }


@pytest.mark.parametrize(
    ("tasks", "kind", "value"),
    [
        ([f"{TB}@v2.1.0"], PinKind.REF, f"{TB}@v2.1.0"),
        (
            [f"{TB}@v2.1.0", f"{TB4}"],
            PinKind.REF,
            Pin.combined(PinKind.REF, {f"{TB}@v2.1.0": f"{TB}@v2.1.0", TB4: TB4}).value,
        ),
        (["/abs/mine"], PinKind.DIGEST, None),
        (["/abs/mine", "/abs/other"], PinKind.DIGEST, None),
        ([f"{TB}@v2.1.0", "/abs/mine"], PinKind.RECORDED, None),
        ([TB, "/abs/mine"], PinKind.UNPINNED, None),
    ],
)
def test_the_benchmark_pin_follows_how_each_dataset_is_named(tasks, kind, value):
    _, wl = _one(_svc(), {"tasks": tasks, "args": {"agents": [{"name": "oracle"}]}})
    pin = HarborPins(HarborArgs.parse(wl), [HarborDataset(task) for task in wl.tasks]).benchmark()
    assert (pin.kind, pin.value) == (kind, value)


def test_an_agent_in_harbors_process_is_pinned_by_the_backends_lock():
    _, wl = _one(_svc(), {"tasks": [TB], "args": {"agents": [{"name": "oracle"}]}})
    pins = HarborPins(HarborArgs.parse(wl), [HarborDataset(TB)], "sha256:abc", "0.25.0").declared()
    assert pins[Layer.AGENT] == Pin.lock("sha256:abc", agent="oracle", package="harbor", version="0.25.0")


def test_bundled_terminal_bench_4_config_builds_with_mini_swe_agent(tmp_path):
    request = EvalRequest.load(str(Path(__file__).resolve().parents[1] / "examples/harbor_terminal_bench_4_0.yaml"))
    (wl,) = request.workloads
    HarborBackend().check(wl, None)
    agent = _job(_inv(request, wl, tmp_path).phases[-1])["agents"][0]
    assert agent["name"] == "mini-swe-agent" and agent["kwargs"]["version"] == MINI["kwargs"]["version"]


def test_harbor_refuses_to_run_in_a_container_of_its_own(tmp_path, monkeypatch):
    # The container customization design (section 4.2): Harbor starts its trial containers on the
    # host's daemon through docker compose, which a backend's own container does not reach.
    from quark_eval.orchestrator import RunOrchestrator

    monkeypatch.setattr(HarborBackend, "unsupported_hosts", {})  # the runtime's refusal, on Windows too
    request = EvalRequest.model_validate(
        {
            "output_dir": str(tmp_path / "out"),
            "workloads": [
                {
                    "id": "w",
                    "backend": "harbor",
                    "tasks": ["terminal-bench@2.0"],
                    "runtime": {"kind": "docker", "image": "python:3.12-slim"},
                }
            ],
        }
    )
    with pytest.raises(UnsupportedError, match=r"backend 'harbor' cannot run in runtime.kind 'docker': Harbor starts"):
        RunOrchestrator().plan(request)
    assert HarborBackend().describe()["unsupported_runtimes"] == HarborBackend.unsupported_runtimes
