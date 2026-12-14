# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""swe-bench backend: pinned dataset, mini-swe-agent's runner, then the official harness."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest
import yaml

from quark_eval import Evaluator
from quark_eval.backend import Invocation, Phase
from quark_eval.backends import swebench as swe
from quark_eval.backends.swebench import SweBenchBackend
from quark_eval.backends.swebench._steps import Steps
from quark_eval.config import EvalRequest
from quark_eval.endpoint import ServedEndpoint
from quark_eval.envs import Venv, VenvCache
from quark_eval.errors import ConfigError, UnsupportedError, UnvalidatedArgsWarning
from quark_eval.host import Host
from quark_eval.orchestrator import RunOrchestrator, _with_extra_args
from quark_eval.pins import Layer, Pin, PinKind
from quark_eval.registry import BackendRegistry

from .utils.tree import TREE

# A test that runs the backend's steps for real skips where the backend does not run, through its
# own declaration, as the planner refuses it there.
_RUNS_HERE = pytest.mark.skipif(
    Host.current().name in SweBenchBackend.unsupported_hosts,
    reason=f"swe-bench does not run on {Host.current().name} (unsupported_hosts)",
)

ROOT = TREE.root
FIXTURES = Path(__file__).parent / "fixtures" / "swebench"  # from a real gold run (CI e2e)


@pytest.fixture(autouse=True)
def _managed_venv(monkeypatch):
    """The backend runs from quark-eval's own venv, as for a user; nothing here builds it."""
    monkeypatch.delenv("QUARK_EVAL_SWE_BENCH_PYTHON", raising=False)


def _run_id(workdir: Path, task: str = "lite") -> str:
    return swe.SweBenchRun.run_id(task, workdir)


def _python() -> str:
    return str(SweBenchBackend().native_env().python)


def _svc(**engine):
    return {"engine": {"type": "api", "url": "http://h:8000/v1/chat/completions", "id": "Qwen3-8B", **engine}}


def _one(args=None, tasks=("lite",), extra_args=(), service=None, output_dir=None, served=True):
    """One swe-bench workload on a service ``m``; ``served=False``: on none (eval.gold, eval.predictions)."""
    workload = {
        "runtime": {"kind": "subprocess"},
        "backend": "swe-bench",
        "tasks": list(tasks),
        "args": args or {},
        "extra_args": list(extra_args),
    }
    if served:
        workload["service"] = "m"
    request = EvalRequest.model_validate(
        {
            "services": {"m": service or _svc()} if served else {},
            "output_dir": str(output_dir or "out"),
            "workloads": [workload],
        }
    )
    return request, request.workloads[0]


def _launched(**engine):
    """A vLLM server quark-eval launches in a container."""
    return {
        "engine": {"type": "vllm", "model": "/models/Qwen3-8B", "served_model_name": "Qwen3-8B", **engine},
        "runtime": {"kind": "docker", "image": "rocm/vllm:v1"},
    }


def _check(request, wl):
    SweBenchBackend().check(wl, request.service_for(wl))


def _phases(tmp_path, **kwargs):
    kwargs.setdefault("served", not ({"gold", "predictions"} & set(kwargs.get("args", {}).get("eval", {}))))
    request, wl = _one(**kwargs)
    _check(request, wl)
    return SweBenchBackend().build_invocation(request, wl, tmp_path).phases


def _tail(phase: Phase) -> list[str]:
    """The argv after the interpreter and its -m module or -c code."""
    return phase.argv[3:]


def test_registered_and_pins_both_tools():
    assert "swe-bench" in BackendRegistry().available()
    backend = SweBenchBackend()
    assert backend.capabilities().needs_url is False  # only the agent needs a service
    assert backend.lock == Path(swe.__file__).parent
    pyproject = (backend.lock / "pyproject.toml").read_text()
    assert '"mini-swe-agent==' in pyproject and '"swebench==' in pyproject
    assert backend.describe()["pinned"].startswith("swebench ")


def test_guard_dataset_agent_eval_then_images_per_task(tmp_path):
    guard, download, agent, check, again, final, grade, images = _phases(tmp_path)
    repo, revision = swe._DATASETS["lite"]
    step = [_python(), str(swe._STEPS)]
    run_id = _run_id(tmp_path)
    assert guard.argv[:4] == [*step, "guard", "runs/lite"]
    assert guard.argv[-2:] == [f"logs/run_evaluation/{run_id}", "0"]
    assert download.argv == [*step, "dataset", repo, revision, "runs/lite/dataset", "test"]
    assert images.argv == [*step, "images", "runs/lite", "runs/lite/dataset", "test", run_id]
    assert agent.argv[1:3] == ["-m", "minisweagent.run.benchmarks.swebench"]
    phases = (guard, download, agent, check, again, final, grade, images)
    assert [p.takes_extra_args for p in phases] == [False, False, True, False, True, False, False, False]
    # The agent runs once more for what it ended on an exception; the second check fails what failed again.
    assert check.argv == [*step, "check-agent", "runs/lite", "retry"]
    assert again.argv == agent.argv and again.env == agent.env
    assert final.argv == [*step, "check-agent", "runs/lite", "final"]
    assert _tail(agent) == [
        "--subset",
        "runs/lite/dataset",
        "--split",
        "test",
        "--output",
        "runs/lite/agent",
        "--model",
        "openai/Qwen3-8B",
        "-c",
        "swebench.yaml",
        "-c",
        "model.model_kwargs.api_base=http://h:8000/v1",
        "-c",
        "model.cost_tracking=ignore_errors",
    ]
    assert grade.argv[1:3] == ["-c", swe._HARNESS_MAIN]
    assert _tail(grade) == [
        "eval",
        "runs/lite/dataset",
        "--split",
        "test",
        "--predictions",
        "runs/lite/agent/preds.json",
        "--run-id",
        run_id,
        "--report-dir",
        "runs/lite/grade",
    ]


def test_every_task_pins_its_dataset_to_a_commit():
    assert set(swe._DATASETS) == {"lite", "verified", "full", "multimodal", "multilingual"}
    for repo, revision in swe._DATASETS.values():
        assert repo.startswith("SWE-bench/") and len(revision) == 40


def test_two_tasks_run_in_order_with_their_own_dirs(tmp_path):
    phases = _phases(tmp_path, tasks=("lite", "verified"))
    assert len(phases) == 16
    assert "runs/verified/dataset" in phases[9].argv and _run_id(tmp_path, "verified") in phases[14].argv


def test_a_task_is_never_a_folder_of_the_working_directory(tmp_path):
    # A folder named after the task could shadow a dataset id the tools resolve (an existing
    # local path wins): everything a task makes is under the fixed runs/ folder.
    request, wl = _one(tasks=("lite", "verified"))
    invocation = SweBenchBackend().build_invocation(request, wl, tmp_path)
    assert invocation.output_glob == "runs/*/grade/*.json"
    paths = [arg for phase in invocation.phases for arg in (*phase.argv, phase.output_glob or "")]
    named_after_a_task = [p for p in paths if p.split("/")[0] in swe._DATASETS and "/" in p]
    assert named_after_a_task == []
    assert any(p.startswith("runs/lite/") for p in paths) and any(p.startswith("runs/verified/") for p in paths)


def test_instance_reaches_both_tools_and_split_is_shared(tmp_path):
    args = {"instance": ["a__b-1", "c.d__e-2"], "split": "dev"}
    _, _, agent, _, _, _, grade, _ = _phases(tmp_path, args=args)
    assert agent.argv[agent.argv.index("--filter") + 1] == r"^(a__b\-1|c\.d__e\-2)$"
    assert agent.argv[agent.argv.index("--split") + 1] == "dev"
    assert grade.argv[grade.argv.index("--split") + 1] == "dev"
    assert _tail(grade)[-4:] == ["--instance", "a__b-1", "--instance", "c.d__e-2"]


def test_agent_and_eval_options_reach_their_command(tmp_path):
    args = {
        "workers": 4,
        "shuffle": True,
        "redo-existing": True,
        "model-class": "litellm",
        "config": ["swebench.yaml", "agent.step_limit=100", "model.model_kwargs.temperature=0.0"],
        "eval": {"workers": 8, "timeout": 900, "task-repo": "/repo", "open-file-limit": 8192},
    }
    _, _, agent, _, _, _, grade, _ = _phases(tmp_path, args=args)
    tail = " ".join(_tail(agent))
    assert "--workers 4 --shuffle --redo-existing --model-class litellm" in tail
    assert "-c swebench.yaml -c agent.step_limit=100 -c model.model_kwargs.temperature=0.0 -c model" in tail
    assert " ".join(_tail(grade)).endswith("--workers 8 --timeout 900 --task-repo /repo --open-file-limit 8192")


def test_gold_and_predictions_grade_without_the_agent(tmp_path):
    _, _, grade, _ = _phases(tmp_path, args={"eval": {"gold": True}})
    assert "--gold" in grade.argv and "--predictions" not in grade.argv
    _, _, grade, _ = _phases(tmp_path, args={"eval": {"predictions": "mine/preds.jsonl"}})
    assert grade.argv[grade.argv.index("--predictions") + 1] == "mine/preds.jsonl"
    with pytest.raises(ValueError, match="gold or predictions, not both"):
        _phases(tmp_path, args={"eval": {"gold": True, "predictions": "x.json"}})


def test_the_agent_needs_a_service_and_gold_and_predictions_need_none():
    request, wl = _one(served=False)
    with pytest.raises(ConfigError, match=r"requires a served endpoint for the agent.*eval\.gold or eval\.predictions"):
        _check(request, wl)
    for source in ({"gold": True}, {"predictions": "mine/preds.json"}):
        request, wl = _one(args={"eval": source}, served=False)
        _check(request, wl)
        assert request.endpoint_for(wl) is None


@pytest.mark.parametrize("source", [{"gold": True}, {"predictions": "mine/preds.json"}])
@pytest.mark.parametrize(
    "option",
    [
        {"workers": 2},
        {"shuffle": False},
        {"model-class": "litellm_textbased"},
        {"config": ["swebench.yaml"]},
    ],
)
def test_an_agent_option_is_refused_when_the_agent_is_left_out(source, option):
    (name,) = option
    which = "eval.gold" if "gold" in source else "eval.predictions"
    request, wl = _one(args={**option, "eval": source}, served=False)
    with pytest.raises(ConfigError, match=rf"args\.{name} is ignored: {which} leaves the agent out"):
        _check(request, wl)


def test_a_service_or_extra_args_are_refused_when_the_agent_is_left_out():
    request, wl = _one(args={"eval": {"gold": True}})  # names the service m
    with pytest.raises(ConfigError, match=r"service 'm' is ignored: eval\.gold leaves the agent out"):
        _check(request, wl)
    request, wl = _one(args={"eval": {"predictions": "p.json"}}, extra_args=["--x"], served=False)
    with pytest.raises(ConfigError, match=r"extra_args are ignored: eval\.predictions leaves the agent out"):
        _check(request, wl)
    # What the grade does take still goes through, with the options both phases share.
    request, wl = _one(args={"eval": {"gold": True, "workers": 1}, "instance": ["a"], "split": "dev"}, served=False)
    _check(request, wl)


def test_api_key_only_in_the_agent_env_and_provider_from_source(tmp_path):
    _, _, agent, *_ = _phases(tmp_path, service=_svc(api_key="sk-secret"))
    assert agent.env == {"OPENAI_API_KEY": "sk-secret"}
    assert "sk-secret" not in " ".join(agent.argv)
    _, _, agent, *_ = _phases(tmp_path, service=_svc(source="hosted_vllm"))
    assert agent.env == {"HOSTED_VLLM_API_KEY": "EMPTY"}
    assert agent.argv[agent.argv.index("--model") + 1] == "hosted_vllm/Qwen3-8B"


def test_the_shell_cannot_change_the_run(tmp_path):
    # mini-swe-agent's global .env, its global limits from the environment, and the prepared
    # dataset copy are all kept with the run; a workload's env (in the config) still wins.
    request, wl = _one()
    inv = SweBenchBackend().build_invocation(request, wl, tmp_path)
    assert inv.env == {
        "MSWEA_GLOBAL_CONFIG_DIR": str((tmp_path / ".mini-swe-agent").absolute()),
        "MSWEA_CONFIG_DIR": str(tmp_path.absolute()),
        "MSWEA_GLOBAL_COST_LIMIT": "0",
        "MSWEA_GLOBAL_CALL_LIMIT": "0",
        "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT": "10",
        "HF_DATASETS_CACHE": str((tmp_path / ".hf-datasets").absolute()),
    }
    assert inv.services == [] and inv.cwd == tmp_path


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ({"subset": "lite"}, "from the workload's tasks"),
        ({"output": "x"}, "results go under output_dir"),
        ({"model": "openai/x"}, "from the workload's service"),
        ({"filter": "a"}, "select instances with `instance`"),
        ({"slice": "0:5"}, "select instances with `instance`"),
        ({"limit": 5}, "not a SWE-bench option"),
        ({"eval": {"run-id": "x"}}, "one run per task"),
        ({"eval": {"report-dir": "x"}}, "results go under output_dir"),
        ({"eval": {"instance": ["a"]}}, "args.instance"),
        ({"eval": {"split": "dev"}}, "args.split"),
        ({"config": ["agent.step_limit=5"]}, "start it with a config file"),
        ({"config": ["swebench.yaml", "model.model_name=x"]}, "from the workload's service"),
        ({"config": ["swebench.yaml", "model.model_kwargs.api_base=http://x"]}, "from the workload's service"),
        ({"config": ["swebench.yaml", "model.model_kwargs.base_url=http://x"]}, "from the workload's service"),
        ({"config": ["swebench.yaml", "model.model_kwargs.api_key=k"]}, "from the workload's service"),
        ({"config": ["swebench.yaml", "model.model_class=deterministic"]}, "args.model-class"),
        ({"config": ["swebench.yaml", "model.cost_tracking=default"]}, "set by quark-eval to ignore_errors"),
        ({"config": ["swebench.yaml", "agent.agent_class=my.Agent"]}, "loads custom code by import path"),
        ({"config": ["swebench.yaml", "agent.output_path=/x"]}, "per instance"),
        ({"config": ["swebench.yaml", "environment.image=other:latest"]}, "takes from the dataset"),
        ({"config": ["swebench.yaml", "environment.environment_class=local"]}, "commands run in Docker"),
        ({"config": ["swebench.yaml", "run.env_startup_command=git apply x"]}, "would not be the dataset's"),
        ({"config": ["swebench.yaml", "agent.step_limt=2"]}, "agent.step_limt is not a key of mini-swe-agent"),
        ({"config": ["swebench.yaml", "agent.step_limit =2"]}, "agent.step_limit  is not a key"),
        ({"config": ["swebench.yaml", "agent.step_limit=two"]}, "agent.step_limit: Input should be a valid integer"),
        ({"config": ["swebench.yaml", "agnet.step_limit=2"]}, "'agnet' is not a mini-swe-agent config section"),
        ({"config": ["swebench.yaml", "agent..x=2"]}, "an empty key"),
        ({"config": ["swebench.yaml", "model.action_regex=x"]}, "only with args.model-class litellm_textbased"),
        ({"config": ["swebench.yaml", "environment.exec_args=[]"]}, "environment.exec_args is not a key"),
        ({"model-class": "deterministic"}, "litellm"),
        ({"model-class": "openrouter"}, "litellm"),
        ({"model-class": "my.pkg.Model"}, "litellm"),
        ({"environment-class": "docker"}, "commands run in Docker"),
        ({"environment-class": "singularity"}, "commands run in Docker"),
        ({"eval": {"modal": True}}, "grade runs in Docker"),
    ],
)
def test_owned_and_mismatching_options_are_rejected(tmp_path, args, message):
    with pytest.raises(ValueError, match=message):
        _phases(tmp_path, args=args)


def test_config_entries_within_mini_swe_agents_sections_pass(tmp_path):
    config = [
        "swebench.yaml",
        "agent.step_limit=2",
        "agent.cost_limit=0",
        "model.model_kwargs.temperature=0.0",
        "model.model_kwargs.seed=1",
        "environment.timeout=120",
        'environment.env={"PAGER": "cat"}',
    ]
    _phases(tmp_path, args={"config": config})
    _phases(tmp_path, args={"model-class": "litellm_textbased", "config": ["swebench.yaml", "model.action_regex=x"]})


def test_unknown_mistyped_and_hyphen_spelling(tmp_path):
    with pytest.raises(ValueError, match="did you mean 'redo-existing'"):
        _phases(tmp_path, args={"redo_existing": True})
    with pytest.raises(ValueError, match="args.workers: Input should be a valid integer"):
        _phases(tmp_path, args={"workers": "4"})
    with pytest.raises(ValueError, match="task_repo|task-repo"):
        _phases(tmp_path, args={"eval": {"task_repo": "/x"}})


def test_tasks_and_service_are_required(tmp_path):
    with pytest.raises(ValueError, match="unknown task"):
        _phases(tmp_path, tasks=("lite", "pro"))
    with pytest.raises(ValueError, match="has no tasks"):
        _phases(tmp_path, tasks=())
    with pytest.raises(ValueError, match="engine.id"):
        _phases(tmp_path, service={"engine": {"type": "api", "url": "http://h/v1"}})


@pytest.mark.parametrize(
    ("token", "message"),
    [
        ("--subset", "from the workload's tasks"),
        ("-o/tmp/x", "results go under output_dir"),
        ("--model=openai/other", "from the workload's service"),
        ("-mopenai/other", "from the workload's service"),
        ("--filter", "select instances"),
        ("-w4", "set it as args.workers"),
        ("-c", "set it as args.config"),
        ("--redo-existing", "set it as args.redo-existing"),
    ],
)
def test_extra_args_cannot_set_what_args_or_quark_eval_own(token, message):
    request, wl = _one(extra_args=[token, "x"])
    with pytest.raises(ValueError, match=message):
        _check(request, wl)


def test_extra_args_go_to_the_agent_only(tmp_path):
    request, wl = _one(extra_args=["--brand-new", "1"])
    _check(request, wl)
    phases = _with_extra_args(wl, SweBenchBackend().build_invocation(request, wl, tmp_path)).phases
    # Both runs of the agent (the first, and the one for what it ended on an exception), nothing else.
    assert [p.argv[-2:] == ["--brand-new", "1"] for p in phases] == [
        False,
        False,
        True,
        False,
        True,
        False,
        False,
        False,
    ]


def test_register_extensions_is_a_no_op():
    inv = Invocation(phases=[Phase(argv=["stay"])])
    assert SweBenchBackend().register_extensions(None, inv) is inv


def test_shipped_example_loads_and_builds(tmp_path):
    raw = yaml.safe_load((ROOT / "examples" / "swebench_lite.yaml").read_text())
    request = EvalRequest.model_validate(raw)
    wl = request.workloads[0]
    _check(request, wl)
    assert len(SweBenchBackend().build_invocation(request, wl, tmp_path).phases) == 8


def test_windows_is_refused_with_the_reason():
    assert set(SweBenchBackend.unsupported_hosts) == {"Windows"}
    assert "resource" in SweBenchBackend.unsupported_hosts["Windows"]


def test_a_swe_bench_workload_on_windows_is_refused_before_any_work(monkeypatch, tmp_path):
    here = Host.current()
    windows = type("PretendWindows", (type(here),), {"name": "Windows"})()  # this machine, said to be Windows
    monkeypatch.setattr(Host, "current", staticmethod(lambda: windows))

    def no_process(*a, **kw):
        raise AssertionError(f"started a process: {a}")

    monkeypatch.setattr(subprocess, "run", no_process)
    monkeypatch.setattr(subprocess, "Popen", no_process)
    request, _ = _one(output_dir=tmp_path / "out")
    with pytest.raises(ConfigError, match="backend 'swe-bench' does not run on Windows: the SWE-bench harness imports"):
        Evaluator().plan(request)
    assert not (tmp_path / "out").exists()


# --- a server quark-eval launches ------------------------------------------------------------


def test_a_launched_server_is_reached_at_the_endpoint_its_runtime_hands_over(tmp_path):
    request, wl = _one(service=_launched(api_key="sk-launched"))
    _check(request, wl)
    up = request.with_endpoints(
        {"m": ServedEndpoint(url="http://127.0.0.1:41234/v1", model="Qwen3-8B", api_key="sk-launched", engine="vllm")}
    )
    _, _, agent, *_ = SweBenchBackend().build_invocation(up, up.workloads[0], tmp_path).phases
    assert "model.model_kwargs.api_base=http://127.0.0.1:41234/v1" in agent.argv
    # quark-eval launched a vLLM server, so litellm calls it as one (LiteLLM's rule).
    assert agent.argv[agent.argv.index("--model") + 1] == "hosted_vllm/Qwen3-8B"
    assert agent.env == {"HOSTED_VLLM_API_KEY": "sk-launched"}


def test_the_rerun_guard_records_the_launched_server_but_not_its_port(tmp_path):
    request, wl = _one(service=_launched())
    first = request.with_endpoints({"m": ServedEndpoint(url="http://127.0.0.1:41234/v1", model="Qwen3-8B")})
    (guard, *_) = SweBenchBackend().build_invocation(first, first.workloads[0], tmp_path).phases
    inputs = json.loads(guard.argv[guard.argv.index("guard") + 2])
    assert inputs["service"]["engine"]["model"] == "/models/Qwen3-8B"
    assert inputs["service"]["runtime"]["image"] == "rocm/vllm:v1"
    assert "41234" not in json.dumps(inputs)
    Steps.guard(tmp_path / "runs" / "lite", json.dumps(inputs), Path("logs"), redo=False)
    # The same config on another port is the same run; another model behind the same name is not.
    again = request.with_endpoints({"m": ServedEndpoint(url="http://127.0.0.1:50000/v1", model="Qwen3-8B")})
    SweBenchBackend().build_invocation(again, again.workloads[0], tmp_path)
    other, _ = _one(service=_launched(model="/models/Qwen3-8B-int4"))
    other = other.with_endpoints({"m": ServedEndpoint(url="http://127.0.0.1:41234/v1", model="Qwen3-8B")})
    with pytest.raises(ConfigError, match=r"other inputs \(service changed\)"):
        SweBenchBackend().build_invocation(other, other.workloads[0], tmp_path)


# --- parse_output -------------------------------------------------------------------------


def _report(resolved, unresolved=(), errors=(), total=None, model="openai__Qwen3-8B"):
    ids = [*resolved, *unresolved, *errors]
    return model, {
        "total_instances": total if total is not None else len(ids),
        "submitted_instances": len(ids),
        "completed_instances": len(resolved) + len(unresolved),
        "resolved_instances": len(resolved),
        "unresolved_instances": len(unresolved),
        "infra_failure_instances": 0,
        "empty_patch_instances": 0,
        "error_instances": len(errors),
        "resolved_ids": list(resolved),
        "unresolved_ids": list(unresolved),
        "infra_failure_ids": [],
        "empty_patch_ids": [],
        "error_ids": list(errors),
        "schema_version": 2,
    }


def _write(run_dir: Path, task: str, report) -> Path:
    model, body = report
    path = run_dir / "runs" / task / "grade" / f"{model}.{_run_id(run_dir, task)}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body))
    return path


def test_parse_output_is_the_harness_resolved_rate(tmp_path):
    request, wl = _one()
    path = _write(tmp_path, "lite", _report(["a"], ["b", "c"], ["d"]))
    run = SweBenchBackend().parse_output(request, wl, tmp_path)
    assert run.status == "completed", run.error
    (result,) = run.results
    assert result.task == "lite" and result.request_type == "executable_test"
    assert result.metrics[0].name == "resolved" and result.metrics[0].value == 0.25
    assert result.n_samples == {"original": 4, "effective": 4}
    ext = run.extensions["swe-bench"]
    assert ext["patches"] == "mini-swe-agent" and ext["leaderboard_comparable"] is False
    lite = ext["tasks"]["lite"]
    assert lite["resolved_ids"] == ["a"] and lite["error_ids"] == ["d"]
    assert "dataset" not in lite and "images" not in lite  # the core records them as pins
    assert run.raw_backend_output_ref == str(path)
    # What it ran from (its interpreter, both tools' versions) is the core's record, not the backend's.
    assert run.backend == {"name": "swe-bench"} and run.provenance == {}


def test_parse_output_says_how_many_instances_the_split_has(tmp_path):
    request, wl = _one(args={"instance": ["a", "b"]})
    _write(tmp_path, "lite", _report(["a"], ["b"]))
    (tmp_path / "runs" / "lite" / "dataset.json").write_text(json.dumps({"split": "test", "instances": 300}))
    run = SweBenchBackend().parse_output(request, wl, tmp_path)
    assert run.results[0].n_samples == {"original": 300, "effective": 2}


def test_parse_output_says_where_the_images_came_from_and_how_the_agent_ran(tmp_path):
    request, wl = _one(args={"model-class": "litellm_response", "eval": {"task-repo": "/repo"}})
    _write(tmp_path, "lite", _report(["a"]))
    ext = SweBenchBackend().parse_output(request, wl, tmp_path).extensions["swe-bench"]
    assert ext["tasks"]["lite"]["grader"] == {"images": "built from /repo (not pinned)"}
    assert ext["agent"] == {"model_class": "litellm_response"}
    request, wl = _one()
    ext = SweBenchBackend().parse_output(request, wl, tmp_path).extensions["swe-bench"]
    assert ext["tasks"]["lite"]["grader"] == {"images": "pulled by tag; see provenance.pins.images"}
    assert ext["agent"] == {"model_class": "litellm"}


def test_parse_output_keeps_the_harness_denominator(tmp_path):
    # Instances the harness counts but nobody submitted stay in the total: 1 of 500.
    request, wl = _one(args={"instance": ["a"]})
    _write(tmp_path, "lite", _report(["a"], total=500))
    run = SweBenchBackend().parse_output(request, wl, tmp_path)
    assert run.results[0].metrics[0].value == 1 / 500
    assert run.extensions["swe-bench"]["leaderboard_comparable"] is False


def test_parse_output_gold_and_finished_tasks_survive_a_missing_one(tmp_path):
    request, wl = _one(args={"eval": {"gold": True}}, tasks=("lite", "verified"), served=False)
    _write(tmp_path, "lite", _report(["a", "b"], model="gold"))
    run = SweBenchBackend().parse_output(request, wl, tmp_path)
    assert run.status == "failed" and "verified" in run.error
    assert [r.task for r in run.results] == ["lite"] and run.results[0].metrics[0].value == 1.0
    assert run.extensions["swe-bench"]["patches"] == "gold"
    assert run.provenance == {}


def test_parse_output_without_any_report_fails(tmp_path):
    request, wl = _one()
    run = SweBenchBackend().parse_output(request, wl, tmp_path)
    assert run.status == "failed" and "no swebench report for lite" in run.error and not run.results


def test_brackets_in_the_output_dir_are_literal(tmp_path):
    run_dir = tmp_path / "run[1]"
    request, wl = _one()
    _write(run_dir, "lite", _report(["a"]))
    assert SweBenchBackend().parse_output(request, wl, run_dir).status == "completed"


def test_parse_output_reads_a_real_harness_report(tmp_path):
    # The harness's own files from a CI gold run: pytest-dev__pytest-5227 resolved.
    shutil.copytree(FIXTURES, tmp_path, dirs_exist_ok=True)
    # The harness names its files after the run id, which carries the workload's directory: the
    # CI run's id (quark-lite) is this directory's here.
    (tmp_path / "runs/lite/grade/gold.quark-lite.json").rename(
        tmp_path / f"runs/lite/grade/gold.{_run_id(tmp_path)}.json"
    )
    (tmp_path / "logs/run_evaluation/quark-lite").rename(tmp_path / "logs/run_evaluation" / _run_id(tmp_path))
    request, wl = _one(args={"instance": ["pytest-dev__pytest-5227"], "eval": {"gold": True}}, served=False)
    run = SweBenchBackend().parse_output(request, wl, tmp_path)
    assert run.status == "completed", run.error
    assert run.results[0].metrics[0].value == 1.0 and run.results[0].n_samples == {"original": 1, "effective": 1}
    lite = run.extensions["swe-bench"]["tasks"]["lite"]
    assert lite["resolved_ids"] == ["pytest-dev__pytest-5227"] and lite["error_ids"] == []
    assert Path(lite["logs"]).joinpath("gold", "pytest-dev__pytest-5227", "report.json").is_file()


def _images(tmp_path, digests, args=None):
    """The images pin parse_output observes for a lite run whose images.json holds ``digests``."""
    request, wl = _one(args=args)
    _write(tmp_path, "lite", _report(["a"]))
    record = {name: {"image": f"swebench/sweb.eval.x86_64.{name}:latest", "digest": d} for name, d in digests.items()}
    (tmp_path / "runs" / "lite" / "images.json").write_text(json.dumps(record))
    return SweBenchBackend().parse_output(request, wl, tmp_path).observed_pins[Layer.IMAGES]


def test_parse_output_observes_the_image_digests(tmp_path):
    digests = {"a": "swebench/sweb.eval@sha256:1", "b": "sha256:2"}  # a loaded image has only its id
    assert _images(tmp_path, digests) == Pin.combined(PinKind.DIGEST, digests)


def test_an_image_not_found_locally_makes_the_images_recorded(tmp_path):
    pin = _images(tmp_path, {"a": "sha256:1", "b": None})
    assert pin.kind is PinKind.RECORDED and "not every graded instance" in pin.reason
    assert pin.detail == {"items": {"a": "sha256:1"}, "missing": ["b"]}


def test_no_recorded_image_leaves_the_images_unpinned(tmp_path):
    assert _images(tmp_path, {}).kind is PinKind.UNPINNED


def test_built_images_are_recorded_not_pinned(tmp_path):
    pin = _images(tmp_path, {"a": "sha256:1"}, args={"eval": {"task-repo": "/repo"}})
    assert pin.kind is PinKind.RECORDED and "built from /repo" in pin.reason


def test_pins_declare_the_dataset_commit_and_the_images():
    request, wl = _one()
    repo, revision = swe._DATASETS["lite"]
    venv = SweBenchBackend().native_env().managed_venv
    assert venv is not None and venv.lock_digest
    assert SweBenchBackend().declared_pins(request, wl) == {
        Layer.BENCHMARK: Pin.ref(f"{repo}@{revision}"),
        # The agent comes from the backend's lock: the same digest as the harness, and which agent it is.
        Layer.AGENT: Pin.lock(venv.lock_digest, package="mini-swe-agent", version="2.4.6"),
        Layer.IMAGES: Pin.digest(),
    }
    request, wl = _one(tasks=("lite", "verified"), args={"eval": {"task-repo": "/repo"}})
    pins = SweBenchBackend().declared_pins(request, wl)
    assert pins[Layer.BENCHMARK] == Pin.combined(
        PinKind.REF, {task: "{}@{}".format(*swe._DATASETS[task]) for task in ("lite", "verified")}
    )
    assert pins[Layer.IMAGES].kind is PinKind.RECORDED


def test_a_run_without_the_agent_has_no_agent_layer(tmp_path):
    request, wl = _one(args={"eval": {"gold": True}}, served=False)
    assert set(SweBenchBackend().declared_pins(request, wl)) == {Layer.BENCHMARK, Layer.IMAGES}


def test_the_agent_from_an_interpreter_of_the_users_own_is_not_pinned(monkeypatch, tmp_path):
    python = tmp_path / "bin" / "python"
    python.parent.mkdir()
    python.touch()
    monkeypatch.setenv("QUARK_EVAL_SWE_BENCH_PYTHON", str(python))
    request, wl = _one()
    agent = SweBenchBackend().declared_pins(request, wl)[Layer.AGENT]
    assert agent.kind is PinKind.UNPINNED and "QUARK_EVAL_SWE_BENCH_PYTHON" in (agent.reason or "")


def test_leaderboard_comparable_is_false_until_a_reproduction_run(tmp_path):
    request, wl = _one()
    _write(tmp_path, "lite", _report(["a"]))
    assert (
        SweBenchBackend().parse_output(request, wl, tmp_path).extensions["swe-bench"]["leaderboard_comparable"] is False
    )


# --- the rerun guard and the config files ----------------------------------------------------


def _inputs(**over):
    return json.dumps({"service": {"id": "Qwen3-8B"}, "args": {}, **over})


def test_guard_records_the_inputs(tmp_path):
    task = tmp_path / "runs" / "lite"
    Steps.guard(task, _inputs(), Path("logs"), redo=False)
    assert json.loads((task / "inputs.json").read_text())["service"] == {"id": "Qwen3-8B"}


def test_a_rerun_with_other_inputs_is_refused_before_anything_runs(tmp_path):
    request, wl = _one()
    (guard, *_) = SweBenchBackend().build_invocation(request, wl, tmp_path).phases
    Steps.guard(tmp_path / "runs" / "lite", guard.argv[guard.argv.index("guard") + 2], Path("logs"), redo=False)
    SweBenchBackend().build_invocation(request, wl, tmp_path)  # the same inputs: resume
    for service, args, env in [
        (_svc(id="Other"), None, None),
        (None, {"workers": 2}, None),
        (None, None, {"MSWEA_GLOBAL_CALL_LIMIT": "5"}),
    ]:
        other, owl = _one(service=service, args=args)
        if env:
            owl.runtime.env.update(env)
        with pytest.raises(ConfigError, match="holds a run with other inputs"):
            SweBenchBackend().build_invocation(other, owl, tmp_path)
    # A new api key is the same run: secrets are not inputs.
    keyed, kwl = _one(service=_svc(api_key="sk-new"))
    SweBenchBackend().build_invocation(keyed, kwl, tmp_path)
    redo, rwl = _one(service=_svc(id="Other"), args={"redo-existing": True})
    SweBenchBackend().build_invocation(redo, rwl, tmp_path)


def test_redo_existing_starts_the_grades_over(tmp_path):
    task = tmp_path / "runs" / "lite"
    logs = tmp_path / "logs" / "run_evaluation" / "quark-lite"
    Steps.guard(task, _inputs(), logs, redo=False)
    (task / "grade").mkdir()
    old = logs / "m" / "a"
    old.mkdir(parents=True)
    (old / "report.json").write_text("{}")
    Steps.guard(task, _inputs(service={"id": "Other"}), logs, redo=True)
    assert not (task / "grade").exists() and not logs.exists()
    assert json.loads((task / "inputs.json").read_text())["service"] == {"id": "Other"}


def test_dataset_links_the_pinned_snapshot_over_whatever_was_there(tmp_path, monkeypatch):
    snapshot = tmp_path / "hub" / "snapshots" / "b0dde109"
    snapshot.mkdir(parents=True)
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(snapshot)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=snapshot_download))
    _fake_docker_and_swebench(monkeypatch, local={}, instances=[{"instance_id": x} for x in "abc"])
    link = tmp_path / "runs" / "lite" / "dataset"
    Steps.dataset("SWE-bench/SWE-bench_Lite", "b0dde109", link, "test")  # first run: nothing there
    record = json.loads((tmp_path / "runs" / "lite" / "dataset.json").read_text())
    assert record == {"repo": "SWE-bench/SWE-bench_Lite", "revision": "b0dde109", "split": "test", "instances": 3}
    for earlier in ("link", "file", "dir"):
        link.unlink()
        if earlier == "link":
            link.symlink_to(tmp_path)
        elif earlier == "file":
            link.write_text("")
        else:
            link.mkdir()
        Steps.dataset("SWE-bench/SWE-bench_Lite", "b0dde109", link, "test")
        assert link.is_symlink() and link.resolve() == snapshot
    assert calls[0] == {"repo_id": "SWE-bench/SWE-bench_Lite", "revision": "b0dde109", "repo_type": "dataset"}


class _ImageNotFound(Exception):
    pass


def _fake_docker_and_swebench(monkeypatch, local, instances):
    def get(name):
        if name not in local:
            raise _ImageNotFound(name)
        return types.SimpleNamespace(attrs=local[name])

    client = types.SimpleNamespace(images=types.SimpleNamespace(get=get))
    docker = types.SimpleNamespace(from_env=lambda: client, errors=types.SimpleNamespace(ImageNotFound=_ImageNotFound))
    loaded = []

    def load_swebench_dataset(path, split, ids=None):
        loaded.append((path, split, ids))
        return [i for i in instances if ids is None or i["instance_id"] in ids]

    utils = types.ModuleType("swebench.harness.utils")
    utils.load_swebench_dataset = load_swebench_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "docker", docker)
    monkeypatch.setitem(sys.modules, "swebench", types.ModuleType("swebench"))
    monkeypatch.setitem(sys.modules, "swebench.harness", types.ModuleType("swebench.harness"))
    monkeypatch.setitem(sys.modules, "swebench.harness.utils", utils)
    return loaded


def test_images_records_each_graded_instance_image_and_digest(tmp_path, monkeypatch):
    task = tmp_path / "runs" / "lite"
    (task / "grade").mkdir(parents=True)
    (task / "grade" / "openai__m.quark-lite.json").write_text(json.dumps({"submitted_ids": ["a", "b", "c"]}))
    loaded = _fake_docker_and_swebench(
        monkeypatch,
        local={"img/a:latest": {"RepoDigests": ["img/a@sha256:1"]}, "img/b:latest": {"Id": "sha256:2"}},
        instances=[{"instance_id": x, "image": f"img/{x}:latest"} for x in "abc"],
    )
    Steps.images(task, "runs/lite/dataset", "test", "quark-lite")
    assert loaded == [("runs/lite/dataset", "test", ["a", "b", "c"])]
    assert json.loads((task / "images.json").read_text()) == {
        "a": {"image": "img/a:latest", "digest": "img/a@sha256:1"},  # pulled from a registry
        "b": {"image": "img/b:latest", "digest": "sha256:2"},  # built locally: no repo digest
        "c": {"image": "img/c:latest", "digest": None},  # removed since
    }


def test_images_without_a_report_or_instances(tmp_path, monkeypatch):
    task = tmp_path / "runs" / "lite"
    loaded = _fake_docker_and_swebench(monkeypatch, local={}, instances=[])
    Steps.images(task, "runs/lite/dataset", "test", "quark-lite")  # no report: nothing graded
    assert not (task / "images.json").exists()
    (task / "grade").mkdir(parents=True)
    (task / "grade" / "openai__m.quark-lite.json").write_text(json.dumps({"submitted_ids": []}))
    Steps.images(task, "runs/lite/dataset", "test", "quark-lite")
    assert loaded == [] and json.loads((task / "images.json").read_text()) == {}


def test_steps_dispatch_by_name(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(Steps, "dataset", lambda *a: seen.append(("dataset", *a)))
    monkeypatch.setattr(Steps, "images", lambda *a: seen.append(("images", *a)))
    Steps.run(["guard", str(tmp_path / "runs" / "lite"), _inputs(), str(tmp_path / "logs"), "0"])
    Steps.run(["dataset", "SWE-bench/SWE-bench_Lite", "b0dde109", "runs/lite/dataset", "test"])
    Steps.run(["images", "runs/lite", "runs/lite/dataset", "test", "quark-lite"])
    assert (tmp_path / "runs" / "lite" / "inputs.json").is_file()
    assert seen == [
        ("dataset", "SWE-bench/SWE-bench_Lite", "b0dde109", Path("runs/lite/dataset"), "test"),
        ("images", Path("runs/lite"), "runs/lite/dataset", "test", "quark-lite"),
    ]
    with pytest.raises(SystemExit, match="unknown step 'nope'"):
        Steps.run(["nope"])


def test_inputs_cover_service_args_env_dataset_and_lock(tmp_path):
    request, wl = _one(service=_svc(api_key="sk-secret"), args={"workers": 2}, extra_args=["--x"])
    wl.runtime.env.update({"MSWEA_GLOBAL_CALL_LIMIT": "5", "HF_TOKEN": "hf-secret"})
    (guard,) = [p for p in SweBenchBackend().build_invocation(request, wl, tmp_path).phases if "guard" in p.argv]
    inputs = json.loads(guard.argv[guard.argv.index("guard") + 2])
    assert inputs["service"]["engine"] == {"type": "api", "url": "http://h:8000/v1/chat/completions", "id": "Qwen3-8B"}
    assert "secret" not in guard.argv[guard.argv.index("guard") + 2]
    assert inputs["args"] == {"workers": 2} and inputs["extra_args"] == ["--x"]
    assert inputs["env"] == {"MSWEA_GLOBAL_CALL_LIMIT": "5"}
    assert inputs["tasks"] == {"lite": list(swe._DATASETS["lite"])} and len(inputs["lock"]) == 64


def test_redo_existing_reaches_the_guard(tmp_path):
    (guard, *_) = _phases(tmp_path, args={"redo-existing": True})
    assert guard.argv[-1] == "1"


@pytest.mark.parametrize(
    ("tree", "message"),
    [
        ({"model": {"model_name": "x"}}, "from the workload's service"),
        ({"model": {"model_class": "x"}}, "args.model-class"),
        ({"model": {"model_kwargs": {"api_base": "http://x"}}}, "from the workload's service"),
        ({"model": {"model_kwargs": {"base_url": "http://x"}}}, "from the workload's service"),
        ({"agent": {"step_limt": 5}}, "agent.step_limt is not a key"),
        ({"run": {"env_startup_command": "x"}}, "would not be the dataset's"),
        (["not", "a", "mapping"], "a mapping of sections"),
    ],
)
def test_a_config_file_is_checked_like_the_entries(tmp_path, tree, message):
    (tmp_path / "mine.yaml").write_text(yaml.safe_dump(tree))
    with pytest.raises(ValueError, match=f"config file mine.yaml: .*{message}"):
        _phases(tmp_path, args={"config": ["mine.yaml"]})


def test_a_config_file_with_other_settings_and_builtin_names_pass(tmp_path):
    (tmp_path / "mine.yaml").write_text(
        yaml.safe_dump({"agent": {"step_limit": 5}, "model": {"model_kwargs": {"temperature": 0}}})
    )
    _phases(tmp_path, args={"config": ["swebench.yaml", "mine.yaml"]})


# --- through the orchestrator, with a stand-in for both tools ------------------------------

_STUB = """\
import json, os, runpy, sys

argv = sys.argv[1:]
if argv[0] == "-c" and "version_info" in argv[1]:
    print(3)
elif argv[0] == "-c" and "importlib.metadata" in argv[1]:
    print("5.0.2")
elif argv[0].endswith("_steps.py") and argv[1] in ("guard", "check-agent"):
    sys.argv = argv
    runpy.run_path(argv[0], run_name="__main__")
elif argv[0].endswith("_steps.py") and argv[1] == "dataset":
    os.makedirs(argv[-2], exist_ok=True)
    json.dump({"split": argv[-1], "instances": 300}, open(os.path.join(os.path.dirname(argv[-2]), "dataset.json"), "w"))
elif argv[0].endswith("_steps.py") and argv[1] == "images":
    json.dump({"a": {"image": "i:latest", "digest": "i@sha256:1"}}, open(os.path.join(argv[2], "images.json"), "w"))
elif argv[0] == "-m":
    out = argv[argv.index("--output") + 1]
    os.makedirs(out, exist_ok=True)
    json.dump({"seen": argv}, open(os.path.join(out, "preds.json"), "w"))
    if os.environ.get("STUB_EXIT_STATUS"):  # the runner's record of how it ended each instance
        with open(os.path.join(out, "exit_statuses_1.yaml"), "w") as record:
            record.write("instances_by_exit_status:\\n  " + os.environ["STUB_EXIT_STATUS"] + ":\\n  - seen\\n")
else:
    report_dir = argv[argv.index("--report-dir") + 1]
    run_id = argv[argv.index("--run-id") + 1]
    os.makedirs(report_dir, exist_ok=True)
    body = {"total_instances": 2, "completed_instances": 2, "resolved_instances": 1, "resolved_ids": ["a"]}
    json.dump(body, open(os.path.join(report_dir, "openai__Qwen3-8B." + run_id + ".json"), "w"))
"""


def _fake_managed_venv(tmp_path: Path, monkeypatch) -> Path:
    """The managed venv of the backend, built already as far as quark-eval can tell (its ready
    marker is there), with the stand-in for both tools as its interpreter: nothing is built."""
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))
    venv = VenvCache.under(tmp_path / "cache").venv("swe-bench", SweBenchBackend.lock)
    venv.python.parent.mkdir(parents=True)
    venv.python.write_text(f"#!{sys.executable}\n{_STUB}")
    venv.python.chmod(0o755)
    (venv.path / Venv.READY).touch()
    return venv.python


@_RUNS_HERE
def test_a_run_through_the_orchestrator(tmp_path, monkeypatch):
    python = _fake_managed_venv(tmp_path, monkeypatch)
    request, wl = _one(extra_args=["--brand-new", "1"], output_dir=tmp_path / "out")
    with pytest.warns(UnvalidatedArgsWarning, match="--brand-new"):
        [run] = Evaluator().run(request).runs
    assert run.status == "completed", run.error
    assert run.results[0].metrics[0].value == 0.5
    assert run.results[0].n_samples == {"original": 300, "effective": 2}
    workdir = tmp_path / "out" / "workloads" / "swe-bench"
    seen = json.loads((workdir / "runs" / "lite" / "agent" / "preds.json").read_text())["seen"]
    assert seen[-2:] == ["--brand-new", "1"]
    assert not (workdir / "lite").exists()  # no folder named after the task
    assert run.provenance["extra_args"] == ["--brand-new", "1"]
    assert run.provenance["env_spec"] == str(python)  # the core's record of what it ran from
    assert run.provenance["environment"]["managed"] is True and "unmanaged_interpreter" not in run.provenance
    pins = run.provenance["pins"]
    assert pins["images"]["kind"] == "digest" and pins["images"]["detail"]["items"] == {"a": "i@sha256:1"}
    assert pins["benchmark"] == {"kind": "ref", "value": "{}@{}".format(*swe._DATASETS["lite"])}
    # A rerun with another service in the same directory is refused before anything runs.
    request, wl = _one(service=_svc(id="Other"), output_dir=tmp_path / "out")
    with pytest.raises(ConfigError, match="holds a run with other inputs"):
        Evaluator().run(request)


@_RUNS_HERE
def test_a_gold_run_through_the_orchestrator_needs_no_service(tmp_path, monkeypatch):
    _fake_managed_venv(tmp_path, monkeypatch)
    request, _ = _one(args={"eval": {"gold": True}}, output_dir=tmp_path / "out", served=False)
    [run] = Evaluator().run(request).runs
    assert run.status == "completed", run.error
    assert run.extensions["swe-bench"]["patches"] == "gold" and "agent" not in run.extensions["swe-bench"]
    workdir = tmp_path / "out" / "workloads" / "swe-bench"
    assert not (workdir / "runs" / "lite" / "agent").exists()


@pytest.mark.parametrize("spec", ["custom", "custom.yml", "sub/custom", "ABS/custom"])
def test_a_config_spec_is_resolved_as_mini_swe_agent_resolves_it(tmp_path, spec):
    # mini-swe-agent replaces any suffix with .yaml, so `custom` loads custom.yaml: that file is
    # the one checked, not the literal path (environment_class: local would run on the host).
    (tmp_path / "sub").mkdir()
    for name in ("custom.yaml", "sub/custom.yaml"):
        (tmp_path / name).write_text(yaml.safe_dump({"environment": {"environment_class": "local"}}))
    spec = spec.replace("ABS", str(tmp_path))
    with pytest.raises(ValueError, match=r"config file .*commands run in Docker"):
        _phases(tmp_path, args={"config": ["swebench.yaml", spec]})


def test_a_config_spec_that_is_no_file_is_a_built_in_name(tmp_path):
    _phases(tmp_path, args={"config": ["swebench", "swebench.yaml"]})


def test_the_only_service_is_not_taken_when_the_agent_is_left_out():
    # No `service:` on the workload, but one service is defined, and service_for would resolve it
    # (and quark-eval would launch it before grading).
    request = EvalRequest.model_validate(
        {
            "services": {"m": _launched()},
            "workloads": [
                {
                    "runtime": {"kind": "subprocess"},
                    "backend": "swe-bench",
                    "tasks": ["lite"],
                    "args": {"eval": {"gold": True}},
                }
            ],
        }
    )
    with pytest.raises(ConfigError, match=r"service '\(the only one defined\)' is ignored: eval\.gold"):
        _check(request, request.workloads[0])


@pytest.mark.parametrize("which", ["config", "predictions"])
def test_a_rerun_after_a_file_changed_in_place_is_refused(tmp_path, which):
    # The paths are the same, but a rerun would reuse the old predictions (config) or grades (predictions).
    (tmp_path / "mine.yaml").write_text(yaml.safe_dump({"agent": {"step_limit": 5}}))
    (tmp_path / "preds.json").write_text("{}")
    if which == "config":
        kwargs = {"args": {"config": ["swebench.yaml", "mine.yaml"]}}
    else:
        kwargs = {"args": {"eval": {"predictions": "preds.json"}}, "served": False}
    (guard, *_) = _phases(tmp_path, **kwargs)
    Steps.guard(tmp_path / "runs" / "lite", guard.argv[guard.argv.index("guard") + 2], Path("logs"), redo=False)
    _phases(tmp_path, **kwargs)  # unchanged: the same run
    changed = tmp_path / ("mine.yaml" if which == "config" else "preds.json")
    changed.write_text(changed.read_text() + "\n# edited")
    with pytest.raises(ConfigError, match=r"holds a run with other inputs \(files changed\)"):
        _phases(tmp_path, **kwargs)


def test_images_keeps_the_digest_of_a_grade_a_rerun_reused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    task = tmp_path / "runs" / "lite"
    (task / "grade").mkdir(parents=True)
    (task / "grade" / "openai__m.quark-lite.json").write_text(json.dumps({"submitted_ids": ["a", "b"]}))
    for name in "ab":
        report = tmp_path / "logs" / "run_evaluation" / "quark-lite" / "m" / name / "report.json"
        report.parent.mkdir(parents=True)
        report.write_text("{}")
        os.utime(report, (1000, 1000))  # graded in the earlier run
    instances = [{"instance_id": x, "image": f"img/{x}:latest"} for x in "ab"]
    _fake_docker_and_swebench(
        monkeypatch,
        local={f"img/{x}:latest": {"RepoDigests": [f"img/{x}@sha256:1"]} for x in "ab"},
        instances=instances,
    )
    Steps.images(task, "runs/lite/dataset", "test", "quark-lite")
    os.utime(task / "images.json", (2000, 2000))
    # The tags now point at other builds, and instance b is graded again by this run.
    _fake_docker_and_swebench(
        monkeypatch,
        local={f"img/{x}:latest": {"RepoDigests": [f"img/{x}@sha256:2"]} for x in "ab"},
        instances=instances,
    )
    os.utime(tmp_path / "logs" / "run_evaluation" / "quark-lite" / "m" / "b" / "report.json", (3000, 3000))
    Steps.images(task, "runs/lite/dataset", "test", "quark-lite")
    recorded = json.loads((task / "images.json").read_text())
    assert recorded["a"]["digest"] == "img/a@sha256:1"  # the cached grade came from that build
    assert recorded["b"]["digest"] == "img/b@sha256:2"  # regraded, so the current one


def test_redo_existing_forgets_the_recorded_images(tmp_path):
    task = tmp_path / "runs" / "lite"
    Steps.guard(task, _inputs(), tmp_path / "logs", redo=False)
    (task / "images.json").write_text("{}")
    Steps.guard(task, _inputs(), tmp_path / "logs", redo=True)
    assert not (task / "images.json").exists()


# --- an instance the agent ended on an exception ---------------------------------------------------


def _agent_dir(tmp_path: Path, preds: dict, *records: dict) -> Path:
    """A task dir as the runner leaves it: preds.json, and one exit_statuses_<time>.yaml per invocation."""
    task = tmp_path / "runs" / "lite"
    (task / "agent").mkdir(parents=True)
    (task / "agent" / "preds.json").write_text(
        json.dumps({name: {"model_patch": patch} for name, patch in preds.items()})
    )
    for number, by_status in enumerate(records, 1):
        (task / "agent" / f"exit_statuses_{1000 + number}.5.yaml").write_text(
            yaml.dump({"instances_by_exit_status": by_status}, indent=4)
        )
    return task


def test_the_models_own_endings_are_graded(tmp_path):
    ended = {status: [f"i{n}"] for n, status in enumerate(sorted(Steps.MODEL_ENDINGS))}
    task = _agent_dir(tmp_path, {i[0]: "" for i in ended.values()}, ended)
    for final in (False, True):
        Steps.check_agent(task, final=final)
    assert set(json.loads((task / "agent" / "preds.json").read_text())) == {i[0] for i in ended.values()}
    assert not (task / "agent" / "agent_errors.json").exists() and not (task / "agent" / "retried.json").exists()


def test_the_first_check_takes_what_ended_on_an_exception_out_for_the_agent_to_run_again(tmp_path, capsys):
    task = _agent_dir(
        tmp_path,
        {"a": "diff", "b": "", "c": "", "d": ""},
        {"Submitted": ["a"], "APIConnectionError": ["b", "c"], "NotFoundError": ["d"]},
    )
    Steps.check_agent(task, final=False)  # no failure yet: the agent runs once more
    assert set(json.loads((task / "agent" / "preds.json").read_text())) == {"a"}  # the second run runs b, c, d
    retried = {"b": "APIConnectionError", "c": "APIConnectionError", "d": "NotFoundError"}
    assert json.loads((task / "agent" / "retried.json").read_text()) == retried
    assert "3 of 4 instances" in capsys.readouterr().err and not (task / "agent" / "agent_errors.json").exists()


def test_what_fails_again_fails_the_workload_and_leaves_preds_for_a_rerun(tmp_path):
    task = _agent_dir(
        tmp_path,
        {"a": "diff", "b": "", "c": "", "d": ""},
        {"Submitted": ["a"], "APIConnectionError": ["b", "c"], "NotFoundError": ["d"]},
    )
    Steps.check_agent(task, final=False)
    # The second run: b recovered, c and d ended on an exception again.
    preds = json.loads((task / "agent" / "preds.json").read_text())
    preds.update({name: {"model_patch": "diff" if name == "b" else ""} for name in "bcd"})
    (task / "agent" / "preds.json").write_text(json.dumps(preds))
    (task / "agent" / "exit_statuses_1009.5.yaml").write_text(
        yaml.dump(
            {"instances_by_exit_status": {"Submitted": ["b"], "APIConnectionError": ["c"], "NotFoundError": ["d"]}}
        )
    )
    with pytest.raises(SystemExit) as exc:
        Steps.check_agent(task, final=True)
    message = str(exc.value)
    assert "2 of 4 instances" in message and "again when it ran them once more" in message
    assert "APIConnectionError x1 (c)" in message and "NotFoundError x1 (d)" in message
    assert set(json.loads((task / "agent" / "preds.json").read_text())) == {"a", "b"}  # a rerun runs c and d only
    assert json.loads((task / "agent" / "agent_errors.json").read_text()) == {
        "c": "APIConnectionError",
        "d": "NotFoundError",
    }
    assert set(json.loads((task / "agent" / "retried.json").read_text())) == {"b", "c", "d"}  # kept for the result


def test_every_instance_failing_twice_is_a_dead_server_not_a_bad_model(tmp_path):
    names = [f"i{n}" for n in range(8)]
    task = _agent_dir(tmp_path, dict.fromkeys(names, ""), {"Timeout": names})
    with pytest.raises(SystemExit, match=r"8 of 8 instances .*Timeout x8 \(i0, i1, i2, i3, i4, \.\.\.\)"):
        Steps.check_agent(task, final=True)
    assert json.loads((task / "agent" / "preds.json").read_text()) == {}
    assert len(json.loads((task / "agent" / "agent_errors.json").read_text())) == 8  # all, not the five named


def test_the_latest_exit_status_of_an_instance_counts(tmp_path):
    # The first invocation failed on b; after it was dropped from preds.json, the second ran it again.
    task = _agent_dir(tmp_path, {"a": "diff", "b": "diff"}, {"APIConnectionError": ["b"]}, {"Submitted": ["b"]})
    (task / "agent" / "agent_errors.json").write_text('{"b": "APIConnectionError"}')  # the earlier check's
    Steps.check_agent(task, final=True)
    assert not (task / "agent" / "agent_errors.json").exists()


def test_a_new_run_forgets_the_instances_an_earlier_run_retried(tmp_path):
    task = _agent_dir(tmp_path, {"a": "diff"}, {"Submitted": ["a"]})
    (task / "agent" / "retried.json").write_text('{"a": "APIConnectionError"}')
    Steps.check_agent(task, final=False)
    assert not (task / "agent" / "retried.json").exists()


def test_an_instance_not_in_preds_or_no_record_is_left_alone(tmp_path):
    task = _agent_dir(tmp_path, {"a": ""}, {"APIConnectionError": ["gone"]})
    Steps.check_agent(task, final=True)  # `gone` is not in preds.json: nothing of it would be graded
    assert json.loads((task / "agent" / "preds.json").read_text()) == {"a": {"model_patch": ""}}
    Steps.check_agent(tmp_path / "runs" / "other", final=True)  # the agent ran on no instance: no preds.json at all


def test_check_agent_is_a_step(monkeypatch):
    seen = []
    monkeypatch.setattr(Steps, "check_agent", lambda *a, **k: seen.append((a, k)))
    Steps.run(["check-agent", "runs/lite", "retry"])
    Steps.run(["check-agent", "runs/lite", "final"])
    assert seen == [((Path("runs/lite"),), {"final": False}), ((Path("runs/lite"),), {"final": True})]


def test_the_result_lists_the_instances_the_agent_ran_again(tmp_path):
    request, wl = _one()
    _write(tmp_path, "lite", _report(["a"]))
    (tmp_path / "runs" / "lite" / "agent").mkdir(parents=True, exist_ok=True)
    (tmp_path / "runs" / "lite" / "agent" / "retried.json").write_text('{"a": "APIConnectionError"}')
    tasks = SweBenchBackend().parse_output(request, wl, tmp_path).extensions["swe-bench"]["tasks"]
    assert tasks["lite"]["agent_retried"] == {"a": "APIConnectionError"}


@_RUNS_HERE
def test_a_dead_server_fails_the_workload_before_grading(tmp_path, monkeypatch):
    _fake_managed_venv(tmp_path, monkeypatch)
    request, wl = _one(output_dir=tmp_path / "out")
    wl.runtime.env["STUB_EXIT_STATUS"] = "APIConnectionError"  # the stand-in agent ends its one instance on it
    [run] = Evaluator().run(request).runs
    assert run.status == "failed"
    assert "APIConnectionError x1 (seen)" in (run.error or "") and "exited 1" in (run.error or "")
    workdir = tmp_path / "out" / "workloads" / "swe-bench"
    assert not (workdir / "runs" / "lite" / "grade").exists()  # nothing was graded
    assert json.loads((workdir / "runs" / "lite" / "agent" / "preds.json").read_text()) == {}


# --- the run id ---------------------------------------------------------------------------------


def _eval_run_id(phases) -> str:
    grade = next(p for p in phases if "--run-id" in p.argv)
    return grade.argv[grade.argv.index("--run-id") + 1]


def test_two_workloads_of_a_task_get_their_own_run_id_so_their_containers_do_not_collide(tmp_path):
    # The harness names a container sweb.eval.<instance>.<run id> and force-removes one of that
    # name before it starts its own: with one id, two grades on a daemon would kill each other's.
    first = _eval_run_id(_phases(tmp_path / "a"))
    second = _eval_run_id(_phases(tmp_path / "b"))
    assert first != second
    for run_id, workdir in ((first, tmp_path / "a"), (second, tmp_path / "b")):
        assert run_id == _run_id(workdir) and run_id.startswith("quark-lite-")
        assert len(run_id) == len("quark-lite-") + 8
    assert _run_id(tmp_path / "a", "verified") != first  # and a task of its own, as before


def test_a_rerun_in_the_same_directory_keeps_the_run_id_the_harness_cached_its_grades_under(tmp_path):
    phases = _phases(tmp_path)
    assert _eval_run_id(_phases(tmp_path)) == _eval_run_id(phases)  # a rebuilt request
    assert _eval_run_id(_phases(tmp_path, args={"redo-existing": True})) == _eval_run_id(phases)
    assert _eval_run_id(_phases(tmp_path, service=_svc(id="Other"))) == _eval_run_id(phases)  # inputs are not in it
    guard, *_, images = phases
    assert guard.argv[-2] == f"logs/run_evaluation/{_eval_run_id(phases)}" and images.argv[-1] == _eval_run_id(phases)
    # The same directory under another spelling is the same workload.
    (tmp_path / "a").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "a", target_is_directory=True)
    assert _run_id(tmp_path / "link") == _run_id(tmp_path / "a")


@_RUNS_HERE
def test_two_workloads_of_one_run_are_graded_under_different_run_ids(tmp_path, monkeypatch):
    _fake_managed_venv(tmp_path, monkeypatch)
    request = EvalRequest.model_validate(
        {
            "services": {"m": _svc()},
            "output_dir": str(tmp_path / "out"),
            "workloads": [
                {
                    "id": f"variant-{n}",
                    "runtime": {"kind": "subprocess"},
                    "backend": "swe-bench",
                    "tasks": ["lite"],
                    "service": "m",
                }
                for n in (1, 2)
            ],
        }
    )
    runs = Evaluator().run(request).runs
    assert [run.status for run in runs] == ["completed", "completed"], [run.error for run in runs]
    reports = [Path(run.extensions["swe-bench"]["tasks"]["lite"]["report"]).name for run in runs]
    assert reports[0] != reports[1]
    for variant, report in zip(("variant-1", "variant-2"), reports, strict=True):
        assert report.endswith(f"{_run_id(tmp_path / 'out' / 'workloads' / variant)}.json")


# --- the default config -------------------------------------------------------------------------

_HOST_RUN = {"environment": {"environment_class": "local"}}  # would run the model's commands on the host


def test_a_swebench_yaml_in_the_workload_directory_is_the_default_config_and_is_checked(tmp_path):
    # With no `config`, the agent still gets `-c swebench.yaml`, which mini-swe-agent looks up in its
    # working directory (the workload's) before its built-in one: that file is the config.
    (tmp_path / "swebench.yaml").write_text(yaml.safe_dump(_HOST_RUN))
    with pytest.raises(ValueError, match=r"config file swebench\.yaml.*commands run in Docker"):
        _phases(tmp_path)
    with pytest.raises(ValueError, match=r"config file swebench\.yaml.*commands run in Docker"):
        _phases(tmp_path, args={"config": ["swebench.yaml", "agent.step_limit=5"]})  # as when it is named


def test_the_default_config_of_the_user_is_fingerprinted(tmp_path):
    (tmp_path / "swebench.yaml").write_text(yaml.safe_dump({"agent": {"step_limit": 10}}))
    request, wl = _one()
    (guard, *_) = SweBenchBackend().build_invocation(request, wl, tmp_path).phases
    inputs = json.loads(guard.argv[guard.argv.index("guard") + 2])
    assert list(inputs["files"]) == ["swebench.yaml"]
    Steps.guard(tmp_path / "runs" / "lite", guard.argv[guard.argv.index("guard") + 2], Path("logs"), redo=False)
    (tmp_path / "swebench.yaml").write_text(yaml.safe_dump({"agent": {"step_limit": 20}}))
    with pytest.raises(ConfigError, match=r"holds a run with other inputs \(files changed\)"):
        SweBenchBackend().build_invocation(request, wl, tmp_path)


def test_the_built_in_default_config_needs_no_file_and_a_gold_run_reads_none(tmp_path):
    request, wl = _one()
    (guard, *_) = SweBenchBackend().build_invocation(request, wl, tmp_path).phases
    assert json.loads(guard.argv[guard.argv.index("guard") + 2])["files"] == {}  # built in: the lock pins it
    (tmp_path / "swebench.yaml").write_text(yaml.safe_dump(_HOST_RUN))
    _phases(tmp_path, args={"eval": {"gold": True}})  # no agent, so no agent config to check


# --- built-in configs -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "spec",
    ["swebench_modal.yaml", "swebench_modal", "swebench_xml.yaml", "programbench", "mini", "default", "nope.yaml"],
)
def test_a_built_in_config_that_selects_another_environment_or_model_class_is_refused(tmp_path, spec):
    # swebench_modal.yaml sets environment_class swerex_modal and model_class portkey, which the
    # generated command does not override; swebench_xml.yaml sets openrouter.
    with pytest.raises(ValueError, match=r"config .* is no file in the workload's directory, and no built-in"):
        _phases(tmp_path, args={"config": ["swebench.yaml", spec]})


@pytest.mark.parametrize(
    "spec", ["swebench", "swebench.yaml", "swebench.yml", "benchmarks/swebench_backticks.yaml", "swebench_backticks"]
)
def test_the_swe_bench_built_in_configs_are_taken_by_any_of_the_names_mini_swe_agent_resolves(tmp_path, spec):
    _phases(tmp_path, args={"config": [spec, "agent.step_limit=5"]})


def test_a_file_of_the_user_named_like_a_built_in_is_the_file_checked_not_refused(tmp_path):
    (tmp_path / "swebench_modal.yaml").write_text(yaml.safe_dump({"agent": {"step_limit": 5}}))
    _phases(tmp_path, args={"config": ["swebench.yaml", "swebench_modal.yaml"]})  # theirs wins the lookup


def test_the_built_in_configs_taken_are_shipped_by_the_pinned_mini_swe_agent_with_settings_that_pass():
    # Runs where the pinned mini-swe-agent is importable (the backend's venv), not in the dev environment.
    found = importlib.util.find_spec("minisweagent")
    if found is None or not found.submodule_search_locations:
        pytest.skip("mini-swe-agent is not importable here")
    root = Path(next(iter(found.submodule_search_locations))) / "config"
    mini = swe.MiniConfig(swe.SweBenchArgs())
    shipped = {path.relative_to(root).as_posix(): yaml.safe_load(path.read_text()) for path in root.rglob("*.yaml")}
    for name in swe._BUILTIN_CONFIGS:
        tree = shipped[f"benchmarks/{name}"]
        assert tree["environment"].pop("environment_class") == "docker"  # what the generated command leaves as is
        tree["model"].pop("model_name")  # --model comes after every config
        mini.check_tree(tree, name)


def test_swe_bench_refuses_to_run_in_a_container_of_its_own(tmp_path, monkeypatch):
    # The container customization design (section 4.2) names SWE-bench among the backends that start
    # their own containers on the host's daemon, which a backend's container does not reach.
    monkeypatch.setattr(SweBenchBackend, "unsupported_hosts", {})  # the runtime's refusal, on Windows too
    request = EvalRequest.model_validate(
        {
            "output_dir": str(tmp_path / "out"),
            "workloads": [
                {
                    "id": "w",
                    "backend": "swe-bench",
                    "tasks": ["lite"],
                    "args": {"eval": {"gold": True}},
                    "runtime": {"kind": "docker", "image": "python:3.12-slim"},
                }
            ],
        }
    )
    with pytest.raises(UnsupportedError, match=r"backend 'swe-bench' cannot run in runtime.kind 'docker': the agent"):
        RunOrchestrator().plan(request)
    assert SweBenchBackend().describe()["unsupported_runtimes"] == SweBenchBackend.unsupported_runtimes
