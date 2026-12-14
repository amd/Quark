# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The Python API: ``Evaluator`` and what it returns, its errors and its public surface."""

from __future__ import annotations

import sys

import pytest
import yaml

import quark_eval
from quark_eval import (
    ApiEngine,
    BackendRun,
    BackendRunError,
    ConfigError,
    EnvironmentBuildError,
    EnvStatus,
    EvalRequest,
    Evaluator,
    InterpreterOverrideError,
    Metric,
    OverrideError,
    PinError,
    PluginError,
    QuarkEvalError,
    QuarkResult,
    ServerStartError,
    ServiceConfig,
    SglangEngine,
    SubprocessRuntimeSpec,
    TaskResult,
    UnknownBackendError,
    UnmanagedInterpreterWarning,
    UnsupportedError,
    VllmEngine,
    envs,
)
from quark_eval.backends.bfcl import BfclBackend
from quark_eval.host import Host


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)
    return tmp_path / "cache"


def _echo(tmp_path, **workload):
    return EvalRequest.for_backend(
        "echo", ["hellaswag", "mmlu"], output_dir=tmp_path / "out", **workload, runtime=SubprocessRuntimeSpec()
    )


def test_the_public_surface_is_exactly_this():
    standalone_only = ["__version__"] if quark_eval.__name__ == "quark_eval" else []  # mounted, it has none
    assert sorted(quark_eval.__all__) == sorted(
        [
            *standalone_only,
            *["API_VERSION", "Evaluator", "run", "plan"],
            *["EvalRequest", "ServiceConfig", "Workload", "Change"],
            *["ApiEngine", "VllmEngine", "SglangEngine", "PytorchEngine", "OnnxEngine"],
            *["SubprocessRuntimeSpec", "DockerRuntimeSpec", "InProcessRuntimeSpec", "LocalExecutionSpec"],
            *["Plan", "PlannedServer", "PlannedWorkload", "QuarkResult", "RunStatus"],
            *["BackendRun", "TaskResult", "Metric"],
            *["BackendDescription", "ArgDescription", "InterpreterDescription", "PackageDescription"],
            *["CachedVenv", "EnvStatus"],
            *["CleanReport", "BackendAdapter", "BackendArgs", "BackendInfo", "Capabilities", "Invocation", "Phase"],
            *["QuarkEvalError", "ConfigError", "FieldError", "OverrideError", "UnknownBackendError", "PluginError"],
            *["UnsupportedError", "EnvironmentBuildError", "InterpreterOverrideError", "ServerStartError"],
            *["InstallNotAcceptedError"],
            *["BackendRunError", "PinError"],
            *["Layer", "Pin", "PinKind", "PinTable"],
            *["QuarkEvalWarning", "UnvalidatedArgsWarning", "UnmanagedInterpreterWarning", "ImageEnvironmentWarning"],
            *[
                "InterpreterChangedWarning",
                "EnvironmentChangedWarning",
                "OutputDirInUseWarning",
                "MovedOutputDirWarning",
                "FreshUnusedWarning",
                "EvaluatorMismatchWarning",
                "BackendInstallWarning",
                "ReducedBuildWarning",
                "ExperimentalWarning",
            ],
            *["ServerWarning", "OverrideReplacedWarning", "UnvalidatedDatasetWarning", "PartialResultWarning"],
        ]
    )
    assert all(hasattr(quark_eval, name) for name in quark_eval.__all__)


@pytest.mark.parametrize(
    ("error", "builtin"),
    [
        (ConfigError, ValueError),
        (OverrideError, ValueError),
        (UnknownBackendError, KeyError),
        (PluginError, ImportError),
        (UnsupportedError, NotImplementedError),
        (EnvironmentBuildError, RuntimeError),
        (InterpreterOverrideError, EnvironmentBuildError),
        (ServerStartError, RuntimeError),
        (PinError, ValueError),
    ],
)
def test_each_error_is_also_the_builtin_it_replaces(error, builtin):
    assert issubclass(error, QuarkEvalError) and issubclass(error, builtin)


def test_plan_rejects_a_missing_interpreter_override_and_an_engine_override(tmp_path, cache, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", str(tmp_path / "nope" / "bin" / "python"))
    with pytest.raises(InterpreterOverrideError, match="QUARK_EVAL_ECHO_PYTHON=.* does not exist"):
        Evaluator().plan(_echo(tmp_path))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON")
    monkeypatch.setenv("QUARK_EVAL_PYTORCH_PYTHON", sys.executable)
    with pytest.raises(ConfigError, match="the 'pytorch' engine has no interpreter of its own"):
        Evaluator().plan(_echo(tmp_path))
    assert not (tmp_path / "out").exists() and not cache.exists()


def test_plan_checks_and_builds_without_running_or_building(tmp_path, cache):
    plan = Evaluator().plan(_echo(tmp_path))
    [planned] = plan.workloads
    assert (planned.id, planned.backend, planned.tasks) == ("echo", "echo", ["hellaswag", "mmlu"])
    assert planned.phases[0].argv[-2:] == ["hellaswag", "mmlu"] and planned.interpreter.managed
    assert "resolved plan" in str(plan) and "argv:" in str(plan)
    assert not (tmp_path / "out").exists() and not cache.exists()


def test_run_returns_the_result_and_the_files_it_wrote(tmp_path, cache, capsys, caplog):
    with caplog.at_level("INFO", logger="quark_eval"):
        result = Evaluator().run(_echo(tmp_path))
    assert capsys.readouterr() == ("", "")  # the library never prints
    assert "resolved plan" in caplog.text
    assert result.path == tmp_path / "out" / "quark_eval_result.yaml"
    assert result.snapshot_path == tmp_path / "out" / EvalRequest.SNAPSHOT
    loaded = QuarkResult.load(result.path)
    assert loaded.model_dump() == result.model_dump() and loaded.snapshot_path == result.snapshot_path
    acc = result.metric("echo", "mmlu", "acc")
    assert 0.3 <= acc < 1.0
    assert {(r["run"], r["task"], r["metric"]) for r in result.records()} == {
        ("echo", "hellaswag", "acc"),
        ("echo", "mmlu", "acc"),
    }
    assert result.failed == [] and result.raise_for_failures() is None


def test_a_plan_runs_as_it_was_inspected(tmp_path, cache):
    ev = Evaluator()
    plan = ev.plan(_echo(tmp_path))
    assert ev.run(plan).run("echo").status == "completed"


def test_failures_and_lookups_are_explicit():
    run = BackendRun(id="lm", backend={"name": "lm-eval"}, status="failed", error="exited 1")
    result = QuarkResult(runs=[run])
    assert result.failed == [run]
    with pytest.raises(BackendRunError, match="lm: exited 1") as caught:
        result.raise_for_failures()
    assert caught.value.runs == [run]
    with pytest.raises(KeyError, match="no run 'x'"):
        result.run("x")
    metrics = [Metric(name="exact_match", value=v, filter=f) for v, f in ((0.5, "strict"), (0.6, "flexible"))]
    result = QuarkResult(runs=[BackendRun(id="lm", backend={}, status="completed", results=[])])
    result.runs[0].results.append(TaskResult(task="gsm8k", metrics=metrics))
    assert result.metric("lm", "gsm8k", "exact_match", filter="flexible") == 0.6
    with pytest.raises(KeyError, match="under filters"):
        result.metric("lm", "gsm8k", "exact_match")


def test_the_warnings_are_python_warnings(tmp_path, cache, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_ECHO_PYTHON", sys.executable)
    with pytest.warns(UnmanagedInterpreterWarning):
        plan = quark_eval.plan(_echo(tmp_path))
    assert [type(w) for w in plan.warnings] == [UnmanagedInterpreterWarning]


def test_errors_are_typed():
    ev = Evaluator()
    with pytest.raises(UnknownBackendError, match="^Unknown backend 'nope'"):
        ev.backend("nope")
    with pytest.raises(PluginError, match="no_such_module"):
        Evaluator(plugins=["no_such_module:X"])
    with pytest.raises(ConfigError, match="invalid args"):
        ev.plan(
            EvalRequest.for_backend("lm-eval", ["t"], args={"num_fewshot": "five"}, runtime=SubprocessRuntimeSpec())
        )
    served = ServiceConfig(engine=SglangEngine(model="m"), runtime=SubprocessRuntimeSpec())
    with pytest.raises(UnsupportedError, match="runtime.kind: docker"):
        ev.plan(EvalRequest.for_backend("lm-eval", ["t"], service=served, runtime=SubprocessRuntimeSpec()))


def test_a_runtime_that_does_not_run_on_this_host_fails_the_plan_first(monkeypatch):
    # A combination that cannot run here is said so before anything else about it, dry runs included.
    here = Host.current()
    windows = type("PretendWindows", (type(here),), {"name": "Windows"})()  # this machine, said to be Windows
    monkeypatch.setattr(Host, "current", staticmethod(lambda: windows))
    served = ServiceConfig(engine=VllmEngine(model="m"), runtime=SubprocessRuntimeSpec())
    with pytest.raises(ConfigError, match="runtime 'subprocess' does not run on Windows"):
        Evaluator().plan(EvalRequest.for_backend("echo", ["t"], service=served, runtime=SubprocessRuntimeSpec()))


def test_backends_are_described(tmp_path):
    ev = Evaluator()
    assert [d.name for d in ev.backends()] == [
        "bfcl",
        "echo",
        "evalscope",
        "harbor",
        "lm-eval",
        "pier",
        "swe-bench",
    ]
    bfcl = ev.backend("bfcl")
    assert bfcl.pinned.startswith("bfcl-eval ") and bfcl.needs_url and "num-threads" in {a.name for a in bfcl.args}
    assert bfcl.to_dict() == BfclBackend().describe()
    assert str(bfcl).startswith("bfcl — Berkeley Function Calling Leaderboard")


def test_a_plugin_backend_is_loaded_by_name():
    ev = Evaluator(plugins=[f"{__package__}.test_backend_info:_Bare"])
    assert ev.plugin_backends == ("bare",) and ev.backend("bare").summary == ""


def test_environments_are_listed_built_and_cleaned_in_the_evaluators_cache(tmp_path, monkeypatch):
    monkeypatch.delenv(envs.CACHE_VAR, raising=False)
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)
    ev = Evaluator(cache_dir=tmp_path / "mine")
    assert ev.environments() == []
    [(name, python)] = ev.prepare(["echo"]).items()
    assert name == "echo" and python.is_relative_to(tmp_path / "mine" / "envs") and python.exists()
    [venv] = ev.environments()
    assert (venv.backend, venv.status) == ("echo", EnvStatus.CURRENT)
    assert ev.clean_environments().removed == ()  # nothing stale
    report = ev.clean_environments(["echo"], everything=True)
    assert [v.path for v in report.removed] == [venv.path] and report.size > 0
    assert ev.environments() == []


def test_a_request_built_in_python_runs_in_the_evaluators_cache(tmp_path, monkeypatch):
    monkeypatch.delenv(envs.CACHE_VAR, raising=False)
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)
    result = Evaluator(cache_dir=tmp_path / "mine").run(_echo(tmp_path))
    assert result.run("echo").status == "completed"
    assert any((tmp_path / "mine" / "envs").iterdir())


def test_a_relative_cache_dir_is_taken_from_where_it_was_given(tmp_path, monkeypatch):
    # The backend runs in its workload's directory, so a relative interpreter path would miss.
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)
    plan = Evaluator(cache_dir="mine").plan(_echo(tmp_path))
    python = plan.workloads[0].interpreter.python
    assert python.is_absolute() and python.is_relative_to(tmp_path / "mine" / "envs")
    monkeypatch.setenv(envs.CACHE_VAR, "theirs")
    assert envs.VenvCache.default().root == tmp_path / "theirs" / "envs"


def test_a_plan_runs_in_the_cache_it_was_planned_with(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "default"))
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)
    plan = Evaluator(cache_dir=tmp_path / "mine").plan(_echo(tmp_path))
    assert plan.workloads[0].interpreter.managed  # still its managed venv outside that evaluator
    assert quark_eval.run(plan).run("echo").status == "completed"  # run by the default evaluator
    assert any((tmp_path / "mine" / "envs").iterdir()) and not (tmp_path / "default").exists()


def test_a_plan_keeps_the_request_it_was_built_from(tmp_path, cache):
    request = _echo(tmp_path)
    plan = Evaluator().plan(request)
    request.output_dir = str(tmp_path / "elsewhere")
    request.workloads[0].tasks.append("arc")
    assert plan.request.output_dir == str(tmp_path / "out") and plan.workloads[0].tasks == ["hellaswag", "mmlu"]
    result = Evaluator().run(plan)
    assert result.path == tmp_path / "out" / "quark_eval_result.yaml" and not (tmp_path / "elsewhere").exists()
    snapshot = yaml.safe_load(result.snapshot_path.read_text())
    assert snapshot["workloads"][0]["tasks"] == ["hellaswag", "mmlu"]


def test_a_derived_request_does_not_change_the_one_it_came_from(tmp_path):
    first = _echo(tmp_path, args={}).with_overrides({"workloads.0.runtime.env": {"A": "1"}})
    second = first.with_overrides({"workloads.0.runtime.env.B": "2"})
    assert second.workloads[0].runtime.env == {"A": "1", "B": "2"}
    assert first.with_overrides({}).workloads[0].runtime.env == {"A": "1"}


def test_an_api_key_given_in_python_is_not_shown_or_written(tmp_path, cache):
    service = ServiceConfig(engine=ApiEngine(url="http://h/v1", id="M", api_key="sk-SECRET"))
    request = EvalRequest.for_backend(
        "echo", ["a"], service=service, output_dir=tmp_path / "out", runtime=SubprocessRuntimeSpec()
    )
    assert "sk-SECRET" not in "\n".join(str(change) for change in request.changes)
    result = Evaluator().run(request)
    assert "sk-SECRET" not in result.snapshot_path.read_text()


def test_a_plugin_without_a_module_is_refused():
    with pytest.raises(PluginError, match="must be 'module.path:ClassName'"):
        Evaluator(plugins=[":X"])


def test_for_backend_takes_every_workload_field(tmp_path):
    request = EvalRequest.for_backend(
        "lm-eval",
        ["gsm8k"],
        id="gsm8k-0shot",
        service=ServiceConfig(engine=ApiEngine(url="http://h/v1", id="M")),
        args={"num_fewshot": 0},
        extra_args=["--brand_new_flag"],
        runtime=SubprocessRuntimeSpec(env={"HF_ALLOW_CODE_EVAL": "1"}),
        overrides={"workloads[id=gsm8k-0shot].args.limit": 5},
    )
    wl = request.workload("gsm8k-0shot")
    assert (wl.service, wl.args, wl.extra_args, wl.backend_env) == (
        "main",
        {"num_fewshot": 0, "limit": 5},
        ["--brand_new_flag"],
        {"HF_ALLOW_CODE_EVAL": "1"},
    )
    assert request.services["main"].url == "http://h/v1"
    snapshot = yaml.safe_load(request.snapshot())
    assert {c["source"] for c in snapshot["_provenance"]} == {"api"}


def test_a_backends_own_warnings_are_in_the_plan_and_issued_once(tmp_path):
    from quark_eval.backends.echo import EchoBackend
    from quark_eval.errors import QuarkEvalWarning
    from quark_eval.orchestrator import RunOrchestrator
    from quark_eval.registry import BackendRegistry

    class Warns(EchoBackend):
        name = "warns"

        def build_invocation(self, request, wl, workdir):
            inv = super().build_invocation(request, wl, workdir)
            inv.warnings.append(QuarkEvalWarning(f"warns: {wl.tasks[0]} was not validated"))
            return inv

    registry = BackendRegistry()
    registry._extra["warns"] = Warns
    request = EvalRequest.for_backend("warns", ["a"], output_dir=tmp_path / "out", runtime=SubprocessRuntimeSpec())
    with pytest.warns(QuarkEvalWarning, match="warns: a was not validated") as caught:
        plan = RunOrchestrator(registry).plan(request)
    assert [str(w) for w in plan.warnings] == ["warns: a was not validated"]
    assert len([w for w in caught if "was not validated" in str(w.message)]) == 1
