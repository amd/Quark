# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""lm-eval on ONNX: what each accelerator's venv installs, the argv each engine and provider
get, ONNX refused on ROCm before any work, and the launcher that stops a silent CPU fallback."""

from __future__ import annotations

import gc
import importlib.util
import os
import re
import subprocess
import sys
import types
import warnings
import weakref
from pathlib import Path

import pytest
import yaml

from quark_eval import envs
from quark_eval.backends.lmeval import LmEvalBackend
from quark_eval.backends.lmeval.models.onnx import _LAUNCHER
from quark_eval.config import EvalRequest, OnnxEngine, OnnxGenaiEngine
from quark_eval.orchestrator import RunOrchestrator

LOCK = Path(LmEvalBackend.lock)

# The onnxruntime builds each accelerator's lm-eval venv installs, and the one provider it runs on.
# ROCm runs onnxruntime-genai only, on the GPU through hip-ep (quark-hip-ep); CUDA 12 has no
# onnxruntime-genai build.
PACKAGES = {
    "cpu": {"onnxruntime", "onnxruntime-genai"},
    "cuda": {"onnxruntime-gpu", "onnxruntime-genai-cuda"},
    "cuda12": {"onnxruntime-gpu"},
    "rocm": {"onnxruntime-genai"},
}
PROVIDER = {"cpu": "cpu", "cuda": "cuda", "cuda12": "cuda", "rocm": "amdgpu"}
RUN_ON = ["cpu", "cuda", "rocm"]
MACHINES = ["cpu", "cuda", "cuda12", "rocm"]
ENGINES = ["onnxruntime", "onnxruntime-genai"]
# Every engine on every accelerator whose build runs it on that accelerator's own provider.
RUNS = [(a, e) for a in RUN_ON for e in ENGINES if not (a == "rocm" and e == "onnxruntime")]


@pytest.fixture(autouse=True)
def _cache(monkeypatch, tmp_path):
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "cache"))
    monkeypatch.delenv(envs.override_var("lm-eval"), raising=False)


def _request(tmp_path, engine, args=None):
    return EvalRequest.model_validate(
        {
            "services": {"m": {"engine": engine}},
            "output_dir": str(tmp_path / "out"),
            "workloads": [
                {
                    "runtime": {"kind": "subprocess"},
                    "backend": "lm-eval",
                    "service": "m",
                    "tasks": ["t"],
                    "args": args or {},
                }
            ],
        }
    )


def _argv(tmp_path, request):
    backend, wl = LmEvalBackend(), request.workloads[0]
    backend.check(wl, request.service_for(wl))
    return backend.build_invocation(request, wl, tmp_path).phases[0].argv


def _onnx(names):
    return {n for n in names if n.startswith("onnxruntime")}


@pytest.mark.parametrize("accelerator", list(PACKAGES))
def test_each_accelerator_installs_its_onnxruntime_build(accelerator):
    tomllib = pytest.importorskip("tomllib")
    pyproject = tomllib.loads((LOCK / "pyproject.toml").read_text())
    declared = {
        re.split(r"[<>=!~\[ ]", d, maxsplit=1)[0] for d in pyproject["project"]["optional-dependencies"][accelerator]
    }
    lock = tomllib.loads((LOCK / "uv.lock").read_text())
    [env] = [p for p in lock["package"] if p["name"] == pyproject["project"]["name"]]
    locked = {d["name"] for d in env["optional-dependencies"][accelerator]}
    assert _onnx(declared) == _onnx(locked) == PACKAGES[accelerator]
    assert ("quark-hip-ep" in declared) is ("quark-hip-ep" in locked) is (accelerator == "rocm")


def test_quark_hip_ep_comes_only_from_the_quark_index():
    tomllib = pytest.importorskip("tomllib")
    pyproject = tomllib.loads((LOCK / "pyproject.toml").read_text())
    [source] = pyproject["tool"]["uv"]["sources"]["quark-hip-ep"]
    [index] = [i for i in pyproject["tool"]["uv"]["index"] if i["name"] == source["index"]]
    assert index["explicit"] and index["url"] == "https://pypi.quark.amd.com/build_bot/stable/+simple/"
    [locked] = [p for p in tomllib.loads((LOCK / "uv.lock").read_text())["package"] if p["name"] == "quark-hip-ep"]
    assert locked["source"] == {"registry": index["url"]}


@pytest.mark.parametrize(("accelerator", "engine"), RUNS)
def test_argv_per_accelerator_engine_and_provider(tmp_path, monkeypatch, accelerator, engine):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, accelerator)
    request = _request(tmp_path, {"type": engine, "model": "/exports/m", "provider": PROVIDER[accelerator]})
    argv = _argv(tmp_path, request)
    assert Path(argv[0]).parent.parent.name.endswith(f"-{accelerator}")  # that accelerator's venv
    margs = f"pretrained=/exports/m,execution_provider={PROVIDER[accelerator]}"
    assert " ".join(argv).split(" run ", 1)[1].startswith(f"--model {engine} --model_args {margs} --tasks t ")
    assert "--device" not in argv


def test_load_options_reach_model_args_and_the_workload_wins(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    engine = {"type": "onnxruntime", "model": "/m", "provider": "cpu", "load_options": {"max_length": 2048}}
    args = {"model_args": {"execution_provider": "CPUExecutionProvider", "max_gen_toks": 16}}
    argv = " ".join(_argv(tmp_path, _request(tmp_path, engine, args)))
    assert "--model_args pretrained=/m,execution_provider=CPUExecutionProvider,max_length=2048,max_gen_toks=16 " in argv


def test_args_model_overrides_the_engines_model(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    request = _request(tmp_path, {"type": "onnxruntime-genai", "model": "/m", "provider": "cpu"}, {"model": "winml"})
    assert "--model winml --model_args pretrained=/m,execution_provider=cpu " in " ".join(_argv(tmp_path, request))


ONNX_MODELS = [
    pytest.param("onnxruntime", {}, "onnxruntime", id="onnxruntime-engine"),
    pytest.param("onnxruntime-genai", {}, "onnxruntime-genai", id="genai-engine"),
    pytest.param("onnxruntime", {"model": "onnxruntime-genai"}, "onnxruntime-genai", id="args.model-genai"),
    pytest.param("onnxruntime", {"model": "winml"}, "winml", id="args.model-winml"),
]


@pytest.mark.parametrize("accelerator", MACHINES)
@pytest.mark.parametrize(("engine", "args", "model"), ONNX_MODELS)
def test_onnx_on_a_gpu_provider_is_refused_where_it_has_no_build_before_any_work(
    tmp_path, monkeypatch, accelerator, engine, args, model
):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, accelerator)
    request = _request(tmp_path, {"type": engine, "model": "/m", "provider": "cuda"}, args)
    if accelerator == "rocm":
        if model == "onnxruntime-genai":  # it has a ROCm build, on amdgpu
            message = "'cuda' is not in onnxruntime-genai with quark-hip-ep, which this backend installs for rocm"
        else:
            message = f"--model {model} has no ROCm GPU build: on a ROCm GPU, run the export with engine.type: "
            message += "onnxruntime-genai and provider: amdgpu"
        with pytest.raises(ValueError, match=re.escape(message)):
            RunOrchestrator().plan(request)
        assert not (tmp_path / "out").exists()  # nothing was prepared
    elif accelerator == "cuda12" and model == "onnxruntime-genai":
        with pytest.raises(
            ValueError, match="--model onnxruntime-genai on cuda12 is not supported: ONNX Runtime GenAI"
        ):
            RunOrchestrator().plan(request)
        assert not (tmp_path / "out").exists()
    elif accelerator in ("cuda", "cuda12") or model == "winml":  # winml: not an ONNX Runtime build quark-eval knows
        RunOrchestrator().plan(request)  # checked and built, nothing run
    else:  # no CUDA build on a CPU machine
        with pytest.raises(ValueError, match="'cuda' is not in onnxruntime"):
            RunOrchestrator().plan(request)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("accelerator", MACHINES)
def test_the_cpu_provider_runs_on_the_cpu_build_of_any_machine(tmp_path, monkeypatch, accelerator, engine):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, accelerator)
    request = _request(tmp_path, {"type": engine, "model": "/m", "provider": "cpu"})
    RunOrchestrator().plan(request)  # checked and built, nothing run
    phases = LmEvalBackend().build_invocation(request, request.workloads[0], tmp_path).phases
    assert len(phases) == 1 and Path(phases[0].argv[0]).parent.parent.name.endswith("-cpu")  # no GPU build, no launcher


def test_the_provider_in_the_command_picks_the_build(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cuda")
    engine = {"type": "onnxruntime", "model": "/m", "provider": "cuda"}
    for args, build in (({}, "cuda"), ({"model_args": {"execution_provider": "CPUExecutionProvider"}}, "cpu")):
        request = _request(tmp_path, engine, args)
        argv = LmEvalBackend().build_invocation(request, request.workloads[0], tmp_path).phases[0].argv
        assert Path(argv[0]).parent.parent.name.endswith(f"-{build}")


# What quark-eval runs on each accelerator's build (see _ORT_BUILDS / _GENAI_BUILDS): one provider.
IN_BUILD = [
    ("cpu", "onnxruntime", "cpu"),
    ("cuda", "onnxruntime", "cuda"),
    ("cpu", "onnxruntime-genai", "CPU"),
    ("cuda", "onnxruntime-genai", "CUDA"),
    ("rocm", "onnxruntime-genai", "amdgpu"),
    ("rocm", "onnxruntime-genai", "AMDGPU"),
]
NOT_IN_BUILD = [
    ("cpu", "onnxruntime", "cuda", "onnxruntime"),
    ("cpu", "onnxruntime-genai", "cuda", "onnxruntime-genai"),
    ("cpu", "onnxruntime-genai", "amdgpu", "onnxruntime-genai"),
    ("cuda", "onnxruntime-genai", "amdgpu", "onnxruntime-genai-cuda"),
]
# Providers the engine does not take, written where quark-eval passes them on as they are.
UNTESTED_IN_MODEL_ARGS = [
    ("cpu", "onnxruntime", "migraphx", "onnxruntime"),
    ("cuda", "onnxruntime", "tensorrt", "onnxruntime-gpu"),
    ("cuda", "onnxruntime", "TensorrtExecutionProvider", "onnxruntime-gpu"),
    ("cpu", "onnxruntime-genai", "openvino", "onnxruntime-genai"),
    ("cuda", "onnxruntime-genai", "dml", "onnxruntime-genai-cuda"),
]


@pytest.mark.parametrize(("accelerator", "engine", "provider"), IN_BUILD)
def test_a_provider_in_the_accelerators_build_runs(tmp_path, monkeypatch, accelerator, engine, provider):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, accelerator)
    request = _request(tmp_path, {"type": engine, "model": "/m", "provider": provider})
    RunOrchestrator().plan(request)  # checked and built, nothing run


@pytest.mark.parametrize(("accelerator", "engine", "provider", "package"), NOT_IN_BUILD)
def test_a_provider_the_accelerators_build_lacks_is_refused_before_any_work(
    tmp_path, monkeypatch, accelerator, engine, provider, package
):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, accelerator)
    request = _request(tmp_path, {"type": engine, "model": "/m", "provider": provider})
    message = f"'{provider}' is not in {package}, which this backend installs for {accelerator}; supported there: "
    with pytest.raises(ValueError, match=re.escape(message)):
        RunOrchestrator().plan(request)
    assert not (tmp_path / "out").exists()


def test_a_provider_written_in_model_args_is_checked_against_the_build_too(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    args = {"model_args": {"execution_provider": "cuda"}}
    request = _request(tmp_path, {"type": "onnxruntime", "model": "/m", "provider": "cpu"}, args)
    with pytest.raises(ValueError, match="'cuda' is not in onnxruntime, which this backend installs for cpu"):
        RunOrchestrator().plan(request)


@pytest.mark.parametrize(("accelerator", "engine", "provider", "package"), UNTESTED_IN_MODEL_ARGS)
def test_a_provider_quark_eval_does_not_run_is_refused_in_model_args(
    tmp_path, monkeypatch, accelerator, engine, provider, package
):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, accelerator)
    engine = {"type": engine, "model": "/m", "provider": PROVIDER[accelerator]}
    request = _request(tmp_path, engine, {"model_args": {"execution_provider": provider}})
    message = f"'{provider}' is not in {package}, which this backend installs for {accelerator}; supported there: "
    with pytest.raises(ValueError, match=re.escape(message)):
        RunOrchestrator().plan(request)


def test_an_interpreter_quark_eval_did_not_build_is_not_checked(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    monkeypatch.setenv(envs.override_var("lm-eval"), "/usr/bin/python3")
    request = _request(tmp_path, {"type": "onnxruntime", "model": "/m", "provider": "cuda"})
    LmEvalBackend().check(request.workloads[0], request.service_for(request.workloads[0]))


@pytest.mark.parametrize(
    "other",
    [
        pytest.param({"type": "onnxruntime", "model": "/exports/b", "provider": "cpu"}, id="export"),
        pytest.param({"type": "onnxruntime", "model": "/exports/a", "provider": "CPU"}, id="provider"),
        pytest.param({"type": "onnxruntime-genai", "model": "/exports/a", "provider": "cpu"}, id="engine"),
    ],
)
def test_two_onnx_runs_of_the_same_tasks_get_different_argv_hashes(tmp_path, monkeypatch, other):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    backend = LmEvalBackend()

    def command_hash(engine):
        request = _request(tmp_path, engine)
        return backend.build_invocation(request, request.workloads[0], tmp_path).argv_sha256()

    assert command_hash({"type": "onnxruntime", "model": "/exports/a", "provider": "cpu"}) != command_hash(other)


def test_load_options_can_bring_the_provider_back_into_the_build(tmp_path, monkeypatch):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    options = {"execution_provider": "cpu"}
    engine = {"type": "onnxruntime", "model": "/m", "provider": "cuda", "load_options": options}
    assert "execution_provider=cpu" in " ".join(_argv(tmp_path, _request(tmp_path, engine)))


CUDA_OPTION = {"execution_provider": "cuda"}


@pytest.mark.parametrize(
    ("engine", "args", "runs"),
    [
        pytest.param({"provider": "cpu"}, {}, "cpu", id="engine"),
        pytest.param({"provider": "cpu", "load_options": CUDA_OPTION}, {}, "cuda", id="load_options"),
        pytest.param(
            {"provider": "cuda", "load_options": CUDA_OPTION},
            {"model_args": {"execution_provider": "CPUExecutionProvider"}},
            "CPUExecutionProvider",
            id="model_args",
        ),
    ],
)
def test_the_provider_checked_is_the_one_in_the_command(tmp_path, monkeypatch, engine, args, runs):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    request = _request(tmp_path, {"type": "onnxruntime", "model": "/m", **engine}, args)
    backend, wl = LmEvalBackend(), request.workloads[0]
    assert f"execution_provider={runs}" in " ".join(backend.build_invocation(request, wl, tmp_path).phases[0].argv)
    if runs == "cuda":  # a CPU machine has no CUDA build: the value in the command is the one checked
        with pytest.raises(ValueError, match="'cuda' is not in onnxruntime, which this backend installs for cpu"):
            backend.check(wl, request.service_for(wl))
    else:
        backend.check(wl, request.service_for(wl))


def test_every_engine_on_every_provider_it_accepts_has_an_e2e_case():
    workflow = yaml.safe_load((Path(__file__).parents[1] / ".github/workflows/e2e-weekly.yml").read_text())
    matrix = workflow["jobs"]["backend"]["strategy"]["matrix"]["include"]
    covered = {(m["case"], m["provider"]) for m in matrix if "provider" in m}
    claimed = {
        (case, provider)
        for case, engine in (("lmeval_onnx", OnnxEngine), ("lmeval_onnx_genai", OnnxGenaiEngine))
        for provider in engine.providers
    }
    assert claimed == {(c, p) for c in ("lmeval_onnx", "lmeval_onnx_genai") for p in ("cpu", "cuda")} | {
        ("lmeval_onnx_genai", "amdgpu")
    }
    assert claimed <= covered, f"no e2e case in e2e-weekly.yml for: {sorted(claimed - covered)}"


def _command(tmp_path, monkeypatch, accelerator, engine, args=None):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, accelerator)
    request = _request(tmp_path, {"type": engine, "model": "/m", "provider": PROVIDER[accelerator]}, args)
    [phase] = LmEvalBackend().build_invocation(request, request.workloads[0], tmp_path).phases
    return phase.argv[: phase.argv.index("run")], phase


@pytest.mark.parametrize("accelerator", ["cuda", "cuda12"])
def test_onnxruntime_on_cuda_starts_lm_eval_through_the_launcher_that_verifies_the_provider(
    tmp_path, monkeypatch, accelerator
):
    command, phase = _command(tmp_path, monkeypatch, accelerator, "onnxruntime")
    assert command[1:] == [str(_LAUNCHER), accelerator, "CUDAExecutionProvider"]
    assert "LD_LIBRARY_PATH" not in phase.env  # ONNX Runtime finds the libraries itself


def test_onnxruntime_genai_on_cuda_uses_the_launcher_without_a_check_it_raises_by_itself(tmp_path, monkeypatch):
    command, _ = _command(tmp_path, monkeypatch, "cuda", "onnxruntime-genai")
    assert command[1:] == [str(_LAUNCHER), "cuda", ""]


def test_onnxruntime_genai_on_rocm_starts_lm_eval_through_the_launcher_that_sets_up_hip_ep(tmp_path, monkeypatch):
    command, phase = _command(tmp_path, monkeypatch, "rocm", "onnxruntime-genai")
    assert Path(command[0]).parent.parent.name.endswith("-rocm")
    assert command[1:] == [str(_LAUNCHER), "rocm", ""]  # onnxruntime-genai raises by itself
    assert "--model_args pretrained=/m,execution_provider=amdgpu " in " ".join(phase.argv)


@pytest.mark.parametrize("engine", ENGINES)
def test_cpu_starts_lm_eval_directly(tmp_path, monkeypatch, engine):
    command, _ = _command(tmp_path, monkeypatch, "cpu", engine)
    assert command[1:] == ["-m", "lm_eval"]


def test_the_launcher_verifies_the_provider_in_the_command(tmp_path, monkeypatch):
    args = {"model_args": {"execution_provider": "CUDAExecutionProvider"}}
    command, _ = _command(tmp_path, monkeypatch, "cuda", "onnxruntime", args)
    assert command[-1] == "CUDAExecutionProvider"


_STUB_ONNXRUNTIME = """
import json, os
calls = open(os.environ["STUB_LOG"], "a")
def preload_dlls():
    calls.write("preload_dlls\\n"); calls.flush()
class InferenceSession:
    def __init__(self, model, providers):
        assert isinstance(model, bytes) and len(model) == 65 and providers[1] == "CPUExecutionProvider"
        calls.write("session " + providers[0] + "\\n"); calls.flush()
        self.providers = providers
    def get_providers(self):
        return json.loads(os.environ["STUB_USED"]) or self.providers
"""
# The quark-hip-ep wheel's lm-eval plugin, as the launcher imports it on ROCm.
_STUB_HIP_EP_PLUGIN = """
import os
os.environ.setdefault("AMDGPU_EP_PATH", "/venv/quark_hip_ep/libamdgpu-ep.so")
open(os.environ["STUB_LOG"], "a").write("hip-ep plugin\\n")
"""
_STUB_LM_EVAL = """
import os, sys
open(os.environ["STUB_LOG"], "a").write("lm_eval " + " ".join(sys.argv[1:]) + "\\n")
"""


def _launch(tmp_path, provider, used="[]", accelerator="cuda", lm_eval=_STUB_LM_EVAL):
    """Run the launcher against stubs of onnxruntime (its session ends up on ``used``), quark-hip-ep
    and lm_eval."""
    stubs = tmp_path / "stubs"
    (stubs / "lm_eval").mkdir(parents=True)
    (stubs / "quark_hip_ep").mkdir()
    (stubs / "onnxruntime.py").write_text(_STUB_ONNXRUNTIME)
    (stubs / "quark_hip_ep" / "__init__.py").write_text("")
    (stubs / "quark_hip_ep" / "lm_eval_plugin.py").write_text(_STUB_HIP_EP_PLUGIN)
    (stubs / "lm_eval" / "__init__.py").write_text("")
    (stubs / "lm_eval" / "__main__.py").write_text(lm_eval)
    log = tmp_path / "calls.log"
    env = {**os.environ, "PYTHONPATH": str(stubs), "STUB_USED": used, "STUB_LOG": str(log)}
    proc = subprocess.run(
        [sys.executable, str(_LAUNCHER), accelerator, provider, "run", "--model", "onnxruntime"],
        capture_output=True,
        text=True,
        env=env,
    )
    return proc, log.read_text().splitlines() if log.exists() else []


def test_the_launcher_preloads_the_libraries_verifies_the_provider_then_runs_lm_eval(tmp_path):
    proc, calls = _launch(tmp_path, "CUDAExecutionProvider")
    assert proc.returncode == 0, proc.stderr
    assert calls == ["preload_dlls", "session CUDAExecutionProvider", "lm_eval run --model onnxruntime"]
    assert "execution provider in use: CUDAExecutionProvider" in proc.stderr  # logged, not printed
    assert proc.stdout == ""


def test_the_launcher_stops_before_lm_eval_when_onnxruntime_fell_back_to_cpu(tmp_path):
    proc, calls = _launch(tmp_path, "CUDAExecutionProvider", used='["CPUExecutionProvider"]')
    assert proc.returncode != 0
    assert "did not initialize CUDAExecutionProvider and fell back to ['CPUExecutionProvider']" in proc.stderr
    assert not any(call.startswith("lm_eval") for call in calls)


def test_the_launcher_leaves_the_check_to_a_model_that_raises_by_itself(tmp_path):
    proc, calls = _launch(tmp_path, "")
    assert proc.returncode == 0, proc.stderr
    assert calls == ["preload_dlls", "lm_eval run --model onnxruntime"]


def test_on_rocm_the_launcher_sets_up_hip_ep_instead_of_preloading_cuda(tmp_path):
    proc, calls = _launch(tmp_path, "", accelerator="rocm")
    assert proc.returncode == 0, proc.stderr
    assert calls == ["hip-ep plugin", "lm_eval run --model onnxruntime"]  # no CUDA preload
    assert "set up hip-ep for ONNX Runtime GenAI's amdgpu provider: /venv/quark_hip_ep/libamdgpu-ep.so" in proc.stderr


def _wheel_plugin_source() -> str:
    """The lm-eval plugin tools/hip_ep/make_wheel.py puts in the quark-hip-ep wheel."""
    path = Path(__file__).parent.parent / "tools" / "hip_ep" / "make_wheel.py"
    spec = importlib.util.spec_from_file_location("make_wheel", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PLUGIN


_WHEEL_EP = Path("/venv/quark_hip_ep/libamdgpu-ep.so")


def _import_wheel_plugin(monkeypatch):
    """Execute the wheel's plugin against a stub ``quark_hip_ep``: the warnings it raised, and the
    functions it registered to run at exit."""
    stub = types.ModuleType("quark_hip_ep")
    stub.EP_PATH = _WHEEL_EP  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "quark_hip_ep", stub)
    at_exit: list = []
    monkeypatch.setattr(
        "atexit.register", lambda func, *args, **kwargs: at_exit.append(func)
    )  # not this process's exit
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        exec(compile(_wheel_plugin_source(), "lm_eval_plugin.py", "exec"), {"__name__": "quark_hip_ep.lm_eval_plugin"})
    return [str(w.message) for w in caught], at_exit


def test_the_wheels_plugin_points_onnxruntime_genai_at_its_own_ep(monkeypatch):
    # Absent, and put back absent: the plugin sets it, and delenv(raising=False) would leave it set.
    monkeypatch.setitem(os.environ, "AMDGPU_EP_PATH", "placeholder")
    del os.environ["AMDGPU_EP_PATH"]
    warned, _ = _import_wheel_plugin(monkeypatch)
    assert warned == []
    assert os.environ["AMDGPU_EP_PATH"] == str(_WHEEL_EP)


def test_the_wheels_plugin_keeps_an_inherited_ep_path_but_says_so(monkeypatch):
    monkeypatch.setenv("AMDGPU_EP_PATH", "/elsewhere/libamdgpu-ep.so")
    (message,), _ = _import_wheel_plugin(monkeypatch)
    assert os.environ["AMDGPU_EP_PATH"] == "/elsewhere/libamdgpu-ep.so"
    assert "AMDGPU_EP_PATH=/elsewhere/libamdgpu-ep.so" in message
    assert str(_WHEEL_EP) in message


def test_the_wheels_plugin_stays_quiet_when_the_inherited_path_is_its_own_ep(monkeypatch):
    monkeypatch.setenv("AMDGPU_EP_PATH", str(_WHEEL_EP))
    warned, _ = _import_wheel_plugin(monkeypatch)
    assert warned == []


def test_the_wheels_plugin_frees_a_model_only_the_garbage_collector_can_free_at_exit(monkeypatch):
    """lm-eval's model sits in a reference cycle (a kept traceback), and onnxruntime-genai unloads the
    EP when Python tears its module down, after the exit handlers: what runs at exit must free the
    model, or the collector frees it too late and the process crashes."""

    class Model:
        pass

    monkeypatch.setenv("AMDGPU_EP_PATH", str(_WHEEL_EP))
    _, at_exit = _import_wheel_plugin(monkeypatch)
    assert at_exit, "the plugin registers nothing to run at exit"
    collector_was_on = gc.isenabled()
    gc.disable()  # so that only what runs at exit can free the cycle
    try:
        model = Model()
        model.cycle = model  # type: ignore[attr-defined]
        alive = weakref.ref(model)
        del model
        assert alive() is not None  # nothing but the collector frees it
        for func in at_exit:
            func()
        assert alive() is None
    finally:
        if collector_was_on:
            gc.enable()


_EXIT_ORDER_SCRIPT = """
import gc, sys, types, weakref
from pathlib import Path

log = open(sys.argv[2], "w")


def note(line):
    log.write(line + "\\n")
    log.flush()


class Model:  # lm-eval's model
    def __del__(self):
        note("model freed")


class Genai:  # onnxruntime-genai: it shuts down, unloading the EP, after the exit handlers that come later than it
    pass


# weakref.finalize runs at exit from an atexit handler it registers when the first one is made, and
# atexit runs the last registered first: made before the plugin's, this runs after it.
genai = Genai()
weakref.finalize(genai, note, "genai teardown")

ep = types.ModuleType("quark_hip_ep")
ep.EP_PATH = Path("/venv/quark_hip_ep/libamdgpu-ep.so")
sys.modules["quark_hip_ep"] = ep
gc.disable()  # so only an exit handler can free the cycle before the teardown
exec(compile(Path(sys.argv[1]).read_text(), "lm_eval_plugin.py", "exec"), {"__name__": "quark_hip_ep.lm_eval_plugin"})
model = Model()
model.cycle = model  # a reference cycle: only the garbage collector frees it
del model
"""


def _exit_order(tmp_path, plugin_source):
    plugin, script, log = tmp_path / "plugin.py", tmp_path / "exit_order.py", tmp_path / "order.log"
    plugin.write_text(plugin_source)
    script.write_text(_EXIT_ORDER_SCRIPT)
    env = {k: v for k, v in os.environ.items() if k != "AMDGPU_EP_PATH"}
    proc = subprocess.run([sys.executable, str(script), str(plugin), str(log)], capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr
    return log.read_text().splitlines()


def test_the_wheels_plugin_frees_lm_evals_model_before_onnxruntime_genai_shuts_down(tmp_path):
    assert _exit_order(tmp_path, _wheel_plugin_source()) == ["model freed", "genai teardown"]


def test_without_the_plugins_exit_cleanup_the_model_outlives_the_genai_shutdown(tmp_path):
    """The test above can fail: this is the order the plugin exists to prevent."""
    without = _wheel_plugin_source().replace("atexit.register(gc.collect)", "pass")
    assert without != _wheel_plugin_source()
    assert _exit_order(tmp_path, without) != ["model freed", "genai teardown"]


_STUB_LM_EVAL_WITH_AT_EXIT = (
    _STUB_LM_EVAL
    + """
import atexit
atexit.register(lambda: open(os.environ["STUB_LOG"], "a").write("at exit\\n"))
"""
)


def test_on_rocm_the_launcher_ends_the_process_without_the_interpreters_teardown(tmp_path):
    proc, calls = _launch(tmp_path, "", accelerator="rocm", lm_eval=_STUB_LM_EVAL_WITH_AT_EXIT)
    assert proc.returncode == 0, proc.stderr
    assert calls == ["hip-ep plugin", "lm_eval run --model onnxruntime"]  # no "at exit": nothing tears down


def test_elsewhere_the_launcher_returns_and_lets_python_exit_as_usual(tmp_path):
    proc, calls = _launch(tmp_path, "", accelerator="cuda", lm_eval=_STUB_LM_EVAL_WITH_AT_EXIT)
    assert proc.returncode == 0, proc.stderr
    assert calls[-1] == "at exit"


@pytest.mark.parametrize(
    ("raised", "status", "message"),
    [("SystemExit(3)", 3, ""), ("SystemExit('bad arguments')", 1, "bad arguments"), ("SystemExit()", 0, "")],
)
def test_on_rocm_the_launcher_keeps_lm_evals_exit_status(tmp_path, raised, status, message):
    lm_eval = _STUB_LM_EVAL + f"raise {raised}\n"
    proc, _ = _launch(tmp_path, "", accelerator="rocm", lm_eval=lm_eval)
    assert proc.returncode == status, proc.stderr
    assert message in proc.stderr


@pytest.mark.parametrize(("raised", "status"), [("RuntimeError('lm-eval failed')", 1), ("KeyboardInterrupt()", 130)])
def test_on_rocm_a_failed_or_interrupted_run_is_reported_and_leaves_without_the_teardown(tmp_path, raised, status):
    lm_eval = _STUB_LM_EVAL_WITH_AT_EXIT + f"raise {raised}\n"
    proc, calls = _launch(tmp_path, "", accelerator="rocm", lm_eval=lm_eval)
    assert proc.returncode == status, proc.stderr
    assert raised.split("(")[0] in proc.stderr  # the traceback, as Python would print it
    assert "at exit" not in calls


def test_elsewhere_an_exception_from_lm_eval_propagates_as_before(tmp_path):
    proc, _ = _launch(
        tmp_path, "", accelerator="cuda", lm_eval=_STUB_LM_EVAL + "raise RuntimeError('lm-eval failed')\n"
    )
    assert proc.returncode == 1 and "RuntimeError: lm-eval failed" in proc.stderr
