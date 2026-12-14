# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The environment variables that change a run's results (QUARK-1657): what each component declares,
what the core adds and excludes, and the union a run takes."""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import pytest
import yaml

from quark_eval.backend import BackendAdapter
from quark_eval.config import DockerRuntimeSpec, EvalRequest, InProcessRuntimeSpec, SubprocessRuntimeSpec
from quark_eval.env_compare import ComparedEnv
from quark_eval.errors import ConfigError, EnvironmentChangedWarning
from quark_eval.gpus import GpuSupport
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.registry import _BUILTIN, BackendRegistry
from quark_eval.servers import EngineServer

BACKENDS = [type(BackendRegistry().resolve(name)) for name in sorted(_BUILTIN)]
ENGINES = list(EngineServer.registered().values())
GPUS = list(dict.fromkeys(GpuSupport.registered().values()))  # a class serves several accelerators


# ---- every built-in component declares its variables --------------------------------------


@pytest.mark.parametrize("component", [*BACKENDS, *ENGINES, *GPUS], ids=lambda c: c.__name__)
def test_every_built_in_component_declares_its_variables(component):
    # in the class itself, so a component that declares none says so (``()``), not by inheriting the default
    assert "result_env" in vars(component), f"{component.__name__} does not declare result_env"
    assert ComparedEnv.check(component.result_env, component.__name__) == component.result_env


def test_the_contract_covers_every_kind_of_component():
    assert {b.name for b in BACKENDS} == set(_BUILTIN)
    assert {e.engine_type for e in ENGINES} >= {"vllm", "sglang"}
    assert {g.__name__ for g in GPUS} >= {"NvidiaGpus", "RocmGpus", "NoGpus"}


@pytest.mark.parametrize(
    ("component", "declared"),
    [
        ("lm-eval", ("LMEVAL_*",)),
        ("nemo", ("NEMO_*",)),
        ("evalscope", ("EVALSCOPE_*",)),
        ("bfcl", ("BFCL_*",)),
    ],
)
def test_a_backend_declares_its_own_prefix(component, declared):
    assert BackendRegistry().resolve(component).result_env == declared


def test_engines_and_gpu_vendors_declare_what_the_ticket_lists():
    by_type = {e.engine_type: e.result_env for e in ENGINES}
    assert by_type["vllm"] == ("VLLM_*",)
    assert by_type["sglang"] == ("SGLANG_*", "SGL_*")
    gpus = {g.__name__: g.result_env for g in GPUS}
    assert gpus["NvidiaGpus"] == ("CUDA_*", "NVIDIA_*", "*_VISIBLE_DEVICES")
    assert gpus["RocmGpus"] == ("ROCM_*", "HIP_*", "ROCR_*", "HSA_*", "MIOPEN_*", "*_VISIBLE_DEVICES")
    assert gpus["NoGpus"] == ()


def test_a_component_that_declares_nothing_is_the_default():
    assert BackendAdapter.result_env == () and EngineServer.result_env == () and GpuSupport.result_env == ()


# ---- patterns ------------------------------------------------------------------------------


@pytest.mark.parametrize("pattern", ["CUDA_*", "*_VISIBLE_DEVICES", "HF_HUB_OFFLINE", "QUARK_EVAL_*", "A1_*"])
def test_a_pattern_is_upper_case_with_wildcards(pattern):
    assert ComparedEnv.check([pattern], "x") == (pattern,)


@pytest.mark.parametrize("pattern", ["", "*", "**", "_", "cuda_*", "CUDA-*", "CUDA *", "CUDA_?", "[A]_*"])
def test_a_pattern_that_is_not_one_is_refused_naming_its_owner(pattern):
    with pytest.raises(ValueError, match=r"^SomeBackend: .* is not a variable pattern"):
        ComparedEnv.check(["OK_*", pattern], "SomeBackend")


# ---- what a run compares, and what never ---------------------------------------------------


def _recorded(environ: dict[str, str], *declared: tuple[str, ...], gpus=(), compare_env=None, set_by_config=()):
    """What a run of parts that declare ``declared`` (one part with none when empty) records."""
    parts = [(d, set_by_config) for d in declared] or [((), set_by_config)]
    return ComparedEnv.of(parts, gpus, compare_env).recorded(environ)


def test_a_run_with_no_part_on_this_machine_compares_nothing():
    assert ComparedEnv.of([]).recorded({"QUARK_EVAL_ACCELERATOR": "cpu", "HF_HUB_OFFLINE": "1"}) == {}


def test_every_part_compares_the_core_the_model_stack_the_gpus_and_the_users_list():
    environ = {"QUARK_EVAL_ACCELERATOR": "rocm", "HF_X": "1", "HIP_X": "1", "AITER_X": "1", "VLLM_X": "1"}
    assert _recorded(environ, (), gpus=("HIP_*",), compare_env=["AITER_"]) == {
        "AITER_X": "1",
        "HF_X": "1",
        "HIP_X": "1",
        "QUARK_EVAL_ACCELERATOR": "rocm",
    }
    assert _recorded(environ, ("VLLM_*",))["VLLM_X"] == "1"  # what the part declares


def test_the_cores_variables_are_compared_but_not_an_interpreter_or_a_location():
    environ = {
        "QUARK_EVAL_ACCELERATOR": "cuda12",
        "QUARK_EVAL_LM_EVAL_PYTHON": "/venv/bin/python",  # an interpreter: _interpreters records it
        "QUARK_EVAL_CACHE": "/cache",  # a location
        "HOME": "/root",
    }
    assert _recorded(environ) == {"QUARK_EVAL_ACCELERATOR": "cuda12"}


def test_the_model_stacks_variables_are_compared():
    environ = {
        "HF_HUB_OFFLINE": "1",
        "PYTORCH_TUNABLEOP_ENABLED": "1",
        "TORCH_COMPILE_DEBUG": "1",
        "TORCHINDUCTOR_MAX_AUTOTUNE": "1",
        "TRITON_INTERPRET": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "PATH": "/bin",
    }
    assert set(_recorded(environ)) == set(environ) - {"PATH"}


@pytest.mark.parametrize(
    "name",
    [
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_DATASETS_CACHE",
        "VLLM_CACHE_ROOT",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "TRANSFORMERS_CACHE",
        "TORCH_HOME",
        "HIP_PATH",
        "LMEVAL_DATA_DIR",
        "QUARK_EVAL_CACHE",
        "QUARK_EVAL_VLLM_PYTHON",
        "BFCL_PROJECT_ROOT",
    ],
)
def test_a_location_is_never_compared_even_when_a_component_declares_it(name):
    assert _recorded({name: "x"}, ("HF_*", "VLLM_*", "LMEVAL_*", "HIP_*", "BFCL_*", "QUARK_EVAL_*")) == {}


def test_a_parts_variable_is_compared_only_when_the_run_has_the_part():
    environ = {"VLLM_ATTENTION_BACKEND": "FLASH", "NEMO_X": "1", "HIP_VISIBLE_DEVICES": "0"}
    assert _recorded(environ) == {}
    assert _recorded(environ, ("VLLM_*",)) == {"VLLM_ATTENTION_BACKEND": "FLASH"}
    assert _recorded(environ, ("VLLM_*",), gpus=("*_VISIBLE_DEVICES",)) == {
        "VLLM_ATTENTION_BACKEND": "FLASH",
        "HIP_VISIBLE_DEVICES": "0",
    }


def test_a_variable_a_parts_config_sets_is_the_configs_not_this_machines():
    # the machine exports HF_HUB_OFFLINE=1, the part's runtime.env sets it: the part never sees the 1
    environ = {"HF_HUB_OFFLINE": "1", "HF_X": "1"}
    assert _recorded(environ, (), set_by_config=("HF_HUB_OFFLINE",)) == {"HF_X": "1"}
    # another part that does not set it gets the machine's: recorded
    parts = [((), ("HF_HUB_OFFLINE",)), (("VLLM_*",), ())]
    assert ComparedEnv.of(parts).recorded(environ) == environ


def test_a_gpu_vendors_variables_are_its_own():
    rocm = next(g.result_env for g in GPUS if g.__name__ == "RocmGpus")
    nvidia = next(g.result_env for g in GPUS if g.__name__ == "NvidiaGpus")
    environ = {"HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "1", "HSA_OVERRIDE_GFX_VERSION": "11.0.0"}
    assert set(_recorded(environ, gpus=rocm)) == set(environ)  # *_VISIBLE_DEVICES is both vendors'
    assert set(_recorded(environ, gpus=nvidia)) == {"HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"}


def _declared_table() -> str:
    """What the docs list: the core, the model stack, then each backend, engine and GPU vendor."""

    def row(who: str, patterns: tuple[str, ...]) -> str:
        return f"| {who} | {', '.join(f'`{p}`' for p in patterns) or 'none'} |"

    rows = [
        row("Core (every run)", ComparedEnv.CORE),
        row("Model stack (every run)", ComparedEnv.MODEL_STACK),
        *(row(f"Backend `{b.name}`", b.result_env) for b in BACKENDS),
        *(row(f"Engine `{e.engine_type}`", e.result_env) for e in sorted(ENGINES, key=lambda e: e.engine_type)),
        *(row(f"GPUs: `{g.__name__}`", g.result_env) for g in sorted(GPUS, key=lambda g: g.__name__)),
        row("Never compared (locations)", ComparedEnv.EXCLUDED),
    ]
    return "\n".join(["| Declared by | Patterns |", "|---|---|", *rows])


def test_the_docs_list_what_every_component_declares():
    docs = Path(__file__).parent.parent / "docs" / "source" / "overview.md"
    text = docs.read_text(encoding="utf-8")
    start, end = "<!-- result-env:start -->\n", "<!-- result-env:end -->"
    listed = text[text.index(start) + len(start) : text.index(end)].strip()
    assert listed == _declared_table(), (
        "the table in docs/source/overview.md (between the result-env markers) is out of date; it should be:\n\n"
        + _declared_table()
    )


def test_the_record_is_sorted_by_name():
    environ = {"TORCH_B": "1", "HF_A": "1", "QUARK_EVAL_ACCELERATOR": "cpu"}
    assert list(_recorded(environ)) == ["HF_A", "QUARK_EVAL_ACCELERATOR", "TORCH_B"]


# ---- in a run: the snapshot records them, a re-run compares them -----------------------------


@pytest.fixture
def _env(tmp_path, monkeypatch):
    """An environment where no variable a run could compare is set, so each test says which are."""
    declared = [(c.result_env, ()) for c in (*BACKENDS, *ENGINES, *GPUS)]
    for name in ComparedEnv.of(declared, compare_env=["AITER_"]).recorded(os.environ):
        monkeypatch.delenv(name)
    monkeypatch.delenv("QUARK_EVAL_ACCELERATOR", raising=False)
    monkeypatch.setenv("QUARK_EVAL_CACHE", str(tmp_path / "cache"))  # a location: never compared
    monkeypatch.delenv("QUARK_EVAL_ECHO_PYTHON", raising=False)


def _config(tmp_path: Path, **top) -> Path:
    path = tmp_path / "c.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "services": {"main": {"engine": {"type": "api", "url": "http://h/v1", "id": "M"}}},
                "output_dir": str(tmp_path / "out"),
                "workloads": [
                    {"runtime": {"kind": "subprocess"}, "backend": "echo", "service": "main", "tasks": ["a"]}
                ],
                **top,
            }
        )
    )
    return path


def _plan(request: EvalRequest):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return RunOrchestrator().plan(request)


def _run(tmp_path: Path, **top) -> dict:
    """Run the config; the snapshot it wrote."""
    request = EvalRequest.load(_config(tmp_path, **top))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        orchestrator = RunOrchestrator()
        orchestrator.run(orchestrator.plan(request))
    return yaml.safe_load((tmp_path / "out" / EvalRequest.SNAPSHOT).read_text(encoding="utf-8"))


def _changed(snapshot: Path) -> list[str]:
    plan = _plan(EvalRequest.load(snapshot))
    return [str(w) for w in plan.warnings if isinstance(w, EnvironmentChangedWarning)]


def test_the_snapshot_records_the_variables_that_change_results_and_nothing_else(tmp_path, _env, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "cpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TORCH_COMPILE_DEBUG", "0")
    monkeypatch.setenv("HF_HOME", "/somewhere")  # a location
    monkeypatch.setenv("LMEVAL_X", "1")  # lm-eval is not in this run
    monkeypatch.setenv("MY_OWN", "1")
    body = _run(tmp_path)
    assert body["_env"] == {"HF_HUB_OFFLINE": "1", "QUARK_EVAL_ACCELERATOR": "cpu", "TORCH_COMPILE_DEBUG": "0"}


def test_a_run_with_none_set_records_that_none_were(tmp_path, _env):
    assert _run(tmp_path)["_env"] == {}


def test_a_secret_is_recorded_as_set_never_by_value(tmp_path, _env, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_SECRETVALUE")
    monkeypatch.setenv("TRANSFORMERS_API_KEY", "tr-SECRETVALUE")
    _run(tmp_path)
    text = (tmp_path / "out" / EvalRequest.SNAPSHOT).read_text(encoding="utf-8")
    assert yaml.safe_load(text)["_env"] == {"HF_TOKEN": "set", "TRANSFORMERS_API_KEY": "set"}
    assert "SECRETVALUE" not in text


def test_a_components_variables_are_compared_only_when_the_run_has_it(tmp_path, _env, monkeypatch):
    monkeypatch.setenv("BFCL_SOMETHING", "1")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")  # a GPU vendor's: the machine here has none
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "cpu")
    assert _run(tmp_path)["_env"] == {"QUARK_EVAL_ACCELERATOR": "cpu"}


def test_the_accelerators_vendor_declares_its_variables(tmp_path, _env, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "rocm")
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("MIOPEN_FIND_MODE", "3")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")  # NVIDIA's: not what a ROCm run reads
    assert set(_run(tmp_path)["_env"]) == {
        "QUARK_EVAL_ACCELERATOR",
        "HIP_VISIBLE_DEVICES",
        "CUDA_VISIBLE_DEVICES",
        "MIOPEN_FIND_MODE",
    }


def test_a_re_run_that_changes_nothing_says_nothing(tmp_path, _env, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _run(tmp_path)
    assert _changed(tmp_path / "out" / EvalRequest.SNAPSHOT) == []


def test_a_re_run_names_each_variable_added_removed_or_changed_once(tmp_path, _env, monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TORCH_COMPILE_DEBUG", "1")
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "cpu")
    _run(tmp_path)
    monkeypatch.delenv("HF_HUB_OFFLINE")  # removed
    monkeypatch.setenv("TORCH_COMPILE_DEBUG", "0")  # changed
    monkeypatch.setenv("TRITON_INTERPRET", "1")  # added
    [warning] = _changed(tmp_path / "out" / EvalRequest.SNAPSHOT)
    assert "  HF_HUB_OFFLINE: '1' → unset\n" in warning
    assert "  TORCH_COMPILE_DEBUG: '1' → '0'\n" in warning
    assert "  TRITON_INTERPRET: unset → '1'\n" in warning
    assert "QUARK_EVAL_ACCELERATOR" not in warning  # unchanged
    assert warning.endswith("To re-run it the same way, set them as the snapshot's run had them.")


def test_a_location_that_differs_is_never_a_warning(tmp_path, _env, monkeypatch):
    monkeypatch.setenv("HF_HOME", "/one")
    monkeypatch.setenv("HF_HUB_CACHE", "/one/hub")
    _run(tmp_path)
    monkeypatch.setenv("HF_HOME", "/two")
    monkeypatch.delenv("HF_HUB_CACHE")
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", "/three")
    assert _changed(tmp_path / "out" / EvalRequest.SNAPSHOT) == []


def test_a_secret_that_differs_is_set_or_unset_never_its_value(tmp_path, _env, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_OLDSECRET")
    monkeypatch.setenv("HF_HUB_TOKEN", "hf_OLDSECRET")
    _run(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_NEWSECRET")  # still set: not a difference
    monkeypatch.delenv("HF_HUB_TOKEN")
    monkeypatch.setenv("TRANSFORMERS_API_KEY", "tr_NEWSECRET")
    [warning] = _changed(tmp_path / "out" / EvalRequest.SNAPSHOT)
    assert "  HF_HUB_TOKEN: set → unset\n" in warning
    assert "  TRANSFORMERS_API_KEY: unset → set\n" in warning
    assert "HF_TOKEN:" not in warning
    assert "SECRET" not in warning


def test_a_re_run_of_a_snapshot_without_variables_or_of_a_plain_config_compares_nothing(tmp_path, _env, monkeypatch):
    snapshot = tmp_path / "out" / EvalRequest.SNAPSHOT
    body = _run(tmp_path)
    del body["_env"]  # written before they were recorded
    snapshot.write_text(yaml.safe_dump(body), encoding="utf-8")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert EvalRequest.load(snapshot).earlier_env is None
    assert _changed(snapshot) == []
    assert _changed(_config(tmp_path)) == []


def test_a_recorded_variable_of_a_part_the_re_run_no_longer_has_is_not_a_difference(tmp_path, _env, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "cpu")
    _run(tmp_path)
    snapshot = tmp_path / "out" / EvalRequest.SNAPSHOT
    body = yaml.safe_load(snapshot.read_text(encoding="utf-8"))
    body["_env"]["BFCL_FLAG"] = "1"  # the snapshot's run had bfcl; this one has echo only
    snapshot.write_text(yaml.safe_dump(body), encoding="utf-8")
    assert _changed(snapshot) == []


def test_a_malformed_variables_record_is_refused(tmp_path, _env):
    body = _run(tmp_path)
    body["_env"] = ["HF_HUB_OFFLINE"]
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(body), encoding="utf-8")
    with pytest.raises(ConfigError, match="_env must map variable names to their values"):
        EvalRequest.load(path)


# ---- the user's list ------------------------------------------------------------------------


def test_the_user_list_adds_its_prefixes(tmp_path, _env, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "cpu")  # no GPU vendor's variables, whatever the host
    monkeypatch.setenv("AITER_ENABLE_X", "1")
    monkeypatch.setenv("AITER_LOG_DIR", "/logs")  # a location, even in the user's list
    monkeypatch.setenv("MIOPEN_X", "1")  # not in the list, and not this run's vendor
    assert "AITER_ENABLE_X" not in _run(tmp_path)["_env"]  # not asked for
    body = _run(tmp_path, compare_env=["AITER_"])
    assert body["_env"] == {"AITER_ENABLE_X": "1", "QUARK_EVAL_ACCELERATOR": "cpu"}
    assert body["compare_env"] == ["AITER_"]  # the re-run compares the same ones
    monkeypatch.setenv("AITER_ENABLE_X", "0")
    [warning] = _changed(tmp_path / "out" / EvalRequest.SNAPSHOT)
    assert "  AITER_ENABLE_X: '1' → '0'\n" in warning


@pytest.mark.parametrize("bad", ["aiter_", "AITER-", "AITER_*", "_AITER", "1AITER", "", "AITER "])
def test_a_user_prefix_must_be_upper_case_letters_digits_and_underscores(tmp_path, bad):
    with pytest.raises(ConfigError, match=r"compare_env: .* is not a variable prefix"):
        EvalRequest.load(_config(tmp_path, compare_env=[bad]))


def test_a_user_prefix_set_twice_is_an_error(tmp_path):
    with pytest.raises(ConfigError, match=r"compare_env: the prefix 'AITER_' is set twice"):
        EvalRequest.load(_config(tmp_path, compare_env=["AITER_", "MIOPEN_", "AITER_"]))


def test_the_user_list_can_be_set_with_an_override(tmp_path):
    request = EvalRequest.load(_config(tmp_path), overrides={"compare_env": ["AITER_"]})
    assert request.compare_env == ["AITER_"]


# ---- the hash -------------------------------------------------------------------------------


def test_the_environment_and_the_user_list_do_not_enter_the_config_hash(tmp_path, _env, monkeypatch):
    plain = EvalRequest.load(_config(tmp_path)).config_hash()
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "cpu")
    assert EvalRequest.load(_config(tmp_path)).config_hash() == plain
    assert EvalRequest.load(_config(tmp_path, compare_env=["AITER_"])).config_hash() == plain
    body = _run(tmp_path, compare_env=["AITER_"])
    assert "_env" in body
    assert EvalRequest.load(tmp_path / "out" / EvalRequest.SNAPSHOT).config_hash() == plain  # nor the snapshot's


# ---- what quark-eval itself reads: a closed list ----------------------------------------------


def test_the_core_compares_the_accelerator_not_every_quark_eval_variable():
    environ = {
        "QUARK_EVAL_ACCELERATOR": "rocm",
        "QUARK_EVAL_E2E_DOCKER_ARGS": "--label run=123",  # a harness's own: CI's run id
        "QUARK_EVAL_NEMO_API_KEY": "k",  # quark-eval sets it for NeMo
        "QUARK_EVAL_CACHE": "/cache",
    }
    assert _recorded(environ) == {"QUARK_EVAL_ACCELERATOR": "rocm"}


# ---- a declaration is checked when its class is defined -------------------------------------


@pytest.mark.parametrize("base", [BackendAdapter, EngineServer, GpuSupport], ids=lambda b: b.__name__)
def test_a_declaration_that_is_a_string_fails_when_the_class_is_defined(base):
    # ("MYEVAL_*") is a string for want of a comma: its letters, '*' among them, would compare everything
    with pytest.raises(TypeError, match=r"^Mine\.result_env is 'MYEVAL_\*', not a tuple of patterns"):
        type("Mine", (base,), {"result_env": "MYEVAL_*"})


@pytest.mark.parametrize("base", [BackendAdapter, EngineServer, GpuSupport], ids=lambda b: b.__name__)
@pytest.mark.parametrize("pattern", ["myeval_*", "*", "MY EVAL"])
def test_a_declaration_that_is_not_a_pattern_fails_when_the_class_is_defined(base, pattern):
    with pytest.raises(TypeError, match=r"^Mine\.result_env: .* is not a variable pattern"):
        type("Mine", (base,), {"result_env": ("OK_*", pattern)})


# ---- a user list that would add nothing is an error ------------------------------------------


@pytest.mark.parametrize(
    ("listed", "message"),
    [
        ([], r"compare_env: it lists no prefix: leave compare_env out"),
        (["HF_"], r"compare_env: every run compares HF_\* already: remove 'HF_'"),
        (["TORCH_X_"], r"compare_env: every run compares TORCH_\* already: remove 'TORCH_X_'"),
        (["AITER_", "AITER_X_"], r"compare_env: 'AITER_' covers 'AITER_X_' already: remove one"),
        (["AITER_X_", "AITER_"], r"compare_env: 'AITER_' covers 'AITER_X_' already: remove one"),
        (["MY_CACHE_"], r"compare_env: every variable 'MY_CACHE_' matches is a location"),
    ],
)
def test_a_user_list_that_would_add_nothing_is_an_error_saying_why(tmp_path, listed, message):
    with pytest.raises(ConfigError, match=message) as exc:
        EvalRequest.load(_config(tmp_path, compare_env=listed))
    assert "compare_env: compare_env" not in str(exc.value)  # the path is said once


# ---- a part in a container gets none of this machine's environment ----------------------------


def test_each_runtime_says_whether_it_gets_this_machines_environment():
    assert SubprocessRuntimeSpec.inherits_host_env and InProcessRuntimeSpec.inherits_host_env
    assert not DockerRuntimeSpec.inherits_host_env


def test_a_backend_in_a_container_records_nothing_of_this_machine(tmp_path, _env, monkeypatch):
    monkeypatch.setenv("QUARK_EVAL_ACCELERATOR", "cpu")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("LMEVAL_X", "1")
    config = _config(tmp_path)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["workloads"][0] = {"runtime": {"kind": "docker", "image": "img"}, "backend": "lm-eval", "tasks": ["a"]}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    request = EvalRequest.load(config)
    orchestrator = RunOrchestrator()
    monkeypatch.setattr(orchestrator, "_check_runtime", lambda *a: None)  # no docker daemon here
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert orchestrator.plan(request)._env == {}


def test_a_variable_the_config_sets_is_not_recorded_and_a_re_run_without_it_says_nothing(tmp_path, _env, monkeypatch):
    # CI exports HF_HUB_OFFLINE=1, the workload's runtime.env sets 0: the backend only ever saw 0
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = _config(tmp_path)
    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    data["workloads"][0]["runtime"]["env"] = {"HF_HUB_OFFLINE": "0"}
    config.write_text(yaml.safe_dump(data), encoding="utf-8")
    request = EvalRequest.load(config)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        orchestrator = RunOrchestrator()
        orchestrator.run(orchestrator.plan(request))
    snapshot = tmp_path / "out" / EvalRequest.SNAPSHOT
    assert "HF_HUB_OFFLINE" not in yaml.safe_load(snapshot.read_text(encoding="utf-8"))["_env"]
    monkeypatch.delenv("HF_HUB_OFFLINE")  # a laptop that does not export it
    assert _changed(snapshot) == []
