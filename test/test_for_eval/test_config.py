# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Config IR: loading, versioning, and the services/workloads resolution rules."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pytest
from pydantic import TypeAdapter

from quark_eval import config
from quark_eval.config import (
    API_VERSION,
    ApiEngine,
    DockerRuntimeSpec,
    EvalRequest,
    Registry,
    ServedEngine,
    ServedRuntimeSpec,
    ServiceConfig,
    SubprocessRuntimeSpec,
    VllmEngine,
    Workload,
)
from quark_eval.errors import ConfigError


def _api(**fields):
    return {"engine": {"type": "api", **fields}}


def _req(**over):
    base = {
        "services": {"main": _api(url="http://h/v1")},
        "workloads": [{"backend": "echo", "service": "main", "tasks": ["t"]}],
    }
    base.update(over)
    return EvalRequest.model_validate(base)


def test_minimal_request_validates():
    r = _req()
    assert r.api_version == API_VERSION
    assert [w.backend for w in r.workloads] == ["echo"]
    assert r.backends() == ["echo"]


def test_service_for_named_reference():
    r = _req()
    assert r.service_for(r.workloads[0]).url == "http://h/v1"


def test_service_for_defaults_to_sole_service_when_unnamed():
    r = EvalRequest.model_validate(
        {"services": {"only": _api(url="http://x")}, "workloads": [{"backend": "echo", "tasks": ["t"]}]}
    )
    assert r.service_for(r.workloads[0]).url == "http://x"


def test_service_for_empty_services_returns_none():
    # No services defined at all → None (in-process backends need no endpoint).
    r = EvalRequest.model_validate({"services": {}, "workloads": [{"backend": "echo", "tasks": ["t"]}]})
    assert r.service_for(r.workloads[0]) is None


def test_a_dangling_reference_fails_however_the_request_is_built():
    wl = Workload(backend="echo", service="missing")
    with pytest.raises(ValueError, match="unknown service 'missing'"):
        EvalRequest(services={"a": ServiceConfig.model_validate(_api(url="http://x"))}, workloads=[wl])


def test_an_ambiguous_service_fails_however_the_request_is_built():
    wl = Workload(backend="echo")  # no service named, but two exist
    svc = ServiceConfig.model_validate(_api(url="http://x"))
    with pytest.raises(ValueError, match="must name a 'service'"):
        EvalRequest(services={"a": svc, "b": svc}, workloads=[wl])


def test_a_request_without_workloads_fails_however_it_is_built():
    with pytest.raises(ValueError, match="No workloads"):
        EvalRequest()
    with pytest.raises(ConfigError, match="^No workloads specified"):  # just the message, no pydantic report
        EvalRequest.load()


def test_an_engine_built_in_python_needs_no_type_but_a_config_does():
    assert ApiEngine(url="http://x").type == "api"
    assert ServiceConfig(engine=VllmEngine(model="m"), runtime=SubprocessRuntimeSpec()).managed
    with pytest.raises(ValueError, match="Unable to extract tag"):
        ServiceConfig.model_validate({"engine": {"url": "http://x"}})


def test_empty_workloads_rejected():
    with pytest.raises(ValueError, match="workloads"):
        EvalRequest.load(overrides={"services": {"m": _api(url="http://x")}, "workloads": []})


def test_dangling_reference_fails_at_load_time():
    # _validate_semantics resolves every workload up front → loud before any backend runs.
    with pytest.raises(ValueError, match="unknown service"):
        EvalRequest.load(
            overrides={"services": {"a": _api(url="http://x")}, "workloads": [{"backend": "echo", "service": "nope"}]}
        )


def test_unknown_api_version_rejected():
    with pytest.raises(ValueError, match="api_version"):
        EvalRequest.load(
            overrides={
                "api_version": "quark-eval/v999",
                "services": {"m": _api(url="http://x")},
                "workloads": [{"backend": "echo", "tasks": ["t"]}],
            }
        )


def test_an_override_changes_one_field_and_keeps_its_siblings(tmp_path):
    cfg = tmp_path / "run.yaml"
    cfg.write_text(
        "services: { main: { engine: { type: api, id: base-model, url: http://old } } }\n"
        "workloads: [ { backend: echo, service: main, tasks: [a] } ]\n"
    )
    # Override only the url; id must survive the deep-merge.
    r = EvalRequest.load(str(cfg), overrides={"services.main.engine.url": "http://new"})
    svc = r.services["main"]
    assert svc.url == "http://new" and svc.id == "base-model"


def _ids(*workloads):
    """The ids a request gives its workloads, each a backend name or a ``(backend, id)`` pair."""
    wls = [{"backend": w} if isinstance(w, str) else {"backend": w[0], "id": w[1]} for w in workloads]
    return [wl.id for wl in EvalRequest.model_validate({"workloads": wls}).workloads]


def test_a_backend_one_workload_uses_is_named_after_it():
    assert _ids("echo", "lm-eval") == ["echo", "lm-eval"]


def test_each_workload_of_a_repeated_backend_is_numbered_in_config_order():
    assert _ids("lm-eval", "echo", "lm-eval", "lm-eval") == ["lm-eval-1", "echo", "lm-eval-2", "lm-eval-3"]


def test_a_given_id_is_kept_and_the_unnamed_ones_keep_their_number():
    # Naming one workload of a repeated backend does not renumber the others.
    assert _ids(("lm-eval", "llama"), "lm-eval", ("lm-eval", "qwen")) == ["llama", "lm-eval-2", "qwen"]
    assert _ids(("lm-eval", "llama"), ("lm-eval", "qwen")) == ["llama", "qwen"]


def test_a_default_id_never_lands_on_a_given_id_or_another_backends_name():
    assert _ids("fake", "fake", "fake-1") == ["fake-2", "fake-3", "fake-1"]
    assert _ids(("echo", "lm-eval-2"), "lm-eval", "lm-eval") == ["lm-eval-2", "lm-eval-1", "lm-eval-3"]
    # A backend used once whose name another workload took is numbered instead.
    assert _ids(("echo", "lm-eval"), "lm-eval") == ["lm-eval", "lm-eval-1"]


def test_a_workload_id_must_be_unique():
    with pytest.raises(ValueError, match=r"used more than once: \['run'\]"):
        _ids(("echo", "run"), ("lm-eval", "run"))


@pytest.mark.parametrize("bad", ["", "a/b", "../up", ".hidden", "-x", "has space", "x" * 129])
def test_a_workload_id_is_a_plain_directory_name(bad):
    with pytest.raises(ValueError, match="id"):
        _ids(("echo", bad))


def test_workload_ids_that_differ_only_in_case_are_one_directory():
    with pytest.raises(ValueError, match=r"unique, ignoring case; used more than once: \['Foo', 'foo'\]"):
        _ids(("echo", "Foo"), ("lm-eval", "foo"))


def test_a_default_id_never_lands_on_a_given_id_in_another_case():
    assert _ids(("echo", "LM-EVAL"), "lm-eval") == ["LM-EVAL", "lm-eval-1"]
    assert _ids(("echo", "Lm-Eval-1"), "lm-eval", "lm-eval") == ["Lm-Eval-1", "lm-eval-2", "lm-eval-3"]


@pytest.mark.parametrize("name", ["quark_eval_result.yaml", "logs"])
def test_a_workload_id_can_be_a_name_quark_eval_writes_in_output_dir(name):
    # Workdirs live under output_dir/workloads/, apart from quark-eval's own files.
    assert _ids(("echo", name)) == [name]
    assert _ids(name) == [name]  # a backend so named keeps its plain default
    request = EvalRequest.model_validate({"output_dir": "o", "workloads": [{"backend": "echo", "id": name}]})
    assert request.workdir_for(request.workloads[0]) == Path("o", "workloads", name)


def test_a_workload_id_cannot_end_with_a_dot():
    with pytest.raises(ValueError, match="must not end with '.'"):
        _ids(("echo", "a."))


@pytest.mark.parametrize("bad", ["CON", "nul", "Aux.txt", "com1", "LPT9.log"])
def test_a_workload_id_cannot_be_a_windows_device_name(bad):
    with pytest.raises(ValueError, match="is a device name on Windows"):
        _ids(("echo", bad))


@pytest.mark.parametrize("good", ["console", "com10", "nul-run", "x" * 128])
def test_names_that_only_start_like_a_device_name_are_fine(good):
    assert _ids(("echo", good)) == [good]


def test_a_workload_validated_alone_has_no_name_yet():
    with pytest.raises(ValueError, match="has no id yet"):
        _ = Workload(backend="echo").name


def test_sampling_lives_in_args_not_a_typed_field():
    # Lean v1: no top-level limit/num_fewshot/seed, no generation block. args is free-form.
    fields = set(EvalRequest.model_fields)
    assert fields == {"api_version", "services", "workloads", "output_dir", "ext"}
    r = _req(
        workloads=[
            {
                "backend": "echo",
                "service": "main",
                "tasks": ["t"],
                "args": {"limit": 5, "gen_kwargs": {"temperature": 0.0}},
            }
        ]
    )
    assert r.workloads[0].args["limit"] == 5


def test_engine_type_is_required_and_checked():
    with pytest.raises(ValueError, match="type"):
        ServiceConfig.model_validate({"engine": {"url": "http://x"}})
    with pytest.raises(ValueError, match="'api', 'vllm'"):
        ServiceConfig.model_validate({"engine": {"type": "nim", "model": "/m"}})


def test_api_url_is_required():
    with pytest.raises(ValueError, match="url"):
        ServiceConfig.model_validate(_api(id="m"))


def test_flat_v1_service_fields_are_rejected():
    with pytest.raises(ValueError, match="engine"):
        ServiceConfig.model_validate({"url": "http://x"})


def _vllm(**service):
    return {"engine": {"type": "vllm", "model": "/m"}, "runtime": {"kind": "subprocess"}, **service}


def test_vllm_requires_model_and_runtime():
    with pytest.raises(ValueError, match="model"):
        ServiceConfig.model_validate({"engine": {"type": "vllm"}, "runtime": {"kind": "subprocess"}})
    with pytest.raises(ValueError, match="needs a 'runtime'"):
        ServiceConfig.model_validate({"engine": {"type": "vllm", "model": "/m"}})


def test_vllm_rejects_url_and_api_rejects_runtime_and_execution():
    with pytest.raises(ValueError, match="url"):
        ServiceConfig.model_validate(_vllm(engine={"type": "vllm", "model": "/m", "url": "http://x"}))
    for field, value in (("runtime", {"kind": "subprocess"}), ("execution", {"where": "local"})):
        with pytest.raises(ValueError, match=f"remove '{field}'"):
            ServiceConfig.model_validate({**_api(url="http://x"), field: value})


def test_unimplemented_runtime_and_execution_are_rejected():
    with pytest.raises(ValueError, match="kind"):
        ServiceConfig.model_validate(_vllm(runtime={"kind": "docker"}))
    with pytest.raises(ValueError, match="where"):
        ServiceConfig.model_validate(_vllm(execution={"where": "slurm"}))


def test_sglang_shares_the_served_engine_fields():
    svc = ServiceConfig.model_validate(
        _vllm(engine={"type": "sglang", "model": "/m", "args": ["--tp-size", "2"], "api_key": "k"})
    )
    assert svc.managed and svc.id == "/m" and svc.engine.args == ["--tp-size", "2"] and svc.api_key == "k"


def test_in_process_engines_default_to_an_in_process_local_service():
    onnx = [{"type": t, "model": "/m.onnx", "provider": "cpu"} for t in ("onnxruntime", "onnxruntime-genai")]
    for engine in (*onnx, {"type": "pytorch", "model": "/m"}):
        svc = ServiceConfig.model_validate({"engine": engine})
        assert svc.runtime.kind == "in_process" and svc.execution.where == "local"
        assert svc.in_process and not svc.managed and svc.url is None and svc.id == engine["model"]
    explicit = {"engine": {"type": "pytorch", "model": "/m"}, "runtime": {"kind": "in_process"}}
    assert ServiceConfig.model_validate(explicit).runtime.kind == "in_process"
    with pytest.raises(ValueError, match="provider"):  # onnxruntime-only field
        ServiceConfig.model_validate({"engine": {"type": "pytorch", "model": "/m", "provider": "cpu"}})


def test_runtime_must_match_where_the_engine_runs():
    with pytest.raises(ValueError, match="use runtime.kind: in_process"):
        ServiceConfig.model_validate({"engine": {"type": "pytorch", "model": "/m"}, "runtime": {"kind": "subprocess"}})
    with pytest.raises(ValueError, match="not loaded in-process"):
        ServiceConfig.model_validate(_vllm(runtime={"kind": "in_process"}))


def test_devices_are_pinned_through_runtime_env_not_a_gpus_field():
    svc = ServiceConfig.model_validate(_vllm(runtime={"kind": "subprocess", "env": {"HIP_VISIBLE_DEVICES": "0,1"}}))
    assert svc.runtime.env == {"HIP_VISIBLE_DEVICES": "0,1"}
    with pytest.raises(ValueError, match="gpus"):
        ServiceConfig.model_validate(_vllm(runtime={"kind": "subprocess", "gpus": [0, 1]}))


def test_the_port_is_a_number_or_auto_as_docker_s_is():
    assert ServiceConfig.model_validate(_vllm()).runtime.port == "auto"
    assert ServiceConfig.model_validate(_vllm(runtime={"kind": "subprocess", "port": 8000})).runtime.port == 8000
    with pytest.raises(ValueError, match="port"):
        ServiceConfig.model_validate(_vllm(runtime={"kind": "subprocess", "port": 0}))


def test_vllm_defaults():
    svc = ServiceConfig.model_validate(_vllm())
    assert svc.managed and svc.id == "/m" and svc.url is None
    assert svc.execution.where == "local" and svc.runtime.env == {}
    named = _vllm(engine={"type": "vllm", "model": "/m", "served_model_name": "alias"})
    assert ServiceConfig.model_validate(named).id == "alias"


def test_registry_builds_the_union_from_registered_specs():
    reg = Registry("type")

    @reg.register
    class NimEngine(ServedEngine):
        type: Literal["nim"]

    union = TypeAdapter(reg.union())
    assert isinstance(union.validate_python({"type": "nim", "model": "/m"}), NimEngine)
    with pytest.raises(ValueError, match="'nim'"):  # unknown tags list the registered ones
        union.validate_python({"type": "vllm", "model": "/m"})


def test_registry_rejects_a_second_spec_for_the_same_tag():
    with pytest.raises(ValueError, match="'vllm' is already registered by VllmEngine"):

        @config.engines.register
        class OtherVllm(ServedEngine):
            type: Literal["vllm"]


def test_load_plugins_loads_every_spec_entry_point(monkeypatch):
    loaded = []

    class _EP:
        def __init__(self, group):
            self.group = group

        def load(self):
            loaded.append(self.group)

    monkeypatch.setattr(config.importlib.metadata, "entry_points", lambda group: [_EP(group)])
    config.load_plugins()
    assert loaded == ["quark_eval.engines", "quark_eval.runtimes", "quark_eval.executions"]


# The execution providers quark-eval runs ONNX models on: the ones its end-to-end tests cover.
TESTED = ["cpu", "CPU", "Cpu", "cuda", "CUDA", "Cuda"]
UNTESTED = ["migraphx", "rocm", "tensorrt", "dml", "openvino", "qnn", "webgpu", "CPUExecutionProvider", "migrafx"]
ACCEPTED = {"onnxruntime": "cpu, cuda", "onnxruntime-genai": "amdgpu, cpu, cuda"}


def _onnx(engine_type, provider):
    return ServiceConfig.model_validate({"engine": {"type": engine_type, "model": "/m", "provider": provider}})


@pytest.mark.parametrize("engine_type", ["onnxruntime", "onnxruntime-genai"])
@pytest.mark.parametrize("provider", TESTED)
def test_onnx_engines_accept_the_tested_providers_in_any_case(engine_type, provider):
    assert _onnx(engine_type, provider).engine.provider == provider


@pytest.mark.parametrize("engine_type", ["onnxruntime", "onnxruntime-genai"])
@pytest.mark.parametrize("provider", UNTESTED)
def test_an_untested_provider_fails_when_the_config_loads_and_names_the_accepted_ones(engine_type, provider):
    message = f"engine.type '{engine_type}': provider '{provider}' is not an execution provider quark-eval runs ONNX"
    with pytest.raises(ValueError, match=f"{message} models on; use one of: {ACCEPTED[engine_type]}"):
        _onnx(engine_type, provider)


@pytest.mark.parametrize("provider", ["amdgpu", "AMDGPU", "AmdGpu"])
def test_only_onnxruntime_genai_runs_on_amdgpu(provider):
    # hip-ep on a ROCm GPU: ONNX Runtime GenAI's amdgpu provider loads it; ONNX Runtime's session cannot.
    assert _onnx("onnxruntime-genai", provider).engine.provider == provider
    with pytest.raises(ValueError, match=f"provider '{provider}' is not an execution provider quark-eval runs"):
        _onnx("onnxruntime", provider)


@pytest.mark.parametrize("engine_type", ["onnxruntime", "onnxruntime-genai"])
def test_an_onnx_engine_needs_a_provider(engine_type):
    with pytest.raises(ValueError, match="provider"):
        ServiceConfig.model_validate({"engine": {"type": engine_type, "model": "/m"}})


def _docker(**runtime):
    return _vllm(runtime={"kind": "docker", "image": "rocm/vllm:latest", **runtime})


def test_a_docker_runtime_names_its_image_with_env_port_and_args():
    svc = ServiceConfig.model_validate(_docker(env={"HIP_VISIBLE_DEVICES": "0"}, port=8000))
    assert isinstance(svc.runtime, DockerRuntimeSpec)
    assert svc.runtime.image == "rocm/vllm:latest" and svc.runtime.args == []
    assert svc.runtime.env == {"HIP_VISIBLE_DEVICES": "0"} and svc.runtime.port == 8000
    assert ServiceConfig.model_validate(_docker()).runtime.port == "auto"
    assert svc.managed and svc.execution.where == "local"
    with pytest.raises(ValueError, match="image"):
        ServiceConfig.model_validate(_vllm(runtime={"kind": "docker"}))


@pytest.mark.parametrize("port", [0, 70000, "any"])
def test_a_docker_port_is_a_port_number_or_auto(port):
    with pytest.raises(ValueError):
        ServiceConfig.model_validate(_docker(port=port))


def test_a_docker_runtime_needs_a_server_engine():
    with pytest.raises(ValueError, match="use runtime.kind: in_process"):
        ServiceConfig.model_validate(
            {"engine": {"type": "pytorch", "model": "/m"}, "runtime": {"kind": "docker", "image": "x"}}
        )
    with pytest.raises(ValueError, match="use kind: docker or subprocess"):
        ServiceConfig.model_validate(_vllm(runtime={"kind": "in_process"}))


@pytest.mark.parametrize(
    ("args", "flag"),
    [
        (["--name", "x"], "--name"),
        (["--rm"], "--rm"),
        (["--detach"], "--detach"),
        (["-d"], "--detach"),
        (["-td"], "--detach"),  # a cluster of shorthands
        (["--entrypoint", "bash"], "--entrypoint"),
        (["--publish", "8000:8000"], "--publish"),
        (["-p", "8000:8000"], "--publish"),
        (["-p8000:8000"], "--publish"),
        (["-P"], "--publish-all"),
        (["--network=host"], "--network"),
        (["--net", "host"], "--net"),
        (["--env", "A=1"], "--env"),
        (["-eA=1"], "--env"),
        (["--env-file", "f"], "--env-file"),
        (["-i"], "--interactive"),  # the container's env comes on the CLI's stdin
        (["-it"], "--interactive"),
        (["--interactive"], "--interactive"),
        (["--sig-proxy=false"], "--sig-proxy"),  # the graceful stop needs SIGTERM forwarded
        (["--label", "a=b", "-d"], "--detach"),  # after an option's value
    ],
)
def test_docker_args_reject_the_options_quark_eval_sets(args, flag):
    with pytest.raises(ValueError, match=f"must not set {flag} "):
        ServiceConfig.model_validate(_docker(args=args))


def test_docker_args_keep_every_other_option():
    # A shorthand that takes a value ends its cluster: the "d" in "-v/data:/data" is not --detach.
    args = ["--shm-size", "16g", "-v", "/data:/data:ro", "-v/data:/data", "-t", "--cap-add=SYS_PTRACE", "/x"]
    assert ServiceConfig.model_validate(_docker(args=args)).runtime.args == args


@pytest.mark.parametrize("args", [["--label", "-d"], ["-v", "-p"], ["--label=x", "--tmpfs", "-e"]])
def test_docker_args_read_an_options_value_as_its_value_not_as_an_option(args):
    assert ServiceConfig.model_validate(_docker(args=args)).runtime.args == args


@pytest.mark.parametrize(
    ("args", "options"),
    [
        (["--gpus", "all", "--shm-size=16g"], ["--gpus", "--shm-size"]),
        (["--gpus=device=1", "--init"], ["--gpus", "--init"]),
        (["--label", "--gpus"], ["--label"]),  # --gpus is the label's value
        (["-l", "--gpus", "-t", "--gpus", "all"], ["-l", "-t", "--gpus"]),
        (["-vt", "/a:/a"], ["-v"]),  # a shorthand that takes a value ends its cluster
    ],
)
def test_the_options_of_docker_args_leave_out_their_values(args, options):
    assert ServiceConfig.model_validate(_docker(args=args)).runtime.options == options


@pytest.mark.parametrize("key", ["#HF_TOKEN", "A=B", "A B", "A\tB", ""])
def test_a_docker_env_key_the_env_file_cannot_carry_is_rejected(key):
    with pytest.raises(ValueError, match="cannot reach the container"):
        ServiceConfig.model_validate(_docker(env={key: "1"}))


def test_a_config_file_is_read_as_utf8(tmp_path):
    cfg = tmp_path / "run.yaml"
    cfg.write_bytes(
        "services: { m: { engine: { type: api, id: Qwen\u2192caf\u00e9, url: http://x } } }\n"
        "workloads: [ { backend: echo, tasks: [t] } ]\n".encode()
    )
    assert EvalRequest.load(str(cfg)).services["m"].id == "Qwen\u2192caf\u00e9"


def test_the_port_and_env_of_a_server_launching_runtime_live_on_its_shared_base():
    assert issubclass(DockerRuntimeSpec, ServedRuntimeSpec)
    assert {"env", "port"} <= set(ServedRuntimeSpec.model_fields)
    assert "port" not in config.InProcessRuntimeSpec.model_fields
    svc = ServiceConfig.model_validate(_docker(port=18000, env={"A": "1"}))
    assert isinstance(svc.runtime, ServedRuntimeSpec) and svc.runtime.port == 18000
