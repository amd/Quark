# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Config IR: loading, versioning, and the services/workloads resolution rules."""

from __future__ import annotations

import re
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
    Mount,
    Registry,
    ServedEngine,
    ServedRuntimeSpec,
    ServiceConfig,
    SubprocessRuntimeSpec,
    VllmEngine,
    Workload,
)
from quark_eval.errors import ConfigError, OverrideReplacedWarning


def _api(**fields):
    return {"engine": {"type": "api", **fields}}


def _req(**over):
    base = {
        "services": {"main": _api(url="http://h/v1")},
        "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "service": "main", "tasks": ["t"]}],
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
        {
            "services": {"only": _api(url="http://x")},
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["t"]}],
        }
    )
    assert r.service_for(r.workloads[0]).url == "http://x"


def test_service_for_empty_services_returns_none():
    # No services defined at all → None (in-process backends need no endpoint).
    r = EvalRequest.model_validate(
        {"services": {}, "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["t"]}]}
    )
    assert r.service_for(r.workloads[0]) is None


def test_a_dangling_reference_fails_however_the_request_is_built():
    wl = Workload(runtime={"kind": "subprocess"}, backend="echo", service="missing")
    with pytest.raises(ValueError, match="unknown service 'missing'"):
        EvalRequest(services={"a": ServiceConfig.model_validate(_api(url="http://x"))}, workloads=[wl])


def test_an_ambiguous_service_fails_however_the_request_is_built():
    wl = Workload(runtime={"kind": "subprocess"}, backend="echo")  # no service named, but two exist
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
            overrides={
                "services": {"a": _api(url="http://x")},
                "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "service": "nope"}],
            }
        )


def test_unknown_api_version_rejected():
    with pytest.raises(ValueError, match="api_version"):
        EvalRequest.load(
            overrides={
                "api_version": "quark-eval/v999",
                "services": {"m": _api(url="http://x")},
                "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "tasks": ["t"]}],
            }
        )


def test_an_override_changes_one_field_and_keeps_its_siblings(tmp_path):
    cfg = tmp_path / "run.yaml"
    cfg.write_text(
        "services: { main: { engine: { type: api, id: base-model, url: http://old } } }\n"
        "workloads: [ { backend: echo, service: main, tasks: [a], runtime: { kind: subprocess } } ]\n"
    )
    # Override only the url; id must survive the deep-merge.
    r = EvalRequest.load(str(cfg), overrides={"services.main.engine.url": "http://new"})
    svc = r.services["main"]
    assert svc.url == "http://new" and svc.id == "base-model"


def _ids(*workloads):
    """The ids a request gives its workloads, each a backend name or a ``(backend, id)`` pair."""
    wls = [
        {"runtime": {"kind": "subprocess"}, "backend": w}
        if isinstance(w, str)
        else {"runtime": {"kind": "subprocess"}, "backend": w[0], "id": w[1]}
        for w in workloads
    ]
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
    request = EvalRequest.model_validate(
        {"output_dir": "o", "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "id": name}]}
    )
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
        _ = Workload(runtime={"kind": "subprocess"}, backend="echo").name


def test_sampling_lives_in_args_not_a_typed_field():
    # Lean v1: no top-level limit/num_fewshot/seed, no generation block. args is free-form.
    fields = set(EvalRequest.model_fields)
    assert fields == {"api_version", "services", "workloads", "output_dir", "ext", "containers", "compare_env"}
    r = _req(
        workloads=[
            {
                "runtime": {"kind": "subprocess"},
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
    with pytest.raises(ValueError, match=r"runtime\.docker\.image"):  # the field it lacks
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


@pytest.mark.parametrize("kind", ["subprocess", "docker"])
def test_runtime_gpus_lists_the_gpus_a_served_runtime_gets(kind):
    runtime = {"kind": kind, "image": "rocm/vllm:latest"} if kind == "docker" else {"kind": kind}
    assert ServiceConfig.model_validate(_vllm(runtime={**runtime, "gpus": [2, 0]})).runtime.gpus == [2, 0]
    assert ServiceConfig.model_validate(_vllm(runtime=runtime)).runtime.gpus is None  # every GPU


@pytest.mark.parametrize(
    ("gpus", "error"),
    [
        ([-1], "greater than or equal to 0"),
        ([0, 1, 0], "names a GPU more than once"),
        ([], "runtime.gpus is empty"),
        (2, "valid list"),  # a list only, no count
        (["0,1"], "valid integer"),
    ],
)
def test_runtime_gpus_is_a_list_of_distinct_indices(gpus, error):
    with pytest.raises(ValueError, match=error):
        ServiceConfig.model_validate(_vllm(runtime={"kind": "subprocess", "gpus": gpus}))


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
        (["--hostname", "a", "-d"], "--detach"),  # after an option's value
        (["--label", "a=b"], "--label"),  # set runtime.labels or containers.labels
        (["--label=a=b"], "--label"),
        (["-l", "a=b"], "--label"),
        (["-la=b"], "--label"),
        (["--label-file", "labels.txt"], "--label-file"),
        (["--gpus", "all"], "--gpus"),  # set runtime.gpus, on every machine
        (["--gpus=device=1"], "--gpus"),
        (["--device", "/dev/dri"], "--device"),
        (["--device=/dev/kfd"], "--device"),
        (["--runtime", "nvidia"], "--runtime"),
        (["--volume", "/data:/data"], "--volume"),  # set runtime.volumes
        (["--volume=/data:/data:ro"], "--volume"),
        (["-v", "/data:/data"], "--volume"),
        (["-v/data:/data"], "--volume"),
        (["-tv", "/data:/data"], "--volume"),
        (["--mount", "type=bind,source=/data,target=/data"], "--mount"),
        (["--shm-size", "16g"], "--shm-size"),  # set runtime.shm_size
        (["--shm-size=16g"], "--shm-size"),
    ],
)
def test_docker_args_reject_the_options_quark_eval_sets(args, flag):
    with pytest.raises(ValueError, match=f"must not set {flag} "):
        ServiceConfig.model_validate(_docker(args=args))


@pytest.mark.parametrize(
    ("args", "field"),
    [
        (["-v", "/data:/data"], "volumes"),
        (["--mount", "type=bind,source=/d,target=/d"], "volumes"),
        (["--shm-size", "16g"], "shm_size"),
    ],
)
def test_docker_args_point_at_the_field_for_mounts_and_shared_memory(args, field):
    with pytest.raises(ValueError, match=rf"set runtime\.{field} instead\."):
        ServiceConfig.model_validate(_docker(args=args))


def test_docker_args_keep_every_other_option():
    # A shorthand that takes a value ends its cluster: the "d" in "-udaemon" is not --detach.
    args = ["--memory", "16g", "-u", "1000:1000", "-udaemon", "-t", "--cap-add=SYS_PTRACE", "/x"]
    assert ServiceConfig.model_validate(_docker(args=args)).runtime.args == args


@pytest.mark.parametrize("args", [["--hostname", "-d"], ["-u", "-p"], ["--hostname=x", "--tmpfs", "-e"]])
def test_docker_args_read_an_options_value_as_its_value_not_as_an_option(args):
    assert ServiceConfig.model_validate(_docker(args=args)).runtime.args == args


@pytest.mark.parametrize(
    ("args", "options"),
    [
        (["--cap-add", "SYS_PTRACE", "--memory=16g"], ["--cap-add", "--memory"]),
        (["--ulimit=memlock=-1", "--init"], ["--ulimit", "--init"]),
        (["--hostname", "--gpus"], ["--hostname"]),  # --gpus is the hostname
        (["-h", "--gpus", "-t", "--ulimit", "x"], ["-h", "-t", "--ulimit"]),
        (["-wt", "/a"], ["-w"]),  # a shorthand that takes a value ends its cluster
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
        "workloads: [ { backend: echo, tasks: [t], runtime: { kind: subprocess } } ]\n".encode()
    )
    assert EvalRequest.load(str(cfg)).services["m"].id == "Qwen\u2192caf\u00e9"


def test_the_port_and_env_of_a_server_launching_runtime_live_on_its_shared_base():
    assert issubclass(DockerRuntimeSpec, ServedRuntimeSpec)
    assert {"env", "port"} <= set(ServedRuntimeSpec.model_fields)
    assert "port" not in config.InProcessRuntimeSpec.model_fields
    svc = ServiceConfig.model_validate(_docker(port=18000, env={"A": "1"}))
    assert isinstance(svc.runtime, ServedRuntimeSpec) and svc.runtime.port == 18000


def _served(*depends_on):
    return _vllm(depends_on=list(depends_on)) if depends_on else _vllm()


def _launching(services, uses=("a",)):
    """A request over ``services``, with one workload on each service in ``uses``."""
    workloads = [
        {"runtime": {"kind": "subprocess"}, "backend": "echo", "service": name, "tasks": ["t"]} for name in uses
    ]
    return EvalRequest.model_validate({"services": services, "workloads": workloads})


def test_depends_on_defaults_to_no_services_and_names_launched_ones():
    assert ServiceConfig.model_validate(_vllm()).depends_on == []
    request = _launching({"a": _served("b"), "b": _served()})
    assert request.services["a"].depends_on == ["b"]


def test_depends_on_naming_no_service_fails_when_the_config_loads():
    with pytest.raises(ValueError, match=r"service 'a' depends_on unknown service 'nope'; defined services: \['a'\]"):
        _launching({"a": _served("nope")})


@pytest.mark.parametrize(
    "services, cycle",
    [
        ({"a": _served("a")}, "a -> a"),  # a service naming itself is the shortest cycle
        ({"a": _served("b"), "b": _served("a")}, "a -> b -> a"),
        ({"a": _served("b"), "b": _served("c"), "c": _served("a")}, "a -> b -> c -> a"),
        ({"a": _served("b"), "b": _served("c"), "c": _served("b")}, "b -> c -> b"),  # a is not part of it
    ],
)
def test_a_cycle_in_depends_on_fails_when_the_config_loads(services, cycle):
    with pytest.raises(ValueError, match=f"depends_on has a cycle: {cycle}. Remove one of"):
        _launching(services)


def test_depends_on_is_checked_for_a_service_no_workload_uses():
    used = {"a": _served()}
    with pytest.raises(ValueError, match="service 'spare' depends_on unknown service 'nope'"):
        _launching({**used, "spare": _served("nope")})
    with pytest.raises(ValueError, match="has a cycle: spare -> other -> spare"):
        _launching({**used, "spare": _served("other"), "other": _served("spare")})


def test_a_name_twice_in_depends_on_is_refused():
    with pytest.raises(ValueError, match=r"depends_on names \['b'\] more than once; name each service once"):
        ServiceConfig.model_validate(_served("b", "b"))


_PYTORCH = {"engine": {"type": "pytorch", "model": "/m"}}


def test_any_service_may_depend_on_others_and_an_api_service_may_be_depended_on():
    # depends_on means "ready first": an api service is checked, a launched one started and waited for.
    request = _launching(
        {
            "a": _served("api"),
            "api": {**_api(url="http://h/v1"), "depends_on": ["b"]},
            "b": _served(),
            "local": {**_PYTORCH, "depends_on": ["b"]},
        },
        uses=("a", "local"),
    )
    assert request.services["api"].depends_on == ["b"] and request.services["local"].depends_on == ["b"]


def test_nothing_may_depend_on_an_in_process_model():
    message = (
        "service 'a' depends_on 'local', an in-process model: it runs inside its own workload's process, so "
        "there is nothing to wait for or reach; remove 'local' from its depends_on."
    )
    with pytest.raises(ValueError, match=re.escape(message)):
        _launching({"a": _served("local"), "local": _PYTORCH})


def test_an_api_services_health_path_is_a_path_and_only_for_one_something_depends_on():
    api = {**_api(url="http://h/v1"), "engine": {**_api(url="http://h/v1")["engine"], "health_path": "/ping"}}
    request = _launching({"a": _served("api"), "api": api})
    assert request.services["api"].engine.health_path == "/ping"
    with pytest.raises(ValueError, match="service 'api' sets engine.health_path, which is used only when another"):
        _launching({"a": _served(), "api": api})  # set but unused: nothing depends on it
    bad = {**api, "engine": {**api["engine"], "health_path": "ping"}}
    with pytest.raises(ValueError, match="engine.health_path 'ping' must be a path on the server, starting with '/'"):
        _launching({"a": _served("api"), "api": bad})


def test_the_service_graph_orders_what_the_roots_reach_each_after_what_it_depends_on():
    chain = config.ServiceGraph({"a": ["b"], "b": ["c"], "c": []})
    assert chain.order(["a"]) == ["c", "b", "a"]
    assert chain.order(["b"]) == ["c", "b"]  # only what the roots reach
    assert chain.needs("a") == ["c", "b"] and chain.needs("c") == []
    assert chain.needed(["b"]) == {"c"}
    diamond = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}
    order = config.ServiceGraph(diamond).order(["a"])
    assert sorted(order) == ["a", "b", "c", "d"]  # "b" and "c" may come in either order
    assert all(order.index(needed) < order.index(node) for node in order for needed in diamond[node])


def test_the_service_graph_without_edges_keeps_the_roots_as_given():
    # What keeps a config without depends_on starting its servers in the order of first use.
    assert config.ServiceGraph({"a": [], "b": [], "c": []}).order(["c", "a", "c", "b"]) == ["c", "a", "b"]
    assert config.ServiceGraph({}).order([]) == []


def test_depends_on_can_be_set_by_an_override_and_the_last_one_wins(tmp_path):
    cfg = tmp_path / "run.yaml"
    cfg.write_text(
        "services:\n"
        "  a: { engine: { type: vllm, model: /m }, runtime: { kind: subprocess } }\n"
        "  b: { engine: { type: vllm, model: /m }, runtime: { kind: subprocess } }\n"
        "  c: { engine: { type: vllm, model: /m }, runtime: { kind: subprocess } }\n"
        "workloads: [ { backend: echo, service: a, tasks: [t], runtime: { kind: subprocess } } ]\n"
    )
    request = EvalRequest.load(str(cfg), overrides={"services.a.depends_on": ["b"]})
    assert request.services["a"].depends_on == ["b"]
    with pytest.raises(ConfigError, match="service 'a' depends_on unknown service 'nope'"):
        EvalRequest.load(str(cfg), overrides={"services.a.depends_on": ["nope"]})
    with pytest.warns(OverrideReplacedWarning):  # set twice: the later value is the one used, and it says so
        twice = EvalRequest.load(
            str(cfg), overrides=[("services.a.depends_on", ["b"]), ("services.a.depends_on", ["c"])]
        )
    assert twice.services["a"].depends_on == ["c"]


def test_a_snapshot_with_depends_on_loads_to_the_same_request(tmp_path):
    request = _launching({"a": _served("b"), "b": _served(), "api": _api(url="http://h/v1")})
    snapshot = request.write_snapshot(tmp_path)
    again = EvalRequest.load(str(snapshot))
    assert again.services["a"].depends_on == ["b"] and again.services["api"].depends_on == []
    assert again.config_hash() == request.config_hash()


# ---- container labels ---------------------------------------------------------------------


def test_containers_labels_and_runtime_labels_are_validated_as_docker_takes_them():
    request = _req(containers={"labels": {"slurm_job_id": "42", "team": "quark"}})
    assert request.containers.labels == {"slurm_job_id": "42", "team": "quark"}
    svc = ServiceConfig.model_validate(_docker(labels={"team": "eval"}))
    assert svc.runtime.labels == {"team": "eval"}
    assert ServiceConfig.model_validate(_docker()).runtime.labels == {}
    assert _req().containers is None


@pytest.mark.parametrize(
    ("labels", "match"),
    [
        ({"quark-eval.owner": "me"}, "must not start with 'quark-eval.'"),
        ({"quark-eval.anything": "x"}, "must not start with 'quark-eval.'"),
        ({"": "x"}, "must not be empty or hold '='"),
        ({"a=b": "x"}, "must not be empty or hold '='"),
        ({"a": "x\ny"}, "must not hold a line break"),
        ({"a": "x\ry"}, "must not hold a line break"),
    ],
)
def test_a_label_docker_cannot_take_as_written_or_that_is_quark_evals_is_refused(labels, match):
    with pytest.raises(ValueError, match=f"containers.labels .*{match}"):
        _req(containers={"labels": labels})
    with pytest.raises(ValueError, match=f"runtime.labels .*{match}"):
        ServiceConfig.model_validate(_docker(labels=labels))


def test_containers_takes_only_labels():
    with pytest.raises(ValueError, match="extra"):
        _req(containers={"labels": {}, "env": {}})


# ---- a workload's runtime: how its backend itself runs (QUARK-1663) -------------------------


def _request(runtime=None, **workload):
    entry = {"runtime": {"kind": "subprocess"}, "backend": "echo", "service": "m", "tasks": ["t"], **workload}
    if runtime is not None:
        entry["runtime"] = runtime
    return EvalRequest.model_validate(
        {"services": {"m": {"engine": {"type": "api", "url": "http://h/v1"}}}, "workloads": [entry]}
    )


@pytest.mark.parametrize("runtime", [{}, {"runtime": None}], ids=["left out", "null"])
def test_a_workload_without_a_runtime_is_refused_naming_its_kinds(runtime):
    entry = {"backend": "echo", "id": "w", "tasks": ["t"], **runtime}
    refused = (
        "workload 'w': runtime is required: {kind: subprocess} runs the backend in its managed venv, "
        "{kind: docker, image: <image>} in a container of the image."
    )
    with pytest.raises(ValueError, match=re.escape(refused)):
        EvalRequest.model_validate({"workloads": [entry]})


def test_a_workload_runs_as_a_subprocess_or_in_a_docker_container():
    sub = _request({"kind": "subprocess"}).workloads[0].runtime
    assert isinstance(sub, config.SubprocessRuntimeSpec)
    docker = _request({"kind": "docker", "image": "rocm/pytorch:latest", "env": {"HF_HOME": "/hf"}}).workloads[0]
    assert isinstance(docker.runtime, DockerRuntimeSpec)
    assert (docker.runtime.image, docker.runtime.env) == ("rocm/pytorch:latest", {"HF_HOME": "/hf"})
    assert docker.runtime.environment == "image"  # the image's own packages unless the config says managed


def test_the_packages_a_container_runs_the_backend_with_are_the_images_or_a_managed_venv():
    for environment in ("image", "managed"):
        runtime = _request({"kind": "docker", "image": "i", "environment": environment}).workloads[0].runtime
        assert runtime.environment == environment
    with pytest.raises(ValueError, match="environment"):
        _request({"kind": "docker", "image": "i", "environment": "venv"})


@pytest.mark.parametrize(
    ("runtime", "message"),
    [
        pytest.param({"kind": "in_process"}, "cannot run a backend", id="in_process"),
        pytest.param({"kind": "subprocess", "port": 8000}, "runtime.port does not apply", id="subprocess-port"),
        pytest.param({"kind": "docker", "image": "i", "port": 8000}, "runtime.port does not apply", id="docker-port"),
        pytest.param(
            {"kind": "docker", "image": "i", "args": ["--cap-add", "SYS_PTRACE"]},
            "runtime.args does not apply",
            id="docker-args",
        ),
        pytest.param({"kind": "docker"}, "image", id="docker-needs-an-image"),
        pytest.param({"kind": "subprocess", "gpus": [0]}, "runtime.gpus does not apply", id="subprocess-gpus"),
    ],
)
def test_a_workloads_runtime_takes_the_fields_of_its_kind_and_refuses_the_rest(runtime, message):
    with pytest.raises(ValueError, match=message):
        _request(runtime)


# A value other than the default for each field a backend's runtime does not honor.
_NOT_HONORED = {
    "port": 8000,
    "args": ["--cap-add", "SYS_PTRACE"],
    "gpus": [0],
    "labels": {"team": "quark"},
    "volumes": ["/data:/data:ro"],
    "shm_size": "16g",
}


@pytest.mark.parametrize(("kind", "spec"), [("subprocess", SubprocessRuntimeSpec), ("docker", DockerRuntimeSpec)])
def test_every_field_a_servers_runtime_adds_is_honored_or_refused_for_a_workload(kind, spec):
    # A field added to a runtime for servers (#131's labels, #134's gpus) reaches a workload's
    # runtime too: it must be refused there until a backend's runtime honors it, never ignored.
    honored = Workload.BACKEND_RUNTIME_FIELDS[kind]
    others = set(spec.model_fields) - honored
    assert others <= set(_NOT_HONORED), (
        f"{sorted(others - set(_NOT_HONORED))}: honor it in a backend's runtime (add it to "
        "Workload.BACKEND_RUNTIME_FIELDS) or add a value here, so this test checks it is refused"
    )
    for name in others:
        runtime = {"kind": kind, "image": "i"} if kind == "docker" else {"kind": kind}
        with pytest.raises(ValueError, match=rf"runtime\.{name} does not apply to a workload"):
            _request({**runtime, name: _NOT_HONORED[name]})


def test_a_servers_runtime_takes_no_environment_it_is_a_workloads_choice():
    with pytest.raises(ValueError, match="applies to a workload's runtime"):
        ServiceConfig.model_validate(_docker(environment="managed"))
    assert ServiceConfig.model_validate(_docker()).runtime.environment == "image"  # the default is no choice


def test_the_runtime_of_a_workload_is_reached_by_an_override_like_any_other_node():
    request = _request({"kind": "docker", "image": "old"}, id="w")
    changed = request.with_overrides({"workloads[id=w].runtime.image": "new"})
    assert changed.workloads[0].runtime.image == "new"
    # Switching the kind re-selects the spec, so a field left over from the other kind fails.
    with pytest.raises(ValueError, match="image"):  # extra input: a subprocess runtime has no image
        request.with_overrides({"workloads[id=w].runtime.kind": "subprocess"})


def test_a_workloads_runtime_survives_being_dumped_and_validated_again():
    # What an override on a request built in Python, and a snapshot, do: the dump holds every field.
    for runtime in ({"kind": "subprocess"}, {"kind": "docker", "image": "i", "environment": "managed"}):
        request = _request(runtime)
        again = EvalRequest.model_validate(request.model_dump(mode="json", by_alias=True, exclude_none=True))
        assert again.workloads[0].runtime == request.workloads[0].runtime


def test_a_subprocess_runtime_hashes_as_no_runtime_and_a_container_does_not():
    # The same evaluation hashes the same: {kind: subprocess} is what leaving runtime out means.
    none, subprocess = _request(), _request({"kind": "subprocess"})
    assert none.config_hash() == subprocess.config_hash()
    assert "kind: subprocess" in subprocess.snapshot()  # the snapshot keeps what the config said
    assert _request({"kind": "docker", "image": "i"}).config_hash() != none.config_hash()


def test_a_workloads_environment_is_its_runtime_env_and_its_own_env_is_refused():
    # The same spec types on services and workloads: either kind takes an env.
    for runtime in (
        {"kind": "subprocess", "env": {"A": "1"}},
        {"kind": "docker", "image": "i", "env": {"A": "1"}},
    ):
        assert _request(runtime).workloads[0].backend_env == {"A": "1"}
        with pytest.raises(
            ValueError, match=re.escape("workload 'echo': env (B, C) is not a workload field: set it in runtime.env.")
        ):
            _request(runtime, env={"C": "1", "B": "2"})
    with pytest.raises(ValueError, match="set it in runtime.env"):  # even empty: one place for it
        _request(env={})


def test_a_subprocess_runtime_with_an_env_is_another_run_than_none():
    none = _request()
    assert _request({"kind": "subprocess", "env": {"A": "1"}}).config_hash() != none.config_hash()


def test_a_runtime_field_left_at_its_default_does_not_move_the_hash():
    # A field that arrives with its default (a docker runtime's environment) hashes as if left out,
    # so a config written before it existed keeps its hash; the runtime's kind always counts.
    def request(runtime):
        workload = {"runtime": runtime, "backend": "echo", "service": "m", "tasks": ["t"]}
        return EvalRequest.model_validate(
            {"services": {"m": {"engine": {"type": "api", "url": "http://h/v1"}}}, "workloads": [workload]}
        )

    docker = request({"kind": "docker", "image": "i:1"})
    assert docker.config_hash() == request({"kind": "docker", "image": "i:1", "environment": "image"}).config_hash()
    assert "environment: image" in docker.snapshot()  # the snapshot still records it
    assert request({"kind": "subprocess"}).config_hash() != docker.config_hash()


def test_a_request_hashes_as_its_own_snapshot_when_its_runtime_env_holds_only_secrets(tmp_path):
    request = _request({"kind": "subprocess", "env": {"HF_TOKEN": "hf_x"}})
    snapshot = tmp_path / "snapshot.yaml"
    snapshot.write_text(request.snapshot(), encoding="utf-8")
    # The snapshot leaves the token out, and with it the only thing that set this runtime apart.
    assert EvalRequest.load(snapshot).config_hash() == request.config_hash() == _request().config_hash()


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(
            {
                "workloads": [
                    {
                        "backend": "echo",
                        "tasks": ["t"],
                        "runtime": {"kind": "subprocess", "port": 8000, "env": {"HF_TOKEN": "hf_SECRET"}},
                    }
                ]
            },
            id="workload-runtime",
        ),
        pytest.param(
            {
                "services": {"m": {**_docker(environment="managed", env={"HF_TOKEN": "hf_SECRET"})}},
                "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "echo", "service": "m", "tasks": ["t"]}],
            },
            id="service-runtime",
        ),
    ],
)
def test_a_validation_error_does_not_quote_the_secrets_of_the_input_it_failed_on(raw):
    with pytest.raises(ValueError) as caught:  # the command line prints this error
        EvalRequest.model_validate(raw)
    assert "hf_SECRET" not in str(caught.value)


@pytest.mark.parametrize(
    ("model", "raw"),
    [
        pytest.param(
            Workload,
            {
                "backend": "echo",
                "tasks": ["t"],
                "runtime": {"kind": "subprocess", "port": 8000, "env": {"T": "hf_SECRET"}},
            },
            id="workload",
        ),
        pytest.param(
            ServiceConfig, _docker(environment="managed", env={"HF_TOKEN": "hf_SECRET"}), id="service-runtime"
        ),
        pytest.param(
            ServiceConfig,
            {"engine": {"type": "api", "api_key": "hf_SECRET"}},  # no url: the error quotes the engine
            id="engine",
        ),
    ],
)
def test_a_part_of_the_request_validated_on_its_own_does_not_quote_its_secrets_either(model, raw):
    with pytest.raises(ValueError) as caught:  # what Python code that builds one part gets
        model.model_validate(raw)
    assert "hf_SECRET" not in str(caught.value)


# ---- volumes and shm_size -----------------------------------------------------------------


def test_runtime_volumes_are_host_paths_mounted_at_container_paths():
    volumes = ["/data/eval:/mnt/eval:ro", "/scratch/out:/out"]
    assert ServiceConfig.model_validate(_docker(volumes=volumes)).runtime.volumes == volumes  # kept as written
    assert ServiceConfig.model_validate(_docker()).runtime.volumes == []
    assert Mount.parse("/data/eval:/mnt/eval:ro") == Mount("/data/eval", "/mnt/eval", "ro")
    assert Mount.parse("/scratch/out:/out") == Mount("/scratch/out", "/out", "rw")  # rw, Docker's default
    assert Mount.parse("/data/eval:/mnt//eval/").volume == "/data/eval:/mnt/eval:rw"  # as Docker cleans it


@pytest.mark.parametrize(
    ("entry", "error"),
    [
        ("/data/eval", "is not host:container"),  # no container path
        ("/data/eval:", "is not host:container"),
        (":/mnt/eval", "is not host:container"),
        ("", "is not host:container"),
        ("/a:/b:ro:rw", "is not host:container"),
        ("/data/eval:/mnt/eval:rx", "is not host:container"),  # neither ro nor rw
        ("/data/eval:/mnt/eval:", "is not host:container"),
        ("/data/eval:mnt/eval", "mounts at 'mnt/eval': the container path must be absolute"),
        ("evalcache:/mnt/eval", "mounts 'evalcache': the host path must be absolute"),  # a named volume
        ("./data:/mnt/eval", "the host path must be absolute"),
        ("~/data:/mnt/eval", "the host path must be absolute"),
    ],
)
def test_a_runtime_volume_that_is_not_a_mount_of_an_absolute_path_is_refused(entry, error):
    with pytest.raises(ValueError, match=f"runtime.volumes entry {re.escape(repr(entry))} .*{re.escape(error)}"):
        ServiceConfig.model_validate(_docker(volumes=["/ok:/ok", entry]))


@pytest.mark.parametrize(
    "volumes",
    [
        ["/a:/mnt/eval", "/b:/mnt/eval"],
        ["/a:/mnt/eval", "/b:/mnt/eval/"],  # the same path, as Docker cleans it
    ],
)
def test_two_runtime_volumes_at_one_container_path_are_refused(volumes):
    with pytest.raises(ValueError, match=f"runtime.volumes mounts /mnt/eval twice .*{re.escape(repr(volumes[1]))}"):
        ServiceConfig.model_validate(_docker(volumes=volumes))
    # One host path at two container paths, and a mount inside another, are two mounts.
    nested = ["/a:/mnt/eval", "/a:/mnt/other", "/b:/mnt/eval/sub"]
    assert ServiceConfig.model_validate(_docker(volumes=nested)).runtime.volumes == nested


@pytest.mark.parametrize("size", ["16g", "512m", "64M", "1.5g", "16gb", "16GiB", "16 g", "67108864", "1t"])
def test_runtime_shm_size_is_a_size_as_docker_writes_it(size):
    assert ServiceConfig.model_validate(_docker(shm_size=size)).runtime.shm_size == size  # kept as written
    assert ServiceConfig.model_validate(_docker()).runtime.shm_size is None


@pytest.mark.parametrize("size", ["", "g", "16 gigs", "-1g", "1.g", "0", "0g"])
def test_a_runtime_shm_size_docker_would_refuse_or_ignore_is_refused(size):
    # Docker refuses all but the zeros, which it takes for "the default" (64m).
    with pytest.raises(ValueError, match=f"runtime.shm_size {re.escape(repr(size))} is not a size above 0"):
        ServiceConfig.model_validate(_docker(shm_size=size))


def test_a_runtime_shm_size_is_text_not_a_number():
    with pytest.raises(ValueError, match="shm_size"):
        ServiceConfig.model_validate(_docker(shm_size=16))


@pytest.mark.parametrize("args", [["--ipc", "host"], ["--ipc=private"]])
def test_runtime_args_may_not_set_the_ipc_namespace_next_to_shm_size(args):
    with pytest.raises(ValueError, match="runtime.args must not set --ipc with runtime.shm_size set"):
        ServiceConfig.model_validate(_docker(shm_size="16g", args=args))
    assert ServiceConfig.model_validate(_docker(args=args)).runtime.args == args  # without it, as before


def test_runtime_volumes_and_shm_size_are_the_docker_runtimes_only():
    for field in ({"volumes": ["/a:/a"]}, {"shm_size": "16g"}):
        with pytest.raises(ValueError, match="[Ee]xtra"):
            ServiceConfig.model_validate(_vllm(runtime={"kind": "subprocess", **field}))
