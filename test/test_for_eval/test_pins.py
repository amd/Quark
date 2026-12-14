# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""How each layer of a run is pinned (QUARK-1703): the pin types, what the core fills, what a
backend declares, and what a plan and a result show."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from quark_eval import envs
from quark_eval.backend import BackendAdapter, Capabilities, EnvSpec, Invocation, Phase
from quark_eval.config import EvalRequest, ServiceConfig, SubprocessRuntimeSpec
from quark_eval.docker_runtime import DockerRuntime
from quark_eval.errors import PinError
from quark_eval.extensions import ExtensionManifest
from quark_eval.host import Host
from quark_eval.orchestrator import RunOrchestrator
from quark_eval.pins import CorePins, Layer, Pin, PinKind, PinTable
from quark_eval.registry import BackendRegistry
from quark_eval.result import BackendRun, QuarkResult

needs_docker = pytest.mark.skipif(
    Host.current().name in DockerRuntime.unsupported_hosts,
    reason=f"the docker runtime does not run on {Host.current().name}",
)
# The fakes run in this interpreter, not a managed venv.
pytestmark = pytest.mark.filterwarnings("ignore::quark_eval.errors.UnmanagedInterpreterWarning")


@pytest.fixture(autouse=True)
def _machine(monkeypatch, tmp_path):
    monkeypatch.setenv(envs.ACCELERATOR_VAR, "cpu")
    monkeypatch.setenv(envs.CACHE_VAR, str(tmp_path / "cache"))


# ---- Pin ----------------------------------------------------------------------------


@pytest.mark.parametrize("kind", [PinKind.RECORDED, PinKind.UNPINNED])
def test_a_recorded_or_unpinned_pin_needs_a_reason(kind):
    with pytest.raises(ValidationError, match="needs a reason"):
        Pin(kind=kind)


def test_an_unpinned_pin_has_no_value():
    with pytest.raises(ValidationError, match="no value"):
        Pin(kind=PinKind.UNPINNED, reason="why", value="abc")


@pytest.mark.parametrize("make", [Pin.lock, Pin.ref, Pin.digest])
def test_a_lock_ref_or_digest_is_declared_without_a_value_but_not_settled_without_one(make):
    declared = make()
    assert declared.pending
    with pytest.raises(PinError, match="no value was returned"):
        declared.settled()
    assert not make("abc").pending and make("abc").settled().value == "abc"


def test_a_pin_is_recorded_with_what_it_has_and_nothing_else():
    assert Pin.lock("88ad").record() == {"kind": "lock", "value": "88ad"}
    assert Pin.unpinned("why").record() == {"kind": "unpinned", "reason": "why"}
    assert Pin.recorded("seen", version="2.4.6").record() == {
        "kind": "recorded",
        "reason": "seen",
        "detail": {"version": "2.4.6"},
    }


def test_a_declared_pin_takes_the_value_and_detail_the_run_observed():
    merged = Pin.ref(version="declared").merged(Pin.ref("terminal-bench@2.1", tasks=3))
    assert (merged.kind, merged.value, merged.detail) == (
        PinKind.REF,
        "terminal-bench@2.1",
        {"version": "declared", "tasks": 3},
    )


def test_observing_another_pinned_kind_or_a_stronger_one_than_declared_is_an_error():
    with pytest.raises(PinError, match="declared as ref, but the run observed it as digest"):
        Pin.ref().merged(Pin.digest("sha256:1"))
    with pytest.raises(PinError, match="declared as recorded, but the run observed it as digest"):
        Pin.recorded("built locally").merged(Pin.digest("sha256:1"))
    with pytest.raises(PinError, match="declared as unpinned, but the run observed it as recorded"):
        Pin.unpinned("no ref").merged(Pin.recorded("seen"))


def test_a_run_may_report_a_weaker_kind_than_declared_with_its_reason():
    """Declare the strongest kind you can guarantee; the run says what it could not pin after all."""
    weaker = Pin.digest(image="x:1").merged(Pin.recorded("the image has no registry digest", image_id="sha256:a"))
    assert weaker.record() == {
        "kind": "recorded",
        "reason": "the image has no registry digest",
        "detail": {"image": "x:1", "image_id": "sha256:a"},
    }
    assert Pin.recorded("r").merged(Pin.unpinned("gone")).kind is PinKind.UNPINNED


def test_an_observed_value_other_than_the_declared_one_is_an_error_not_a_replacement():
    with pytest.raises(PinError, match="declared as ref ds@aaa, but the run observed ds@bbb"):
        Pin.ref("ds@aaa").merged(Pin.ref("ds@bbb"))
    assert Pin.ref("ds@aaa").merged(Pin.ref("ds@aaa", tasks=2)).detail == {"tasks": 2}
    assert Pin.ref("ds@aaa").merged(Pin.ref(tasks=2)).value == "ds@aaa"


def test_a_layer_of_several_items_is_one_pin_over_their_sorted_names_and_values():
    images = Pin.combined(PinKind.DIGEST, {"b": "sha256:2", "a": "sha256:1"}, source="harbor lock.json")
    assert images.value == Pin.combined(PinKind.DIGEST, {"a": "sha256:1", "b": "sha256:2"}).value
    assert images.value.startswith("sha256:") and len(images.value) == len("sha256:") + 64
    assert images.detail == {"source": "harbor lock.json", "items": {"a": "sha256:1", "b": "sha256:2"}}
    assert (
        Pin.combined(PinKind.DIGEST, {"a": "sha256:1"}).value != Pin.combined(PinKind.DIGEST, {"a": "sha256:2"}).value
    )
    with pytest.raises(ValueError, match="combined pins are lock, ref, digest, not recorded"):
        Pin.combined(PinKind.RECORDED, {"a": "1"})
    with pytest.raises(ValueError, match="at least one item"):
        Pin.combined(PinKind.REF, {})


def test_a_pin_is_frozen():
    with pytest.raises(ValidationError):
        Pin.lock("a").value = "b"  # type: ignore[misc]


# ---- PinTable -----------------------------------------------------------------------


def test_a_table_lists_layers_in_the_order_a_result_does_whatever_order_they_come_in():
    table = PinTable(
        {Layer.EXTENSIONS: Pin.digest("sha256:1"), Layer.HARNESS: Pin.lock("a"), Layer.BENCHMARK: Pin.ref("x")}
    )
    assert list(table) == [Layer.HARNESS, Layer.BENCHMARK, Layer.EXTENSIONS]
    assert list(table.record()) == ["harness", "benchmark", "extensions"]


def test_a_table_prints_one_line_per_layer_with_its_value_or_its_reason():
    table = PinTable(
        {Layer.HARNESS: Pin.lock("88ad"), Layer.MODEL: Pin.unpinned("not recorded"), Layer.SERVER: Pin.digest()}
    )
    lines = table.lines()
    assert lines[0].split() == ["harness", "lock", "88ad"]
    assert "unpinned" in lines[2] and "not recorded" in lines[2]
    assert "known when the run starts" in lines[1]


def test_what_a_run_observed_is_merged_into_the_declared_layers_only():
    table = PinTable({Layer.BENCHMARK: Pin.ref(), Layer.AGENT: Pin.unpinned("installs at run time")})
    merged = table.merged({Layer.BENCHMARK: Pin.ref("ds@1")})
    assert merged[Layer.BENCHMARK].value == "ds@1" and merged[Layer.AGENT].reason == "installs at run time"
    with pytest.raises(PinError, match="layer 'images', which the backend did not declare"):
        table.merged({Layer.IMAGES: Pin.recorded("seen")})
    with pytest.raises(PinError, match="layer 'harness', which the backend did not declare"):
        PinTable({Layer.HARNESS: Pin.lock("a")}).merged({Layer.HARNESS: Pin.lock("b")})
    # A layer's name is taken too (a backend may key its dict by string); a name that is no layer is a PinError.
    assert table.merged({"benchmark": Pin.ref("ds@1")})[Layer.BENCHMARK].value == "ds@1"
    with pytest.raises(PinError, match="returned a pin for 'bogus', which is not a layer"):
        table.merged({"bogus": Pin.ref("x")})


def test_the_core_merges_its_own_observations_into_its_own_layers():
    table = PinTable({Layer.SERVER: Pin.digest(image="x:1"), Layer.BENCHMARK: Pin.ref()})
    after = table.merged(
        {Layer.SERVER: Pin.recorded("no registry digest", image_id="sha256:a")}, allowed=Layer.core_layers()
    )
    assert after[Layer.SERVER].kind is PinKind.RECORDED and after[Layer.SERVER].detail["image"] == "x:1"
    with pytest.raises(PinError, match="layer 'server', which the backend did not declare"):
        table.merged({Layer.SERVER: Pin.digest("sha256:b")})  # a backend cannot touch a core layer
    assert Layer.core_layers() == {Layer.HARNESS, Layer.SERVER, Layer.MODEL, Layer.EXTENSIONS}


def test_a_table_is_settled_only_when_every_pinned_layer_has_a_value():
    assert PinTable({Layer.BENCHMARK: Pin.ref("x")}).settled()
    with pytest.raises(PinError, match=r"layer\(s\) benchmark, images"):
        PinTable({Layer.BENCHMARK: Pin.ref(), Layer.IMAGES: Pin.digest(), Layer.AGENT: Pin.unpinned("r")}).settled()


def test_a_backend_layer_is_one_of_benchmark_agent_and_images():
    assert Layer.backend_layers() == {Layer.BENCHMARK, Layer.AGENT, Layer.IMAGES}


# ---- what the core fills ------------------------------------------------------------


def test_the_harness_is_pinned_by_its_lock_or_unpinned_for_an_interpreter_of_the_users(monkeypatch):
    own = CorePins.harness(EnvSpec(python=Path(sys.executable), backend="lm-eval"))
    assert own.kind is PinKind.UNPINNED and "user's own" in own.reason and "QUARK_EVAL_LM_EVAL_PYTHON" not in own.reason
    monkeypatch.setenv("QUARK_EVAL_LM_EVAL_PYTHON", sys.executable)
    assert (
        "QUARK_EVAL_LM_EVAL_PYTHON" in CorePins.harness(EnvSpec(python=Path(sys.executable), backend="lm-eval")).reason
    )
    echo = BackendRegistry().resolve("echo")
    assert (pin := CorePins.harness(echo.native_env())).kind is PinKind.LOCK
    assert pin.value == echo.native_env().managed_venv.lock_digest


def _svc(engine: dict, **extra) -> ServiceConfig:
    return ServiceConfig.model_validate({"engine": engine, **extra})


def test_an_external_server_is_recorded_with_its_url_without_a_credential():
    svc = _svc({"type": "api", "url": "https://user:s3cret@host.example:8443/v1?api_key=abc#frag", "id": "m1"})
    pin = CorePins.server(svc, None)
    assert pin.kind is PinKind.RECORDED and "cannot be pinned" in pin.reason
    assert pin.detail == {"url": "https://host.example:8443/v1", "model": "m1"}
    assert "s3cret" not in str(pin.record()) and "abc" not in str(pin.record())


@pytest.mark.parametrize(
    ("url", "masked"),
    [
        ("http://127.0.0.1:8000/v1", "http://127.0.0.1:8000/v1"),
        ("http://[::1]:8000/v1", "http://[::1]:8000/v1"),
        ("http://h/v1", "http://h/v1"),
    ],
)
def test_a_url_keeps_its_host_port_and_path(url, masked):
    assert CorePins.masked_url(url) == masked


def test_a_model_the_backend_loads_itself_has_no_server_layer_and_no_service_has_neither_server_nor_model():
    svc = _svc({"type": "pytorch", "model": "/models/m"})
    assert CorePins.server(svc, None) is None
    assert CorePins.model(svc).detail == {"id": "/models/m"}
    assert CorePins.server(None, None) is None and CorePins.model(None) is None


def test_the_weights_behind_an_external_server_are_unknown_and_a_named_model_is_not_pinned_yet():
    external = CorePins.model(_svc({"type": "api", "url": "http://h/v1", "id": "m"}))
    assert external.kind is PinKind.UNPINNED and "unknown" in external.reason and external.detail == {"id": "m"}
    named = CorePins.model(_svc({"type": "vllm", "model": "Qwen/Qwen3-8B"}, runtime={"kind": "docker", "image": "i:1"}))
    assert named.kind is PinKind.UNPINNED and named.detail == {"id": "Qwen/Qwen3-8B"}


@needs_docker
def test_a_docker_server_is_pinned_by_its_image_digest_once_it_started(tmp_path):
    runtime = DockerRuntime(
        "m", _svc({"type": "vllm", "model": "/m"}, runtime={"kind": "docker", "image": "example/engine:1.0"}), tmp_path
    )
    assert (
        runtime.pin().pending and runtime.pin().kind is PinKind.DIGEST
    )  # declared; the digest comes with the container
    runtime.image_id = "sha256:aaa"
    local = runtime.pin()
    assert local.kind is PinKind.RECORDED and "id pins it on this daemon only" in local.reason
    assert local.detail == {"image": "example/engine:1.0", "image_id": "sha256:aaa"}
    runtime.image_digest = "example/engine@sha256:bbb"
    assert runtime.pin().record() == {
        "kind": "digest",
        "value": "example/engine@sha256:bbb",
        "detail": {"image": "example/engine:1.0"},
    }


def _bundle(root: Path) -> ExtensionManifest:
    (root / "lm-eval").mkdir(parents=True)
    (root / "manifest.yaml").write_text(yaml.safe_dump({"extensions": []}))
    (root / "lm-eval" / "mod.py").write_text("x = 1\n")
    return ExtensionManifest(root, [])


def test_the_extension_bundle_is_pinned_by_a_digest_of_its_files_that_python_does_not_change(tmp_path):
    manifest = _bundle(tmp_path / "ext")
    first = manifest.digest()
    assert CorePins.extensions(manifest).record() == {"kind": "digest", "value": f"sha256:{first}"}
    assert CorePins.extensions(None) is None
    (tmp_path / "ext" / "lm-eval" / "__pycache__").mkdir()
    (tmp_path / "ext" / "lm-eval" / "__pycache__" / "mod.cpython-312.pyc").write_bytes(b"\0\1")
    (tmp_path / "ext" / "pkg.egg-info").mkdir()
    (tmp_path / "ext" / "pkg.egg-info" / "PKG-INFO").write_text("built")
    assert manifest.digest() == first
    (tmp_path / "ext" / "lm-eval" / "mod.py").write_text("x = 2\n")
    assert manifest.digest() != first
    second = manifest.digest()
    for leftover in ("venv", ".ruff_cache", ".tox"):
        (tmp_path / "ext" / leftover).mkdir()
        (tmp_path / "ext" / leftover / "x").write_text("left by a tool")
    assert manifest.digest() == second


def test_two_bundles_with_different_files_never_share_a_digest(tmp_path):
    """Path and content are written with their lengths: a file whose content reads like a second
    file is not one."""
    one, two = tmp_path / "one", tmp_path / "two"
    for root in (one, two):
        root.mkdir()
        (root / "manifest.yaml").write_text(yaml.safe_dump({"extensions": []}))
    (one / "a").write_bytes(b"x\0b\0y")
    (two / "a").write_bytes(b"x")
    (two / "b").write_bytes(b"y")
    assert ExtensionManifest(one, []).digest() != ExtensionManifest(two, []).digest()


def test_a_runtime_plugin_that_imports_quark_eval_runtime_does_not_break_importing_quark_eval(tmp_path):
    """``import quark_eval`` reaches ``pins`` through ``backend``; ``config`` loads the runtime
    plugins while it imports, and a plugin that imports ``quark_eval.runtime`` reaches ``servers``,
    which imports ``pins``: that module must not import ``config`` at import time."""
    # The child gets no import aliasing (tests/utils/mounted_package.py): it names the package the run is
    # configured for.
    package = os.environ.get("QUARK_EVAL_TEST_PACKAGE", "quark_eval")
    (tmp_path / "qe_fake_plugin.py").write_text(f"from {package}.runtime import ServiceRuntime  # noqa: F401\n")
    info = tmp_path / "qe_fake_plugin-0.0.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: qe-fake-plugin\nVersion: 0.0.0\n")
    (info / "entry_points.txt").write_text("[quark_eval.runtimes]\nfake = qe_fake_plugin\n")
    proc = subprocess.run(
        [sys.executable, "-c", f"import sys; sys.path.insert(0, {str(tmp_path)!r}); import {package}; print('ok')"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        cwd=tmp_path,
    )
    assert proc.returncode == 0 and proc.stdout.strip() == "ok", proc.stderr


# ---- what a backend declares --------------------------------------------------------


def _every_backend():
    return BackendRegistry().available()


@pytest.mark.parametrize("name", _every_backend())
def test_every_built_in_backend_declares_exactly_the_layers_it_uses(name, tmp_path):
    adapter = BackendRegistry().resolve(name)
    service = ServiceConfig(engine={"type": "api", "url": "http://127.0.0.1:8000/v1", "id": "m"})
    request = EvalRequest.for_backend(
        name, ["t"], service=service, output_dir=str(tmp_path / "out"), runtime=SubprocessRuntimeSpec()
    )
    wl = request.workloads[0]
    declared = adapter.declared_pins(request, wl)
    assert set(declared) == set(adapter.layers) <= Layer.backend_layers()
    for layer, pin in declared.items():
        assert isinstance(pin, Pin), (name, layer)
        assert pin.kind in PinKind and (pin.kind in (PinKind.LOCK, PinKind.REF, PinKind.DIGEST) or pin.reason), (
            name,
            layer,
        )


def test_bfcl_pins_its_data_by_the_lock_its_data_ships_in_and_the_others_say_they_are_not_pinned(tmp_path):
    request = lambda name: EvalRequest.for_backend(  # noqa: E731
        name,
        ["t"],
        service=ServiceConfig(engine={"type": "api", "url": "http://h/v1", "id": "m"}),
        output_dir=str(tmp_path),
        runtime=SubprocessRuntimeSpec(),
    )
    registry = BackendRegistry()
    bfcl = registry.resolve("bfcl")
    pin = bfcl.declared_pins(request("bfcl"), request("bfcl").workloads[0])[Layer.BENCHMARK]
    assert pin.kind is PinKind.LOCK and pin.value == bfcl.native_env().managed_venv.lock_digest
    for name in ("lm-eval", "evalscope"):
        adapter = registry.resolve(name)
        pin = adapter.declared_pins(request(name), request(name).workloads[0])[Layer.BENCHMARK]
        assert pin.kind is PinKind.UNPINNED and "revision" in pin.reason, name


def test_evalscope_says_which_hub_its_datasets_come_from(tmp_path):
    def pin(**args):
        request = EvalRequest.for_backend(
            "evalscope",
            ["gsm8k"],
            service=ServiceConfig(engine={"type": "api", "url": "http://h/v1", "id": "m"}),
            args=args,
            output_dir=str(tmp_path),
            runtime=SubprocessRuntimeSpec(),
        )
        return BackendRegistry().resolve("evalscope").declared_pins(request, request.workloads[0])[Layer.BENCHMARK]

    assert "modelscope" in pin().reason and pin().detail == {"hub": "modelscope"}
    assert "huggingface" in pin(**{"dataset-hub": "huggingface"}).reason


class _Fake(BackendAdapter):
    """A backend that runs a Python snippet and declares the layers and pins it is given."""

    def __init__(self, layers, declared, observed=None, *, status="completed"):
        self.name = "fake"
        type(self).layers = frozenset(layers)
        self._declared, self._observed, self._status = declared, observed or {}, status

    def pins(self, request, wl):
        return dict(self._declared)

    def native_env(self, wl=None, svc=None):
        return EnvSpec(python=Path(sys.executable))

    def capabilities(self):
        return Capabilities(creates_containers=False, needs_url=False)

    def build_invocation(self, request, wl, workdir):
        return Invocation(phases=[Phase(argv=[sys.executable, "-c", "pass"])], cwd=workdir)

    def parse_output(self, request, wl, run_dir):
        run = BackendRun(backend={"name": "fake", "version": "1"}, status=self._status)
        run.observed_pins = dict(self._observed)
        return run


def _orchestrator(backend):
    registry = BackendRegistry()
    registry._extra[backend.name] = lambda: backend
    return RunOrchestrator(registry)


def _request(tmp_path, **extra):
    return EvalRequest.model_validate(
        {
            "services": {"m": {"engine": {"type": "api", "url": "http://user:pw@127.0.0.1:9/v1?k=v", "id": "tiny"}}},
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "fake", "service": "m", "tasks": ["t"]}],
            "output_dir": str(tmp_path / "out"),
            **extra,
        }
    )


def test_a_plan_shows_how_each_layer_is_pinned_before_anything_runs(tmp_path):
    backend = _Fake(
        {Layer.BENCHMARK, Layer.AGENT}, {Layer.BENCHMARK: Pin.ref(), Layer.AGENT: Pin.unpinned("installs at run time")}
    )
    plan = _orchestrator(backend).plan(_request(tmp_path))
    pins = plan.workload("fake").pins
    assert list(pins) == [Layer.HARNESS, Layer.SERVER, Layer.MODEL, Layer.BENCHMARK, Layer.AGENT]
    assert pins[Layer.SERVER].kind is PinKind.RECORDED and pins[Layer.BENCHMARK].pending
    text = str(plan)
    assert "  pins:" in text and "benchmark   ref       (known when the run starts)" in text
    assert "agent       unpinned  installs at run time" in text
    shown = "\n".join(pins.lines()) + str(pins.record())
    assert "pw" not in shown and "k=v" not in shown  # the pins mask the server's URL


def test_the_result_records_every_layer_under_provenance_pins_with_what_the_run_observed(tmp_path):
    backend = _Fake(
        {Layer.BENCHMARK, Layer.IMAGES},
        {Layer.BENCHMARK: Pin.ref(), Layer.IMAGES: Pin.recorded("built when the run starts")},
        {
            Layer.BENCHMARK: Pin.ref("ds@3", tasks=2),
            Layer.IMAGES: Pin.recorded("task images, as the harness left them", hello="sha256:1"),
        },
    )
    orchestrator = _orchestrator(backend)
    result = orchestrator.run(orchestrator.plan(_request(tmp_path)))
    run = result.run("fake")
    assert run.status == "completed", run.error
    pins = run.provenance["pins"]
    assert list(pins) == ["harness", "server", "model", "benchmark", "images"]
    assert pins["benchmark"] == {"kind": "ref", "value": "ds@3", "detail": {"tasks": 2}}
    assert (
        pins["images"]["detail"] == {"hello": "sha256:1"}
        and pins["images"]["reason"] == "task images, as the harness left them"
    )  # what the run saw wins
    assert pins["server"]["detail"] == {"url": "http://127.0.0.1:9/v1", "model": "tiny"}
    assert pins["harness"]["kind"] == "unpinned"  # the fake's interpreter is not quark-eval's venv
    written = yaml.safe_load(Path(result.path).read_text())
    assert written["runs"][0]["provenance"]["pins"] == pins
    assert "pins" not in written["runs"][0]  # what the backend returned is not a result field
    assert QuarkResult.load(result.path).run("fake").provenance["pins"] == pins


def test_a_completed_run_whose_backend_declared_a_ref_and_returned_no_value_fails_with_the_reason(tmp_path):
    backend = _Fake({Layer.BENCHMARK}, {Layer.BENCHMARK: Pin.ref()})
    orchestrator = _orchestrator(backend)
    run = orchestrator.run(orchestrator.plan(_request(tmp_path))).run("fake")
    assert (
        run.status == "failed" and "pins: layer(s) benchmark: declared pinned, but no value was returned" in run.error
    )
    assert run.provenance["pins"]["benchmark"] == {"kind": "ref"}  # recorded as declared, so the failure is explainable


def test_a_run_that_observes_a_layer_it_did_not_declare_or_another_kind_fails(tmp_path):
    undeclared = _Fake({Layer.BENCHMARK}, {Layer.BENCHMARK: Pin.unpinned("r")}, {Layer.AGENT: Pin.unpinned("r")})
    orchestrator = _orchestrator(undeclared)
    run = orchestrator.run(orchestrator.plan(_request(tmp_path))).run("fake")
    assert run.status == "failed" and "layer 'agent', which the backend did not declare" in run.error
    kind = _Fake({Layer.BENCHMARK}, {Layer.BENCHMARK: Pin.ref()}, {Layer.BENCHMARK: Pin.digest("d")})
    orchestrator = _orchestrator(kind)
    run = orchestrator.run(orchestrator.plan(_request(tmp_path))).run("fake")
    assert run.status == "failed" and "declared as ref, but the run observed it as digest" in run.error


def test_a_failed_run_is_not_failed_again_for_a_pin_that_has_no_value(tmp_path):
    backend = _Fake({Layer.BENCHMARK}, {Layer.BENCHMARK: Pin.ref()}, status="failed")
    orchestrator = _orchestrator(backend)
    run = orchestrator.run(orchestrator.plan(_request(tmp_path))).run("fake")
    assert run.status == "failed" and run.error is None
    assert run.provenance["pins"]["benchmark"] == {"kind": "ref"}


def test_a_backend_that_declares_other_layers_than_it_returns_is_refused_at_plan_time(tmp_path):
    backend = _Fake({Layer.BENCHMARK, Layer.AGENT}, {Layer.BENCHMARK: Pin.unpinned("r")})
    with pytest.raises(
        PinError, match=r"declares layers \['agent', 'benchmark'\] but pins\(\) returned \['benchmark'\]"
    ):
        _orchestrator(backend).plan(_request(tmp_path))


def test_a_declared_layer_a_workload_does_not_use_is_none_and_absent_from_the_result(tmp_path):
    backend = _Fake({Layer.BENCHMARK, Layer.AGENT}, {Layer.BENCHMARK: Pin.ref("ds@1"), Layer.AGENT: None})
    orchestrator = _orchestrator(backend)
    plan = orchestrator.plan(_request(tmp_path))
    assert Layer.AGENT not in plan.workload("fake").pins and Layer.BENCHMARK in plan.workload("fake").pins
    assert "agent" not in orchestrator.run(plan).run("fake").provenance["pins"]


@pytest.mark.parametrize("core_layer", [Layer.HARNESS, Layer.SERVER, Layer.MODEL, Layer.EXTENSIONS])
def test_a_backend_cannot_declare_a_layer_the_core_records(tmp_path, core_layer):
    backend = _Fake({core_layer}, {core_layer: Pin.unpinned("r")})
    with pytest.raises(PinError, match=f"declares layers \\['{core_layer.value}'\\], which the core records itself"):
        _orchestrator(backend).plan(_request(tmp_path))


def test_a_backend_that_does_not_declare_layers_is_refused_with_how_to_declare_them(tmp_path):
    backend = _Fake(set(), {})
    del type(backend).layers
    with pytest.raises(PinError, match="does not declare `layers`"):
        _orchestrator(backend).plan(_request(tmp_path))


def test_a_workload_with_no_service_has_only_the_harness_and_the_backends_layers(tmp_path):
    backend = _Fake({Layer.BENCHMARK}, {Layer.BENCHMARK: Pin.unpinned("r")})
    request = EvalRequest.model_validate(
        {
            "workloads": [{"runtime": {"kind": "subprocess"}, "backend": "fake", "tasks": ["t"]}],
            "output_dir": str(tmp_path / "out"),
        }
    )
    assert list(_orchestrator(backend).plan(request).workload("fake").pins) == [Layer.HARNESS, Layer.BENCHMARK]


def test_the_extension_bundle_is_a_layer_of_the_workloads_that_run_with_it(tmp_path):
    ext = tmp_path / "ext"
    _bundle(ext)
    (ext / "manifest.yaml").write_text(yaml.safe_dump({"extensions": []}))
    backend = _Fake(set(), {})
    plan = _orchestrator(backend).plan(_request(tmp_path, ext=str(ext)))
    pin = plan.workload("fake").pins[Layer.EXTENSIONS]
    assert pin.kind is PinKind.DIGEST and pin.value == f"sha256:{plan.manifest.digest()}"


def test_an_ext_bundle_edited_between_the_plan_and_the_run_fails_the_workload(tmp_path):
    ext = tmp_path / "ext"
    _bundle(ext)
    (ext / "manifest.yaml").write_text(yaml.safe_dump({"extensions": []}))
    backend = _Fake(set(), {})
    orchestrator = _orchestrator(backend)
    plan = orchestrator.plan(_request(tmp_path, ext=str(ext)))
    declared = plan.workload("fake").pins[Layer.EXTENSIONS].value
    (ext / "lm-eval" / "mod.py").write_text("x = 3\n")
    run = orchestrator.run(plan).run("fake")
    assert (
        run.status == "failed"
        and f"layer 'extensions': declared as digest {declared}, but the run observed sha256:" in run.error
    )
    assert (
        run.provenance["pins"]["extensions"]["value"] == declared
    )  # recorded as declared, so the failure is explainable
    unchanged = _orchestrator(_Fake(set(), {}))
    assert unchanged.run(unchanged.plan(_request(tmp_path, ext=str(ext)))).run("fake").status == "completed"


def test_a_failed_run_keeps_the_observations_that_are_valid_and_names_the_one_that_is_not(tmp_path):
    backend = _Fake(
        {Layer.BENCHMARK},
        {Layer.BENCHMARK: Pin.ref()},
        {Layer.BENCHMARK: Pin.ref("ds@3"), Layer.AGENT: Pin.unpinned("not declared")},
        status="failed",
    )
    orchestrator = _orchestrator(backend)
    run = orchestrator.run(orchestrator.plan(_request(tmp_path))).run("fake")
    assert (
        run.status == "failed"
        and run.error == "pins: the run returned a pin for layer 'agent', which the backend did not declare"
    )
    assert run.provenance["pins"]["benchmark"] == {"kind": "ref", "value": "ds@3"}


def test_a_run_may_report_a_declared_digest_as_recorded_when_it_could_not_pin_it(tmp_path):
    backend = _Fake(
        {Layer.IMAGES}, {Layer.IMAGES: Pin.digest()}, {Layer.IMAGES: Pin.recorded("built locally", hello="sha256:1")}
    )
    orchestrator = _orchestrator(backend)
    run = orchestrator.run(orchestrator.plan(_request(tmp_path))).run("fake")
    assert run.status == "completed", run.error
    assert run.provenance["pins"]["images"] == {
        "kind": "recorded",
        "reason": "built locally",
        "detail": {"hello": "sha256:1"},
    }


def test_the_pins_a_backend_returns_are_not_serialized_into_its_run():
    run = BackendRun(backend={"name": "x"}, status="completed", observed_pins={Layer.BENCHMARK: Pin.ref("a")})
    assert "observed_pins" not in run.model_dump() and "pins" not in run.model_dump()
