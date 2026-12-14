#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Released runtimes must satisfy the original request before activation."""

import json
import subprocess
import sys
from functools import partial
from pathlib import Path

import pytest

from quark.experimental.torch.quant_perf.pipeline.model_support import recover_runtime
from quark.experimental.torch.quant_perf.runtime import compatibility


@pytest.fixture
def recovery(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text('{"architectures":["NewModel"]}')
    monkeypatch.setattr(compatibility, "probe_support", lambda *args, **kwargs: {"status": "unsupported"})
    monkeypatch.setattr(
        compatibility,
        "discover_stable_releases",
        lambda *args, **kwargs: {
            "candidates": [{"version": str(i), "tag": f"v{i}", "evidence": {}} for i in range(5)],
        },
    )
    calls = []

    def install(candidate, **kwargs):
        calls.append(candidate["tag"])
        return {"python_exe": "/candidate/python", "env": {}}, {
            "status": "installed",
            "commands": [{"phase": "dependencies"}],
        }

    monkeypatch.setattr(compatibility, "_install_candidate", install)
    return dict(
        model_ref=str(tmp_path),
        consumer="vllm",
        session_dir=tmp_path,
        runtime_python="/original/python",
        model_impl="vllm",
        quark_root=tmp_path,
    ), calls


@pytest.mark.parametrize("healthy", [False, True])
def test_release_runtime_requires_real_original_health(recovery, monkeypatch, healthy):
    request, calls = recovery
    monkeypatch.setattr(
        compatibility,
        "probe_support",
        lambda *args, **kwargs: {
            "status": "unsupported" if kwargs["runtime_python"] == "/original/python" else "supported",
        },
    )
    result = recover_runtime(
        **request, verify=lambda runtime: (healthy and runtime["python_exe"] == "/candidate/python", "health failed")
    )
    assert bool(result["runtime"]) is healthy
    assert len(calls) == (1 if healthy else 3)
    assert result["attempts"][1]["verification"]["passed"] is healthy


def test_recovery_budget_retry_and_explicit_source(recovery, monkeypatch):
    request, calls = recovery
    result = recover_runtime(**request)
    assert calls == ["v0", "v1", "v2"]
    recover_runtime(**request, attempts=result["attempts"])
    assert calls == ["v0", "v1", "v2"]
    recover_runtime(**request, attempts=result["attempts"], retry=True)
    assert calls == ["v0", "v1", "v2"]
    before = len(calls)
    assert recover_runtime(**request, allow_install=False)["runtime"] is None
    assert len(calls) == before
    monkeypatch.setattr(
        compatibility, "_install_candidate", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("offline"))
    )
    assert recover_runtime(**request)["status"] == "unknown"


@pytest.mark.parametrize("implementation", ["auto", "vllm"])
def test_current_generic_preserves_explicit_native_policy(tmp_path, monkeypatch, implementation):
    from quark.experimental.torch.mix_precision.vllm_args import VllmArgs

    monkeypatch.setattr(VllmArgs, "resolve", lambda self, **kwargs: {"model_impl": implementation})
    monkeypatch.setattr(
        compatibility,
        "probe_support",
        lambda *args, **kwargs: {
            "status": "supported" if kwargs["model_impl"] == "transformers" else "unsupported",
            "effective_model_impl": kwargs["model_impl"],
        },
    )
    result = recover_runtime(
        str(tmp_path),
        consumer="vllm",
        session_dir=tmp_path,
        engine_args=[f"--model-impl={implementation}"],
        allow_install=False,
        verify=lambda runtime: (runtime["model_implementations"]["vllm"] == "transformers", ""),
    )
    assert bool(result["runtime"]) is (implementation == "auto")
    if result["runtime"]:
        assert result["runtime"]["model_implementations"] == {"vllm": "transformers"}


@pytest.mark.parametrize("consumer", ["transformers", "vllm"])
def test_official_stable_releases_are_bounded_and_checkpoint_hint_is_only_priority(monkeypatch, consumer):
    releases = [
        {"tag_name": tag, "published_at": "today"}
        for tag in ("v2.0rc1", "v1.0", *[f"v0.{i}" for i in reversed(range(9))])
    ]
    requests = []
    monkeypatch.setattr(compatibility, "_fetch", lambda url, **kwargs: requests.append(url) or json.dumps(releases))
    result = compatibility.discover_stable_releases(consumer, {"transformers_version": "0.7"})
    candidates = result["candidates"]
    assert len(candidates) == len(result["history"]) == 10
    assert candidates[0]["tag"] == ("v0.7" if consumer == "transformers" else "v1.0")
    assert all(candidate["tag"] != "v2.0rc1" and candidate["evidence"]["sha256"] for candidate in candidates)
    assert requests[0].startswith("https://api.github.com/repos/")


def test_release_discovery_uses_pypi_when_github_is_unavailable(monkeypatch):
    def fetch(url, **kwargs):
        if "api.github.com" in url:
            raise OSError("rate limited")
        return json.dumps(
            {
                "releases": {
                    "4.57.3": [{"upload_time_iso_8601": "today"}],
                    "5.22.1": [{"upload_time_iso_8601": "today"}],
                    "5.23.0rc1": [{}],
                    "5.23.0.dev1": [{}],
                    "5.23.0+vendor": [{}],
                    "5.23.0": [{"yanked": True}],
                }
            }
        )

    monkeypatch.setattr(compatibility, "_fetch", fetch)
    result = compatibility.discover_stable_releases("transformers", {"transformers_version": "4.57.3"})
    assert [c["version"] for c in result["candidates"]] == ["4.57.3", "5.22.1"]
    assert result["candidates"][0]["evidence"]["url"].startswith("https://pypi.org/")


def test_runtime_requirements_relax_only_explored_packages(tmp_path):
    (tmp_path / "requirements.txt").write_text("numpy>=2\n")
    (tmp_path / "pyproject.toml").write_text(
        '[project.optional-dependencies]\nquant_perf=["transformers>=5.5,<5.14", "requests>=2"]\n'
    )
    requirements = compatibility._requirements(tmp_path, ["quant_perf"], "transformers", "4.57.3")
    assert "transformers==4.57.3" in requirements
    assert "transformers>=5.5,<5.14" not in requirements
    assert "numpy>=2" in requirements and "requests>=2" in requirements


def test_failed_release_query_stays_unknown(monkeypatch, tmp_path):
    monkeypatch.setattr(compatibility, "_fetch", lambda *args, **kwargs: (_ for _ in ()).throw(OSError("offline")))
    result = compatibility.discover_stable_releases("vllm", {})
    assert result["status"] == "unknown" and "offline" in result["reason"]
    assert compatibility.discover_stable_releases("atom", {})["candidates"] == []
    (tmp_path / "config.json").write_text("{}")
    monkeypatch.setattr(compatibility, "probe_support", lambda *args, **kwargs: {"status": "unsupported"})
    result = recover_runtime(str(tmp_path), consumer="vllm", session_dir=tmp_path, model_impl="vllm")
    assert result["status"] == "unknown"


def test_abi_probe_reaches_selected_quark_library_check(tmp_path, monkeypatch):
    import importlib.util

    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: type("Origin", (), {"origin": str(tmp_path / "__init__.py")})()
    )
    assert compatibility._worker("abi", {})["status"] == "deferred_jit"


def test_official_torch_index_accepts_cdn_and_rejects_foreign_wheels(monkeypatch):
    from packaging.tags import Tag

    wheel = "torch-2.11.0%2Brocm7.2-cp312-cp312-manylinux_2_28_x86_64.whl"
    official = f"https://download-r2.pytorch.org/whl/rocm7.2/{wheel}"
    page = "".join(
        f'<a href="{url}">wheel</a>'
        for url in (official, official.replace("2.11.0", "2.13.0").replace("download-r2.pytorch.org", "example.com"))
    )
    monkeypatch.setattr(compatibility, "_fetch", lambda *args, **kwargs: page)
    monkeypatch.setattr("packaging.tags.sys_tags", lambda: iter([Tag("cp312", "cp312", "manylinux_2_28_x86_64")]))
    assert compatibility._torch_requirement({"rocm": "7.2.0"}, ["torch>=2.11"]) == f"torch @ {official}"


@pytest.mark.parametrize("phase", ["plan", "dependencies", "plan_timeout", "bootstrap_preflight"])
def test_preflight_rejections_preserve_installation_budget(recovery, monkeypatch, phase):
    request, calls = recovery

    def install(candidate, **kwargs):
        calls.append(candidate["tag"])
        if candidate["tag"] in {"v0", "v1"}:
            error = ValueError("No compatible official wheel")
            error.runtime_manifest = {"commands": [{"phase": phase}], "definitive": True}
            if phase == "plan_timeout":
                error.runtime_manifest["timed_out_phase"] = "plan"
                error.runtime_manifest["definitive"] = False
            if phase == "bootstrap_preflight":
                error.runtime_manifest["commands"] = [{"phase": "bootstrap"}, {"phase": "plan"}]
            raise error
        return {"python_exe": "/candidate/python", "env": {}}, {
            "status": "installed",
            "commands": [{"phase": "dependencies"}],
        }

    monkeypatch.setattr(compatibility, "_install_candidate", install)
    result = recover_runtime(**request)
    assert calls == (["v0", "v1", "v2", "v3", "v4"] if phase in {"plan", "bootstrap_preflight"} else ["v0", "v1", "v2"])
    assert result["runtime"] is None


@pytest.mark.parametrize("budget", [0, 1800])
def test_candidate_install_budget_excludes_verification(recovery, monkeypatch, budget):
    request, calls = recovery
    clock = [0]
    monkeypatch.setattr(compatibility.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(compatibility, "_INSTALL_TIMEOUT", budget)

    def install(candidate, **kwargs):
        calls.append(candidate["tag"])
        assert 0 < kwargs["timeout_s"] <= budget
        clock[0] += 600
        return {"python_exe": "/candidate/python", "env": {}}, {"commands": [{"phase": "dependencies"}]}

    def verify(runtime):
        clock[0] += 1200
        return False, "model verification failed"

    monkeypatch.setattr(compatibility, "_install_candidate", install)
    result = recover_runtime(**request, verify=verify)
    assert calls == (["v0", "v1", "v2"] if budget else [])
    assert result["status"] == "unknown" and "budget exhausted" in result["reason"]
    assert [attempt["tag"] for attempt in result["attempts"] if "tag" in attempt] == calls


@pytest.mark.parametrize("serialized", [False, True])
def test_missing_native_parser_preserves_explicit_policy_for_candidates(recovery, monkeypatch, serialized):
    from quark.experimental.torch.mix_precision.vllm_args import VllmArgs

    request, calls = recovery
    request.update(
        model_impl="auto", engine_args=["--model_impl=vllm", "--trust-remote-code", "--no-trust-remote-code"]
    )
    error = ValueError("removed API") if serialized else ImportError("No module named vllm")
    if serialized:
        error.code = "runtime_api_error"
    monkeypatch.setattr(VllmArgs, "resolve", lambda *args, **kwargs: (_ for _ in ()).throw(error))
    policies = []
    monkeypatch.setattr(
        compatibility, "probe_support", lambda *args, **kwargs: policies.append(kwargs) or {"status": "unsupported"}
    )
    result = recover_runtime(**request)
    assert calls == ["v0", "v1", "v2"]
    assert all(
        item["model_impl"] == "vllm" and not item["trust_remote_code"] and item["engine_args"] == request["engine_args"]
        for item in policies
    )
    assert result["attempts"][0]["support"]["parser_status"] == "unknown"


@pytest.mark.parametrize(
    "error_type,code", [("ImportError", "runtime_api_error"), ("ValueError", "invalid_runtime_configuration")]
)
def test_selected_parser_preserves_worker_diagnostic(monkeypatch, error_type, code):
    from quark.experimental.torch.mix_precision.vllm_args import _parse_selected

    message = "removed API" if error_type == "ImportError" else "Invalid vLLM engine arguments: unknown option"
    payload = {"error": message, "exception_type": error_type, "diagnostic": f"{error_type}: {message}"}
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, "QUARK_VLLM_ARGS=" + json.dumps(payload)),
    )
    _parse_selected.cache_clear()
    with pytest.raises(ValueError) as caught:
        _parse_selected("/selected/python", (), ())
    assert caught.value.code == code
    assert caught.value.diagnostic == payload["diagnostic"]


def test_accelerator_plan_rejects_cpu_build():
    version = "2.8+cpu"
    url = "https://download.pytorch.org/torch-2.8+cpu.whl"
    report = {"install": [{"metadata": {"name": "torch", "version": version}, "download_info": {"url": url}}]}
    with pytest.raises(ValueError, match="provenance"):
        compatibility._validate_accelerator_plan(report, {"rocm": "7.2.0"})


def test_probe_uses_actual_python_without_working_directory_imports(monkeypatch):
    from quark.experimental.torch.quant_perf.evaluation import execution

    calls = []
    monkeypatch.setattr(
        execution,
        "run_isolated_subprocess",
        lambda command, **kwargs: (
            calls.append((command, kwargs))
            or subprocess.CompletedProcess(command, 0, 'QUARK_RUNTIME_RESULT={"ok":true}', "")
        ),
    )
    assert compatibility.probe_runtime("/candidate/python", {"PYTHONPATH": ""})["ok"]
    assert calls[0][0][0] == "/candidate/python"
    assert calls[0][1]["env"]["PYTHONSAFEPATH"] == "1"
    assert calls[0][1]["env"]["PYTHONPATH"] == ""


@pytest.mark.parametrize("distribution", ["amd-aiter", "aiter", ""])
def test_retained_requirements_probe_reads_declared_dependencies(monkeypatch, distribution):
    def requires(name):
        if name != distribution:
            raise compatibility.importlib.metadata.PackageNotFoundError(name)
        return ["pybind11>=3.0.1", "flydsl==0.2.0", "pytest; extra == 'test'"]

    monkeypatch.setattr(compatibility.importlib.metadata, "requires", requires)
    result = compatibility._worker("retained_requirements", {"packages": ["aiter"]})
    assert result["providers"] == ({"aiter": distribution} if distribution else {})
    assert result["requirements"] == (["pybind11>=3.0.1", "flydsl==0.2.0"] if distribution else [])


@pytest.fixture
def installer_transaction(tmp_path, monkeypatch):
    from quark.experimental.torch.quant_perf.evaluation import execution

    root = tmp_path / "task"
    for name in ("quark", "skills"):
        (root / name).mkdir(parents=True)
    (root / "quark/code.py").write_text("task_code = True\n")
    (root / "quark/version.txt").write_text("0.14\n")
    (root / "quark/stale.so").write_bytes(b"stale native ABI")
    (root / "requirements.txt").write_text("numpy>=2\n")
    (root / "pyproject.toml").write_text(
        '[project]\n[project.optional-dependencies]\nquant_perf=["transformers>=5,<6"]\n'
    )
    sdk_root = tmp_path / "rocm"
    sdk = sdk_root / "share/amd_smi"
    sdk.mkdir(parents=True)
    (sdk / "pyproject.toml").write_text('[project]\nname="amdsmi"\nversion="26.2.2"\n')
    for name in ("build", "amdsmi.egg-info", "__pycache__"):
        (sdk / name).mkdir()
        (sdk / name / "stale").write_text("build residue")
    commands = []
    torch = {
        "metadata": {"name": "torch", "version": "2.8+rocm7.2"},
        "download_info": {
            "url": "https://download.pytorch.org/torch-2.8+rocm7.2-cp312-cp312-linux_x86_64.whl",
            "archive_info": {"hashes": {"sha256": "a" * 64}},
        },
    }
    conditions = {
        "consumer": "transformers",
        "fault": "",
        "accelerator": {"rocm": "7.2.0", "cuda": ""},
        "torch": torch,
        "quark_requirement": "amd-quark>=0.8.99",
        "kernel_requirements": ["pybind11>=3.0.1", "flydsl==0.2.0", "torch>=2.8", "vllm>=5", "amd-quark>=0.14"],
    }

    def run(command, **kwargs):
        commands.append(command)
        if "--report" in command and Path(command[command.index("--report") + 1]).stem == "source-plan":
            conditions["source_env"] = dict(kwargs["env"])
        if "--report" in command:
            phase = Path(command[command.index("--report") + 1]).stem
            packages = (
                [torch]
                if conditions["consumer"] == "vllm"
                else [
                    {
                        "metadata": {"name": "transformers", "version": "5.0"},
                        "download_info": {
                            "url": "https://files.pythonhosted.org/transformers-5.0-py3-none-any.whl",
                            "archive_info": {"hashes": {"sha256": "b" * 64}},
                        },
                    }
                ]
            )
            if phase == "bootstrap-plan":
                packages = [{**torch, "metadata": {"name": "setuptools", "version": "77.0"}}]
            elif phase == "source-plan" and conditions["fault"] != "delta_torch":
                packages = []
            if conditions["consumer"] == "vllm" and phase != "bootstrap-plan":
                packages.append(
                    {
                        "metadata": {"name": "vllm", "version": "5.0"},
                        "download_info": {
                            "url": "https://github.com/vllm-project/vllm/archive/refs/tags/v1.0.tar.gz",
                            "archive_info": {"hashes": {"sha256": "b" * 64}},
                        },
                    }
                )
            if phase == "plan" and conditions.get("dependency_only"):
                packages = []
            if phase == "plan" and conditions.get("extra_package"):
                packages.append(
                    {
                        "metadata": {"name": conditions["extra_package"], "version": "1.0"},
                        "download_info": {
                            "url": conditions.get("extra_url", "https://files.pythonhosted.org/tokenizers.whl"),
                            "archive_info": {"hashes": {"sha256": "c" * 64}},
                        },
                    }
                )
            if phase == "restoration-plan":
                packages = [
                    {
                        "metadata": {"name": "torchvision", "version": "0.23"},
                        "download_info": {
                            "url": conditions["restoration_url"],
                            "archive_info": {"hashes": {"sha256": "c" * 64}},
                        },
                    }
                ]
            Path(command[command.index("--report") + 1]).write_text(json.dumps({"install": packages}))
        if "wheel" in command and conditions["fault"] != "missing_wheel":
            (
                Path(command[command.index("--wheel-dir") + 1]) / f"{conditions['consumer']}-5.0-py3-none-any.whl"
            ).write_bytes(b"built wheel")
        if conditions["fault"] == "code" and Path(command[-1]).name == "quark-source":
            (Path(command[-1]) / "quark/code.py").write_text("installed_code_changed = True\n")
        if conditions["fault"] == "unrelated_dependency" and command[-1] == "check":
            return subprocess.CompletedProcess(command, 1, "pygobject requires pycairo", "")
        return subprocess.CompletedProcess(command, 0, "ok", "")

    def probe(python, env, *, purpose, **kwargs):
        if purpose == "retained_requirements":
            assert python == sys.executable
            assert kwargs["payload"] == {"packages": ["aiter"]}
            return {"providers": {"aiter": "amd-aiter"}, "requirements": conditions["kernel_requirements"]}
        if purpose in {"abi", "dependencies"}:
            if conditions["fault"] == "abi":
                raise ValueError("selected native ABI mismatch")
            return {"status": "verified"}
        snapshot = root / "quark" if python == sys.executable else Path(python).parents[2] / "quark-source/quark"
        overlay = env.get("PYTHONPATH", "").split(":")[0].endswith("packages")
        return {
            "accelerator": conditions["accelerator"],
            "packages": {
                "transformers": {
                    "version": "5.0"
                    if (overlay and not conditions.get("dependency_only")) or python != sys.executable
                    else conditions.get("original_transformers", "4.57"),
                    "origin": str(Path(env["PYTHONPATH"].split(":")[0]) / "transformers/__init__.py")
                    if overlay and not conditions.get("dependency_only")
                    else str(Path(python).parents[1] / "site-packages/transformers/__init__.py"),
                },
                **{
                    name: {
                        "version": conditions["torch"]["metadata"]["version"]
                        if name == "torch"
                        else ("0.12.post1" if python == sys.executable else "0.14")
                        if name == "quark"
                        else "5.0",
                        "origin": str(Path(python).parents[1] / f"site-packages/{name}/__init__.py"),
                    }
                    for name in ("vllm", "torch", "quark")
                },
                "aiter": {"origin": str(root / "kernel/aiter/__init__.py"), "version": "0.1.16"},
            },
            "quark_code_identity": compatibility._code_identity(snapshot),
        }

    def materialize(candidate, directory, manifest, **kwargs):
        source = directory / "runtime-source"
        source.mkdir()
        return source

    monkeypatch.setattr(compatibility, "materialize_runtime_source", materialize)
    monkeypatch.setattr(execution, "run_isolated_subprocess", run)
    monkeypatch.setattr(compatibility, "probe_runtime", probe)

    def torch_requirement(accelerator, requirements, *args, **kwargs):
        conditions["torch_requirements"] = requirements
        return "torch"

    monkeypatch.setattr(compatibility, "_torch_requirement", torch_requirement)
    monkeypatch.setattr(
        compatibility,
        "_fetch",
        lambda url, **kwargs: (
            conditions["quark_requirement"]
            if url.endswith("requirements/rocm.txt")
            else '[build-system]\nrequires=["torch==2.8"]\n'
        ),
    )
    install = partial(
        compatibility._install_candidate,
        {"version": "5.0", "tag": "v5.0"},
        session_dir=root.parent,
        quark_root=root,
        runtime_python=sys.executable,
        runtime_env={"ROCM_PATH": str(sdk_root), "PYTHONPATH": str(root / "kernel")},
        required_extras=["quant_perf"],
    )
    return root, commands, conditions, install


@pytest.mark.parametrize("platform", ["rocm", "cuda", "missing"])
def test_installer_provisions_selected_sdk_without_modifying_it(installer_transaction, platform):
    root, commands, conditions, install = installer_transaction
    conditions["consumer"] = "vllm"
    sdk = root.parent / "rocm/share/amd_smi"
    if platform == "missing":
        (sdk / "pyproject.toml").unlink()
        with pytest.raises(ValueError, match="ROCm SDK Python binding") as caught:
            install(consumer="vllm")
        assert commands == [] and caught.value.runtime_manifest["definitive"]
        return
    if platform == "cuda":
        conditions["accelerator"] = {"rocm": "", "cuda": "12.8"}
        conditions["torch"]["metadata"]["version"] = "2.8+cu128"
        conditions["torch"]["download_info"]["url"] = "https://download.pytorch.org/torch-2.8+cu128.whl"
    before = {path.relative_to(sdk): path.read_bytes() for path in sdk.rglob("*") if path.is_file()}
    runtime, manifest = (
        install(consumer="vllm", runtime_env={"PYTHONPATH": str(root)})
        if platform == "cuda"
        else install(consumer="vllm")
    )
    if platform == "cuda":
        assert "retained_requirements" not in manifest
    assert "TMPDIR" not in runtime["env"]
    phases = [entry["phase"] for entry in manifest["commands"]]
    assert ("platform" in phases) == (platform == "rocm")
    if platform == "rocm":
        command = manifest["commands"][phases.index("platform")]["command"]
        copied = Path(command[-1])
        assert copied.parent == Path(manifest["manifest_path"]).parent and copied != sdk
        assert "--no-deps" in command and "--no-build-isolation" in command
        assert not any((copied / name).exists() for name in ("build", "amdsmi.egg-info", "__pycache__"))
        assert manifest["platform_binding"] == {"source": str(sdk), "version": "26.2.2"}
    assert before == {path.relative_to(sdk): path.read_bytes() for path in sdk.rglob("*") if path.is_file()}
    compatibility._discard_candidate_payload(manifest)
    assert not (Path(manifest["manifest_path"]).parent / "platform-sdk").exists()


@pytest.mark.parametrize("consumer", ["transformers", "vllm"])
def test_installer_keeps_task_code_dependency_constraints_and_native_abi(installer_transaction, consumer):
    root, commands, conditions, install = installer_transaction
    conditions["consumer"] = consumer
    conditions["quark_requirement"] = (
        "# Official ROCm requirements\n-r common.txt\n"
        'amd-quark==0.12.post1; sys_platform == "unknown-platform"\n'
        "amd-quark>=0.8.99 # compatible task version\n"
    )
    identity = compatibility._code_identity(root / "quark")
    (root / "quark/test").mkdir()
    (root / "quark/test/test_code.py").write_text("test_only = True\n")
    if consumer == "transformers":
        conditions["fault"] = "unrelated_dependency"
    caller_env = {
        "ROCM_PATH": str(root.parent / "rocm"),
        "TMPDIR": str(root.parent / "caller-temp"),
        "PYTHONPATH": f"{root / 'kernel'}:{Path(sys.executable).parents[1] / 'site-packages'}",
    }
    runtime, manifest = install(consumer=consumer, runtime_env=caller_env)
    assert manifest["quark_code_identity"] == identity
    assert manifest["abi"]["status"] == "verified"
    assert runtime["env"]["PYTHONSAFEPATH"] == ""
    assert runtime["env"]["TMPDIR"] == caller_env["TMPDIR"]
    assert "VLLM_TARGET_DEVICE" not in runtime["env"]
    if consumer == "transformers":
        assert runtime["python_exe"] == sys.executable
        assert not any("venv" in command or "quark" in command for command in commands)
        report_command = next(command for command in commands if "--report" in command)
        assert "--ignore-installed" not in report_command and "--no-deps" not in report_command
        assert "--only-binary=:all:" in report_command
    else:
        snapshot = Path(runtime["python_exe"]).parents[2] / "quark-source"
        assert not (snapshot / "quark/stale.so").exists()
        reports = [command for command in commands if "--report" in command]
        assert "--only-binary=:all:" in reports[0]
        assert all("--ignore-installed" not in command for command in reports)
        assert "torch" not in Path(reports[-1][-1]).read_text()
        planned = (snapshot.parent / "plan.in").read_text().splitlines()
        assert {"pybind11>=3.0.1", "flydsl==0.2.0", "torch>=2.8"} <= set(planned)
        assert "vllm>=5" not in planned and "amd-quark>=0.14" not in planned
        assert "torch>=2.8" in conditions["torch_requirements"]
        assert runtime["env"]["PYTHONPATH"] == str(root / "kernel")
        constraints = (snapshot.parent / "torch.constraints").read_text().splitlines()
        assert {"pybind11>=3.0.1", "flydsl==0.2.0", "torch>=2.8"} <= set(constraints)
        assert conditions["source_env"]["VLLM_VERSION_OVERRIDE"] == "5.0"
        assert conditions["source_env"]["TMPDIR"] == str(snapshot.parent / "build")
        assert "VLLM_VERSION_OVERRIDE" not in runtime["env"]
    assert "transformers>=5,<6" not in compatibility._requirements(root, ["quant_perf"], consumer, "1.0")
    assert any("--require-hashes" in command for command in commands)
    assert Path(manifest["manifest_path"]).is_file()


def test_installer_timeout_preserves_output_and_phase(installer_transaction, monkeypatch):
    from quark.experimental.torch.quant_perf.evaluation import execution

    _, _, _, install = installer_transaction

    def timeout(command, **kwargs):
        raise subprocess.TimeoutExpired(
            command, kwargs["timeout"], output=b"metadata started\n", stderr=b"native detail\n"
        )

    monkeypatch.setattr(execution, "run_isolated_subprocess", timeout)
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        install(consumer="transformers")
    manifest = caught.value.runtime_manifest
    assert manifest["timed_out_phase"] == "plan"
    log = (Path(manifest["manifest_path"]).parent / "plan.log").read_text()
    assert "metadata started" in log and "native detail" in log


@pytest.mark.parametrize("fault", ["delta_torch", "kernel_vllm", "kernel_quark"])
def test_installer_rejects_protected_task_dependency_changes(installer_transaction, fault):
    _, commands, conditions, install = installer_transaction
    conditions.update(consumer="vllm", fault=fault)
    if fault.startswith("kernel_"):
        conditions["kernel_requirements"] = ["vllm>=6" if fault == "kernel_vllm" else "amd-quark<0.14"]
    reason = "retained kernel requirement" if fault.startswith("kernel_") else "source delta would replace"
    with pytest.raises(ValueError, match=reason):
        install(consumer="vllm")
    if fault != "delta_torch":
        assert not commands


def test_verifier_exception_preserves_native_diagnostic(recovery):
    request, _ = recovery
    from quark.experimental.torch.quant_perf.session.spec import StageError

    def verify(runtime):
        raise StageError("evaluation", "short wrapper", diagnostic="complete native parser traceback")

    result = recover_runtime(**request, verify=verify)
    evidence = result["attempts"][0]["verification"]
    assert "short wrapper" in evidence["reason"]
    assert Path(evidence["diagnostic_path"]).read_text() == "complete native parser traceback"


def test_installer_zero_budget_does_not_start_commands(installer_transaction):
    _, commands, _, install = installer_transaction
    with pytest.raises(TimeoutError) as caught:
        install(consumer="transformers", timeout_s=0)
    assert commands == []
    assert not caught.value.runtime_manifest.get("commands")
    assert caught.value.runtime_manifest["definitive"] is False


@pytest.mark.parametrize(
    "fault,accelerator,version,reason",
    [
        ("code", {"rocm": "", "cuda": "12.8"}, "2.8+cu128", "Quark code identity differs"),
        ("abi", {"rocm": "7.2.0", "cuda": ""}, "2.8+rocm7.2", "selected native ABI mismatch"),
    ],
)
def test_installer_rejects_task_code_or_native_abi_changes(installer_transaction, fault, accelerator, version, reason):
    root, commands, conditions, install = installer_transaction
    conditions.update(fault=fault, accelerator=accelerator, consumer="vllm")
    artifact = conditions["torch"]
    artifact["metadata"]["version"] = version
    artifact["download_info"]["url"] = f"https://download.pytorch.org/torch-{version}-cp312-cp312-linux_x86_64.whl"
    original_code = (root / "quark/code.py").read_bytes()
    with pytest.raises(ValueError, match=reason):
        install(consumer="vllm")
    manifest_path = next(root.parent.glob("*/manifest.json"))
    manifest = json.loads(manifest_path.read_text())
    assert manifest["status"] == "install_failed" and reason in manifest["reason"]
    assert manifest["quark_code_identity"] == compatibility._code_identity(root / "quark")
    assert (root / "quark/code.py").read_bytes() == original_code
    assert manifest["torch_artifact"] == artifact
    locked = (manifest_path.parent / "dependencies.lock").read_text()
    assert artifact["download_info"]["url"] in locked and f"--hash=sha256:{'a' * 64}" in locked
    candidate_python = str(manifest_path.parent / "env/bin/python")
    assert all(command[0] == candidate_python for command in commands if command[1:3] == ["-m", "pip"])


def test_vllm_requirements_keep_dependencies_but_remove_approved_pins():
    requirements = compatibility.relax_runtime_requirements(
        ["amd-quark==0.12.post1", "transformers>=5.16,<5.21", "torch==2.12", "numpy>=2"], consumer="vllm"
    )
    assert requirements == ["transformers", "torch==2.12", "numpy>=2"]


@pytest.mark.parametrize("artifact", ["wheel", "sdist", "mirror", "source_request"])
def test_transformers_overlay_can_restore_associated_dependency(installer_transaction, artifact):
    root, commands, conditions, install = installer_transaction
    conditions["extra_package"] = "tokenizers"
    requirements = ["tokenizers>=1"]
    if artifact == "sdist":
        conditions["extra_url"] = "https://files.pythonhosted.org/tokenizers.tar.gz"
    elif artifact == "mirror":
        conditions["extra_url"] = "https://unverified.example/tokenizers.whl"
    elif artifact == "source_request":
        requirements = ["tokenizers @ git+https://github.com/vendor/tokenizers.git@main"]
    if artifact != "wheel":
        with pytest.raises((ValueError, RuntimeError), match="wheel|provenance|source") as caught:
            install(consumer="transformers", additional_requirements=requirements)
        assert caught.value.runtime_manifest["status"] == "install_failed"
        assert not any("--target" in command or "wheel" in command for command in commands)
        if artifact == "source_request":
            assert commands == []
        return
    runtime, manifest = install(consumer="transformers", additional_requirements=requirements)
    assert manifest["status"] == "installed"
    assert "tokenizers" in manifest["installed_packages"]
    assert runtime["python_exe"] == sys.executable
    assert "--only-binary=:all:" in next(command for command in commands if "--report" in command)


def test_model_declared_dependencies_and_versions_are_read_without_guessing(tmp_path):
    (tmp_path / "README.md").write_text(
        "Tested: `transformers==4.57.3`\n```bash\npip install -U xlstm==2.0.4 flash-linear-attention\n```\n"
    )
    (tmp_path / "requirements.txt").write_text("tokenizers>=0.20\n# explanation\n")
    requirements, versions = compatibility.model_runtime_requirements(tmp_path)
    assert {"xlstm==2.0.4", "flash-linear-attention", "tokenizers>=0.20"} <= set(requirements)
    assert versions["transformers"] == ["4.57.3"]


def test_model_card_install_options_and_local_code_are_not_packages(tmp_path):
    (tmp_path / "README.md").write_text(
        'pip install -e "python"\n'
        "uv pip install --python python --index-url https://pypi.org/simple xlstm==2.0.4 && echo finished\n"
    )
    requirements, _ = compatibility.model_runtime_requirements(tmp_path)
    assert requirements == ["xlstm==2.0.4"]


@pytest.mark.parametrize("original_version", ["4.57", "5.0.dev1"])
def test_dependency_only_overlay_keeps_original_transformers(installer_transaction, original_version):
    _, _, conditions, install = installer_transaction
    conditions.update(extra_package="tokenizers", dependency_only=True, original_transformers=original_version)
    runtime, manifest = compatibility._install_candidate(
        {"version": original_version, "tag": f"v{original_version}"},
        **install.keywords,
        consumer="transformers",
        additional_requirements=["tokenizers"],
    )
    assert runtime["replaced_packages"] == []
    assert manifest["installed_packages"] == ["tokenizers"]
    assert runtime["expected_origins"]["transformers"] == str(
        Path(sys.executable).parents[1] / "site-packages/transformers"
    )


def test_overlay_preserves_internally_selected_accelerator_wheel(installer_transaction):
    _, commands, conditions, install = installer_transaction
    url = "https://download-r2.pytorch.org/whl/rocm7.2/torchvision-0.23%2Brocm7.2.whl"
    conditions["restoration_url"] = url
    _, manifest = install(consumer="transformers", reinstall_requirements=[f"torchvision @ {url}#sha256={'c' * 64}"])
    assert manifest["installed_packages"] == ["torchvision", "transformers"]
    assert "--only-binary=:all:" in next(
        command for command in commands if "restoration-plan.json" in " ".join(command)
    )


@pytest.mark.parametrize("dependency,version,accepted", [("author-lib>=2", "1", False), ("author-lib>=2", "2", True)])
def test_overlay_checks_author_dependencies_and_ignores_vllm_transformers_pin(
    monkeypatch, dependency, version, accepted
):
    from types import SimpleNamespace

    distributions = [
        SimpleNamespace(metadata={"Name": "transformers"}, version="5.22.1", requires=[], name="transformers"),
        SimpleNamespace(metadata={"Name": "vllm"}, requires=["transformers<5.14"], name="vllm"),
    ]
    monkeypatch.setattr(compatibility.importlib.metadata, "distribution", lambda name: distributions[0])
    monkeypatch.setattr(compatibility.importlib.metadata, "distributions", lambda: distributions)
    monkeypatch.setattr(compatibility.importlib.metadata, "version", lambda name: version)
    payload = {"requirements": ["transformers==5.22.1"], "restored_requirements": [dependency]}
    if accepted:
        assert compatibility._worker("dependencies", payload)["status"] == "verified"
    else:
        with pytest.raises(ValueError, match="author-lib"):
            compatibility._worker("dependencies", payload)


def test_installer_does_not_reject_vllm_quark_version_declaration(installer_transaction):
    _, _, conditions, install = installer_transaction
    conditions.update(consumer="vllm", quark_requirement="amd-quark==0.12.post1")
    _, manifest = install(consumer="vllm")
    assert manifest["status"] == "installed"
    assert manifest["quark_requirement"] == "amd-quark==0.12.post1"


def test_author_runtime_fork_is_not_an_automatic_release_candidate(monkeypatch):
    def fetch(url, **kwargs):
        assert "/commits/" not in url and "raw.githubusercontent.com" not in url
        if "pypi.org" in url:
            return json.dumps({"releases": {"5.22.1": [{}]}})
        return "[]"

    monkeypatch.setattr(compatibility, "_fetch", fetch)
    result = compatibility.discover_stable_releases(
        "transformers", {"runtime_versions": {"transformers": ["git+https://github.com/vendor/transformers.git@model"]}}
    )
    assert [item["version"] for item in result["candidates"]] == ["5.22.1"]


@pytest.mark.parametrize("consumer", ["transformers", "vllm"])
@pytest.mark.parametrize(
    "override",
    [
        {"repository": "vendor/runtime"},
        {"source_revision": "a" * 40},
        {"version": "5.0rc1"},
        {"version": "5.0.dev1"},
        {"version": "5.0+vendor"},
    ],
)
def test_installer_rejects_nonofficial_or_unstable_replacements(installer_transaction, consumer, override):
    _, commands, _, install = installer_transaction
    with pytest.raises(ValueError, match="official stable") as caught:
        compatibility._install_candidate({**install.args[0], **override}, **install.keywords, consumer=consumer)
    assert caught.value.runtime_manifest["status"] == "install_failed"
    assert commands == []


def test_missing_source_wheel_is_a_recorded_install_failure(installer_transaction):
    root, _, conditions, install = installer_transaction
    conditions.update(consumer="vllm", fault="missing_wheel")
    with pytest.raises(ValueError, match="wheel") as caught:
        install(consumer="vllm")
    assert caught.value.runtime_manifest["status"] == "install_failed"
    assert not (Path(caught.value.runtime_manifest["manifest_path"]).parent / "env").exists()


def test_restored_provider_must_match_original_torch_constraint(monkeypatch):
    from types import SimpleNamespace

    distribution = SimpleNamespace(metadata={}, version="5.22.1", requires=[], name="transformers")
    monkeypatch.setattr(compatibility.importlib.metadata, "distribution", lambda name: distribution)
    monkeypatch.setattr(compatibility.importlib.metadata, "distributions", lambda: [distribution])
    monkeypatch.setattr(compatibility.importlib.metadata, "requires", lambda name: ["torch==2.10.0"])
    monkeypatch.setattr(compatibility.importlib.metadata, "version", lambda name: "2.11.0+rocm7.2")
    with pytest.raises(ValueError, match="torch==2.10.0"):
        compatibility._worker("dependencies", {"restored_packages": ["torchvision"]})


def test_installation_does_not_start_expensive_phase_with_exhausted_budget(installer_transaction):
    _, commands, _, install = installer_transaction
    with pytest.raises(TimeoutError, match="budget") as caught:
        install(consumer="transformers", timeout_s=250)
    manifest = caught.value.runtime_manifest
    assert manifest["budget_exhausted"] and manifest["timed_out_phase"] == "dependencies"
    assert not any("--target" in command for command in commands)
