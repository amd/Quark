#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Bounded compatibility recovery; activation and baseline repair stay with the Orchestrator."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import tomllib
import urllib.request
from pathlib import Path
from typing import Any

_MAX_INSTALLS = 3
_QUERY_TIMEOUT = 15
_PLAN_TIMEOUT, _INSTALL_TIMEOUT = 120, 1800
_PROBE_PREFIX = "QUARK_RUNTIME_RESULT="
_REPOSITORIES = {"transformers": "huggingface/transformers", "vllm": "vllm-project/vllm"}
EXECUTION_PACKAGES = ("torch", "transformers", "vllm", "quark", "aiter")


def probe_runtime(
    runtime_python: str = "",
    runtime_env: dict[str, str] | None = None,
    *,
    purpose: str = "identity",
    payload: dict[str, Any] | None = None,
    timeout_s: float = 60,
) -> dict[str, Any]:
    """Run a narrow probe without importing the candidate framework in this process."""
    from quark.experimental.torch.mix_precision.vllm_args import marked_json_result, selected_python_environment
    from quark.experimental.torch.quant_perf.evaluation.execution import run_isolated_subprocess

    python = runtime_python or sys.executable
    env = selected_python_environment(python, runtime_env)
    command = [python, "-m", __name__, "--probe", purpose, json.dumps(payload or {})]
    result = run_isolated_subprocess(command, env=env, timeout=timeout_s, capture_output=True)
    output = marked_json_result(result, _PROBE_PREFIX)
    if output is None:
        raise RuntimeError(f"runtime probe {purpose} failed: {(result.stderr or result.stdout)[-6000:]}")
    if "probe_error" in output:
        raise ValueError(output["probe_error"])
    return output


def _code_identity(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if path.name == "version.py" or any(
            part in {"__pycache__", "_bundled_skills", "_torchspec_assets", "test", "tests"} for part in relative.parts
        ):
            continue
        digest.update(relative.as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _identity(*, hash_quark: bool = True) -> dict[str, Any]:
    import torch

    from quark.experimental.torch.quant_perf.runtime.inventory import _PACKAGES, _package_identity

    identity: dict[str, Any] = dict(
        python_exe=sys.executable,
        prefix=sys.prefix,
        base_prefix=sys.base_prefix,
        accelerator={"rocm": str(torch.version.hip or ""), "cuda": str(torch.version.cuda or "")},
        packages={
            label: _package_identity(distribution, module) for label, (distribution, module) in _PACKAGES.items()
        },
    )
    quark_origin = identity["packages"]["quark"].get("origin", "")
    if hash_quark and quark_origin:
        identity["quark_code_identity"] = _code_identity(Path(quark_origin).parent)
    identity["fingerprint"] = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return identity


def _support(payload: dict[str, Any]) -> dict[str, Any]:
    consumer, model_ref = payload["consumer"], payload["model_ref"]
    requested = payload.get("model_impl", "auto")
    result: dict[str, Any] = {"status": "unknown", "effective_model_impl": requested, "evidence": {}}
    registry_lookup = False
    try:
        if consumer == "transformers":
            import transformers
            from transformers import AutoConfig

            config = AutoConfig.from_pretrained(
                model_ref,
                trust_remote_code=payload["trust_remote_code"],
                revision=payload.get("source_revision") or None,
            )
            auto_classes = ("AutoModelForImageTextToText", "AutoModelForCausalLM")
            auto_map = getattr(config, "auto_map", {}) or {}
            remote_class = next((name for name in auto_classes if name in auto_map), "")
            if payload["trust_remote_code"] and remote_class:
                from transformers.dynamic_module_utils import get_class_from_dynamic_module

                model_class = get_class_from_dynamic_module(
                    auto_map[remote_class], model_ref, revision=payload.get("source_revision") or None
                )
            else:
                for name in auto_classes:
                    auto_model = getattr(transformers, name, None)
                    if auto_model is None:
                        continue
                    try:
                        model_class = auto_model._model_mapping[type(config)]
                        break
                    except KeyError:
                        continue
                else:
                    raise ValueError(
                        f"generative configuration {type(config).__name__} is not supported by this registry"
                    )
            result.update(
                status="supported",
                effective_model_impl="transformers",
                evidence={
                    "config_class": type(config).__name__,
                    "model_class": model_class.__name__,
                    "validated": "config_and_class",
                },
            )
        elif consumer == "vllm":
            import inspect

            from vllm import EngineArgs
            from vllm.model_executor.models import ModelRegistry

            from quark.experimental.torch.mix_precision.vllm_args import VllmArgs

            options = VllmArgs(payload.get("engine_args") or []).resolve(required={"model": model_ref})
            options.setdefault("trust_remote_code", payload["trust_remote_code"])
            if requested != "auto":
                options["model_impl"] = requested
            if payload.get("source_revision"):
                options["revision"] = payload["source_revision"]
            config = EngineArgs(**options).create_model_config()
            kwargs = (
                {"model_config": config}
                if "model_config" in inspect.signature(ModelRegistry.resolve_model_cls).parameters
                else {}
            )
            registry_lookup = True
            model_class, architecture = ModelRegistry.resolve_model_cls(config.architectures, **kwargs)
            effective = options.get("model_impl", "auto")
            if effective == "auto":
                effective = "transformers" if "transformers" in model_class.__module__.lower() else "vllm"
            result.update(
                status="supported",
                effective_model_impl=effective,
                evidence={
                    "resolved_class": f"{model_class.__module__}.{model_class.__name__}",
                    "architecture": architecture,
                    "validated": "resolver",
                },
            )
        else:
            result["reason"] = f"{consumer} support requires its normal load/health path"
    except (KeyError, ValueError, ImportError, RuntimeError, AttributeError, TypeError) as error:
        text = str(error)
        unsupported = (registry_lookup and isinstance(error, KeyError)) or any(
            marker in text.lower()
            for marker in (
                "unsupported architecture",
                "not supported",
                "unrecognized configuration",
                "does not recognize this architecture",
            )
        )
        traceback = error.__traceback__
        while traceback and traceback.tb_next:
            traceback = traceback.tb_next
        result.update(
            status="unsupported" if unsupported else "unknown",
            reason=f"{type(error).__name__}: {text}",
            error_type=type(error).__name__,
            error_module=traceback.tb_frame.f_globals.get("__name__", "") if traceback else "",
            missing_module=(getattr(error, "name", "") or "") if isinstance(error, ModuleNotFoundError) else "",
        )
    result["runtime_identity"] = _identity(hash_quark=False)
    return result


def probe_support(
    model_ref: str,
    *,
    consumer: str,
    runtime_python: str = "",
    runtime_env: dict[str, str] | None = None,
    trust_remote_code: bool = False,
    model_impl: str = "auto",
    engine_args: list[str] | None = None,
    source_revision: str = "",
) -> dict[str, Any]:
    payload = dict(
        model_ref=model_ref,
        consumer=consumer,
        trust_remote_code=trust_remote_code,
        model_impl=model_impl,
        engine_args=engine_args or [],
        source_revision=source_revision,
    )
    try:
        return probe_runtime(runtime_python, runtime_env, purpose="support", payload=payload)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        return dict(status="unknown", reason=str(error), effective_model_impl=model_impl, evidence={})


def _fetch(url: str, *, timeout: float = _QUERY_TIMEOUT) -> str:
    request = urllib.request.Request(
        url, headers={"User-Agent": "AMD-Quark-compatibility", "Accept": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode()


def discover_stable_releases(consumer: str, config: dict[str, Any]) -> dict[str, Any]:
    """Inspect official published versions; the selected resolver and health test prove support."""
    from packaging.version import InvalidVersion, Version

    repository = _REPOSITORIES.get(consumer)
    if not repository:
        return {"status": "unknown", "reason": f"No official release source for {consumer}", "candidates": []}
    stable: dict[Any, dict[str, Any]] = {}
    errors = []
    deadline = time.monotonic() + 2 * _QUERY_TIMEOUT

    def add(tag: str, release: dict[str, Any], url: str, source: str) -> None:
        try:
            version = Version(tag.removeprefix("v"))
        except InvalidVersion:
            return
        if version.is_prerelease or version.is_devrelease or version.local:
            return
        stable.setdefault(
            version,
            {
                "version": str(version),
                "tag": tag if tag.startswith("v") else f"v{tag}",
                "repository": repository,
                "evidence": {
                    "url": url,
                    "sha256": hashlib.sha256(source.encode()).hexdigest(),
                    "release_url": release.get("html_url", ""),
                    "published_at": release.get("published_at", ""),
                },
            },
        )

    url = f"https://api.github.com/repos/{repository}/releases?per_page=100"
    try:
        page = 1
        while True:
            page_url = url if page == 1 else f"{url}&page={page}"
            source = _fetch(page_url, timeout=_remaining_timeout(deadline, _QUERY_TIMEOUT))
            releases = json.loads(source)
            if not isinstance(releases, list):
                raise ValueError("GitHub release response is not a list")
            for release in releases:
                if not release.get("draft") and not release.get("prerelease") and release.get("published_at"):
                    add(release.get("tag_name", ""), release, page_url, source)
            if len(releases) < 100:
                break
            page += 1
    except (OSError, ValueError, TypeError, AttributeError) as error:
        errors.append(str(error))
    url = f"https://pypi.org/pypi/{consumer}/json"
    try:
        source = _fetch(url, timeout=_remaining_timeout(deadline, _QUERY_TIMEOUT))
        for version, files in json.loads(source).get("releases", {}).items():
            published = next((item for item in files if not item.get("yanked")), None)
            if published is not None:
                add(version, {"published_at": published.get("upload_time_iso_8601", "")}, url, source)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        errors.append(str(error))
    preferred = list((config.get("runtime_versions") or {}).get(consumer, []))
    hint = str(config.get("transformers_version", "")) if consumer == "transformers" else ""
    if hint and hint not in preferred:
        preferred.append(hint)
    candidates = [stable[version] for version in sorted(stable, reverse=True)]
    candidates.sort(
        key=lambda item: preferred.index(item["version"]) if item["version"] in preferred else len(preferred)
    )
    return {
        "status": "supported" if candidates else "unknown",
        "candidates": candidates,
        "history": [{"tag": item["tag"], "status": "released"} for item in candidates],
        "reason": "" if candidates else "; ".join(errors) or "No official stable release",
        "query_errors": errors,
    }


def model_runtime_requirements(model_dir: Path) -> tuple[list[str], dict[str, list[str]]]:
    """Read package declarations from model requirements and documented pip commands."""
    import shlex

    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    requirements: list[str] = []
    versions: dict[str, list[str]] = {}
    path = model_dir / "requirements.txt"
    if path.is_file():
        requirements.extend(line.split("#", 1)[0].strip() for line in path.read_text().splitlines())
    card = model_dir / "README.md"
    text = card.read_text() if card.is_file() else ""
    for line in text.splitlines():
        command = re.search(r"(?:pip3?|uv pip) install\s+([^;&|]+)", line)
        if command:
            try:
                tokens = iter(shlex.split(command[1]))
                for item in tokens:
                    if item in {
                        "-e",
                        "--editable",
                        "-r",
                        "--requirement",
                        "-c",
                        "--constraint",
                        "-i",
                        "--index-url",
                        "--extra-index-url",
                        "--python",
                        "--target",
                        "--prefix",
                        "--find-links",
                        "-f",
                    }:
                        next(tokens, None)
                    elif not item.startswith("-"):
                        requirements.append(item)
            except ValueError:
                continue
    for package, version in re.findall(r"(transformers|vllm)\s*==\s*([0-9]+(?:\.[0-9]+)+)", text):
        if version not in versions.setdefault(package, []):
            versions[package].append(version)
    parsed = []
    for value in requirements:
        try:
            requirement = Requirement(value)
        except InvalidRequirement:
            continue
        if canonicalize_name(requirement.name) not in {"transformers", "vllm", "torch", "amd-quark"}:
            parsed.append(str(requirement))
    return list(dict.fromkeys(parsed)), versions


def relax_runtime_requirements(requirements: list[str], *, consumer: str) -> list[str]:
    """Use actual validation for the approved vLLM pins; preserve other dependencies."""
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from packaging.utils import canonicalize_name

    result = []
    for value in requirements:
        requirement = Requirement(value)
        name = canonicalize_name(requirement.name)
        if consumer == "vllm" and name == "amd-quark":
            continue
        if name == "transformers":
            requirement.specifier = SpecifierSet()
        result.append(str(requirement))
    return result


def _requirements(root: Path, extras: list[str], consumer: str, version: str) -> list[str]:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    requirements = [
        line.strip()
        for line in (root / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    for extra in extras:
        requirements.extend(project.get("optional-dependencies", {})[extra])
    requirements = [
        value
        for value in requirements
        if canonicalize_name(Requirement(value).name) not in {"transformers", "vllm", "amd-quark"}
    ]
    # Current Quark is built against the Torch chosen by this same resolver.
    return [*requirements, "torch", f"{consumer}=={version}", "setuptools", "wheel"]


def _discard_candidate_payload(manifest: dict[str, Any]) -> None:
    """Keep installation evidence while removing only payloads owned by a rejected candidate."""
    if not manifest.get("manifest_path"):
        return
    directory = Path(manifest["manifest_path"]).parent
    for name in ("env", "packages", "quark-source", "platform-sdk", "build", "runtime-source", "runtime-cache"):
        path = directory / name
        if path.is_dir():
            try:
                shutil.rmtree(path)
            except OSError as error:
                manifest.setdefault("cleanup_errors", []).append(f"{path}: {error}")


def _locked_requirements(report: dict[str, Any]) -> list[str]:
    locked = []
    for package in report.get("install", []):
        download = package.get("download_info", {})
        digest = download.get("archive_info", {}).get("hashes", {}).get("sha256")
        if not digest:
            raise ValueError(f"pip report lacks an artifact hash for {package.get('metadata', {}).get('name', '')}")
        locked.append(f"{package['metadata']['name']} @ {download['url']} --hash=sha256:{digest}")
    return locked


def _validate_accelerator_plan(report: dict[str, Any], accelerator: dict[str, Any]) -> dict[str, Any]:
    """Reject a resolver's CPU or foreign accelerator wheel before installing it."""
    from urllib.parse import unquote

    rocm, cuda = str(accelerator.get("rocm", "")), str(accelerator.get("cuda", ""))
    if not rocm and not cuda:
        raise ValueError("Torch accelerator build identity is unknown")
    package: dict[str, Any] = next(
        (item for item in report.get("install", []) if item.get("metadata", {}).get("name", "").lower() == "torch"), {}
    )
    version = package.get("metadata", {}).get("version", "").lower()
    url = unquote(package.get("download_info", {}).get("url", "")).lower()
    marker = f"rocm{'.'.join(rocm.split('.')[:2])}" if rocm else f"cu{cuda.replace('.', '')}"
    if marker not in version or marker not in url:
        raise ValueError(f"resolved Torch artifact does not match required {marker} provenance")
    return package


def _remaining_timeout(deadline: float, timeout: float) -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("isolated installation budget exhausted")
    return min(timeout, remaining)


def _torch_requirement(
    accelerator: dict[str, Any],
    requirements: list[str],
    runtime_python: str = "",
    runtime_env: dict[str, str] | None = None,
    *,
    timeout_s: float = 60,
    package: str = "torch",
) -> str:
    """Pin an official backend wheel so PyPI's newer CUDA wheel cannot win."""
    from urllib.parse import unquote, urljoin, urlparse

    from packaging.requirements import Requirement
    from packaging.tags import parse_tag, sys_tags
    from packaging.utils import InvalidWheelFilename, canonicalize_name, parse_wheel_filename

    deadline = time.monotonic() + timeout_s
    rocm, cuda = str(accelerator.get("rocm", "")), str(accelerator.get("cuda", ""))
    marker = f"rocm{'.'.join(rocm.split('.')[:2])}" if rocm else f"cu{cuda.replace('.', '')}"
    index = f"https://download.pytorch.org/whl/{marker}/{package}/"
    specifiers = [
        Requirement(value).specifier for value in requirements if canonicalize_name(Requirement(value).name) == package
    ]
    tags = (
        set(sys_tags())
        if not runtime_python or os.path.abspath(runtime_python) == os.path.abspath(sys.executable)
        else {
            tag
            for value in probe_runtime(
                runtime_python, runtime_env, purpose="wheel_tags", timeout_s=_remaining_timeout(deadline, 60)
            )["tags"]
            for tag in parse_tag(value)
        }
    )
    wheels = []
    for href in re.findall(
        r"href=[\"\']([^\"\']+)", _fetch(index, timeout=_remaining_timeout(deadline, _QUERY_TIMEOUT))
    ):
        url = urljoin(index, href)
        parsed_url = urlparse(url)
        if parsed_url.scheme != "https" or parsed_url.hostname not in {
            "download.pytorch.org",
            "download-r2.pytorch.org",
        }:
            continue
        try:
            name, version, _, wheel_tags = parse_wheel_filename(Path(unquote(urlparse(url).path)).name)
        except InvalidWheelFilename:
            continue
        if (
            name == package
            and marker in str(version)
            and not version.is_prerelease
            and not version.is_devrelease
            and wheel_tags & tags
            and all(version in specifier for specifier in specifiers)
        ):
            wheels.append((version, url))
    if not wheels:
        raise ValueError(f"No official Torch {marker} wheel satisfies the candidate dependencies and Python ABI")
    return f"{package} @ {max(wheels, key=lambda wheel: wheel[0])[1]}"


def materialize_runtime_source(
    candidate: dict[str, Any], directory: Path, manifest: dict[str, Any], *, timeout_s: float, consumer: str = "vllm"
) -> Path:
    """Pin a release archive and relax only approved runtime dependency declarations."""
    import io
    import tarfile

    from packaging.requirements import InvalidRequirement

    repository = _REPOSITORIES[consumer]
    url = f"https://github.com/{repository}/archive/refs/tags/{candidate['tag']}.tar.gz"
    with urllib.request.urlopen(url, timeout=timeout_s) as response:
        payload = response.read()
    manifest["source_archive"] = {"url": url, "sha256": hashlib.sha256(payload).hexdigest()}
    target = directory / "runtime-source"
    target.mkdir()
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        archive.extractall(target, filter="data")
    roots = list(target.iterdir())
    if len(roots) != 1 or not roots[0].is_dir():
        raise ValueError("Runtime archive does not contain a single source root")
    source = roots[0]
    overrides = []
    for path in (source / "requirements").rglob("*.txt"):
        lines = []
        for line in path.read_text().splitlines():
            value = line.split("#", 1)[0].strip()
            try:
                relaxed = relax_runtime_requirements([value], consumer=consumer)
            except InvalidRequirement:
                lines.append(line)
                continue
            if relaxed != [value]:
                overrides.append({"file": str(path.relative_to(source)), "declared": value, "effective": relaxed})
                lines.extend(relaxed)
            else:
                lines.append(line)
        path.write_text("\n".join(lines) + "\n")
    manifest["dependency_overrides"] = overrides
    return source


def _install_candidate(
    candidate: dict[str, Any],
    *,
    consumer: str,
    session_dir: Path,
    quark_root: Path,
    runtime_python: str,
    runtime_env: dict[str, str],
    required_extras: list[str],
    timeout_s: float | None = None,
    additional_requirements: list[str] | None = None,
    reinstall_requirements: list[str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from quark.experimental.torch.quant_perf.evaluation.execution import run_isolated_subprocess

    directory = Path(tempfile.mkdtemp(prefix=f"{consumer}-{candidate['version']}-", dir=session_dir))
    deadline = time.monotonic() + (_INSTALL_TIMEOUT if timeout_s is None else timeout_s)
    manifest_path = directory / "manifest.json"
    manifest: dict[str, Any] = {
        "candidate": candidate,
        "extras": required_extras,
        "status": "building",
        "manifest_path": str(manifest_path),
        "original_python": runtime_python,
    }

    def run(command: list[str], phase: str, timeout: float) -> None:
        from quark.experimental.torch.quant_perf.repair.evidence import extract_failure_evidence

        if phase in {"dependencies", "source", "source-build", "quark"} and deadline - time.monotonic() < 300:
            manifest.update(budget_exhausted=True, timed_out_phase=phase)
            raise TimeoutError(f"insufficient installation budget before {phase}; candidate is unverified")
        timeout = _remaining_timeout(deadline, timeout)
        log = directory / f"{phase}.log"
        entry: dict[str, Any] = {"phase": phase, "command": command, "log_path": str(log)}
        manifest.setdefault("commands", []).append(entry)
        started = time.monotonic()
        try:
            result = run_isolated_subprocess(
                command, cwd=directory, env={**os.environ, **env, **build_env}, timeout=timeout, capture_output=True
            )
        except subprocess.TimeoutExpired as error:
            manifest["budget_exhausted"] = time.monotonic() >= deadline
            manifest["timed_out_phase"] = phase
            log.write_text(str(error) + "\n" + extract_failure_evidence(error).full_error)
            raise
        finally:
            entry["elapsed_s"] = time.monotonic() - started
        log.write_text(result.stdout + result.stderr)
        if result.returncode:
            raise RuntimeError(f"{phase} failed: {(result.stderr or result.stdout)[-4000:]}")

    env = {**runtime_env, "PYTHONNOUSERSITE": "1", "PYTHONSAFEPATH": "", "PYTHONHOME": ""}
    build_env: dict[str, str] = {}
    python = runtime_python if consumer == "transformers" else str(directory / "env" / "bin" / "python")
    pip = [python, "-m", "pip"]
    pip_args: list[str] = []

    def probe(purpose: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return probe_runtime(python, env, purpose=purpose, payload=payload, timeout_s=_remaining_timeout(deadline, 60))

    def installed_runtime(
        identity: dict[str, Any], replaced: list[str], origins: list[str]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        manifest.update(status="installed", runtime_identity=identity, python=python)
        return {
            "python_exe": python,
            "env": env,
            "replaced_packages": replaced,
            "expected_origins": {
                name: str(Path(package["origin"]).parent)
                for name, package in identity.get("packages", {}).items()
                if name in origins and package.get("origin")
            },
        }, manifest

    def plan(
        dependencies: list[str],
        phase: str,
        *,
        binary_only: bool = False,
        constraints: Path | None = None,
        reinstall: bool = False,
    ) -> dict[str, Any]:
        requirements = directory / f"{phase}.in"
        requirements.write_text("\n".join(dependencies) + "\n")
        report_path = directory / f"{phase}.json"
        options = ["install", "--dry-run", "--no-build-isolation", "--report", str(report_path)]
        if reinstall:
            options.extend(["--force-reinstall", "--no-deps"])
        if binary_only:
            options.append("--only-binary=:all:")
        if constraints is not None:
            options.extend(["--constraint", str(constraints)])
        run(
            [*pip, *options, *pip_args, "-r", str(requirements)],
            phase,
            _PLAN_TIMEOUT if binary_only else _INSTALL_TIMEOUT,
        )
        return json.loads(report_path.read_text())

    def install_locked(report: dict[str, Any], phase: str, *, target: Path | None = None) -> None:
        locked = directory / f"{phase}.lock"
        locked.write_text("\n".join(_locked_requirements(report)) + "\n")
        options = ["install", "--require-hashes", "--no-deps", "--no-build-isolation"]
        if target is not None:
            options.extend(["--target", str(target)])
        run([*pip, *options, "-r", str(locked)], phase, _INSTALL_TIMEOUT)

    def build_wheel(source: Path) -> Path:
        wheels = directory / "wheels"
        wheels.mkdir()
        run(
            [*pip, "wheel", "--no-deps", "--no-build-isolation", "--wheel-dir", str(wheels), str(source)],
            "source-build",
            _INSTALL_TIMEOUT,
        )
        artifacts = list(wheels.glob(f"{consumer}-*.whl"))
        if len(artifacts) != 1:
            raise ValueError(f"Expected one {consumer} wheel, found {len(artifacts)}")
        return artifacts[0]

    try:
        from packaging.requirements import Requirement
        from packaging.version import Version

        if (
            candidate.get("source_revision")
            or candidate.get("repository", _REPOSITORIES[consumer]) != _REPOSITORIES[consumer]
        ):
            raise ValueError("Automatic runtime replacement requires an official stable release")
        for value in additional_requirements or []:
            if Requirement(value).url:
                raise ValueError(
                    f"Automatic model dependency installation requires named wheels; source request: {value}"
                )
        candidate_version = Version(candidate["version"])
        stable = not (candidate_version.is_prerelease or candidate_version.is_devrelease or candidate_version.local)
        original = probe_runtime(
            runtime_python, runtime_env, purpose="identity", timeout_s=_remaining_timeout(deadline, 60)
        )
        if not stable and (
            consumer != "transformers" or candidate["version"] != original["packages"]["transformers"]["version"]
        ):
            raise ValueError("Automatic runtime replacement requires an official stable release")
        if consumer == "vllm" and candidate["tag"] != f"v{candidate_version}":
            raise ValueError("Automatic runtime replacement requires a matching official stable release tag")
        manifest["quark_code_identity"] = original.get("quark_code_identity")
        accelerator = original.get("accelerator", {})
        rocm, cuda = str(accelerator.get("rocm", "")), str(accelerator.get("cuda", ""))
        if not rocm and not cuda:
            raise ValueError("accelerator build identity is unknown; refusing an automatic CPU environment")
        # This is a lower bound over known copied payload, not a source-build peak prediction.
        known_bytes = sum(path.stat().st_size for path in (quark_root / "quark").rglob("*") if path.is_file())
        if shutil.disk_usage(directory).free < known_bytes + max(1024**3, known_bytes // 100):
            raise OSError("insufficient storage for isolated runtime payload and reserve")
        if consumer == "transformers":
            from urllib.parse import urldefrag, urlparse

            from packaging.utils import canonicalize_name

            requested = f"transformers=={candidate['version']}"
            report = plan([requested, *(additional_requirements or [])], "plan", binary_only=True)
            if reinstall_requirements:
                restoration = plan(reinstall_requirements, "restoration-plan", binary_only=True, reinstall=True)
                restored_names = {item["metadata"]["name"].lower() for item in restoration["install"]}
                report["install"] = [
                    item for item in report["install"] if item["metadata"]["name"].lower() not in restored_names
                ] + restoration["install"]
            packages = report.get("install", [])
            trusted_urls = {
                urldefrag(requirement.url)[0]
                for value in reinstall_requirements or []
                if (requirement := Requirement(value)).url
            }
            for item in packages:
                url = item.get("download_info", {}).get("url", "")
                parsed_url = urlparse(url)
                if not parsed_url.path.endswith(".whl"):
                    raise ValueError("Automatic model dependency installation requires wheel artifacts")
                if parsed_url.scheme != "https" or (
                    parsed_url.hostname != "files.pythonhosted.org" and url not in trusted_urls
                ):
                    raise RuntimeError(
                        "Dependency mirror wheel provenance cannot be verified; retry with official PyPI"
                    )
            names = {canonicalize_name(item["metadata"]["name"]) for item in packages}
            if names & {"torch", "amd-quark", "vllm", "amd-aiter", "aiter"}:
                raise ValueError("Dependency overlay would replace a protected runtime package")
            manifest["installed_packages"] = sorted(names)
            package = next(
                (item for item in packages if canonicalize_name(item["metadata"]["name"]) == "transformers"), None
            )
            if package is None and original["packages"]["transformers"]["version"] != candidate["version"]:
                raise ValueError("Transformers candidate is absent from the installation plan")
            if package is not None and (not stable or package["metadata"].get("version") != candidate["version"]):
                raise ValueError("Transformers candidate is not a matching official stable wheel")
            manifest["pip_report_path"] = str(directory / "plan.json")
            target = directory / "packages"
            install_locked(report, "dependencies", target=target)
            env["PYTHONPATH"] = os.pathsep.join(
                filter(None, (str(target), runtime_env.get("PYTHONPATH", os.environ.get("PYTHONPATH", ""))))
            )
            manifest["dependencies"] = probe(
                "dependencies",
                {
                    "requirements": [
                        *_requirements(quark_root, required_extras, consumer, candidate["version"]),
                        *(additional_requirements or []),
                    ],
                    "restored_requirements": additional_requirements or [],
                    "restored_packages": [
                        canonicalize_name(Requirement(value).name) for value in reinstall_requirements or []
                    ],
                },
            )
            identity = probe("identity")
            tf = identity.get("packages", {}).get("transformers", {})
            if tf.get("version") != candidate["version"] or (
                package is not None and not Path(tf.get("origin", "")).is_relative_to(target)
            ):
                raise ValueError("Transformers overlay origin/version differs from the selected wheel")
            if (
                identity.get("accelerator") != accelerator
                or identity.get("quark_code_identity") != original.get("quark_code_identity")
                or any(
                    identity.get("packages", {}).get(name) != package
                    for name, package in original.get("packages", {}).items()
                    if name in {"torch", "quark", "vllm", "aiter"}
                )
            ):
                raise ValueError("Transformers overlay changed a protected runtime package or task code")
            manifest["abi"] = probe("abi")
            return installed_runtime(identity, ["transformers"] if package is not None else [], ["transformers"])

        # Reject incompatible official build metadata/wheels before creating an environment.
        from packaging.requirements import InvalidRequirement, Requirement
        from packaging.utils import canonicalize_name
        from packaging.version import Version

        build_requirements: list[str] = []
        platform_sdk: Path | None = None
        try:
            task_version: Version | None = Version((quark_root / "quark/version.txt").read_text().strip())
        except (OSError, ValueError):
            task_version = None
        if consumer == "vllm":
            if rocm:
                env["ROCM_PATH"] = env.get("ROCM_PATH") or os.environ.get("ROCM_PATH") or "/opt/rocm"
                platform_sdk = Path(env["ROCM_PATH"]) / "share/amd_smi"
                if not (platform_sdk / "pyproject.toml").is_file():
                    raise ValueError(f"ROCm SDK Python binding is missing: {platform_sdk}")
            build_url = f"https://raw.githubusercontent.com/{_REPOSITORIES[consumer]}/{candidate['tag']}/pyproject.toml"
            build_source = _fetch(build_url, timeout=_remaining_timeout(deadline, _QUERY_TIMEOUT))
            build_requirements = tomllib.loads(build_source)["build-system"]["requires"]
            if rocm and task_version is not None:
                try:
                    requirements = _fetch(
                        build_url.rsplit("/", 1)[0] + "/requirements/rocm.txt",
                        timeout=_remaining_timeout(deadline, _QUERY_TIMEOUT),
                    )
                except OSError:
                    requirements = ""  # Older layouts still pass the final dependency check.
                for line in requirements.splitlines():
                    line = line.split("#", 1)[0].strip()
                    if not line or line.startswith("-"):
                        continue
                    try:
                        requirement = Requirement(line)
                    except InvalidRequirement:
                        continue
                    if canonicalize_name(requirement.name) != "amd-quark" or (
                        requirement.marker and not requirement.marker.evaluate()
                    ):
                        continue
                    manifest["quark_requirement"] = str(requirement)

        prefix = Path(original.get("prefix") or "/")
        replaced_roots = [prefix] if (prefix / "pyvenv.cfg").is_file() else []
        packages = [
            Path(package["origin"]).parent
            for name, package in original.get("packages", {}).items()
            if name in {"vllm", "torch", "transformers", "quark"} and package.get("origin")
        ]
        for key in ("PYTHONPATH", "LD_LIBRARY_PATH"):
            env[key] = os.pathsep.join(
                entry
                for entry in runtime_env.get(key, os.environ.get(key, "")).split(os.pathsep)
                if entry
                and not any(Path(entry).resolve().is_relative_to(root.resolve()) for root in replaced_roots)
                and not any(
                    Path(entry).resolve() == package.parent.resolve()
                    if key == "PYTHONPATH"
                    else Path(entry).resolve().is_relative_to(package.resolve())
                    for package in packages
                )
            )
        retained = [
            name
            for name in EXECUTION_PACKAGES
            if (origin := original.get("packages", {}).get(name, {}).get("origin"))
            and any(
                Path(origin).parent.parent.resolve() == Path(entry).resolve()
                for entry in env["PYTHONPATH"].split(os.pathsep)
                if entry
            )
        ]
        retained_dependencies: list[str] = []
        if retained:
            manifest["retained_requirements"] = probe_runtime(
                runtime_python,
                runtime_env,
                purpose="retained_requirements",
                payload={"packages": retained},
                timeout_s=_remaining_timeout(deadline, 60),
            )
            owned_versions = {"vllm": Version(candidate["version"]), "amd-quark": task_version}
            for value in manifest["retained_requirements"]["requirements"]:
                requirement = Requirement(value)
                dependency_name = canonicalize_name(requirement.name)
                if dependency_name in owned_versions:
                    version = owned_versions[dependency_name]
                    if (
                        requirement.url
                        or version is None
                        or not requirement.specifier.contains(version, prereleases=True)
                    ):
                        raise ValueError(
                            f"retained kernel requirement {value} conflicts with selected {dependency_name} {version}"
                        )
                else:
                    retained_dependencies.append(value)
        torch_requirement = _torch_requirement(
            accelerator,
            [*build_requirements, *retained_dependencies],
            runtime_python,
            runtime_env,
            timeout_s=_remaining_timeout(deadline, 60),
        )
        build = directory / "build"
        build.mkdir()
        build_env["TMPDIR"] = str(build)
        run([runtime_python, "-m", "venv", str(directory / "env")], "venv", 120)
        env.update(
            VIRTUAL_ENV=str(directory / "env"),
            PATH=f"{directory / 'env' / 'bin'}{os.pathsep}{runtime_env.get('PATH', os.environ.get('PATH', ''))}",
        )
        env["QUARK_ACCELERATOR"] = "rocm" if rocm else "cuda"
        sdk_root = env.get("ROCM_PATH" if rocm else "CUDA_HOME", "")
        sdk_paths = os.pathsep.join(
            str(Path(sdk_root) / name) for name in ("lib", "lib64") if sdk_root and (Path(sdk_root) / name).is_dir()
        )
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (sdk_paths, env["LD_LIBRARY_PATH"])))
        for key, name in (
            ("QUARK_QUANT_PERF_VLLM_CACHE_BASE", "vllm"),
            ("TRITON_CACHE_DIR", "triton"),
            ("TORCH_EXTENSIONS_DIR", "torch_extensions"),
            ("AITER_JIT_DIR", "aiter_jit"),
            ("XDG_CACHE_HOME", "xdg"),
            ("FLYDSL_RUNTIME_CACHE_DIR", "flydsl"),
        ):
            env[key] = str(directory / "runtime-cache" / name)
        index = f"rocm{'.'.join(rocm.split('.')[:2])}" if rocm else f"cu{cuda.replace('.', '')}"
        pip_args = ["--extra-index-url", f"https://download.pytorch.org/whl/{index}"]
        tools = {"setuptools", "wheel", "packaging"}
        bootstrap = [value for value in build_requirements if canonicalize_name(Requirement(value).name) in tools]
        bootstrap.extend(sorted(tools - {canonicalize_name(Requirement(value).name) for value in bootstrap}))
        install_locked(plan(bootstrap, "bootstrap-plan", binary_only=True), "bootstrap")
        if platform_sdk is not None:
            copied_sdk = directory / "platform-sdk"
            shutil.copytree(
                platform_sdk,
                copied_sdk,
                ignore=shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__", ".git"),
            )
            manifest["platform_binding"] = {
                "source": str(platform_sdk),
                "version": tomllib.loads((copied_sdk / "pyproject.toml").read_text())["project"]["version"],
            }
            run([*pip, "install", "--no-deps", "--no-build-isolation", str(copied_sdk)], "platform", _PLAN_TIMEOUT)
        dependencies = [
            value
            for value in _requirements(quark_root, required_extras, consumer, candidate["version"])
            if value != "torch"
        ]
        dependencies.extend(retained_dependencies)
        dependencies.append(torch_requirement)
        source_build = consumer == "vllm" and bool(rocm)
        if source_build:
            build_env["VLLM_TARGET_DEVICE"] = "rocm"
            build_env["VLLM_VERSION_OVERRIDE"] = candidate["version"]
            dependencies = [value for value in dependencies if value != f"vllm=={candidate['version']}"]
            dependencies.extend(build_requirements)
        report = plan(dependencies, "plan")
        manifest["torch_artifact"] = _validate_accelerator_plan(report, accelerator)
        install_locked(report, "dependencies")
        if source_build:
            runtime_source = materialize_runtime_source(
                candidate, directory, manifest, timeout_s=_remaining_timeout(deadline, _QUERY_TIMEOUT)
            )
            constraints = directory / "torch.constraints"
            constrained = [f"torch=={manifest['torch_artifact']['metadata']['version']}"]
            for value in retained_dependencies:
                requirement = Requirement(value)
                requirement.extras.clear()
                requirement.marker = None
                constrained.append(str(requirement))
            constraints.write_text("\n".join(constrained) + "\n")
            report = plan([str(runtime_source)], "source-plan", constraints=constraints)
            if any(canonicalize_name(item["metadata"]["name"]) == "torch" for item in report.get("install", [])):
                raise ValueError("source delta would replace the selected accelerator Torch")
            report["install"] = [
                item for item in report.get("install", []) if canonicalize_name(item["metadata"]["name"]) != "vllm"
            ]
            install_locked(report, "source-dependencies")
            wheel = build_wheel(runtime_source)
            wheel_report = {
                "install": [
                    {
                        "metadata": {"name": "vllm"},
                        "download_info": {
                            "url": wheel.as_uri(),
                            "archive_info": {"hashes": {"sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()}},
                        },
                    }
                ]
            }
            install_locked(wheel_report, "source")
            build_env.pop("VLLM_VERSION_OVERRIDE")
        manifest["pip_report_path"] = str(directory / ("source-plan.json" if source_build else "plan.json"))
        source = directory / "quark-source"
        source.mkdir()
        for name in ("quark", "skills"):
            shutil.copytree(
                quark_root / name,
                source / name,
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so", "*.pyd", "*.dll", ".codex", ".git"),
            )
        assets = Path("examples/experimental/speculative_decoding")
        if (quark_root / assets).is_dir():
            shutil.copytree(
                quark_root / assets,
                source / assets,
                ignore=shutil.ignore_patterns(
                    "__pycache__", ".git", ".pytest_cache", "models", "data", "runs", "outputs"
                ),
            )
        for name in ("pyproject.toml", "setup.py", "requirements.txt", "MANIFEST.in", "README.md", "LICENSE"):
            if (quark_root / name).is_file():
                shutil.copy2(quark_root / name, source / name)
        manifest["quark_code_identity"] = _code_identity(source / "quark")
        run([*pip, "install", "--no-deps", "--no-build-isolation", str(source)], "quark", _INSTALL_TIMEOUT)
        run([*pip, "check"], "dependencies-check", 60)
        identity = probe("identity")
        if identity.get("packages", {}).get(consumer, {}).get("version") != candidate["version"]:
            raise ValueError("installed consumer version differs from the official release candidate")
        if (
            identity.get("packages", {}).get("torch", {}).get("version")
            != manifest["torch_artifact"]["metadata"]["version"]
        ):
            raise ValueError("installed Torch version differs from the selected accelerator artifact")
        if any(
            not Path(identity.get("packages", {}).get(name, {}).get("origin", "")).is_relative_to(directory / "env")
            for name in ("vllm", "torch", "transformers", "quark")
        ):
            raise ValueError("replacement package origin is outside the isolated runtime")
        manifest["abi"] = probe("abi")
        if identity.get("quark_code_identity") != manifest["quark_code_identity"]:
            raise ValueError("installed Quark code identity differs from current task checkout")
        actual = identity.get("accelerator", {})
        if ".".join(rocm.split(".")[:2]) != ".".join(str(actual.get("rocm", "")).split(".")[:2]) or cuda != str(
            actual.get("cuda", "")
        ):
            raise ValueError("resolved Torch accelerator differs from original runtime")
        packages = ["vllm", "torch", "transformers", "quark"]
        return installed_runtime(identity, packages, packages)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        manifest.update(status="install_failed", reason=str(error))
        if isinstance(error, TimeoutError):
            manifest["budget_exhausted"] = bool(manifest.get("budget_exhausted")) or time.monotonic() >= deadline
        manifest["definitive"] = isinstance(error, ValueError)
        _discard_candidate_payload(manifest)
        error.__dict__["runtime_manifest"] = manifest
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))


def _worker(purpose: str, payload: dict[str, Any]) -> dict[str, Any]:
    if purpose == "dependency_diagnostics":
        from packaging.version import Version

        error = payload["error"]
        roots = set(re.findall(r"operator (\w+)::", error))
        roots.update(re.findall(r"(?:site-packages|dist-packages)/([\w]+)/", error))
        protected = {"torch", "transformers", "vllm", "quark", "aiter"}
        providers = importlib.metadata.packages_distributions()
        requirements = []
        native_packages = []
        for root in sorted(roots - protected):
            for provider_name in providers.get(root, []):
                version = Version(importlib.metadata.version(provider_name)).base_version
                requirements.append(f"{provider_name}=={version}")
                native_packages.append(provider_name)
        return {"requirements": requirements, "native_packages": native_packages}
    if purpose == "structure":
        from quark.experimental.torch.mix_precision.config import MixPrecisionConfig
        from quark.experimental.torch.mix_precision.quantizer import MixPrecisionQuantizer

        quantizer = MixPrecisionQuantizer(
            MixPrecisionConfig(
                hf_trust_remote_code=payload["trust_remote_code"],
                checkpoint_adapter_path=payload.get("checkpoint_adapter_path", ""),
            )
        )
        try:
            quantizer._load_search_metadata(payload["model_ref"])
        except (ImportError, ValueError, RuntimeError, AttributeError, TypeError):
            if not payload.get("day0_support"):
                raise
            quantizer._load_search_metadata(payload["model_ref"], metadata_source="checkpoint")
        return {"status": "supported", "verification_level": "structure"}
    if purpose == "identity":
        return _identity()
    if purpose == "support":
        return _support(payload)
    if purpose == "retained_requirements":
        from packaging.requirements import Requirement

        from quark.experimental.torch.quant_perf.runtime.inventory import _PACKAGES

        declared: dict[str, Any] = {"providers": {}, "requirements": []}
        for package in payload["packages"]:
            for distribution in dict.fromkeys((_PACKAGES[package][0], package)):
                try:
                    requirements = importlib.metadata.requires(distribution) or []
                except importlib.metadata.PackageNotFoundError:
                    continue
                declared["providers"][package] = distribution
                for value in requirements:
                    marker = Requirement(value).marker
                    if marker is None or marker.evaluate({"extra": ""}):
                        declared["requirements"].append(value)
                break
        return declared
    if purpose == "dependencies":
        from packaging.markers import default_environment
        from packaging.requirements import Requirement
        from packaging.specifiers import SpecifierSet
        from packaging.utils import canonicalize_name

        environment = {**default_environment(), "extra": ""}
        distribution = importlib.metadata.distribution("transformers")
        version = distribution.version
        python_requires = distribution.metadata.get("Requires-Python", "")
        if python_requires and str(environment["python_full_version"]) not in SpecifierSet(python_requires):
            raise ValueError("Transformers Requires-Python conflicts with the original interpreter")
        requirements = [
            *(distribution.requires or []),
            *(
                value
                for value in payload.get("requirements", [])
                if canonicalize_name(Requirement(value).name) == "transformers"
            ),
            *payload.get("restored_requirements", []),
        ]
        for installed in importlib.metadata.distributions():
            if canonicalize_name(installed.name) == "vllm":
                continue  # Its Transformers pin is advisory for isolated candidates.
            requirements.extend(
                value
                for value in installed.requires or []
                if canonicalize_name(Requirement(value).name) == "transformers"
            )
        for name in payload.get("restored_packages", []):
            requirements.extend(importlib.metadata.requires(name) or [])
        for value in requirements:
            requirement = Requirement(value)
            if requirement.marker is not None and not requirement.marker.evaluate(environment):
                continue
            installed_version = (
                version
                if canonicalize_name(requirement.name) == "transformers"
                else importlib.metadata.version(requirement.name)
            )
            if installed_version not in requirement.specifier:
                raise ValueError(f"Transformers overlay conflicts with installed dependency constraint: {value}")
        return {"status": "verified", "transformers_version": version}
    if purpose == "wheel_tags":
        from packaging.tags import sys_tags

        return {"tags": [str(tag) for tag in sys_tags()]}
    if purpose == "abi":
        import sysconfig

        import torch

        module = importlib.util.find_spec("quark")
        if module is None or not module.origin:
            raise RuntimeError("selected Quark package origin is unavailable for native ABI verification")
        libraries = list((Path(module.origin).parent / "torch/kernel/hw_emulation").glob("_C*.so"))
        for library in libraries:
            torch.ops.load_library(str(library))
        return dict(
            status="verified" if libraries else "deferred_jit",
            python_abi=sysconfig.get_config_var("SOABI"),
            torch_version=torch.__version__,
            torch_cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI,
            native_libraries={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in libraries},
        )
    raise ValueError(f"Unknown runtime probe purpose: {purpose}")


if __name__ == "__main__":
    try:
        output = _worker(sys.argv[2], json.loads(sys.argv[3]))
    except Exception as error:
        output = {"probe_error": f"{type(error).__name__}: {error}"}
    print(_PROBE_PREFIX + json.dumps(output, default=str))
