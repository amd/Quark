#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""One-time preparation of the DFlash-family (DSpark, DFlash2) TorchSpec environment, separate from EAGLE-3's.
Own cache root and pins: verifies the pinned checkout, base image and target snapshot, builds the derived image and
writes a manifest."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from quark.experimental.speculative_decoding.dflash_family import find_assets, pins, targets
from quark.experimental.speculative_decoding.dflash_family.docker_ops import (
    CommandRunner,
    Mount,
    RunIdentity,
    current_user,
    docker_run_argv,
    host_render_gid,
    run_command,
    utc_timestamp,
)
from quark.experimental.speculative_decoding.dflash_family.targets import TargetSpec
from quark.experimental.speculative_decoding.utils.logging import get_logger

logger = get_logger(__name__)

SETUP_SCHEMA = "dflash_family_setup_v1"
METHODS: tuple[str, ...] = ("dspark", "dflash2")
_EAGLE3_CACHE_ENV = "QUARK_EAGLE3_CACHE"
_EAGLE3_DEFAULT_CACHE = "~/.cache/amd-quark/eagle3"
#: Archive (``docker save | zstd``) of the pinned base image.
VLLM_BASE_ARCHIVE = "vllm-openai-rocm_nightly-rocm100-77154ca6.tar.zst"
_DOCKER_REL = Path("dflash_family") / "common" / "docker"
_LOCK_NAME = "torchspec-deps-lock.json"
_DOCKERFILE_NAME = "Dockerfile.rocm"
RUNTIME_PACKAGES: tuple[str, ...] = (
    "vllm",
    "torch",
    "transformers",
    "triton",
    "amd-aiter",
    "datasets",
    "pyarrow",
    "safetensors",
    "tokenizers",
    "numpy",
    "huggingface-hub",
    "ray",
    "omegaconf",
    "wandb",
    "openai-harmony",
    "qwen-vl-utils",
    "av",
    "platformdirs",
    "mooncake-transfer-engine-rocm",
    "mooncake-transfer-engine",
    "nvidia-cuda-runtime-cu12",
)
_FORBIDDEN_PACKAGES: tuple[str, ...] = ("mooncake-transfer-engine", "nvidia-cuda-runtime-cu12")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")


class SetupError(RuntimeError):
    """The DFlash-family environment is missing a piece or does not match its pins."""


# --------------------------------------------------------------------------- paths


def _validate_method(method: str) -> str:
    if method not in METHODS:
        raise ValueError(f"unknown DFlash-family method {method!r}; expected one of {', '.join(METHODS)}")
    return method


def resolve_cache_root(cache_dir: str | os.PathLike[str] | None = None) -> Path:
    """``$QUARK_DFLASH_CACHE`` > ``cache_dir`` > ``pins.DEFAULT_CACHE_DIR``; refuses the EAGLE-3 cache root."""
    raw = os.environ.get(pins.CACHE_DIR_ENV) or cache_dir or pins.DEFAULT_CACHE_DIR
    root = Path(raw).expanduser().resolve()
    eagle3 = Path(os.environ.get(_EAGLE3_CACHE_ENV) or _EAGLE3_DEFAULT_CACHE).expanduser().resolve()
    if root == eagle3 or eagle3 in root.parents or root in eagle3.parents:
        raise SetupError(
            f"the DFlash-family cache {root} overlaps the EAGLE-3 cache {eagle3}; pass --cache-dir or set "
            f"{pins.CACHE_DIR_ENV} to another directory (default {pins.DEFAULT_CACHE_DIR})"
        )
    return root


def model_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-")
    return slug or "model"


def setup_manifest_path(cache_root: Path, method: str, model_name: str) -> Path:
    return cache_root / "manifests" / f"setup-{_validate_method(method)}-{model_slug(model_name)}.json"


def torchspec_checkout_path(cache_root: Path) -> Path:
    """``<cache>/torchspec/<pinned sha>`` (EAGLE-3 uses ``<eagle3 cache>/TorchSpec``)."""
    return cache_root / "torchspec" / pins.TORCHSPEC_COMMIT


def docker_asset_dir() -> Path:
    """``dflash_family/common/docker`` in a checkout or in the installed wheel's runner assets."""
    path = find_assets() / _DOCKER_REL
    missing = [str(path / n) for n in (_DOCKERFILE_NAME, _LOCK_NAME) if not (path / n).is_file()]
    if missing:
        raise SetupError(f"DFlash-family docker assets are missing: {', '.join(missing)}; reinstall amd-quark")
    return path


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- TorchSpec


def _git(path: Path | None, *args: str) -> list[str]:
    # GIT_TERMINAL_PROMPT=0: a private/mistyped remote must fail, not hang on a prompt.
    base = ["env", "GIT_TERMINAL_PROMPT=0", "git"]
    if path is not None:
        base += ["-C", str(path)]
    return [*base, *args]


def inspect_torchspec_checkout(path: Path, *, runner: CommandRunner = run_command) -> dict[str, Any]:
    """Verify an existing checkout is a clean tree at the pinned SHA; never modifies it."""
    if not (path / ".git").exists():
        raise SetupError(f"{path} exists but is not a git checkout; move it away and rerun setup")
    head = runner(_git(path, "rev-parse", "HEAD")).check(f"git rev-parse in {path}").stdout.strip()
    if head != pins.TORCHSPEC_COMMIT:
        raise SetupError(
            f"TorchSpec checkout {path} is at {head}, not the pinned {pins.TORCHSPEC_COMMIT}. Setup never "
            "re-checks-out another revision into a pinned directory; move it away and rerun setup."
        )
    status = runner(_git(path, "status", "--porcelain", "--untracked-files=all")).check("git status").stdout
    if status.strip():
        changed = ", ".join(line[3:] for line in status.splitlines()[:5])
        raise SetupError(
            f"TorchSpec checkout {path} has local modifications ({changed}); the pinned tree must be pristine. "
            "Move it away and rerun setup."
        )
    return {"repo": pins.TORCHSPEC_REPO, "commit": head, "path": str(path), "clean": True}


def ensure_torchspec_checkout(
    cache_root: Path,
    *,
    runner: CommandRunner = run_command,
    repo: str | None = None,
) -> dict[str, Any]:
    """Return the verified pinned checkout, cloning it first when absent (``repo`` may be a mirror)."""
    target = torchspec_checkout_path(cache_root)
    if target.exists():
        return inspect_torchspec_checkout(target, runner=runner)
    source = repo or os.environ.get("QUARK_DFLASH_TORCHSPEC_REPO") or pins.TORCHSPEC_REPO
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f".tmp-{pins.TORCHSPEC_COMMIT[:12]}-{os.getpid()}-{os.urandom(2).hex()}"
    logger.info("fetching TorchSpec %s from %s", pins.TORCHSPEC_COMMIT, source)
    runner(_git(None, "init", "-q", str(tmp))).check("git init")
    runner(_git(tmp, "remote", "add", "origin", source)).check("git remote add")
    shallow = runner(_git(tmp, "fetch", "-q", "--depth", "1", "origin", pins.TORCHSPEC_COMMIT), timeout=1800)
    if not shallow.ok:
        # Servers that refuse fetch-by-SHA still serve full history.
        runner(_git(tmp, "fetch", "-q", "origin"), timeout=3600).check(f"git fetch {source}")
    runner(_git(tmp, "-c", "advice.detachedHead=false", "checkout", "-q", "--detach", pins.TORCHSPEC_COMMIT)).check(
        f"git checkout {pins.TORCHSPEC_COMMIT}"
    )
    info = inspect_torchspec_checkout(tmp, runner=runner)
    tmp.rename(target)
    info["path"] = str(target)
    return info


# --------------------------------------------------------------------------- lock and images


def read_deps_lock(path: Path) -> tuple[dict[str, str], str]:
    """Return ``(packages, sha256 of the file bytes)`` for ``torchspec-deps-lock.json``."""
    raw = path.read_bytes()
    data = json.loads(raw)
    packages = data.get("packages") if isinstance(data, dict) else None
    if not isinstance(packages, dict) or not packages:
        raise SetupError(f"{path} must contain a non-empty 'packages' mapping")
    resolved = {str(k): str(v) for k, v in packages.items()}
    bad = [k for k, v in resolved.items() if not re.fullmatch(r"[0-9][0-9A-Za-z.+!-]*", v)]
    if bad:
        raise SetupError(f"{path}: packages must be pinned to exact versions; fix {', '.join(bad)}")
    return resolved, hashlib.sha256(raw).hexdigest()


def check_deps_lock_pin(lock_sha256: str) -> None:
    """The packaged lock must hash to ``pins.TORCHSPEC_DEPS_LOCK_SHA256`` (no silent dependency drift)."""
    if lock_sha256 != pins.TORCHSPEC_DEPS_LOCK_SHA256:
        raise SetupError(
            f"packaged {_LOCK_NAME} has sha256 {lock_sha256}, but pins.TORCHSPEC_DEPS_LOCK_SHA256 is "
            f"{pins.TORCHSPEC_DEPS_LOCK_SHA256}. Changing the TorchSpec dependency lock is an explicit upgrade: "
            "update the pin together with the lock and rerun the contract tests."
        )


@dataclass(frozen=True)
class ImageInfo:
    """The parts of ``docker image inspect`` setup relies on."""

    ref: str
    image_id: str
    repo_tags: tuple[str, ...] = ()
    repo_digests: tuple[str, ...] = ()
    labels: Mapping[str, str] = field(default_factory=dict)
    layers: tuple[str, ...] = ()
    env: Mapping[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref": self.ref,
            "image_id": self.image_id,
            "repo_tags": list(self.repo_tags),
            "repo_digests": list(self.repo_digests),
            "labels": dict(self.labels),
            "num_layers": len(self.layers),
        }


def inspect_image(ref: str, *, runner: CommandRunner = run_command) -> ImageInfo | None:
    result = runner(["docker", "image", "inspect", ref])
    if not result.ok:
        text = f"{result.stderr}\n{result.stdout}".lower()
        if "no such" in text or "not found" in text:
            return None
        result.check(f"docker image inspect {ref}")
    payload = json.loads(result.stdout or "[]")
    if not payload:
        return None
    item = payload[0]
    config = item.get("Config") or {}
    env: dict[str, str] = {}
    for entry in config.get("Env") or []:
        key, _, value = str(entry).partition("=")
        env[key] = value
    return ImageInfo(
        ref=ref,
        image_id=str(item.get("Id", "")),
        repo_tags=tuple(item.get("RepoTags") or ()),
        repo_digests=tuple(item.get("RepoDigests") or ()),
        labels={str(k): str(v) for k, v in (config.get("Labels") or {}).items()},
        layers=tuple((item.get("RootFS") or {}).get("Layers") or ()),
        env=env,
    )


def _base_repo() -> str:
    return pins.VLLM_BASE_TAG.rsplit(":", 1)[0]


def base_image_matches(info: ImageInfo) -> bool:
    """Pinned when the registry digest is recorded, or (archive restore) the image id matches."""
    return f"{_base_repo()}@{pins.VLLM_BASE_DIGEST}" in info.repo_digests or info.image_id == pins.VLLM_BASE_IMAGE_ID


def _find_base_image(runner: CommandRunner) -> ImageInfo | None:
    for ref in (pins.VLLM_BASE_REF, pins.VLLM_BASE_TAG, pins.VLLM_BASE_IMAGE_ID):
        info = inspect_image(ref, runner=runner)
        if info is None:
            continue
        if base_image_matches(info):
            return info
        if ref == pins.VLLM_BASE_TAG:
            logger.warning(
                "local tag %s is image %s, not the pinned digest %s; ignoring it",
                ref,
                info.image_id,
                pins.VLLM_BASE_DIGEST,
            )
    return None


def ensure_base_image(*, runner: CommandRunner = run_command, pull: bool = True) -> ImageInfo:
    info = _find_base_image(runner)
    if info is None and pull:
        logger.info("pulling pinned base image %s", pins.VLLM_BASE_REF)
        pulled = runner(["docker", "pull", pins.VLLM_BASE_REF], timeout=4 * 3600)
        if pulled.ok:
            info = _find_base_image(runner)
        else:
            logger.warning("docker pull %s failed: %s", pins.VLLM_BASE_REF, (pulled.stderr or pulled.stdout)[-500:])
    if info is None:
        raise SetupError(
            f"the pinned vLLM base image {pins.VLLM_BASE_REF} is not available locally and could not be pulled "
            "(nightly tags are pruned upstream). Restore the archived copy taken at freeze time and rerun setup:\n"
            f"  zstd -dc <archive-dir>/{VLLM_BASE_ARCHIVE} | docker load\n"
            f"The restored image must have id {pins.VLLM_BASE_IMAGE_ID}."
        )
    return info


def base_build_ref(info: ImageInfo) -> str:
    """The ``FROM`` reference for the derived build that resolves locally to ``info``."""
    if f"{_base_repo()}@{pins.VLLM_BASE_DIGEST}" in info.repo_digests:
        return pins.VLLM_BASE_REF
    if pins.VLLM_BASE_TAG in info.repo_tags:
        # Restored from the archive: no RepoDigests, but the tag resolves locally
        # and the id was already checked against the pin.
        return pins.VLLM_BASE_TAG
    raise SetupError(
        f"base image {info.image_id} has neither the pinned digest nor the tag {pins.VLLM_BASE_TAG}; "
        f"tag it first: docker tag {info.image_id} {pins.VLLM_BASE_TAG}"
    )


def derived_image_problems(info: ImageInfo, base: ImageInfo, lock_sha256: str) -> list[str]:
    """Why ``info`` is not the derived image for ``(base, lock)``; empty when it is."""
    problems = []
    expected = pins.derived_image_labels(lock_sha256)
    for key, value in expected.items():
        if info.labels.get(key) != value:
            problems.append(f"label {key}={info.labels.get(key)!r}, expected {value!r}")
    if base.layers and tuple(info.layers[: len(base.layers)]) != base.layers:
        problems.append(f"not built on base image {base.image_id} (root filesystem layers differ)")
    if base.env.get("PYTHONPATH", "") != info.env.get("PYTHONPATH", ""):
        problems.append("PYTHONPATH differs from the base image (it must keep the amd_smi path)")
    return problems


def ensure_derived_image(
    base: ImageInfo,
    *,
    docker_dir: Path,
    lock_sha256: str,
    runner: CommandRunner = run_command,
    force_build: bool = False,
    log_dir: Path | None = None,
) -> tuple[ImageInfo, bool]:
    """Return ``(derived image, built)``; build when absent, forced, or the labels do not match."""
    tag = pins.derived_image_ref(lock_sha256)
    existing = inspect_image(tag, runner=runner)
    if existing is not None and not force_build:
        problems = derived_image_problems(existing, base, lock_sha256)
        if not problems:
            return existing, False
        logger.warning("existing %s is stale (%s); rebuilding", tag, "; ".join(problems))
    argv = [
        "docker",
        "build",
        "-f",
        str(docker_dir / _DOCKERFILE_NAME),
        "--build-arg",
        f"VLLM_ROCM_IMAGE={base_build_ref(base)}",
        "--build-arg",
        f"QSD_BASE_DIGEST={pins.VLLM_BASE_DIGEST}",
        "--build-arg",
        f"QSD_TORCHSPEC_COMMIT={pins.TORCHSPEC_COMMIT}",
        "--build-arg",
        f"QSD_DEPS_LOCK_SHA256={lock_sha256}",
        "-t",
        tag,
        str(docker_dir),
    ]
    logger.info("building %s (base %s)", tag, base.image_id)
    result = runner(argv, timeout=4 * 3600)
    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"build-{tag.rsplit(':', 1)[-1]}.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    result.check(f"docker build {tag}")
    built = inspect_image(tag, runner=runner)
    if built is None:
        raise SetupError(f"docker build reported success but {tag} does not exist")
    problems = derived_image_problems(built, base, lock_sha256)
    if problems:
        raise SetupError(f"freshly built {tag} failed verification: {'; '.join(problems)}")
    return built, True


# --------------------------------------------------------------------------- runtime probe

_PROBE_SCRIPT = """
import importlib.metadata as m, importlib.util, json, os, pathlib, platform, re, sys
names = {names!r}
packages = {{}}
for name in names:
    try:
        packages[name] = m.version(name)
    except m.PackageNotFoundError:
        packages[name] = None
hip = None
spec = importlib.util.find_spec("torch")
if spec is not None and spec.submodule_search_locations:
    version_py = pathlib.Path(list(spec.submodule_search_locations)[0]) / "version.py"
    if version_py.is_file():
        match = re.search(r"^hip\\s*(?::[^=]*)?=\\s*['\\"]([^'\\"]+)['\\"]", version_py.read_text(), re.M)
        hip = match.group(1) if match else None
# TorchSpec is mounted at its host path and not installed in the image: put it on the path the way the jobs do.
if os.environ.get("QSD_TORCHSPEC_DIR"):
    sys.path.insert(0, os.environ["QSD_TORCHSPEC_DIR"])
ts = importlib.util.find_spec("torchspec")
print(json.dumps({{"python": platform.python_version(), "packages": packages, "torch_hip": hip,
                  "torchspec_origin": ts.origin if ts is not None else None,
                  "pythonpath": os.environ.get("PYTHONPATH", "")}}))
"""


def _identity_mount(path: str | os.PathLike[str], *, read_only: bool = True) -> Mount:
    """Bind ``path`` at its own resolved host path, so no container path is hard-coded."""
    resolved = str(Path(path).resolve())
    return Mount(resolved, resolved, read_only=read_only)


def probe_runtime_versions(
    image: str,
    identity: RunIdentity,
    *,
    runner: CommandRunner = run_command,
    torchspec_dir: Path | None = None,
    role: str = "tool",
) -> dict[str, Any]:
    """Read package versions inside ``image`` from a ``--rm --network none`` container (no GPU)."""
    mounts = [] if torchspec_dir is None else [_identity_mount(torchspec_dir)]
    env = {} if torchspec_dir is None else {"QSD_TORCHSPEC_DIR": str(Path(torchspec_dir).resolve())}
    argv = docker_run_argv(
        identity,
        role,
        image,
        command=["-c", _PROBE_SCRIPT.format(names=list(RUNTIME_PACKAGES))],
        entrypoint="python3",
        mounts=mounts,
        env=env,
        network="none",
        detach=False,
        extra_args=["--rm"],
    )
    result = runner(argv, timeout=600).check(f"runtime probe of {image}")
    lines = [line for line in result.stdout.splitlines() if line.strip().startswith("{")]
    if not lines:
        raise SetupError(f"runtime probe of {image} printed no JSON: {result.stdout[-500:]}")
    probe: dict[str, Any] = json.loads(lines[-1])
    return probe


#: TorchSpec 076a738's CPU tests of the algorithms this family trains, run in the derived image at setup;
#: ``tests/test_flex_attention.py`` needs a GPU, so it is excluded.
TORCHSPEC_SELFTESTS: tuple[str, ...] = ("tests/test_dspark.py", "tests/test_dflash2.py", "tests/test_dflash.py")
_PYTEST_SUMMARY = re.compile(r"^=*\s*(\d+ (?:passed|failed|error).*?)\s*=*$")


def run_torchspec_selftests(
    image: str,
    identity: RunIdentity,
    *,
    torchspec_dir: Path,
    log_path: Path,
    runner: CommandRunner = run_command,
) -> dict[str, Any]:
    """Run :data:`TORCHSPEC_SELFTESTS` in ``image`` (no network, no GPU); raises :class:`SetupError` on a failure."""
    scratch = tempfile.gettempdir()
    # ``python -m`` puts the working directory (the mounted checkout) first on ``sys.path``.
    argv = docker_run_argv(
        identity,
        "tool-selftest",
        image,
        command=[
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--basetemp={os.path.join(scratch, 'qsd-selftest')}",
            *TORCHSPEC_SELFTESTS,
        ],
        entrypoint="python3",
        mounts=[_identity_mount(torchspec_dir)],
        env={"PYTHONDONTWRITEBYTECODE": "1", "HOME": scratch},
        network="none",
        workdir=str(Path(torchspec_dir).resolve()),
        detach=False,
        extra_args=["--rm"],
    )
    result = runner(argv, timeout=1800)
    output = (result.stdout or "") + (result.stderr or "")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(output, encoding="utf-8")
    summaries = [match.group(1) for line in output.splitlines() if (match := _PYTEST_SUMMARY.match(line.strip()))]
    summary = summaries[-1] if summaries else None
    if not result.ok or summary is None or "failed" in summary or "error" in summary:
        raise SetupError(
            f"TorchSpec {pins.TORCHSPEC_COMMIT[:7]} self-tests failed in {image} ({summary or f'exit {result.returncode}'})"
            f"; see {log_path}. Training on this image is refused."
        )
    return {
        "status": "pass",
        "image_id": image,
        "torchspec_commit": pins.TORCHSPEC_COMMIT,
        "tests": list(TORCHSPEC_SELFTESTS),
        "summary": summary,
        "log": str(log_path),
    }


def derived_runtime_problems(
    probe: Mapping[str, Any], lock: Mapping[str, str], torchspec_dir: Path | None = None
) -> list[str]:
    """Check a derived-image probe: locked versions, ROCm Mooncake only, TorchSpec from the mounted checkout."""
    packages = probe.get("packages") or {}
    problems = [
        f"{name}=={packages.get(name)} installed, lock pins {version}"
        for name, version in lock.items()
        if packages.get(name) != version
    ]
    if not packages.get("mooncake-transfer-engine-rocm"):
        problems.append("ROCm Mooncake (mooncake-transfer-engine-rocm) is missing")
    problems += [f"{name} must not be installed" for name in _FORBIDDEN_PACKAGES if packages.get(name)]
    origin = probe.get("torchspec_origin")
    expected = str(Path(torchspec_dir).resolve() / "torchspec" / "__init__.py") if torchspec_dir is not None else None
    if expected is None:
        if not origin:
            problems.append("torchspec did not resolve from the mounted checkout")
    elif origin != expected:
        problems.append(f"torchspec resolves to {origin!r}, expected the mounted checkout {expected}")
    return problems


# --------------------------------------------------------------------------- target model


def _looks_like_repo_id(value: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", value)) and not value.startswith((".", "/", "~"))


def download_pinned_model(
    models_dir: Path,
    base_image: str,
    identity: RunIdentity,
    *,
    runner: CommandRunner = run_command,
    target: TargetSpec = targets.QWEN3_4B,
) -> Path:
    """Download ``target`` at its pinned revision into ``models_dir/<name>`` (pristine base image)."""
    name = target.name
    models_dir.mkdir(parents=True, exist_ok=True)
    script = (
        "from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id={target.hf_id!r}, revision={target.revision!r}, "
        f"local_dir={str(models_dir.resolve() / name)!r})"
    )
    env = {"HF_HOME": str(models_dir.resolve() / ".hf-home"), "HF_HUB_DISABLE_TELEMETRY": "1"}
    extra = ["--rm", "--user", f"{os.getuid()}:{os.getgid()}"]
    if os.environ.get("HF_TOKEN"):
        extra += ["-e", "HF_TOKEN"]  # passed through from the host env, not written into argv
    argv = docker_run_argv(
        identity,
        "tool",
        base_image,
        command=["-c", script],
        entrypoint="python3",
        mounts=[_identity_mount(models_dir, read_only=False)],
        env=env,
        network="host",
        detach=False,
        extra_args=extra,
    )
    runner(argv, timeout=6 * 3600).check(f"downloading {target.hf_id}@{target.revision}")
    return models_dir / name


def resolve_model_dir(
    base_model: str,
    models_dir: str | os.PathLike[str] | None,
    *,
    cache_root: Path,
    base_image: str | None = None,
    identity: RunIdentity | None = None,
    runner: CommandRunner = run_command,
) -> Path:
    """Local target directory for ``base_model``; a repo id is downloaded at the pinned revision into ``models_dir``."""
    candidate = Path(base_model).expanduser()
    if candidate.is_dir():
        resolved = candidate.resolve()
        if models_dir is not None and resolved.parent != Path(models_dir).expanduser().resolve():
            raise SetupError(
                f"--base_model {resolved} is not inside models_dir {Path(models_dir).expanduser().resolve()}; "
                "pass the model directory itself and drop models_dir, or point models_dir at its parent"
            )
        return resolved
    if not _looks_like_repo_id(base_model):
        raise SetupError(f"--base_model {base_model!r} is neither a local directory nor a Hugging Face repo id")
    target = targets.for_hf_id(base_model)
    if target is None:
        raise SetupError(
            f"only {targets.supported()} are supported; pass the local BF16 snapshot directory with --base_model"
        )
    root = Path(models_dir).expanduser().resolve() if models_dir is not None else cache_root / "models"
    local = root / target.hf_id.rsplit("/", 1)[1]
    if (local / "config.json").is_file():
        return local
    if base_image is None or identity is None:
        raise SetupError(f"{local} is missing and no verified base image is available to download it")
    return download_pinned_model(root, base_image, identity, runner=runner, target=target)


def pinned_files(target: TargetSpec) -> Mapping[str, str]:
    """The recorded file hashes of ``target``'s snapshot (read from :mod:`.pins` at call time)."""
    return pins.QWEN3_4B_FILE_SHA256 if target.hf_id == pins.QWEN3_4B_HF_ID else target.file_sha256


def detect_target(model_dir: Path) -> TargetSpec:
    """The supported target whose pinned ``config.json`` this snapshot carries (Qwen3-4B when none does).

    The Qwen3-4B fallback keeps its verification and error message for unsupported snapshots."""
    config = model_dir / "config.json"
    digest = file_sha256(config) if config.is_file() else None
    for spec in targets.TARGETS:
        if digest is not None and pinned_files(spec).get("config.json") == digest:
            return spec
    return targets.QWEN3_4B


def _load_hash_cache(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def cached_file_sha256(path: Path, cache: dict[str, Any]) -> str:
    """sha256 of ``path``, reused while its size and mtime are unchanged."""
    real = str(path.resolve())
    stat = path.stat()
    entry = cache.get(real)
    if isinstance(entry, dict) and entry.get("size") == stat.st_size and entry.get("mtime_ns") == stat.st_mtime_ns:
        return str(entry["sha256"])
    digest = file_sha256(path)
    cache[real] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest}
    return digest


def _revision_hint(model_dir: Path) -> str | None:
    """Commit recorded by ``huggingface-cli download --local-dir`` (informational only)."""
    meta = model_dir / ".cache" / "huggingface" / "download" / "config.json.metadata"
    try:
        first = meta.read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError):
        return None
    return first if _SHA_RE.fullmatch(first) else None


def verify_model_snapshot(
    model_dir: Path,
    *,
    expected: Mapping[str, str] | None = None,
    hash_cache_path: Path | None = None,
    target: TargetSpec | None = None,
) -> dict[str, Any]:
    """Hash the snapshot against the recorded table; a missing file, wrong hash or extra shard fails."""
    if not (model_dir / "config.json").is_file():
        raise SetupError(f"{model_dir} has no config.json; pass the BF16 snapshot directory with --base_model")
    if expected is None:
        target = target or detect_target(model_dir)
        expected = pinned_files(target)
    target = target or targets.QWEN3_4B
    cache = _load_hash_cache(hash_cache_path) if hash_cache_path else {}
    names = {"config.json", "model.safetensors.index.json"} | {p.name for p in model_dir.glob("*.safetensors")}
    if expected:
        names |= set(expected)
    hashes: dict[str, str] = {}
    problems: list[str] = []
    for name in sorted(names):
        path = model_dir / name
        if not path.is_file():
            problems.append(f"{name} is missing")
            continue
        hashes[name] = cached_file_sha256(path, cache)
    if hash_cache_path:
        _atomic_write_json(hash_cache_path, cache)
    if expected:
        problems += [
            f"{name} sha256 {hashes[name][:12]}... != recorded {sha[:12]}..."
            for name, sha in sorted(expected.items())
            if name in hashes and hashes[name] != sha
        ]
        extra = sorted(n for n in hashes if n.endswith(".safetensors") and n not in expected)
        problems += [f"unexpected weight file {n}" for n in extra]
    if problems:
        raise SetupError(
            f"target snapshot {model_dir} does not match {target.hf_id}@{target.revision}: " + "; ".join(problems)
        )
    return {
        "name": model_dir.name,
        "path": str(model_dir),
        "hf_id": target.hf_id if expected else None,
        "revision": target.revision if expected else None,
        "revision_hint": _revision_hint(model_dir),
        "verified": bool(expected),
        "files": hashes,
    }


# --------------------------------------------------------------------------- entry points


def _docker_version(runner: CommandRunner) -> str | None:
    result = runner(["docker", "version", "--format", "{{.Server.Version}}"])
    if not result.ok:
        return None
    return result.stdout.strip() or None


def prepare(
    method: str,
    base_model: str,
    cache_dir: str | os.PathLike[str] | None = None,
    models_dir: str | os.PathLike[str] | None = None,
    force_build: bool = False,
    *,
    runner: CommandRunner = run_command,
    torchspec_repo: str | None = None,
) -> Path:
    """Prepare the environment and return the setup manifest path; raises :class:`SetupError` if a pin is unmet.

    :param method: ``dspark`` or ``dflash2``.
    :param base_model: local BF16 snapshot directory of a supported target, or its repo id to download the pin.
    """
    _validate_method(method)
    cache_root = resolve_cache_root(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    identity = RunIdentity(current_user(), method, f"setup-{utc_timestamp()}-{os.urandom(2).hex()}")

    torchspec = ensure_torchspec_checkout(cache_root, runner=runner, repo=torchspec_repo)
    docker_dir = docker_asset_dir()
    lock, lock_sha = read_deps_lock(docker_dir / _LOCK_NAME)
    check_deps_lock_pin(lock_sha)
    base = ensure_base_image(runner=runner)
    derived, built = ensure_derived_image(
        base,
        docker_dir=docker_dir,
        lock_sha256=lock_sha,
        runner=runner,
        force_build=force_build,
        log_dir=cache_root / "logs",
    )
    derived_probe = probe_runtime_versions(
        derived.image_id, identity, runner=runner, torchspec_dir=Path(torchspec["path"])
    )
    problems = derived_runtime_problems(derived_probe, lock, Path(torchspec["path"]))
    if problems:
        raise SetupError(f"derived image {derived.ref} failed its runtime check: {'; '.join(problems)}")
    base_probe = probe_runtime_versions(base.image_id, identity, runner=runner)
    selftests = run_torchspec_selftests(
        derived.image_id,
        identity,
        torchspec_dir=Path(torchspec["path"]),
        log_path=cache_root / "logs" / f"torchspec-selftests-{method}.log",
        runner=runner,
    )

    model_dir = resolve_model_dir(
        base_model, models_dir, cache_root=cache_root, base_image=base.image_id, identity=identity, runner=runner
    )
    model = verify_model_snapshot(model_dir, hash_cache_path=cache_root / "manifests" / "file-hashes.json")

    manifest: dict[str, Any] = {
        "schema": SETUP_SCHEMA,
        "method": method,
        "created_at_utc": utc_timestamp(),
        "created_at_unix": time.time(),
        "cache_root": str(cache_root),
        "platform": platform.platform(),
        "docker_server_version": _docker_version(runner),
        "render_gid": _safe_render_gid(),
        "torchspec": torchspec,
        "deps_lock": {"path": str(docker_dir / _LOCK_NAME), "sha256": lock_sha, "packages": lock},
        "base_image": {
            **base.to_dict(),
            "tag": pins.VLLM_BASE_TAG,
            "digest": pins.VLLM_BASE_DIGEST,
            "pinned_ref": pins.VLLM_BASE_REF,
            "expected_image_id": pins.VLLM_BASE_IMAGE_ID,
        },
        "derived_image": {**derived.to_dict(), "tag": pins.derived_image_ref(lock_sha), "built": built},
        "runtime_versions": {"base": base_probe, "derived": derived_probe},
        "torchspec_selftests": selftests,
        "model": model,
    }
    out = setup_manifest_path(cache_root, method, model["name"])
    _atomic_write_json(out, manifest)
    logger.info("DFlash-family %s environment ready: %s", method, out)
    return out


def _safe_render_gid() -> int | None:
    try:
        return host_render_gid()
    except RuntimeError:
        return None


def load_setup_manifest(cache_root: Path, method: str, model_name: str) -> dict[str, Any]:
    path = setup_manifest_path(cache_root, method, model_name)
    if not path.is_file():
        raise SetupError(
            f"DFlash-family {method} environment is not prepared ({path} is missing). Run once:\n"
            f"  python3 -m quark.experimental.speculative_decoding.setup --method {method} --base_model <local dir>"
        )
    manifest: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SETUP_SCHEMA:
        raise SetupError(f"{path} has schema {manifest.get('schema')!r}, expected {SETUP_SCHEMA}; rerun setup")
    return manifest


def verify_setup(
    manifest: Mapping[str, Any],
    *,
    runner: CommandRunner = run_command,
    model_dir: Path | None = None,
    check_model: bool = True,
) -> None:
    """Re-check a setup manifest against the machine before a run (cheap: hashes are cached)."""
    torchspec = manifest.get("torchspec") or {}
    inspect_torchspec_checkout(Path(str(torchspec.get("path"))), runner=runner)
    base_id = str((manifest.get("base_image") or {}).get("image_id"))
    base = inspect_image(base_id, runner=runner)
    if base is None or not base_image_matches(base):
        raise SetupError(f"pinned base image {base_id} recorded by setup is gone or changed; rerun setup")
    derived_meta = manifest.get("derived_image") or {}
    derived = inspect_image(str(derived_meta.get("image_id")), runner=runner)
    lock_sha = str((manifest.get("deps_lock") or {}).get("sha256"))
    if derived is None:
        raise SetupError(f"derived image {derived_meta.get('tag')} recorded by setup is gone; rerun setup")
    problems = derived_image_problems(derived, base, lock_sha)
    if problems:
        raise SetupError(f"derived image {derived_meta.get('tag')} no longer matches: {'; '.join(problems)}")
    selftests = manifest.get("torchspec_selftests") or {}
    if selftests.get("status") != "pass" or selftests.get("image_id") != derived_meta.get("image_id"):
        raise SetupError(
            f"setup recorded no passed TorchSpec self-tests for the derived image {derived_meta.get('tag')}; rerun "
            "setup (it runs them CPU-only in that image before any training)"
        )
    if check_model:
        recorded = manifest.get("model") or {}
        directory = model_dir or Path(str(recorded.get("path")))
        cache_root = Path(str(manifest.get("cache_root")))
        current = verify_model_snapshot(directory, hash_cache_path=cache_root / "manifests" / "file-hashes.json")
        if current["files"] != recorded.get("files"):
            raise SetupError(f"target snapshot {directory} changed since setup; rerun setup")


def required_images(manifest: Mapping[str, Any]) -> tuple[str, str]:
    """``(pristine base image id, derived training image id)`` from a setup manifest."""
    return (
        str((manifest.get("base_image") or {})["image_id"]),
        str((manifest.get("derived_image") or {})["image_id"]),
    )
