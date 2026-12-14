#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""One-time environment preparation for the validated EAGLE-3 CLI.
``--method dspark`` or ``--method dflash2`` prepares the separate DFlash-family environment (own cache root and manifests).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from quark.experimental.speculative_decoding.config import DFLASH_FAMILY_METHODS, default_cache_dir
from quark.experimental.speculative_decoding.torchspec_runner import (
    _model_name,
    _runner_profile_name,
    find_runner_assets,
    resolve_runner_asset_profile,
)

# A profile that pins its own TorchSpec revision is prepared in the EAGLE-4 cache unless told otherwise, which is also
# where its run looks (see ``resolve_torchspec_settings``).
_DEFAULT_IMAGE = "quark-specdec-rocm:latest"
# Pin the revision used by the validated Qwen3-8B runner.  Setup checks out this
# exact commit instead of silently following TorchSpec main.
_DEFAULT_TORCHSPEC_COMMIT = "d230a3f13212e8a3eb35e04f99fbdd8fa45241f0"


def _output(command: list[str]) -> str:
    return subprocess.check_output(command, text=True).strip()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_manifest(cache_dir: Path, base_model: str, image: str) -> Path:
    model_config = cache_dir / "models" / _model_name(base_model) / "config.json"
    try:
        gpu_inventory: Any = json.loads(_output(["rocm-smi", "--showproductname", "--json"]))
    except (FileNotFoundError, subprocess.CalledProcessError, json.JSONDecodeError):
        gpu_inventory = None
    manifest: dict[str, Any] = {
        "created_at_unix": time.time(),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "gpu_inventory": gpu_inventory,
        "base_model": base_model,
        "model_config": str(model_config),
        "model_config_sha256": _sha256(model_config),
        "torchspec_revision": _output(["git", "-C", str(cache_dir / "TorchSpec"), "rev-parse", "HEAD"]),
        "image": image,
        "image_id": _output(["docker", "image", "inspect", "--format", "{{.Id}}", image]),
    }
    out = cache_dir / "manifests" / f"setup-{_model_name(base_model)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    tmp.replace(out)
    return out


def prepare_environment(
    base_model: str,
    cache_dir: str | None = None,
    image: str = _DEFAULT_IMAGE,
    torchspec_commit: str | None = None,
    force_build: bool = False,
    base_image: str | None = None,
    runner_profile: str | None = None,
) -> Path:
    """Prepare and record the external dependencies used by the full pipeline.

    ``torchspec_commit`` defaults to the revision pinned by ``runner_profile`` when that profile pins one,
    and otherwise to the shared pin. ``cache_dir`` defaults to the EAGLE-4 cache for a profile that pins its own
    revision and to the shared cache otherwise: the setup script moves an existing checkout to the revision it is
    asked for, so such a profile must not share the default cache.
    """
    selection = {"execution": {"runner_profile": runner_profile}, "model": {"target_model_path": base_model}}
    profile_name = _runner_profile_name(selection) if runner_profile else None
    if profile_name is not None:
        profile = resolve_runner_asset_profile(selection)
        torchspec_commit = torchspec_commit or profile.torchspec_commit
    pinned = profile_name is not None and profile.torchspec_commit is not None
    torchspec_commit = torchspec_commit or _DEFAULT_TORCHSPEC_COMMIT
    cache_dir = cache_dir or default_cache_dir("eagle4" if pinned else "eagle3")
    cache = Path(os.environ.get("QUARK_EAGLE3_CACHE", cache_dir)).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    assets = find_runner_assets()
    env = os.environ.copy()
    env.update(
        {
            "BASE_MODEL": base_model,
            "CACHE_DIR": str(cache),
            "TORCHSPEC_DIR": str(cache / "TorchSpec"),
            "MODELS": str(cache / "models"),
            "IMG": image,
            "TORCHSPEC_COMMIT": torchspec_commit,
            "FORCE_BUILD": "1" if force_build else "0",
            "RUNNER_PROFILE": profile_name
            or ("minimax_m3_best_recipe" if "minimax-m3" in base_model.lower() else "qwen3_8b_quick_start"),
        }
    )
    # Unset leaves the Dockerfile's own pin in charge.
    if base_image:
        env["VLLM_ROCM_IMAGE"] = base_image
    subprocess.run(
        ["bash", str(assets / "eagle3" / "common" / "scripts" / "00_setup.sh"), "--base_model", base_model],
        check=True,
        env=env,
    )
    manifest = _write_manifest(cache, base_model, image)
    print(f"Environment manifest: {manifest}")
    return manifest


def prepare_dflash_family(
    method: str,
    base_model: str,
    cache_dir: str | None = None,
    models_dir: str | None = None,
    force_build: bool = False,
) -> Any:
    """Prepare the DSpark or DFlash2 environment through ``dflash_family.setup_env``.

    The target must be a local BF16 snapshot: ``base_model`` itself or its repo id resolved
    inside ``models_dir``. The cache root may not overlap EAGLE-3's.

    :raises ValueError: For an unknown method, a non-local model or an
        overlapping cache root.
    """
    if method not in DFLASH_FAMILY_METHODS:
        raise ValueError(f"unknown DFlash-family method {method!r}; expected one of {DFLASH_FAMILY_METHODS}")
    from quark.experimental.speculative_decoding.dflash_family.settings import (
        resolve_base_model_dir,
        resolve_cache_dir,
        resolve_models_dir,
    )

    models = resolve_models_dir(models_dir)
    model_dir = resolve_base_model_dir(base_model, models, _named_target(base_model))
    cache = resolve_cache_dir(cache_dir)
    # setup_env pulls in Docker orchestration; only the DFlash-family path needs it.
    setup_env = importlib.import_module("quark.experimental.speculative_decoding.dflash_family.setup_env")
    return setup_env.prepare(
        method=method,
        base_model=str(model_dir),
        cache_dir=str(cache),
        # Only a models directory that actually holds the snapshot is passed on.
        models_dir=str(models) if models is not None and model_dir.parent == models else None,
        force_build=force_build,
    )


def _named_target(base_model: str) -> Any:
    """The supported target a repo-id ``--base_model`` names (Qwen3-4B for a local directory)."""
    from quark.experimental.speculative_decoding.dflash_family import targets

    return next((spec for spec in targets.TARGETS if spec.hf_id == base_model), targets.QWEN3_4B)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare the validated 8-GPU EAGLE-3 environment")
    parser.add_argument(
        "--method",
        choices=("eagle3", *DFLASH_FAMILY_METHODS),
        default="eagle3",
        help="eagle3 (default) or the DSpark/DFlash2 environment for a local BF16 Qwen3-4B or Qwen3.8-27B",
    )
    parser.add_argument(
        "--base_model",
        default=None,
        help="target Hugging Face ID (eagle3, default Qwen/Qwen3-8B); local snapshot dir (dspark/dflash2, required)",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help=f"persistent dependency/model cache (eagle3 default: {default_cache_dir('eagle3')}, or "
        f"{default_cache_dir('eagle4')} for a profile that pins its own TorchSpec revision; dspark/dflash2: own cache root)",
    )
    parser.add_argument("--image", default=None, help="ROCm runner image tag")
    parser.add_argument(
        "--torchspec-commit",
        default=None,
        help="TorchSpec revision (default: the runner profile's pin, else the shared validated pin)",
    )
    parser.add_argument(
        "--runner-profile",
        default=None,
        help="runner profile to prepare for (default: chosen from --base_model). A profile that pins its own "
        "TorchSpec revision needs its own --cache-dir",
    )
    parser.add_argument("--force-build", action="store_true", help="rebuild the Docker image even when present")
    parser.add_argument(
        "--base-image",
        default=None,
        help="vLLM ROCm base image to build on (default: the pin in eagle3/common/docker/Dockerfile.rocm)",
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help="dspark/dflash2 only: directory holding the local snapshot as Qwen3-4B/ or Qwen3.8-27B/ (instead of "
        "--base_model <dir>)",
    )
    args = parser.parse_args()
    if args.method == "eagle3":
        if args.models_dir is not None:
            parser.error("--models-dir applies to --method dspark/dflash2 only")
        prepare_environment(
            base_model=args.base_model if args.base_model is not None else "Qwen/Qwen3-8B",
            cache_dir=args.cache_dir,
            image=args.image if args.image is not None else _DEFAULT_IMAGE,
            torchspec_commit=args.torchspec_commit,
            force_build=args.force_build,
            base_image=args.base_image if args.base_image is not None else os.environ.get("VLLM_ROCM_IMAGE"),
            runner_profile=args.runner_profile,
        )
        return
    # The DFlash family pins TorchSpec, the base image digest and the derived
    # image tag (dflash_family/pins.py); EAGLE-3's knobs must not leak into it.
    pinned = [
        flag
        for flag, value in (
            ("--image", args.image),
            ("--torchspec-commit", args.torchspec_commit),
            ("--base-image", args.base_image),
            ("--runner-profile", args.runner_profile),
        )
        if value is not None
    ]
    if pinned:
        parser.error(f"{', '.join(pinned)} apply to --method eagle3 only; {args.method} uses dflash_family/pins.py")
    from quark.experimental.speculative_decoding.dflash_family.settings import (
        resolve_base_model_dir,
        resolve_cache_dir,
        resolve_models_dir,
    )

    base_model = args.base_model if args.base_model is not None else "Qwen/Qwen3-4B"
    try:
        # Usage errors (no local snapshot, a cache root shared with EAGLE-3)
        # are reported before anything is prepared.
        resolve_base_model_dir(base_model, resolve_models_dir(args.models_dir), _named_target(base_model))
        resolve_cache_dir(args.cache_dir)
    except ValueError as error:
        parser.error(f"--method {args.method}: {error}")
    prepare_dflash_family(
        args.method,
        base_model,
        cache_dir=args.cache_dir,
        models_dir=args.models_dir,
        force_build=args.force_build,
    )


if __name__ == "__main__":
    main()
