#
# Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
#
"""Launch, follow, stop and verify the TorchSpec training container of one stage (DESIGN §3, §7, §8).
Run-tree paths mount at their own host path; the Quark ``sitecustomize`` patches are armed through ``QSD_*`` env.
Host-side only (stdlib + PyYAML); Docker goes through an injectable command runner."""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Literal, Protocol

import yaml

from quark.experimental.speculative_decoding.dflash_family import checkpoints, find_assets, watchdog
from quark.experimental.speculative_decoding.dflash_family.docker_ops import (
    LABEL_METHOD,
    LABEL_OWNER,
    LABEL_ROLE,
    LABEL_RUN_ID,
    CommandResult,
    CommandRunner,
    ContainerState,
    ForeignContainerError,
    Mount,
    RunIdentity,
    docker_run_argv,
    ensure_name_available,
    host_render_gid,
    image_env,
    inspect_container,
    prepend_pythonpath,
    run_command,
    wait_container,
)
from quark.experimental.speculative_decoding.utils.logging import get_logger

logger = get_logger(__name__)

TRAIN_ROLE = "train"
SITECUSTOMIZE_RELPATH = Path("python") / "sitecustomize.py"
RAY_CPU_CAP = 64
DEFAULT_STOP_TIMEOUT_S = 120
#: Labels that tie a training container to its stage (re-attach after an orchestrator restart).
LABEL_STAGE_DIR = "qsd.stage_dir"
LABEL_LINEAGE = "qsd.lineage"
LABEL_ATTEMPT = "qsd.attempt"

#: Environment every training container gets; ``extra_env`` may not override these.
RESERVED_ENV = frozenset(
    {
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "ROCR_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES",
        "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES",
        "RAY_OVERRIDE_RESOURCES",
        "RAY_DEDUP_LOGS",
        "MC_STORE_MEMCPY",
        "VLLM_USE_V2_MODEL_RUNNER",
        "TORCHINDUCTOR_CACHE_DIR",
        "TRITON_CACHE_DIR",
        "PYTHONPATH",
        "QSD_SITECUSTOMIZE",
        "QSD_METRICS_JSONL",
        "QSD_EVENTS_JSONL",
        "QSD_RAY_AMD_USE_CUDA_VISIBLE_DEVICES",
        "QSD_FLEX_DYNAMIC",
        "QSD_PINNED_H2D",
        "QSD_NONFINITE_GUARD",
        "QSD_DFLASH2_COMPONENTS",
        "WANDB_MODE",
        "WANDB_DIR",
    }
)

LaunchKind = Literal["fresh", "resume"]

#: Present in every launch: the Quark patches are active (site.py skips a missing sitecustomize silently).
#: ``adam-step observable`` is what makes a silent optimizer skip visible (``qsd/adam_step``).
ALWAYS_REQUIRED_MARKERS = (
    "[qsd] adamw-patch armed",
    "[qsd] metrics-tee armed",
    "[qsd] adam-step observable armed",
)
#: Opt-in patches of the sitecustomize, the switch that arms them and the line that proves they ran.
PATCH_MARKERS: tuple[tuple[str, str], ...] = (
    ("QSD_FLEX_DYNAMIC", "[qsd] flex-dynamic armed"),
    ("QSD_RAY_AMD_USE_CUDA_VISIBLE_DEVICES", "[qsd] ray-amd-visible-devices armed"),
    ("QSD_PINNED_H2D", "[qsd] pinned-h2d armed"),
    ("QSD_NONFINITE_GUARD", "[qsd] nonfinite-guard armed"),
    # DFlash2 only: TorchSpec logs neither its CE nor its L1 term (see the sitecustomize).
    ("QSD_DFLASH2_COMPONENTS", "[qsd] dflash2-components armed"),
)
#: Defaults the caller may override through ``extra_env``.
DEFAULT_ENV: tuple[tuple[str, str], ...] = (
    # Weight/master/moment sha256 after every save and after the start-up load (verification);
    # a crash resume proves its exact restore from them.
    ("QSD_FINGERPRINT", "1"),
    # The in-container extraction engines run without AITER kernels.
    ("VLLM_ROCM_USE_AITER", "0"),
    ("PYTHONFAULTHANDLER", "1"),
)
#: ROCm's documented container flags add SYS_PTRACE; docker_ops.gpu_device_args covers the rest.
EXTRA_DOCKER_ARGS = ("--cap-add=SYS_PTRACE",)

#: Rank-0 TorchSpec lines a crash resume must print (checkpoint.py, controller/loop.py).
RESUME_REQUIRED_MARKERS = (
    "Loaded model from",
    "Loaded optimizer from",
    "Loaded LR scheduler from",
    "Restored fp32 master params",
    "Resuming from step",
)
#: A fresh start loads nothing at all.
FRESH_FORBIDDEN_MARKERS = ("Loaded model from", "Resuming from step", "[qsd] adamw-restore", "[qsd] adamw-fresh")
COMPLETION_MARKERS = ("Training completed:", "Saved checkpoint to")

_RESTORE_RE = re.compile(r"\[qsd\] adamw-restore ok n_states=(\d+) step=(\d+) rank=(\d+)")
_START_RECORD = "start"
_ARMED_RE = re.compile(r"\[qsd\] adamw-patch armed .*sitecustomize_sha256=([0-9a-f]{64})")
_RESUMING_RE = re.compile(r"Resuming from step (\d+) \(epoch (\d+)\)")
_STARTING_RE = re.compile(
    r"Starting: num_steps=(\d+), num_epochs=(\d+), steps_per_epoch=(\d+), global_batch_size=(\d+)"
)
_PREPARED_RE = re.compile(r"Prepared dataset \((\d+) samples, [^)]*?(?:, skipped (\d+))?\)")
_LOG_NAME_RE = re.compile(r"^train-(\d+)\.log$")
_DIGEST_RE = re.compile(r"^sha256:([0-9a-f]{64})$")


class TrainLaunchError(ValueError):
    """The stage cannot be launched as configured; the message lists every problem."""


class ContainerNotRunningError(TrainLaunchError):
    """A stop that had to end a running container found it already exited (or removed): nothing was stopped."""

    def __init__(self, message: str, *, exit_code: int | None) -> None:
        super().__init__(message)
        self.exit_code = exit_code


class TrainingVerificationError(RuntimeError):
    """A finished (or stopped) training attempt failed its post-run checks."""


# --------------------------------------------------------------------------- host facts


def ray_cpu_budget(cap: int = RAY_CPU_CAP) -> int:
    """``min(nproc, cap)``: Ray pre-starts one Python worker per advertised CPU."""
    try:
        available = len(os.sched_getaffinity(0))
    except AttributeError:
        available = os.cpu_count() or 1
    return max(1, min(available, cap))


def digest_key(base_digest: str) -> str:
    """First 16 hex digits of a ``sha256:...`` image digest (names the kernel caches)."""
    match = _DIGEST_RE.match(base_digest)
    if not match:
        raise ValueError(f"expected an image digest 'sha256:<64 hex>', got {base_digest!r}")
    return match.group(1)[:16]


def kernel_cache_dir(cache_root: str | os.PathLike[str], base_digest: str) -> Path:
    """``<cache_root>/kernel-cache/<digest16>``: compiled kernels are only valid for one base image."""
    return Path(cache_root).expanduser().resolve() / "kernel-cache" / digest_key(base_digest)


def runner_assets_dir() -> Path:
    """The packaged ``dflash_family/common`` directory (the runner assets, mounted at their own host path)."""
    directory = find_assets() / "dflash_family" / "common"
    if not (directory / SITECUSTOMIZE_RELPATH).is_file():
        raise FileNotFoundError(
            f"{directory / SITECUSTOMIZE_RELPATH} is missing; the AdamW resume patch and the metrics tee would "
            "silently not load. Reinstall amd-quark with its speculative-decoding runner assets."
        )
    return directory


def sitecustomize_sha256(runner_dir: str | os.PathLike[str]) -> str:
    """sha256 of the sitecustomize the container will load (recorded with every launch)."""
    return checkpoints.file_sha256(Path(runner_dir) / SITECUSTOMIZE_RELPATH)


# --------------------------------------------------------------------------- config inspection


def load_train_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    value = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TrainLaunchError(f"{path} must hold a YAML mapping (a rendered TorchSpec training config)")
    return value


def apply_overrides(cfg: Mapping[str, Any], overrides: Iterable[str]) -> dict[str, Any]:
    """``cfg`` with TorchSpec dotlist overrides applied (values parsed as YAML)."""
    merged: dict[str, Any] = json.loads(json.dumps(cfg, default=str))
    for override in overrides:
        key, sep, raw = override.partition("=")
        if not sep or not key or " " in key:
            raise TrainLaunchError(f"TorchSpec override must be key=value, got {override!r}")
        node = merged
        *parents, leaf = key.split(".")
        for part in parents:
            child = node.get(part)
            if not isinstance(child, dict):
                child = node[part] = {}
            node = child
        node[leaf] = yaml.safe_load(raw) if raw else None
    return merged


def effective_config(launch: TrainLaunch) -> dict[str, Any]:
    """What TorchSpec will run: the stage YAML plus the launch's dotlist overrides."""
    return apply_overrides(load_train_config(launch.config_path), launch.overrides)


def _get(cfg: Mapping[str, Any], dotted: str) -> Any:
    value: Any = cfg
    for part in dotted.split("."):
        if not isinstance(value, Mapping):
            return None
        value = value.get(part)
    return value


def launch_kind(cfg: Mapping[str, Any]) -> LaunchKind:
    """``fresh`` (no load) or ``resume`` (crash resume of the stage's own checkpoints)."""
    continual = _get(cfg, "training.continual_training")
    if continual not in (False, None):
        raise TrainLaunchError(
            f"training.continual_training must be false (a run trains from scratch and only resumes its own "
            f"checkpoints), got {continual!r}"
        )
    return "resume" if _get(cfg, "training.load_path") else "fresh"


def world_size_of(cfg: Mapping[str, Any]) -> int:
    """Number of trainer ranks (``training_num_gpus_per_node`` x ``training_num_nodes``)."""
    per_node = _get(cfg, "training.training_num_gpus_per_node")
    nodes = _get(cfg, "training.training_num_nodes") or 1
    if not isinstance(per_node, int) or isinstance(per_node, bool) or per_node < 1:
        raise TrainLaunchError(f"training.training_num_gpus_per_node must be an integer >= 1, got {per_node!r}")
    return int(per_node) * int(nodes)


# --------------------------------------------------------------------------- launch spec


@dataclass(frozen=True)
class TrainLaunch:
    """Everything needed to start the training container of one stage attempt."""

    identity: RunIdentity
    image: str
    gpus: tuple[int, ...]
    stage_dir: Path
    #: Rendered TorchSpec YAML on the host; normally ``<stage>/torchspec.yaml``.
    config_path: Path
    #: Host BF16 target snapshot, mounted read-only at its own host path.
    model_dir: Path
    #: Host TorchSpec checkout at the pinned commit, mounted read-only at its own host path and put on ``PYTHONPATH``.
    torchspec_dir: Path
    #: Host ``dflash_family/common``, mounted read-only at its own host path.
    runner_dir: Path
    #: ``<cache_root>/kernel-cache/<digest16>`` (see :func:`kernel_cache_dir`).
    kernel_cache_dir: Path
    image_pythonpath: str
    render_gid: int
    ray_cpus: int
    #: Lineage root, mounted read-only.
    lineage_root: Path | None = None
    #: ``RUN_ROOT/<method>``; default: two levels above ``lineage_root`` (see :func:`run_tree_of`).
    run_tree: Path | None = None
    read_only: tuple[Path, ...] = ()
    writable: tuple[Path, ...] = ()
    #: Extra TorchSpec dotlist overrides appended after ``--config``.
    overrides: tuple[str, ...] = ()
    extra_env: tuple[tuple[str, str], ...] = ()
    attempt: int = 1

    @property
    def container_name(self) -> str:
        return self.identity.container_name(TRAIN_ROLE)

    @property
    def log_path(self) -> Path:
        return self.stage_dir / "logs" / f"train-{self.attempt:02d}.log"

    @property
    def events_path(self) -> Path:
        return self.stage_dir / "logs" / f"qsd_events-{self.attempt:02d}.jsonl"

    @property
    def metrics_path(self) -> Path:
        return self.stage_dir / "metrics.jsonl"

    @property
    def checkpoints_root(self) -> Path:
        return self.stage_dir / "train" / "checkpoints"


def latest_train_log(stage_dir: str | os.PathLike[str]) -> Path | None:
    """Newest ``logs/train-NN.log`` of a stage."""
    logs = Path(stage_dir) / "logs"
    if not logs.is_dir():
        return None
    numbered = [(int(m.group(1)), p) for p in logs.iterdir() if (m := _LOG_NAME_RE.match(p.name))]
    return max(numbered)[1] if numbered else None


def next_attempt(stage_dir: str | os.PathLike[str]) -> int:
    """1 + the highest attempt number logged for the stage."""
    latest = latest_train_log(stage_dir)
    if latest is None:
        return 1
    match = _LOG_NAME_RE.match(latest.name)
    return 1 + int(match.group(1)) if match else 1


def prepare_launch(
    identity: RunIdentity,
    *,
    image: str,
    gpus: Sequence[int],
    stage_dir: str | os.PathLike[str],
    model_dir: str | os.PathLike[str],
    torchspec_dir: str | os.PathLike[str],
    cache_root: str | os.PathLike[str],
    base_digest: str,
    config_path: str | os.PathLike[str] | None = None,
    lineage_root: str | os.PathLike[str] | None = None,
    run_tree: str | os.PathLike[str] | None = None,
    runner_dir: str | os.PathLike[str] | None = None,
    read_only: Iterable[str | os.PathLike[str]] = (),
    writable: Iterable[str | os.PathLike[str]] = (),
    extra_env: Mapping[str, str] | None = None,
    render_gid: int | None = None,
    image_pythonpath: str | None = None,
    ray_cpus: int | None = None,
    attempt: int | None = None,
    runner: CommandRunner = run_command,
) -> TrainLaunch:
    """Resolve the host facts (render GID, image ``PYTHONPATH``, CPU budget) into a :class:`TrainLaunch`."""
    stage = Path(stage_dir).resolve()
    if image_pythonpath is None:
        image_pythonpath = image_env(image, runner=runner).get("PYTHONPATH", "")
    return TrainLaunch(
        identity=identity,
        image=image,
        gpus=tuple(int(g) for g in gpus),
        stage_dir=stage,
        config_path=Path(config_path).resolve() if config_path is not None else stage / "torchspec.yaml",
        model_dir=Path(model_dir).resolve(),
        torchspec_dir=Path(torchspec_dir).resolve(),
        runner_dir=Path(runner_dir).resolve() if runner_dir is not None else runner_assets_dir(),
        kernel_cache_dir=kernel_cache_dir(cache_root, base_digest),
        image_pythonpath=image_pythonpath,
        render_gid=host_render_gid() if render_gid is None else int(render_gid),
        ray_cpus=ray_cpu_budget() if ray_cpus is None else int(ray_cpus),
        lineage_root=None if lineage_root is None else Path(lineage_root).resolve(),
        run_tree=None if run_tree is None else Path(run_tree).resolve(),
        read_only=tuple(Path(p).resolve() for p in read_only),
        writable=tuple(Path(p).resolve() for p in writable),
        extra_env=tuple(sorted((extra_env or {}).items())),
        attempt=next_attempt(stage) if attempt is None else attempt,
    )


# --------------------------------------------------------------------------- mounts and validation


def _identity_mount(path: Path, *, read_only: bool) -> Mount:
    return Mount(str(path), str(path), read_only=read_only)


def run_tree_of(launch: TrainLaunch) -> Path:
    """``RUN_ROOT/<method>``, the only tree whose data and cache directories are mounted automatically."""
    if launch.run_tree is not None:
        return launch.run_tree
    return launch.lineage_root.parents[1] if launch.lineage_root is not None else launch.stage_dir


def _inside_run_tree(launch: TrainLaunch, value: Any) -> Path | None:
    if not isinstance(value, str) or not value.startswith("/"):
        return None
    path = Path(value)
    tree = run_tree_of(launch)
    return path if path.resolve().is_relative_to(tree.resolve()) and path.resolve() != tree.resolve() else None


def _data_dirs(launch: TrainLaunch, cfg: Mapping[str, Any]) -> list[Path]:
    """Directories of the train/eval data inside the run tree (anything else is not mounted)."""
    dirs = []
    for key in ("dataset.train_data_path", "dataset.eval_data_path"):
        path = _inside_run_tree(launch, _get(cfg, key))
        if path is not None:
            dirs.append(path if path.is_dir() else path.parent)
    return dirs


def train_mounts(launch: TrainLaunch, cfg: Mapping[str, Any]) -> list[Mount]:
    """Bind mounts of the training container; data and cache dirs are mounted only inside the run tree."""
    mounts = [
        _identity_mount(launch.model_dir, read_only=True),
        _identity_mount(launch.torchspec_dir, read_only=True),
        _identity_mount(launch.runner_dir, read_only=True),
    ]
    writable = [launch.stage_dir, launch.kernel_cache_dir, *launch.writable]
    cache_dir = _inside_run_tree(launch, _get(cfg, "cache_dir"))
    if cache_dir is not None:
        writable.append(cache_dir)
    read_only = [*([launch.lineage_root] if launch.lineage_root else []), *_data_dirs(launch, cfg), *launch.read_only]
    seen: set[str] = set()
    for path, ro in [(p, False) for p in writable] + [(p, True) for p in read_only]:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        mounts.append(_identity_mount(path, read_only=ro))
    return mounts


def _visible(path: str, mounts: Sequence[Mount]) -> Mount | None:
    """The innermost mount that makes container ``path`` visible, if any."""
    best: Mount | None = None
    for mount in mounts:
        root = mount.container.rstrip("/") or "/"
        if path == root or path.startswith(root + "/"):
            if best is None or len(root) > len(best.container.rstrip("/")):
                best = mount
    return best


def _host_path(path: str, mounts: Sequence[Mount]) -> Path | None:
    mount = _visible(path, mounts)
    if mount is None:
        return None
    return Path(mount.host + path[len(mount.container.rstrip("/")) :])


_READ_KEYS = (
    "model.target_model_path",
    "model.draft_model_config",
    "dataset.train_data_path",
    "dataset.eval_data_path",
    "training.load_path",
)
_WRITE_KEYS = ("output_dir", "cache_dir", "logging.wandb_dir", "model_download_dir")


def config_problems(
    launch: TrainLaunch,
    cfg: Mapping[str, Any],
    mounts: Sequence[Mount],
    *,
    forbidden_roots: Iterable[str | os.PathLike[str]] = (),
) -> list[str]:
    """Launch-level checks of a rendered config against the container that will run it.
    Paths must be visible in the container, GPUs must match the topology, no resume from outside the lineage."""
    problems: list[str] = []
    if _get(cfg, "model.initial_draft_model_path"):
        problems.append("model.initial_draft_model_path must be null: DSpark and DFlash2 drafts are cold-start only")
    if _get(cfg, "training.max_checkpoints") != 0:
        problems.append("training.max_checkpoints must be 0 (TorchSpec rotation deletes the best; Quark retains)")
    prefetch_depth = _get(cfg, "training.prefetch_depth")
    if not isinstance(prefetch_depth, int) or prefetch_depth < 1:
        # QSD_PINNED_H2D pins the batches of TorchSpec's prefetch thread; without it the per-sample
        # host-to-device copy is pageable again and slows down over the run on ROCm.
        problems.append(
            f"training.prefetch_depth must be >= 1, got {prefetch_depth!r} (QSD_PINNED_H2D only covers the "
            "prefetch path)"
        )
    if _get(cfg, "logging.report_to") != "wandb" or _get(cfg, "logging.wandb_mode") != "offline":
        problems.append("logging must be report_to=wandb with wandb_mode=offline (the metrics tee hooks W&B)")
    output_dir = _get(cfg, "output_dir")
    if output_dir != str(launch.stage_dir / "train"):
        problems.append(f"output_dir must be {launch.stage_dir / 'train'} (this stage's train/), got {output_dir!r}")
    target = _get(cfg, "model.target_model_path")
    expected_target = str(launch.model_dir)
    if target != expected_target:
        problems.append(f"model.target_model_path must be {expected_target} (the mounted snapshot), got {target!r}")
    for key in _READ_KEYS:
        value = _get(cfg, key)
        if value in (None, ""):
            if key not in ("training.load_path", "dataset.eval_data_path"):
                problems.append(f"{key} is not set")
            continue
        if not isinstance(value, str) or not value.startswith("/"):
            problems.append(f"{key} must be an absolute path, got {value!r}")
        elif _visible(value, mounts) is None:
            problems.append(f"{key}={value} is not visible inside the training container (no mount covers it)")
    for key in _WRITE_KEYS:
        value = _get(cfg, key)
        if value in (None, ""):
            continue
        if not isinstance(value, str) or not value.startswith("/"):
            problems.append(f"{key} must be an absolute path, got {value!r}")
            continue
        mount = _visible(value, mounts)
        if mount is None or mount.read_only:
            problems.append(f"{key}={value} is not writable inside the training container")
    load_path = _get(cfg, "training.load_path")
    if isinstance(load_path, str) and load_path:
        host = _host_path(load_path, mounts)
        if launch.lineage_root is None:
            problems.append("training.load_path is set but no lineage_root was given to confine it")
        elif host is not None:
            resolved = host.resolve()
            if not resolved.is_relative_to(launch.lineage_root):
                problems.append(
                    f"training.load_path {load_path} resolves outside the lineage root {launch.lineage_root}"
                )
            try:
                target_iter = checkpoints.load_root_target(host)
            except (FileNotFoundError, ValueError) as error:
                problems.append(f"training.load_path {load_path}: {error}")
            else:
                if not target_iter.is_relative_to(launch.lineage_root):
                    problems.append(f"the checkpoint {target_iter} named by {load_path} is outside the lineage root")
                elif _visible(str(target_iter), mounts) is None:
                    problems.append(f"the checkpoint {target_iter} named by {load_path} is not mounted")
    for root in forbidden_roots:
        forbidden = Path(root).resolve()
        for key in _READ_KEYS:
            value = _get(cfg, key)
            host = _host_path(value, mounts) if isinstance(value, str) and value.startswith("/") else None
            if host is not None and host.resolve().is_relative_to(forbidden):
                problems.append(f"{key}={value} reads from {forbidden}, which is never a training input")
    try:
        trainers = world_size_of(cfg)
        extractors = _get(cfg, "inference.inference_num_gpus")
        if isinstance(extractors, int) and trainers + extractors != len(launch.gpus):
            problems.append(
                f"{trainers} trainers + {extractors} extractors need {trainers + extractors} GPUs, "
                f"but the launch assigns {len(launch.gpus)} ({','.join(map(str, launch.gpus))})"
            )
    except TrainLaunchError as error:
        problems.append(str(error))
    if len(set(launch.gpus)) != len(launch.gpus) or any(g < 0 for g in launch.gpus):
        problems.append(f"GPU indices must be distinct and non-negative, got {list(launch.gpus)}")
    if not (launch.runner_dir / SITECUSTOMIZE_RELPATH).is_file():
        problems.append(f"{launch.runner_dir / SITECUSTOMIZE_RELPATH} is missing; the Quark patches would not load")
    if not (launch.torchspec_dir / "torchspec" / "train_entry.py").is_file():
        problems.append(f"{launch.torchspec_dir} is not a TorchSpec checkout")
    return problems


def train_env(launch: TrainLaunch, cfg: Mapping[str, Any]) -> dict[str, str]:
    """Container environment (``CUDA_VISIBLE_DEVICES`` is added by ``docker_run_argv`` from ``gpus``)."""
    wandb_dir = _get(cfg, "logging.wandb_dir")
    env = {
        "RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES": "1",
        "RAY_EXPERIMENTAL_NOSET_HIP_VISIBLE_DEVICES": "1",
        "RAY_EXPERIMENTAL_NOSET_ROCR_VISIBLE_DEVICES": "1",
        # Uncapped, Ray's per-CPU workers miss the raylet registration timeout and ray.init() never returns.
        "RAY_OVERRIDE_RESOURCES": json.dumps({"CPU": launch.ray_cpus}),
        # Ray folds lines that differ only in numbers ("rank=0", "rank=1") into one.
        "RAY_DEDUP_LOGS": "0",
        "MC_STORE_MEMCPY": "0",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "TORCHINDUCTOR_CACHE_DIR": str(launch.kernel_cache_dir / "inductor"),
        "TRITON_CACHE_DIR": str(launch.kernel_cache_dir / "triton"),
        "PYTHONPATH": prepend_pythonpath(
            launch.image_pythonpath, str(launch.runner_dir / "python"), str(launch.torchspec_dir)
        ),
        "PYTHONUNBUFFERED": "1",
        "QSD_SITECUSTOMIZE": "1",
        "QSD_METRICS_JSONL": str(launch.metrics_path),
        "QSD_EVENTS_JSONL": str(launch.events_path),
        "QSD_RAY_AMD_USE_CUDA_VISIBLE_DEVICES": "1",
        # gfx950: the automatic-dynamic flex_attention recompile faults in backward.
        "QSD_FLEX_DYNAMIC": "1",
        # ROCm: pageable H2D copies slow down over a run; pin the prefetched batches (data time stays flat).
        "QSD_PINNED_H2D": "1",
        # A non-finite extracted sample is neutralized instead of making its whole step non-finite.
        "QSD_NONFINITE_GUARD": "1",
        # The DFlash2 CE/L1 observable the quick verdict and the L1 rule read.
        **({"QSD_DFLASH2_COMPONENTS": "1"} if launch.identity.method == "dflash2" else {}),
        "WANDB_MODE": "offline",
        "WANDB_DIR": str(wandb_dir) if isinstance(wandb_dir, str) and wandb_dir else str(launch.stage_dir / "wandb"),
        "HF_HUB_OFFLINE": "1",
        # numba otherwise caches next to its sources inside the image.
        "NUMBA_CACHE_DIR": str(launch.kernel_cache_dir / "numba"),
        # Per-role/per-rank TorchSpec log files: evidence that does not depend on Ray's log forwarding.
        "TORCHSPEC_LOG_DIR": str(launch.stage_dir / "logs" / f"torchspec-{launch.attempt:02d}"),
        **dict(DEFAULT_ENV),
    }
    for key, value in launch.extra_env:
        if key in RESERVED_ENV:
            raise TrainLaunchError(f"extra_env may not set {key}: the training container fixes it")
        env[key] = value
    return env


def required_markers(env: Mapping[str, str]) -> tuple[str, ...]:
    """Log lines a launch with ``env`` must print: the always-on patches plus every armed opt-in patch."""
    return ALWAYS_REQUIRED_MARKERS + tuple(marker for key, marker in PATCH_MARKERS if env.get(key) == "1")


def stage_labels(launch: TrainLaunch) -> dict[str, str]:
    """Labels that tie the training container to its stage directory, lineage and attempt."""
    labels = {LABEL_STAGE_DIR: str(launch.stage_dir), LABEL_ATTEMPT: str(launch.attempt)}
    if launch.stage_dir.parent.name == "stages":
        labels[LABEL_LINEAGE] = launch.stage_dir.parent.parent.name
    return labels


def build_train_argv(launch: TrainLaunch, cfg: Mapping[str, Any]) -> list[str]:
    """The ``docker run`` command line of the training container (pure; nothing is started)."""
    if _get(apply_overrides({}, launch.overrides), "model.initial_draft_model_path"):
        raise TrainLaunchError("overrides may not warm-start the draft (model.initial_draft_model_path)")
    command = ["-m", "torchspec.train_entry", "--config", str(launch.config_path), *launch.overrides]
    return docker_run_argv(
        launch.identity,
        TRAIN_ROLE,
        launch.image,
        command=command,
        entrypoint="python3",
        gpus=list(launch.gpus),
        render_gid=launch.render_gid,
        mounts=train_mounts(launch, cfg),
        env=train_env(launch, cfg),
        network="host",
        workdir=str(launch.stage_dir),
        extra_args=[
            *EXTRA_DOCKER_ARGS,
            *(item for key, value in sorted(stage_labels(launch).items()) for item in ("--label", f"{key}={value}")),
        ],
    )


# --------------------------------------------------------------------------- container control


@dataclass(frozen=True)
class TrainContainer:
    """A started (or re-attached) training container."""

    name: str
    container_id: str
    launch: TrainLaunch
    kind: LaunchKind
    started_at: float
    #: ``(iteration, global_step)`` of the checkpoint a crash resume loads (verified after the run).
    resume_from: tuple[int, int] | None = None
    #: True when this process did not launch it: re-attached to it running, or adopted it finished.
    attached: bool = False


def _utc(moment: float) -> str:
    return datetime.fromtimestamp(moment, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _append_record(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True, default=str) + "\n")


def launch_records_path(stage_dir: str | os.PathLike[str]) -> Path:
    """``<stage>/logs/train_launches.jsonl``: one ``start`` and one ``finish`` record per attempt."""
    return Path(stage_dir) / "logs" / "train_launches.jsonl"


def start_train_container(
    launch: TrainLaunch,
    *,
    runner: CommandRunner = run_command,
    forbidden_roots: Iterable[str | os.PathLike[str]] = (),
    clock: Callable[[], float] = time.time,
) -> TrainContainer:
    """Validate the stage config against the container and start it detached (raises with every problem found)."""
    cfg = effective_config(launch)
    kind = launch_kind(cfg)
    mounts = train_mounts(launch, cfg)
    problems = config_problems(launch, cfg, mounts, forbidden_roots=forbidden_roots)
    resume_from: tuple[int, int] | None = None
    if kind == "resume":
        resume_problems, resume_status = _resume_problems(launch, cfg)
        problems += resume_problems
        if resume_status is not None and resume_status.global_step is not None:
            resume_from = (resume_status.iteration, resume_status.global_step)
    if problems:
        raise TrainLaunchError(f"refusing to start {launch.container_name}:\n  - " + "\n  - ".join(problems))
    for directory in (
        launch.stage_dir / "logs",
        launch.kernel_cache_dir / "inductor",
        launch.kernel_cache_dir / "triton",
    ):
        directory.mkdir(parents=True, exist_ok=True)
    for mount in mounts:
        if not Path(mount.host).exists():
            if mount.read_only:
                raise TrainLaunchError(f"read-only mount source {mount.host} does not exist")
            Path(mount.host).mkdir(parents=True, exist_ok=True)  # Docker would create it root-owned
    state = inspect_container(launch.container_name, runner=runner)
    if state is not None and state.running:
        raise TrainLaunchError(
            f"{launch.container_name} is still running; stop it before launching attempt {launch.attempt}"
        )
    ensure_name_available(launch.container_name, launch.identity, runner=runner)
    argv = build_train_argv(launch, cfg)
    started = clock()
    result = runner(argv).check(f"launching {launch.container_name}")
    container_id = result.stdout.strip().splitlines()[-1] if result.stdout.strip() else launch.container_name
    _append_record(
        launch_records_path(launch.stage_dir),
        {
            "event": _START_RECORD,
            "attempt": launch.attempt,
            "kind": kind,
            "utc": _utc(started),
            "started_at": started,
            "container": launch.container_name,
            "container_id": container_id,
            "run_id": launch.identity.run_id,
            "image": launch.image,
            "gpus": list(launch.gpus),
            "config_path": str(launch.config_path),
            "config_sha256": checkpoints.file_sha256(launch.config_path),
            "sitecustomize_sha256": sitecustomize_sha256(launch.runner_dir),
            "overrides": list(launch.overrides),
            "extra_env": dict(launch.extra_env),
            "resume_from": None if resume_from is None else list(resume_from),
            "log_path": str(launch.log_path),
            "argv": argv,
        },
    )
    logger.info(
        "launched %s (%s, attempt %d) on GPUs %s; log %s",
        launch.container_name,
        kind,
        launch.attempt,
        ",".join(map(str, launch.gpus)),
        launch.log_path,
    )
    return TrainContainer(launch.container_name, container_id, launch, kind, started, resume_from=resume_from)


def read_launch_records(stage_dir: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """The ``start``/``finish`` records of a stage's attempts, oldest first (unparseable lines skipped)."""
    path = launch_records_path(stage_dir)
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


def running_train_containers(user: str, method: str, *, runner: CommandRunner = run_command) -> list[ContainerState]:
    """Every running training container of ``user`` and ``method`` (checked by labels), whatever its run id."""
    result = runner(
        [
            "docker",
            "ps",
            "-q",
            "--no-trunc",
            "--filter",
            f"label={LABEL_OWNER}={user}",
            "--filter",
            f"label={LABEL_METHOD}={method}",
            "--filter",
            f"label={LABEL_ROLE}={TRAIN_ROLE}",
        ]
    ).check("docker ps")
    found = []
    for container_id in (line.strip() for line in result.stdout.splitlines()):
        if not container_id:
            continue
        state = inspect_container(container_id, runner=runner)
        if state is None or not state.running:
            continue
        labels = state.labels
        if (
            labels.get(LABEL_OWNER) == user
            and labels.get(LABEL_METHOD) == method
            and labels.get(LABEL_ROLE) == TRAIN_ROLE
        ):
            found.append(state)
    return found


def container_identity(state: ContainerState) -> RunIdentity:
    """The :class:`RunIdentity` a labelled container was launched with (for label-guarded stops)."""
    labels = state.labels
    return RunIdentity(
        user=labels.get(LABEL_OWNER, ""), method=labels.get(LABEL_METHOD, ""), run_id=labels.get(LABEL_RUN_ID, "")
    )


def attach_train_container(launch: TrainLaunch, state: ContainerState, record: Mapping[str, Any]) -> TrainContainer:
    """Wrap a training container of this stage (found by its labels) as this process's attempt.
    An exited one is adopted and verified like any other; its ``record`` must name the same container and attempt."""
    problems = []
    if record.get("event") != _START_RECORD or record.get("container_id") not in (state.id, state.name):
        problems.append(f"the stage's last start record names {record.get('container_id')!r}, not {state.id[:12]}")
    if not launch.identity.owns(state.labels) or state.labels.get(LABEL_ROLE) != TRAIN_ROLE:
        problems.append(f"{state.name} does not carry this attempt's owner/run-id/role labels")
    if state.labels.get(LABEL_STAGE_DIR) != str(launch.stage_dir):
        problems.append(f"{state.name} runs stage {state.labels.get(LABEL_STAGE_DIR)!r}, not {launch.stage_dir}")
    if int(record.get("attempt", -1)) != launch.attempt:
        problems.append(f"attempt {launch.attempt} does not match the start record's {record.get('attempt')!r}")
    if problems:
        raise TrainLaunchError("refusing to attach:\n  - " + "\n  - ".join(problems))
    kind = record.get("kind")
    if kind not in ("fresh", "resume"):
        kind = launch_kind(effective_config(launch))
    started = record.get("started_at")
    if not isinstance(started, int | float):
        stamp = str(record.get("utc", ""))
        started = datetime.strptime(stamp, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC).timestamp() if stamp else 0.0
    resume_from = record.get("resume_from")
    logger.warning(
        "%s %s (%s, attempt %d, started %s)",
        "attaching to" if state.running else "adopting the finished",
        state.name,
        kind,
        launch.attempt,
        record.get("utc"),
    )
    return TrainContainer(
        name=state.name,
        container_id=state.id,
        launch=launch,
        kind=kind,
        started_at=float(started),
        resume_from=None if not resume_from else (int(resume_from[0]), int(resume_from[1])),
        attached=True,
    )


def stop_train_container(
    container: str,
    identity: RunIdentity,
    *,
    reason: str = "",
    kill: bool = False,
    timeout_s: int = DEFAULT_STOP_TIMEOUT_S,
    require_running: bool = False,
    runner: CommandRunner = run_command,
) -> str:
    """Stop (``docker stop``) or kill (SIGKILL) this run's training container; return what was done.
    Only a container whose owner, run-id and ``train`` role labels match ``identity`` is touched; its logs are kept.
    An already exited container is reported as such; with ``require_running`` that raises."""
    state = inspect_container(container, runner=runner)
    if state is None:
        if require_running:
            raise ContainerNotRunningError(
                f"container {container} not found (already removed): there was nothing left to stop", exit_code=None
            )
        return f"container {container} not found (already removed)"
    if not identity.owns(state.labels) or state.labels.get(LABEL_ROLE) != TRAIN_ROLE:
        raise ForeignContainerError(
            f"refusing to stop {state.name or container}: its labels {dict(state.labels)} do not mark it as this "
            f"run's training container ({identity.user!r}, {identity.run_id!r})"
        )
    if not state.running:
        if require_running:
            raise ContainerNotRunningError(
                f"container {state.name} had already exited (exit code {state.exit_code}): there was nothing left "
                "to stop",
                exit_code=state.exit_code,
            )
        return f"container {state.name} already stopped (exit code {state.exit_code})"
    why = f" ({reason})" if reason else ""
    if kill:
        result = runner(["docker", "kill", "--signal", "KILL", state.id])
        delayed = _confirm_delayed_exit(result, state, f"docker kill {state.name}", runner=runner)
        logger.warning("killed %s%s%s", state.name, why, delayed)
        return f"killed {state.name} with SIGKILL{why}{delayed}"
    result = runner(["docker", "stop", "-t", str(int(timeout_s)), state.id], timeout=timeout_s + 60)
    delayed = _confirm_delayed_exit(result, state, f"docker stop {state.name}", runner=runner)
    logger.warning("stopped %s%s%s", state.name, why, delayed)
    return f"stopped {state.name} (docker stop -t {int(timeout_s)}){why}{delayed}"


#: The daemon's answer when it delivered the signal but missed the exit event (a GPU container still freeing VRAM).
DOCKER_NO_EXIT_EVENT = "did not receive an exit event"
#: How long to wait for that container to actually exit before the stop counts as failed.
DELAYED_EXIT_WAIT_S = 180.0
DELAYED_EXIT_POLL_S = 2.0


def _confirm_delayed_exit(
    result: CommandResult,
    state: ContainerState,
    what: str,
    *,
    runner: CommandRunner,
    wait_s: float | None = None,
    poll_s: float | None = None,
    clock: Callable[[], float] | None = None,
    sleep: Callable[[float], None] | None = None,
) -> str:
    """Accept a kill/stop whose exit event the daemon missed; any other failure raises :class:`CommandError`."""
    if result.ok:
        return ""
    if DOCKER_NO_EXIT_EVENT not in f"{result.stderr}\n{result.stdout}":
        result.check(what)
    clock = clock or time.monotonic
    sleep = sleep or time.sleep
    poll_s = DELAYED_EXIT_POLL_S if poll_s is None else poll_s
    deadline = clock() + (DELAYED_EXIT_WAIT_S if wait_s is None else wait_s)
    while True:
        current = inspect_container(state.id, runner=runner)
        if current is None or not current.running:
            code = None if current is None else current.exit_code
            logger.warning("%s: the daemon missed the exit event, but the container exited (exit code %s)", what, code)
            return f"; the daemon missed the exit event, the container exited with code {code}"
        if clock() >= deadline:
            result.check(what)
        sleep(poll_s)


class _Popen(Protocol):
    stdout: IO[bytes] | None

    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...

    def terminate(self) -> None: ...


class LogFollower:
    """``docker logs -f`` of a container copied byte for byte to a file in a background thread.
    ``restart=True`` re-attaches to a running container and keeps the earlier copy as ``<log>.attach<k>``."""

    def __init__(
        self,
        container: str,
        log_path: str | os.PathLike[str],
        *,
        on_line: Callable[[str], None] | None = None,
        popen: Callable[..., _Popen] = subprocess.Popen,
        echo: IO[str] | None = None,
        restart: bool = False,
    ) -> None:
        self.container = container
        self.log_path = Path(log_path)
        self.on_line = on_line
        self.echo = echo
        self.restart = restart
        self._popen = popen
        self._process: _Popen | None = None
        self._thread: threading.Thread | None = None
        self.lines = 0

    def start(self) -> LogFollower:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.restart and self.log_path.exists():
            index = 1
            while self.log_path.with_name(f"{self.log_path.name}.attach{index}").exists():
                index += 1
            self.log_path.rename(self.log_path.with_name(f"{self.log_path.name}.attach{index}"))
        self._process = self._popen(
            ["docker", "logs", "-f", self.container], stdout=subprocess.PIPE, stderr=subprocess.STDOUT
        )
        self._thread = threading.Thread(target=self._pump, name=f"logs-{self.container}", daemon=True)
        self._thread.start()
        return self

    def _pump(self) -> None:
        assert self._process is not None and self._process.stdout is not None
        stream = self._process.stdout
        pending = b""
        with self.log_path.open("ab") as sink:
            while True:
                read1 = getattr(stream, "read1", None)
                chunk = read1(65536) if callable(read1) else stream.read(65536)
                if not chunk:
                    break
                sink.write(chunk)
                sink.flush()
                pending += chunk
                *complete, pending = re.split(rb"[\r\n]", pending)
                self._emit(complete)
            if pending:
                self._emit([pending])

    def _emit(self, raw_lines: Iterable[bytes]) -> None:
        for raw in raw_lines:
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace")
            self.lines += 1
            if self.echo is not None:
                self.echo.write(line + "\n")
            if self.on_line is not None:
                try:
                    self.on_line(line)
                except Exception as error:  # noqa: BLE001 - a callback bug must not stop the log copy
                    logger.warning("log callback failed: %s", error)

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the copy to finish; True when it did."""
        if self._thread is None:
            return True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def stop(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()


# --------------------------------------------------------------------------- resume wiring


def _resume_problems(
    launch: TrainLaunch, cfg: Mapping[str, Any]
) -> tuple[list[str], checkpoints.CheckpointStatus | None]:
    """A crash resume reloads this stage's own tracker target, which must be complete."""
    problems = []
    load_path = _get(cfg, "training.load_path")
    if load_path != str(launch.checkpoints_root):
        problems.append(
            f"a crash resume must load this stage's own checkpoints ({launch.checkpoints_root}), not {load_path!r}"
        )
    status = None
    try:
        status = checkpoints.require_resumable(launch.checkpoints_root)
    except (checkpoints.IncompleteCheckpointError, ValueError) as error:
        problems.append(str(error))
    else:
        logger.info("resuming from %s (global_step %s)", status.path, status.global_step)
    return problems, status


def resume_overrides(stage_dir: str | os.PathLike[str]) -> tuple[str, ...]:
    """TorchSpec dotlist overrides that turn a stage's own config into a crash resume (config stays byte-identical)."""
    root = Path(stage_dir).resolve() / "train" / "checkpoints"
    checkpoints.require_resumable(root)
    return (f"training.load_path={root}", "training.continual_training=false")


def launch_kind_for_plan(plan: Any) -> LaunchKind:
    """Map a ``lineage.StagePlan`` onto the launch kind (fresh or resume) its config must produce."""
    return "resume" if getattr(plan, "load_path", None) is not None else "fresh"


# --------------------------------------------------------------------------- post-run verification


@dataclass(frozen=True)
class TrainingVerification:
    kind: LaunchKind
    problems: tuple[str, ...]
    facts: Mapping[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.problems

    def raise_for_problems(self) -> TrainingVerification:
        if self.problems:
            raise TrainingVerificationError(
                f"training {self.kind} attempt failed verification:\n  - " + "\n  - ".join(self.problems)
            )
        return self


def scan_training_log(
    lines: Iterable[str],
    *,
    kind: LaunchKind,
    world_size: int,
    expect_completed: bool,
    sitecustomize_sha256: str | None = None,
    benign_patterns: Sequence[str] = (),
    required: Sequence[str] = ALWAYS_REQUIRED_MARKERS,
    expected_resume_step: int | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """Check one attempt's log; return ``(problems, facts)``.
    ``required`` are the patch markers it must print; ``expected_resume_step`` the checkpoint step a resume must name."""
    problems: list[str] = []
    found: set[str] = set()
    fatal: list[str] = []
    restore_ranks: dict[int, tuple[int, int]] = {}
    armed_digests: set[str] = set()
    resuming = starting = prepared = None
    markers = set(
        tuple(required)
        + ALWAYS_REQUIRED_MARKERS
        + RESUME_REQUIRED_MARKERS
        + FRESH_FORBIDDEN_MARKERS
        + COMPLETION_MARKERS
    )
    fatal_patterns = (
        *watchdog.FORBIDDEN_LOG_PATTERNS,
        *watchdog.GPU_FAULT_PATTERNS,
        *watchdog.QSD_FAILURE_PATTERNS,
    )
    completed = False
    for number, line in enumerate(lines, start=1):
        if any(pattern in line for pattern in benign_patterns):
            continue
        for marker in markers:
            if marker in line:
                found.add(marker)
        completed = completed or watchdog.COMPLETION_MARKER in line
        # Ray tears its actors down after the loop finishes; those deaths (and teardown crashes) are not failures.
        patterns = (
            fatal_patterns
            if completed
            else (*fatal_patterns, *watchdog.RAY_DEATH_PATTERNS, *watchdog.PROCESS_CRASH_PATTERNS)
        )
        for pattern in patterns:
            if pattern in line and len(fatal) < 20:
                fatal.append(f"line {number}: {pattern!r} in {line.strip()[:300]!r}")
                break
        if (match := _RESTORE_RE.search(line)) is not None:
            restore_ranks[int(match.group(3))] = (int(match.group(1)), int(match.group(2)))
        if (match := _ARMED_RE.search(line)) is not None:
            armed_digests.add(match.group(1))
        if resuming is None and (match := _RESUMING_RE.search(line)) is not None:
            resuming = int(match.group(1))
        if starting is None and (match := _STARTING_RE.search(line)) is not None:
            starting = (int(match.group(3)), int(match.group(4)))
        if prepared is None and (match := _PREPARED_RE.search(line)) is not None:
            prepared = int(match.group(2) or 0)
    problems += [f"forbidden log line at {item}" for item in fatal]
    missing_always = [m for m in required if m not in found]
    if missing_always:
        problems.append(
            f"missing {missing_always}: the Quark sitecustomize did not run or did not arm its patches (check "
            "PYTHONPATH=<runner_dir>/python, QSD_SITECUSTOMIZE=1 and the QSD_* switches)"
        )
    if sitecustomize_sha256 is not None and armed_digests and armed_digests != {sitecustomize_sha256}:
        problems.append(f"the container loaded sitecustomize {sorted(armed_digests)}, expected {sitecustomize_sha256}")
    expected_ranks = set(range(world_size))
    if kind == "fresh":
        problems += [
            f"a fresh start printed {m!r}: it must not load anything" for m in FRESH_FORBIDDEN_MARKERS if m in found
        ]
    elif kind == "resume":
        problems += [f"resume did not print {m!r}" for m in RESUME_REQUIRED_MARKERS if m not in found]
        if set(restore_ranks) != expected_ranks:
            problems.append(
                f"'[qsd] adamw-restore ok' seen for ranks {sorted(restore_ranks)}, expected {sorted(expected_ranks)}: "
                "the AdamW moments were not proven restored on every rank"
            )
        if "[qsd] adamw-fresh" in found:
            problems.append("a resume printed '[qsd] adamw-fresh': it started with an empty optimizer")
        if resuming is not None:
            stale = [rank for rank, (_, step) in restore_ranks.items() if step > resuming]
            if stale:
                problems.append(f"AdamW step exceeds the resumed global step {resuming} on ranks {stale}")
            if expected_resume_step is not None and resuming != expected_resume_step:
                problems.append(
                    f"the resume restarted from step {resuming}, but the checkpoint it was launched from is at "
                    f"global_step {expected_resume_step}"
                )
            if starting is not None and prepared is not None:
                steps_per_epoch, global_batch = starting
                expected_skip = (resuming % steps_per_epoch) * global_batch if steps_per_epoch else 0
                if prepared != expected_skip:
                    problems.append(
                        f"resume skipped {prepared} samples, expected (step {resuming} % {steps_per_epoch}) x "
                        f"{global_batch} = {expected_skip}"
                    )
            else:
                problems.append(
                    "resume printed no 'Starting: ...'/'Prepared dataset (...)' lines to check the data skip"
                )
    if expect_completed:
        problems += [f"run did not print {m!r}" for m in COMPLETION_MARKERS if m not in found]
    facts = {
        "markers": sorted(found),
        "adamw_restore": {str(rank): {"n_states": n, "step": s} for rank, (n, s) in sorted(restore_ranks.items())},
        "sitecustomize_sha256": sorted(armed_digests),
        "resumed_from_step": resuming,
        "steps_per_epoch_and_gbs": starting,
        "first_prepared_skip": prepared,
    }
    return problems, facts


def scan_events(path: str | os.PathLike[str], *, kind: LaunchKind, world_size: int) -> tuple[list[str], dict[str, Any]]:
    """Cross-check the structured ``[qsd]`` events of one attempt (written by the sitecustomize)."""
    target = Path(path)
    if not target.is_file():
        return [f"no patch events at {target}: QSD_EVENTS_JSONL was not written"], {}
    events = [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    problems = [f"patch event failed: {e}" for e in events if e.get("status") == "failed"]
    wanted = "adamw-restore" if kind == "resume" else None
    ranks = sorted({int(e.get("rank", -1)) for e in events if e.get("event") == wanted and e.get("status") == "ok"})
    if wanted is not None and ranks != list(range(world_size)):
        problems.append(f"{wanted} events for ranks {ranks}, expected {list(range(world_size))}")
    if kind == "fresh" and any(e.get("event") in ("adamw-restore", "adamw-fresh") for e in events):
        problems.append("a fresh start recorded an AdamW restore/fresh event")
    return problems, {"events": len(events), "ok_ranks": ranks}


_FINGERPRINT_KEYS = ("model_sha256", "fp32_master_sha256", "adam_sha256")


def read_fingerprints(paths: Iterable[str | os.PathLike[str]]) -> list[dict[str, Any]]:
    """Rank-0 ``fingerprint`` events (the ones carrying hashes) from ``QSD_EVENTS_JSONL`` files."""
    found = []
    for path in paths:
        target = Path(path)
        if not target.is_file():
            continue
        for line in target.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if isinstance(event, dict) and event.get("event") == "fingerprint" and event.get("model_sha256"):
                found.append(event)
    return found


def _saved_at(fingerprints: Sequence[Mapping[str, Any]], global_step: int | None) -> Mapping[str, Any] | None:
    saves = [
        f
        for f in fingerprints
        if str(f.get("tag", "")).startswith("after-save")
        and global_step is not None
        and f.get("global_step") == global_step
    ]
    return saves[-1] if saves else None


def saved_fingerprint(stage_dir: str | os.PathLike[str], global_step: int | None) -> Mapping[str, Any] | None:
    """The rank-0 after-save fingerprint of ``global_step`` any attempt of the stage recorded, if any."""
    return _saved_at(read_fingerprints(sorted((Path(stage_dir) / "logs").glob("qsd_events-*.jsonl"))), global_step)


def scan_fingerprints(
    *,
    stage_dir: str | os.PathLike[str],
    kind: LaunchKind,
    events_path: str | os.PathLike[str],
) -> tuple[list[str], dict[str, Any]]:
    """Prove exact restores from the fingerprints: a resume matches an earlier after-save hash of this stage."""
    stage = Path(stage_dir)
    mine = read_fingerprints([events_path])
    loads = [f for f in mine if f.get("tag") == "after-load"]
    facts: dict[str, Any] = {"fingerprints": len(mine)}
    if kind == "fresh":
        return [], facts
    if not loads:
        return [f"no after-load fingerprint in {events_path}: run with QSD_FINGERPRINT=1 to prove the restore"], facts
    loaded = loads[-1]
    facts["after_load"] = {k: loaded.get(k) for k in ("global_step", "adam_states", *_FINGERPRINT_KEYS)}
    problems: list[str] = []
    earlier = [
        p for p in sorted((stage / "logs").glob("qsd_events-*.jsonl")) if p.resolve() != Path(events_path).resolve()
    ]
    saved = _saved_at(read_fingerprints(earlier), loaded.get("global_step"))
    source = "an earlier attempt of this stage"
    if saved is None:
        problems.append(
            f"no after-save fingerprint from {source} matches the loaded step; the exact restore is unproven"
        )
        return problems, facts
    differing = [key for key in _FINGERPRINT_KEYS if saved.get(key) != loaded.get(key)]
    if differing:
        problems.append(
            f"the loaded state differs from {source} in {differing}: weights/masters/moments were not restored exactly"
        )
    facts["matched"] = {"source": source, "tag": saved.get("tag"), "keys": list(_FINGERPRINT_KEYS)}
    return problems, facts


def scan_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    kind: LaunchKind,
    since: float,
    expect_completed: bool,
    max_consecutive_skipped: int = 3,
) -> tuple[list[str], dict[str, Any]]:
    """Check the metrics this attempt logged (``_timestamp >= since``) and its LR continuity."""
    problems: list[str] = []
    mine = [r for r in records if (watchdog._number(r.get("_timestamp")) or 0.0) >= since]
    earlier = [r for r in records if (watchdog._number(r.get("_timestamp")) or 0.0) < since]
    state = watchdog.WatchdogState(
        watchdog.WatchdogConfig(max_consecutive_skipped=max_consecutive_skipped), start_time=since
    )
    for record in mine:
        alert = state.observe_metric(record, since)
        if alert is not None:
            problems.append(f"metrics: {alert.message}")
            break
    train = [r for r in mine if watchdog.train_step_of(r) is not None]
    if expect_completed and not train:
        problems.append("metrics.jsonl holds no training step of this attempt: the metrics tee did not run")
    lr_mismatches = []
    if kind == "resume":
        previous = {
            r.get("train/global_step"): r.get("train/lr") for r in earlier if r.get("train/global_step") is not None
        }
        for record in train:
            step, lr = record.get("train/global_step"), record.get("train/lr")
            old = previous.get(step)
            if isinstance(old, int | float) and isinstance(lr, int | float) and not math.isclose(old, lr, rel_tol=1e-9):
                lr_mismatches.append((step, old, lr))
        if lr_mismatches:
            problems.append(
                f"LR after resume differs from the original run at replayed steps {lr_mismatches[:5]}: the scheduler "
                "state was not restored"
            )
    facts = {
        "train_records": len(train),
        "first_global_step": None if not train else train[0].get("train/global_step"),
        "last_global_step": None if not train else train[-1].get("train/global_step"),
        "skipped_total": state.skipped_total,
        "max_skip_streak": state.max_skip_streak,
        "lr_checked_steps": 0 if kind != "resume" else len(train),
    }
    return problems, facts


def verify_training_run(
    *,
    stage_dir: str | os.PathLike[str],
    log_path: str | os.PathLike[str],
    kind: LaunchKind,
    world_size: int,
    expect_completed: bool,
    num_train_steps: int | None = None,
    events_path: str | os.PathLike[str] | None = None,
    since: float = 0.0,
    sitecustomize_sha256: str | None = None,
    benign_patterns: Sequence[str] = (),
    require_fingerprints: bool = False,
    required: Sequence[str] = ALWAYS_REQUIRED_MARKERS,
    expected_resume_step: int | None = None,
) -> TrainingVerification:
    """Post-run checks of one attempt: log markers, patch events, checkpoints and metrics.
    ``kind`` is fresh or resume; ``expect_completed`` is False while it still runs; ``since`` bounds the metrics."""
    stage = Path(stage_dir)
    problems: list[str] = []
    facts: dict[str, Any] = {"kind": kind}
    log = Path(log_path)
    if not log.is_file():
        problems.append(f"training log {log} does not exist")
    else:
        with log.open(encoding="utf-8", errors="replace") as handle:
            log_problems, facts["log"] = scan_training_log(
                handle,
                kind=kind,
                world_size=world_size,
                expect_completed=expect_completed,
                sitecustomize_sha256=sitecustomize_sha256,
                benign_patterns=benign_patterns,
                required=required,
                expected_resume_step=expected_resume_step,
            )
        problems += log_problems
    if events_path is not None:
        event_problems, facts["events"] = scan_events(events_path, kind=kind, world_size=world_size)
        problems += event_problems
        if require_fingerprints:
            fingerprint_problems, facts["fingerprints"] = scan_fingerprints(
                stage_dir=stage, kind=kind, events_path=events_path
            )
            problems += fingerprint_problems
    root = stage / "train" / "checkpoints"
    if expect_completed:
        try:
            final = checkpoints.require_resumable(root)
        except (checkpoints.IncompleteCheckpointError, ValueError) as error:
            problems.append(f"final checkpoint: {error}")
        else:
            facts["final_checkpoint"] = final.to_dict()
            if num_train_steps is not None and final.global_step != num_train_steps:
                problems.append(
                    f"final checkpoint {final.path.name} is at global_step {final.global_step}, expected {num_train_steps}"
                )
    facts["complete_checkpoints"] = [s.path.name for s in checkpoints.list_checkpoints(root) if s.complete]
    metric_problems, facts["metrics"] = scan_metrics(
        watchdog.read_metrics(stage / "metrics.jsonl"), kind=kind, since=since, expect_completed=expect_completed
    )
    problems += metric_problems
    return TrainingVerification(kind=kind, problems=tuple(problems), facts=facts)


def verify_attempt(
    container: TrainContainer,
    *,
    expect_completed: bool,
    num_train_steps: int | None = None,
) -> TrainingVerification:
    """:func:`verify_training_run` with everything the attempt's own launch determines (env, markers, resume step)."""
    launch = container.launch
    cfg = effective_config(launch)
    env = train_env(launch, cfg)
    return verify_training_run(
        stage_dir=launch.stage_dir,
        log_path=launch.log_path,
        kind=container.kind,
        world_size=world_size_of(cfg),
        expect_completed=expect_completed,
        num_train_steps=num_train_steps,
        events_path=launch.events_path,
        since=container.started_at,
        sitecustomize_sha256=sitecustomize_sha256(launch.runner_dir),
        require_fingerprints=env.get("QSD_FINGERPRINT") == "1",
        required=required_markers(env),
        expected_resume_step=None if container.resume_from is None else container.resume_from[1],
    )


# --------------------------------------------------------------------------- observers


class AttemptObserver(Protocol):
    """Polled with the watchdog of every supervised attempt; failures are recorded and never stop a healthy run."""

    def poll(self, container: TrainContainer, state: watchdog.WatchdogState) -> None: ...


# --------------------------------------------------------------------------- one attempt end to end


@dataclass(frozen=True)
class AttemptResult:
    container: TrainContainer
    exit_code: int | None
    watchdog: watchdog.WatchdogOutcome | None
    verification: TrainingVerification

    @property
    def ok(self) -> bool:
        no_alert = self.watchdog is None or self.watchdog.status != "alert"
        return self.exit_code == 0 and no_alert and self.verification.ok


def refuse_on_unacknowledged_alert(alert_path: str | os.PathLike[str]) -> None:
    """Raise :class:`TrainLaunchError` while ``ALERT.json`` holds an alert nobody has resolved yet."""
    existing = watchdog.read_alert(alert_path)
    if existing is not None:
        raise TrainLaunchError(
            f"{alert_path} holds an unacknowledged watchdog alert ({existing.get('rule')}: {existing.get('message')}); "
            "resolve it and delete the file before launching or attaching again"
        )


def run_training_attempt(
    launch: TrainLaunch,
    *,
    alert_path: str | os.PathLike[str],
    watchdog_config: watchdog.WatchdogConfig | None = None,
    gpu_probe: watchdog.GpuProbe | None = None,
    check_gpu_load: bool = True,
    disk_path: str | os.PathLike[str] | None = None,
    expect_completed: bool = True,
    num_train_steps: int | None = None,
    forbidden_roots: Iterable[str | os.PathLike[str]] = (),
    runner: CommandRunner = run_command,
    popen: Callable[..., _Popen] = subprocess.Popen,
    poll_interval_s: float = 30.0,
    echo: IO[str] | None = None,
    on_checkpoint: watchdog.CheckpointHook | None = None,
    observers: Sequence[AttemptObserver] = (),
) -> AttemptResult:
    """Launch, tee the log, watch, wait, and verify one attempt of a stage.
    Refuses an unacknowledged ``ALERT.json``; on an alert the watchdog stops the container (label-guarded).
    If watching is interrupted the container keeps running."""
    refuse_on_unacknowledged_alert(alert_path)
    container = start_train_container(launch, runner=runner, forbidden_roots=forbidden_roots)
    return supervise_training_attempt(
        container,
        alert_path=alert_path,
        watchdog_config=watchdog_config,
        gpu_probe=gpu_probe,
        check_gpu_load=check_gpu_load,
        disk_path=disk_path,
        expect_completed=expect_completed,
        num_train_steps=num_train_steps,
        runner=runner,
        popen=popen,
        poll_interval_s=poll_interval_s,
        echo=echo,
        on_checkpoint=on_checkpoint,
        observers=observers,
    )


def attach_training_attempt(
    launch: TrainLaunch,
    state: ContainerState,
    record: Mapping[str, Any],
    *,
    alert_path: str | os.PathLike[str],
    watchdog_config: watchdog.WatchdogConfig | None = None,
    gpu_probe: watchdog.GpuProbe | None = None,
    check_gpu_load: bool = True,
    disk_path: str | os.PathLike[str] | None = None,
    expect_completed: bool = True,
    num_train_steps: int | None = None,
    runner: CommandRunner = run_command,
    popen: Callable[..., _Popen] = subprocess.Popen,
    poll_interval_s: float = 30.0,
    echo: IO[str] | None = None,
    on_checkpoint: watchdog.CheckpointHook | None = None,
    observers: Sequence[AttemptObserver] = (),
) -> AttemptResult:
    """Re-attach to a still running training container (``launch`` carries its identity and attempt).
    Log, watchdog, wait and verification are those of :func:`run_training_attempt`; refuses an unacknowledged ``ALERT.json``."""
    refuse_on_unacknowledged_alert(alert_path)
    container = attach_train_container(launch, state, record)
    return supervise_training_attempt(
        container,
        alert_path=alert_path,
        watchdog_config=watchdog_config,
        gpu_probe=gpu_probe,
        check_gpu_load=check_gpu_load,
        disk_path=disk_path,
        expect_completed=expect_completed,
        num_train_steps=num_train_steps,
        runner=runner,
        popen=popen,
        poll_interval_s=poll_interval_s,
        echo=echo,
        on_checkpoint=on_checkpoint,
        observers=observers,
    )


def supervise_training_attempt(
    container: TrainContainer,
    *,
    alert_path: str | os.PathLike[str],
    watchdog_config: watchdog.WatchdogConfig | None = None,
    gpu_probe: watchdog.GpuProbe | None = None,
    check_gpu_load: bool = True,
    disk_path: str | os.PathLike[str] | None = None,
    expect_completed: bool = True,
    num_train_steps: int | None = None,
    runner: CommandRunner = run_command,
    popen: Callable[..., _Popen] = subprocess.Popen,
    poll_interval_s: float = 30.0,
    echo: IO[str] | None = None,
    on_checkpoint: watchdog.CheckpointHook | None = None,
    observers: Sequence[AttemptObserver] = (),
) -> AttemptResult:
    """Tee the log, run the watchdog, wait for the exit and verify a started or attached attempt."""
    launch = container.launch

    def on_poll(state: watchdog.WatchdogState) -> None:
        for observer in observers:
            try:
                observer.poll(container, state)
            except Exception as error:  # noqa: BLE001 - one observer's bug must not starve the others
                logger.warning("attempt observer %s failed: %s", type(observer).__name__, error)

    loop = None
    if watchdog_config is not None:
        loop = watchdog.WatchdogLoop(
            watchdog_config,
            metrics_path=launch.metrics_path,
            alert_path=alert_path,
            log_path=launch.log_path,
            disk_path=disk_path or launch.stage_dir,
            container_probe=watchdog.docker_container_probe(container.name, runner=runner),
            stop_action=lambda alert: stop_train_container(
                container.name, launch.identity, reason=f"watchdog: {alert.rule}", runner=runner
            ),
            gpu_probe=gpu_probe
            if gpu_probe is not None or not check_gpu_load
            else watchdog.docker_gpu_probe(launch.identity, launch.gpus, runner=runner),
            checkpoints_root=launch.checkpoints_root,
            context={
                "method": launch.identity.method,
                "run_id": launch.identity.run_id,
                "container": container.name,
                "stage_dir": str(launch.stage_dir),
                "attempt": launch.attempt,
                "attached": container.attached,
            },
            poll_interval_s=poll_interval_s,
            on_checkpoint=on_checkpoint,
            on_poll=on_poll if observers else None,
        )
    follower = LogFollower(container.name, launch.log_path, popen=popen, echo=echo, restart=container.attached).start()
    outcome = None
    try:
        if loop is not None:
            outcome = loop.run()
        exit_code: int | None = wait_container(container.container_id, runner=runner)
    except BaseException:
        logger.error(
            "stopped watching %s; the container keeps running (a later run re-attaches to it; "
            "stop_train_container() stops it, label-guarded)",
            container.name,
        )
        follower.stop()
        follower.join(timeout=10)
        raise
    if not follower.join(timeout=120):
        follower.stop()
        follower.join(timeout=10)
    verification = verify_attempt(
        container,
        expect_completed=expect_completed and (outcome is None or outcome.status != "alert"),
        num_train_steps=num_train_steps,
    )
    record: dict[str, Any] = {
        "event": "finish",
        "attempt": launch.attempt,
        "utc": _utc(time.time()),
        "container": container.name,
        "container_id": container.container_id,
        "attached": container.attached,
        "exit_code": exit_code,
        "watchdog": None
        if outcome is None
        else {"status": outcome.status, "alert": outcome.alert and outcome.alert.to_dict()},
        "verified": verification.ok,
        "problems": list(verification.problems),
    }
    _append_record(launch_records_path(launch.stage_dir), record)
    return AttemptResult(container=container, exit_code=exit_code, watchdog=outcome, verification=verification)


# --------------------------------------------------------------------------- retention through a tool container


def container_remover(
    identity: RunIdentity, image: str, *, runner: CommandRunner = run_command
) -> Callable[[Path], None]:
    """A ``remover`` for :func:`checkpoints.apply_retention` that deletes as root in a networkless tool container."""

    def remove(path: Path) -> None:
        target = Path(path).resolve()
        parent = target.parent
        argv = docker_run_argv(
            identity,
            "tool-retention",
            image,
            command=["-rf", "--", str(target)],
            entrypoint="rm",
            mounts=[Mount(str(parent), str(parent), read_only=False)],
            network="none",
            detach=False,
            extra_args=["--rm"],
        )
        ensure_name_available(identity.container_name("tool-retention"), identity, runner=runner)
        runner(argv, timeout=3600).check(f"removing {target}")

    return remove


def container_chowner(
    identity: RunIdentity, image: str, *, runner: CommandRunner = run_command
) -> Callable[[Sequence[Path]], None]:
    """Hand root-written training outputs back to the invoking user, in a labelled tool container."""

    def chown(paths: Sequence[Path]) -> None:
        targets = sorted({Path(path).resolve() for path in paths if Path(path).exists()})
        if not targets:
            return
        mounts: list[Mount] = []
        for parent in sorted({str(target.parent) for target in targets}):
            mounts.append(Mount(parent, parent, read_only=False))
        argv = docker_run_argv(
            identity,
            "tool-chown",
            image,
            command=["-R", "--no-dereference", f"{os.getuid()}:{os.getgid()}", "--", *(str(t) for t in targets)],
            entrypoint="chown",
            mounts=mounts,
            network="none",
            detach=False,
            extra_args=["--rm"],
        )
        ensure_name_available(identity.container_name("tool-chown"), identity, runner=runner)
        runner(argv, timeout=3600).check("handing the training outputs back to the user")

    return chown


def retain_stage_checkpoints(
    stage_dir: str | os.PathLike[str],
    *,
    run_root: str | os.PathLike[str],
    identity: RunIdentity | None = None,
    image: str | None = None,
    candidates: Iterable[int] = (),
    stage_final: int | None = None,
    protect: Iterable[int] = (),
    dry_run: bool = False,
    runner: CommandRunner = run_command,
) -> checkpoints.RetentionPlan:
    """Plan and apply retention for a stage (deletions logged to ``<stage>/logs/retention.jsonl``)."""
    stage = Path(stage_dir)
    plan = checkpoints.plan_retention(
        stage / "train" / "checkpoints",
        run_root=run_root,
        candidates=candidates,
        stage_final=stage_final,
        protect=protect,
    )
    remover = None if identity is None or image is None else container_remover(identity, image, runner=runner)
    kwargs: dict[str, Any] = {} if remover is None else {"remover": remover}
    checkpoints.apply_retention(plan, dry_run=dry_run, audit_log=stage / "logs" / "retention.jsonl", **kwargs)
    return plan


def discard_saves_after_tracker(
    stage_dir: str | os.PathLike[str],
    *,
    run_root: str | os.PathLike[str],
    identity: RunIdentity | None = None,
    image: str | None = None,
    dry_run: bool = False,
    runner: CommandRunner = run_command,
) -> checkpoints.RetentionPlan:
    """Delete the interrupted saves newer than the tracker before a crash resume.
    Call it only while no training container runs the stage; deletions are logged to ``logs/retention.jsonl``."""
    stage = Path(stage_dir)
    root = stage / "train" / "checkpoints"
    stale = checkpoints.saves_after_tracker(root)
    actions = tuple(
        checkpoints.RetentionAction(
            "delete",
            status.path,
            status.iteration,
            "interrupted save newer than the tracker" + (f" ({', '.join(status.missing)})" if status.missing else ""),
            checkpoints.dir_size_bytes(status.path),
        )
        for status in stale
    )
    plan = checkpoints.RetentionPlan(root.resolve(), Path(run_root).resolve(), actions)
    if not actions:
        return plan
    remover = None if identity is None or image is None else container_remover(identity, image, runner=runner)
    kwargs: dict[str, Any] = {} if remover is None else {"remover": remover}
    checkpoints.apply_retention(plan, dry_run=dry_run, audit_log=stage / "logs" / "retention.jsonl", **kwargs)
    return plan
